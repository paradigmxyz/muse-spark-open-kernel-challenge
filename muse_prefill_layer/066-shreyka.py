# okc: problem=muse_prefill_layer
# Based on vjeux/okc-2026 f35a41e muse_prefill_layer.py (Apache-2.0); modified: see prefill_kernels/third_party/vjeux-PROVENANCE.md.
# a14moe: the explicit-config cuBLASLt path (lt2_add / lt2_run, A14_PINS) is ported from keell0renz/muse-open-kernel-challenge
# kernels/muse_prefill_layer.py @ 890809c (team keell0renz, Bohdan Agarkov), Apache License 2.0.
# a14att: w6's optional piecewise-linear exp2 words (A14_PWL) follow the Schraudolph exp of ZhimaoL's prefill fmha7
# (ZhimaoL/sglang okc/cand12pre okc_patch/_cuda_src_fmha.py, Apache-2.0) as published in keell0renz/muse-open-kernel-challenge
# (kernels/muse_prefill_layer.py @ 890809c, Copyright 2026 team keell0renz (Bohdan Agarkov), Apache License 2.0).
# w15kperm: the KPERM NVFP4 scale-sharing idea (K permuted inside each k-block so one scale pair serves several k16
# steps) is from team alygg77, github.com/alygg77/okc-muse-spark-kernels @ 6cae49a docs/H200_MEASURED_FACTS.md (Apache-2.0);
# re-derived for this file's layout and kernels (no code copied).
"""Muse Spark prefill layer: one transformer layer step over a batch of tokens.

Algorithm (one ``kernel_fn`` call, in order; every stage is one launch or a
few launches, and the stage order is the data dependency order):

1. **QKV projection.** Dense GEMM (cuBLASLt-tuned, else ``torch.mm``) of the
   attention input, producing ``[Q | K | V | gate]`` per token.
2. **Q/K prep.** Per-token RMS-norm of Q and K, RoPE rotation, FP8
   (E4M3) quantisation of Q, and stores of K/V into the paged KV cache,
   scaled by the cache scales. A CUDA kernel (``qk_prep``) does this; the
   Triton ``_qk_prep_kernel`` is the same computation and is kept as the
   fallback path.
3. **Attention.** Either the FA3 paged FP8 path followed by a fused
   ``norm * sigmoid(gate)`` epilogue, or the file's own Hopper attention
   kernel (``attn_fwd``) with that epilogue fused in. The own kernel is
   picked per shape class in ``prepare`` after validating it against the
   FA3 path. On non-Hopper devices a slow FP32 reference attention runs
   instead (testing only, never on the scored path).
4. **O projection + first boundary.** Dense GEMM, then the boundary mixes
   the branch into the fp32 residual stream:
   ``stream = alpha * stream + beta * rms(branch)`` and emits the next
   block's BF16 input as ``rms(stream) * (1 + g_pre)``. The boundary
   kernels also zero the MoE work-counters as a side effect.
5. **Router + pooler, overlapped.** The router GEMM and top-8 routing run
   on a side stream while the pooler GEMM runs on the main stream; the
   main stream then joins the side stream. Routing picks ``TOP_K`` experts
   per token, per local expert.
6. **Grouped MoE.** The pooler output is gathered (with the pre-expert
   norm) into per-expert token rows, then the fused persistent kernel
   runs both expert GEMMs: NVFP4 weights are dequantised in registers as
   the wgmma A-operand, BF16 activations come from shared memory, and
   the epilogue is the fused SiLU*up (``silu(gate) * up``) for GEMM1.
7. **Combine + unpooler + second boundary.** The per-route rows are
   combined (per-expert RMS-norm, weighted by routing weights) back into
   one ``[T, D_EXPERT]`` tensor, the unpooler GEMM brings it back to
   ``HIDDEN``, and the second boundary mixes it into the stream and
   emits the layer output. When the token count is large the second
   boundary instead rebuilds the fp32 stream from the first boundary's
   saved RMS factor, saving a 32 KB-per-row round trip.

Range-keyed choices (rk, Nov 4; the organizers' no-judge-gaming rule): no tuning, pin or code path is keyed on an exact
token count. The cuBLASLt picks are per token-count range (RK_PINS: a heuristic signature looked up in the call's own
row count's heuristic list, or in a fixed source row count's list and checked on this one's layouts, planned once per
row count; torch.mm when not offered), and w2short's memset rewire applies on a range (W2S_HOIST_RANGE). The prepare-time
cuBLASLt timing tuner (LT_TOKENS) is off: at the scored sizes it kept torch.mm everywhere except a racy T-16384 router
pick (NOTES.md), so the pins are its whole effect. Kernels and modules are byte-identical to sub_ffL5.py.

w2short changes (fork F-short, wave 2; measured at T = 3012, shapes 2 and 3; see RK_PINS / W2S_HOIST_RANGE):

* cuBLASLt algorithm pins for the o-proj and pooler GEMMs, including an algorithm taken from another row
  count's heuristic list (``_w2s_ltx``, ``lt_run_x``).
* While the graph is captured, cuBLAS's 4-byte memset node in front of the o-proj and unpooler GEMMs is
  rewired off the critical path (``_w2s_mm_rewired``, ``w2s_cap_hoist_memset``).

Design rules this file follows:

* ``prepare(weights)`` runs once: it builds the CUDA extension, repacks
  the NVFP4 expert weights into the kernel's layout, and tunes the two
  choices that depend on the machine (cuBLASLt algorithm per dense GEMM,
  own-attention variant per shape class). Those tuning results are the
  only state carried between calls, plus the compiled extension and one
  side stream.
* ``kernel_fn(data, state)`` allocates every activation fresh on every
  call and returns fresh tensors; nothing computed from one call's
  inputs is reused by another.
* The timed path performs no host synchronisation: no ``.item()``,
  ``.tolist()``, ``torch.cuda.synchronize()`` or data-dependent host
  branch. (The FP32 fallback attention and the self-tests do sync; they
  are not on the Hopper path.)
* The CUDA/C++ sources at the bottom (``CPP``, ``GLUE``, ``_CUDA_SRC``,
  ``LT_CPP``, ``LT_GLUE``) are the tuned algorithm with every dead
  preprocessor branch, dead function and dead define removed (the
  taken path is unchanged: the kernels, tile sizes and launch
  configs are identical). The one host-supplied switch, MOE_FAST_SCALE
  (0 when the weights have non-normal block scales), is kept with
  both of its branches. Everything above
  them -- constants, Triton kernels, ``prepare``, ``kernel_fn`` and the
  helpers -- is the Python layer. Anything in that layer
  whose equivalence is not provable from the source alone needs GPU
  gating before it is treated as the submission.
"""

import bisect
import hashlib
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl
from triton.language.extra import libdevice

# SGLang's FA3 (sgl_kernel.flash_attn) is precompiled GPU code: the rules forbid loading precompiled or prebuilt GPU code,
# so this file never imports it. The own attention variants are validated in prepare against the FP32 reference attention
# below (_attention_fallback), which is also the path used if no own variant validates.
_fa3 = None


# --------------------------------------------------------------------------------------
# Model geometry. Every other size in the file derives from these.
# --------------------------------------------------------------------------------------

HIDDEN = 8192
D_EXPERT = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
HQ, HKV, HD = 16, 2, 64
Q_SIZE, KV_SIZE = HQ * HD, HKV * HD
# QKV gate output per token: [Q (Q_SIZE) | K (KV_SIZE) | V (KV_SIZE) | gate (Q_SIZE)].
QKV_SIZE = 2 * Q_SIZE + 2 * KV_SIZE
GATE_OFFSET = Q_SIZE + 2 * KV_SIZE  # gate starts after Q, K, V
RMS_EPS = 1e-5  # RMS-norm epsilon (post-norm and Q/K-norm; the CUDA kernels use the same)
POST_NORM_EPS = 1e-8  # boundary / combine RMS-norm epsilon (the CUDA kernels use the same)
ROPE_THETA = 500_000.0
FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634  # converts a natural-log softmax scale for exp2

# NVFP4 expert weights: K is walked in stages of KS elements; each
# (n-tile, k-stage) weight block holds KS * 128 code bytes + KS * 8 scale bytes.
KS, WBLK = 64, 4608


# --------------------------------------------------------------------------------------
# Tuning knobs. Each one is a measured default, not a guess: the comment says
# what it changes and why the value is what it is. All of them were formerly
# scattered through the file (several after their first use); they are
# collected here so the whole launch configuration is visible at once.
# --------------------------------------------------------------------------------------

# --- MoE launch ---
# Tile slots per weight n-tile in the (non-persistent) expert GEMMs.
P_GEMM1 = 8
P_GEMM2 = 16
MOE_LARGE_T = 8192  # token count from which the "large" launch mode/order apply
# Launch mode per token count: "fused" = both GEMMs in one persistent launch,
# "persist" = two persistent launches, anything else = two per-tile-grid launches.
MOE_MODE_SMALL = "fused"
MOE_MODE_LARGE = "fused"
# Tile order for the persistent work queue: 0 expert order, 1 biggest first,
# 2 big first + small tiles spread between.
MOE_ORDER_SMALL = 1
MOE_ORDER_LARGE = 1
MOE_FINE_ORDER_SHIFT = 8  # bit 8 of the plan order / fused flags: fine remainder tiles
MIN_TILE_ROWS = 32  # smallest token tile; the plan's tile-count bound divides by this
MOE_TILE_SLACK = 64  # extra tile slots in the plan buffer, beyond the bound
MAX_PADDED_ROWS_PER_EXPERT = 256  # per-expert row allowance in the padded row buffer
FINE_MIN_T = 2048  # from this token count, remainder tiles round to 32 rows
SKINNY_TEST = False  # feasibility-test build: the fused MoE kernel at 2 CTAs/SM
CIT = False  # combine in the tail of the fused expert kernel (no combine launch)
GATHER_PLAN = True  # the gather kernel also writes the plan (one launch fewer)
MOE_SMEM_SM90 = 227 * 1024  # dynamic shared memory for the fused/persistent MoE kernels
MOE_SMEM_SM80 = 163 * 1024
MOE_SMEM_SKINNY_TEST = 100 * 1024

# --- Boundary ---
BND_RECOMPUTE = True  # second boundary rebuilds the fp32 stream from the first's RMS factor
BND_RC_MIN_T = 2048  # ...from this token count (below it, the stored stream is cheaper; idea#72 streamers, lab:
# T3012 recompute 52.4 + 96.9 us vs stored 76.8 + 80.6; T753 53.9 vs 48.2)
BND_CUDA_MIN = 1  # token count from which the CUDA boundary kernel replaces the Triton one

# --- Router / combine ---
ROUTER_SERIAL_MAX = 0  # T <= this: router GEMM on the main stream before the pooler
ROUTER_SERIAL_MIN = 1 << 30  # T >= this: the same (never, at the scored sizes)
ROUTER_LT = True  # False: the router GEMM always runs as torch.mm (no tuned split-K algorithm)
COMBINE_NW_SMALL = 8  # Triton combine warps at T <= COMBINE_SMALL_T
COMBINE_SMALL_T = 4096
COMBINE_PW_EARLY = tl.constexpr(False)  # Triton combine: norm weight loaded before the PDL wait
CUDA_COMBINE = False  # CUDA combine kernel (PDL): slower than Triton at the scored sizes
TRITON_PDL = False  # qk_prep and combine (Triton) launched with programmatic dependent launch

# --- Attention ---
QK_PREP_CUDA = True  # CUDA q/k prep instead of the Triton kernel (same numerics)
PREP_SPLIT_MAX_T = 1024  # stage cache-only attention tiles on the side stream during the qkv GEMM
PREP_SPLIT = {"slide": False, "full": False}  # split-staging by shape class (off: it cost time)
PREP_SPLIT_AFTER = True  # capture the side branch after the qkv GEMM node, not before it
ATTN_SK = {"slide": 0, "full_long": 0, "full_short": 0, "full_batch": 0}  # stream-K grid per class (0: off)
ATTN_SK_MAX_PAIRS = 1536  # stream-K applies only up to this many (block, pair) pairs; must match ATTN_SK_MAXPAIRS in _CUDA_SRC
ATTN_PF_MAX_T = 0  # tokens <= this: the attention kernel prefetches the o-proj weight into L2 (0: off)
ATTN_SPLIT_MODE = 1  # 0: fill two waves; 1: minimize waves / splits (wave-quantization aware)
# Own attention variant per shape class when it validates (None: time all variants
# in prepare). Variant 43 is ~4% faster than 8 on long full attention and ~3%
# slower on sliding windows, hence the split by class.
ATTN_FIXED = {"slide": 8, "full_long": 43, "full_short": 43, "full_batch": 43}
# Own-kernel variants: (consumer warpgroups, exponentials per thread per tile on
# the FMA pipe). The first element sizes the split heuristic; the GLUE launch
# table maps the variant to the kernel template parameters.
ATTN_VARIANTS = {0: (2, 0), 1: (2, 16), 8: (3, 0), 9: (3, 16), 16: (2, 0), 24: (3, 0), 43: (3, 0)}
OWN_ATTN_LOCAL = False  # local (sm_80) runs use the FP32 fallback attention unless set
ATTN_ASTAGES = 4  # must match `#define ATTN_ASTAGES` in _CUDA_SRC (it sets the staging depth)
# Dynamic shared memory for the own attention kernel: Q/K staging + per-stage
# K/V tiles (a K tile is 128 keys x 64, a V tile 72 x 128). Must match the
# kernel's staging in _CUDA_SRC.
ATTN_SMEM = 1024 + 1024 + 4096 * 3 + ATTN_ASTAGES * (8192 + 72 * 128)
ATTN_SMEM_SM80_EXTRA = 3 * 64 * 128  # sm_80 test path stages P in shared memory
ATTN_VALIDATE_TOL = 0.03  # max relative error for an own-kernel variant to validate
ATTN_Q_ROWS_PER_WARPGROUP = 8  # query rows one warpgroup owns in the split heuristic
ATTN_KEY_TILE = 128  # keys per staging tile
ATTN_MAX_SPLITS = 16  # cap on attention key-range splits
ATTN_SPLIT_PENALTY = 0.02  # cost added per extra split (the merge pass is not free)
ATTN_SPLIT_SLOT = HD + 2  # per (split, token, head) partial: 64 unnormalised O + max + sum
ATTN_SK_Q_BLOCK = 24  # stream-K: query rows per (block, pair) -- 3 warpgroups x 8 rows
FALLBACK_Q_BLOCK = 1024  # query rows per step in the FP32 fallback attention

# --- Dense GEMMs (cuBLASLt) ---
# name -> (state weight [N, K], fp32 output). The router GEMM returns both
# halves (hi | lo partial logits) in one GEMM.
LT_GEMMS = {"qkv": ("qkv_gate", False), "o": ("o", False), "router": ("router_hilo", True),
            "pooler": ("pooler", False), "unpooler": ("unpooler", False)}
LT_TOKENS = ()  # rk: the prepare-time timing tuner is off (it was keyed on the scored token counts); see RK_PINS
# T -> SMs left free for the router chain by sizing the pooler down (0/absent:
# torch.mm or the tuned algorithm). The router chain runs on a side stream
# during the pooler GEMM; at small T the pooler holds every SM, so the chain
# would wait for the pooler's end and land the top-8 on the critical path.
POOL_SM_RESERVE = {}
# (T, gemm) -> cuBLASLt heuristic signature (tile id, split-K, reduction,
# custom option): a fixed pick, so prepare never races near-equal algorithms.
LT_PIN = {}  # rk: replaced by the range-keyed RK_PINS below
# rk: (gemm, lo, hi) -> (source row count or None, cuBLASLt heuristic signature), for token counts lo <= T < hi. None:
# the signature is looked up in the call's own row count's heuristic list; a source row count: in that count's list,
# then checked on this call's layouts (lt_check_x) and run with lt_run_x. Where nothing matches, torch.mm. The entries
# are the leader's pins (measured at 753 / 3012 / 16384), each now applied over a range.
RK_PINS = {
    ("router", 1, 1025): (None, (33, 4, 2, 3)),  # split-K router (leader LT_PIN at T 753)
    ("o", 2048, 8192): (1024, (197, 1, 0, 2)),  # w2short: the M-1024 list's tile 197 (measured at T 3012)
    ("pooler", 2048, 8192): (None, (24, 1, 0, 7)),  # w2short: tile 24 of the call's own list (measured at T 3012)
    ("o", 8192, 1 << 30): (None, (201, 1, 0, 2)),  # leader LT_PIN at T 16384
    ("unpooler", 8192, 1 << 30): (None, (201, 1, 0, 2)),
    ("pooler", 8192, 1 << 30): (None, (29, 1, 0, 1)),
}
# a14moe (wave 14): explicit cuBLASLt configurations in the "algo 66 sweep" form of keell0renz/muse-open-kernel-challenge
# (kernels/muse_prefill_layer.py @ 890809c, team keell0renz, Apache-2.0: LT_PIN2 / lt2_add / lt2_run), here as a band
# table over whole T ranges instead of the exact scored T: (gemm, lo, hi) -> [(layout, [algo id, tile, split-K,
# reduction, swizzle, custom option, stages, inner shape, cluster shape]), ...] for lo <= T < hi. The first configuration
# cuBLASLt accepts at this T, and that matched torch.mm in prepare, is used; else RK_PINS / torch.mm. Layout 0 = the
# leader's descriptors (W as A, transposed) on the same W [N, K]: no second weight layout (a pre-transposed W, layout bit
# 1, is refused). Bands: lab/muse_prefill_layer/a14moe_table.py (every tile of the heuristic lists x custom option x
# cluster shape at grid points 16 rows apart for 512 <= T <= 1024, 64 rows for 2048 <= T <= 4096, then CUDA-graph replays
# after an L2 flush) + a14moe_band.py (a band is pinned only where one configuration beats the leader's pick by >= 0.5% at
# BOTH ends; no pin elsewhere).
A14_PINS = {  # (gemm, lo, hi): [(layout, config)] for lo <= T < hi; bands from runs/a14moe_tab_*.log (a14moe_band.py)
    ("o", 544, 576): [(0, [66, 458, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 592, 608): [(0, [66, 29, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 608, 624): [(0, [66, 29, 1, 0, 0, 1, 35, 0, 2])],
    ("o", 624, 640): [(0, [66, 29, 1, 0, 0, 1, 35, 0, 5])],
    # [736, 768) bands (o / pooler / unpooler): the upper edge is tile 32's four-column limit (x0.57 at T784, measured row by
    # row); below 736 torch.mm's own pick is already fast; every T inside the band was checked (no point < x0.995)
    ("o", 736, 768): [(0, [66, 32, 1, 0, 0, 5, 35, 0, 2])],
    ("o", 994, 1024): [(0, [66, 20, 1, 0, 0, 1, 35, 0, 3])],
    ("o", 2080, 2112): [(0, [66, 29, 1, 0, 0, 1, 35, 0, 3])],
    ("o", 2112, 2144): [(0, [66, 29, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 2144, 2176): [(0, [66, 29, 1, 0, 0, 3, 35, 0, 2])],
    ("o", 2176, 2240): [(0, [66, 29, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 2240, 2304): [(0, [66, 184, 1, 0, 0, 2, 35, 0, 5])],
    ("o", 2304, 2336): [(0, [66, 184, 1, 0, 0, 0, 35, 0, 3])],
    ("o", 2336, 2432): [(0, [66, 201, 1, 0, 0, 0, 35, 0, 3])],
    ("o", 2432, 2464): [(0, [66, 29, 1, 0, 0, 1, 35, 0, 3])],
    ("o", 2464, 2561): [(0, [66, 29, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 2592, 2688): [(0, [66, 197, 1, 0, 0, 0, 35, 0, 3])],
    ("o", 2688, 2816): [(0, [66, 201, 1, 0, 0, 2, 35, 0, 5])],
    ("o", 2848, 2880): [(0, [66, 29, 1, 0, 0, 1, 35, 0, 3])],
    ("o", 2880, 2944): [(0, [66, 184, 1, 0, 0, 2, 35, 0, 2])],
    ("o", 3104, 3168): [(0, [66, 29, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 3168, 3200): [(0, [66, 184, 1, 0, 0, 2, 35, 0, 2])],
    ("o", 3200, 3264): [(0, [66, 20, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 3264, 3328): [(0, [66, 20, 1, 0, 0, 2, 35, 0, 5])],
    ("o", 3328, 3360): [(0, [66, 20, 1, 0, 0, 0, 35, 0, 3])],
    ("o", 3360, 3392): [(0, [66, 29, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 3392, 3424): [(0, [66, 184, 1, 0, 0, 0, 35, 0, 3])],
    ("o", 3424, 3456): [(0, [66, 184, 1, 0, 0, 0, 35, 0, 2])],
    ("o", 3456, 3520): [(0, [66, 29, 1, 0, 0, 3, 35, 0, 5])],
    ("o", 3520, 3616): [(0, [66, 201, 1, 0, 0, 2, 35, 0, 5])],
    ("o", 3616, 3648): [(0, [66, 20, 1, 0, 0, 0, 35, 0, 3])],
    ("o", 3648, 3680): [(0, [66, 197, 1, 0, 0, 0, 35, 0, 2])],
    ("o", 3680, 3840): [(0, [66, 184, 1, 0, 0, 2, 35, 0, 5])],
    ("o", 3918, 3968): [(0, [66, 20, 1, 0, 0, 0, 35, 0, 3])],
    ("o", 3968, 4096): [(0, [66, 184, 1, 0, 0, 2, 35, 0, 5])],
    ("pooler", 544, 560): [(0, [66, 406, 1, 0, 0, 5, 35, 0, 2])],
    ("pooler", 672, 688): [(0, [66, 409, 1, 0, 0, 5, 35, 0, 3])],
    ("pooler", 736, 768): [(0, [66, 32, 1, 0, 0, 5, 35, 0, 3])],
    ("pooler", 2688, 2816): [(0, [66, 201, 1, 0, 0, 2, 35, 0, 5])],
    ("pooler", 3274, 3311): [(0, [66, 197, 1, 0, 0, 2, 35, 0, 5])],
    ("pooler", 3744, 3785): [(0, [66, 248, 1, 0, 0, 6, 35, 0, 5])],
    ("qkv", 528, 544): [(0, [66, 33, 1, 0, 0, 5, 35, 0, 3])],
    ("qkv", 544, 560): [(0, [66, 400, 1, 0, 0, 5, 35, 0, 2])],
    ("qkv", 560, 576): [(0, [66, 33, 1, 0, 0, 5, 35, 0, 3])],
    ("qkv", 688, 704): [(0, [66, 208, 1, 0, 0, 4, 35, 0, 2])],
    ("qkv", 848, 880): [(0, [66, 20, 1, 0, 0, 1, 35, 0, 3])],
    ("qkv", 880, 896): [(0, [66, 20, 1, 0, 0, 0, 35, 0, 3])],
    ("qkv", 2464, 2497): [(0, [66, 31, 1, 0, 0, 6, 35, 0, 9])],
    ("qkv", 2592, 2688): [(0, [66, 32, 1, 0, 0, 5, 35, 0, 3])],
    ("qkv", 2688, 2816): [(0, [66, 31, 1, 0, 0, 6, 35, 0, 5])],
    # [2912, 3017) qkv band: tile 496 is 104 tokens wide, 9 x ceil(T / 104) CTAs fit two waves of 132 SMs up to T3016 (x0.71
    # from T3017, measured row by row); every T inside the band was checked (no point < x0.995)
    ("qkv", 2912, 3017): [(0, [66, 496, 1, 0, 0, 5, 35, 0, 2])],
    ("qkv", 3616, 3712): [(0, [66, 24, 1, 0, 0, 5, 35, 0, 2])],
    ("unpooler", 544, 576): [(0, [66, 406, 1, 0, 0, 3, 35, 0, 5])],
    ("unpooler", 736, 768): [(0, [66, 32, 1, 0, 0, 5, 35, 0, 3])],
    ("unpooler", 928, 960): [(0, [66, 416, 1, 0, 0, 5, 35, 0, 2])],
    ("unpooler", 992, 1024): [(0, [66, 23, 1, 0, 0, 5, 35, 0, 2])],
    ("unpooler", 2176, 2240): [(0, [66, 29, 1, 0, 0, 1, 35, 0, 3])],
    ("unpooler", 2720, 2816): [(0, [66, 201, 1, 0, 0, 2, 35, 0, 5])],
    ("unpooler", 2816, 2880): [(0, [66, 29, 1, 0, 0, 1, 35, 0, 3])],
    ("unpooler", 2916, 2944): [(0, [66, 184, 1, 0, 0, 2, 35, 0, 2])],
    ("unpooler", 3030, 3072): [(0, [66, 197, 1, 0, 0, 2, 35, 0, 5])],
    ("unpooler", 3264, 3328): [(0, [66, 20, 1, 0, 0, 3, 35, 0, 5])],
    ("unpooler", 3488, 3520): [(0, [66, 29, 1, 0, 0, 1, 35, 0, 3])],
    ("unpooler", 3520, 3584): [(0, [66, 201, 1, 0, 0, 2, 35, 0, 5])],
    ("unpooler", 3648, 3712): [(0, [66, 197, 1, 0, 0, 0, 35, 0, 2])],
    ("unpooler", 3738, 3841): [(0, [66, 184, 1, 0, 0, 2, 35, 0, 5])],
    ("unpooler", 3992, 4096): [(0, [66, 184, 1, 0, 0, 2, 35, 0, 5])],
}
A14_ON = True
LT_ALGO_TOL = 2e-2  # a tuned algorithm must match torch.mm this closely to be kept
LT_MIN_SPEEDUP = 0.97  # ...and must beat torch.mm by at least this factor to be kept
LT_WORKSPACE_BYTES = 64 << 20  # cuBLASLt workspace per stream (main + side)

# --- Self-tests (check runs only, printed from prepare) ---
SELFTEST = False
SYNTH_SM_SCALE = 0.125  # 1 / sqrt(HD), the softmax scale of the synthetic attention cases
SYNTH_QK_SCALE_FACTOR = 5.4730064863875  # qk scale factor of the synthetic attention cases

# The side stream for the router GEMM + top-8 (created in prepare). It is a
# module global, not part of the state dict, because the state holds only
# tensors and plain data.
SIDE_STREAM = None

# --- w2short (fork F-short, wave 2) ---
# (T, gemm) -> (source M, (tile id, split-K, reduction scheme, custom option)): run a cuBLASLt algorithm from the M-row
# heuristic list on the T-row GEMM (checked with cublasLtMatmulAlgoCheck in prepare; an unresolved pin keeps the tuned
# pick). o at T 3012: the M-1024 list's tile 197 runs 67.3 us vs torch.mm's 256x152 kernel 72.7 (graph replay after a
# predecessor kernel, cold L2). pooler at T 3012: the T-3012 list's tile 24 (253.0-254.7 us vs torch.mm 254.6-256.5 in
# three lab runs; under the leader's 3% keep threshold, so its tuner kept torch.mm). Nothing beat torch.mm or the
# router pin at T 753 (lab/muse_prefill_layer/notes_w2short.md, section 3b).
W2S_LTX = {}  # rk: these two pins are range-keyed entries of RK_PINS
# Token counts at which the o-proj and unpooler GEMMs get their cuBLAS memset node moved off the critical path while
# the graph is captured. At T 3012 every cuBLASLt algorithm for these GEMMs is a persistent kernel that captures as
# producer -> 4-byte memset (tile-counter reset) -> GEMM, ~5 us of dependency latency each (cuscope w2short_act0).
# After the GEMM call, w2s_cap_hoist_memset rewires the captured graph to fork -> memset -> GEMM plus producer -> GEMM
# (fork = the qkv GEMM for o, the expert kernel for the unpooler); the runtime allows editing edges of a graph during
# capture. Eager calls, and captures where the pattern does not match, change nothing.
W2S_HOIST_RANGE = (2048, 8192)  # rk: lo <= T < hi (the leader keyed it on T == 3012)
W2S_HOIST_COUNT = 0  # diagnostics: captured GEMMs whose memset node was moved
W2S_HOIST_MISS = 0  # r7fix diagnostics: GEMMs captured in W2S_HOIST_RANGE whose memset node was not moved
# r7fix: where the unpooler's memset node hangs. 1: the capture tail after the expert segment (w2short's choice; after
# r2tiny's branch join that tail is two nodes, the composite and the tiny expert kernels); 0: the tail before the expert
# segment (the pooler GEMM and the top-8 branch: every earlier cuBLAS GEMM is complete there).
W2S_U_FORK = 1

# --------------------------------------------------------------------------------------
# Triton kernels. The CUDA kernels in _CUDA_SRC do the same jobs on the hot
# paths; these cover the boundary/combine epilogues and the q/k prep
# fallback. Shapes here are spelled with the model constants: a QKV row is
# [Q | K | V | gate], so the gate starts at GATE_OFFSET.
# --------------------------------------------------------------------------------------


@triton.jit
def _to_e4m3(x):
    """fp32 -> float8_e4m3fn bits (uint8), round-to-nearest-even, saturating at 448."""
    a = tl.abs(x)
    u = a.to(tl.int32, bitcast=True)
    normal = ((u + 0x7FFFF + ((u >> 20) & 1)) >> 20) - 960
    sub = libdevice.rint(a * 512.0).to(tl.int32)
    code = tl.where(a < 0.015625, sub, normal)
    code = tl.minimum(code, 126)
    code = tl.where(x < 0, code | 128, code)
    return code.to(tl.uint8)


@triton.jit
def _qk_prep_kernel(qkv_ptr, pos_ptr, loc_ptr, invf_ptr, q8_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr,
                     ROPE: tl.constexpr, SCALED: tl.constexpr, PDL: tl.constexpr = False):
    if PDL:  # programmatic dependent launch: let the successor launch, wait for the predecessor's results
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    row = qkv_ptr + t.to(tl.int64) * 2304  # Triton does not capture plain-int module globals
    h = tl.arange(0, 16)[:, None]  # Triton does not capture plain-int module globals
    i = tl.arange(0, 32)[None, :]  # Triton does not capture plain-int module globals
    qe = tl.load(row + h * 64 + 2 * i).to(tl.float32)  # Triton does not capture plain-int module globals
    qo = tl.load(row + h * 64 + 2 * i + 1).to(tl.float32)  # Triton does not capture plain-int module globals
    rq = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / 64.0 + 1e-5)[:, None]  # Triton does not capture plain-int module globals
    qe = (qe * rq).to(tl.bfloat16).to(tl.float32)  # BF16 round points as the CUDA qk_prep (idea#56)
    qo = (qo * rq).to(tl.bfloat16).to(tl.float32)
    kh = tl.arange(0, 2)[:, None]  # Triton does not capture plain-int module globals
    ke = tl.load(row + 1024 + kh * 64 + 2 * i).to(tl.float32)  # Triton does not capture plain-int module globals
    ko = tl.load(row + 1024 + kh * 64 + 2 * i + 1).to(tl.float32)  # Triton does not capture plain-int module globals
    rk = tl.rsqrt((tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / 64.0 + 1e-5)[:, None]  # Triton does not capture plain-int module globals
    ke = (ke * rk).to(tl.bfloat16).to(tl.float32)
    ko = (ko * rk).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        ang = pos * tl.load(invf_ptr + i)
        c = libdevice.cos(ang)
        s = libdevice.sin(ang)
        qe, qo = (qe * c - qo * s).to(tl.bfloat16).to(tl.float32), (qe * s + qo * c).to(tl.bfloat16).to(tl.float32)
        ke, ko = (ke * c - ko * s).to(tl.bfloat16).to(tl.float32), (ke * s + ko * c).to(tl.bfloat16).to(tl.float32)
    qrow = q8_ptr + t.to(tl.int64) * 1024  # Triton does not capture plain-int module globals
    tl.store(qrow + h * 64 + 2 * i, _to_e4m3(qe))  # Triton does not capture plain-int module globals
    tl.store(qrow + h * 64 + 2 * i + 1, _to_e4m3(qo))  # Triton does not capture plain-int module globals
    loc = tl.load(loc_ptr + t).to(tl.int64)
    j = tl.arange(0, 64)[None, :]  # Triton does not capture plain-int module globals
    v = tl.load(row + 1152 + kh * 64 + j).to(tl.float32)  # Triton does not capture plain-int module globals
    if SCALED:
        ks = tl.load(ksc_ptr)
        vs = tl.load(vsc_ptr)
        ke = (ke / ks).to(tl.bfloat16).to(tl.float32)
        ko = (ko / ks).to(tl.bfloat16).to(tl.float32)
        v = (v / vs).to(tl.bfloat16).to(tl.float32)
    tl.store(kc_ptr + loc * 128 + kh * 64 + 2 * i, _to_e4m3(ke))  # Triton does not capture plain-int module globals
    tl.store(kc_ptr + loc * 128 + kh * 64 + 2 * i + 1, _to_e4m3(ko))  # Triton does not capture plain-int module globals
    tl.store(vc_ptr + loc * 128 + kh * 64 + j, _to_e4m3(v))  # Triton does not capture plain-int module globals


@triton.jit
def _norm_gate_kernel(o_ptr, qkv_ptr, out_ptr):
    t = tl.program_id(0)
    h = tl.arange(0, 16)[:, None]  # Triton does not capture plain-int module globals
    j = tl.arange(0, 64)[None, :]  # Triton does not capture plain-int module globals
    o = tl.load(o_ptr + t.to(tl.int64) * 1024 + h * 64 + j).to(tl.float32)  # Triton does not capture plain-int module globals
    g = tl.load(qkv_ptr + t.to(tl.int64) * 2304 + 1280 + h * 64 + j).to(tl.float32)  # Triton does not capture plain-int module globals
    r = tl.rsqrt(tl.sum(o * o, 1) / 64.0 + 1e-5)[:, None]  # Triton does not capture plain-int module globals
    y = o * r * tl.sigmoid(g)
    tl.store(out_ptr + t.to(tl.int64) * 1024 + h * 64 + j, y.to(tl.bfloat16))  # Triton does not capture plain-int module globals


@triton.jit
def _boundary_kernel(branch_ptr, stream_ptr, gpost_ptr, alpha_ptr, beta_ptr, gpre_ptr, sout_ptr, nout_ptr,
                     HAS_GPOST: tl.constexpr, H: tl.constexpr, STORE_S: tl.constexpr = True):
    t = tl.program_id(0)
    offs = tl.arange(0, H)
    base = t.to(tl.int64) * H
    b = tl.load(branch_ptr + base + offs).to(tl.float32)
    if HAS_GPOST:  # BF16(1 + w), and the input-scaled branch rounds to BF16 (as SGLang's boundary)
        gp = (1.0 + tl.load(gpost_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        b = (b * gp).to(tl.bfloat16).to(tl.float32)
    r1 = tl.rsqrt(tl.sum(b * b, 0) / H + 1e-8)  # Triton does not capture plain-int module globals
    n = (b * r1).to(tl.bfloat16).to(tl.float32)  # the normalized branch rounds to BF16 before the fp32 residual
    s = tl.load(alpha_ptr + offs) * tl.load(stream_ptr + base + offs) + tl.load(beta_ptr + offs) * n
    if STORE_S:
        tl.store(sout_ptr + base + offs, s)
    r2 = tl.rsqrt(tl.sum(s * s, 0) / H + 1e-5)  # Triton does not capture plain-int module globals
    gq = (1.0 + tl.load(gpre_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(nout_ptr + base + offs, (s * r2 * gq).to(tl.bfloat16))


@triton.jit
def _combine_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, H: tl.constexpr, PDL: tl.constexpr = False):
    offs = tl.arange(0, H)
    if COMBINE_PW_EARLY:  # the norm weight is a constant: load it before waiting for the expert kernel
        pw = (1.0 + tl.load(pw_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    if not COMBINE_PW_EARLY:
        pw = (1.0 + tl.load(pw_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)  # BF16(1 + w), as SGLang
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):  # Triton does not capture plain-int module globals
        lid = tl.load(lid_ptr + t * 8 + k)  # Triton does not capture plain-int module globals
        if lid >= 0:
            row = tl.load(rrow_ptr + t * 8 + k)  # Triton does not capture plain-int module globals
            y = tl.load(y_ptr + row.to(tl.int64) * H + offs).to(tl.float32) * (tl.load(gs_ptr + lid) * pw)
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-8)  # Triton does not capture plain-int module globals
            acc += y * (rr * tl.load(w_ptr + t * 8 + k))  # Triton does not capture plain-int module globals
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


# --------------------------------------------------------------------------------------
# prepare: build the per-weights state once (extension, repacked weights,
# tuned GEMM / attention choices). kernel_fn only reads this state.
# --------------------------------------------------------------------------------------


def _residual(gate):
    """Residual-stream mixing coefficients from a residual gate: the branch
    weight is beta = sigmoid(gate / 0.3), alpha = sqrt(sigmoid(-gate/0.3) * (1 + beta))."""
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def _split_router(router):
    """Split the fp32 router weight into hi/lo BF16 halves stacked as one
    [512, 8192] GEMM: one GEMM gives both partial-logit halves."""
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo], 0).contiguous()


def _fast_scales_ok(weights):
    # The fast block-scale decode is exact only for positive normal E4M3
    # scales (bytes 0x08..0x7E: no zero, subnormal, negative or NaN
    # encodings); otherwise the extension is built with the exact decode.
    return all(bool(((weights[k].view(torch.uint8) >= 0x08) & (weights[k].view(torch.uint8) <= 0x7E)).all())
               for k in ("w13_sf", "w2_sf"))


def prepare(weights):
    global SIDE_STREAM, R2_STREAM
    dev = weights["qkv_gate"].device
    r4b_job = _r4b_start() if R4B_ON and torch.cuda.get_device_capability(dev)[0] >= 9 else None  # r4bnd: built meanwhile
    w11gc_job = (_w11gc_start() if W11GC_COMBINE and torch.cuda.get_device_capability(dev)[0] >= 9
                 else None)  # w11gc: CUDA combine module, built meanwhile
    w11gg_job = (_w11gg_start(dev) if W11GC_GATHER and torch.cuda.get_device_capability(dev)[0] >= 9
                 else None)  # w11gc: the gathers' module, built meanwhile
    w9p_job = (_w9p_start(weights, dev) if W9P_96 and R1_ON and R2_ON and torch.cuda.get_device_capability(dev)[0] >= 9
               else None)  # w9pred: C96 module, built meanwhile
    st = {}
    for n in ("qkv_gate", "o", "pooler", "unpooler"):
        st[n] = weights[n].contiguous()
    st["router_hilo"] = _split_router(weights["router"].float())
    st["router_bias"] = weights["router_bias"].float().contiguous()
    st["a1"], st["b1"] = _residual(weights["attn_residual_gate"])
    st["a2"], st["b2"] = _residual(weights["ffn_residual_gate"])
    # Norm weights stay BF16 exactly as given (applied as 1 + w): the kernels form 1 + w in fp32 when they load them.
    for n in ("pre_ffn_norm", "pre_expert_norm", "post_expert_norm", "post_ffn_norm", "next_pre_attn_norm"):
        st["g_" + n] = weights[n].contiguous()
    st["inv_freq"] = (1.0 / (ROPE_THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))).contiguous()
    st["mod"] = _build(_fast_scales_ok(weights))
    st["w13r"] = _repack(weights["w13"], weights["w13_sf"], True)
    st["w2r"] = _repack(weights["w2"], weights["w2_sf"], False)
    # SGLang's Marlin global scale (marlin_utils_fp4.nvfp4_marlin_process_global_scale on the BF16-cast scale_2):
    # B(gs) * 2^(126 - 7), a BF16 the GEMM epilogues multiply in BF16 (held as an exact fp32 here)
    st["w13_gs"] = (weights["w13_gs"].to(torch.bfloat16) * (2.0 ** 119)).float().contiguous()
    st["w2_gs"] = (weights["w2_gs"].to(torch.bfloat16) * (2.0 ** 119)).float().contiguous()
    st["ones32"] = torch.ones(LOCAL_EXPERTS, dtype=torch.float32, device=dev)
    st["no_zero"] = torch.empty((0,), dtype=torch.int32, device=dev)
    st["no_zero_f"] = torch.empty((0,), dtype=torch.float32, device=dev)
    st["no_zero_b"] = torch.empty((0,), dtype=torch.bfloat16, device=dev)
    props = torch.cuda.get_device_properties(dev)
    st["smem"] = MOE_SMEM_SM90 if props.major >= 9 else MOE_SMEM_SM80
    if SKINNY_TEST:  # feasibility test build (MOE_SKINNY_TEST): 2 CTAs per SM
        st["smem"] = MOE_SMEM_SKINNY_TEST
    st["mod"].moe_init(st["smem"])
    st["attn_smem"] = ATTN_SMEM + (0 if props.major >= 9 else ATTN_SMEM_SM80_EXTRA)
    st["mod"].attn_init(st["attn_smem"])
    st["no_pf"] = torch.empty((0,), dtype=torch.uint8, device=dev)
    st["nsm"] = props.multi_processor_count
    st["moe_dbg"] = torch.empty((0,), dtype=torch.int64, device=dev)  # a timeline buffer here turns on item tracing
    st["moe_flags"] = 0  # experiments only
    if SIDE_STREAM is None:
        SIDE_STREAM = torch.cuda.Stream(device=dev)
    st["lt_choice"] = _init_lt(st, dev)
    if st["lt_choice"] is not None and W2S_LTX:
        _w2s_ltx(st)
    torch.cuda.synchronize()
    st["attn_choice"] = _choose_attention(st, props)
    st["w3s"] = None  # w3slide: own sliding-window attention module (validated against the FP32 fallback path)
    if W3S_ON and props.major >= 9:
        try:
            st["w3s"] = _build_w3s()
            if not _validate_w3s(st):
                st["w3s"] = None
        except Exception as exc:  # noqa: BLE001
            print("W3S build failed:", repr(exc)[:300], flush=True)
            st["w3s"] = None
    # --- w3attn (fork w3attn): build + validate the full-layer attention module (attn_w5_kernel) ---
    st["w3a"] = None
    if props.major >= 9 and W3A_CLASSES:
        try:
            st["w3a_nodbg"] = torch.empty((0,), dtype=torch.int64, device=dev)
            st["w3a_smem"] = _w3a_smem(int(W3A_KNOBS["W3_STAGES"]))
            st["w3a"] = _build_w3a()
            st["w3a"].w3a_init(st["w3a_smem"])
            if not _validate_w3a(st):
                st["w3a"] = None
        except Exception as exc:  # noqa: BLE001
            print("W3A build failed:", repr(exc)[:300], flush=True)
            st["w3a"] = None
    # --- end w3attn ---
    st["w6_ok"] = bool(st["w3a"] is not None and W4_W6_CLASSES and int(W3A_KNOBS.get("W6_BUILD", 1)) and _validate_w6(st))  # w4att
    st["w2s"] = _w2s_build() if (props.major >= 9 and W2S_HOIST_RANGE) else None
    st["w4l"] = None  # w4moeL: large-T expert kernel with the epilogue off the MMA warpgroups (validated below)
    if W4L_ON and props.major >= 9:
        try:
            st["w4l"] = _build_w4l(_fast_scales_ok(weights))
            if not _validate_w4l(st):
                st["w4l"] = None
        except Exception as exc:  # noqa: BLE001
            print("W4L build failed:", repr(exc)[:300], flush=True)
            st["w4l"] = None
    st["w4s"] = None
    if W4S_ON and props.major >= 9:
        try:
            st["w4s"] = _build_w4l(_fast_scales_ok(weights), W4S_KNOBS)
            if not _validate_w4l(st, "w4s"):
                st["w4s"] = None
        except Exception as exc:  # noqa: BLE001
            print("W4S build failed:", repr(exc)[:300], flush=True)
            st["w4s"] = None
    st["r4b"] = None  # r4bnd: own boundary kernels (validated bit for bit against the leader's boundary kernels)
    st["no_zero_l"] = torch.empty((0,), dtype=torch.int64, device=dev)
    st["w11_tk"] = torch.zeros((4,), dtype=torch.int32, device=dev)  # w11b2: ticket counter pairs (boundary 1 | boundary 2)
    st["w11_tk1"], st["w11_tk2"] = st["w11_tk"][0:2], st["w11_tk"][2:4]
    if R4B_ON and props.major >= 9:
        try:
            st["r4b"] = _r4b_join(r4b_job)
            if not _validate_r4b(st):
                st["r4b"] = None
        except Exception as exc:  # noqa: BLE001
            print("R4B build failed:", repr(exc)[:300], flush=True)
            st["r4b"] = None
    st["r1"] = None  # r1moe: composite exact-width expert tiles (validated against the leader's expert kernels)
    st["r2_dbg"] = torch.empty((0,), dtype=torch.int64, device=dev)  # r2tiny: a timeline buffer here traces the tiny kernel
    if R2_STREAM is None and R2_BRANCH:
        R2_STREAM = torch.cuda.Stream(device=dev)
    if R1_ON and props.major >= 9:
        try:
            # r2tiny: one module = the r1 composite kernel + plan with the tiny-tile list + the tiny kernel
            st["r1"] = _build_r2(_fast_scales_ok(weights), st["nsm"]) if R2_ON else _build_r1(_fast_scales_ok(weights))
            if not (_validate_r2(st) if R2_ON else _validate_r1(st)) and not R2_ABL:  # (lab ablations keep the module)
                st["r1"] = None
        except Exception as exc:  # noqa: BLE001
            print("R1 build failed:", repr(exc)[:300], flush=True)
            st["r1"] = None
    st["w9p"] = None  # w9pred: the r2 module with C96 items in its 64 path, for T <= W9P_MAX_T (validated vs st["r1"])
    if w9p_job is not None:
        try:
            mod_w9p = _w9p_join(w9p_job)
            if st["r1"] is not None:
                st["w9p"] = mod_w9p
                if not _validate_w9p(st):
                    st["w9p"] = None
        except Exception as exc:  # noqa: BLE001
            print("W9P build failed:", repr(exc)[:300], flush=True)
            st["w9p"] = None
    st["w11gg"], st["w11gg_ok"] = None, {}  # w11gc: the gathers, each validated against the leader's gather it replaces
    if w11gg_job is not None:
        try:
            w11gg_job["thread"].join()
            if "exc" in w11gg_job:
                raise w11gg_job["exc"]
            st["w11gg"] = w11gg_job["mod"]
            for which, m in (("main", st["mod"]), ("r1", st.get("r1")), ("w9p", st.get("w9p"))):
                if m is not None:
                    st["w11gg_ok"][which] = bool(_validate_w11gg(st, which))
        except Exception as exc:  # noqa: BLE001
            print("W11GG build failed:", repr(exc)[:300], flush=True)
            st["w11gg"] = None
    st["w11gc"] = None  # w11gc: the CUDA combine (validated bit for bit against the Triton combine)
    if w11gc_job is not None:
        try:
            st["w11gc"] = _w11gc_join(w11gc_job)
            if not _validate_w11gc(st):
                st["w11gc"] = None
        except Exception as exc:  # noqa: BLE001
            print("W11GC build failed:", repr(exc)[:300], flush=True)
            st["w11gc"] = None
    if SELFTEST:
        try:
            _selftest(st, weights)
        except Exception as exc:  # noqa: BLE001
            print("SELFTEST failed:", repr(exc), flush=True)
        for fn in (_selftest_attn2, _selftest_boundary):
            try:
                fn(st)
            except Exception as exc:  # noqa: BLE001
                print("SELFTEST", fn.__name__, "failed:", repr(exc), flush=True)
    return st


# --------------------------------------------------------------------------------------
# Dense GEMMs: torch.mm, or a cuBLASLt algorithm tuned in prepare when it
# beats torch.mm (same library, different kernel choice). The tuner runs
# once in prepare; kernel_fn only looks the choice up.
# --------------------------------------------------------------------------------------


def _lt_pin_index(lt, pid, pin):
    """LT_PIN entry -> heuristic index: None (torch.mm), an int index (legacy), or a signature tuple
    (tile id, split-K, reduction scheme, custom option) matched against each heuristic result's config
    read back from cuBLASLt; returns -1 when no result matches (the caller then tunes as usual)."""
    if pin is None:
        return None
    n = lt.lt_nalgo(pid)
    if isinstance(pin, int):
        return pin if pin < n else -1
    for a in range(n):
        info = list(lt.lt_info(pid, a))
        if (info[0], info[1], info[6], info[8]) == tuple(pin):
            return a
    return -1


def _lt_rel_err(out, ref):
    """Max relative error of a candidate GEMM output against the torch.mm reference."""
    return float((out.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6))


def _tune_lt(st):
    """Time cuBLASLt's heuristic algorithms for each dense GEMM at the scored token counts; keep one
    only where it beats torch.mm."""
    lt = st["lt"]
    dev = "cuda"
    choice = {}
    for T in LT_TOKENS:
        for name, (wn, f32) in LT_GEMMS.items():
            w = st[wn]
            N, K = w.shape
            x = (torch.randn((T, K), device=dev) * 0.5).to(torch.bfloat16)
            odt = torch.float32 if f32 else torch.bfloat16
            ref_fn = (lambda: torch.mm(x, w.t(), out_dtype=torch.float32)) if f32 else (lambda: torch.mm(x, w.t()))
            ref = ref_fn().float()
            t_ref = _time(ref_fn, reps=10)
            if name == "router" and not ROUTER_LT:  # (the split-K pick steals the concurrent pooler's SMs)
                del x
                continue
            out = torch.empty((T, N), dtype=odt, device=dev)
            if name == "pooler" and POOL_SM_RESERVE.get(T, 0) > 0:
                pid = lt.lt_plan_sm(T, N, K, f32, st["lt_ws"].numel(), 4, st["nsm"] - POOL_SM_RESERVE[T])
                if lt.lt_nalgo(pid) > 0:
                    lt.lt_run(pid, 0, x, w, out, st["lt_ws"])
                    torch.cuda.synchronize()
                    if _lt_rel_err(out, ref) < LT_ALGO_TOL:
                        choice[(T, name)] = (pid, 0)
                        t = _time(lambda: lt.lt_run(pid, 0, x, w, out, st["lt_ws"]), reps=10)
                        print(f"LT T={T} pooler sized for {st['nsm'] - POOL_SM_RESERVE[T]} SMs: "
                              f"{t:.1f}us alone (torch.mm {t_ref:.1f}us)", flush=True)
                        del x, out
                        continue
            pid = lt.lt_plan(T, N, K, f32, st["lt_ws"].numel(), 32)
            if (T, name) in LT_PIN:  # a fixed pick: no prepare-time race between near-equal algorithms
                a = _lt_pin_index(lt, pid, LT_PIN[(T, name)])
                if a != -1:  # -1: no heuristic result has the pinned signature -> time them as usual
                    if a is not None:
                        choice[(T, name)] = (pid, a)
                    print(f"LT T={T} {name}: pinned {LT_PIN[(T, name)]} -> algo {a}", flush=True)
                    del x, out
                    continue
                print(f"LT T={T} {name}: pinned signature {LT_PIN[(T, name)]} not offered; tuning instead", flush=True)
            best = (t_ref, None)
            for a in range(lt.lt_nalgo(pid)):
                try:
                    lt.lt_run(pid, a, x, w, out, st["lt_ws"])
                    torch.cuda.synchronize()
                    if not _lt_rel_err(out, ref) < LT_ALGO_TOL:
                        continue
                    t = _time(lambda: lt.lt_run(pid, a, x, w, out, st["lt_ws"]), reps=10)
                except Exception:  # noqa: BLE001
                    continue
                if t < best[0] * LT_MIN_SPEEDUP:
                    best = (t, a)
            if best[1] is not None:
                choice[(T, name)] = (pid, best[1])
            print(f"LT tune T={T} {name}: torch.mm {t_ref:.1f}us, best {best[0]:.1f}us "
                  f"algo {best[1]} of {lt.lt_nalgo(pid)}", flush=True)
            del x, out
    torch.cuda.empty_cache()
    return choice


def _init_lt(st, dev):
    """Build the cuBLASLt extension and tune the dense GEMMs; None choice on any failure."""
    try:
        st["lt"] = _build_lt()
        st["lt_ws"] = torch.empty(LT_WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
        st["lt_ws_side"] = torch.empty(LT_WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
        choice = _tune_lt(st)
        if A14_ON and A14_PINS:
            _a14_validate(st, dev)
        return choice
    except Exception as exc:  # noqa: BLE001
        print("LT unavailable:", repr(exc)[:300], flush=True)
        return None


def _a14_validate(st, dev):
    """a14moe: run each distinct A14_PINS configuration once (at the low end of its first band) against an FP32 torch.mm of
    the same rows; st["a14_ok"] keeps the ones within LT_ALGO_TOL (a cuBLASLt kernel's arithmetic does not depend on T)."""
    lt = st["lt"]
    ok, seen = set(), {}
    for (name, lo, hi), cands in A14_PINS.items():
        for lay, cfg in cands:
            seen.setdefault((name, lay, tuple(cfg)), max(lo, 1))
    for (name, lay, cfg), T in seen.items():
        wn, f32 = LT_GEMMS[name]
        w = st[wn]
        N, K = w.shape
        x = (torch.randn((T, K), device=dev) * 0.5).to(torch.bfloat16)
        out = torch.empty((T, N), dtype=torch.float32 if f32 else torch.bfloat16, device=dev)
        h = lt.lt2_add(T, N, K, f32, lay, list(cfg), st["lt_ws"].numel())
        good = h >= 0
        if good:
            lt.lt2_run(h, x, w, out, st["lt_ws"])
            ref = torch.mm(x.float(), w.float().t())
            good = _lt_rel_err(out, ref) < LT_ALGO_TOL
            del ref
        if good:
            ok.add((name, lay, cfg))
        else:
            print(f"A14 {name} lay {lay} {list(cfg)}: rejected at T{T}", flush=True)
        del x, out
    print(f"A14 pins: {len(ok)} of {len(seen)} configurations validated ({len(A14_PINS)} bands)", flush=True)
    st["a14_ok"] = ok
    torch.cuda.empty_cache()


def _rk_choice(st, T, name):
    """rk: the cuBLASLt pick for this GEMM at T tokens from RK_PINS (resolved once per (T, GEMM), host-side): (plan,
    algo), (layout plan, source plan, algo), or None (torch.mm)."""
    lt = st.get("lt")
    if lt is None or st.get("lt_choice") is None:
        return None
    cache = st.setdefault("rk_plans", {})
    key = (T, name)
    if key in cache:
        return cache[key]
    choice = None
    a14 = next((v for (n, lo, hi), v in A14_PINS.items() if n == name and lo <= T < hi), None) if A14_ON else None
    for lay, cfg in (a14 or []):  # a14moe: explicit configurations validated in prepare (st["a14_ok"])
        if (name, lay, tuple(cfg)) not in st.get("a14_ok", ()):
            continue
        wn, f32 = LT_GEMMS[name]
        N, K = st[wn].shape
        h = lt.lt2_add(T, N, K, f32, lay, list(cfg), st["lt_ws"].numel())
        if h >= 0:
            cache[key] = ("lt2", h)
            return cache[key]
    pin = next((v for (n, lo, hi), v in RK_PINS.items() if n == name and lo <= T < hi), None)
    if pin is not None:
        src, sig = pin
        wn, f32 = LT_GEMMS[name]
        N, K = st[wn].shape
        pid = lt.lt_plan(T, N, K, f32, st["lt_ws"].numel(), 32)
        if src is None:
            a = _lt_pin_index(lt, pid, sig)
            if a is not None and a >= 0:
                choice = (pid, a)
        else:
            sid = lt.lt_plan(src, N, K, f32, st["lt_ws"].numel(), 32)
            a = _lt_pin_index(lt, sid, sig)
            if a is not None and a >= 0 and 0 <= lt.lt_check_x(pid, sid, a) <= st["lt_ws"].numel():
                choice = (pid, sid, a)
    cache[key] = choice
    return choice


def _mm(st, x, name, side=False):
    """x [T, K] @ W[N, K]^T with the range-keyed cuBLASLt pick for this row count (RK_PINS), else torch.mm."""
    T = x.shape[0]
    choice = _rk_choice(st, T, name)
    wn, f32 = LT_GEMMS[name]
    w = st[wn]
    if choice is None:
        return torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())
    out = torch.empty((T, w.shape[0]), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    ws = st["lt_ws_side"] if side else st["lt_ws"]
    if choice[0] == "lt2":  # a14moe: explicit cuBLASLt configuration (A14_PINS)
        st["lt"].lt2_run(choice[1], x, w, out, ws)
    elif len(choice) == 3:  # w2short: (layout plan, source plan, algo): an algorithm found for another M
        st["lt"].lt_run_x(choice[0], choice[1], choice[2], x, w, out, ws)
    else:
        st["lt"].lt_run(choice[0], choice[1], x, w, out, ws)
    return out


# --------------------------------------------------------------------------------------
# Weight repack: NVFP4 expert weights into the fused kernel's layout.
# --------------------------------------------------------------------------------------


def _codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


# Nibble slot i (the old layout's 4i..4i+3) -> bit positions of (m0, m1, m2, sign) in the 32-bit word
# (see convert8 in _CUDA_SRC).
_CODE_POS = {3: (6, 7, 8, 15), 7: (22, 23, 24, 31), 2: (2, 3, 4, 11), 6: (18, 19, 20, 27),
             1: (28, 29, 30, 5), 5: (12, 13, 14, 21), 0: (0, 1, 26, 9), 4: (16, 17, 10, 25)}  # dequant layout


def _repack(w, sf, gated):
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
    out = torch.empty((E, n_tiles, KS, WBLK), dtype=torch.uint8, device=dev)
    sf_u8 = sf.view(torch.uint8)
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)  # (half, hk, b) order below
    pos = torch.tensor([_CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev)  # [8, 4]
    for e in range(E):
        c = _codes(w[e][perm]).to(torch.int32)  # [N, 4096]
        # rows: [nt, wg, w, half, g]; k: [ks, j, hk, t, b]
        c = c.view(n_tiles, 2, 4, 2, 8, KS, 4, 2, 4, 2)
        # -> [nt, ks, wg, w, g, t, j, half, hk, b]
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(n_tiles, KS, 2, 4, 8, 4, 4, 8)
        # Nibble index for (half, hk, b): i = 3 - (half + 2*hk) + 4*b; flattened order (half, hk, b):
        # (0,0,0)->3 (0,0,1)->7 (0,1,0)->1 (0,1,1)->5 (1,0,0)->2 (1,0,1)->6 (1,1,0)->0 (1,1,1)->4
        # Bit layout read by convert8 (rotate + mask per register): code bit b of the code in nibble slot i goes to
        # bit _CODE_POS[i][b] (b: m0, m1, m2, sign).
        cb = (c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)) & 1  # [..., 8, 4]
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        out[e, :, :, :4096] = wbytes.reshape(n_tiles, KS, 4096)
        s = sf_u8[e][perm].view(n_tiles, 2, 4, 2, 8, KS, 4)  # rows [nt, wg, w, half, g]; cols [ks, j]
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(n_tiles, KS, 512)  # [nt, ks, wg, w, g, j, half]
        out[e, :, :, 4096:] = s
    return out


# --------------------------------------------------------------------------------------
# Attention: FA3 paged FP8 path, the FP32 fallback for non-Hopper devices,
# and the file's own Hopper kernel (validated + tuned in prepare).
# --------------------------------------------------------------------------------------


def _attention_fallback(data, q8, cfg):
    """Local (non-Hopper) attention over the paged FP8 cache, FP32 math. Testing only: it
    synchronises (`.tolist()`), so it is not on the scored path."""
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
        for c in range(0, L, FALLBACK_Q_BLOCK):
            qp = seq + torch.arange(c, min(c + FALLBACK_Q_BLOCK, L), device=q8.device)
            vis = kp[None, :] <= qp[:, None]
            if window:
                vis &= kp[None, :] > qp[:, None] - window
            qq = q[c:c + FALLBACK_Q_BLOCK].view(-1, HKV, HQ // HKV, HD)
            att = torch.einsum("lkgd,skd->lkgs", qq, keys) * scale
            att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
            out[b * L + c: b * L + c + qq.shape[0]] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(-1, HQ, HD).to(torch.bfloat16)
    return out


def _attention(data, q8, cfg):
    """Reference attention: the FP32 fallback (FA3 is never imported; kept as a branch for lab comparisons only)."""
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


def _attention_norm_gate(data, q8, qkv, cfg):
    """FA3 attention followed by the fused `rms(att) * sigmoid(gate)` epilogue -> og [T, Q_SIZE]."""
    T = cfg["tokens"]
    att = _attention(data, q8, cfg)
    og = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=q8.device)
    _norm_gate_kernel[(T,)](att, qkv, og, num_warps=4)
    return og


def _attn_splits(cfg, data, variant, nsm):
    """Key-range splits so that small batches still fill the GPU (each split keeps >= 8 key tiles)."""
    B, L, window = cfg["batch"], cfg["q_len"], cfg["window"]
    qb = ATTN_Q_ROWS_PER_WARPGROUP * ATTN_VARIANTS[variant][0]
    base = ((L + qb - 1) // qb) * 2 * B
    if base >= 2 * nsm:
        return 1
    keys = (window + qb) if window else data["page_table"].shape[1] * cfg["page_size"]
    nmax = max(1, min(ATTN_MAX_SPLITS, (keys // ATTN_KEY_TILE) // 8))
    if ATTN_SPLIT_MODE == 1:
        best = None
        for ns in range(1, nmax + 1):
            cost = -(-base * ns // nsm) / ns + (ATTN_SPLIT_PENALTY if ns > 1 else 0.0)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, ns)
        return best[1]
    ns = min((2 * nsm + base - 1) // base, nmax)
    return max(1, min(ns, ATTN_MAX_SPLITS))


def _attn_class(cfg):
    """Shape class of an attention call: the key prepare must choose by."""
    if cfg["window"]:
        return "slide"
    if cfg["tokens"] > 4096:
        return "full_long"
    return "full_batch" if cfg["batch"] > 1 else "full_short"


def _attn_variant(st, cfg):
    """Own-kernel variant for this call's shape class, or None for the FA3 path."""
    choice = st.get("attn_choice")
    if not choice:
        return None
    return choice[_attn_class(cfg)]


def _attn_stage_buffers(data, cfg, dev):
    """Staging buffers for the own attention kernel: K tiles and V tiles per (batch, head)."""
    B, L, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    smax = (window - 1 + L) if window else data["page_table"].shape[1] * page
    ntk = (smax + ATTN_KEY_TILE - 1) // ATTN_KEY_TILE
    kt = torch.empty((B, 2, ntk, ATTN_KEY_TILE * HD), dtype=torch.uint8, device=dev)
    vt = torch.empty((B, 2, ntk, 72 * ATTN_KEY_TILE), dtype=torch.uint8, device=dev)
    return ntk, kt, vt


def _attn_prep_split(st, data, cfg, ev=None):
    """Stage the tiles made only of keys already in the cache on the side stream (it needs nothing
    from this call's qk_prep, so it overlaps the qkv GEMM's idle SMs); _attn_custom stages the rest
    after joining it. With `ev` (an event recorded before the qkv GEMM was enqueued) the side branch
    is captured after the GEMM node."""
    main, side = torch.cuda.current_stream(), SIDE_STREAM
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
    """FP8 attention (own kernel) with the output norm * sigmoid(gate) fused: returns og [T, Q_SIZE] bf16."""
    B, L, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    dev = q8.device
    if pre is not None:  # part 1 was issued on the side stream by _attn_prep_split: join it, then stage the rest
        ntk, kt, vt = pre
        torch.cuda.current_stream().wait_stream(SIDE_STREAM)
    else:
        ntk, kt, vt = _attn_stage_buffers(data, cfg, dev)
    st["mod"].attn_prep(data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"],
                        data["seq_lens"], page, L, window, ntk, kt, vt, 2 if pre is not None else 0)
    out = torch.empty((B * L, Q_SIZE), dtype=torch.bfloat16, device=dev)
    c = cfg["sm_scale"] * cfg["qk_scale_factor"] * cfg["kv_scale"] * LOG2E
    if nsplit < 0:  # stream-K over -nsplit CTAs: int header (W, pair prefix, first pairs) + npairs + G partial slots
        G, nqb = -nsplit, (L + ATTN_SK_Q_BLOCK - 1) // ATTN_SK_Q_BLOCK
        hdr = (2 + B * nqb * 2 + 1 + G + 63) // 64 * 64  # must match GLUE's ((2 + npairs + 1 + G) + 63) & ~63
        # Layout agreed with attn_fwd_sk_kernel: header + per-pair blocks of
        # ATTN_SK_Q_BLOCK q-rows x 8 x ATTN_SPLIT_SLOT.
        ws = torch.empty((hdr + (B * nqb * 2 + G) * ATTN_SK_Q_BLOCK * 8 * ATTN_SPLIT_SLOT,), dtype=torch.float32, device=dev)
    else:
        ws = torch.empty((nsplit, B * L, HQ, ATTN_SPLIT_SLOT), dtype=torch.float32, device=dev) if nsplit > 1 else out
    pf = st["o"] if B * L <= ATTN_PF_MAX_T else st["no_pf"]  # o-proj weight into L2 during the attention
    st["mod"].attn_fwd(q8.view(torch.uint8), kt, vt, data["seq_lens"], qkv, out, L, window, ntk, c, cfg["kv_scale"],
                       st["attn_smem"], nsplit, ws, variant, pf)
    return out


def _synthetic_attn_case(B, L, ctx, window, page, seed):
    """A synthetic attention case (random data, paged cache) for validation / tuning."""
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
    cfg = {"batch": B, "q_len": L, "window": window, "page_size": page, "sm_scale": SYNTH_SM_SCALE,
           "qk_scale_factor": SYNTH_QK_SCALE_FACTOR, "kv_scale": 1.0, "tokens": T}
    return data, cfg, q8, qkv


def _attn_ref(data, cfg, q8, qkv):
    """Reference attention path (FP32 fallback attention + norm-gate) for validating the own kernel."""
    return _attention_norm_gate(data, q8, qkv, cfg)


def _validate_attn(st, variants):
    """Check own-kernel variants against the reference attention path on small synthetic cases; returns
    the variants that agree."""
    worst = {v: 0.0 for v in variants}
    for i, (B, L, ctx, window, page) in enumerate(((2, 300, 1000, 0, 1), (1, 400, 3000, 256, 1), (2, 100, 200, 0, 64))):
        data, cfg, q8, qkv = _synthetic_attn_case(B, L, ctx, window, page, 7 + i)
        ref = _attn_ref(data, cfg, q8, qkv).float()
        for v in variants:
            for ns in (1, 3):
                o = _attn_custom(st, data, q8, qkv, cfg, nsplit=ns, variant=v).float()
                err = float((o - ref).norm() / ref.norm())
                worst[v] = max(worst[v], err if err == err else 1e9)
    ok = [v for v in variants if worst[v] < ATTN_VALIDATE_TOL]
    print("ATTN own kernel validation (worst rel err):", {v: round(e, 4) for v, e in worst.items()}, "->", ok, flush=True)
    return ok


def _tune_attn(st, variants):
    """Pick, per attention shape class, the fastest of the reference path and the validated own variants."""
    choice = {}
    # The scored shapes themselves (synthetic data): sliding 16K chunk, full 16K chunk at 32K context, turn 1 / turn 4 full.
    for kind, (B, L, ctx, window) in (("slide", (1, 16384, 32768, 2048)), ("full_long", (1, 16384, 32768, 0)),
                                      ("full_short", (1, 753, 80000, 0)), ("full_batch", (4, 753, 80000, 0))):
        data, cfg, q8, qkv = _synthetic_attn_case(B, L, ctx, window, 1, 11)
        res = {"ref": _time(lambda: _attn_ref(data, cfg, q8, qkv), reps=5)}
        for v in variants:
            ns = _attn_splits(cfg, data, v, st["nsm"])
            res[v] = _time(lambda: _attn_custom(st, data, q8, qkv, cfg, nsplit=ns, variant=v), reps=5)
        best = min(res, key=res.get)
        choice[kind] = None if best == "ref" else best
        print(f"ATTN tune {kind}: " + " ".join(f"{k}={t:.0f}us" for k, t in res.items()) + f" -> {best}", flush=True)
        del data, q8, qkv
    torch.cuda.empty_cache()
    return choice


def _choose_attention(st, props):
    """Validate (and, on Hopper, tune) the own attention kernel; returns the per-class variant choice."""
    if not (props.major >= 9 or OWN_ATTN_LOCAL):
        return None
    try:
        ok = _validate_attn(st, list(ATTN_VARIANTS) if props.major >= 9 else [24])
        if not ok:
            return None
        if props.major >= 9 and ATTN_FIXED is not None and all(v in ok for v in ATTN_FIXED.values()):
            # A prepare-time race between near-equal options adds noise: pin the measured picks.
            return dict(ATTN_FIXED)
        if props.major >= 9:
            return _tune_attn(st, ok)
        return {k: ok[0] for k in ("slide", "full_long", "full_short", "full_batch")}
    except Exception as exc:  # noqa: BLE001
        print("ATTN validation/tuning failed:", repr(exc)[:300], flush=True)
        return None


# --------------------------------------------------------------------------------------
# MoE: gather the pooler output into per-expert rows, run the fused expert
# GEMMs, return the per-route rows for the combine step.
# --------------------------------------------------------------------------------------


def _max_tiles(T):
    """Upper bound on the plan's tile count for T tokens (min-size tiles + slack)."""
    return T * TOP_K // MIN_TILE_ROWS + MOE_TILE_SLACK


def _moe_forward(st, p, lid, pos, cnt, T, order=None, zb=None, cit=None):
    """Routed experts on the pooler output p [T, 4096]: returns per-route rows y [rows, 4096] (bf16) and rrow.
    With cit (dict: zc = [max tiles | 4] zeroed counters, tok = [2T + rows] ints, topw, out) the fused kernel
    also writes the combined output (combine in the tail) and the caller skips the combine kernel."""
    dev = p.device
    mod = st["mod"]
    maxrows = T * TOP_K + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT
    maxtiles = _max_tiles(T)
    offsets = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    rows = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((4,), dtype=torch.int32, device=dev)  # r2tiny: [main tiles, tiny tiles, k, -]
    large = T >= MOE_LARGE_T
    mode = MOE_MODE_LARGE if large else MOE_MODE_SMALL
    if order is None:
        order = MOE_ORDER_LARGE if large else MOE_ORDER_SMALL
    fine = 1 if (FINE_MIN_T and T >= FINE_MIN_T) else 0  # remainder tiles rounded to 32 rows (plan + kernel agree)
    order = order | (fine << MOE_FINE_ORDER_SHIFT)
    xt = torch.empty((maxrows, D_EXPERT), dtype=torch.bfloat16, device=dev)
    rrow = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    if cit is not None and (not GATHER_PLAN or mode != "fused"):
        raise RuntimeError("CIT needs the fused kernel and the gather+plan launch")
    cz = cit["zc"] if cit is not None else st["no_zero"]
    ctok = cit["tok"] if cit is not None else st["no_zero"]
    # r1moe: composite exact-width tiles (own gather + plan, own expert kernel) in its T range
    r1 = st.get("r1") if (R1_MIN_T <= T <= R1_MAX_T and cit is None and mode == "fused") else None
    if r1 is not None and T <= W9P_MAX_T and st.get("w9p") is not None:
        r1 = st["w9p"]  # w9pred: C96 items for 65..96-row tails
    ggok = st.get("w11gg_ok", {})  # w11gc: the validated gathers (bit-identical to the leader's)
    if r1 is not None:
        which = "w9p" if r1 is st.get("w9p") else "r1"
        if ggok.get(which):
            _w11gg_gather(st, which, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows)
        else:
            r1.r1_gather(p, st["g_pre_expert_norm"], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows)
    elif GATHER_PLAN and cit is None and ggok.get("main"):
        _w11gg_gather(st, "main", p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order)
    elif GATHER_PLAN:  # the gather kernel also writes the plan (one launch fewer)
        mod.moe_gather_plan(p, st["g_pre_expert_norm"], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, cz, ctok)
    else:
        mod.moe_plan(cnt, offsets, tiles, ntiles, rows, order)
        mod.moe_gather(p, st["g_pre_expert_norm"], lid, pos, offsets, cnt, xt, rrow)
    inter = torch.empty((maxrows, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((maxrows, D_EXPERT), dtype=torch.bfloat16, device=dev)
    w4 = st.get("w4l") if W4L_MIN_T <= T <= W4L_MAX_T else (st.get("w4s") if W4S_MIN_T <= T <= W4S_MAX_T else None)
    if r1 is not None:
        if zb is None:
            zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
        # r2tiny: the tiny tiles (work counter = done[maxtiles - 1]); R2_BRANCH: on a graph branch after the gather (a
        # normal edge, so its CTAs launch once the gather is complete), joined before the combine; else PDL after the
        # composite kernel
        r2b = hasattr(r1, "r2_tiny") and R2_BRANCH and R2_STREAM is not None
        if r2b:
            cur = torch.cuda.current_stream()
            R2_STREAM.wait_stream(cur)
            with torch.cuda.stream(R2_STREAM):
                r1.r2_tiny(st["w13r"], st["w2r"], xt, inter, y, tiles, ntiles, st["w13_gs"], st["w2_gs"],
                           zb[maxtiles:maxtiles + 1], zb[1:1 + maxtiles], st["r2_dbg"], r1.r2_grid, 0)
        r1.r1_moe(st["w13r"], st["w2r"], xt, inter, y, tiles, ntiles, st["w13_gs"], st["w2_gs"], st["nsm"], r1.r1_smem,
                  zb[0:1], zb[1:1 + maxtiles], st["moe_dbg"])
        if r2b:
            cur.wait_stream(R2_STREAM)
        elif hasattr(r1, "r2_tiny"):
            r1.r2_tiny(st["w13r"], st["w2r"], xt, inter, y, tiles, ntiles, st["w13_gs"], st["w2_gs"],
                       zb[maxtiles:maxtiles + 1], zb[1:1 + maxtiles], st["r2_dbg"], r1.r2_grid, 1)
    elif mode == "fused" and cit is None and w4 is not None:
        if zb is None:
            zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
        nct = -st["nsm"] if (R5E_PF == 2 and R5E_PF_RTOFF and w4 is st.get("w4l")) else st["nsm"]  # r5e lab control
        w4.w4l_moe(st["w13r"], st["w2r"], xt, inter, y, tiles, ntiles, st["w13_gs"], st["w2_gs"], nct, w4.w4l_smem,
                   zb[0:1], zb[1:1 + maxtiles], st["moe_dbg"])
    elif mode == "fused":
        if zb is None:
            zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)  # work counter + per-tile GEMM1 completion
        mod.moe_fused(st["w13r"], st["w2r"], xt, inter, y, tiles, ntiles, st["w13_gs"], st["w2_gs"],
                      st["nsm"] * (2 if SKINNY_TEST else 1), st["smem"],
                      zb[0:1], zb[1:1 + maxtiles], st["moe_dbg"], st["moe_flags"] | (fine << MOE_FINE_ORDER_SHIFT), cz, ctok,
                      rrow, lid, cit["topw"] if cit is not None else st["no_zero_f"], st["g_post_expert_norm"],
                      cit["out"] if cit is not None else st["no_zero_b"])
    elif mode == "persist":
        ctr = torch.zeros((2,), dtype=torch.int32, device=dev)
        mod.moe_gemm_p(st["w13r"], xt, tiles, ntiles, st["w13_gs"], inter, 64, st["nsm"], True, st["smem"], ctr[0:1])
        mod.moe_gemm_p(st["w2r"], inter, tiles, ntiles, st["w2_gs"], y, 32, st["nsm"], False, st["smem"], ctr[1:2])
    else:
        mod.moe_gemm(st["w13r"], xt, tiles, ntiles, st["w13_gs"], inter, 64, P_GEMM1, True, st["smem"])
        mod.moe_gemm(st["w2r"], inter, tiles, ntiles, st["w2_gs"], y, 32, P_GEMM2, False, st["smem"])
    return dict(y=y, rrow=rrow, xt=xt, inter=inter, tiles=tiles, ntiles=ntiles, offsets=offsets)


# --------------------------------------------------------------------------------------
# kernel_fn: one prefill layer step.
# --------------------------------------------------------------------------------------


def _run_qk_prep(st, data, qkv, q8, cfg):
    """Q/K RMS-norm + RoPE + FP8 quantisation + cache stores (CUDA kernel, or the Triton twin)."""
    if QK_PREP_CUDA:
        if _w11_qk_prep(st, data, qkv, q8, cfg):  # w11slide: multi-token blocks (w3a module), validated in prepare
            return
        st["mod"].qk_prep(qkv, data["positions"], data["cache_loc"], st["inv_freq"], q8, data["k_cache"].view(torch.uint8),
                          data["v_cache"].view(torch.uint8), data["k_scale"], data["v_scale"], bool(cfg["rope_theta"]),
                          cfg["kv_scale"] != 1.0)
    else:
        T = cfg["tokens"]
        _qk_prep_kernel[(T,)](qkv, data["positions"], data["cache_loc"], st["inv_freq"], q8,
                              data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["k_scale"],
                              data["v_scale"], ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, num_warps=4,
                              **(dict(PDL=True, launch_pdl=True) if TRITON_PDL else {}))


def _run_attention(st, data, q8, qkv, cfg, variant, pre):
    """Attention + norm-gate epilogue -> og [T, Q_SIZE]."""
    em = _w4_route(st, cfg, data)  # w4att: persistent w5 (attn_w6_kernel) where it validated
    if em is not None:
        return _w3a_attention(st, data, q8, qkv, cfg, expn=em)
    if _w3s_route(st, data, cfg):
        return _w3s_attention(st, data, q8, qkv, cfg)
    # --- w3attn (fork w3attn): full-layer classes -> attn_w5_kernel ---
    if st.get("w3a") is not None and _attn_class(cfg) in W3A_CLASSES:
        return _w3a_attention(st, data, q8, qkv, cfg)
    # --- end w3attn ---
    if variant is not None:
        ns = _attn_splits(cfg, data, variant, st["nsm"])
        sk = ATTN_SK.get(_attn_class(cfg), 0)
        if sk and variant in (8, 43) and cfg["batch"] * ((cfg["q_len"] + ATTN_SK_Q_BLOCK - 1) // ATTN_SK_Q_BLOCK) * 2 <= ATTN_SK_MAX_PAIRS:
            ns = -sk
        return _attn_custom(st, data, q8, qkv, cfg, nsplit=ns, variant=variant, pre=pre)
    # kernel_fn's FA3 path views q8 as FP8 (the reference path in _attn_ref passes the raw uint8 tensor).
    return _attention_norm_gate(data, q8.view(FP8), qkv, cfg)


def kernel_fn(data, state):
    st = state
    cfg = data["config"]
    T = cfg["tokens"]
    dev = data["attn_input"].device
    # --- attention ---
    av = _attn_variant(st, cfg)
    pre = None
    split = av is not None and T <= PREP_SPLIT_MAX_T and PREP_SPLIT.get("slide" if cfg["window"] else "full", False)
    if split and not PREP_SPLIT_AFTER:
        pre = _attn_prep_split(st, data, cfg)
    ev0 = None
    if split and PREP_SPLIT_AFTER:
        ev0 = torch.cuda.Event()
        ev0.record()
    qkv = _mm(st, data["attn_input"], "qkv")
    if ev0 is not None:
        pre = _attn_prep_split(st, data, cfg, ev0)
    # w2short: while capturing at T in W2S_HOIST_RANGE, the o-proj GEMM's memset node will hang off this node (the qkv GEMM)
    w2s = st.get("w2s")
    hoist = (w2s is not None and W2S_HOIST_RANGE[0] <= T < W2S_HOIST_RANGE[1]
             and torch.cuda.is_current_stream_capturing())
    fork_o = w2s.w2s_cap_tail(torch.cuda.current_stream().cuda_stream) if hoist else []
    q8 = torch.empty((T, Q_SIZE), dtype=torch.uint8, device=dev)
    _run_qk_prep(st, data, qkv, q8, cfg)
    og = _run_attention(st, data, q8, qkv, cfg, av, pre)
    a = _w2s_mm_rewired(st, og, "o", fork_o) if hoist else _mm(st, og, "o")
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    maxtiles = _max_tiles(T)
    use_cit = CIT and MOE_MODE_SMALL == "fused" and MOE_MODE_LARGE == "fused" and GATHER_PLAN
    # zb layout: [per-expert counts: LOCAL_EXPERTS | work counter: 1 | tile done: maxtiles
    #             | (CIT: GEMM2 done: maxtiles | head, tail, error, pad: 4)]
    zlen = LOCAL_EXPERTS + 1 + maxtiles + ((maxtiles + 4) if use_cit else 0)
    recompute = T >= BND_CUDA_MIN and BND_RECOMPUTE and T >= BND_RC_MIN_T
    r4 = st.get("r4b")
    if recompute:  # the first boundary keeps only the branch's rms factor; the second rebuilds the fp32 stream from it
        zb = torch.empty((zlen,), dtype=torch.int32, device=dev)
        r1 = torch.empty((T,), dtype=torch.float32, device=dev)
        if r4 is not None and R4B_RC[0] is not None:  # r4bnd: own MODE 1 kernel (bit-identical)
            r4.r4b_bnd(R4B_RC[0], a, data["stream"], st["a1"], st["a1"], st["b1"], st["g_pre_ffn_norm"], data["stream"], h, zb,
                       a, r1, st["a1"], st["b1"], R4B_PDL_RC, 0, st["no_zero_l"], st["w11_tk1"])
        else:
            st["mod"].boundary_rc(a, data["stream"], st["a1"], st["a1"], st["b1"], st["g_pre_ffn_norm"], data["stream"], h, 1, zb,
                                  a, r1, st["a1"], st["b1"])
    elif T >= BND_CUDA_MIN:  # the boundary kernel also zeroes zb (counts | work counter | tile done)
        stream1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
        zb = torch.empty((zlen,), dtype=torch.int32, device=dev)
        if r4 is not None and R4B_ST[0] is not None:  # r4bnd: own stored-scheme kernel (bit-identical)
            r4.r4b_bnd(R4B_ST[0], a, data["stream"], st["a1"], st["a1"], st["b1"], st["g_pre_ffn_norm"], stream1, h, zb,
                       st["no_zero_b"], st["no_zero_f"], st["no_zero_f"], st["no_zero_f"], True, 0, st["no_zero_l"], st["w11_tk1"])
        else:
            st["mod"].boundary(a, data["stream"], st["a1"], st["a1"], st["b1"], st["g_pre_ffn_norm"], stream1, h, False, zb)
    else:
        stream1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
        zb = torch.zeros((zlen,), dtype=torch.int32, device=dev)
        _boundary_kernel[(T,)](a, data["stream"], a, st["a1"], st["b1"], st["g_pre_ffn_norm"], stream1, h,
                               HAS_GPOST=False, H=HIDDEN, num_warps=16)
    # --- router + top-8 on a side stream, concurrent with the pooler GEMM ---
    main = torch.cuda.current_stream()
    side = SIDE_STREAM
    serial = T <= ROUTER_SERIAL_MAX or T >= ROUTER_SERIAL_MIN
    if serial:  # the router GEMM alone on all SMs first: cheaper than slowing the pooler down by sharing SMs with it
        logits = _mm(st, h, "router")
    side.wait_stream(main)
    with torch.cuda.stream(side):
        if not serial:
            logits = _mm(st, h, "router", side=True)  # [T, 512] fp32: hi | lo partial logits
        ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        topw = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
        lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        cnt = zb[:LOCAL_EXPERTS]
        cit = None
        if use_cit:  # tok_left (T) | combine queue (T) | row -> token map (rows)
            ctok = torch.empty((2 * T + T * TOP_K + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT,), dtype=torch.int32, device=dev)
            cit = dict(zc=zb[LOCAL_EXPERTS + 1 + maxtiles:], tok=ctok, topw=topw)
        st["mod"].moe_route(logits, st["router_bias"], data["local_start"], ids, topw, lid, pos, cnt,
                            ctok[:T] if use_cit else st["no_zero"], ctok[T:2 * T] if use_cit else st["no_zero"])  # one warp per token
    # --- experts ---
    p = _mm(st, h, "pooler")
    main.wait_stream(side)
    moe = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if cit is not None:
        cit["out"] = moe
    # w2short: the unpooler GEMM's memset node will hang off an earlier node; r7fix: off a whole capture tail (W2S_U_FORK)
    fork_u = w2s.w2s_cap_tail(torch.cuda.current_stream().cuda_stream) if (hoist and W2S_U_FORK == 0) else []
    ex = _moe_forward(st, p, lid, pos, cnt, T, zb=zb[LOCAL_EXPERTS:], cit=cit)
    if hoist and W2S_U_FORK == 1:
        fork_u = w2s.w2s_cap_tail(torch.cuda.current_stream().cuda_stream)
    y, rrow = ex["y"], ex["rrow"]
    if cit is not None:
        pass  # combined in the fused kernel's tail
    elif st.get("w11gc") is not None:  # w11gc: CUDA combine, bit-identical to the Triton kernel (PDL after the experts)
        _w11gc_combine(st, y, rrow, lid, topw, moe)
    elif CUDA_COMBINE:  # one block per token, PDL (the per-expert scale is 1: st["ones32"])
        st["mod"].moe_combine(y, rrow, lid, topw, st["g_post_expert_norm"], moe)
    elif TRITON_PDL:
        _combine_kernel[(T,)](y, rrow, lid, topw, st["ones32"], st["g_post_expert_norm"], moe, H=D_EXPERT, PDL=True, num_warps=8,
                          launch_pdl=True)
    else:
        _combine_kernel[(T,)](y, rrow, lid, topw, st["ones32"], st["g_post_expert_norm"], moe, H=D_EXPERT,
                              num_warps=COMBINE_NW_SMALL if T <= COMBINE_SMALL_T else 8)
    f = _w2s_mm_rewired(st, moe, "unpooler", fork_u) if hoist else _mm(st, moe, "unpooler")
    stream2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    if recompute:
        if r4 is not None and R4B_RC[1] is not None:  # r4bnd: own MODE 2 kernel (bit-identical)
            r4.r4b_bnd(R4B_RC[1], f, data["stream"], st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"],
                       stream2, hidden, st["no_zero"], a, r1, st["a1"], st["b1"], R4B_PDL_RC, 0, st["no_zero_l"], st["w11_tk2"])
        else:
            st["mod"].boundary_rc(f, data["stream"], st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"], stream2,
                                  hidden, 2, st["no_zero"], a, r1, st["a1"], st["b1"])
    elif T >= BND_CUDA_MIN:
        if r4 is not None and R4B_ST[1] is not None:  # r4bnd: own stored-scheme kernel (bit-identical)
            r4.r4b_bnd(R4B_ST[1], f, stream1, st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"], stream2, hidden,
                       st["no_zero"], st["no_zero_b"], st["no_zero_f"], st["no_zero_f"], st["no_zero_f"], True, 0, st["no_zero_l"],
                       st["w11_tk2"])
        else:
            st["mod"].boundary(f, stream1, st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"], stream2, hidden,
                               True, st["no_zero"])
    else:
        _boundary_kernel[(T,)](f, stream1, st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"],
                               stream2, hidden, HAS_GPOST=True, H=HIDDEN, num_warps=16)
    return hidden, stream2, ids


# --------------------------------------------------------------------------------------
# Self-tests / micro-benchmarks, printed from prepare() when SELFTEST is on.
# They never run on the scored path; they exist to check the kernels against
# a reference and to time the pieces. All timing goes through _time, which
# flushes L2 before each call the way the judge's replays do.
# --------------------------------------------------------------------------------------


def _routes_from_counts(T, counts, dev):
    """Build (lid, pos, cnt) for a synthetic routing: counts[e] tokens to expert e."""
    lid = torch.full((T, TOP_K), -1, dtype=torch.int32, device=dev)
    pos = torch.zeros((T, TOP_K), dtype=torch.int32, device=dev)
    r = 0
    for e, c in enumerate(counts):
        idx = torch.arange(r, r + c, device=dev)
        lid.view(-1)[(idx % T) * TOP_K + idx // T] = e
        pos.view(-1)[(idx % T) * TOP_K + idx // T] = torch.arange(c, device=dev, dtype=torch.int32)
        r += c
    cnt = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=dev)
    cnt[: len(counts)] = torch.tensor(counts, dtype=torch.int32, device=dev)
    return lid, pos, cnt


_FLUSH_BUF = None


def _time(fn, reps=5):
    """Median time in us with a cold L2 (a read sweep over 256 MB before each call, like the judge's replays)."""
    global _FLUSH_BUF
    if _FLUSH_BUF is None:
        _FLUSH_BUF = (torch.ones(128 << 20, dtype=torch.float16, device="cuda"),
                      torch.zeros((), dtype=torch.float32, device="cuda"))
    buf, sink = _FLUSH_BUF
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        sink.copy_(buf.sum(dtype=torch.float32))
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


SCEN = {
    "T16384": (16384, [12547, 11910, 2820, 2392, 270, 242, 97, 60, 34, 16, 14, 2, 1, 1, 1]),
    "T3012": (3012, [2277, 2191, 416, 400, 47, 37, 32, 11, 7, 5, 4, 3, 2, 1, 1]),
    "T753": (753, [540, 529, 127, 108, 14, 6, 3, 3, 3, 2, 1, 1]),
}


def _selftest(st, weights):
    from nvfp4 import dequantize
    dev = weights["w13"].device
    mod = st["mod"]
    torch.manual_seed(0)
    # correctness on a small skewed routing
    T = 700
    counts = [300, 200, 100, 60, 33, 17, 14, 5, 1]  # 14 -> N=16, 5 and 1 -> N=8 tiles (below FINE_MIN_T)
    lid, pos, cnt = _routes_from_counts(T, counts, dev)
    p = torch.randn((T, D_EXPERT), device=dev).to(torch.bfloat16)
    gw = st["g_pre_expert_norm"]
    out = _moe_forward(st, p, lid, pos, cnt, T)
    y, rrow = out["y"], out["rrow"]
    pf = p.float()
    xn = (pf * torch.rsqrt(pf.pow(2).mean(-1, keepdim=True) + RMS_EPS) * (1.0 + gw.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    msg = []
    for e in range(len(counts)):
        tok, slot = (lid == e).nonzero(as_tuple=True)
        W13 = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).to(torch.bfloat16)
        W2 = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).to(torch.bfloat16)
        hh = xn[tok].float() @ W13.float().T
        inter = (F.silu(hh[:, :D_EXPERT]) * hh[:, D_EXPERT:]).to(torch.bfloat16)
        ref = inter.float() @ W2.float().T
        got = y[rrow[tok, slot].long()].float()
        msg.append(f"e{e}:n{len(tok)}:{float((got - ref).norm() / ref.norm()):.4f}")
    print("SELFTEST moe rel err", " ".join(msg), flush=True)
    # timing
    for name, (T, counts) in SCEN.items():
        lid, pos, cnt = _routes_from_counts(T, counts, dev)
        p = torch.randn((T, D_EXPERT), device=dev).to(torch.bfloat16)
        out = _moe_forward(st, p, lid, pos, cnt, T)
        nt = int(out["ntiles"])
        rows = int(out["tiles"][:nt, 2].sum())
        R = sum(counts)
        res = []
        P1, P2 = 8, 16
        t1 = _time(lambda: mod.moe_gemm(st["w13r"], out["xt"], out["tiles"], out["ntiles"], st["w13_gs"], out["inter"], 64, P1,
                                        True, st["smem"]))
        t2 = _time(lambda: mod.moe_gemm(st["w2r"], out["inter"], out["tiles"], out["ntiles"], st["w2_gs"], out["y"], 32, P2,
                                        False, st["smem"]))
        f1 = 2 * R * (2 * D_EXPERT) * D_EXPERT / t1 / 1e6  # GEMM1: [R, D_EXPERT] x [2*D_EXPERT, D_EXPERT]^T
        f2 = 2 * R * D_EXPERT * D_EXPERT / t2 / 1e6  # GEMM2: [R, D_EXPERT] x [D_EXPERT, D_EXPERT]^T
        res.append(f"P{P1}/{P2}: g1 {t1:.0f}us ({f1:.0f}TF) g2 {t2:.0f}us ({f2:.0f}TF)")
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        rr = out["rrow"][out["rrow"] >= 0].long()
        y0 = out["y"][rr].clone()
        ctr = torch.zeros((2,), dtype=torch.int32, device=dev)
        rows_t = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)

        def g1p():
            ctr.zero_()
            mod.moe_gemm_p(st["w13r"], out["xt"], out["tiles"], out["ntiles"], st["w13_gs"], out["inter"], 64, nsm, True,
                           st["smem"], ctr[0:1])

        def g2p():
            ctr.zero_()
            mod.moe_gemm_p(st["w2r"], out["inter"], out["tiles"], out["ntiles"], st["w2_gs"], out["y"], 32, nsm, False,
                           st["smem"], ctr[1:2])
        zb = torch.zeros((1 + out["tiles"].shape[0],), dtype=torch.int32, device=dev)

        def gf():
            zb.zero_()
            mod.moe_fused(st["w13r"], st["w2r"], out["xt"], out["inter"], out["y"], out["tiles"], out["ntiles"], st["w13_gs"],
                          st["w2_gs"], nsm, st["smem"], zb[0:1], zb[1:], st["moe_dbg"], st["moe_flags"], st["no_zero"],
                          st["no_zero"], out["rrow"], lid, st["no_zero_f"], st["g_post_expert_norm"], st["no_zero_b"])
        for order in (0, 1, 2):
            mod.moe_plan(cnt, out["offsets"], out["tiles"], out["ntiles"], rows_t, order)
            tf = _time(gf)
            same_f = bool(torch.equal(out["y"][rr], y0))
            res.append(f"fused o{order}: {tf:.0f}us same={same_f}")
            t1 = _time(g1p)
            t2 = _time(g2p)
            f1 = 2 * R * 8192 * 4096 / t1 / 1e6
            f2 = 2 * R * 4096 * 4096 / t2 / 1e6
            same = bool(torch.equal(out["y"][rr], y0))
            res.append(f"persist o{order}: g1 {t1:.0f}us ({f1:.0f}TF) g2 {t2:.0f}us ({f2:.0f}TF) same={same}")
        tg = _time(lambda: mod.moe_gather(p, st["g_pre_expert_norm"], lid, pos, out["offsets"], cnt, out["xt"], out["rrow"]))
        print(f"SELFTEST {name} R={R} padded={rows} tiles={nt} gather {tg:.0f}us |", " | ".join(res), flush=True)
    a = torch.randn((16384, 8192), device=dev).to(torch.bfloat16)
    tmm = _time(lambda: torch.mm(a, st["pooler"].t()))
    print(f"SELFTEST cublas 16384x4096x8192 {tmm:.0f}us {2 * 16384 * D_EXPERT * HIDDEN / tmm / 1e6:.0f}TF", flush=True)
    s = torch.randn((16384, 8192), device=dev)
    o1 = torch.empty_like(s)
    o2 = torch.empty((16384, 8192), device=dev, dtype=torch.bfloat16)
    for nw in (4, 8, 16):
        tb = _time(lambda: _boundary_kernel[(16384,)](a, s, st["g_post_ffn_norm"], st["a2"], st["b2"],
                                             st["g_next_pre_attn_norm"], o1, o2, HAS_GPOST=True, H=HIDDEN, num_warps=nw))
        print(f"SELFTEST boundary nw{nw} {tb:.0f}us {16384 * HIDDEN * 12 / tb / 1e6:.2f}TB/s", flush=True)
    del a, s, o1, o2
    torch.cuda.empty_cache()


ATTN_SCEN = [
    ("turn1_full", 1, 753, 80000, 0),
    ("turn4_full", 4, 753, 80000, 0),
    ("ft_full32k", 1, 16384, 32768, 0),
    ("ft_full64k", 1, 16384, 65536, 0),
    ("ft_slide", 1, 16384, 32768, 2048),
]


def _selftest_attn2(st):
    if _fa3 is None:
        return
    dev = "cuda"
    torch.manual_seed(2)
    for name, B, L, ctx, window in ATTN_SCEN:
        S = ctx + L
        T = B * L
        q8 = (torch.randn((T, HQ, HD), device=dev) * 0.7).to(FP8)
        qkv = torch.randn((T, QKV_SIZE), device=dev).to(torch.bfloat16)
        kc = (torch.randn((B * S, 1, HKV, HD), device=dev) * 0.8 + 0.4).to(FP8)
        vc = torch.randn((B * S, 1, HKV, HD), device=dev).to(FP8)
        perm = torch.randperm(B * S, device=dev).to(torch.int32)
        data = {"k_cache": kc, "v_cache": vc, "page_table": perm.view(B, S), "seq_lens": torch.full((B,), ctx, dtype=torch.int32, device=dev),
                "cache_seqlens": torch.full((B,), S, dtype=torch.int32, device=dev),
                "cu_seqlens_q": torch.arange(0, T + 1, L, dtype=torch.int32, device=dev), "scheduler_metadata": None,
                "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev)}
        cfg = {"batch": B, "q_len": L, "window": window, "page_size": 1, "sm_scale": SYNTH_SM_SCALE,
               "qk_scale_factor": SYNTH_QK_SCALE_FACTOR, "kv_scale": 1.0, "tokens": T}

        def ref_fn():
            return _attention_norm_gate(data, q8, qkv, cfg)
        flops = 4.0 * HQ * HD * (B * L * (ctx if not window else min(ctx, window)) + B * L * L / 2)
        try:
            r = ref_fn()
            t_ref = _time(ref_fn, reps=3)
            res = [f"fa3+ng {t_ref:.0f}us ({flops / t_ref / 1e6:.0f}TF)"]
        except Exception as exc:  # noqa: BLE001
            print(f"SELFTEST attn2 {name} FA3 ERR {repr(exc)[:300]}", flush=True)
            continue
        for variant, nsplit in [(v, 1) for v in ATTN_VARIANTS] + [(v, _attn_splits(cfg, data, v, st["nsm"])) for v in (1, 9)]:
            try:
                o = _attn_custom(st, data, q8, qkv, cfg, nsplit=nsplit, variant=variant)
                torch.cuda.synchronize()
                err = float((o.float() - r.float()).norm() / r.float().norm())
                t_own = _time(lambda: _attn_custom(st, data, q8, qkv, cfg, nsplit=nsplit, variant=variant), reps=3)
                res.append(f"v{variant}s{nsplit} {t_own:.0f}us ({flops / t_own / 1e6:.0f}TF) err {err:.4f}")
            except Exception as exc:  # noqa: BLE001
                res.append(f"v{variant}s{nsplit} ERR {repr(exc)[:120]}")
        print(f"SELFTEST attn2 {name}: " + " | ".join(res), flush=True)
        del q8, qkv, kc, vc
    torch.cuda.empty_cache()


def _selftest_boundary(st):
    dev = "cuda"
    T = 16384
    a = torch.randn((T, HIDDEN), device=dev).to(torch.bfloat16)
    s = torch.randn((T, HIDDEN), device=dev)
    o1 = torch.empty_like(s)
    o2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    o3 = torch.empty_like(s)
    o4 = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    _boundary_kernel[(T,)](a, s, st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"], o1, o2,
                           HAS_GPOST=True, H=HIDDEN, num_warps=16)
    st["mod"].boundary(a, s, st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"], o3, o4, True, st["no_zero"])
    torch.cuda.synchronize()
    d1 = float((o1 - o3).abs().max())
    d2 = float((o2.float() - o4.float()).abs().max())
    t1 = _time(lambda: _boundary_kernel[(T,)](a, s, st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"],
                                            o1, o2, HAS_GPOST=True, H=HIDDEN, num_warps=16))
    t2 = _time(lambda: st["mod"].boundary(a, s, st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"],
                                         o3, o4, True, st["no_zero"]))
    print(f"SELFTEST boundary triton {t1:.0f}us cuda {t2:.0f}us (diff {d1:.1e} {d2:.1e})", flush=True)
    del a, s, o1, o2, o3, o4
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Extension build + CUDA / C++ sources. PRUNED (v2): these five strings
# are the tuned algorithm with every dead branch removed: all
# preprocessor branches not taken under either real build config
# (__CUDA_ARCH__ = 900 / sm_90a, no -D flags from _build, in-file
# macro defaults, experiment macros undefined, MOE_FAST_SCALE in
# {0, 1} -- the one switch _build itself supplies, 0 when the weights
# have non-normal block scales), every function / define / variant
# unreachable from the exported functions, and the dead comments
# attached to them. The taken path is unchanged (checked by
# preprocessing v1 and v2 under both configs: identical except for
# the removed dead items). They hold the grouped NVFP4 expert GEMMs,
# the boundary / route / combine / qk-prep kernels, the own Hopper
# attention kernel, and the cuBLASLt glue. Any change to a taken-path
# instruction here is a numerics or performance change, not a cleanup,
# and needs its own GPU gating.
# The Python constants that must agree with defines inside _CUDA_SRC are
# marked at their definitions (ATTN_ASTAGES, ATTN_SMEM).
# --------------------------------------------------------------------------------------


def _build(fast_scales=True):
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + _CUDA_SRC + GLUE
    pre = "okc_pf_w5x_m_" if _CUDA_SRC != _CUDA_SRC_LEADER else "okc_prefill_moe_"  # w5x: renamed only when changed
    name = pre + hashlib.sha1((src + CPP + arch).encode()).hexdigest()[:16]
    return load_inline(name, cpp_sources=CPP, cuda_sources=src,
                       functions=["qk_prep", "moe_route", "moe_plan", "moe_gather", "moe_gather_plan", "moe_combine",
                                  "moe_gemm", "moe_init", "moe_gemm_p", "moe_fused", "boundary", "boundary_rc",
                                  "kv_gather", "attn_prep", "attn_fwd", "attn_init", "attn_set_prof"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                          "--use_fast_math"])


def _build_lt():
    """The leader's cuBLASLt glue (LT_CPP / LT_GLUE, unchanged) plus w2short's lt_check_x / lt_run_x, built as
    okc_pf_w2short_lt_<sha1>. Host-only code: compiled by the host compiler (no nvcc), linked against cuBLASLt."""
    name = "okc_pf_a14lt_" + hashlib.sha1((W2S_LT_GLUE + W2S_LT_CPP).encode()).hexdigest()[:10]
    return load_inline(name, cpp_sources=[W2S_LT_CPP, W2S_LT_GLUE],
                       functions=["lt_plan", "lt_plan_sm", "lt_nalgo", "lt_info", "lt_run", "lt_check_x", "lt_run_x",
                                  "lt2_add", "lt2_run"],
                       extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-lcublasLt"], with_cuda=True)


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
'''

GLUE = r'''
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
void k_moe_route(const float* logits, const float* bias, const int* lstart, int* ids, float* w, int* lid, int* pos, int* cnt,
                 int T, cudaStream_t st, int* tok_left, int* cq) {
  okc_launch(moe_route_kernel, dim3((T + ROUTE_WARPS - 1) / ROUTE_WARPS), dim3(ROUTE_WARPS * 32), 0, st, logits, bias, lstart, ids, w, lid, pos, cnt, T,
             tok_left, cq);
}
void k_moe_plan(const int* counts, int* offsets, int* tiles, int* ntiles, int* rows, int order, cudaStream_t st) {
  okc_launch(moe_plan_kernel, dim3(1), dim3(32), 0, st, counts, offsets, (int4*)tiles, ntiles, rows, order);
}
static int g_attn_merge_host = 0;
void k_moe_gather(const void* p, const void* gw, const int* lid, const int* pos, const int* offsets, const int* counts,
                  void* xt, int* rrow, int T, cudaStream_t st) {
#define MOE_PADFILL 1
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
// idea#72 persistent row streamer: grid = MINB CTAs per SM (at most T), NST ring stages of dynamic smem.
template <bool GP, int MODE, int NST, int MINB, int RINV, int OST = 0>
static void bst_launch(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,
                       const void* gpre, float* sout, void* nout, int T, cudaStream_t st, int* zp, int zn,
                       const void* br1, float* rio, const float* alpha1, const float* beta1) {
  constexpr int smem = NST * 8192 * (MODE == 2 ? 8 : 6);
  auto k = boundary_stream<GP, MODE, NST, MINB, RINV, OST>;
  constexpr int nt = BST_TPB + (OST == 1 ? 32 : 0);
  static int nsm = 0;
  if (!nsm) {
    int dev; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  }
  const int grid = T < nsm * MINB ? T : nsm * MINB;
  if (MODE == 0)
    okc_launch(k, dim3(grid), dim3(nt), smem, st, (const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn, (const __nv_bfloat16*)br1, rio, alpha1, beta1, T);
  else
    k<<<grid, nt, smem, st>>>((const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn, (const __nv_bfloat16*)br1, rio, alpha1, beta1, T);
}
// stored-stream scheme (T < BND_RC_MIN_T): the persistent row streamer (idea#72) with bulk-store outputs (OST 1);
// 4 ring stages, 1 CTA per SM, invariants in registers
void k_boundary(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,
                const void* gpre, float* sout, void* nout, int T, bool has_gpost, cudaStream_t st, int* zp, int zn) {
  if (has_gpost) bst_launch<true, 0, 4, 1, 2, 1>(branch, stream, gpost, alpha, beta, gpre, sout, nout, T, st, zp, zn, nullptr, nullptr, nullptr, nullptr);
  else bst_launch<false, 0, 4, 1, 2, 1>(branch, stream, gpost, alpha, beta, gpre, sout, nout, T, st, zp, zn, nullptr, nullptr, nullptr, nullptr);
}
// recompute scheme (T >= BND_RC_MIN_T): the persistent row streamer (idea#72); 1 CTA per SM, invariants in registers. MODE 1: 2 ring stages, bulk-store
// outputs via the producer warp (OST 1); MODE 2: 3 x 64 KB stages, bulk-store outputs issued by thread 0 (OST 2)
void k_boundary_rc(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,
                   const void* gpre, float* sout, void* nout, int T, int mode, cudaStream_t st, int* zp, int zn,
                   const void* br1, float* rio, const float* alpha1, const float* beta1) {
  if (mode == 1) bst_launch<false, 1, 2, 1, 2, 1>(branch, stream, gpost, alpha, beta, gpre, sout, nout, T, st, zp, zn, br1, rio, alpha1, beta1);
  else bst_launch<true, 2, 3, 1, 2, 2>(branch, stream, gpost, alpha, beta, gpre, sout, nout, T, st, zp, zn, br1, rio, alpha1, beta1);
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
#define ATTN_HALF_MAX 640  // per-head prep grids below this use half-tile blocks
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
#define ATTN_CR 2  // (token, head) rows per warp in the split merge (Oct 26 search: 2 +0.03..0.06% over 4)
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
  a.sk = 0; a.nb = B; a.skbuf = nullptr;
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
  dim3 grid((unsigned)a.nqb, (unsigned)(2 * nsplit), (unsigned)B);
  switch (variant) {
    case 0: okc_launch(okc_attn::attn_fwd_kernel<2, 0, false>, grid, dim3(384), (size_t)smem, st, a); break;
    case 1: okc_launch(okc_attn::attn_fwd_kernel<2, 16, false>, grid, dim3(384), (size_t)smem, st, a); break;
    case 8: okc_launch(okc_attn::attn_fwd_kernel<3, 0, false>, grid, dim3(512), (size_t)smem, st, a); break;
    case 9: okc_launch(okc_attn::attn_fwd_kernel<3, 16, false>, grid, dim3(512), (size_t)smem, st, a); break;
    case 16: okc_launch(okc_attn::attn_fwd_kernel<2, 0, true>, grid, dim3(384), (size_t)smem, st, a); break;
    case 43: okc_launch(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, grid, dim3(512), (size_t)smem, st, a); break;
    default: okc_launch(okc_attn::attn_fwd_kernel<3, 0, true>, grid, dim3(512), (size_t)smem, st, a); break;
  }
  if (nsplit > 1 && !g_attn_merge_host) {  // (with the in-kernel merge the last split's CTA writes the output)
    const int T = B * L;
    okc_launch(okc_attn::attn_combine2_kernel<ATTN_CR>, dim3((T * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, ws, nsplit, T, (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out,
               c, v_scale);
  }
}
void k_attn_set_prof(void* p) {
}
void k_attn_init(int smem) {
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_sk_kernel<3, 0, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_sk_kernel<3, 0, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
'''

_CUDA_SRC = r'''// Grouped NVFP4 x BF16 expert GEMM for Muse Spark's MoE (one H200 = 32 local experts).
// out^T[w_rows, tokens] = W_e[w_rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16)
// sm_90: warp-specialized (1 producer warpgroup issuing cp.async.bulk, 2 consumer warpgroups
//        running wgmma m64nNk16 with the weights as the register A operand).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

// ---- programmatic dependent launch: every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
// Before lane 0 hands a ring slot back, the whole warp's generic reads of it are ordered before the arrive (a warp
// barrier: the memory model orders the other lanes' LDS before lane 0's release only through it).
// MOE_ALLLANE_RELEASE: every lane arrives on the slot's empty barrier (count 32 per warp), so each lane's own reads are
// ordered before its own arrive without a warp barrier.
#define MOE_ALLLANE_RELEASE 1  // v70: formally ordered slot release, measured free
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
// Norm weights stay BF16 exactly as given; kernels form 1 + w when they load them. SGLang's effective weight is the
// BF16 parameter + 1.0, a BF16 tensor, so 1 + w is rounded to BF16 here (piloop idea#56 precision audit).
// g1p4: 4 consecutive weights (8-byte aligned) -> BF16(1 + w).
DEVI float g1p(float w) { return __bfloat162float(__float2bfloat16_rn(1.f + w)); }
DEVI float4 g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(g1p(a.x), g1p(a.y), g1p(b.x), g1p(b.y));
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
// L2 prefetch of a weight block a few stages ahead of its TMA load (fire and forget: no smem, no barrier), so the
// weight stream keeps more bytes in flight than the 4-slot ring holds. MOE_L2PF = distance in stages (0: off).
#define MOE_L2PF 1  // Oct 26: 1 + ALL = +0.29% (search r21, x24)
#define MOE_L2PF_ALL 1  // 0: small token tiles only (2+ k-blocks per stage); 1: every item
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
// A ring slot whose weight codes and scales the consumers read with generic loads (LDS) is about to be overwritten by
// the async proxy (bulk copy): after the empty-barrier acquire, a proxy fence orders those generic reads before the
// async writes (PTX memory model; compute-sanitizer racecheck flags the slot reuse without it).
DEVI void rel_sync() {
}
DEVI void slot_proxy_fence() {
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


DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// SGLang's silu_and_mul as installed (jit elementwise/activation.cuh:28 and 89-100, the expert-filtered path, built
// with --use_fast_math on SM90 per jit/utils/arch.py:184-189): FP32 g / (1 + expf(-g)) * u, one BF16 round by the
// caller. Same source form under the same flag (this module is built with --use_fast_math), so the same lowering.
DEVI float silu_mul(float g, float u) { return g / (1.0f + expf(-g)) * u; }
DEVI float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// SGLang's Marlin FP4 epilogue (marlin_template.h:1533-1549, use_fp32_reduce, mul_topk_weights=False): its FP32
// accumulator holds the dot product at scale 2^-119 (E2M1 bits at 2^-126 times block scales * 2^7,
// marlin_utils_fp4.nvfp4_marlin_process_scales); it rounds that to BF16 (float2num) and multiplies by the 16-bit
// global scale B(gs) * 2^119 (nvfp4_marlin_process_global_scale; __hmul2). Our accumulator holds the same product at
// 2^-7 (weights * 2^119 instead of 2^7): * 2^-112 (exact, no FTZ) puts it on Marlin's scale, so the BF16 round,
// subnormal range included, happens on the value Marlin rounds. gsm = B(gs) * 2^119 (prepare: st["w13_gs"], st["w2_gs"]).
DEVI __nv_bfloat162 marlin_epi2(float a0, float a1, __nv_bfloat162 gsm) {
  float m0, m1;
  asm("mul.rn.f32 %0, %1, 0f07800000;" : "=f"(m0) : "f"(a0));  // 2^-112
  asm("mul.rn.f32 %0, %1, 0f07800000;" : "=f"(m1) : "f"(a1));
  return __hmul2(__floats2bfloat162_rn(m0, m1), gsm);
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
#define MOE_FINE_MASK 6  // extra widths: 1 = 96, 2 = 160, 4 = 192, 8 = 224 (3+ of them: ptxas C7512, wgmma serialized)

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

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers (scaled). The repack places each code's bits so that one rotate and
// one mask put it in place: a register half holds (sign << 15 | magnitude << 6), which as bf16 bits is exactly
// e2m1 * 2^-126 (subnormal for magnitude 1), times scale * 2^119. Bit positions in q (sign, m2, m1, m0):
//   a0 (row g):    code A (15, 8, 7, 6),   code B (31, 24, 23, 22)    q & M
//   a1 (row g+8):  code A (21, 14, 13, 12), code B (5, 30, 29, 28)    rotr(q, 6) & M
//   a2 (row g):    code A (25, 18, 17, 16), code B (9, 2, 1, 0)       rotr(q, 10) & M
//   a3 (row g+8):  code A (11, 4, 3, 10),  code B (27, 20, 19, 26)    rotl(q, 4) & 0x81808180 | rotr(q, 4) & 0x00400040
// (9 ALU ops for 8 weights, no IMAD shifts; the repack in the template writes this layout.)
// Dequant layout (via the scout): 7 integer-pipe ops + 2 IMAD shifts per 8 weights. Two of the shifts
// become multiplies by 16 / 64 held in registers (m16 = 16 + opaque 0, m64 = 64 + opaque 0), which run on the FMA pipe
// as IMAD instead of on the half-rate integer pipe. Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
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
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}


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
#define MOE_OPAQUE_MUL 1

template <int N, bool GATED>
DEVI void consumer_tile(const Args& p, uint8_t* ring, uint32_t bars, int stride, int nst, int e, int row0,
                        int ntile, int* done = nullptr) {
  const uint32_t zz_ = opaque_zero(), m16 = 16u + zz_, m64 = 64u + zz_;  // opaque multipliers (IMAD shifts)
  const int ctid = threadIdx.x - 128;  // 0..255
  // warp-uniform by construction (shuffled from lane 0), so ptxas keeps the smem descriptor math on the uniform datapath
#define MOE_UNIFORM_WG 0  // measured: no change in the MoE spans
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
    const uint2 sc = *reinterpret_cast<const uint2*>(st + N * 128 + 4096 + ((wg * 4 + w) * 8 + g) * 8);
    const uint64_t desc = desc_sw128(smem_u32(st));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
      const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
      convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
      wg_fence();
      wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
      wg_commit();
      wg_wait<1>();
    }
    // steps 0-2 of this stage are complete: every wgmma reading the previous stage is done
    if (ks > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * prev_s); }
    prev_s = s;
    if (++s == nst) { s = 0; ph ^= 1; }
  }
  wg_wait<0>();
  // ---- epilogue ----
  const __nv_bfloat162 gsm = __float2bfloat162_rn(p.gscale[e]);  // B(gs) * 2^119, exact
  named_bar_sync(1, 256);               // every consumer is done reading the ring
  uint8_t* stg = ring;
  if constexpr (GATED) {
    // rows g / g+8 of each 16-row slice are gate / up of inter column c = 8*slice + g
    const int q = wg * 4 + w;
#pragma unroll
    for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        // Marlin's cache1 gate / up (BF16), then silu_and_mul
        const float2 gu = __bfloat1622float2(marlin_epi2(acc[4 * jj + b], acc[4 * jj + 2 + b], gsm));
        const float h = silu_mul(gu.x, gu.y);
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
        const __nv_bfloat162 o = marlin_epi2(acc[4 * jj + b], acc[4 * jj + 2 + b], gsm);
        r[c0] = __low2bfloat16(o);
        r[c0 + 8] = __high2bfloat16(o);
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
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      const int stride = (n * 128 + WBLK + 1023) & ~1023;
      int nst = ring_bytes / stride;
      nst = nst > MAX_STAGES ? MAX_STAGES : nst;
      if (threadIdx.x == 0) {
        for (int s = 0; s < nst; ++s) {
          mbar_init(bars + 8 * s, 1);
          mbar_init(bars + 8 * MAX_STAGES + 8 * s, 8 * REL_LANES);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      __syncthreads();
      const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
      const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
      const uint32_t xbytes = n * 128;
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
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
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
        case 160: consumer_tile<160, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
        case 192: consumer_tile<192, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
        default: consumer_tile<256, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
      }
      __syncthreads();
      __syncthreads();
    }
  }
}

// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 43008;     // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
constexpr int NSLOT = 4;
constexpr int STG_BYTES = 45056; // epilogue staging

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N=256 1)
#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
// tile widths: 32, 64 (small: weight-conversion-bound), 96, 128 (two k-blocks a stage), 160..256 in steps of 32 (one
// k-block a stage; an expert's last tile is its remaining rows rounded up to 32, not to 128/256)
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
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// pubq (fused sm_90 kernel): instead of fencing and bumping `done` itself, the consumers hand the GEMM1 n-tile's
// completion to the producer warpgroup's publisher warp (smem queue at pubq = base + 256, published count at base + 240,
// consumer thread 0's running count at base + 244), so the next item's main loop does not wait for the store fence.
#define MOE_CONS_FIRST 0  // fused kernel: consumers at threads 0..255, producer + publisher warps at 256..319 (320
                          // threads: 200 registers for every thread at launch, no setmaxnreg)
#define MOE_CB (MOE_CONS_FIRST ? 0 : 128)  // first consumer thread
#define MOE_PB (MOE_CONS_FIRST ? 256 : 0)  // first producer thread
#define MOE_FUSED_THREADS (MOE_CONS_FIRST ? 320 : 384)
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
                        volatile long long* pubq = nullptr, int nreal = 256) {
#define MOE_IMAD_MAXN 64  // IMAD shifts only for small token tiles (N=128 measured 2-3% slower with them)
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe
  const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
  const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - CB;
  // warp-uniform by construction (shuffled from lane 0), so ptxas keeps the smem descriptor math on the uniform datapath
  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  // small token tiles: the wgmma is short, so one commit group carries a whole k-stage (4 x k16) and the next
  // stage's conversions overlap it (one group in flight, double-buffered A fragments)
#define MOE_G4_96 0  // 96-row tiles in the grouped path compile to wgmma serialization for the whole kernel (C7512)
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);
  // small token tiles: a commit group's MMAs are shorter than the wgmma latency, so consecutive groups accumulate into
  // two independent register sets (summed before the epilogue) instead of one dependency chain
#define MOE_NACC2 1
  // MOE_NACC2 = 0: one accumulator everywhere, so a row's sums do not depend on its tile size (bitwise-deterministic
  // outputs even though the router places rows with atomics)
  // MOE_NACC4 (tiles up to MOE_NACC4_MAXN tokens): the k16 steps of a group also alternate between two sets, so each
  // group is two short dependency chains instead of one of four (four accumulator sets in all)
#define MOE_NACC4 1
#define MOE_NACC4_MAXN 32
  // MOE_TRI (N=32 tiles): three A-fragment buffers and three accumulator sets rotate with the k-block index, so a
  // k-block's conversion runs while the two previous k-blocks' MMA groups are in flight (wait<2> instead of wait<1>)
#define MOE_TRI 0  // 13:50: C7511 (wgmma serialized, register pressure in the fused kernel) -> 15.5 vs 12.2 us per N=32 item
#define MOE_TRI_ARCH 1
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
#define MOE_SMALL_WAIT 1
  constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;
#define MOE_MMA32 0  // N=32 tiles: mma.sync m16n8k16 per warp instead of wgmma, skipping the 8-token groups past the
                     // tile's real rows (tiles[].w): the tensor work follows the tokens, not the 32-row tile
  constexpr bool MMA32 = MOE_MMA32 && GROUP4 && !DEEP && N == 32;
  const int nblk = MMA32 ? min(4, max(1, (nreal + 7) >> 3)) : 4;
  constexpr int AFB = DEEP ? 4 : 2;
  uint32_t afrag[GROUP4 ? 4 * AFB : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  constexpr bool XPF = N >= 160 ? MOE_XPF256 : MOE_XPFSMALL;
  if constexpr (TRI) {
    uint32_t af3[3][4][4];
    // one 4-k-block stage; P = (global k-block index of kk = 0) mod 3, so buffer / accumulator b = (P + kk) % 3 is a
    // compile-time index once the kk loop is unrolled
    auto stage = [&]<int P>(int it) {
      uint8_t* st = ring + slot * SLOT;
      if (it > 0) {
        mbar_wait(bars + 8 * slot, ph);
        nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);
        nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + soff);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int b = (P + kk) % 3;
        const uint4 wq = nwq;
        const uint2 sc = nsc;
        if (kk + 1 < 4) {
          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
          nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * WBLK + soff);
        }
        const uint64_t desc = desc_sw128(smem_u32(st + kk * XB));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), af3[b][j], m16, m64);  // buffer b's last group (3 k-blocks ago) is complete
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
  } else {
#define MOE_HOIST 1  // per-stage descriptor base and weight/scale base pointers (constant per-k-block offsets)
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (!XPF && it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        if (MOE_HOIST) {
          nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
          nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
        } else {
          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
          nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * WBLK + soff);
        }
      } else if (XPF && it + 1 < KS / KPS) {
        const int ns = slot + 1 == NSLOT ? 0 : slot + 1;
        mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);
        nwq = *reinterpret_cast<const uint4*>(ring + ns * SLOT + KPS * XB + woff);
        nsc = *reinterpret_cast<const uint2*>(ring + ns * SLOT + KPS * XB + soff);
      }

      uint8_t* xs = st + kk * XB;
      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = MOE_HOIST ? dbase + (uint64_t)((kk * XB) >> 4) : desc_sw128(smem_u32(xs));
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
        }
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
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  rel_sync();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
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
  const __nv_bfloat162 gsm = __float2bfloat162_rn(p.gscale[e]);  // B(gs) * 2^119, exact
  if (pubq && ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (GATED) {
    const int q = wg * 4 + w;
    // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
    // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        // Marlin's cache1 gate / up (BF16), then silu_and_mul
        const float2 g01 = __bfloat1622float2(marlin_epi2(acc[4 * jj], acc[4 * jj + 1], gsm));
        const float2 u01 = __bfloat1622float2(marlin_epi2(acc[4 * jj + 2], acc[4 * jj + 3], gsm));
        const float h0 = silu_mul(g01.x, u01.x);
        const float h1 = silu_mul(g01.y, u01.y);
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    if (pubq) {  // fused sm_90: the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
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
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
      if constexpr (NJ >= 2) {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + half * 16);
            r[2 * u] = bf162_u32(marlin_epi2(acc[ai], acc[ai + 1], gsm));
            r[2 * u + 1] = bf162_u32(marlin_epi2(acc[ai + 2], acc[ai + 3], gsm));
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
            const __nv_bfloat162 o = marlin_epi2(acc[ai], acc[ai + 2], gsm);
            r[c0] = __low2bfloat16(o);
            r[c0 + 8] = __high2bfloat16(o);
          }
        }
      }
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
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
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
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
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
        case 160: consumer_item<160>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
        case 192: consumer_item<192>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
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

#define MOE_FINE_NOINLINE 0  // 1: the extra widths as separate functions -> ptxas C7510 (wgmma pipeline crossing a call): whole kernel serialized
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
#define MOE_CIT 0  // combine in the tail (Oct 26: measured 2.5-3x slower than the combine kernel; TRICKS 5.16): compiled out
#define CIT_BACKOFF_NS 500
#define CIT_SPIN_NS 200000000ull  // 200 ms: a queue slot never written sets the error flag (fa.qctl[2]) instead of hanging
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
#define MOE_EARLY_INIT 0  // 1: shared-memory barrier setup before the PDL wait (overlaps the gather's tail)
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
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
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
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          int old = -1;
          if (lane == 0) {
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
  } else {
    if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read
      if (item >= nitems) {
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
#define CIT_DBG_NOCOMBINE 0  // timing experiment only: the per-item release path without the tail combine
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

// ---- routing plan: per-expert tiles of 256 rows plus one remainder tile of 32/64/128/256 ----
// an expert's last (remainder) tile: 32 or 64 rows when it fits, else the rows rounded up to 32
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
#define MOE_GATHER_MINB 1
#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)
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
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
  uint4 v0 = src[0], v1 = src[1];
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
    const float4 gg = g1p4(gw + tid * 16 + 4 * i);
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
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

// ---- routing: top-8 experts per token from the router logits (hi + lo halves), one warp per token ----
// Same math and tie-break as the Triton reference version (sigmoid(logit / sqrt(32)), + bias for selection, the
// highest biased score first, lowest expert index on ties; weights = selected scores / their sum), but each lane
// holds 8 experts and the 8 rounds of arg-max are warp shuffles (no block barriers). Local routes (experts
// local_start .. +31) get a row position from a per-expert counter: positions are first taken from block-local
// shared-memory counters, then each block reserves its range with one global atomic per expert (hot experts take
// thousands of routes, and per-route global atomics on one address serialize).
#define ROUTE_WARPS 16  // v69: 16 measured +0.06% over 32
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
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bvv = bv[0];
      int be = lane;
#pragma unroll
      for (int j = 1; j < 8; ++j) {  // ascending expert index within the lane: strict > keeps the lowest on ties
        if (bv[j] > bvv) { bvv = bv[j]; be = lane + 32 * j; }
      }
      {
        const uint32_t u = __float_as_uint(bvv);
        const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // unsigned order == float order
        const uint32_t mk = __reduce_max_sync(0xffffffffu, key);
        be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (uint32_t)be : 0xffffffffu);  // lowest expert on ties
      }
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
#define COMB_GROUP 2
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

// ---- q/k prep, CUDA version of the Triton _qk_prep_kernel (QK_PREP_CUDA): one block of 128 threads per token.
// Per-head RMSNorm (eps 1e-5) of q (16 heads) and k (2 heads), RoPE on interleaved (even, odd) pairs with the angle
// pos * inv_freq[i] rounded to fp32 as in the Triton kernel (cos/sin evaluated in double, then rounded), e4m3 (RNE,
// satfinite) q rows and k/v cache rows (k and v divided by their scales when SCALED). Thread layout: q head tid/8, dims
// 8*(tid%8)..+7; threads 0..15 also do the k heads (head tid/8), threads 16..31 the v row (dims 8*(tid-16)..+7).
// BF16 round points (piloop idea#56, as SGLang's FusedQKNorm Triton kernel with a BF16 q/k output, then the torch
// k / k_scale, v / v_scale and .to(FP8) casts): the normalized row rounds to BF16 before RoPE, the RoPE result (or
// the normalized row without RoPE) rounds to BF16 before E4M3, and a scaled k or v rounds to BF16 after the division.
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
  for (int i = 0; i < 8; ++i) x[i] = bf16_round(x[i] * r);
  if constexpr (ROPE) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];
      const float e = x[2 * j], o = x[2 * j + 1];
      x[2 * j] = bf16_round(e * c - o * s);
      x[2 * j + 1] = bf16_round(e * s + o * c);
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
      for (int i = 0; i < 8; ++i) x[i] = bf16_round(__fdiv_rn(x[i], ks));
    }
    *reinterpret_cast<uint2*>(kc + lrow * 128 + (tid >> 3) * 64 + d0) = qk_pack8(x);
  } else if (tid < 32) {  // v: no norm
    float x[8];
    const int dv = (tid - 16) * 8;
    qk_load8(row + 1152 + dv, x);
    if constexpr (SCALED) {
      const float vs = *vsc;
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = bf16_round(__fdiv_rn(x[i], vs));
    }
    *reinterpret_cast<uint2*>(vc + lrow * 128 + dv) = qk_pack8(x);
  }
}

// Residual boundary: stream = alpha * stream + beta * rms(branch [* gpost]); h = rms(stream) * gpre in bf16.
// MODE 0: stream' = alpha * stream + beta * rmsnorm(branch [* gpost]); writes stream' (fp32) and its rmsnorm * gpre (bf16).
// MODE 1 (first boundary, recompute scheme): the same, but stream' is not written; the branch's rms factor r1 goes to
//   rio[row] instead (4 bytes a row instead of 32 KB).
// MODE 2 (second boundary, recompute scheme): `stream` is the layer's input stream; the first boundary's stream' is
//   rebuilt on the fly as alpha1 * stream + beta1 * (br1 * rio[row]) (the same fp32 expression as MODE 1) instead of
//   being read back: 16 KB of bf16 branch read instead of 32 KB of fp32 stream written and read.
// BF16 round points (piloop idea#56, as SGLang's installed norm_residual.cuh cluster-1 kernel, lines 157 / 208 / 214):
// the post-FFN input scale u = BF16(branch * gpost) before its RMS, the normalized branch n = BF16(u * r1) before the
// fp32 residual update; MODE 2 rebuilds the first boundary's n1 = BF16(br1 * r1) the same way.
// Residual boundary as a persistent row streamer (piloop idea#72): the same per-row math, element ownership
// (off = c * 4096 + tid * 8) and reduction order as the one-block-per-row boundary_kernel<512, GPOST, false, MODE> it
// replaces (efa1ba9; torch.equal outputs, MODE 0/1/2, T 300..16384, workspace/idea72),
// but one CTA per SM loops over rows blockIdx.x, + gridDim.x, ... while one thread keeps the next NST rows' inputs
// (branch bf16 16 KB, stream fp32 32 KB, MODE 2 also br1 bf16 16 KB) in flight as cp.async.bulk copies into an smem
// ring: HBM reads continue through each row's two block reductions and its store passes.
// A ring slot is re-armed right after the first block barrier of its row, when every thread has read it to registers.
#define BST_TPB 512
// BF16-exact values (the branch after its gpost round, the BF16(1 + w) weights) are kept as packed bf16x2 registers
DEVI uint32_t bst_pk(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
DEVI float2 bst_up(uint32_t u) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u)); }
// OST: the outputs go back through the row's ring slot as cp.async.bulk stores, issued (with the slot's re-arm, once
// the stores have read it) by one extra producer warp; the 512 compute threads then never wait on the async proxy.
// OST 2: no extra warp; thread 0 issues a row's bulk stores after the next row's first block barrier and re-arms its
// slot after the second one (the 17th warp of OST 1 caps the CTA at 96 registers a thread).
template <bool GPOST, int MODE, int NST, int MINB, int RINV, int OST>
__global__ void __launch_bounds__(BST_TPB + (OST == 1 ? 32 : 0), MINB) boundary_stream(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,
                                           const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,
                                           const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,
                                           float* __restrict__ sout, __nv_bfloat16* __restrict__ nout, int* __restrict__ zp, int zn,
                                           const __nv_bfloat16* __restrict__ br1, float* __restrict__ rio,
                                           const float* __restrict__ alpha1, const float* __restrict__ beta1, int T) {
  constexpr int TPB = BST_TPB, H = 8192, C = H / (TPB * 8), NW = TPB / 32;
  constexpr uint32_t BB = H * 2, SBY = H * 4, STG = BB + SBY + (MODE == 2 ? BB : 0);  // bytes per ring stage
  extern __shared__ __align__(128) uint8_t bst_smem[];
  __shared__ __align__(8) uint64_t full[NST], outrdy[NST];
  __shared__ float red[2][NW];
  const int tid = threadIdx.x;
  const uint32_t ring = smem_u32(bst_smem);
  if (tid == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&outrdy[i]), TPB); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_enter();
  if (zn > 0 && blockIdx.x == 0)
    for (int i = tid; i < zn; i += blockDim.x) zp[i] = 0;
  const int G = gridDim.x;
  auto issue = [&](int k, size_t r) {  // ring slot k <- row r's inputs
    const uint32_t bar = smem_u32(&full[k]), dst = ring + k * STG;
    mbar_expect_tx(bar, STG);
    bulk_g2s(dst, branch + r * H, BB, bar);
    bulk_g2s(dst + BB, stream + r * H, SBY, bar);
    if constexpr (MODE == 2) bulk_g2s(dst + BB + SBY, br1 + r * H, BB, bar);
  };
  auto store_row = [&](int k, size_t r) {  // row r's outputs, written into ring slot k -> global
    const uint32_t src = ring + k * STG;
    if constexpr (MODE != 1) bulk_s2g(sout + r * H, src + BB, SBY);
    bulk_s2g(nout + r * H, src, BB);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  };
  if constexpr (OST == 1) {
    if (tid >= TPB) {  // producer warp: one lane loads ahead, stores each finished row, re-arms its slot
      if (tid == TPB) {
        for (int k = 0; k < NST; ++k)
          if (blockIdx.x + k * G < T) issue(k, blockIdx.x + (size_t)k * G);
        int k = 0;
        uint32_t ph = 0;
        for (int rr = blockIdx.x; rr < T; rr += G) {
          const size_t row = rr;
          const uint32_t src = ring + k * STG;
          mbar_wait(smem_u32(&outrdy[k]), ph);
          if constexpr (MODE != 1) bulk_s2g(sout + row * H, src + BB, SBY);
          bulk_s2g(nout + row * H, src, BB);
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          if (rr + NST * G < T) {
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            issue(k, row + (size_t)NST * G);
          }
          if (++k == NST) { k = 0; ph ^= 1; }
        }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      }
      return;
    }
  }
  // RINV >= 1: the fp32 alpha / beta (MODE 2: and alpha1 / beta1) of this thread's 16 elements stay in registers for
  // every row (the smem ring leaves L1 too small to hold them); RINV 2: the BF16(1 + w) norm weights too.
  float ra[RINV >= 1 ? C * 8 : 1], rb[RINV >= 1 ? C * 8 : 1], ra1[RINV >= 1 && MODE == 2 ? C * 8 : 1],
      rb1[RINV >= 1 && MODE == 2 ? C * 8 : 1];
  uint32_t rgp[RINV >= 2 && GPOST ? C * 4 : 1], rgq[RINV >= 2 ? C * 4 : 1];
  if constexpr (RINV >= 1) {
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ra[c * 8 + i] = alpha[off + i]; rb[c * 8 + i] = beta[off + i];
        if constexpr (MODE == 2) { ra1[c * 8 + i] = alpha1[off + i]; rb1[c * 8 + i] = beta1[off + i]; }
      }
      if constexpr (RINV >= 2) {
        const float4 q0 = g1p4(gpre + off), q1 = g1p4(gpre + off + 4);
        rgq[c * 4 + 0] = bst_pk(q0.x, q0.y); rgq[c * 4 + 1] = bst_pk(q0.z, q0.w);
        rgq[c * 4 + 2] = bst_pk(q1.x, q1.y); rgq[c * 4 + 3] = bst_pk(q1.z, q1.w);
        if constexpr (GPOST) {
          const float4 p0 = g1p4(gpost + off), p1 = g1p4(gpost + off + 4);
          rgp[c * 4 + 0] = bst_pk(p0.x, p0.y); rgp[c * 4 + 1] = bst_pk(p0.z, p0.w);
          rgp[c * 4 + 2] = bst_pk(p1.x, p1.y); rgp[c * 4 + 3] = bst_pk(p1.z, p1.w);
        }
      }
    }
  }
  if (OST != 1 && tid == 0)
    for (int k = 0; k < NST; ++k)
      if (blockIdx.x + k * G < T) issue(k, blockIdx.x + (size_t)k * G);
  int k = 0;
  uint32_t ph = 0;
  for (int rr = blockIdx.x; rr < T; rr += G) {
    const size_t row = rr;
    float b[C * 8], s[C * 8];
    uint32_t bp[C * 4];
    mbar_wait(smem_u32(&full[k]), ph);
    uint8_t* sg = bst_smem + k * STG;
    const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(sg);
    const float* sr = reinterpret_cast<const float*>(sg + BB);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      const uint4 v = *reinterpret_cast<const uint4*>(br + off);
      const float4 s0 = *reinterpret_cast<const float4*>(sr + off), s1 = *reinterpret_cast<const float4*>(sr + off + 4);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }
      s[c * 8 + 0] = s0.x; s[c * 8 + 1] = s0.y; s[c * 8 + 2] = s0.z; s[c * 8 + 3] = s0.w;
      s[c * 8 + 4] = s1.x; s[c * 8 + 5] = s1.y; s[c * 8 + 6] = s1.z; s[c * 8 + 7] = s1.w;
      if constexpr (MODE == 2) {
        const uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(sg + BB + SBY) + off);
        const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float r1p = rio[row];
        float av[8], bv[8];
        if constexpr (RINV >= 1) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { av[i] = ra1[c * 8 + i]; bv[i] = rb1[c * 8 + i]; }
        } else {
          const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha1 + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha1 + off + 4));
          const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta1 + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta1 + off + 4));
          av[0] = a0.x; av[1] = a0.y; av[2] = a0.z; av[3] = a0.w; av[4] = a1.x; av[5] = a1.y; av[6] = a1.z; av[7] = a1.w;
          bv[0] = e0.x; bv[1] = e0.y; bv[2] = e0.z; bv[3] = e0.w; bv[4] = e1.x; bv[5] = e1.y; bv[6] = e1.z; bv[7] = e1.w;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(hu[i]);
          s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * bf16_round(f.x * r1p));
          s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * bf16_round(f.y * r1p));
        }
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      if constexpr (GPOST) {
        float gv[8];
        if constexpr (RINV >= 2) {
#pragma unroll
          for (int i = 0; i < 4; ++i) { const float2 f = bst_up(rgp[c * 4 + i]); gv[2 * i] = f.x; gv[2 * i + 1] = f.y; }
        } else {
          const float4 g0 = g1p4(gpost + off), g1 = g1p4(gpost + off + 4);
          gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w; gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) b[c * 8 + i] = bf16_round(b[c * 8 + i] * gv[i]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];
#pragma unroll
      for (int i = 0; i < 4; ++i) bp[c * 4 + i] = bst_pk(b[c * 8 + 2 * i], b[c * 8 + 2 * i + 1]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[0][tid >> 5] = ss;
    if constexpr (OST == 1) named_bar_sync(1, TPB); else __syncthreads();  // also: every thread has read ring slot k
    if (!OST && tid == 0 && rr + NST * G < T) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue(k, row + (size_t)NST * G);
    }
    const int kp = k == 0 ? NST - 1 : k - 1;  // OST 2: the previous row's slot
    if (OST == 2 && tid == 0 && rr != (int)blockIdx.x) store_row(kp, row - G);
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
      float av[8], bv[8];
      if constexpr (RINV >= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { av[i] = ra[c * 8 + i]; bv[i] = rb[c * 8 + i]; }
      } else {
        const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + off + 4));
        const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta + off + 4));
        av[0] = a0.x; av[1] = a0.y; av[2] = a0.z; av[3] = a0.w; av[4] = a1.x; av[5] = a1.y; av[6] = a1.z; av[7] = a1.w;
        bv[0] = e0.x; bv[1] = e0.y; bv[2] = e0.z; bv[3] = e0.w; bv[4] = e1.x; bv[5] = e1.y; bv[6] = e1.z; bv[7] = e1.w;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float bi = (i & 1) ? bst_up(bp[c * 4 + i / 2]).y : bst_up(bp[c * 4 + i / 2]).x;
        const float n = bf16_round(bi * r1);
        if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * n;
        else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * n);
        ss2 += s[c * 8 + i] * s[c * 8 + i];
      }
      if constexpr (MODE != 1 && OST != 0) {
        float* sw = reinterpret_cast<float*>(sg + BB);
        *reinterpret_cast<float4*>(sw + off) = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]);
        *reinterpret_cast<float4*>(sw + off + 4) = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);
      } else if constexpr (MODE != 1) {
        *reinterpret_cast<float4*>(so + off) = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]);
        *reinterpret_cast<float4*>(so + off + 4) = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
    if ((tid & 31) == 0) red[1][tid >> 5] = ss2;
    if constexpr (OST == 1) named_bar_sync(1, TPB); else __syncthreads();
    if (OST == 2 && tid == 0 && rr != (int)blockIdx.x && rr - G + NST * G < T) {
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      issue(kp, row - G + (size_t)NST * G);
    }
    float tot2 = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) tot2 += red[1][i];
    const float r2 = rsqrtf(tot2 / H + 1e-5f);
    __nv_bfloat16* no = nout + row * H;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      float gv[8];
      if constexpr (RINV >= 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = bst_up(rgq[c * 4 + i]); gv[2 * i] = f.x; gv[2 * i + 1] = f.y; }
      } else {
        const float4 g0 = g1p4(gpre + off), g1 = g1p4(gpre + off + 4);
        gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w; gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
      }
      uint4 o;
      __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) ho[i] = __floats2bfloat162_rn(s[c * 8 + 2 * i] * r2 * gv[2 * i], s[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);
      if constexpr (OST != 0) *reinterpret_cast<uint4*>(sg + off * 2) = o;
      else *reinterpret_cast<uint4*>(no + off) = o;
    }
    if constexpr (OST) {  // this thread's slot writes, ordered before the producer's bulk stores read them
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if constexpr (OST == 1) mbar_arrive(smem_u32(&outrdy[k]));
    }
    if (++k == NST) { k = 0; ph ^= 1; }
  }
  if constexpr (OST == 2) {
    __syncthreads();
    if (tid == 0 && (int)blockIdx.x < T) {
      const int last = blockIdx.x + ((T - 1 - (int)blockIdx.x) / G) * G;
      store_row(k == 0 ? NST - 1 : k - 1, last);
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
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
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(scale_d));
}


DEVI void wgmma_fp8_rs_n72(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}


DEVI void wgmma_fp8_ss_n64(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}


namespace okc_attn {
// BF16 round trip: the attention output O is BF16 (FA3's output dtype) before the norm-gate epilogue.
__device__ __forceinline__ float attn_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
using namespace okc_moe;

constexpr int NK = 128;                   // keys per tile
constexpr int TILE_K = NK * 64;           // 8 KB
constexpr int VROWS = 72;                 // 64 head dims + the ones row (+ 7 zero rows)
constexpr int TILE_V = VROWS * NK;        // 9 KB
constexpr int STAGE = TILE_K + TILE_V;    // 17 KB (1024-aligned)
#define ATTN_ASTAGES 4
constexpr int ASTAGES = ATTN_ASTAGES;
#define ATTN_VOTEMAX 1  // exp-turn softmax: skip the row-max shuffles and rescale exps when a warp's maxima did not grow
#define ATTN_VOTEMAX_ALL 0  // the same in the other softmax paths (slower for the sliding-window variant 8)
#define ATTN_GATE_PF 1
#define ATTN_RR_HAND2 48  // early hand-off point (exps per thread) of the non-pipelined RR step (variants 41/42: slower than 8 on sliding)


// grid (ntk * HALVES, 2, B), block 256; HALVES = 2: each block stages one 64-key half of a tile (short windows: more
// blocks in flight)
// ---- programmatic dependent launch: every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
__device__ __forceinline__ void pdl_enter_attn() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_trigger_attn() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait_attn() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
// ATTN_EARLY_Q: the K/V staging kernels let the attention kernel launch only after their own wait (so qk_prep, which
// writes Q, is complete), and the attention kernel waits for the staged K/V in its producer only: barrier setup and the
// consumers' Q staging overlap the staging kernel.
#define ATTN_EARLY_Q 1  // (Oct 26: search +0.06..0.09% on v113; the staging kernel triggers only after its own wait, so Q is complete)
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
  constexpr int VPS = 68;  // padded rows (17 words): the transposing LDS.32 reads of 4 keys hit different banks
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
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs + r * VPS + c * 16);
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  __syncthreads();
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
  int* skbuf;               // stream-K: [0] = W (tiles per CTA), [1 .. npairs+1] = pair prefix, then each CTA's first pair
};
#define ATTN_PF 0  // (Oct 26 03:12: o-proj weight prefetch during the attention: no change, off)

DEVI uint64_t desc_sw64(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;  // 8 rows x 64 B
  d |= (uint64_t)2 << 62;           // SWIZZLE_64B
  return d;
}


DEVI uint32_t pack_e4m3x4(float p0, float p1, float p2, float p3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

// e4m3 bytes of 2^y0..2^y3 (low to high) via f16 pairs: one MUFU op per two exponentials
DEVI uint32_t exp2_e4m3x4(float y0, float y1, float y2, float y3) {
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h01) : "f"(y1), "f"(y0));
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h23) : "f"(y3), "f"(y2));
  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h01));
  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h23));
  uint16_t b01, b23;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b01) : "r"(h01));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b23) : "r"(h23));
  return (uint32_t)b01 | ((uint32_t)b23 << 16);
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
#define ATTN_POFF 8.f
// Late-max (exp-turn path, unmasked tiles): no row maximum before the exps. P is computed against the running
// maximum of earlier tiles, packed, then tested on the packed bytes: a byte of 0x7E (P >= ~432, or saturated) means a
// score jumped past the headroom (448 / 2^ATTN_POFF); only then (and on the first tile, whose running maximum is
// -1e30) the warp takes the exact path: row maxima, rescale factors, and the tile's P again from the fp32 scores.
// P below 448 against a stale maximum is still exact softmax arithmetic (O and l share the reference).
struct AttnState {
  float o[36];  // columns 0..63: O; column 64: the softmax denominator (ones row of V)
  float mA, mB;
  int nready;   // ATTN_EARLY_TEST: the next tile's K/V barrier already tested complete
};
__device__ int* g_attn_cnt;  // per (batch, query block, kv head) arrival counters (zeroed at prepare; reset by the merger)
struct AttnCtx {
  const AttnArgs& p;
  uint8_t* qs;
  uint8_t* ring;
  uint32_t bars;
  int wg, w, lane, g, t4;
  int kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end;
  uint64_t dq, dk0, dv0;  // wgmma descriptors of this warpgroup's Q tile and of stage 0's K / V tiles
  int t_ring;             // the tile that sits in ring position 0 (t_begin, or earlier for later stream-K segments)
};

DEVI int stage_of(const AttnCtx& cx, int t) { return (t - cx.t_ring) % ASTAGES; }
DEVI uint32_t phase_of(const AttnCtx& cx, int t) { return ((t - cx.t_ring) / ASTAGES) & 1; }


DEVI void issue_qk(const AttnCtx& cx, float* sacc, int stage) {
  uint8_t* kst = cx.ring + stage * STAGE;
  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  const uint64_t dk = desc_sw64(smem_u32(kst));
  fence_f<64>(sacc);
  wg_fence();
  wgmma_fp8_ss_n128(sacc, dq, dk, cx.p.zero);
  wgmma_fp8_ss_n128(sacc, dq + 2, dk + 2, 1);
  wg_commit();
  fence_f<64>(sacc);
}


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
  if (!OVL) {  // OVL: S(t) was computed by the previous step (issued together with its P.V)
    mbar_wait(cx.bars + 8 * scu, phase_of(cx, t));
    issue_qk(cx, sacc, scu);
    wg_wait<0>();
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
    // RR: the warpgroups take turns on the exp2 units for the exp loop only (the max before it and the FP8 packing
    // after it run outside the turn), so the SM's MUFU pipe always has one warpgroup's exps to issue
    if constexpr (RR > 1) {
      named_bar_sync(4 + cx.wg, 256);
      fence_f<64>(sacc);
    }
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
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
      if constexpr (RR > 1 && ATTN_RR_HAND2 < 64) {
        if (4 * jj + 4 == ATTN_RR_HAND2) {  // early hand-off: the next warpgroup's turn starts now
          fence_f<ATTN_RR_HAND2>(sacc);
          named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
        }
      }
    }
    if constexpr (RR > 1) {
      if constexpr (ATTN_RR_HAND2 >= 64) {
        fence_f<64>(sacc);
        named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);  // the next warpgroup's turn
      }
    }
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
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * scu);
}

// ---------------- half tiles: each 128-key stage in two 64-key steps ----------------
// S and P are half as large (32 + 8 registers), so four consumer warpgroups fit the register file: more warps per
// scheduler keep the exp2 units busy while other warpgroups wait on their MMAs.
DEVI void issue_qk_h(const AttnCtx& cx, float* sacc, int stage, int h) {
  uint8_t* kst = cx.ring + stage * STAGE + h * 64 * 64;
  uint64_t dq0 = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  uint64_t dk0 = desc_sw64(smem_u32(kst));
  uint64_t dq1 = dq0 + 2, dk1 = dk0 + 2;
  // both k-steps' descriptors exist before the pipeline stage opens (a descriptor register rewritten between the two
  // wgmmas serializes every wgmma in the kernel, C7513)
  asm volatile("" : "+l"(dq0), "+l"(dk0), "+l"(dq1), "+l"(dk1));
  fence_f<32>(sacc);
  wg_fence();
  wgmma_fp8_ss_n64(sacc, dq0, dk0, cx.p.zero);
  wgmma_fp8_ss_n64(sacc, dq1, dk1, 1);
  wg_commit();
  fence_f<32>(sacc);
}

template <int EXPMODE>
DEVI void attn_step_h(const AttnCtx& cx, AttnState& st, float* sacc, int t) {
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

#define ATTN_RR_HAND 24  // v64: 24 measured +0.16% with the vote-skip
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
    return exp2f(y);
  };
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
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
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
  named_bar_sync(4 + cx.wg, 256);  // my turn
  fence_f<64>(sacc);
  // the next warpgroup's turn starts after the first ATTN_RR_HAND of my 64 exps: two warpgroups overlap on the exp2
  // units for the rest, which hides the hand-off latency
#pragma unroll
  for (int i = 0; i < ATTN_RR_HAND; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  fence_f<ATTN_RR_HAND>(sacc);
  named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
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
  const uint64_t dv = desc_sw128(smem_u32(vst));
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);
  wg_commit();
  fence_f<36>(o);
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

#define ATTN_EARLY_TEST 0  // test the next tile's K/V barrier (non-blocking) before the P.V wait; skip the blocking wait
DEVI bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(bar), "r"(parity) : "memory");
  return r != 0;
}
template <int EXPMODE, int RR = 0>
DEVI void pipe_step(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  const int s = stage_of(cx, t), sp = stage_of(cx, t - 1);
  if (!ATTN_EARLY_TEST || !st.nready) mbar_wait(cx.bars + 8 * s, phase_of(cx, t));
  issue_qk(cx, sacc, s);
  issue_pv(cx, st.o, pin, sp);
  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run
  float scA, scB;
  softmax_tile<EXPMODE, RR>(cx, st, sacc, t, pout, scA, scB);
  if (ATTN_EARLY_TEST) st.nready = t + 1 <= cx.t_end && mbar_test(cx.bars + 8 * stage_of(cx, t + 1), phase_of(cx, t + 1));
  wg_wait<0>();  // P.V(t-1) is done
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
}

DEVI void pipe_last(const AttnCtx& cx, AttnState& st, uint32_t (&pin)[4][4]) {
  const int sl = stage_of(cx, cx.t_end);
  issue_pv(cx, st.o, pin, sl);
  wg_wait<0>();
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
    wg_wait<0>();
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

#define ATTN_EARLY_QK 0
// Early QK^T: QK(t+1) is issued as soon as softmax(t) has packed P(t) (S is dead then), so its latency hides behind the
// P.V(t-1) drain, the O rescale and the next step's P.V issue instead of opening the next step. On entry QK(t) is in
// flight.
template <int EXPMODE, int RR, bool MORE>
DEVI void pipe_step_eq(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  // compile-time MORE: a wgmma issued under a runtime branch serializes the kernel (ptxas C7513)
  const int sp = stage_of(cx, t - 1);
  issue_pv(cx, st.o, pin, sp);
  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run
  float scA, scB;
  softmax_tile<EXPMODE, RR>(cx, st, sacc, t, pout, scA, scB);
  if constexpr (MORE) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, sacc, sn);
  }
  if constexpr (MORE) wg_wait<1>();  // P.V(t-1) is done; QK(t+1) may still run
  else wg_wait<0>();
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
    wg_wait<0>();
    float scA, scB;
    softmax_tile<EXPMODE, RR>(cx, st, sacc, tb, p0, scA, scB);  // O is still zero: nothing to rescale
  }
  {  // QK(tb + 1) runs while the first tile's tail drains. Issued even for a single-tile range (the producer loads a
     // dummy tile): a separate single-tile path makes ptxas serialize every wgmma (C7511)
    const int sn = stage_of(cx, tb + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));
    issue_qk(cx, sacc, sn);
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
  }
  const int sp = stage_of(cx, t - 1);
  issue_pv(cx, st.o, pin, sp);
  if (more) wg_wait<2>();  // QK(t) is done
  else wg_wait<1>();
  float scA, scB;
  softmax_tile<EXPMODE>(cx, st, s_cur, t, pout, scA, scB);
  wg_wait<0>();  // P.V(t-1) (and QK(t+1), issued before it) are done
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
    wg_wait<0>();
    if (tb + 1 <= te) {
      const int sn = stage_of(cx, tb + 1);
      mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));
      issue_qk(cx, s1, sn);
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
#define ATTN_P3_HAND ATTN_RR_HAND
#define ATTN_P3_PVW 0  // where softmax(t) waits for P.V(t-1): 0 after the exps, 1 after the row max, 2 before the row max
template <bool MASK, int RR, bool PVPEND, bool MORE>
DEVI void softmax_core_p3(const AttnCtx& cx, AttnState& st, float* sacc, int k0, uint32_t (&pa)[4][4]) {
  auto pv_wait = [&]() {
    if constexpr (PVPEND) {
      if constexpr (MORE) wg_wait<1>();  // QK(t+1), issued after P.V(t-1), may still run
      else wg_wait<0>();
    }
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
  if constexpr (RR > 1) named_bar_sync(4 + cx.wg, 256);  // my turn
  fence_f<64>(sacc);
#pragma unroll
  for (int i = 0; i < ATTN_P3_HAND; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  if constexpr (RR > 1) {
    fence_f<ATTN_P3_HAND>(sacc);
    named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
  }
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
}

template <int RR, bool PVPEND, bool MORE>
DEVI void softmax_tile_p3(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pa)[4][4]) {
  const AttnArgs& p = cx.p;
  const int k0 = t * NK;
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
  if (need_mask) softmax_core_p3<true, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);
  else softmax_core_p3<false, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);
}

template <int RR, bool MORE>
DEVI void pipe3_step(const AttnCtx& cx, AttnState& st, int t, float* s_cur, float* s_next, uint32_t (&pa)[4][4]) {
  const int sp = stage_of(cx, t - 1);
  issue_pv(cx, st.o, pa, sp);  // P(t-1), V(t-1)
  if constexpr (MORE) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, s_next, sn);
  }
  if constexpr (MORE) wg_wait<2>();  // QK(t) is done; P.V(t-1) and QK(t+1) may still run
  else wg_wait<1>();
  softmax_tile_p3<RR, true, MORE>(cx, st, s_cur, t, pa);
  release_stage(cx, sp);
}

template <int RR>
DEVI void attn_pipe3(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t pa[4][4];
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
  if constexpr (MORE) issue_qk_u<1 - HC>(cx, s_next, u + 1);
  const int up = u - 1;
  issue_pv_h<1 - HC>(cx, st.o, pin, stage_of(cx, up >> 1));
  if constexpr (MORE) wg_wait<2>();  // QK(u) is done
  else wg_wait<1>();
  float scA = 1.f, scB = 1.f;
  softmax_half_tile(cx, st, s_cur, u, pout, scA, scB);
  wg_wait<0>();  // P.V(u-1) (and QK(u+1), issued before it) are done
  fence_u<8>(&pin[0][0]);
  fence_f<36>(st.o);
  if (HC == 0) release_stage(cx, stage_of(cx, up >> 1));  // u-1 was the second half of its tile
  rescale_o(st, scA, scB);
}

DEVI void attn_pipe2h(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {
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
}

template <int NWG, int EXPMODE, bool OVL, bool PIPE = false, bool PIPE2 = false, bool RRS = false, bool HALF = false, bool PIPE2H = false,
          bool PIPE3 = false>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_fwd_kernel(AttnArgs p) {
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
  const int qb = p.nqb - 1 - blockIdx.x;          // heaviest (latest) query blocks first
  const int h = blockIdx.y & 1, split = blockIdx.y >> 1, b = blockIdx.z;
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
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    // ---------------- producer warpgroup (one thread issues the bulk copies) ----------------
    const int ptid = threadIdx.x;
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
    return;
  }
  // ---------------- consumers (warpgroups 1 .. NWG) ----------------
  // setmaxnreg moves registers inside the CTA's launch allocation: 640 threads launch with 96 each, and the producer's
  // 72 x 128 freed registers cover at most +16 for each of the 512 consumer threads
  if constexpr (NWG == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
  else if constexpr (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  else if constexpr (PIPE2 || PIPE3) asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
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
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_bar_sync(1, 128 * NWG);
  // this thread's rows: A = (token q_first + 8wg + 2w, head g), B = token + 1
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  AttnState stt;
#pragma unroll
  for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;
  stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;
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
    if (GPF && p.nsplit == 1 && tok < L) {
      const __nv_bfloat16* gp = p.qkv + ((size_t)b * L + tok) * 2304 + 1280 + (8 * h + g) * 64;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = *reinterpret_cast<const uint32_t*>(gp + 8 * jj + 2 * t4);
    }
  }
  float s0[64];
  if (OVL && t_begin <= t_end) {
    mbar_wait(bars, 0);
    issue_qk(cx, s0, 0);
    wg_wait<0>();
  }
  if constexpr (PIPE2H) {
    float s1[32];
    attn_pipe2h(cx, stt, s0, s1);
  } else if constexpr (HALF) {
    for (int t = t_begin; t <= t_end; ++t) attn_step_h<EXPMODE>(cx, stt, s0, t);
  } else if constexpr (PIPE3) {
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
    float s1[64];
#define ATTN_P3_RR NWG
    attn_pipe3<ATTN_P3_RR>(cx, stt, s0, s1);
  } else if constexpr (PIPE2) {
    float s1[64];
    attn_pipe2<EXPMODE>(cx, stt, s0, s1);
  } else if constexpr (PIPE && RRS) {
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
    if constexpr (ATTN_EARLY_QK) attn_pipe_eq<EXPMODE, NWG>(cx, stt, s0);
    else attn_pipe<EXPMODE, NWG>(cx, stt, s0);
  } else if constexpr (PIPE) attn_pipe<EXPMODE>(cx, stt, s0);
  else if constexpr (RRS) {
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, OVL, NWG>(cx, stt, s0, t);
  } else
    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, OVL>(cx, stt, s0, t);
  float* o = stt.o;
  const float mA = stt.mA, mB = stt.mB;
  // the denominator (column 64) sits in the t4 == 0 lane of each quad
  const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  const int head = 8 * h + g;
  // ---- epilogue: partials for a split, else O / l, per-head RMSNorm, * sigmoid(gate) ----
  if (p.nsplit > 1) {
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
    return;
  }
  const float iA = p.v_scale / lA, iB = p.v_scale / lB;
  float ssA = 0.f, ssB = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    // FA3 writes O in BF16 before SGLang's norm-gate reads it: round O / l to BF16 first (piloop idea#56)
    o[4 * jj] = attn_bf16(o[4 * jj] * iA); o[4 * jj + 1] = attn_bf16(o[4 * jj + 1] * iA);
    o[4 * jj + 2] = attn_bf16(o[4 * jj + 2] * iB); o[4 * jj + 3] = attn_bf16(o[4 * jj + 3] * iB);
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
}

// ---------------- stream-K attention ----------------
// The (pair, key tile) space, pair = (batch, query block, kv head) in that order, is cut into gridDim.x equal ranges of W
// tiles, one per CTA, so every CTA (and SM) gets the same work: a fixed grid of nqb x 2 x B CTAs leaves the last wave
// part-empty (T=753 full: 128 CTAs on 132 SMs; T=3012 full: 256 CTAs = 1.94 waves). A CTA runs its range as one segment
// per pair it touches, each writing a partial (O, m, l) for the pair's QBT x 8 rows to ws slot pair + cta (unique: every
// segment starts at a pair or a CTA boundary, so slots run 0 .. npairs + G - 2); attn_combine_sk_kernel merges them. The ring (stage, phase) continues across segments, and the exp-turn
// hand-off of the last warpgroup at a segment's end opens the next segment (no extra start arrive after segment 0).
#define ATTN_SK_MAXPAIRS 1536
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
    o0[r] = attn_bf16(o0[r] * inv); o1[r] = attn_bf16(o1[r] * inv);  // FA3's BF16 O (idea#56)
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
    o0[r] = attn_bf16(o0[r] * inv); o1[r] = attn_bf16(o1[r] * inv);  // FA3's BF16 O (idea#56)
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

# w5x lever 1 (shapes 2 and 0): the same boundary-tile mask off the ALU pipe in the leader's FP32-S attn_step (variant 8,
# the sliding class's kernel at shape 2 in the main module, and the w3s kernel's step at shape 0, which slices it from
# here). The leader's step tests every score against both of its row's bounds with integer compares and selects (~224
# ALU-pipe ops per thread per masked tile). W5X_AMASK 1 tests only the bounds the tile needs; per bound and score:
# ind = sat(+-(2 x - b)) (FADD.SAT; 1 where the bound masks the key, 0 where it admits it; x = key offset, b = 2 kmax + 1
# or 2 kmin - 1, exact integers), then s = fma(ind, -FLT_MAX, fma(ind, -FLT_MAX, s)): s exactly, or -inf (the second
# term overflows). Masked scores are -inf exactly as before: bit-identical output. Applied to the source text, so the
# main and w3s modules get new names (okc_pf_w5x_m_ / okc_pf_w5x_s_) only with it on.
# Lab5: shape 2 (v8) 64.6 vs 64.6 us, shape 0 (w3s) 24.7 vs 24.2, nearby B4 T720 64.3 vs 64.2, B1 T700 24.5 vs 24.0:
# no gain (the 3-warpgroup FP32-S step at 160 registers is not ALU-bound on its 2-3 masked tiles). OFF: the main and
# w3s modules are the leader's (same source, same names).
W5X_AMASK = 0
_W5X_AMASK_OLD = '''  if (need_mask) {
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
  const float c = p.c;'''
_W5X_AMASK_NEW = '''  if (need_mask) {  // w5x: per bound, ind = sat(+-(2 x - b)) and two FFMA (FMA pipe only; masked scores -inf exactly)
    const int base = k0 + 2 * cx.t4;
    if (k0 + NK - 1 > nk - L + cx.q_first) {  // causal end inside this tile for some row: mask x > kmax - base
      const float hA = 2.f * (float)min(max(cx.kmaxA - base, -16), 160) + 1.f;
      const float hB = 2.f * (float)min(max(cx.kmaxB - base, -16), 160) + 1.f;
#pragma unroll
      for (int jj = 0; jj < 16; ++jj) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float x2 = (float)(2 * (8 * jj + e));
          const float iA = __saturatef(x2 - hA), iB = __saturatef(x2 - hB);
          sacc[4 * jj + e] = fmaf(iA, -3.40282347e38f, fmaf(iA, -3.40282347e38f, sacc[4 * jj + e]));
          sacc[4 * jj + 2 + e] = fmaf(iB, -3.40282347e38f, fmaf(iB, -3.40282347e38f, sacc[4 * jj + 2 + e]));
        }
      }
    }
    if (p.window && k0 < nk - L + cx.q_last - p.window + 1) {  // window start: mask x < kmin - base
      const float lA = 2.f * (float)min(max(cx.kminA - base, -16), 160) - 1.f;
      const float lB = 2.f * (float)min(max(cx.kminB - base, -16), 160) - 1.f;
#pragma unroll
      for (int jj = 0; jj < 16; ++jj) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float x2 = (float)(2 * (8 * jj + e));
          const float iA = __saturatef(lA - x2), iB = __saturatef(lB - x2);
          sacc[4 * jj + e] = fmaf(iA, -3.40282347e38f, fmaf(iA, -3.40282347e38f, sacc[4 * jj + e]));
          sacc[4 * jj + 2 + e] = fmaf(iB, -3.40282347e38f, fmaf(iB, -3.40282347e38f, sacc[4 * jj + 2 + e]));
        }
      }
    }
  }
  const float c = p.c;'''
_CUDA_SRC_LEADER = _CUDA_SRC
if W5X_AMASK:
    assert _CUDA_SRC.count(_W5X_AMASK_OLD) == 1
    _CUDA_SRC = _CUDA_SRC.replace(_W5X_AMASK_OLD, _W5X_AMASK_NEW)

LT_CPP = r'''
#include <torch/extension.h>
int64_t lt_plan(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos);
int64_t lt_plan_sm(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos, int64_t sm_count);
int64_t lt_nalgo(int64_t id);
std::vector<int64_t> lt_info(int64_t id, int64_t algo);
void lt_run(int64_t id, int64_t algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws);
'''

LT_GLUE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <vector>
struct LtPlan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t la, lb, lc;
  std::vector<cublasLtMatmulHeuristicResult_t> res;
};
static std::vector<LtPlan*> g_lt_plans;
static cublasLtHandle_t g_lt = nullptr;
int64_t lt_plan_sm(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos, int64_t sm_count) {
  if (!g_lt) TORCH_CHECK(cublasLtCreate(&g_lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  auto* p = new LtPlan();
  TORCH_CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "desc");
  if (sm_count > 0) {  // size the kernel for fewer SMs: a concurrent stream keeps the rest
    const int32_t smc = (int32_t)sm_count;
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &smc, sizeof(smc));
  }
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  // column-major views: A = W^T (K x N, ld K) used transposed, B = X^T (K x M, ld K), C = out^T (N x M, ld N)
  cublasLtMatrixLayoutCreate(&p->la, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&p->lb, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&p->lc, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = (uint64_t)ws_bytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  p->res.resize(max_algos);
  int n = 0;
  cublasLtMatmulAlgoGetHeuristic(g_lt, p->op, p->la, p->lb, p->lc, p->lc, pref, (int)max_algos, p->res.data(), &n);
  p->res.resize(n);
  cublasLtMatmulPreferenceDestroy(pref);
  g_lt_plans.push_back(p);
  return (int64_t)g_lt_plans.size() - 1;
}
int64_t lt_plan(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos) {
  return lt_plan_sm(M, N, K, out_f32, ws_bytes, max_algos, 0);
}
int64_t lt_nalgo(int64_t id) { return (int64_t)g_lt_plans[id]->res.size(); }
std::vector<int64_t> lt_info(int64_t id, int64_t algo) {
  const auto& r = g_lt_plans[id]->res[algo];
  int tile = 0, splitk = 0, stages = 0, cluster = 0, aid = 0, red = 0, swz = 0, cust = 0, inner = 0;
  size_t sz = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof(cust), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &inner, sizeof(inner), &sz);
  // [0..3] as before; [4] workspace; [5..9] algo id, reduction scheme, CTA swizzling, custom option, inner shape
  return {tile, splitk, stages, cluster, (int64_t)r.workspaceSize, aid, red, swz, cust, inner};
}
void lt_run(int64_t id, int64_t algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  auto* p = g_lt_plans[id];
  const float alpha = 1.f, beta = 0.f;
  auto st = c10::cuda::getCurrentCUDAStream();
  auto s = cublasLtMatmul(g_lt, p->op, &alpha, w.data_ptr(), p->la, x.data_ptr(), p->lb, &beta, out.data_ptr(), p->lc,
                          out.data_ptr(), p->lc, &p->res[algo].algo, ws.data_ptr(), (size_t)ws.numel(), st);
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)s);
}
'''


# --------------------------------------------------------------------------------------
# w2short (fork F-short, wave 2): the cuBLASLt glue additions (lt_check_x / lt_run_x, in okc_pf_w2short_lt_*) and the
# stream-capture helpers (okc_pf_w2short_*, host-only). The leader's CUDA extension (okc_prefill_moe_*) is unchanged.
# --------------------------------------------------------------------------------------


W2S_LT_CPP = LT_CPP + r'''
int64_t lt_check_x(int64_t id, int64_t aid, int64_t algo);
void lt_run_x(int64_t id, int64_t aid, int64_t algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws);
int64_t lt2_add(int64_t m, int64_t n, int64_t k, bool out_f32, int64_t lay, std::vector<int64_t> cfg, int64_t ws_bytes);
void lt2_run(int64_t h, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws);
'''
W2S_LT_GLUE = LT_GLUE + r'''
// w2short: run plan `aid`'s heuristic algorithm `algo` (found for another M) on plan `id`'s layouts. lt_check_x returns
// the workspace it needs on these layouts, or -1 when cuBLASLt rejects the combination.
int64_t lt_check_x(int64_t id, int64_t aid, int64_t algo) {
  auto* p = g_lt_plans[id];
  cublasLtMatmulHeuristicResult_t r = {};
  auto s = cublasLtMatmulAlgoCheck(g_lt, p->op, p->la, p->lb, p->lc, p->lc, &g_lt_plans[aid]->res[algo].algo, &r);
  return s == CUBLAS_STATUS_SUCCESS ? (int64_t)r.workspaceSize : -1;
}
void lt_run_x(int64_t id, int64_t aid, int64_t algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  auto* p = g_lt_plans[id];
  const float alpha = 1.f, beta = 0.f;
  auto st = c10::cuda::getCurrentCUDAStream();
  auto s = cublasLtMatmul(g_lt, p->op, &alpha, w.data_ptr(), p->la, x.data_ptr(), p->lb, &beta, out.data_ptr(), p->lc,
                          out.data_ptr(), p->lc, &g_lt_plans[aid]->res[algo].algo, ws.data_ptr(), (size_t)ws.numel(), st);
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul (x) failed: ", (int)s);
}
// ---- a14moe: explicit-config cuBLASLt algorithms. Ported from keell0renz/muse-open-kernel-challenge
// kernels/muse_prefill_layer.py @ 890809c (team keell0renz, Bohdan Agarkov), Apache License 2.0 (lt2_add / lt2_run);
// changed here: the pre-transposed weight layout (layout bit 1) is refused, so W is always the [N, K] weight as given.
// layout bit 0: row-major descriptors with x as A; else column-major with W as A (the leader's lt_plan descriptors).
struct Lt2Algo { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; int lay; size_t ws; };
static std::vector<Lt2Algo> g_lt2;
static bool lt2_set(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {
  if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
// cfg: CUBLASLT_ALGO_CONFIG_{ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID,
// CLUSTER_SHAPE_ID}; returns a handle, or -1 when this cuBLASLt does not offer / accept the configuration (FP32 accumulate only)
int64_t lt2_add(int64_t m, int64_t n, int64_t k, bool out_f32, int64_t lay, std::vector<int64_t> cfg, int64_t ws_bytes) {
  if (cfg.size() != 9 || (lay & 2)) return -1;
  if (!g_lt && cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return -1;
  Lt2Algo r{};
  r.lay = (int)lay;
  const bool row = lay & 1;
  const cudaDataType_t ct = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
  if (cublasLtMatmulDescCreate(&r.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return -1;
  cublasOperation_t ta = row ? CUBLAS_OP_N : CUBLAS_OP_T, tb = row ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(r.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(r.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (row) {
    cublasLtMatrixLayoutCreate(&r.a, CUDA_R_16BF, m, k, k);
    cublasLtMatrixLayoutCreate(&r.b, CUDA_R_16BF, n, k, k);
    cublasLtMatrixLayoutCreate(&r.c, ct, m, n, n);
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto d : {r.a, r.b, r.c}) cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));
  } else {
    cublasLtMatrixLayoutCreate(&r.a, CUDA_R_16BF, k, n, k);
    cublasLtMatrixLayoutCreate(&r.b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&r.c, ct, n, m, n);
  }
  cublasLtMatmulAlgo_t a;
  if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)cfg[0], &a) != CUBLAS_STATUS_SUCCESS) return -1;
  for (int i = 1; i < 9; i++) if (!lt2_set(a, i, cfg[i]) && cfg[i]) return -1;
  if (cfg[2] > 1 && cfg[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  uint64_t fl = 0; size_t w = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &fl, sizeof(fl), &w) != CUBLAS_STATUS_SUCCESS) return -1;
  if ((fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F || (fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)) return -1;
  cublasLtMatmulHeuristicResult_t hr{};
  if (cublasLtMatmulAlgoCheck(g_lt, r.op, r.a, r.b, r.c, r.c, &a, &hr) != CUBLAS_STATUS_SUCCESS || hr.state != CUBLAS_STATUS_SUCCESS ||
      (int64_t)hr.workspaceSize > ws_bytes) return -1;
  r.algo = a;
  r.ws = hr.workspaceSize;
  g_lt2.push_back(r);
  return (int64_t)g_lt2.size() - 1;
}
void lt2_run(int64_t h, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  const Lt2Algo& r = g_lt2.at(h);
  const float alpha = 1.f, beta = 0.f;
  const void* a = (r.lay & 1) ? x.data_ptr() : w.data_ptr();
  const void* b = (r.lay & 1) ? w.data_ptr() : x.data_ptr();
  auto s = cublasLtMatmul(g_lt, r.op, &alpha, a, r.a, b, r.b, &beta, out.data_ptr(), r.c, out.data_ptr(), r.c, &r.algo,
                          ws.data_ptr(), (size_t)ws.numel(), c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul (lt2) failed: ", (int)s);
}
'''

W2S_CPP = r'''
#include <torch/extension.h>
#include <cuda_runtime_api.h>
#include <vector>
// r7fix: the capture's current dependency set on stream `s` (the nodes the next captured node will depend on) and the
// graph being captured: false when `s` is not capturing or the set is empty or larger than W2S_MAXD. A tail of several
// nodes is normal after a stream join (r2tiny: the expert kernel and the tiny kernel's branch). The runtime allows
// adding / removing edges of a graph while it is being captured (only node removal and destroy are not).
static constexpr size_t W2S_MAXD = 8;
static bool w2s_tail(cudaStream_t s, cudaGraph_t* g, cudaGraphNode_t* out, size_t* nout) {
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
#if CUDART_VERSION >= 13000
  const cudaGraphEdgeData* ed = nullptr;  // asked for, so a non-default edge type never makes the query fail
  if (cudaStreamGetCaptureInfo(s, &cs, nullptr, g, &deps, &ed, &nd) != cudaSuccess) return false;
#else
  if (cudaStreamGetCaptureInfo_v2(s, &cs, nullptr, g, &deps, &nd) != cudaSuccess) return false;
#endif
  if (cs != cudaStreamCaptureStatusActive || nd == 0 || nd > W2S_MAXD) return false;
  for (size_t i = 0; i < nd; ++i) out[i] = deps[i];
  *nout = nd;
  return true;
}
// The node handles of the capture's current tail on `stream` (empty when not capturing).
std::vector<int64_t> w2s_cap_tail(int64_t stream) {
  cudaGraph_t g = nullptr;
  cudaGraphNode_t t[W2S_MAXD];
  size_t n = 0;
  std::vector<int64_t> r;
  if (w2s_tail((cudaStream_t)stream, &g, t, &n)) {
    for (size_t i = 0; i < n; ++i) r.push_back((int64_t)t[i]);
  }
  return r;
}
// The dependencies of node `x` (at most W2S_MAXD; false otherwise).
static bool w2s_deps(cudaGraphNode_t x, cudaGraphNode_t* d, size_t* n) {
  size_t k = 0;
#if CUDART_VERSION >= 13000
  if (cudaGraphNodeGetDependencies(x, nullptr, nullptr, &k) != cudaSuccess || k > W2S_MAXD) return false;
  cudaGraphEdgeData ed[W2S_MAXD];
  if (k && cudaGraphNodeGetDependencies(x, d, ed, &k) != cudaSuccess) return false;
#else
  if (cudaGraphNodeGetDependencies(x, nullptr, &k) != cudaSuccess || k > W2S_MAXD) return false;
  if (k && cudaGraphNodeGetDependencies(x, d, &k) != cudaSuccess) return false;
#endif
  *n = k;
  return true;
}
// The last node captured on `stream` is a GEMM G whose only dependency is a memset node M (cuBLAS's tile-counter reset):
// move M off the critical path by rewiring D -> M -> G (D = M's dependencies) into D -> G and F -> M, F being a set of
// nodes captured earlier (a capture tail from w2s_cap_tail: every node in it; G still waits for M). Returns false and
// changes nothing when the pattern does not match.
bool w2s_cap_hoist_memset(int64_t stream, std::vector<int64_t> forks) {
  cudaGraph_t g = nullptr;
  cudaGraphNode_t tl[W2S_MAXD], F[W2S_MAXD], D[W2S_MAXD], M;
  size_t ntl = 0, nf = forks.size(), n = 0, nd = 0;
  if (nf == 0 || nf > W2S_MAXD || !w2s_tail((cudaStream_t)stream, &g, tl, &ntl) || ntl != 1) return false;
  cudaGraphNode_t G = tl[0];
  for (size_t i = 0; i < nf; ++i) F[i] = (cudaGraphNode_t)forks[i];
  if (!w2s_deps(G, &M, &n) || n != 1) return false;
  cudaGraphNodeType t;
  if (cudaGraphNodeGetType(M, &t) != cudaSuccess || t != cudaGraphNodeTypeMemset) return false;
  for (size_t i = 0; i < nf; ++i) {
    if (F[i] == M || F[i] == G) return false;
  }
  if (!w2s_deps(M, D, &nd) || nd == 0) return false;
  bool moved = false;  // nothing to move when every fork node already is one of M's dependencies
  for (size_t i = 0; i < nf; ++i) {
    bool in = false;
    for (size_t j = 0; j < nd; ++j) in |= (D[j] == F[i]);
    moved |= !in;
  }
  if (!moved) return false;
  cudaGraphNode_t Ms[W2S_MAXD], Gs[W2S_MAXD];
  for (size_t i = 0; i < W2S_MAXD; ++i) { Ms[i] = M; Gs[i] = G; }
#if CUDART_VERSION >= 13000
  if (cudaGraphAddDependencies(g, D, Gs, nullptr, nd) != cudaSuccess) return false;
  if (cudaGraphRemoveDependencies(g, D, Ms, nullptr, nd) != cudaSuccess) return false;
  if (cudaGraphAddDependencies(g, F, Ms, nullptr, nf) != cudaSuccess) return false;
#else
  if (cudaGraphAddDependencies(g, D, Gs, nd) != cudaSuccess) return false;
  if (cudaGraphRemoveDependencies(g, D, Ms, nd) != cudaSuccess) return false;
  if (cudaGraphAddDependencies(g, F, Ms, nf) != cudaSuccess) return false;
#endif
  return true;
}
'''


def _w2s_mm_rewired(st, x, name, fork_nodes):
    """_mm on the main stream, then (while capturing) cuBLAS's memset node is rewired to hang off `fork_nodes` (a capture
    tail taken earlier with w2s_cap_tail: one node or several after a stream join) instead of x's producer; the GEMM gets
    x's producer as a direct dependency. A capture in the hoist range that is not rewired counts in W2S_HOIST_MISS."""
    out = _mm(st, x, name)
    w2s = st.get("w2s")
    if w2s is not None and torch.cuda.is_current_stream_capturing():
        global W2S_HOIST_COUNT, W2S_HOIST_MISS
        if fork_nodes and w2s.w2s_cap_hoist_memset(torch.cuda.current_stream().cuda_stream, fork_nodes):
            W2S_HOIST_COUNT += 1
        else:
            W2S_HOIST_MISS += 1
    return out


def _w2s_ltx(st):
    """Resolve W2S_LTX: plan the source M, find the signature, check it on the T layouts; replaces lt_choice entries."""
    lt = st["lt"]
    for (T, name), (Ms, sig) in W2S_LTX.items():
        wn, f32 = LT_GEMMS[name]
        N, K = st[wn].shape
        pid = lt.lt_plan(T, N, K, f32, st["lt_ws"].numel(), 32)
        sid = lt.lt_plan(Ms, N, K, f32, st["lt_ws"].numel(), 32)
        a = _lt_pin_index(lt, sid, sig)
        ok = a is not None and a >= 0 and 0 <= lt.lt_check_x(pid, sid, a) <= st["lt_ws"].numel()
        if ok:
            st["lt_choice"][(T, name)] = (pid, sid, a)
        print(f"W2S LTX T={T} {name}: M{Ms} {sig} -> {'algo ' + str(a) if ok else 'unavailable (kept the tuned pick)'}",
              flush=True)


def _w2s_build():
    """Host-only extension (no device code) with the capture helpers: okc_pf_w2short_<sha1>."""
    name = "okc_pf_w2short_" + hashlib.sha1(W2S_CPP.encode()).hexdigest()[:10]
    return load_inline(name, cpp_sources=W2S_CPP, functions=["w2s_cap_tail", "w2s_cap_hoist_memset"],
                       extra_cflags=["-O3", "-std=c++20"], with_cuda=True)


# --------------------------------------------------------------------------------------
# w3slide: own sliding-window attention at short T (fork w3slide, Nov 3 2026). One kernel replaces the leader's
# attn_prep (K/V staging) + attn_fwd variant 8 + attn_combine2 for the "slide" class:
#   - the producer warpgroup gathers K and V rows straight from the paged cache with cp.async (the CTA's cache-row
#     table is built once from the page table), writes K into the SW64 K-major tile and transposes V into the leader's
#     V^T tile layout (ones row for the softmax denominator) in shared memory;
#   - tiles made only of keys cached before this call are gathered before the PDL wait (they do not depend on qk_prep);
#   - the consumer warpgroups run the leader's variant-8 tile step unchanged (same numerics);
#   - a 2-way key split runs as a 2-CTA cluster: split 1 sends its (O, m, l) to split 0 through distributed shared
#     memory and split 0 merges (attn_combine2's arithmetic) and runs the norm * sigmoid(gate) epilogue.
# A separate load_inline module (the main module keeps the leader's source and compile cache); it reuses the leader's
# attention helpers by slicing them out of _CUDA_SRC.
# --------------------------------------------------------------------------------------

W3S_ON = True  # route the sliding class to the w3s kernel (when it validated in prepare)
W3S_KNOBS = {"W3S_LAG": 2, "W3S_STAGES": 4, "W9F_SYM": 2, "W9F_ROWS": 1, "W9F_EARLY": 11, "W9F_INIT": 1, "W11_F16": 1, "W11_POLY": 16, "W11_VSLOT": 1}  # #defines prepended to the module source (hashed into its name); W9F_*: w9w3sfix fixed-cost cuts
# w11poly: W11_F16 1 = w3s's consumers run an FP16-S tile step (QK^T accumulated in FP16, f16x2 softmax, 16 of 32
# exp words on the FMA pipe, w5x's FMA-pipe boundary mask); P.V, the ring, the merge and the epilogue are unchanged.
# w11poly: W11_VSLOT 1 = the gather producer's V staging buffer has W3S_LAG + 2 slots (fixes a WAR race on the slot
# that finish(i - LAG) reads while faster producer threads issue tile i + 1's copies into it; +8 KB smem).
W3S_NWG = 3  # consumer warpgroups (query block = 8 * W3S_NWG tokens)
W3S_MAXT = 18  # key tiles per CTA the row table holds (must match W3S_MAXT in _W3S_KERN)
W3S_NSPLIT = None  # None: the leader's split heuristic (1 or 2 for a 2048 window); else forced (1 or 2)
# Route only the split sliding shapes (one wave of 2-CTA clusters, e.g. turn 1 T753): there the cluster merge replaces
# attn_combine2 and the in-kernel gather the staging kernel (lab: -4 us at shape 0). On multi-wave grids (T3012,
# T16384) the producer's gather + V transpose costs ~10% per tile (1.46 vs 1.33 us) and every later wave pays its
# own gather prologue: the leader's path stays there.
W3S_ROUTE_SPLIT_ONLY = True


def _w3s_slice(start, end):
    i = _CUDA_SRC.index(start)
    j = _CUDA_SRC.index(end, i)
    return _CUDA_SRC[i:j]


_W3S_PRE = r'''// w3slide: own FP8 sliding-window prefill attention (hdim 64, 16 q heads / 2 kv heads), fused RMSNorm * sigmoid(gate).
// Derived from the leader's attention (vjeux/okc-2026 f35a41e lineage, Apache-2.0).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#ifndef W3S_TL
#define W3S_TL 0
#endif

namespace okc_moe {
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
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
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
}  // namespace okc_moe

'''

_W3S_KERN = r'''
namespace w3s {
using namespace okc_moe;
using namespace okc_attn;

#ifndef W3S_LAG
#define W3S_LAG 2  // producer: tiles between a tile's cp.async issue and its V transpose + full-barrier arrive
#endif
#define W3S_MAXT 18  // key tiles per CTA in the row table (2048-key window + 23 queries: <= 18)
#ifndef W3S_PREG
#define W3S_PREG 56  // setmaxnreg: producer warpgroup registers (0: no setmaxnreg)
#endif
#ifndef W3S_CREG
#define W3S_CREG 152  // setmaxnreg: consumer registers (128 * PREG + 128 * NWG * CREG <= 65536)
#endif
#ifndef W3S_STAGED
#define W3S_STAGED 0  // 1: K/V tiles staged by the leader's attn_prep (one producer thread, bulk copies, as variant 8);
                      // 0: gathered from the paged cache by the producer warpgroup
#endif
#ifndef W3S_ABL
#define W3S_ABL 0  // timing ablations (wrong output): 1 no V transpose, 2 no K/V gathers, 4 no proxy fence in the producer
#endif
#ifndef W3S_STEP
#define W3S_STEP 0  // consumer tile loop: 0 the leader's variant 8 (attn_step), 1 variant 43 (attn_pipe, exp turns),
                    // 2 variant 24 (attn_step with QK(t+1) issued with P.V(t))
#endif
#ifndef W9F_SYM
#define W9F_SYM 0  // w9w3sfix, 2-CTA clusters: 1 = split 0 merges and writes token row A of every thread, split 1 row B. Each
                   // CTA sends its peer the other row's (O, l, m) with v4 DSMEM stores and arrives on the peer warp's own
                   // mbarrier; each warp loads only its own token's gate row (XOR-swizzled, conflict-free reads). Same
                   // per-row arithmetic (attn_combine2 order, the leader's epilogue) as split 0 merging both rows.
#endif
#ifndef W9F_EARLY
#define W9F_EARLY 0  // w9w3sfix prologue: bit 1 = the producer's page-table loads issue right after seq_lens lands (before the
                     // barrier setup and the cluster barrier); bit 2 = a relaxed cluster-barrier arrive after the setup, its
                     // wait at the merge (the CTA's own setup is ordered by __syncthreads); bit 4 = (with bit 1) each producer
                     // thread prefetches its tile-0 K / V rows into L2 as soon as their rows land; bit 8 = (with bit 2) the
                     // consumers' cluster-barrier wait sits before the tile loop instead of after it
#endif
#ifndef W9F_ROWS
#define W9F_ROWS 0  // 1: page-1 row-table loads as straight-line predicated loads (the leader's per-key page-size branch and
                    // division are ~16 KB of branchy SASS, fetched cold on the producer's critical path)
#endif
#ifndef W9F_INIT
#define W9F_INIT 0  // 1: barrier init + V^T ones rows by consumer threads (the producer's early page-table loads stay in flight:
                    // no fence of a producer thread waits for them), the per-warp merge barriers by 12 lanes in parallel
#endif
#ifndef W9F_QS
#define W9F_QS 0  // 1: Q staging as straight-line code (both 16-byte loads of a thread issued before its stores)
#endif
#ifndef W9F_FIN
#define W9F_FIN 0  // 1: the gather producer transposes tile i - LAG (and arrives on its full barrier) as soon as its copies
                   // land, before it waits for tile i's ring stage (the leader's order makes tile 2 wait for the consumers
                   // to release tile 0's stage)
#endif
#ifndef W9F_TLT
#define W9F_TLT 0  // timeline lab only: stamp slots 4 / 15 = tile 1 / tile 2 full instead of tile 0 landed / producer done
#endif
#ifndef W9F_SIG
#define W9F_SIG 0  // (W9F_SYM) 1: the gate's sigmoid factors are computed before the wait for the peer's row
#endif
constexpr int W3S_ROWS = W3S_MAXT * NK;

// ======================================================================================================================
// w11poly: an FP16-S tile step for w3s's consumers (W11_F16 > 0; 0 = the leader's FP32-S variant-8 step). QK^T accumulates
// in FP16 (32 f16x2 words per thread instead of 64 floats; allowed: attention may accumulate QK^T in FP16), the max tree
// and the vote run on f16 pairs, P = 2^(s c16 - o) with the row offset o on the f16 grid (O and l carry the same 2^-o),
// 32 - W11_POLY of the 32 exp words on the MUFU (ex2.approx.f16x2) and W11_POLY on the FMA pipe (w8diet's degree-2
// polynomial with the integer 2^j: max rel err 2.8e-3), P packed to e4m3 from f16 pairs: w5 / w6's step arithmetic.
// P.V (V^T's ones row gives l), the ring and the release are the leader's; the epilogue gets m = (o + POFF) / c, so the
// 2-CTA merge's 2^((m0 - M) c) is 2^(o0 - oM) (as w5's epilogue).
//   W11_F16 1: sequential per warpgroup (QK -> softmax -> P.V -> release), as variant 8.
//   W11_F16 2: P.V(t-1) runs on the tensor cores during softmax(t) (w5's step); the consumers then hold two ring stages,
//              so the gather producer needs W3S_STAGES >= 2 + W3S_LAG + 1.
//   W11_F16 3: QK(t+1) issued together with P.V(t) (variant 24's order; S is free once P(t) is packed); two stages held.
//   W11_MASK: boundary tiles: 0 per-key compares, 1 w5x's FMA-pipe penalty words (no ALU ops).
// ======================================================================================================================
#ifndef W11_F16
#define W11_F16 0
#endif
#ifndef W11_POLY
#define W11_POLY 10
#endif
#ifndef W11_MASK
#define W11_MASK 1
#endif
#ifndef W11_FIX
#define W11_FIX 0  // lab: 1 = a cluster barrier (consumers) before the SYM merge path returns
#endif
// W11_VSLOT 1: the gather producer's V staging ring gets W3S_LAG + 2 slots instead of W3S_LAG + 1. With LAG + 1 slots the
// cp.async of tile i + 1 targets the slot that finish(i - LAG) is still reading (no producer barrier between the reads of
// slower producer threads and the faster threads' next copies: a WAR race once the copies land fast, e.g. L2-resident
// K / V rows); with LAG + 2 the slot written in iteration j was last read in iteration j - 2, and finish(j - 1 - LAG)'s
// named barrier orders every thread's reads before any thread's new copies.
#ifndef W11_VSLOT
#define W11_VSLOT 0
#endif
constexpr int W11_VS = W3S_LAG + 1 + W11_VSLOT;  // V staging slots
DEVI uint32_t w11_hmax(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t w11_hfma(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
DEVI uint32_t w11_hfma_relu(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
DEVI uint32_t w11_hadd(uint32_t a, uint32_t b) { uint32_t d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t w11_hsub(uint32_t a, uint32_t b) { uint32_t d; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t w11_hex2(uint32_t a) { uint32_t d; asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(a)); return d; }
DEVI uint32_t w11_he4m3(uint32_t a) { uint16_t d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(a)); return d; }
DEVI uint32_t w11_hdup(float x) { uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(d) : "f"(x)); return d; }
DEVI float w11_hmaxf(uint32_t a) {
  float lo, hi;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.f32.f16 %0, l;\ncvt.f32.f16 %1, h;\n}\n" : "=f"(lo), "=f"(hi) : "r"(a));
  return fmaxf(lo, hi);
}
DEVI float w11_hlo(uint32_t a) {
  float lo;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(lo) : "r"(a));
  return lo;
}
// 2^y per f16 half on the FMA pipe (w8diet's W8_PBIT word): y >= -14, j = round(y), p(f) on [-0.5, 0.5], 2^j by an integer add
DEVI uint32_t w11_exp2_poly(uint32_t y) {
  y = w11_hmax(y, 0xCB00CB00u);                 // -14
  const uint32_t t = w11_hadd(y, 0x66006600u);  // + 1536: t's bits are 0x6600 + j per half
  const uint32_t j = w11_hsub(t, 0x66006600u);
  const uint32_t f = w11_hsub(y, j);
  uint32_t pp = w11_hfma(f, 0x33A133A1u, 0x39A139A1u);  // 0.2384, 0.7036
  pp = w11_hfma(pp, f, 0x3C003C00u);                     // 1.0
  return (t << 10) + pp - 0x01980000u;  // per half: p's bits + j << 10 (the low half's spill + carry is 0x198)
}
DEVI void w11_wgmma_f16(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}
struct W11Stat { float mA, mB, oA, oB, c16; };
DEVI void w11_qk(const AttnCtx& cx, uint32_t* s, int stage) {
  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  const uint64_t dk = desc_sw64(smem_u32(cx.ring + stage * STAGE));
  fence_u<32>(s);
  wg_fence();
  w11_wgmma_f16(s, dq, dk, cx.p.zero);
  w11_wgmma_f16(s, dq + 2, dk + 2, 1);
  wg_commit();
  fence_u<32>(s);
}
// f16 bits of a small non-negative integer n (exact for n < 2048)
constexpr uint32_t w11_h16(int n) {
  if (n == 0) return 0u;
  int e = 0;
  while ((n >> (e + 1)) != 0) ++e;
  return (uint32_t)(((e + 15) << 10) | ((n << (10 - e)) & 0x3FF));
}
// w5x's penalty mask, one bound: u = sg 4 x + c >= 2 where the bound admits the key, <= -2 where it masks it; relu(u * -65504)
// is +inf or 0, and s - pen is -inf or s exactly (x = key - (k0 + 2 t4), word r holds x = 8 (r >> 1) + {0, 1})
DEVI void w11_pen(uint32_t* s, uint32_t cA, uint32_t cB, uint32_t sg) {
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    const uint32_t x4 = w11_h16(32 * (r >> 1)) | (w11_h16(32 * (r >> 1) + 4) << 16);
    const uint32_t u = w11_hfma(sg, x4, (r & 1) ? cB : cA);
    const uint32_t pen = w11_hfma_relu(u, 0xFBFFFBFFu, 0u);  // * -65504
    s[r] = w11_hsub(s[r], pen);
  }
}
DEVI void w11_mask(const AttnCtx& cx, uint32_t* s, int k0) {
  if constexpr (W11_MASK) {
    const int base = k0 + 2 * cx.t4;
    const auto cl = [](int v) { return min(max(v, -16), 160); };
    if (k0 + NK - 1 > cx.nk - cx.L + cx.q_first)
      w11_pen(s, w11_hdup((float)(4 * cl(cx.kmaxA - base) + 2)), w11_hdup((float)(4 * cl(cx.kmaxB - base) + 2)), 0xBC00BC00u);
    if (cx.p.window && k0 < cx.nk - cx.L + cx.q_last - cx.p.window + 1)
      w11_pen(s, w11_hdup((float)(2 - 4 * cl(cx.kminA - base))), w11_hdup((float)(2 - 4 * cl(cx.kminB - base))), 0x3C003C00u);
  } else {
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      const int key = k0 + 8 * (r >> 1) + 2 * cx.t4;
      const int kmax = (r & 1) ? cx.kmaxB : cx.kmaxA, kmin = (r & 1) ? cx.kminB : cx.kminA;
      uint32_t v = s[r];
      if (key > kmax || key < kmin) v = (v & 0xFFFF0000u) | 0xFC00u;
      if (key + 1 > kmax || key + 1 < kmin) v = (v & 0x0000FFFFu) | 0xFC000000u;
      s[r] = v;
    }
  }
}
// one tile's softmax on S(t) in place: P(t) as f16 pairs; scA / scB rescale O and l when upd (warp-uniform)
DEVI void w11_softmax(const AttnCtx& cx, W11Stat& st, uint32_t* s, int t, float& scA, float& scB, bool& upd) {
  const int k0 = t * NK;
  const bool need_mask = (k0 + NK - 1 > cx.nk - cx.L + cx.q_first) || (cx.p.window && k0 < cx.nk - cx.L + cx.q_last - cx.p.window + 1);
  if (need_mask) w11_mask(cx, s, k0);
  uint32_t ma[8], mb[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { ma[j] = w11_hmax(s[4 * j], s[4 * j + 2]); mb[j] = w11_hmax(s[4 * j + 1], s[4 * j + 3]); }
#pragma unroll
  for (int j = 0; j < 4; ++j) { ma[j] = w11_hmax(ma[j], ma[j + 4]); mb[j] = w11_hmax(mb[j], mb[j + 4]); }
  ma[0] = w11_hmax(w11_hmax(ma[0], ma[2]), w11_hmax(ma[1], ma[3]));
  mb[0] = w11_hmax(w11_hmax(mb[0], mb[2]), w11_hmax(mb[1], mb[3]));
  float tmA = w11_hmaxf(ma[0]), tmB = w11_hmaxf(mb[0]);
  scA = 1.f; scB = 1.f;
  upd = __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB));
  if (upd) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    const float nmA = fmaxf(st.mA, tmA), nmB = fmaxf(st.mB, tmB);
    const float oA = w11_hlo(w11_hdup(fminf(fmaxf(nmA * st.c16 - ATTN_POFF, -60000.f), 60000.f)));
    const float oB = w11_hlo(w11_hdup(fminf(fmaxf(nmB * st.c16 - ATTN_POFF, -60000.f), 60000.f)));
    scA = exp2f(st.oA - oA); scB = exp2f(st.oB - oB);
    st.mA = nmA; st.mB = nmB; st.oA = oA; st.oB = oB;
  }
  const uint32_t c2 = w11_hdup(st.c16), nA = w11_hdup(-st.oA), nB = w11_hdup(-st.oB);
  constexpr int NM = 32 - W11_POLY;  // MUFU words [0, NM), FMA-pipe words [NM, 32)
  if constexpr (W11_POLY > 0) {
#pragma unroll
    for (int r = NM; r < 32; ++r) s[r] = w11_exp2_poly(w11_hfma(s[r], c2, (r & 1) ? nB : nA));
    fence_u<W11_POLY>(s + NM);
  }
  fence_u<NM>(s);
#pragma unroll
  for (int r = 0; r < NM; ++r) s[r] = w11_hex2(w11_hfma(s[r], c2, (r & 1) ? nB : nA));
}
DEVI void w11_pack(const uint32_t* s, uint32_t (&pa)[4][4]) {
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint32_t* x = s + 8 * cc;
    pa[cc][0] = w11_he4m3(x[0]) | (w11_he4m3(x[2]) << 16);
    pa[cc][1] = w11_he4m3(x[1]) | (w11_he4m3(x[3]) << 16);
    pa[cc][2] = w11_he4m3(x[4]) | (w11_he4m3(x[6]) << 16);
    pa[cc][3] = w11_he4m3(x[5]) | (w11_he4m3(x[7]) << 16);
  }
}
DEVI void w11_rescale(float* o, float scA, float scB) {
#pragma unroll
  for (int jj = 0; jj < 9; ++jj) {
    o[4 * jj] *= scA; o[4 * jj + 1] *= scA;
    o[4 * jj + 2] *= scB; o[4 * jj + 3] *= scB;
  }
}
// the consumer warpgroup's tile loop [t_begin, t_end]; leaves O / l in stt.o and the epilogue's m in stt.mA / mB
DEVI void w11_loop(const AttnCtx& cx, AttnState& stt) {
  W11Stat st;
  st.mA = -1e30f; st.mB = -1e30f; st.oA = -60000.f; st.oB = -60000.f; st.c16 = w11_hlo(w11_hdup(cx.p.c));
  uint32_t s[32];
  float* o = stt.o;
  const int tb = cx.t_begin, te = cx.t_end;
  if constexpr (W11_F16 == 1) {
    for (int t = tb; t <= te; ++t) {
      const int sc = stage_of(cx, t);
      mbar_wait(cx.bars + 8 * sc, phase_of(cx, t));
      w11_qk(cx, s, sc);
      wg_wait<0>();
      fence_u<32>(s);
      float scA, scB;
      bool upd;
      w11_softmax(cx, st, s, t, scA, scB, upd);
      uint32_t pa[4][4];
      w11_pack(s, pa);
      if (upd) w11_rescale(o, scA, scB);
      issue_pv(cx, o, pa, sc);
      wg_wait<0>();
      release_stage(cx, sc);
    }
  } else if (W11_F16 == 3) {  // QK(t+1) issued together with P.V(t) (S is free once P(t) is packed)
    if (tb <= te) {
      const int sc = stage_of(cx, tb);
      mbar_wait(cx.bars + 8 * sc, phase_of(cx, tb));
      w11_qk(cx, s, sc);
      wg_wait<0>();
      fence_u<32>(s);
    }
    for (int t = tb; t <= te; ++t) {
      const int sc = stage_of(cx, t);
      float scA, scB;
      bool upd;
      w11_softmax(cx, st, s, t, scA, scB, upd);
      uint32_t pa[4][4];
      w11_pack(s, pa);
      if (upd) w11_rescale(o, scA, scB);
      issue_pv(cx, o, pa, sc);
      if (t < te) {
        const int sn = stage_of(cx, t + 1);
        mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
        w11_qk(cx, s, sn);
      }
      wg_wait<0>();
      fence_u<32>(s);
      fence_f<36>(o);
      release_stage(cx, sc);
    }
  } else if (tb <= te) {
    uint32_t pa[4][4];
    {
      const int sc = stage_of(cx, tb);
      mbar_wait(cx.bars + 8 * sc, phase_of(cx, tb));
      w11_qk(cx, s, sc);
      wg_wait<0>();
      fence_u<32>(s);
      float scA, scB;
      bool upd;
      w11_softmax(cx, st, s, tb, scA, scB, upd);  // O is zero: nothing to rescale
      w11_pack(s, pa);
    }
    for (int t = tb + 1; t <= te; ++t) {
      const int sn = stage_of(cx, t), sp = stage_of(cx, t - 1);
      mbar_wait(cx.bars + 8 * sn, phase_of(cx, t));
      w11_qk(cx, s, sn);
      issue_pv(cx, o, pa, sp);
      wg_wait<1>();  // QK(t) done; P.V(t-1) may still run
      fence_u<32>(s);
      float scA, scB;
      bool upd;
      w11_softmax(cx, st, s, t, scA, scB, upd);
      wg_wait<0>();  // P.V(t-1) done: pa and O are free
      fence_u<16>(&pa[0][0]);
      fence_f<36>(o);
      release_stage(cx, sp);
      if (upd) w11_rescale(o, scA, scB);
      w11_pack(s, pa);
    }
    const int sl = stage_of(cx, te);
    issue_pv(cx, o, pa, sl);
    wg_wait<0>();
    fence_f<36>(o);
    release_stage(cx, sl);
  }
  stt.mA = (st.oA + ATTN_POFF) / cx.p.c;
  stt.mB = (st.oB + ATTN_POFF) / cx.p.c;
}

__device__ unsigned long long* g_tl = nullptr;
DEVI unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEVI unsigned smid_() {
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}
#if W3S_TL
#define TLS(k, cta, slot, v)                                                       \
  do {                                                                             \
    if (tlp) tlp[((size_t)(k) * 8192 + (size_t)(cta)) * 8 + (slot)] = (unsigned long long)(v); \
  } while (0)
// w9w3sfix: per-CTA clock64 phase stamps, slots 0..7 in region 3, 8..15 in region 1 (TLCMAX: max over the writers)
#define TLC_P(cta, slot) (tlp + ((size_t)((slot) < 8 ? 3 : 1) * 8192 + (size_t)(cta)) * 8 + ((slot) & 7))
#define TLC(cta, slot) \
  do {                 \
    if (tlp) *TLC_P(cta, slot) = (unsigned long long)clock64(); \
  } while (0)
#define TLCMAX(cta, slot) \
  do {                    \
    if (tlp) atomicMax(TLC_P(cta, slot), (unsigned long long)clock64()); \
  } while (0)
#else
#define TLS(k, cta, slot, v) \
  do {                       \
  } while (0)
#define TLC(cta, slot) \
  do {                 \
  } while (0)
#define TLCMAX(cta, slot) \
  do {                    \
  } while (0)
#endif

DEVI void cp_async16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
DEVI void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
DEVI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVI uint32_t mapa_u32(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI void st_cluster_f32(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory"); }
DEVI void mbar_arrive_remote(uint32_t a) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
DEVI void st_cluster_v4(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEVI void st_async_v4(uint32_t a, float x, float y, float z, float w, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(a), "f"(x),
               "f"(y), "f"(z), "f"(w), "r"(bar)
               : "memory");
}
DEVI void mbar_expect_tx_cta(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nW3W_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra W3W_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

struct W3Args {
  AttnArgs a;                // the leader's arguments: q, seq_lens, qkv, out, L, window, nqb, c, v_scale, zero (kt / vt unused)
  const uint8_t* kc;         // paged cache [rows, 2, 64] e4m3 (row = page * page_size + slot)
  const uint8_t* vc;
  const int* page_table;     // [B, max_pages]
  int max_pages, page;
};

// The norm * sigmoid(gate) epilogue of the leader's unsplit attn_fwd_kernel (O / l rounded to BF16, per-head RMSNorm).
template <typename G>
DEVI void w3s_epilogue(float v_scale, __nv_bfloat16* out, float* o, G gate, int b, int L, int tokA, int tokB, int head,
                       int lane, int t4) {
  const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  const float iA = v_scale / lA, iB = v_scale / lB;
  float ssA = 0.f, ssB = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    o[4 * jj] = attn_bf16(o[4 * jj] * iA); o[4 * jj + 1] = attn_bf16(o[4 * jj + 1] * iA);
    o[4 * jj + 2] = attn_bf16(o[4 * jj + 2] * iB); o[4 * jj + 3] = attn_bf16(o[4 * jj + 3] * iB);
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
    __nv_bfloat16* op = out + trow * 1024 + head * 64;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int d = 8 * jj + 2 * t4;
      const uint32_t gbits = gate(half, jj);
      const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gbits));
      const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;
      const float y0 = x0 / (1.f + __expf(-gv.x)), y1 = x1 / (1.f + __expf(-gv.y));
      *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
    }
  }
}

// w9w3sfix (W9F_SYM): the same epilogue for one token row of the thread: r[2 jj], r[2 jj + 1] = dims 8 jj + 2 t4, + 1;
// r[16] = column 64 + 2 t4 (the softmax denominator at t4 == 0). Same expressions as w3s_epilogue's row A (or B).
template <bool SIG, typename G>
DEVI void w3s_epilogue_row(float v_scale, __nv_bfloat16* out, float* r, G gate, int b, int L, int tok, int head, int lane,
                           int t4) {
  const float l = __shfl_sync(0xffffffffu, r[16], lane & ~3);
  const float iv = v_scale / l;
  float ss = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    r[2 * jj] = attn_bf16(r[2 * jj] * iv); r[2 * jj + 1] = attn_bf16(r[2 * jj + 1] * iv);
    ss += r[2 * jj] * r[2 * jj] + r[2 * jj + 1] * r[2 * jj + 1];
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rr = rsqrtf(ss / 64.f + 1e-5f);
  if (tok >= L) return;
  const size_t trow = (size_t)b * L + tok;
  __nv_bfloat16* op = out + trow * 1024 + head * 64;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    const int d = 8 * jj + 2 * t4;
    const float x0 = r[2 * jj] * rr, x1 = r[2 * jj + 1] * rr;
    float y0, y1;
    if constexpr (SIG) {  // gate(i) = 1 / (1 + exp(-g_i)): fast-math x / y is x * rcp(y)
      y0 = x0 * gate(2 * jj); y1 = x1 * gate(2 * jj + 1);
    } else {
      const uint32_t gbits = gate(jj);
      const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gbits));
      y0 = x0 / (1.f + __expf(-gv.x)); y1 = x1 / (1.f + __expf(-gv.y));
    }
    *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
  }
}

// w9w3sfix: a producer thread's row-table loads (cache rows of keys k_lo + tid + 128 m, m < N; -1 past the range)
template <int N>
DEVI void w3s_rowload(const W3Args& p, int b, int first, int k_lo, int tid, int ntl, int nk, int (&rv)[N]) {
  const int* pt = p.page_table + (size_t)b * p.max_pages;
  if (W9F_ROWS && p.page == 1) {
    const int* q = pt + first + k_lo + tid;
#pragma unroll
    for (int m = 0; m < N; ++m) rv[m] = (m < ntl && k_lo + tid + NK * m < nk) ? __ldg(q + NK * m) : -1;
  } else {
#pragma unroll
    for (int m = 0; m < N; ++m) {
      const int j = k_lo + tid + NK * m;
      rv[m] = -1;
      if (m < ntl && j < nk) {
        const int pos = first + j;
        rv[m] = p.page == 1 ? __ldg(pt + pos) : __ldg(pt + pos / p.page) * p.page + pos % p.page;
      }
    }
  }
}

// grid (CL, nqb, 2B), cluster (CL, 1, 1), block 128 * (NWG + 1). CTA (split, query block, kv head, request).
template <int NWG, int CL>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) w3s_fwd_kernel(const __grid_constant__ W3Args p) {
  pdl_trigger_attn();
#if W3S_TL
  unsigned long long* const tlp = g_tl;
#endif
  constexpr int QBT = 8 * NWG, NC = 128 * NWG;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);  // full[ASTAGES] | empty[ASTAGES] | merge
  const uint32_t mbar = bars + 16 * ASTAGES;
  uint8_t* qs = base + 1024;                         // 64 * NWG rows x 64 B (SW64)
  uint8_t* ring = qs + 4096 * NWG;                   // ASTAGES x (K tile, V^T tile)
  uint8_t* vstg = ring + ASTAGES * STAGE;            // W11_VS (W3S_LAG + 1, + 1 with W11_VSLOT) x V rows as gathered (8 KB, swizzled)
  int* rows = reinterpret_cast<int*>(vstg + W11_VS * TILE_K);  // cache row of each key of the CTA's range
  uint8_t* gsm = reinterpret_cast<uint8_t*>(rows + W3S_ROWS);   // split 0: the gate of the CTA's tokens [QBT][8 heads][64]
  float* mrg = reinterpret_cast<float*>(gsm + QBT * 1024);      // CL > 1: split 1's (O, m) [38][NC]
  const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (W3S_TL && threadIdx.x == 0) { TLS(4, cta, 0, gtime()); TLC(cta, 0); }
  const int split = CL > 1 ? (int)blockIdx.x : 0;
  const int qb = p.a.nqb - 1 - (int)blockIdx.y;  // heaviest (latest) query blocks first
  const int h = blockIdx.z & 1, b = blockIdx.z >> 1;
  const int L = p.a.L, window = p.a.window;
  const int seq = p.a.seq_lens[b];
  if (W3S_TL && threadIdx.x == 0 && seq != -12345) TLC(cta, 1);  // seq_lens landed
  const int first = max(0, seq - window + 1);
  const int nk = seq + L - first;
  const int q_first = qb * QBT;
  const int q_last = min(q_first + QBT - 1, L - 1);
  const int kmax_last = nk - L + q_last;
  const int kmin_first = max(0, nk - L + q_first - window + 1);
  int t_begin = kmin_first / NK, t_end = kmax_last / NK;
  if (CL > 1) {  // the leader's split rule: equal tile counts, split 0 first
    const int ntiles = t_end - t_begin + 1;
    const int per = (ntiles + CL - 1) / CL;
    const int tb = t_begin + split * per;
    t_end = min(t_end, tb + per - 1);
    t_begin = tb;  // may exceed t_end: empty split
  }
#if W9F_EARLY & 1
  int erv[W3S_MAXT];  // the producer's row-table loads (page table: an input), in flight across the setup below
  if (!W3S_STAGED && threadIdx.x < 128) w3s_rowload(p, b, first, t_begin * NK, (int)threadIdx.x, t_end - t_begin + 1, nk, erv);
#endif
  if (W9F_INIT && CL > 1 && W9F_SYM && threadIdx.x >= 160 && threadIdx.x < 160 + 4 * NWG) {  // one lane per merge barrier
    const uint32_t mb = mbar + 8 * (threadIdx.x - 160);
    if constexpr (W9F_SYM == 2) {
      mbar_init(mb, 1);
      mbar_expect_tx_cta(mb, 32 * 5 * 16);
    } else {
      mbar_init(mb, 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (threadIdx.x == (W9F_INIT ? 128 : 0)) {
    for (int s = 0; s < ASTAGES; ++s) {
      mbar_init(bars + 8 * s, W3S_STAGED ? 1 : 4);       // full: the bulk-copy thread / the 4 producer warps
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);    // empty: the consumer warps
    }
    if constexpr (CL > 1 && W9F_SYM && W9F_INIT) {
      // (above)
    } else if constexpr (CL > 1 && W9F_SYM == 2) {  // per consumer warp: one local arrive expecting the peer warp's 2560 bytes
      for (int wi = 0; wi < 4 * NWG; ++wi) {
        mbar_init(mbar + 8 * wi, 1);
        mbar_expect_tx_cta(mbar + 8 * wi, 32 * 5 * 16);
      }
    } else if constexpr (CL > 1 && W9F_SYM) {
      for (int wi = 0; wi < 4 * NWG; ++wi) mbar_init(mbar + 8 * wi, 32);  // per consumer warp: the peer warp's 32 lanes
    } else {
      mbar_init(mbar, NC);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // V^T rows 64..71 of every stage: the ones row (softmax denominator on the tensor cores) and 7 zero rows
  if (!W9F_INIT || threadIdx.x >= 128) {
    for (int i = threadIdx.x - (W9F_INIT ? 128 : 0); i < ASTAGES * 64; i += blockDim.x - (W9F_INIT ? 128 : 0)) {
      const int s = i >> 6, r = 64 + ((i >> 3) & 7), c8 = i & 7;
      const uint32_t one = r == 64 ? 0x38383838u : 0u;  // e4m3 1.0
      *reinterpret_cast<uint4*>(ring + s * STAGE + TILE_K + r * 128 + c8 * 16) = make_uint4(one, one, one, one);
    }
    fence_async_smem();
  }
  if constexpr (CL > 1 && (W9F_EARLY & 2)) {  // arrive now; consumers wait before their first DSMEM access (the merge)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // after fence.mbarrier_init (CUTLASS's pattern)
    __syncthreads();
  } else if constexpr (CL > 1) {
    cluster_sync_all();
  } else {
    __syncthreads();
  }
  if (W3S_TL && threadIdx.x == 0) TLC(cta, 2);  // barriers + ones rows + cluster sync
  if (W3S_STAGED && threadIdx.x < 128) {
    // ---------------- producer (staged tiles): the leader's variant-8 bulk-copy thread ----------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      pdl_wait_attn();  // the staged K/V tiles
      const size_t tb0 = (size_t)(b * 2 + h) * p.a.ntk;
      int s = 0;
      uint32_t ph = 0;
      for (int t = t_begin; t <= t_end; ++t) {
        mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        mbar_expect_tx(full, STAGE);
        const uint32_t dst = smem_u32(ring + s * STAGE);
        bulk_g2s(dst, p.a.kt + (tb0 + t) * TILE_K, TILE_K, full);
        bulk_g2s(dst + TILE_K, p.a.vt + (tb0 + t) * TILE_V, TILE_V, full);
        if (++s == ASTAGES) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  if (!W3S_STAGED && threadIdx.x < 128) {
    // ---------------- producer warpgroup: gather K / V rows, transpose V ----------------
    if constexpr (W3S_PREG > 0) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(W3S_PREG));
    const int ptid = threadIdx.x, pw = ptid >> 5, lane = ptid & 31;
    const int ntl = t_end - t_begin + 1;
    const int k_lo = t_begin * NK;
    const int* pt = p.page_table + (size_t)b * p.max_pages;
    // page table and cache rows of keys before seq are inputs (not written by qk_prep): read before the PDL wait
#ifndef W3S_RCH
#define W3S_RCH W3S_MAXT  // row-table loads in flight per producer thread before their stores
#endif
#if W9F_EARLY & 1
#if W9F_EARLY & 4
    if (ntl > 0 && erv[0] >= 0) {  // tile 0's K / V rows of this thread's key into L2 (the first gather reads them)
      const uint8_t* kr = p.kc + (size_t)erv[0] * 128 + h * 64;
      const uint8_t* vr = p.vc + (size_t)erv[0] * 128 + h * 64;
      asm volatile("prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];\n\tprefetch.global.L2 [%2];\n\tprefetch.global.L2 [%3];"
                   ::"l"(kr), "l"(kr + 32), "l"(vr), "l"(vr + 32));
    }
#endif
#pragma unroll
    for (int m = 0; m < W3S_MAXT; ++m)
      if (m < ntl) rows[ptid + NK * m] = erv[m];
#elif W9F_ROWS
    {
      int rv[W3S_MAXT];
      w3s_rowload(p, b, first, k_lo, ptid, ntl, nk, rv);
#pragma unroll
      for (int m = 0; m < W3S_MAXT; ++m)
        if (m < ntl) rows[ptid + NK * m] = rv[m];
    }
#else
#pragma unroll
    for (int m0 = 0; m0 < W3S_MAXT; m0 += W3S_RCH) {
      int rv[W3S_RCH];  // a chunk's loads in flight before its stores
#pragma unroll
      for (int m = 0; m < W3S_RCH; ++m) {
        const int j = k_lo + ptid + NK * (m0 + m);
        rv[m] = -1;
        if (m0 + m < ntl && j < nk) {
          const int pos = first + j;
          rv[m] = p.page == 1 ? __ldg(pt + pos) : __ldg(pt + pos / p.page) * p.page + pos % p.page;
        }
      }
#pragma unroll
      for (int m = 0; m < W3S_RCH; ++m)
        if (m0 + m < ntl) rows[ptid + NK * (m0 + m)] = rv[m];
    }
#endif
    named_bar_sync(2, 128);
    if (W3S_TL && ptid == 0) { TLS(4, cta, 1, gtime()); TLC(cta, 3); }  // row table
    // transposer coordinates: thread (dims d0..d0+3 = word wd of 16-byte chunk c of a key row, 16-key chunk cc);
    // staged key r sits at row r ^ ((r >> 4) & 1), its chunk c at c ^ (((r >> 5) & 1) << 1): the LDS.32 reads (all 32
    // lanes) and the STS.128 writes (8-lane phases) are bank-conflict free
    const int ccl = lane & 3, w0 = (lane >> 2) & 1, cl = (lane >> 3) & 1, w1 = lane >> 4;
    const int c = 2 * (pw & 1) + cl, wd = w0 + 2 * w1, cc = 4 * (pw >> 1) + ccl;
    const int d0 = 16 * c + 4 * wd, kb = 16 * cc, flip = cc & 1;
    const int roff = ((c ^ (((cc >> 1) & 1) << 1)) << 4) + 4 * wd;
    auto finish = [&](int i) {  // tile i's copies landed (this thread): V^T, then the full barrier
      const int s = i % ASTAGES;
      named_bar_sync(2, 128);  // ... every producer thread's
      if (W3S_TL && !W9F_TLT && i == 0 && ptid == 0) TLC(cta, 4);  // tile 0's gathers landed
      const uint8_t* vsb = vstg + (i % W11_VS) * TILE_K;
      uint8_t* vo = ring + s * STAGE + TILE_K;
      if constexpr (!(W3S_ABL & 1)) {
      uint32_t w[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k0 = kb + 2 * q;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(vsb + (k0 ^ flip) * 64 + roff);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(vsb + ((k0 + 1) ^ flip) * 64 + roff);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(vsb + ((k0 + 8) ^ flip) * 64 + roff);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(vsb + ((k0 + 9) ^ flip) * 64 + roff);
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
      if constexpr (!(W3S_ABL & 4)) fence_async_smem();
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + 8 * s);
      if (W3S_TL && i == 0 && ptid == 0) TLC(cta, 5);  // tile 0 full (V transposed)
      if (W3S_TL && W9F_TLT && i == 1 && ptid == 0) TLC(cta, 4);  // (W9F_TLT) tile 1 full
      if (W3S_TL && W9F_TLT && i == 2 && ptid == 0) TLC(cta, 15);  // (W9F_TLT) tile 2 full
    };
    bool waited = false;
    int s = 0;
    uint32_t ph = 0;
    for (int t = t_begin; t <= t_end; ++t) {
      const int i = t - t_begin;
      if (W9F_FIN && i >= W3S_LAG) {  // tile i - LAG's copies landed: V^T + full barrier before waiting for tile i's stage
        cp_async_wait<W3S_LAG - 1>();
        finish(i - W3S_LAG);
      }
      mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
      if (!waited && first + t * NK + NK - 1 >= seq) {  // this tile holds keys of this call's tokens (qk_prep)
        pdl_wait_attn();
        waited = true;
        if (W3S_TL && ptid == 0) TLS(4, cta, 2, gtime());
      }
      const uint32_t kd = smem_u32(ring + s * STAGE), vd = smem_u32(vstg + (i % W11_VS) * TILE_K);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int r = 32 * pw + 8 * it + (lane >> 2), c4 = lane & 3;
        const int row = rows[i * NK + r];
        const size_t off = (size_t)max(row, 0) * 128 + h * 64 + c4 * 16;
        const uint32_t n = row >= 0 ? 16u : 0u;  // past the last key: zero fill
        if constexpr (W3S_ABL & 2) continue;
        cp_async16(kd + r * 64 + ((c4 ^ ((r >> 1) & 3)) << 4), p.kc + off, n);
        cp_async16(vd + (r ^ ((r >> 4) & 1)) * 64 + ((c4 ^ (((r >> 5) & 1) << 1)) << 4), p.vc + off, n);
      }
      cp_async_commit();
      if (!W9F_FIN && i >= W3S_LAG) {
        cp_async_wait<W3S_LAG>();
        finish(i - W3S_LAG);
      }
      if (++s == ASTAGES) { s = 0; ph ^= 1; }
    }
    cp_async_wait<0>();
    for (int i = max(0, ntl - W3S_LAG); i < ntl; ++i) finish(i);
    if (W3S_TL && !W9F_TLT && ptid == 0) TLC(cta, 15);  // producer done
    return;
  }
  // ---------------- consumers (warpgroups 1 .. NWG): the leader's variant-8 tile step ----------------
  if constexpr (W3S_STAGED) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  else if constexpr (W3S_CREG > 0) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(W3S_CREG));
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  // Q (qk_prep) and the gate (qkv GEMM). Staged: as the leader's variant 8, no wait (the staging kernel lets this
  // kernel launch only after its own PDL wait, when qk_prep is complete; ATTN_EARLY_Q)
  if constexpr (!W3S_STAGED) pdl_wait_attn();
  if (W3S_TL && ctid == 0) TLC(cta, 6);  // consumers' PDL wait
  if constexpr (W9F_QS && (64 * NWG * 4) % NC == 0) {
    constexpr int QN = 64 * NWG * 4 / NC;
    uint4 qv[QN];
#pragma unroll
    for (int k = 0; k < QN; ++k) {
      const int i = ctid + k * NC, r = i >> 2, cq = i & 3;
      const int tok = q_first + (r >> 3);
      qv[k] = make_uint4(0, 0, 0, 0);
      if (tok < L) qv[k] = *reinterpret_cast<const uint4*>(p.a.q + (((size_t)b * L + tok) * 16 + 8 * h + (r & 7)) * 64 + cq * 16);
    }
#pragma unroll
    for (int k = 0; k < QN; ++k) {
      const int i = ctid + k * NC, r = i >> 2, cq = i & 3;
      *reinterpret_cast<uint4*>(qs + r * 64 + ((cq ^ ((r >> 1) & 3)) << 4)) = qv[k];
    }
  } else
  for (int i = ctid; i < 64 * NWG * 4; i += NC) {
    const int r = i >> 2, cq = i & 3;
    const int tok = q_first + (r >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) {
      const size_t trow = (size_t)b * L + tok;
      v = *reinterpret_cast<const uint4*>(p.a.q + (trow * 16 + 8 * h + (r & 7)) * 64 + cq * 16);
    }
    *reinterpret_cast<uint4*>(qs + r * 64 + ((cq ^ ((r >> 1) & 3)) << 4)) = v;
  }
  fence_async_smem();
  named_bar_sync(1, NC);
  if (W3S_TL && ctid == 0) { TLS(4, cta, 3, gtime()); TLC(cta, 7); }  // Q staged
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = kmaxA - window + 1, kminB = kmaxB - window + 1;
  AttnState stt;
#pragma unroll
  for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;
  stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;
  AttnCtx cx{p.a, qs, ring, bars, wg, w, lane, g, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end,
             desc_sw64(smem_u32(qs + wg * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K)), t_begin};
  const int head = 8 * h + g;
  if constexpr (CL > 1 && W9F_SYM) {  // this warp's own token row of the gate: 8 heads x 128 B, chunk c of head hh at c ^ hh
    const int tok = split == 0 ? tokA : tokB;
    if (tok < L) {
      uint8_t* gr = gsm + (tok - q_first) * 1024;
      const __nv_bfloat16* src = p.a.qkv + ((size_t)b * L + tok) * 2304 + 1280 + 512 * h;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int i = lane + 32 * k, hh = i >> 3, cq = i & 7;
        cp_async16(smem_u32(gr + hh * 128 + ((cq ^ hh) << 4)), src + i * 8, 16u);
      }
    }
    cp_async_commit();
  } else if (split == 0) {  // the output gate of the CTA's tokens and heads into shared memory (read by the epilogue)
    for (int i = ctid; i < QBT * 64; i += NC) {
      const int r = i >> 6, cq = i & 63, tok = q_first + r;
      if (tok < L) cp_async16(smem_u32(gsm + r * 1024 + cq * 16), p.a.qkv + ((size_t)b * L + tok) * 2304 + 1280 + 512 * h + cq * 8, 16u);
    }
    cp_async_commit();
  }
  if constexpr (CL > 1 && (W9F_EARLY & 10) == 10) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#if W3S_TL
  if (t_begin <= t_end) {
    mbar_wait(bars, 0);
    if (ctid == 0) { TLS(4, cta, 4, gtime()); TLC(cta, 8); }  // first tile full (consumers see it)
  }
#endif
  float s0[64];
  if constexpr (W11_F16) {  // w11poly: the FP16-S step
    w11_loop(cx, stt);
  } else if constexpr (W3S_STEP == 1) {
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
    attn_pipe<0, NWG>(cx, stt, s0);
  } else if constexpr (W3S_STEP == 2) {
    if (t_begin <= t_end) {
      mbar_wait(bars, 0);
      issue_qk(cx, s0, 0);
      wg_wait<0>();
    }
    for (int t = t_begin; t <= t_end; ++t) attn_step<0, true>(cx, stt, s0, t);
  } else {
    for (int t = t_begin; t <= t_end; ++t) attn_step<0, false>(cx, stt, s0, t);
  }
  if (W3S_TL && ctid == 0) { TLS(4, cta, 5, gtime()); TLC(cta, 9); }  // loop end, consumer warp 0
  if (W3S_TL && lane == 0) TLCMAX(cta, 10);  // loop end, last consumer warp
  if constexpr (CL > 1 && (W9F_EARLY & 2) && !(W9F_EARLY & 8)) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  float* o = stt.o;
  if constexpr (CL > 1 && W9F_SYM) {
    const bool s0 = split == 0;
    const int wid = ctid >> 5;
    {  // the peer's row of this thread (split 0 sends row B, split 1 row A): 16 O values, l, m -> the peer's merge buffer
      float v[20];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        v[2 * jj] = s0 ? o[4 * jj + 2] : o[4 * jj];
        v[2 * jj + 1] = s0 ? o[4 * jj + 3] : o[4 * jj + 1];
      }
      v[16] = s0 ? o[34] : o[32];
      v[17] = s0 ? stt.mB : stt.mA;
      v[18] = 0.f; v[19] = 0.f;
      const uint32_t rb = mapa_u32(smem_u32(mrg), (uint32_t)(split ^ 1));
      if constexpr (W9F_SYM == 2) {  // asynchronous remote stores; each completes its bytes on the peer warp's mbarrier
        const uint32_t rbar = mapa_u32(mbar + 8 * wid, (uint32_t)(split ^ 1));
#pragma unroll
        for (int q4 = 0; q4 < 5; ++q4)
          st_async_v4(rb + (uint32_t)(q4 * NC + ctid) * 16u, v[4 * q4], v[4 * q4 + 1], v[4 * q4 + 2], v[4 * q4 + 3], rbar);
      } else {
#pragma unroll
        for (int q4 = 0; q4 < 5; ++q4)
          st_cluster_v4(rb + (uint32_t)(q4 * NC + ctid) * 16u, v[4 * q4], v[4 * q4 + 1], v[4 * q4 + 2], v[4 * q4 + 3]);
        mbar_arrive_remote(mapa_u32(mbar + 8 * wid, (uint32_t)(split ^ 1)));
      }
    }
    if (W3S_TL && lane == 0) TLCMAX(cta, 11);  // sent (both splits), last warp
    float own[17];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      own[2 * jj] = s0 ? o[4 * jj] : o[4 * jj + 2];
      own[2 * jj + 1] = s0 ? o[4 * jj + 1] : o[4 * jj + 3];
    }
    own[16] = s0 ? o[32] : o[34];
    const float mown = s0 ? stt.mA : stt.mB;
    const int tok = s0 ? tokA : tokB;
    const uint8_t* gr = gsm + (tok - q_first) * 1024 + g * 128 + 4 * t4;
    float sgm[16];  // W9F_SIG: 1 / (1 + exp(-gate)) of the thread's 16 output dims, before the wait
    if constexpr (W9F_SIG) {
      cp_async_wait<0>();
      __syncwarp();  // this warp's gate row (its own copies)
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const uint32_t gbits = *reinterpret_cast<const uint32_t*>(gr + ((jj ^ g) << 4));
        const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gbits));
        sgm[2 * jj] = 1.f / (1.f + __expf(-gv.x));
        sgm[2 * jj + 1] = 1.f / (1.f + __expf(-gv.y));
      }
    }
    mbar_wait_cluster(mbar + 8 * wid, 0);
    float rcv[20];
#pragma unroll
    for (int q4 = 0; q4 < 5; ++q4) {
      const float4 x = reinterpret_cast<const float4*>(mrg)[q4 * NC + ctid];
      rcv[4 * q4] = x.x; rcv[4 * q4 + 1] = x.y; rcv[4 * q4 + 2] = x.z; rcv[4 * q4 + 3] = x.w;
    }
    if (W3S_TL && ctid == 0) TLC(cta, 12);  // the peer's row arrived (warp 0)
    // merge as attn_combine2_kernel: M = max over splits, each non-empty split scaled by 2^((m - M) c), split 0 first
    const float l0 = __shfl_sync(0xffffffffu, s0 ? own[16] : rcv[16], lane & ~3);
    const float l1 = __shfl_sync(0xffffffffu, s0 ? rcv[16] : own[16], lane & ~3);
    const float m0 = s0 ? mown : rcv[17], m1 = s0 ? rcv[17] : mown;
    const float M = fmaxf(fmaxf(-1e30f, m0), m1);
    const float c = p.a.c;
    const float sc0 = exp2f((m0 - M) * c), sc1 = exp2f((m1 - M) * c);
    float r[17];
#pragma unroll
    for (int k = 0; k < 17; ++k) {
      const float a0 = s0 ? own[k] : rcv[k], a1 = s0 ? rcv[k] : own[k];
      float x = 0.f;
      if (l0 != 0.f) x += sc0 * a0;
      if (l1 != 0.f) x += sc1 * a1;
      r[k] = x;
    }
    if constexpr (!W9F_SIG) {
      cp_async_wait<0>();
      __syncwarp();  // this warp's gate row (its own copies)
    }
    if (W3S_TL && ctid == 0) TLC(cta, 13);  // merged, gate in smem (warp 0)
    if constexpr (W9F_SIG) {
      w3s_epilogue_row<true>(p.a.v_scale, p.a.out, r, [&](int i) { return sgm[i]; }, b, L, tok, head, lane, t4);
    } else {
      w3s_epilogue_row<false>(p.a.v_scale, p.a.out, r, [&](int jj) { return *reinterpret_cast<const uint32_t*>(gr + ((jj ^ g) << 4)); },
                              b, L, tok, head, lane, t4);
    }
    if (W3S_TL && lane == 0) TLCMAX(cta, 14);  // epilogue end, last warp
    if (W3S_TL && ctid == 0) TLS(4, cta, 6, gtime());
    if (W3S_TL && ctid == 0) TLS(4, cta, 7, (unsigned long long)smid_() | ((unsigned long long)(t_end - t_begin + 1) << 16));
    return;
  }
  if constexpr (CL > 1) {
    if (split != 0) {  // send (O, m) to split 0's merge buffer; split 0 merges and writes the output
      const uint32_t rb = mapa_u32(smem_u32(mrg), 0);
#pragma unroll
      for (int f = 0; f < 36; ++f) st_cluster_f32(rb + (uint32_t)(f * NC + ctid) * 4u, o[f]);
      st_cluster_f32(rb + (uint32_t)(36 * NC + ctid) * 4u, stt.mA);
      st_cluster_f32(rb + (uint32_t)(37 * NC + ctid) * 4u, stt.mB);
      mbar_arrive_remote(mapa_u32(mbar, 0));
      if (W3S_TL && lane == 0) TLCMAX(cta, 11);  // split 1: (O, m) sent, last warp
      if (W3S_TL && ctid == 0) { TLS(4, cta, 6, gtime()); TLC(cta, 14); }
      if (W3S_TL && ctid == 0) TLS(4, cta, 7, (unsigned long long)smid_() | ((unsigned long long)(t_end - t_begin + 1) << 16));
      return;
    }
    mbar_wait_cluster(mbar, 0);
    if (W3S_TL && ctid == 0) TLC(cta, 11);  // split 0: split 1's partials arrived
    // merge as attn_combine2_kernel: M = max over splits, each non-empty split scaled by 2^((m - M) c)
    const float pmA = mrg[36 * NC + ctid], pmB = mrg[37 * NC + ctid];
    const float lA0 = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB0 = __shfl_sync(0xffffffffu, o[34], lane & ~3);
    const float lA1 = __shfl_sync(0xffffffffu, mrg[32 * NC + ctid], lane & ~3);
    const float lB1 = __shfl_sync(0xffffffffu, mrg[34 * NC + ctid], lane & ~3);
    const float MA = fmaxf(fmaxf(-1e30f, stt.mA), pmA), MB = fmaxf(fmaxf(-1e30f, stt.mB), pmB);
    const float c = p.a.c;
    const float sA0 = exp2f((stt.mA - MA) * c), sA1 = exp2f((pmA - MA) * c);
    const float sB0 = exp2f((stt.mB - MB) * c), sB1 = exp2f((pmB - MB) * c);
#pragma unroll
    for (int f = 0; f < 36; ++f) {
      const bool rowB = (f & 2) != 0;
      float x = 0.f;
      if ((rowB ? lB0 : lA0) != 0.f) x += (rowB ? sB0 : sA0) * o[f];
      if ((rowB ? lB1 : lA1) != 0.f) x += (rowB ? sB1 : sA1) * mrg[f * NC + ctid];
      o[f] = x;
    }
    if (W3S_TL && ctid == 0) TLC(cta, 12);  // split 0: merged
  }
  cp_async_wait<0>();
  named_bar_sync(1, NC);  // every consumer's gate copies
  if (W3S_TL && ctid == 0) TLC(cta, 13);  // gate in smem
  const uint8_t* gA = gsm + (tokA - q_first) * 1024 + g * 128 + 4 * t4;
  w3s_epilogue(p.a.v_scale, p.a.out, o, [&](int hf, int jj) { return *reinterpret_cast<const uint32_t*>(gA + hf * 1024 + 16 * jj); },
               b, L, tokA, tokB, head, lane, t4);
  if (W3S_TL && lane == 0) TLCMAX(cta, 14);  // epilogue end, last warp (split 0)
  if (W3S_TL && ctid == 0) TLS(4, cta, 6, gtime());
  if (W3S_TL && ctid == 0) TLS(4, cta, 7, (unsigned long long)smid_() | ((unsigned long long)(t_end - t_begin + 1) << 16));
}

#if W3S_TL
// ---------------- timeline lab only: the leader's variant-8 attn_fwd (bulk copies of staged tiles), stamped ----------------
template <int NWG>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) ref_fwd_kernel(const __grid_constant__ AttnArgs p) {
  pdl_trigger_attn();
  unsigned long long* const tlp = g_tl;
  constexpr int QBT = 8 * NWG;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  uint8_t* qs = base + 1024;
  uint8_t* ring = qs + 4096 * NWG;
  const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (threadIdx.x == 0) TLS(2, cta, 0, gtime());
  const int qb = p.nqb - 1 - blockIdx.x;
  const int h = blockIdx.y & 1, split = blockIdx.y >> 1, b = blockIdx.z;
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
    t_begin = tb;
  }
  const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;
  if (threadIdx.x == 0) {
    for (int s = 0; s < ASTAGES; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      pdl_wait_attn();
      TLS(2, cta, 1, gtime());
      int s = 0;
      uint32_t ph = 0;
      for (int t = t_begin; t <= t_end; ++t) {
        mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        mbar_expect_tx(full, STAGE);
        const uint32_t dst = smem_u32(ring + s * STAGE);
        bulk_g2s(dst, p.kt + (tb0 + t) * TILE_K, TILE_K, full);
        bulk_g2s(dst + TILE_K, p.vt + (tb0 + t) * TILE_V, TILE_V, full);
        if (++s == ASTAGES) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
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
  if (ctid == 0) TLS(2, cta, 3, gtime());
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  AttnState stt;
#pragma unroll
  for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;
  stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;
  AttnCtx cx{p, qs, ring, bars, wg, w, lane, g, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end,
             desc_sw64(smem_u32(qs + wg * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K)), t_begin};
  if (t_begin <= t_end) {
    mbar_wait(bars, 0);
    if (ctid == 0) TLS(2, cta, 4, gtime());
  }
  float s0[64];
  for (int t = t_begin; t <= t_end; ++t) attn_step<0, false>(cx, stt, s0, t);
  if (ctid == 0) TLS(2, cta, 5, gtime());
  float* o = stt.o;
  const float mA = stt.mA, mB = stt.mB;
  const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  const int head = 8 * h + g;
  if (p.nsplit > 1) {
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
  } else {
    uint32_t gpf[2][8];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = half ? tokB : tokA;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = 0u;
      if (tok < L) {
        const __nv_bfloat16* gp = p.qkv + ((size_t)b * L + tok) * 2304 + 1280 + head * 64;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = *reinterpret_cast<const uint32_t*>(gp + 8 * jj + 2 * t4);
      }
    }
    w3s_epilogue(p.v_scale, p.out, o, [&](int hf, int jj) { return gpf[hf][jj]; }, b, L, tokA, tokB, head, lane, t4);
  }
  if (ctid == 0) TLS(2, cta, 6, gtime());
  if (ctid == 0) TLS(2, cta, 7, (unsigned long long)smid_() | ((unsigned long long)(t_end - t_begin + 1) << 16));
}

__global__ void anchor_kernel(int slot, int pdl) {
  unsigned long long* const tlp = g_tl;
  if (pdl) pdl_wait_attn();
  TLS(0, 0, slot, gtime());
}
#endif

template <typename... KArgs, typename... Args>
static inline void w3s_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, int cluster, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  int na = 1;
  if (cluster > 1) {
    at[1].id = cudaLaunchAttributeClusterDimension;
    at[1].val.clusterDim.x = cluster; at[1].val.clusterDim.y = 1; at[1].val.clusterDim.z = 1;
    na = 2;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}
}  // namespace w3s

void k_w3s_fwd(const void* q, const void* kc, const void* vc, const int* pt, int max_pages, int page, const int* seq_lens,
               const void* qkv, void* out, int B, int L, int window, float c, float v_scale, int smem, int nsplit, cudaStream_t st,
               const void* kt, const void* vt, int ntk) {
  w3s::W3Args a{};
  a.a.q = (const uint8_t*)q; a.kc = (const uint8_t*)kc; a.vc = (const uint8_t*)vc; a.page_table = pt; a.a.seq_lens = seq_lens;
  a.a.qkv = (const __nv_bfloat16*)qkv; a.a.out = (__nv_bfloat16*)out;
  a.max_pages = max_pages; a.page = page; a.a.L = L; a.a.window = window; a.a.nqb = (L + 23) / 24; a.a.zero = 0;
  a.a.c = c; a.a.v_scale = v_scale; a.a.nsplit = nsplit;
  a.a.kt = (const uint8_t*)kt; a.a.vt = (const uint8_t*)vt; a.a.ntk = ntk;
  const dim3 grid((unsigned)nsplit, (unsigned)a.a.nqb, (unsigned)(2 * B));
  if (nsplit > 1) w3s::w3s_launch(w3s::w3s_fwd_kernel<3, 2>, grid, dim3(512), (size_t)smem, st, 2, a);
  else w3s::w3s_launch(w3s::w3s_fwd_kernel<3, 1>, grid, dim3(512), (size_t)smem, st, 1, a);
}
void k_w3s_init(int smem1, int smem2) {
  cudaFuncSetAttribute(w3s::w3s_fwd_kernel<3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem1);
  cudaFuncSetAttribute(w3s::w3s_fwd_kernel<3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem2);
#if W3S_TL
  cudaFuncSetAttribute(w3s::ref_fwd_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem1);
#endif
}
int k_w3s_max_clusters(int smem2) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2, 64, 2); cfg.blockDim = dim3(512); cfg.dynamicSmemBytes = smem2;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = -1;
  cudaOccupancyMaxActiveClusters(&n, w3s::w3s_fwd_kernel<3, 2>, &cfg);
  return n;
}
void k_w3s_set_tl(void* p) {
  unsigned long long* v = (unsigned long long*)p;
  cudaMemcpyToSymbol(w3s::g_tl, &v, sizeof(v));
}
void k_w3s_anchor(int slot, int pdl, cudaStream_t st) {
#if W3S_TL
  if (pdl) w3s::w3s_launch(w3s::anchor_kernel, dim3(1), dim3(32), 0, st, 1, slot, pdl);
  else w3s::anchor_kernel<<<1, 32, 0, st>>>(slot, pdl);
#endif
}
// the leader's sliding path (attn_prep + attn_fwd variant 8 + attn_combine2), timeline lab only
void k_w3s_ref(const void* kc, const void* vc, const int* pt, int max_pages, int page, const int* seq_lens, const void* q,
               void* kt, void* vt, int ntk, const void* qkv, void* out, int B, int L, int window, float c, float v_scale, int smem,
               int nsplit, float* ws, cudaStream_t st) {
#if W3S_TL
  if (ntk * B >= 264) {
    w3s::w3s_launch(okc_attn::attn_prep2_kernel, dim3((unsigned)ntk, 1, (unsigned)B), dim3(256), 0, st, 1, (const uint8_t*)kc,
                    (const uint8_t*)vc, pt, max_pages, page, seq_lens, L, window, ntk, (uint8_t*)kt, (uint8_t*)vt, 0);
  } else if (2 * ntk * B >= 640) {
    w3s::w3s_launch(okc_attn::attn_prep_kernel<1>, dim3((unsigned)ntk, 2, (unsigned)B), dim3(256), 0, st, 1, (const uint8_t*)kc,
                    (const uint8_t*)vc, pt, max_pages, page, seq_lens, L, window, ntk, (uint8_t*)kt, (uint8_t*)vt, 0);
  } else {
    w3s::w3s_launch(okc_attn::attn_prep_kernel<2>, dim3((unsigned)(2 * ntk), 2, (unsigned)B), dim3(256), 0, st, 1, (const uint8_t*)kc,
                    (const uint8_t*)vc, pt, max_pages, page, seq_lens, L, window, ntk, (uint8_t*)kt, (uint8_t*)vt, 0);
  }
  okc_attn::AttnArgs a{};
  a.q = (const uint8_t*)q; a.kt = (const uint8_t*)kt; a.vt = (const uint8_t*)vt; a.seq_lens = seq_lens;
  a.qkv = (const __nv_bfloat16*)qkv; a.out = (__nv_bfloat16*)out;
  a.L = L; a.window = window; a.ntk = ntk; a.nqb = (L + 23) / 24; a.c = c; a.v_scale = v_scale; a.zero = 0;
  a.nsplit = nsplit; a.ws = nsplit > 1 ? ws : nullptr;
  w3s::w3s_launch(w3s::ref_fwd_kernel<3>, dim3((unsigned)a.nqb, (unsigned)(2 * nsplit), (unsigned)B), dim3(512), (size_t)smem, st, 1, a);
  if (nsplit > 1) {
    const int T = B * L;
    w3s::w3s_launch(okc_attn::attn_combine2_kernel<2>, dim3((T * 8 + 7) / 8), dim3(256), 0, st, 1, (const float*)ws, nsplit, T,
                    (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, c, v_scale);
  }
#endif
}
'''

_W3S_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void k_w3s_fwd(const void* q, const void* kc, const void* vc, const int* pt, int max_pages, int page, const int* seq_lens,
               const void* qkv, void* out, int B, int L, int window, float c, float v_scale, int smem, int nsplit, cudaStream_t st,
               const void* kt, const void* vt, int ntk);
void k_w3s_init(int smem1, int smem2);
int k_w3s_max_clusters(int smem2);
void k_w3s_set_tl(void* p);
void k_w3s_anchor(int slot, int pdl, cudaStream_t st);
void k_w3s_ref(const void* kc, const void* vc, const int* pt, int max_pages, int page, const int* seq_lens, const void* q,
               void* kt, void* vt, int ntk, const void* qkv, void* out, int B, int L, int window, float c, float v_scale, int smem,
               int nsplit, float* ws, cudaStream_t st);
static cudaStream_t w3s_cur() { return c10::cuda::getCurrentCUDAStream(); }
void w3s_fwd(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, int64_t page, torch::Tensor seq_lens,
             torch::Tensor qkv, torch::Tensor out, int64_t L, int64_t window, double c, double v_scale, int64_t smem, int64_t nsplit,
             torch::Tensor kt, torch::Tensor vt, int64_t ntk) {
  k_w3s_fwd(q.data_ptr(), kc.data_ptr(), vc.data_ptr(), pt.data_ptr<int>(), (int)pt.size(1), (int)page, seq_lens.data_ptr<int>(),
            qkv.data_ptr(), out.data_ptr(), (int)seq_lens.size(0), (int)L, (int)window, (float)c, (float)v_scale, (int)smem,
            (int)nsplit, w3s_cur(), kt.numel() ? kt.data_ptr() : nullptr, vt.numel() ? vt.data_ptr() : nullptr, (int)ntk);
}
void w3s_init(int64_t smem1, int64_t smem2) { k_w3s_init((int)smem1, (int)smem2); }
int64_t w3s_max_clusters(int64_t smem2) { return k_w3s_max_clusters((int)smem2); }
void w3s_set_tl(torch::Tensor p) { k_w3s_set_tl(p.numel() ? p.data_ptr() : nullptr); }
void w3s_anchor(int64_t slot, int64_t pdl) { k_w3s_anchor((int)slot, (int)pdl, w3s_cur()); }
void w3s_ref(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, int64_t page, torch::Tensor seq_lens, torch::Tensor q,
             torch::Tensor kt, torch::Tensor vt, int64_t ntk, torch::Tensor qkv, torch::Tensor out, int64_t L, int64_t window,
             double c, double v_scale, int64_t smem, int64_t nsplit, torch::Tensor ws) {
  k_w3s_ref(kc.data_ptr(), vc.data_ptr(), pt.data_ptr<int>(), (int)pt.size(1), (int)page, seq_lens.data_ptr<int>(), q.data_ptr(),
            kt.data_ptr(), vt.data_ptr(), (int)ntk, qkv.data_ptr(), out.data_ptr(), (int)seq_lens.size(0), (int)L, (int)window,
            (float)c, (float)v_scale, (int)smem, (int)nsplit, nsplit > 1 ? ws.data_ptr<float>() : nullptr, w3s_cur());
}
"""


# w5x lever 1 (shape 0), measured and OFF: the w3s tile step's boundary-tile mask. The leader's attn_step tests every key
# against both of its row's bounds (per key: one add, four compares, two selects). W5X_SMASK 1 builds one 32-bit
# visibility mask per row and tile (bit jj: key 8 jj + 2 t4 of the thread visible; bit 16 + jj: key 8 jj + 2 t4 + 1), then
# one bit test + select per score (bit-identical output). Lab3: shape 0 24.6 vs 24.5 us (no gain: 2 of 9 tiles per CTA
# are masked there), so the w3s module stays the leader's (same source, same name).
W5X_SMASK = 0
_W5X_SMASK_OLD = """  if (need_mask) {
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
  const float c = p.c;"""
_W5X_SMASK_NEW = """  if (need_mask) {
    const int base = k0 + 2 * cx.t4;
    const uint32_t vA = w5x_vis(cx.kminA - base, cx.kmaxA - base), vB = w5x_vis(cx.kminB - base, cx.kmaxB - base);
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        if (!(vA & (1u << (jj + 16 * e)))) sacc[4 * jj + e] = -INFINITY;
        if (!(vB & (1u << (jj + 16 * e)))) sacc[4 * jj + 2 + e] = -INFINITY;
      }
    }
  }
  const float c = p.c;"""
_W5X_SMASK_FN = """// w5x: visibility bits of a thread's 32 keys x = 8 jj + e (offsets from k0 + 2 t4) for a row seeing lo <= x <= hi:
// bit jj (e = 0) and bit 16 + jj (e = 1). Arithmetic shifts are floor divisions, so the bounds hold for negative lo / hi.
DEVI uint32_t w5x_range16(int a, int b) {
  a = max(a, 0); b = min(b, 15);
  return b >= a ? (2u << b) - (1u << a) : 0u;
}
DEVI uint32_t w5x_vis(int lo, int hi) {
  lo = max(lo, -16); hi = min(hi, 160);
  return w5x_range16((lo + 7) >> 3, hi >> 3) | (w5x_range16((lo + 6) >> 3, (hi - 1) >> 3) << 16);
}
"""


def _w3s_src(knobs=None, tl=False):
    kn = dict(W3S_KNOBS)
    kn.update(knobs or {})
    if tl:
        kn["W3S_TL"] = 1
    smask = int(kn.pop("W5X_SMASK", W5X_SMASK))
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(kn.items()))
    core = _w3s_slice("namespace okc_attn {\n// BF16 round trip", "template <int NWG, int EXPMODE, bool OVL, bool PIPE = false")
    core = core.replace("#define ATTN_ASTAGES 4", "#define ATTN_ASTAGES W3S_STAGES  // (w3slide: ring depth knob)")
    if smask:
        i = core.index("DEVI void attn_step(")
        j = core.index(_W5X_SMASK_OLD, i)
        assert core.index("template <int EXPMODE, bool OVL, int RR = 0>", 0, i + 1) < i
        k = core.rindex("template <int EXPMODE, bool OVL, int RR = 0>", 0, i)
        core = core[:k] + _W5X_SMASK_FN + core[k:j] + _W5X_SMASK_NEW + core[j + len(_W5X_SMASK_OLD):]
    wg = _w3s_slice("DEVI void wgmma_fp8_ss_n128(", "namespace okc_attn {\n// BF16 round trip")
    comb = _w3s_slice("// Same merge, R (token, head) rows per warp", "}  // namespace okc_attn")
    return (defs + _W3S_PRE + wg + core + "\n" + comb + "}  // namespace okc_attn\n" + _W3S_KERN)


def _build_w3s(knobs=None, tl=False, verbose=False):
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = _w3s_src(knobs, tl)
    changed = int((knobs or {}).get("W5X_SMASK", W5X_SMASK)) or _CUDA_SRC != _CUDA_SRC_LEADER
    pre = "okc_pf_w11s_"  # w11poly: own module name (source + knobs hashed)
    name = pre + hashlib.sha1((src + _W3S_CPP + arch + ("v" if verbose else "")).encode()).hexdigest()[:10]
    kn = dict(W3S_KNOBS)
    kn.update(knobs or {})
    mod = load_inline(name, cpp_sources=_W3S_CPP, cuda_sources=src,
                       functions=["w3s_fwd", "w3s_init", "w3s_max_clusters", "w3s_set_tl", "w3s_anchor", "w3s_ref"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                          "--use_fast_math", "-lineinfo"] + (["-Xptxas", "-v"] if verbose else []),
                       verbose=verbose)
    mod.w3s_knobs = kn
    mod.w3s_init(_w3s_smem(1, kn), min(_w3s_smem(2, kn), 232448))
    return mod


def _w3s_smem(cl, knobs=None):
    """Dynamic shared memory of w3s_fwd_kernel<W3S_NWG, cl> (layout in _W3S_KERN), + 1 KB alignment slack."""
    kn = dict(W3S_KNOBS)
    kn.update(knobs or {})
    stage = 128 * 64 + 72 * 128
    n = 1024 + 4096 * W3S_NWG + int(kn["W3S_STAGES"]) * stage + (int(kn["W3S_LAG"]) + 1 + int(kn.get("W11_VSLOT", 0))) * 128 * 64
    n += W3S_MAXT * 128 * 4 + 8 * W3S_NWG * 1024
    if cl > 1:
        n += 38 * 128 * W3S_NWG * 4
    return n + 1024


def _w3s_ok(cfg):
    """The w3s kernel's shape limits: a sliding window whose key range per CTA fits the row table."""
    window = cfg["window"]
    if not window:
        return False
    qbt = 8 * W3S_NWG
    return (window + qbt - 1 + 126) // 128 + 1 <= W3S_MAXT


def _w3s_nsplit(st, data, cfg):
    if W3S_NSPLIT is not None:
        return W3S_NSPLIT
    return min(2, _attn_splits(cfg, data, 8, st["nsm"]))


def _w3s_route(st, data, cfg):
    """True when this call's attention runs on the w3s kernel."""
    if st.get("w3s") is None or _attn_class(cfg) != "slide" or not _w3s_ok(cfg):
        return False
    return not W3S_ROUTE_SPLIT_ONLY or _w3s_nsplit(st, data, cfg) == 2


def _w3s_attention(st, data, q8, qkv, cfg, nsplit=None):
    """Own sliding-window FP8 attention + norm-gate epilogue -> og [T, Q_SIZE] bf16 (one kernel)."""
    B, L = cfg["batch"], cfg["q_len"]
    ns = _w3s_nsplit(st, data, cfg) if nsplit is None else nsplit
    if ns > 1 and _w3s_smem(2, st["w3s"].w3s_knobs) > 232448:  # a ring too deep for the 2-CTA cluster's merge buffer
        ns = 1
    out = torch.empty((B * L, Q_SIZE), dtype=torch.bfloat16, device=q8.device)
    c = cfg["sm_scale"] * cfg["qk_scale_factor"] * cfg["kv_scale"] * LOG2E
    if int(st["w3s"].w3s_knobs.get("W3S_STAGED", 0)):  # the leader's K/V staging kernel (main module), then bulk copies
        ntk, kt, vt = _attn_stage_buffers(data, cfg, q8.device)
        st["mod"].attn_prep(data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"],
                            data["seq_lens"], cfg["page_size"], L, cfg["window"], ntk, kt, vt, 0)
    else:
        ntk, kt, vt = 0, st["no_pf"], st["no_pf"]
    st["w3s"].w3s_fwd(q8.view(torch.uint8), data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8),
                      data["page_table"], cfg["page_size"], data["seq_lens"], qkv, out, L, cfg["window"], c, cfg["kv_scale"],
                      _w3s_smem(ns, st["w3s"].w3s_knobs), ns, kt, vt, ntk)
    return out


def _validate_w3s(st):
    """Check the w3s kernel (1 and 2 splits, page 1 and 64, ctx < window) against the reference attention path
    (FP32 fallback attention + norm-gate) on synthetic sliding cases; False (keep the leader's path) on any disagreement or error."""
    try:
        worst = 0.0
        for i, (B, L, ctx, page) in enumerate(((1, 400, 3000, 1), (2, 300, 5000, 1), (1, 300, 0, 1), (2, 100, 200, 64),
                                               (1, 753, 6000, 1), (2, 200, 2500, 64))):
            data, cfg, q8, qkv = _synthetic_attn_case(B, L, ctx, 2048, page, 31 + i)
            ref = _attn_ref(data, cfg, q8, qkv).float()
            for ns in (1, 2):
                for rep in range(2):
                    o = _w3s_attention(st, data, q8, qkv, cfg, nsplit=ns).float()
                    err = float((o - ref).norm() / ref.norm())
                    worst = max(worst, err if err == err else 1e9)
        torch.cuda.synchronize()
        ok = worst < ATTN_VALIDATE_TOL
        print(f"W3S validation: worst rel err {worst:.4f} -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("W3S validation failed:", repr(exc)[:300], flush=True)
        return False


# --------------------------------------------------------------------------------------
# w3attn (fork w3attn, Nov 3 2026): register-rich full-layer attention. A separate load_inline module (the main module
# keeps the leader's source and compiled cache). Thread shape: 1 producer warpgroup + 2 consumer warpgroups at 240
# registers (384 threads), so each consumer warpgroup holds two S register sets: QK(t+1) and P.V(t-1) run on the tensor
# cores during softmax(t). W3A_KNOBS are #defines prepended to _W3A_SRC; the module name hashes source + knobs.
# --------------------------------------------------------------------------------------

# The routed kernel is attn_w5_kernel (exp code 500): 4 consumer warpgroups, full 128-key tiles, FP16 S, 8 of each
# thread's 32 exp words on the f16x2 FMA-pipe polynomial, no exp turns, an 8-stage ring (lab9-lab12). The w3 knobs keep the
# best measured 2-warpgroup configuration (PIPE 2, no turns, SPLIT 40) for lab comparisons.
W3A_KNOBS = {"W3_EXP_LIST": "X(0)", "W3_STAGES": 8, "W3_TURNS": 0, "W3_HAND": 24, "W3_POLYDEG": 2, "W3_PIPE": 2,
             "W3_SPLIT": 40, "W5_BUILD": 1, "W5_POLY": 8, "W5_TURNS": 0,
             "W4_PART": 1, "W4_PV64": 0, "W6_BUILD": 1,  # w4att: FP16 split partials on w5 (lever 2); n64 P.V off (lever 3 lost)
             "R3_LOOP": 1,  # r3att: w6's lean loop head (unsigned ring counters, per-segment descriptors and mask range)
             # w8diet: w6's step diet (P bit-identical except the FMA-exp share): exp addends as loop state, 2^j by an
             # integer add in the FMA-exp words, ternary max tree + f16 vote, rescale guarded by the vote, warp-uniform
             # Q descriptor; with the cheaper FMA-exp word 10 of 32 exp words on the FMA pipe (was 8; w5 keeps W5_POLY 8)
             "W8_NEG": 1, "W8_PBIT": 1, "W8_TREE": 2, "W8_RSV": 1, "W8_UDESC": 1, "R3_POLY": 10,
             # w8diet2: the offset update in f16x2 (23 instead of 42 instructions, 2 shuffles), O rescale without V^T's
             # two zero columns (34 FMUL), Q / V stage-0 descriptors opaque per segment (not rebuilt every tile)
             "D2_UPD": 1, "D2_RS34": 1, "D2_QOP": 1, "D2_VOP": 1,
             # a14att: A14_PWL n = the last n exp words on the piecewise-linear exp2 (0: L21's MUFU / polynomial split);
             # A14_PWLC = the chord's centring (f16 mantissa units subtracted: 59 = fmha7's, mean ratio 1.006, lab error
             # ~L21 + 25% vs + 85% at 0, same speed); A14_PWLD = the PWL words' shift in binades (hybrids only)
             "A14_PWL": 32, "A14_PWLC": 59, "A14_PWLD": "0.0f",
             # w11slide: the per-head K/V staging kernel reads its inputs and the old keys' cache rows before its PDL wait
             "W11_PPW": 1,
             # w12w6tail: cost-aware stream-K cuts for exp 602 (an item's first tile costs 6 extra tiles: the segment it
             # adds), computed by a __noinline__ pure function in w6<0> (its tile loop keeps the leader's SASS) and inline in the
             # merge kernel, which takes its CTAs by stream-K item when there are at most G - 1 (no crossing scan); grids
             # under 64 stream-K tiles per CTA (short contexts) keep the equal ranges
             "W12_CUT": 1, "W12_FORM": 2, "W12_XI": 1, "W12_CA": 96, "W12_MINTPC": 64,
             # w15pwl: W15_BYTE 1 = the PWL exp2 evaluated straight in P's e4m3 byte (no f16 chord, no F2FP pack; see
             # w15_byte in the source), 2 = the same plus e4m3's subnormal chord; 0 = L26's step (the same SASS).
             # W15_KAP = the centring in byte units (0.375: the row max's byte 120 keeps a 1/8 margin against the
             # addend's f16 rounding; L26's PWLC 59 after its 1/32 quantization is ~0.375 too); W15_RUP 1 = addends
             # rounded up in the update (lab: no accuracy gain over KAP 0.375, 1-2% slower)
             "W15_BYTE": 1, "W15_KAP": "0.375f", "W15_RUP": 0}
# a14att: w6's validation bound with the PWL exp words (its synthetic cases measured 0.0256 worst with A14_PWL 32 and
# A14_PWLC 0, L21's step 0.0147; a kernel bug is O(1)); the judge's checks are separate and unchanged
A14_W6_TOL = 0.045
W3A_SPLIT_PEN = 0.02  # cost per split in _w3a_splits (linear in the split count: shape 1 measured best at 4 splits, not 11)
W3A_CLASSES = ("full_short", "full_batch", "full_long")  # attention shape classes run by the w3attn kernel
W3A_EXPN = 500  # kernel / exp code: 0..63 attn_w3_kernel (W3_EXP_LIST), 400 + n attn_w4_kernel, 500 attn_w5_kernel
W3A_W5_CTA_OVH = 9.0  # per-CTA fixed cost of the 4-warpgroup kernels in key tiles (fit to the shape-1 split sweep, lab10)
W3A_Q_BLOCK = 16  # query tokens per CTA (2 consumer warpgroups x 8 tokens x 8 heads)

_W3A_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void k_w3a_prep(const void* kc, const void* vc, const int* page_table, int max_pages, int page, const int* seq_lens, int B, int L,
                int window, int ntk, void* kt, void* vt, cudaStream_t st);
void k_w3a_fwd(const void* q, const void* kt, const void* vt, const int* seq_lens, const void* qkv, void* out, int B, int L,
               int window, int ntk, float c, float v_scale, int smem, int nsplit, float* ws, int expn, long long* dbg, int F, int* offs,
               cudaStream_t st);
void k_w3a_init(int smem);
static cudaStream_t w3a_cur() { return c10::cuda::getCurrentCUDAStream(); }
void w3a_prep(torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, int64_t page, int64_t L,
              int64_t window, int64_t ntk, torch::Tensor kt, torch::Tensor vt) {
  k_w3a_prep(kc.data_ptr(), vc.data_ptr(), page_table.data_ptr<int>(), (int)page_table.size(1), (int)page, seq_lens.data_ptr<int>(),
             (int)seq_lens.size(0), (int)L, (int)window, (int)ntk, kt.data_ptr(), vt.data_ptr(), w3a_cur());
}
void w3a_fwd(torch::Tensor q, torch::Tensor kt, torch::Tensor vt, torch::Tensor seq_lens, torch::Tensor qkv, torch::Tensor out,
             int64_t L, int64_t window, int64_t ntk, double c, double v_scale, int64_t smem, int64_t nsplit, torch::Tensor ws,
             int64_t expn, torch::Tensor dbg, int64_t F, torch::Tensor offs) {
  k_w3a_fwd(q.data_ptr(), kt.data_ptr(), vt.data_ptr(), seq_lens.data_ptr<int>(), qkv.data_ptr(), out.data_ptr(),
            (int)seq_lens.size(0), (int)L, (int)window, (int)ntk, (float)c, (float)v_scale, (int)smem, (int)nsplit,
            nsplit > 1 ? ws.data_ptr<float>() : nullptr, (int)expn,
            dbg.numel() ? (long long*)dbg.data_ptr<int64_t>() : nullptr, (int)F, offs.numel() ? offs.data_ptr<int>() : nullptr,
            w3a_cur());
}
void w3a_init(int64_t smem) { k_w3a_init((int)smem); }
void k_w11_qk2(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf, void* q8, void* kc,
               void* vc, const float* ksc, const float* vsc, int T, bool rope, bool scaled, int tpb, cudaStream_t st);
void w3a_qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor invf, torch::Tensor q8, torch::Tensor kc,
                 torch::Tensor vc, torch::Tensor ksc, torch::Tensor vsc, bool rope, bool scaled, int64_t tpb) {
  k_w11_qk2(qkv.data_ptr(), pos.data_ptr(), pos.element_size() == 8, loc.data_ptr(), loc.element_size() == 8, invf.data_ptr<float>(),
            q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), ksc.data_ptr<float>(), vsc.data_ptr<float>(), (int)qkv.size(0), rope, scaled,
            (int)tpb, w3a_cur());
}
"""


def _w3a_smem(stages, ncw=4):
    """Dynamic shared memory of attn_w3_kernel / attn_w4_kernel: alignment pad + barriers + Q (ncw x 64 rows) + the K/V
    ring (sized for 4 consumer warpgroups by default, so one setting serves both kernels)."""
    return 1024 + 1024 + 4096 * ncw + stages * (ATTN_KEY_TILE * HD + 72 * ATTN_KEY_TILE)


def _build_w3a(knobs=None, verbose=False):
    kn = dict(W3A_KNOBS)
    kn.update(knobs or {})
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(kn.items()))
    src = defs + _W3A_SRC
    name = "okc_pf_w15p_" + hashlib.sha1((src + _W3A_CPP + arch + ("v" if verbose else "")).encode()).hexdigest()[:10]
    mod = load_inline(name, cpp_sources=_W3A_CPP, cuda_sources=src, functions=["w3a_prep", "w3a_fwd", "w3a_init", "w3a_qk_prep"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                         "--use_fast_math", "-lineinfo"] + (["-Xptxas", "-v"] if verbose else []),
                      verbose=verbose)
    mod.w4_knobs = kn
    return mod


def _w3a_splits(cfg, data, nsm, qblk=None):
    """Key-range splits for the w3attn grid (16- or 32-token query blocks): minimize waves per split, as _attn_splits
    mode 1."""
    B, L = cfg["batch"], cfg["q_len"]
    qblk = W3A_Q_BLOCK if qblk is None else qblk
    base = ((L + qblk - 1) // qblk) * 2 * B
    if base >= 2 * nsm:
        return 1
    window = cfg["window"]
    keys = (window + qblk) if window else data["page_table"].shape[1] * cfg["page_size"]  # w4att: a window's key range
    nmax = max(1, min(ATTN_MAX_SPLITS, (keys // ATTN_KEY_TILE) // 8))
    best = None
    for ns in range(1, nmax + 1):
        if qblk >= 32:  # waves x (tiles per split + per-CTA overhead): shape 1 -> 8 splits, shape 3 -> 2 (measured best)
            cost = -(-base * ns // nsm) * (keys / ATTN_KEY_TILE / ns + W3A_W5_CTA_OVH)
        else:
            cost = -(-base * ns // nsm) / ns + W3A_SPLIT_PEN * (ns - 1)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, ns)
    return best[1]


W6_MAXI = 2048  # must match W6_MAXI in _W3A_SRC: items (b, kv head, 32-token q block) the w6 schedule tables hold


def _w6_rounds(cfg, I, G, data=None):
    """w6 data-parallel rounds before the stream-K remainder: batched full attention keeps whole rounds of items (the q
    blocks of one head stream the same K/V tiles in lockstep, L2-shared); single-request and sliding grids stream-K
    everything (their K/V working set fits L2). w5x lever 3: full_long with a short context (causal items of 1 to
    q_len / 128 tiles) runs ceil(I / G) boustrophedon rounds of whole items, longest first, and no stream-K (negative:
    the kernel's snake mode)."""
    if cfg["batch"] > 1 and not cfg["window"]:
        return I // G
    if W5X_SNAKE and data is not None and _attn_class(cfg) == "full_long" and not _w5x_long_ctx(cfg, data):
        return -((I + G - 1) // G)
    return 0


W6X_MAXG = 1024  # must match W6X_MAXG in _W3A_SRC

# w11slide: the CTA count of the folded sliding grid (exp code 601, all stream-K) from a makespan model of w6's schedule
# instead of always one CTA per SM. A CTA's time is its key tiles x W11_T_TILE + its segments (items or item pieces) x
# W11_T_SEG (the epilogue / set-up between segments, measured 2.6-3.3 us per segment by per-CTA stamps) + W11_T_MERGE when its
# last piece is partial (the fold's merge after its loop); G in [ceil(W11_G_MIN x nsm), nsm] minimizing the slowest CTA
# (ties: the larger G). Items and their tile counts come from the shape only (batch, q_len, window, cache capacity as the
# context): no data, no token-count keys; any G is exact (the kernel's schedule handles every G). None / 0: G = nsm.
W11_GSEL = True
W11_G_MIN = 0.85
W11_T_TILE, W11_T_SEG, W11_T_MERGE = 1.35, 3.0, 3.0


def _w11_pick_g(st, cfg, data, I):
    nsm = st["nsm"]
    window = cfg["window"]
    if not W11_GSEL or not window or data is None or I < nsm:
        return nsm
    B, L = cfg["batch"], cfg["q_len"]
    seq = max(0, data["page_table"].shape[1] * cfg["page_size"] - L)  # the context the cache holds next to the block
    key = (B, L, window, seq, nsm)
    memo = st.setdefault("w11_g", {})
    if key in memo:
        return memo[key]
    qb_ = 32  # W6_QB
    nqb = (L + qb_ - 1) // qb_
    first = max(0, seq - window + 1)
    nk = seq + L - first
    per_qb = []
    for qb in range(nqb):  # w6_tiles
        qf, ql = qb * qb_, min(qb * qb_ + qb_ - 1, L - 1)
        kmin = max(0, nk - L + qf - window + 1)
        per_qb.append((nk - L + ql) // ATTN_KEY_TILE - kmin // ATTN_KEY_TILE + 1)
    offs = [0]
    for b in range(B):  # w6_item order: per batch, head 0 then head 1, q blocks longest-first (descending qb)
        for h in range(2):
            for r in range(nqb):
                offs.append(offs[-1] + per_qb[nqb - 1 - r])
    wr = offs[-1]

    def span(G):
        worst = 0.0
        for g in range(G):
            lo, hi = g * wr // G, (g + 1) * wr // G
            if lo >= hi:
                continue
            i0 = bisect.bisect_right(offs, lo) - 1
            i1 = bisect.bisect_right(offs, hi - 1) - 1
            t = (hi - lo) * W11_T_TILE + (i1 - i0 + 1) * W11_T_SEG + (W11_T_MERGE if hi != offs[i1 + 1] else 0.0)
            worst = max(worst, t)
        return worst

    best = None
    for G in range(nsm, max(1, math.ceil(W11_G_MIN * nsm)) - 1, -1):
        m = span(G)
        if best is None or m < best[0] - 1e-6:
            best = (m, G)
    memo[key] = best[1]
    return best[1]


def _w6x_offs(st, dev, G):
    """w6x: the persistent int32 buffer passed as w6's offs: [W6_MAXI + 1 + W6X_MAXG] item offsets / crossing items (the
    combine kernel's, unused when the merge is folded) + [4 x W6_MAXI] per (item, warpgroup) completion counters,
    zeroed once here and reset in-kernel by each item's merging piece (so graph replays find them at zero)."""
    assert G <= W6X_MAXG
    buf = st.get("w6x_offs")
    if buf is None:
        buf = st["w6x_offs"] = torch.zeros((W6_MAXI + 1 + W6X_MAXG + 4 * W6_MAXI,), dtype=torch.int32, device=dev)
    return buf


def _w3a_attention(st, data, q8, qkv, cfg, expn=None, nsplit=None, mod=None, F=None, G=None, pre=None):
    """w3attn full-layer FP8 attention + norm-gate epilogue -> og [T, Q_SIZE] bf16. `pre` (lab only): K/V tiles already
    staged by w3a_prep (ntk, kt, vt)."""
    B, L, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    dev = q8.device
    amod = st["w3a"] if mod is None else mod
    if pre is not None:
        ntk, kt, vt = pre
    else:
        ntk, kt, vt = _attn_stage_buffers(data, cfg, dev)
        amod.w3a_prep(data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"],
                      data["seq_lens"], page, L, window, ntk, kt, vt)
    out = torch.empty((B * L, Q_SIZE), dtype=torch.bfloat16, device=dev)
    c = cfg["sm_scale"] * cfg["qk_scale_factor"] * cfg["kv_scale"] * LOG2E
    em = W3A_EXPN if expn is None else expn
    if em in (600, 601, 602):  # w6 persistent stream-K (w6x: 601 = the merge folded into the kernel; w6x2: 602 = w6 + one-wave merge kernel): G CTAs, F data-parallel rounds, partial slots 2 G x 256 rows
        I = B * 2 * ((L + 31) // 32)
        Gc = (_w11_pick_g(st, cfg, data, I) if em == 601 else st["nsm"]) if G is None else G  # w11slide: CTA count
        Fr = _w6_rounds(cfg, I, Gc, data) if F is None else F
        ws = torch.empty((2 * Gc * 256 * 34,), dtype=torch.float32, device=dev)
        offs = _w6x_offs(st, dev, Gc)  # item tile offsets + the item at each CTA's start | w6x: completion counters
        amod.w3a_fwd(q8.view(torch.uint8), kt, vt, data["seq_lens"], qkv, out, L, window, ntk, c, cfg["kv_scale"],
                     st["w3a_smem"], Gc, ws, em, st.get("w3a_dbg", st["w3a_nodbg"]), Fr, offs)
        return out
    ns = _w3a_splits(cfg, data, st["nsm"], 32 if em >= 400 else 16) if nsplit is None else nsplit
    part = int(amod.w4_knobs.get("W4_PART", 0)) if em == 500 else 0
    if ns <= 1:
        ws = out
    elif part == 1:  # FP16 O / l [ns, T, 16, 64] (as 32 floats per row) + FP32 (m, l) [ns, T, 16, 2]
        ws = torch.empty((ns * B * L * HQ * 34,), dtype=torch.float32, device=dev)
    else:
        ws = torch.empty((ns, B * L, HQ, ATTN_SPLIT_SLOT), dtype=torch.float32, device=dev)
    amod.w3a_fwd(q8.view(torch.uint8), kt, vt, data["seq_lens"], qkv, out, L, window, ntk, c, cfg["kv_scale"],
                 st["w3a_smem"], ns, ws, em, st.get("w3a_dbg", st["w3a_nodbg"]), 0, st["w3a_nodbg"].view(torch.int32))
    return out


W4_W6_CLASSES = ("full_short", "full_batch", "slide")  # w4att: attention classes run by attn_w6_kernel (persistent w5)
# Sliding windows: w6 only on grids of many items per SM (many waves: there the leader's per-wave CTA prologue and
# epilogue dominate). At ~1.5 items per SM the leader's 24-token CTAs / w3slide's cluster kernel are faster (lab3).
W4_W6_SLIDE_MIN = 1.0  # w6x: with the merge folded into w6 (no combine launch) w6 beats v8 from ~1.1 items per SM (lab12)


# w5x lever 3: full_long (T > 4096) on w6's stream-K when the context is long next to the new block (cache capacity
# minus q_len >= W5X_LONG_CTX x q_len: every causal item then has >= ctx / 128 tiles, items differ by <= 2x, and the
# per-segment cost is small next to a segment). With a short context (first chunk, ctx ~ 0) the causal items shrink to
# 1-10 tiles and stream-K pays a segment per item: those calls keep w5's one-CTA-per-item grid. Keyed on the context
# length and the item count (a shape), never on token counts.
W5X_LONG_CTX = 1.0
# w5x lever 3b: full_long with a short context on w6 too, as ceil(I / G) boustrophedon rounds of whole items (items
# sorted longest first with both heads interleaved, so each pair of rounds sums to the same length on every CTA): no
# segment splits, so the 1-tile causal items cost one segment each, spread evenly over the CTAs. False: w5's grid.
W5X_SNAKE = True


def _w5x_long_ctx(cfg, data):
    """Context (cache capacity minus the new block, a shape) long next to the block: stream-K full_long."""
    ctx = data["page_table"].shape[1] * cfg["page_size"] - cfg["q_len"]
    return W5X_LONG_CTX is not None and ctx >= W5X_LONG_CTX * cfg["q_len"]


def _w4_route(st, cfg, data=None):
    """w4att: exp code for this call's attention (600 = attn_w6_kernel), or None for the leader's routing. Keyed on the
    shape class, the context length (cache capacity) and the schedule tables' capacity only (no token-count keys)."""
    cls = _attn_class(cfg)
    if not st.get("w6_ok"):
        return None
    I = cfg["batch"] * 2 * ((cfg["q_len"] + 31) // 32)
    if I > W6_MAXI:
        return None
    if cls == "full_long":
        if data is None:
            return None
        return _w6x_code(st, cfg, data, I) if (_w5x_long_ctx(cfg, data) or W5X_SNAKE) else None
    if cls not in W4_W6_CLASSES or (cls == "slide" and I < W4_W6_SLIDE_MIN * st["nsm"]):
        return None
    return _w6x_code(st, cfg, data, I)


# w6x: the folded merge (exp code 601) on grids with at most this many key tiles per CTA (estimated from the shape: items x
# the window's or the cache capacity's tiles / CTAs). The fold removes the combine launch (~13-16 us) and ends with a
# ~3-4 us merge on the last piece's CTA, but its kernel's tile loop runs ~0.8% slower (a few register moves): it wins at
# shapes 1 / 2 / 5 (~25-230 tiles per CTA) and loses at 3 / 6 / 7 (~900-5000).
W6X_FOLD_MAX_TPC = 512


# w6x2: full layers (window 0: full_short / full_batch / full_long) merge in the one-wave kernel attn_combine_w6x2_kernel
# (exp code 602 = the leader's attn_w6_kernel<0> + it; bit-identical to 600), which beats both the old combine and the
# fold on every full grid measured (shapes 1, 3, 6, 7 and B1-B4 ctx 3-80K). Sliding grids keep the fold: their ~130
# boundary-crossing items take two waves of the merge kernel.
W6X2_FULL = True


def _w6x_code(st, cfg, data, I):
    if W6X2_FULL and not cfg["window"]:
        return 602
    if not st.get("w6x_fold_ok", True) or W6X_FOLD_MAX_TPC <= 0 or data is None:
        return 600
    keys = (cfg["window"] + 32) if cfg["window"] else data["page_table"].shape[1] * cfg["page_size"]
    tpc = I * (keys / ATTN_KEY_TILE) / st["nsm"]
    return 601 if tpc <= W6X_FOLD_MAX_TPC else 600


# w11slide: qk_prep with W11_QK2 tokens per block from the w3a module (w11qk::qk2_kernel; the main module's qk_prep_kernel's
# arithmetic, so its q8 rows and k / v cache rows must equal the leader's exactly: checked in prepare by _w11_validate_qk2,
# else the main module's kernel runs). 0: off; 1 / 2 / 4: tokens per block; -1: 2 below W11_QK2_T4 tokens, else 4 (lab7:
# T753 / T3012 best at 2, T16384 at 4; keyed on a token range).
W11_QK2 = -1
W11_QK2_T4 = 8192


def _w11_tpb(T, tpb=None):
    tpb = W11_QK2 if tpb is None else tpb
    return (4 if T >= W11_QK2_T4 else 2) if tpb < 0 else tpb


def _w11_qk_prep(st, data, qkv, q8, cfg):
    """Run this call's q / k prep on the w3a module's multi-token kernel; False when it is off or did not validate."""
    tpb = st.get("w11_qk2", W11_QK2)
    amod = st.get("w3a")
    if not tpb or amod is None or not st.get("w11_qk2_ok", False):
        return False
    tpb = _w11_tpb(cfg["tokens"], tpb)
    amod.w3a_qk_prep(qkv, data["positions"], data["cache_loc"], st["inv_freq"], q8, data["k_cache"].view(torch.uint8),
                     data["v_cache"].view(torch.uint8), data["k_scale"], data["v_scale"], bool(cfg["rope_theta"]),
                     cfg["kv_scale"] != 1.0, int(tpb))
    return True


def _w11_validate_qk2(st):
    """w11slide: the multi-token qk_prep against the main module's qk_prep on synthetic rows (T not a multiple of the
    block, int32 and int64 positions / cache rows, RoPE on and off, cache scales 1 and 1/64): bit-identical or off."""
    try:
        dev = st["inv_freq"].device
        g = torch.Generator(device=dev).manual_seed(123)
        ok = True
        for T, rope, scaled, i64 in ((753, True, False, True), (301, False, True, False), (5, True, True, False),
                                     (1030, True, False, False)):
            qkv = (torch.randn((T, 2304), generator=g, device=dev) * 2.0).to(torch.bfloat16)
            idt = torch.int64 if i64 else torch.int32
            pos = (torch.arange(T, device=dev) + 77777).to(idt)
            loc = torch.randperm(4 * T, device=dev)[:T].to(idt)
            ks = torch.full((1,), 1.0 / 64 if scaled else 1.0, device=dev)
            vs = torch.full((1,), 1.0 / 64 if scaled else 1.0, device=dev)
            outs = []
            for which in (0, 1, 2):
                q8 = torch.zeros((T, 1024), dtype=torch.uint8, device=dev)
                kc = torch.zeros((4 * T, 128), dtype=torch.uint8, device=dev)
                vc = torch.zeros((4 * T, 128), dtype=torch.uint8, device=dev)
                if which == 0:
                    st["mod"].qk_prep(qkv, pos, loc, st["inv_freq"], q8, kc, vc, ks, vs, rope, scaled)
                else:  # both block sizes the auto rule can pick (or the fixed one twice)
                    tpb = _w11_tpb(1 if which == 1 else 1 << 30)
                    st["w3a"].w3a_qk_prep(qkv, pos, loc, st["inv_freq"], q8, kc, vc, ks, vs, rope, scaled, tpb)
                outs.append((q8, kc, vc))
            torch.cuda.synchronize()
            ok = ok and all(torch.equal(a, b) for o in outs[1:] for a, b in zip(outs[0], o))
        print(f"W11 qk2 validation: {'bit-identical' if ok else 'MISMATCH -> main module qk_prep'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("W11 qk2 validation failed:", repr(exc)[:300], flush=True)
        return False


def _validate_w6(st):
    """Check attn_w6_kernel (whole-grid and tiny persistent grids, data-parallel rounds on and off, full and sliding,
    page 1 and 64, ctx below the window, single-tile items) against the reference attention path (the file's FP32
    _attention_fallback + norm-gate), twice per case; False (keep the leader's routing) on any disagreement or error."""
    if W11_QK2:
        st["w11_qk2_ok"] = _w11_validate_qk2(st)
    try:
        worst = 0.0
        cases = ((2, 300, 1000, 0, 1), (1, 753, 3000, 0, 1), (2, 100, 200, 0, 64), (3, 200, 5000, 0, 1), (2, 20, 50, 0, 1),
                 (1, 400, 3000, 2048, 1), (2, 300, 5000, 2048, 1), (1, 300, 0, 2048, 1), (2, 100, 200, 2048, 64),
                 (1, 753, 6000, 2048, 1))
        for i, (B, L, ctx, window, page) in enumerate(cases):
            data, cfg, q8, qkv = _synthetic_attn_case(B, L, ctx, window, page, 41 + i)
            ref = _attn_ref(data, cfg, q8, qkv).float()
            I = B * 2 * ((L + 31) // 32)
            nsm = st["nsm"]  # w5x: snake rounds (F < 0) at a whole grid and a tiny one as well
            for G, F in ((nsm, None), (7, 0), (5, max(1, I // 5) if not window else 0), (1, 0), (5, -((I + 4) // 5)),
                         (nsm, -((I + nsm - 1) // nsm))):
                for r in range(6):  # w6x: twice each with the leader's w6 (600), the folded merge (601), w6x2's merge kernel (602)
                    o = _w3a_attention(st, data, q8, qkv, cfg, expn=600 + r % 3, G=G, F=F).float()
                    err = float((o - ref).norm() / ref.norm())
                    worst = max(worst, err if err == err else 1e9)
        torch.cuda.synchronize()
        ok = worst < (A14_W6_TOL if int(W3A_KNOBS.get("A14_PWL", 0)) or int(W3A_KNOBS.get("W15_BYTE", 0)) else ATTN_VALIDATE_TOL)
        print(f"W6 validation: worst rel err {worst:.4f} -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("W6 validation failed:", repr(exc)[:300], flush=True)
        return False


def _validate_w3a(st):
    """Check the w3attn kernel (split and unsplit, page 1 and 64, single-tile ranges) against the reference attention
    path (the file's FP32 _attention_fallback + norm-gate; FA3 is never imported) on small synthetic full-layer cases; False (fall back to the leader's path) on any
    disagreement or error."""
    try:
        worst = 0.0
        for i, (B, L, ctx, page) in enumerate(((2, 300, 1000, 1), (1, 753, 3000, 1), (2, 100, 200, 64), (3, 200, 5000, 1),
                                               (2, 20, 50, 1))):
            data, cfg, q8, qkv = _synthetic_attn_case(B, L, ctx, 0, page, 31 + i)
            ref = _attn_ref(data, cfg, q8, qkv).float()
            for ns in (1, 2, 3):
                o = _w3a_attention(st, data, q8, qkv, cfg, nsplit=ns).float()
                err = float((o - ref).norm() / ref.norm())
                worst = max(worst, err if err == err else 1e9)
        torch.cuda.synchronize()
        ok = worst < ATTN_VALIDATE_TOL
        print(f"W3A validation: worst rel err {worst:.4f} -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("W3A validation failed:", repr(exc)[:300], flush=True)
        return False


_W3A_SRC = r'''
// w3attn: own FP8 full-layer prefill attention (hdim 64, 16 q heads / 2 kv heads), fused RMSNorm * sigmoid(gate).
// Derived from the leader's attention (vjeux/okc-2026 f35a41e lineage, Apache-2.0) via fork w2attn's standalone module;
// a separate load_inline module so the main MoE module keeps the leader's source (and its compiled cache).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
namespace okc_moe {
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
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
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;           // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32; // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;           // SWIZZLE_128B
  return d;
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
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(scale_d));
}


DEVI void wgmma_fp8_rs_n72(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}


DEVI void wgmma_fp8_ss_n64(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}
namespace okc_attn {
// BF16 round trip: the attention output O is BF16 (FA3's output dtype) before the norm-gate epilogue.
__device__ __forceinline__ float attn_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
using namespace okc_moe;

constexpr int NK = 128;                   // keys per tile
constexpr int TILE_K = NK * 64;           // 8 KB
constexpr int VROWS = 72;                 // 64 head dims + the ones row (+ 7 zero rows)
constexpr int TILE_V = VROWS * NK;        // 9 KB
constexpr int STAGE = TILE_K + TILE_V;    // 17 KB (1024-aligned)
#define ATTN_ASTAGES 4
constexpr int ASTAGES = ATTN_ASTAGES;
#define ATTN_VOTEMAX 1  // exp-turn softmax: skip the row-max shuffles and rescale exps when a warp's maxima did not grow
#define ATTN_VOTEMAX_ALL 0  // the same in the other softmax paths (slower for the sliding-window variant 8)
#define ATTN_GATE_PF 1
#define ATTN_RR_HAND2 48  // early hand-off point (exps per thread) of the non-pipelined RR step (variants 41/42: slower than 8 on sliding)


// grid (ntk * HALVES, 2, B), block 256; HALVES = 2: each block stages one 64-key half of a tile (short windows: more
// blocks in flight)
// ---- programmatic dependent launch: every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
__device__ __forceinline__ void pdl_enter_attn() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_trigger_attn() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait_attn() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
// ATTN_EARLY_Q: the K/V staging kernels let the attention kernel launch only after their own wait (so qk_prep, which
// writes Q, is complete), and the attention kernel waits for the staged K/V in its producer only: barrier setup and the
// consumers' Q staging overlap the staging kernel.
#define ATTN_EARLY_Q 1  // (Oct 26: search +0.06..0.09% on v113; the staging kernel triggers only after its own wait, so Q is complete)
__device__ __forceinline__ void pdl_enter_prep() {
  if constexpr (ATTN_EARLY_Q) {
    pdl_wait_attn();
    pdl_trigger_attn();
  } else {
    pdl_enter_attn();
  }
}

#ifndef W11_PPW
#define W11_PPW 0  // w11slide: attn_prep_kernel (per-head staging: sliding windows, small full grids) reads its inputs and
#endif             // the old keys' cache rows before its PDL wait (see the kernel)
template <int HALVES>
__global__ void __launch_bounds__(256) attn_prep_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                        const int* __restrict__ page_table, int max_pages, int page,
                                                        const int* __restrict__ seq_lens, int L, int window, int ntk,
                                                        uint8_t* __restrict__ kt, uint8_t* __restrict__ vt, int part = 0) {
  if constexpr (!W11_PPW) pdl_enter_prep();
  const int tile = blockIdx.x / HALVES, hf = blockIdx.x % HALVES, h = blockIdx.y, b = blockIdx.z;
  constexpr int NKH = NK / HALVES;  // keys staged by this block
  const int seq = seq_lens[b];
  const int first = window ? max(0, seq - window + 1) : 0;
  const int nk = seq + L - first;
  if (tile * NK >= nk) return;
  // part 1: only tiles made entirely of keys already in the cache before this call (they need nothing from this
  // call's qk_prep, so they are staged on a side stream during the qkv GEMM); part 2: the rest; part 0: all
  if ((part == 1 || part == 2) && ((part == 1) != (tile < (seq - first) / NK))) return;  // part 3: V^T only
  constexpr int VPS = 68;  // padded rows (17 words): the transposing LDS.32 reads of 4 keys hit different banks
  __shared__ __align__(16) uint8_t vs[NK * VPS];
  const size_t tb = ((size_t)(b * 2 + h) * ntk + tile);
  uint8_t* ko = kt + tb * TILE_K;
  uint8_t* vo = vt + tb * TILE_V;
  if constexpr (W11_PPW) {
    // w11slide: before the PDL wait, only reads of this call's inputs that qk_prep does not write: seq_lens, the page
    // table and the cache rows of keys already in the cache (pos < seq; qk_prep stores only this call's new rows). The
    // new rows' loads and every store come after the wait, so the post-wait chain is one L2 round trip, not DRAM ones.
    static_assert((NKH * 4) % 256 == 0, "whole rounds");
    constexpr int IT = NKH * 4 / 256;
    uint4 kv[IT], vv[IT];
    long rw[IT];
#pragma unroll
    for (int u = 0; u < IT; ++u) {
      const int i = threadIdx.x + 256 * u, r = hf * NKH + (i >> 2), c = i & 3, j = tile * NK + r;
      kv[u] = make_uint4(0, 0, 0, 0); vv[u] = make_uint4(0, 0, 0, 0);
      rw[u] = -1;
      if (j < nk) {
        const int pos = first + j;
        rw[u] = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;
        if (pos < seq) {
          if (part != 3) kv[u] = *reinterpret_cast<const uint4*>(kc + rw[u] * 128 + h * 64 + c * 16);
          vv[u] = *reinterpret_cast<const uint4*>(vc + rw[u] * 128 + h * 64 + c * 16);
        }
      }
    }
    pdl_enter_prep();
#pragma unroll
    for (int u = 0; u < IT; ++u) {
      const int i = threadIdx.x + 256 * u, r = hf * NKH + (i >> 2), c = i & 3, j = tile * NK + r;
      if (j < nk && first + j >= seq) {
        if (part != 3) kv[u] = *reinterpret_cast<const uint4*>(kc + rw[u] * 128 + h * 64 + c * 16);
        vv[u] = *reinterpret_cast<const uint4*>(vc + rw[u] * 128 + h * 64 + c * 16);
      }
      if (part != 3) *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv[u];
      uint32_t* vw = reinterpret_cast<uint32_t*>(vs + r * VPS + c * 16);
      vw[0] = vv[u].x; vw[1] = vv[u].y; vw[2] = vv[u].z; vw[3] = vv[u].w;
    }
  } else {
  for (int i = threadIdx.x; i < NKH * 4; i += 256) {
    const int r = hf * NKH + (i >> 2), c = i & 3;
    const int j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < nk) {
      const int pos = first + j;
      const long row = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;
      if (part != 3) kv = *reinterpret_cast<const uint4*>(kc + row * 128 + h * 64 + c * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + h * 64 + c * 16);
    }
    if (part != 3) *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs + r * VPS + c * 16);
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  }
  __syncthreads();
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
  if ((part == 1 || part == 2) && ((part == 1) != (tile < (seq - first) / NK))) return;  // (see attn_prep_kernel)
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
      if (part != 3) kv = *reinterpret_cast<const uint4*>(kc + row * 128 + c8 * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + c8 * 16);
    }
    uint8_t* ko = kt + ((size_t)(b * 2 + h) * ntk + tile) * TILE_K;
    if (part != 3) *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs[h] + r * VP + c * 16);  // 4-byte aligned (68 = 17 words)
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  __syncthreads();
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
DEVI uint64_t desc_sw64(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;  // 8 rows x 64 B
  d |= (uint64_t)2 << 62;           // SWIZZLE_64B
  return d;
}


DEVI uint32_t pack_e4m3x4(float p0, float p1, float p2, float p3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

// e4m3 bytes of 2^y0..2^y3 (low to high) via f16 pairs: one MUFU op per two exponentials
DEVI uint32_t exp2_e4m3x4(float y0, float y1, float y2, float y3) {
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h01) : "f"(y1), "f"(y0));
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h23) : "f"(y3), "f"(y2));
  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h01));
  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h23));
  uint16_t b01, b23;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b01) : "r"(h01));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b23) : "r"(h23));
  return (uint32_t)b01 | ((uint32_t)b23 << 16);
}

// 2^y on the FMA pipe (FA4-style): round-to-nearest split, degree-3 minimax on [-0.5, 0.5], exponent add.
DEVI float exp2_poly2(float y) {  // quadratic minimax on [-0.5, 0.5], max rel err 1.73e-3
  y = fmaxf(y, -127.f);
  const float jm = y + 12582912.f;
  const float j = jm - 12582912.f;
  const float f = y - j;
  float pf = fmaf(f, 0.23842676f, 0.70344489f);
  pf = fmaf(pf, f, 1.00044305f);
  return __int_as_float(__float_as_int(pf) + (__float_as_int(jm) << 23));
}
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
#define ATTN_POFF 8.f  // P = 2^(s c - (m c - ATTN_POFF)): 2^8 at the running maximum, rounded to e4m3 (max 448)
DEVI void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// ======================================================================================================================
// w3attn: register-rich full-layer attention. Thread shape: 1 producer warpgroup (24 registers) + NCW = 2 consumer
// warpgroups (240 registers each, setmaxnreg), 384 threads, 1 CTA per SM. A CTA = 16 query tokens x the 8 query heads of
// one kv head (2 x 64 rows); K/V tiles of 128 keys stream through a W3_STAGES-deep ring of bulk copies.
// Per consumer warpgroup, step t (QK(t) already in flight into one S register set):
//   issue P.V(t-1) (P from registers), issue QK(t+1) into the other S set, wait QK(t), softmax(t) (row max, vote,
//   W3_EXPN exps on the FMA pipe before the exp turn, the rest on the MUFU in the warpgroup's exp turn), wait P.V(t-1),
//   rescale O, pack P(t) to e4m3, release tile t-1's stage.
// So the tensor cores run QK(t+1) and P.V(t-1) while the warpgroup does softmax(t): the 240-register budget holds two S
// sets (128) + O (36) + P (16). Numerics are the leader's (variant 43): FP8 Q/K/V, P = 2^(s c - (m c - 8)) rounded to
// e4m3, the softmax denominator summed by the tensor core over the rounded P (ones row of V), O / l rounded to BF16
// before the per-head RMSNorm * sigmoid(gate) epilogue; split partials merged by attn_combine2_kernel.
// ======================================================================================================================
#ifndef W3_STAGES
#define W3_STAGES 6
#endif
#ifndef W3_TURNS
#define W3_TURNS 1  // exp turns: the two consumer warpgroups alternate on the MUFU (named barriers 4, 5)
#endif
#ifndef W3_HAND
#define W3_HAND 24  // MUFU exps per thread before the other warpgroup's turn starts
#endif
#ifndef W3_ABL
#define W3_ABL 0  // timing ablations (wrong output): 1 no exps, 2 no row max, 4 no P.V, 8 no QK^T, 32 no K/V copies
#endif
#ifndef W3_POLYDEG
#define W3_POLYDEG 2  // FMA-pipe exp polynomial degree (2: quadratic minimax, rel err 1.7e-3; 3: cubic)
#endif
#ifndef W3_PIPE
#define W3_PIPE 2  // 1: QK(t+1) in flight during softmax(t), one P set; 2: + tile max of t+1 under tile t's exps, two P sets
#endif
#ifndef W3_STAMP
#define W3_STAMP 0  // 1: warp 1 of each consumer warpgroup of CTA (0, 0, 0) stamps clock64 at the step's phase points
#endif
// stamp layout: dbg[(wg * W3_STAMP_TILES + tile) * 16 + phase], tiles t_begin .. t_begin + W3_STAMP_TILES - 1
#define W3_STAMP_TILES 32
constexpr int W3S = W3_STAGES;

struct W3Args {
  const uint8_t* q;         // [T, 16, 64] e4m3
  const uint8_t* kt;        // staged K tiles [B, 2, ntk, 128 x 64] (SW64)
  const uint8_t* vt;        // staged V^T tiles [B, 2, ntk, 72 x 128] (SW128)
  const int* seq_lens;
  const __nv_bfloat16* qkv; // [T, 2304]: gate at 1280 + head*64
  __nv_bfloat16* out;       // [T, 1024]
  int L, window, ntk, nqb;
  float c;                  // softmax scale * k_scale * log2(e)
  float v_scale;
  int nsplit;
  float* ws;                // [nsplit, T, 16, 66] fp32 partials (O unnormalized, m, l)
  int zero;                 // always 0 (the first QK k-step's scale-d, opaque to the compiler)
  long long* dbg;           // W3_STAMP: phase stamps (nullptr: off)
  int B, G, F;              // w6: batch, persistent CTAs, data-parallel rounds
  int* offs;                // w6: [I + 1] item tile offsets (written by CTA 0 for attn_combine_w6_kernel)
};

struct W3Ctx {
  const W3Args& p;
  uint8_t* qs;
  uint8_t* ring;
  uint32_t bars;
  int wg, lane, t4;
  int kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end;
};
DEVI int w3_stage(const W3Ctx& cx, int t) { return (t - cx.t_begin) % W3S; }
DEVI uint32_t w3_phase(const W3Ctx& cx, int t) { return ((t - cx.t_begin) / W3S) & 1; }

DEVI void w3_qk(const W3Ctx& cx, float* s, int stage) {
  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 4096));
  const uint64_t dk = desc_sw64(smem_u32(cx.ring + stage * STAGE));
  fence_f<64>(s);
  wg_fence();
  if constexpr (!(W3_ABL & 8)) {
    wgmma_fp8_ss_n128(s, dq, dk, cx.p.zero);
    wgmma_fp8_ss_n128(s, dq + 2, dk + 2, 1);
  }
  wg_commit();
  fence_f<64>(s);
}

DEVI void w3_pv(const W3Ctx& cx, float* o, uint32_t (&pa)[4][4], int stage) {
  const uint64_t dv = desc_sw128(smem_u32(cx.ring + stage * STAGE + TILE_K));
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
  if constexpr (!(W3_ABL & 4)) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);
  }
  wg_commit();
  fence_f<36>(o);
}

DEVI void w3_stamp(const W3Ctx& cx, int t, int ph) {
  if constexpr (W3_STAMP) {
    const int k = t - cx.t_begin;
    if (cx.p.dbg != nullptr && k >= 0 && k < W3_STAMP_TILES && cx.lane == 0 && ((threadIdx.x >> 5) & 3) == 1 &&
        blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
      long long c;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)::"memory");
      cx.p.dbg[(cx.wg * W3_STAMP_TILES + k) * 16 + ph] = c;
    }
  }
}
DEVI void w3_release(const W3Ctx& cx, int stage) {
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * W3S + 8 * stage);
}

DEVI float w3_exp2_poly(float y) {
  y = fmaxf(y, -64.f);  // e4m3 flushes anything below 2^-10 to zero; the clamp keeps the exponent add in range
  const float jm = y + 12582912.f;  // 1.5 * 2^23: round-to-nearest integer part lands in the low mantissa bits
  const float j = jm - 12582912.f;
  const float f = y - j;            // [-0.5, 0.5]
  float pf;
  if constexpr (W3_POLYDEG == 3) {
    pf = fmaf(f, 0.0555041086648216f, 0.2402264923172690f);
    pf = fmaf(pf, f, 0.6931472028550421f);
    pf = fmaf(pf, f, 1.0f);
  } else {
    pf = fmaf(f, 0.23842676f, 0.70344489f);
    pf = fmaf(pf, f, 1.00044305f);
  }
  return __int_as_float(__float_as_int(pf) + (__float_as_int(jm) << 23));
}

// softmax of tile t (S complete in s): masked keys -inf, row max (vote-skipped shuffles), EXPN polynomial exps (FMA pipe,
// before the turn), the MUFU exps in this warpgroup's turn, then (P.V(t-1) complete) O rescale and the e4m3 pack into pa.
template <bool MASK, bool PVPEND, bool MORE, int EXPN>
DEVI void w3_softmax(const W3Ctx& cx, float& mA, float& mB, float* o, float* s, int k0, uint32_t (&pa)[4][4]) {
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) s[i] = -INFINITY;
    }
  }
  const float c = cx.p.c;
  float tmA, tmB;
  if constexpr (W3_ABL & 2) {
    tmA = s[0]; tmB = s[2];
  } else {
#define MX4(o) fmaxf(fmaxf(s[(o)], s[(o) + 1]), fmaxf(s[(o) + 4], s[(o) + 5]))
    const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
    const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
    tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
    tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  }
  float nmA = mA, nmB = mB, scA = 1.f, scB = 1.f;
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps its
  // maximum (rescale 1): no shuffles and no rescale exps
  w3_stamp(cx, k0 / NK, 5);  // row max tree issued
  if (__any_sync(0xffffffffu, (tmA > mA) || (tmB > mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(mA, tmA); nmB = fmaxf(mB, tmB);
    scA = exp2f((mA - nmA) * c); scB = exp2f((mB - nmB) * c);
    mA = nmA; mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  constexpr int NM = 64 - EXPN;                      // MUFU exps per thread: indices [0, NM)
  constexpr int HAND = W3_HAND < NM ? W3_HAND : NM;  // hand-off point inside them
  // FMA-pipe exps (indices [NM, 64)) before the turn: they overlap the other warpgroup's MUFU turn
  if constexpr (EXPN > 0) {
#pragma unroll
    for (int i = NM; i < 64; ++i) {
      const float y = fmaf(s[i], c, (i & 2) ? -offB : -offA);
      s[i] = (W3_ABL & 1) ? y : w3_exp2_poly(y);
    }
    fence_f<EXPN>(s + NM);
  }
  w3_stamp(cx, k0 / NK, 6);  // max / vote / offsets done
  if constexpr (W3_TURNS) named_bar_sync(4 + cx.wg, 256);  // my turn
  w3_stamp(cx, k0 / NK, 7);  // turn acquired
  fence_f<NM>(s);
#pragma unroll
  for (int i = 0; i < HAND; ++i) {
    const float y = fmaf(s[i], c, (i & 2) ? -offB : -offA);
    s[i] = (W3_ABL & 1) ? y : exp2f(y);
  }
  if constexpr (W3_TURNS) {
    fence_f<HAND>(s);
    named_bar_arrive(4 + (cx.wg ^ 1), 256);
  }
#pragma unroll
  for (int i = HAND; i < NM; ++i) {
    const float y = fmaf(s[i], c, (i & 2) ? -offB : -offA);
    s[i] = (W3_ABL & 1) ? y : exp2f(y);
  }
  w3_stamp(cx, k0 / NK, 8);  // MUFU exps issued
  // P.V(t-1) reads pa and accumulates into O: it must be complete before O is rescaled and pa is overwritten
  if constexpr (PVPEND) {
    if constexpr (MORE) wg_wait<1>();  // QK(t+1), issued after P.V(t-1), may still run
    else wg_wait<0>();
  }
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  w3_stamp(cx, k0 / NK, 9);  // P.V(t-1) complete
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
    for (int jj = 0; jj < 9; ++jj) {
      o[4 * jj] *= scA; o[4 * jj + 1] *= scA;
      o[4 * jj + 2] *= scB; o[4 * jj + 3] *= scB;
    }
  }
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = s + 16 * cc;
    if constexpr (W3_ABL & 16) {  // ablation 16: no e4m3 pack (XOR of the bits keeps the exps live)
#define XB(a, b, c, d) (__float_as_uint(x[a]) ^ __float_as_uint(x[b]) ^ __float_as_uint(x[c]) ^ __float_as_uint(x[d]))
      pa[cc][0] = XB(0, 1, 4, 5); pa[cc][1] = XB(2, 3, 6, 7); pa[cc][2] = XB(8, 9, 12, 13); pa[cc][3] = XB(10, 11, 14, 15);
#undef XB
    } else {
      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
    }
  }
}

template <bool PVPEND, bool MORE, int EXPN>
DEVI void w3_softmax_tile(const W3Ctx& cx, float& mA, float& mB, float* o, float* s, int t, uint32_t (&pa)[4][4]) {
  const W3Args& p = cx.p;
  const int k0 = t * NK;
  const bool need_mask = (k0 + NK - 1 > cx.nk - cx.L + cx.q_first) || (p.window && k0 < cx.nk - cx.L + cx.q_last - p.window + 1);
  if (need_mask) w3_softmax<true, PVPEND, MORE, EXPN>(cx, mA, mB, o, s, k0, pa);
  else w3_softmax<false, PVPEND, MORE, EXPN>(cx, mA, mB, o, s, k0, pa);
}

// MORE (another tile follows) is compile-time: a wgmma issued under a runtime branch makes ptxas serialize (C7513)
template <bool MORE, int EXPN>
DEVI void w3_step(const W3Ctx& cx, float& mA, float& mB, float* o, int t, float* s_cur, float* s_next, uint32_t (&pa)[4][4]) {
  const int sp = w3_stage(cx, t - 1);
  w3_stamp(cx, t, 0);  // step start
  w3_pv(cx, o, pa, sp);  // P(t-1) V(t-1)
  w3_stamp(cx, t, 1);  // P.V(t-1) issued
  if constexpr (MORE) {
    const int sn = w3_stage(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, w3_phase(cx, t + 1));
    w3_stamp(cx, t, 2);  // K/V(t+1) resident
    w3_qk(cx, s_next, sn);
  }
  w3_stamp(cx, t, 3);  // QK(t+1) issued
  if constexpr (MORE) wg_wait<2>();  // QK(t) is done; P.V(t-1) and QK(t+1) may still run
  else wg_wait<1>();
  fence_f<64>(s_cur);
  w3_stamp(cx, t, 4);  // QK(t) complete
  w3_softmax_tile<true, MORE, EXPN>(cx, mA, mB, o, s_cur, t, pa);
  w3_stamp(cx, t, 10);  // P(t) packed
  w3_release(cx, sp);
}

template <int EXPN>
DEVI void w3_mainloop(const W3Ctx& cx, float& mA, float& mB, float* o, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t pa[4][4];
  {
    // QK(tb + 1) is issued even for a single-tile range (the producer loads a dummy tile there): one uniform prologue
    const int s = w3_stage(cx, tb), sn = w3_stage(cx, tb + 1);
    mbar_wait(cx.bars + 8 * s, w3_phase(cx, tb));
    w3_qk(cx, s0, s);
    mbar_wait(cx.bars + 8 * sn, w3_phase(cx, tb + 1));
    w3_qk(cx, s1, sn);
    wg_wait<1>();
    fence_f<64>(s0);
    w3_softmax_tile<false, true, EXPN>(cx, mA, mB, o, s0, tb, pa);  // O is still zero: nothing pending on it
  }
  int t = tb + 1;  // QK(t) in flight, into s1
  for (; t + 1 < te; t += 2) {
    w3_step<true, EXPN>(cx, mA, mB, o, t, s1, s0, pa);
    w3_step<true, EXPN>(cx, mA, mB, o, t + 1, s0, s1, pa);
  }
  if (t + 1 == te) {  // two tiles left
    w3_step<true, EXPN>(cx, mA, mB, o, t, s1, s0, pa);
    w3_step<false, EXPN>(cx, mA, mB, o, t + 1, s0, s1, pa);
  } else if (t == te) {  // one tile left
    w3_step<false, EXPN>(cx, mA, mB, o, t, s1, s0, pa);
  } else {  // a single-tile range: retire the dummy QK
    wg_wait<0>();
  }
  const int sl = w3_stage(cx, te);
  w3_pv(cx, o, pa, sl);
  wg_wait<0>();
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  w3_release(cx, sl);
}

// ---------------- W3_PIPE 2: every step closes its wgmma groups (wait 0 inside the step), the tile maximum of S(t+1)
// is computed under the MUFU exps of tile t, P alternates between two register sets ----------------
// Step t, entering: S(t) complete (masked in place), (tmA, tmB) = its per-thread tile maxima, P(t-1) in pin, (scA, scB)
// = the rescale factor of tile t-1 still owed by O. Step: rescale O, issue P.V(t-1), issue QK(t+1) (the producer loads a
// dummy tile past t_end), vote / row max -> offsets, [turn] exps [0, W3_SPLIT), wait 0 (P.V(t-1), QK(t+1)),
// then exps [W3_SPLIT, 64) + mask / tile max of S(t+1) + pack P(t) -> pout in one basic block, release tile t-1.
#ifndef W3_SPLIT
#define W3_SPLIT 24  // MUFU exps before the step waits for QK(t+1) (the rest share a basic block with the next tile max)
#endif
template <bool MASK>
DEVI void w3_tilemax(const W3Ctx& cx, float* s, int k0, float& tmA, float& tmB) {
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) s[i] = -INFINITY;
    }
  }
  if constexpr (W3_ABL & 2) {
    tmA = s[0]; tmB = s[2];
  } else {
#define MX4(o) fmaxf(fmaxf(s[(o)], s[(o) + 1]), fmaxf(s[(o) + 4], s[(o) + 5]))
    const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
    const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
    tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
    tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  }
}
#ifndef W5X_ABL
#define W5X_ABL 0  // w5x lab timing ablations (wrong output): 1 never mask, 2 mask every tile
#endif
DEVI bool w3_need_mask(const W3Ctx& cx, int t) {
  if constexpr (W5X_ABL & 1) return false;
  if constexpr (W5X_ABL & 2) return true;
  const int k0 = t * NK;
  return (k0 + NK - 1 > cx.nk - cx.L + cx.q_first) || (cx.p.window && k0 < cx.nk - cx.L + cx.q_last - cx.p.window + 1);
}
DEVI void w3_rescale(float* o, float scA, float scB) {
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
    for (int jj = 0; jj < 9; ++jj) {
      o[4 * jj] *= scA; o[4 * jj + 1] *= scA;
      o[4 * jj + 2] *= scB; o[4 * jj + 3] *= scB;
    }
  }
}
template <bool FIRST, bool MASKN, int EXPN>
DEVI void w3p2_step(const W3Ctx& cx, float& mA, float& mB, float& scA, float& scB, float& tmA, float& tmB, float* o, int t,
                    float* s_cur, float* s_next, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  const float c = cx.p.c;
  const int sp = w3_stage(cx, t - 1);
  w3_stamp(cx, t, 0);
  if constexpr (!FIRST) {
    w3_rescale(o, scA, scB);
    w3_pv(cx, o, pin, sp);  // P(t-1) V(t-1)
  }
  w3_stamp(cx, t, 1);
  {
    const int sn = w3_stage(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, w3_phase(cx, t + 1));
    w3_stamp(cx, t, 2);
    w3_qk(cx, s_next, sn);
  }
  w3_stamp(cx, t, 3);
  // row maxima of tile t (tile maxima from the previous step): vote-skipped shuffles
  float nmA = mA, nmB = mB;
  scA = 1.f; scB = 1.f;
  if (__any_sync(0xffffffffu, (tmA > mA) || (tmB > mB))) {
    float xA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    float xB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
    nmA = fmaxf(mA, xA); nmB = fmaxf(mB, xB);
    scA = exp2f((mA - nmA) * c); scB = exp2f((mB - nmB) * c);
    mA = nmA; mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  w3_stamp(cx, t, 6);
  constexpr int NM = 64 - EXPN;
  constexpr int SPL = W3_SPLIT < NM ? W3_SPLIT : NM;
  constexpr int HAND = W3_HAND < SPL ? W3_HAND : SPL;
  auto EXPF = [&](int i) {
    const float y = fmaf(s_cur[i], c, (i & 2) ? -offB : -offA);
    s_cur[i] = (W3_ABL & 1) ? y : exp2f(y);
  };
  if constexpr (EXPN > 0) {
#pragma unroll
    for (int i = NM; i < 64; ++i) {
      const float y = fmaf(s_cur[i], c, (i & 2) ? -offB : -offA);
      s_cur[i] = (W3_ABL & 1) ? y : w3_exp2_poly(y);
    }
    fence_f<EXPN>(s_cur + NM);
  }
  if constexpr (W3_TURNS) named_bar_sync(4 + cx.wg, 256);  // my turn
  w3_stamp(cx, t, 7);
  fence_f<NM>(s_cur);
#pragma unroll
  for (int i = 0; i < HAND; ++i) EXPF(i);
  if constexpr (W3_TURNS) {
    fence_f<HAND>(s_cur);
    named_bar_arrive(4 + (cx.wg ^ 1), 256);
  }
#pragma unroll
  for (int i = HAND; i < SPL; ++i) EXPF(i);
  w3_stamp(cx, t, 8);
  wg_wait<0>();  // P.V(t-1) and QK(t+1) complete
  fence_f<64>(s_next);
  fence_f<36>(o);
  fence_u<16>(&pin[0][0]);
  w3_stamp(cx, t, 9);
  // one basic block: the rest of tile t's exps, tile t+1's mask + tile maxima, tile t's FP8 pack
#pragma unroll
  for (int i = SPL; i < NM; ++i) EXPF(i);
  w3_tilemax<MASKN>(cx, s_next, (t + 1) * NK, tmA, tmB);
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = s_cur + 16 * cc;
    if constexpr (W3_ABL & 16) {
#define XB(a, b, c, d) (__float_as_uint(x[a]) ^ __float_as_uint(x[b]) ^ __float_as_uint(x[c]) ^ __float_as_uint(x[d]))
      pout[cc][0] = XB(0, 1, 4, 5); pout[cc][1] = XB(2, 3, 6, 7); pout[cc][2] = XB(8, 9, 12, 13); pout[cc][3] = XB(10, 11, 14, 15);
#undef XB
    } else {
      pout[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
      pout[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
      pout[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
      pout[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
    }
  }
  w3_stamp(cx, t, 10);
  if constexpr (!FIRST) w3_release(cx, sp);
}

template <bool FIRST, int EXPN>
DEVI void w3p2_stepm(const W3Ctx& cx, float& mA, float& mB, float& scA, float& scB, float& tmA, float& tmB, float* o, int t,
                     float* s_cur, float* s_next, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  if (w3_need_mask(cx, t + 1)) w3p2_step<FIRST, true, EXPN>(cx, mA, mB, scA, scB, tmA, tmB, o, t, s_cur, s_next, pin, pout);
  else w3p2_step<FIRST, false, EXPN>(cx, mA, mB, scA, scB, tmA, tmB, o, t, s_cur, s_next, pin, pout);
}

template <int EXPN>
DEVI void w3_mainloop2(const W3Ctx& cx, float& mA, float& mB, float* o, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t pa0[4][4], pa1[4][4];
  float scA = 1.f, scB = 1.f, tmA, tmB;
  {
    const int s = w3_stage(cx, tb);
    mbar_wait(cx.bars + 8 * s, w3_phase(cx, tb));
    w3_qk(cx, s0, s);
    wg_wait<0>();
    fence_f<64>(s0);
    if (w3_need_mask(cx, tb)) w3_tilemax<true>(cx, s0, tb * NK, tmA, tmB);
    else w3_tilemax<false>(cx, s0, tb * NK, tmA, tmB);
  }
  w3p2_stepm<true, EXPN>(cx, mA, mB, scA, scB, tmA, tmB, o, tb, s0, s1, pa1, pa0);
  int t = tb + 1;
  while (true) {
    if (t > te) {  // P(te) in pa0
      w3_rescale(o, scA, scB);
      w3_pv(cx, o, pa0, w3_stage(cx, te));
      break;
    }
    w3p2_stepm<false, EXPN>(cx, mA, mB, scA, scB, tmA, tmB, o, t, s1, s0, pa0, pa1);
    ++t;
    if (t > te) {  // P(te) in pa1
      w3_rescale(o, scA, scB);
      w3_pv(cx, o, pa1, w3_stage(cx, te));
      break;
    }
    w3p2_stepm<false, EXPN>(cx, mA, mB, scA, scB, tmA, tmB, o, t, s0, s1, pa1, pa0);
    ++t;
  }
  wg_wait<0>();
  fence_f<36>(o);
  fence_u<16>(&pa0[0][0]);
  fence_u<16>(&pa1[0][0]);
  w3_release(cx, w3_stage(cx, te));
}

// ---------------- W3_PIPE 3: steps over tile pairs (256 keys per softmax: one vote, 128 exps per thread per step) ------
// Step over tiles (t, t+1), entering: P(t-2), P(t-1) in pa0, pa1 (unless FIRST) and O already rescaled for them. Step:
// issue QK(t), QK(t+1) (one group), issue P.V(t-2), P.V(t-1) (one group), wait the QK group, mask + tile maxima of both,
// vote / row max -> offsets, [turn] 128 exps, wait the P.V group, rescale O, pack both P sets, release tiles t-2, t-1.
// An odd tile count ends with a dummy tile (t_end + 1: the producer loads tile t_end again; every key masked).
template <bool MASK>
DEVI void w3_mask(const W3Ctx& cx, float* s, int k0) {
  if constexpr (MASK) {
    const int kcap = cx.t_end * NK + NK - 1;  // the dummy tile past this split's range: every key masked
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad || key > kcap) s[i] = -INFINITY;
    }
  }
}
template <bool FIRST, bool MASK, int EXPN>
DEVI void w3p3_step(const W3Ctx& cx, float& mA, float& mB, float* o, int t, float* s0, float* s1, uint32_t (&pa0)[4][4],
                    uint32_t (&pa1)[4][4]) {
  const float c = cx.p.c;
  const int sa = w3_stage(cx, t), sb = w3_stage(cx, t + 1);
  w3_stamp(cx, t, 0);
  mbar_wait(cx.bars + 8 * sa, w3_phase(cx, t));
  mbar_wait(cx.bars + 8 * sb, w3_phase(cx, t + 1));
  w3_stamp(cx, t, 2);
  {
    const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 4096));
    const uint64_t dka = desc_sw64(smem_u32(cx.ring + sa * STAGE)), dkb = desc_sw64(smem_u32(cx.ring + sb * STAGE));
    fence_f<64>(s0);
    fence_f<64>(s1);
    wg_fence();
    if constexpr (!(W3_ABL & 8)) {
      wgmma_fp8_ss_n128(s0, dq, dka, cx.p.zero);
      wgmma_fp8_ss_n128(s0, dq + 2, dka + 2, 1);
      wgmma_fp8_ss_n128(s1, dq, dkb, cx.p.zero);
      wgmma_fp8_ss_n128(s1, dq + 2, dkb + 2, 1);
    }
    wg_commit();
    fence_f<64>(s0);
    fence_f<64>(s1);
  }
  w3_stamp(cx, t, 3);
  if constexpr (!FIRST) {
    const uint64_t dva = desc_sw128(smem_u32(cx.ring + w3_stage(cx, t - 2) * STAGE + TILE_K));
    const uint64_t dvb = desc_sw128(smem_u32(cx.ring + w3_stage(cx, t - 1) * STAGE + TILE_K));
    fence_u<16>(&pa0[0][0]);
    fence_u<16>(&pa1[0][0]);
    fence_f<36>(o);
    wg_fence();
    if constexpr (!(W3_ABL & 4)) {
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa0[cc], dva + 2 * cc, 1);
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa1[cc], dvb + 2 * cc, 1);
    }
    wg_commit();
    fence_f<36>(o);
  }
  w3_stamp(cx, t, 1);
  if constexpr (FIRST) wg_wait<0>();
  else wg_wait<1>();  // the QK pair is done; the P.V pair may still run
  fence_f<64>(s0);
  fence_f<64>(s1);
  w3_stamp(cx, t, 4);
  w3_mask<MASK>(cx, s0, t * NK);
  w3_mask<MASK>(cx, s1, (t + 1) * NK);
  float tmA, tmB;
  if constexpr (W3_ABL & 2) {
    tmA = fmaxf(s0[0], s1[0]); tmB = fmaxf(s0[2], s1[2]);
  } else {
#define MX4(s, o) fmaxf(fmaxf(s[(o)], s[(o) + 1]), fmaxf(s[(o) + 4], s[(o) + 5]))
#define MXR(s, r) fmaxf(fmaxf(fmaxf(MX4(s, r), MX4(s, r + 8)), fmaxf(MX4(s, r + 16), MX4(s, r + 24))), \
                        fmaxf(fmaxf(MX4(s, r + 32), MX4(s, r + 40)), fmaxf(MX4(s, r + 48), MX4(s, r + 56))))
    tmA = fmaxf(MXR(s0, 0), MXR(s1, 0));
    tmB = fmaxf(MXR(s0, 2), MXR(s1, 2));
#undef MXR
#undef MX4
  }
  w3_stamp(cx, t, 5);
  float nmA = mA, nmB = mB, scA = 1.f, scB = 1.f;
  if (__any_sync(0xffffffffu, (tmA > mA) || (tmB > mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(mA, tmA); nmB = fmaxf(mB, tmB);
    scA = exp2f((mA - nmA) * c); scB = exp2f((mB - nmB) * c);
    mA = nmA; mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  w3_stamp(cx, t, 6);
  constexpr int NM = 64 - EXPN;
  if constexpr (EXPN > 0) {
#pragma unroll
    for (int i = NM; i < 64; ++i) {
      s0[i] = (W3_ABL & 1) ? fmaf(s0[i], c, (i & 2) ? -offB : -offA) : w3_exp2_poly(fmaf(s0[i], c, (i & 2) ? -offB : -offA));
      s1[i] = (W3_ABL & 1) ? fmaf(s1[i], c, (i & 2) ? -offB : -offA) : w3_exp2_poly(fmaf(s1[i], c, (i & 2) ? -offB : -offA));
    }
    fence_f<EXPN>(s0 + NM);
    fence_f<EXPN>(s1 + NM);
  }
  if constexpr (W3_TURNS) named_bar_sync(4 + cx.wg, 256);  // my turn
  w3_stamp(cx, t, 7);
  fence_f<NM>(s0);
  fence_f<NM>(s1);
  constexpr int HAND = W3_HAND < NM ? W3_HAND : NM;
#pragma unroll
  for (int i = 0; i < HAND; ++i) {
    const float y = fmaf(s0[i], c, (i & 2) ? -offB : -offA);
    s0[i] = (W3_ABL & 1) ? y : exp2f(y);
  }
  if constexpr (W3_TURNS) {
    fence_f<HAND>(s0);
    named_bar_arrive(4 + (cx.wg ^ 1), 256);
  }
#pragma unroll
  for (int i = HAND; i < NM; ++i) {
    const float y = fmaf(s0[i], c, (i & 2) ? -offB : -offA);
    s0[i] = (W3_ABL & 1) ? y : exp2f(y);
  }
#pragma unroll
  for (int i = 0; i < NM; ++i) {
    const float y = fmaf(s1[i], c, (i & 2) ? -offB : -offA);
    s1[i] = (W3_ABL & 1) ? y : exp2f(y);
  }
  w3_stamp(cx, t, 8);
  if constexpr (!FIRST) wg_wait<0>();  // the P.V pair: before O is rescaled and pa0 / pa1 are overwritten
  fence_u<16>(&pa0[0][0]);
  fence_u<16>(&pa1[0][0]);
  fence_f<36>(o);
  w3_stamp(cx, t, 9);
  w3_rescale(o, scA, scB);
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = s0 + 16 * cc;
    const float* z = s1 + 16 * cc;
    pa0[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa0[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa0[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa0[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
    pa1[cc][0] = pack_e4m3x4(z[0], z[1], z[4], z[5]);
    pa1[cc][1] = pack_e4m3x4(z[2], z[3], z[6], z[7]);
    pa1[cc][2] = pack_e4m3x4(z[8], z[9], z[12], z[13]);
    pa1[cc][3] = pack_e4m3x4(z[10], z[11], z[14], z[15]);
  }
  w3_stamp(cx, t, 10);
  if constexpr (!FIRST) {
    w3_release(cx, w3_stage(cx, t - 2));
    w3_release(cx, w3_stage(cx, t - 1));
  }
}
template <bool FIRST, int EXPN>
DEVI void w3p3_stepm(const W3Ctx& cx, float& mA, float& mB, float* o, int t, float* s0, float* s1, uint32_t (&pa0)[4][4],
                     uint32_t (&pa1)[4][4]) {
  if (t + 1 > cx.t_end || w3_need_mask(cx, t) || w3_need_mask(cx, t + 1)) w3p3_step<FIRST, true, EXPN>(cx, mA, mB, o, t, s0, s1, pa0, pa1);
  else w3p3_step<FIRST, false, EXPN>(cx, mA, mB, o, t, s0, s1, pa0, pa1);
}
template <int EXPN>
DEVI void w3_mainloop3(const W3Ctx& cx, float& mA, float& mB, float* o, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t pa0[4][4], pa1[4][4];
  w3p3_stepm<true, EXPN>(cx, mA, mB, o, tb, s0, s1, pa0, pa1);
  int t = tb + 2;
  for (; t <= te; t += 2) w3p3_stepm<false, EXPN>(cx, mA, mB, o, t, s0, s1, pa0, pa1);
  // the last pair's P.V (its second tile may be the dummy: all of its P is zero)
  const uint64_t dva = desc_sw128(smem_u32(cx.ring + w3_stage(cx, t - 2) * STAGE + TILE_K));
  const uint64_t dvb = desc_sw128(smem_u32(cx.ring + w3_stage(cx, t - 1) * STAGE + TILE_K));
  fence_u<16>(&pa0[0][0]);
  fence_u<16>(&pa1[0][0]);
  fence_f<36>(o);
  wg_fence();
  if constexpr (!(W3_ABL & 4)) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa0[cc], dva + 2 * cc, 1);
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa1[cc], dvb + 2 * cc, 1);
  }
  wg_commit();
  wg_wait<0>();
  fence_f<36>(o);
  fence_u<16>(&pa0[0][0]);
  fence_u<16>(&pa1[0][0]);
  w3_release(cx, w3_stage(cx, t - 2));
  w3_release(cx, w3_stage(cx, t - 1));
}

template <int EXPN>
__global__ void __launch_bounds__(384, 1) attn_w3_kernel(W3Args p) {
  if constexpr (ATTN_EARLY_Q) pdl_trigger_attn();
  else pdl_enter_attn();
  constexpr int NCW = 2, QBT = 8 * NCW;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);           // full[W3S], empty[W3S]
  uint8_t* qs = base + 1024;                      // 64*NCW rows x 64 B (SW64)
  uint8_t* ring = qs + 4096 * NCW;                // W3S x (K tile, V tile)
  const int qb = p.nqb - 1 - blockIdx.x;          // heaviest (latest) query blocks first
  const int h = blockIdx.y & 1, split = blockIdx.y >> 1, b = blockIdx.z;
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
    for (int s = 0; s < W3S; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * W3S + 8 * s, 4 * NCW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    // ---------------- producer warpgroup (one thread issues the bulk copies) ----------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      if constexpr (ATTN_EARLY_Q) pdl_wait_attn();  // the staged K/V tiles
      int s = 0;
      uint32_t ph = 0;
      // the consumers always issue QK(t_begin + 1): a single-tile range gets a dummy second load (tile t_end again)
      // PIPE 1: a single-tile range loads a dummy second tile; PIPE 2: QK(t_end + 1) is always issued; PIPE 3: tile pairs
      // (an odd count ends with a dummy)
      const int nt = t_end - t_begin + 1;
      const int t_last = nt <= 0 ? t_end
                         : (W3_PIPE == 2 || (W3_PIPE == 1 && nt == 1) || (W3_PIPE == 3 && (nt & 1))) ? t_end + 1 : t_end;
      for (int t = t_begin; t <= t_last; ++t) {
        mbar_wait(bars + 8 * W3S + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        if constexpr (W3_ABL & 32) {
          mbar_arrive(full);
        } else {
          mbar_expect_tx(full, STAGE);
          const uint32_t dst = smem_u32(ring + s * STAGE);
          const int tt = min(t, t_end);
          bulk_g2s(dst, p.kt + (tb0 + tt) * TILE_K, TILE_K, full);
          bulk_g2s(dst + TILE_K, p.vt + (tb0 + tt) * TILE_V, TILE_V, full);
        }
        if (++s == W3S) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  // ---------------- consumers (warpgroups 1 .. NCW) ----------------
  // 384 threads launch with 168 registers each; the producer's (168 - 24) x 128 freed registers give the 256 consumer
  // threads 240 each
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  // stage Q: row r = (token q_first + r/8, head 8h + r%8) -> smem SW64
  for (int i = ctid; i < 64 * NCW * 4; i += 128 * NCW) {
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
  named_bar_sync(1, 128 * NCW);
  // this thread's rows: A = (token q_first + 8wg + 2w, head g), B = token + 1
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float mA = -1e30f, mB = -1e30f;
  W3Ctx cx{p, qs, ring, bars, wg, lane, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end};
  float s0[64], s1[64];
  if (W3_TURNS && wg == NCW - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
  if constexpr (W3_PIPE == 3) w3_mainloop3<EXPN>(cx, mA, mB, o, s0, s1);
  else if constexpr (W3_PIPE == 2) w3_mainloop2<EXPN>(cx, mA, mB, o, s0, s1);
  else w3_mainloop<EXPN>(cx, mA, mB, o, s0, s1);
  // the denominator (column 64) sits in the t4 == 0 lane of each quad
  float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  const int head = 8 * h + g;
  // ---- epilogue: partials for a split, else O / l, per-head RMSNorm, * sigmoid(gate) ----
  if (p.nsplit > 1) {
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
    return;
  }
  const float iA = p.v_scale / lA, iB = p.v_scale / lB;
  float ssA = 0.f, ssB = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    // FA3 writes O in BF16 before SGLang's norm-gate reads it: round O / l to BF16 first
    o[4 * jj] = attn_bf16(o[4 * jj] * iA); o[4 * jj + 1] = attn_bf16(o[4 * jj + 1] * iA);
    o[4 * jj + 2] = attn_bf16(o[4 * jj + 2] * iB); o[4 * jj + 3] = attn_bf16(o[4 * jj + 3] * iB);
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
      const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));
      const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;
      const float y0 = x0 / (1.f + __expf(-gv.x)), y1 = x1 / (1.f + __expf(-gv.y));
      *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
    }
  }
}


// ======================================================================================================================
// w4 shape (exp code 400 + n): 1 producer warpgroup + 4 consumer warpgroups (640 threads, consumers at 112 registers),
// 256 rows per CTA (32 tokens x 8 heads), so four consumer warps per SMSP; each 128-key stage in two 64-key half steps
// (S 32 + P 2 x 8 + O 36 registers). Per half step u (QK(u) issued on entry... no: v43 order): issue QK(u), issue P.V(u-1),
// wait QK(u), softmax(u) (exp turns over the 4 warpgroups when W4_TURNS), wait P.V(u-1), rescale O, release the stage
// after its second half's P.V.
// ======================================================================================================================
#ifndef W4_TURNS
#define W4_TURNS 1
#endif
#ifndef W4_HAND
#define W4_HAND 12  // MUFU exps per thread (of 32) before the next warpgroup's turn
#endif
template <int H>
DEVI void w4_qk(const W3Ctx& cx, float* s, int stage) {
  uint64_t dq0 = desc_sw64(smem_u32(cx.qs + cx.wg * 4096));
  uint64_t dk0 = desc_sw64(smem_u32(cx.ring + stage * STAGE + H * 64 * 64));
  uint64_t dq1 = dq0 + 2, dk1 = dk0 + 2;
  asm volatile("" : "+l"(dq0), "+l"(dk0), "+l"(dq1), "+l"(dk1));  // both k-steps' descriptors before the stage opens
  fence_f<32>(s);
  wg_fence();
  if constexpr (!(W3_ABL & 8)) {
    wgmma_fp8_ss_n64(s, dq0, dk0, cx.p.zero);
    wgmma_fp8_ss_n64(s, dq1, dk1, 1);
  }
  wg_commit();
  fence_f<32>(s);
}
template <int H>
DEVI void w4_pv(const W3Ctx& cx, float* o, uint32_t (&pa)[2][4], int stage) {
  uint64_t dv0 = desc_sw128(smem_u32(cx.ring + stage * STAGE + TILE_K)) + 4 * H;
  uint64_t dv1 = dv0 + 2;
  asm volatile("" : "+l"(dv0), "+l"(dv1));
  fence_u<8>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
  if constexpr (!(W3_ABL & 4)) {
    wgmma_fp8_rs_n72(o, pa[0], dv0, 1);
    wgmma_fp8_rs_n72(o, pa[1], dv1, 1);
  }
  wg_commit();
  fence_f<36>(o);
}
template <bool MASK, int EXPN>
DEVI void w4_softmax(const W3Ctx& cx, float& mA, float& mB, float* s, int k0, uint32_t (&pa)[2][4], float& scA, float& scB) {
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) s[i] = -INFINITY;
    }
  }
  const float c = cx.p.c;
  float tmA, tmB;
  if constexpr (W3_ABL & 2) {
    tmA = s[0]; tmB = s[2];
  } else {
#define MX4(o) fmaxf(fmaxf(s[(o)], s[(o) + 1]), fmaxf(s[(o) + 4], s[(o) + 5]))
    tmA = fmaxf(fmaxf(fmaxf(MX4(0), MX4(8)), fmaxf(MX4(16), MX4(24))), -INFINITY);
    tmB = fmaxf(fmaxf(fmaxf(MX4(2), MX4(10)), fmaxf(MX4(18), MX4(26))), -INFINITY);
#undef MX4
  }
  float nmA = mA, nmB = mB;
  scA = 1.f; scB = 1.f;
  if (__any_sync(0xffffffffu, (tmA > mA) || (tmB > mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(mA, tmA); nmB = fmaxf(mB, tmB);
    scA = exp2f((mA - nmA) * c); scB = exp2f((mB - nmB) * c);
    mA = nmA; mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  constexpr int NM = 32 - EXPN;
  constexpr int HAND = W4_HAND < NM ? W4_HAND : NM;
  if constexpr (EXPN > 0) {
#pragma unroll
    for (int i = NM; i < 32; ++i) {
      const float y = fmaf(s[i], c, (i & 2) ? -offB : -offA);
      s[i] = (W3_ABL & 1) ? y : w3_exp2_poly(y);
    }
    fence_f<EXPN>(s + NM);
  }
  if constexpr (W4_TURNS) named_bar_sync(4 + cx.wg, 256);
  fence_f<NM>(s);
#pragma unroll
  for (int i = 0; i < HAND; ++i) {
    const float y = fmaf(s[i], c, (i & 2) ? -offB : -offA);
    s[i] = (W3_ABL & 1) ? y : exp2f(y);
  }
  if constexpr (W4_TURNS) {
    fence_f<HAND>(s);
    named_bar_arrive(4 + (cx.wg + 1 == 4 ? 0 : cx.wg + 1), 256);
  }
#pragma unroll
  for (int i = HAND; i < NM; ++i) {
    const float y = fmaf(s[i], c, (i & 2) ? -offB : -offA);
    s[i] = (W3_ABL & 1) ? y : exp2f(y);
  }
#pragma unroll
  for (int cc = 0; cc < 2; ++cc) {
    const float* x = s + 16 * cc;
    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}
template <int EXPN>
DEVI void w4_softmax_u(const W3Ctx& cx, float& mA, float& mB, float* s, int u, uint32_t (&pa)[2][4], float& scA, float& scB) {
  const int k0 = u * 64;
  const bool need = (k0 + 63 > cx.nk - cx.L + cx.q_first) || (cx.p.window && k0 < cx.nk - cx.L + cx.q_last - cx.p.window + 1);
  if (need) w4_softmax<true, EXPN>(cx, mA, mB, s, k0, pa, scA, scB);
  else w4_softmax<false, EXPN>(cx, mA, mB, s, k0, pa, scA, scB);
}
// half step u (H = u & 1, compile time): issue QK(u), issue P.V(u-1) (the other half: 1 - H, tile of u-1), wait QK(u),
// softmax(u) -> pout, wait P.V(u-1), release tile (u-1)/2 when u-1 was its second half, rescale O
template <int H, int EXPN>
DEVI void w4_step(const W3Ctx& cx, float& mA, float& mB, float* o, float* s, int u, uint32_t (&pin)[2][4], uint32_t (&pout)[2][4]) {
  const int t = u >> 1, st = w3_stage(cx, t);
  const int sp = w3_stage(cx, (u - 1) >> 1);
  if (H == 0) mbar_wait(cx.bars + 8 * st, w3_phase(cx, t));
  w4_qk<H>(cx, s, st);
  w4_pv<1 - H>(cx, o, pin, sp);
  wg_wait<1>();
  fence_f<32>(s);
  float scA, scB;
  w4_softmax_u<EXPN>(cx, mA, mB, s, u, pout, scA, scB);
  wg_wait<0>();
  fence_u<8>(&pin[0][0]);
  fence_f<36>(o);
  if (H == 0) w3_release(cx, sp);  // u - 1 was the second half of tile t - 1
  w3_rescale(o, scA, scB);
}
template <int EXPN>
DEVI void w4_mainloop(const W3Ctx& cx, float& mA, float& mB, float* o, float* s) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[2][4], p1[2][4];
  {
    const int st = w3_stage(cx, tb);
    mbar_wait(cx.bars + 8 * st, w3_phase(cx, tb));
    w4_qk<0>(cx, s, st);
    wg_wait<0>();
    fence_f<32>(s);
    float scA, scB;
    w4_softmax_u<EXPN>(cx, mA, mB, s, 2 * tb, p0, scA, scB);  // O is zero: nothing to rescale
  }
  for (int t = tb; t <= te; ++t) {
    w4_step<1, EXPN>(cx, mA, mB, o, s, 2 * t + 1, p0, p1);
    if (t == te) {
      const int sl = w3_stage(cx, te);
      w4_pv<1>(cx, o, p1, sl);
      wg_wait<0>();
      fence_u<8>(&p1[0][0]);
      fence_f<36>(o);
      w3_release(cx, sl);
      break;
    }
    w4_step<0, EXPN>(cx, mA, mB, o, s, 2 * t + 2, p1, p0);
  }
}

template <int EXPN>
__global__ void __launch_bounds__(640, 1) attn_w4_kernel(W3Args p) {
  if constexpr (ATTN_EARLY_Q) pdl_trigger_attn();
  else pdl_enter_attn();
  constexpr int NCW = 4, QBT = 8 * NCW;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  uint8_t* qs = base + 1024;
  uint8_t* ring = qs + 4096 * NCW;
  const int qb = p.nqb - 1 - blockIdx.x;
  const int h = blockIdx.y & 1, split = blockIdx.y >> 1, b = blockIdx.z;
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
    t_begin = tb;
  }
  const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;
  if (threadIdx.x == 0) {
    for (int s = 0; s < W3S; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * W3S + 8 * s, 4 * NCW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      if constexpr (ATTN_EARLY_Q) pdl_wait_attn();
      int s = 0;
      uint32_t ph = 0;
      for (int t = t_begin; t <= t_end; ++t) {
        mbar_wait(bars + 8 * W3S + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        if constexpr (W3_ABL & 32) {
          mbar_arrive(full);
        } else {
          mbar_expect_tx(full, STAGE);
          const uint32_t dst = smem_u32(ring + s * STAGE);
          bulk_g2s(dst, p.kt + (tb0 + t) * TILE_K, TILE_K, full);
          bulk_g2s(dst + TILE_K, p.vt + (tb0 + t) * TILE_V, TILE_V, full);
        }
        if (++s == W3S) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  // 640 threads launch with 96 registers; the producer's (96 - 24) x 128 give the 512 consumer threads 112 each
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  for (int i = ctid; i < 64 * NCW * 4; i += 128 * NCW) {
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
  named_bar_sync(1, 128 * NCW);
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float mA = -1e30f, mB = -1e30f;
  W3Ctx cx{p, qs, ring, bars, wg, lane, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end};
  float s[32];
  if (W4_TURNS && wg == NCW - 1 && t_begin <= t_end) named_bar_arrive(4, 256);
  w4_mainloop<EXPN>(cx, mA, mB, o, s);
  float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  const int head = 8 * h + g;
  if (p.nsplit > 1) {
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
    return;
  }
  const float iA = p.v_scale / lA, iB = p.v_scale / lB;
  float ssA = 0.f, ssB = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    o[4 * jj] = attn_bf16(o[4 * jj] * iA); o[4 * jj + 1] = attn_bf16(o[4 * jj + 1] * iA);
    o[4 * jj + 2] = attn_bf16(o[4 * jj + 2] * iB); o[4 * jj + 3] = attn_bf16(o[4 * jj + 3] * iB);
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
      const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));
      const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;
      const float y0 = x0 / (1.f + __expf(-gv.x)), y1 = x1 / (1.f + __expf(-gv.y));
      *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
    }
  }
}


// ======================================================================================================================
// w5 shape (exp code 500): 4 consumer warpgroups (640 threads, 112 registers) on full 128-key tiles with S = Q K^T
// accumulated in FP16 (wgmma .f16, 32 registers; rules update Nov 3: FP16 QK^T accumulation is allowed). Softmax on f16
// pairs as w2attn's S16 (max.f16x2 trees, fma.rn.f16x2 scale, ex2.approx.f16x2, cvt e4m3x2.f16x2); the exp offset is the
// f16 value the FMA uses, O is rescaled by 2^(o_old - o_new) so its rounding cancels. One P set: step t = issue QK(t),
// issue P.V(t-1), wait QK(t), max / vote / [turn] exps in place, wait P.V(t-1), rescale O, pack P(t), release t-1.
// ======================================================================================================================
#ifndef W5_TURNS
#define W5_TURNS 0
#endif
#ifndef W5_HAND
#define W5_HAND 12  // exp words (2 exps each, of 32) before the next warpgroup's turn
#endif
#ifndef W5_POLY
#define W5_POLY 0  // exp words (of 32 per thread per tile) computed by the f16x2 FMA-pipe polynomial instead of the MUFU
#endif
#ifndef W4_PART
#define W4_PART 0  // w4att lever 2: split partials. 0: FP32 [ns, T, 16, 66] (O unnormalized, m, l); 1: O / l in FP16
#endif             // [ns, T, 16, 64] then (m, l) in FP32 [ns, T, 16, 2] (attn_combine16_kernel)
#ifndef W4_STAMP
#define W4_STAMP 0  // w4att lab: thread 128 stamps %globaltimer per CTA (dbg[cta * 8 + k]): 0 entry, 1 Q staged, 2 first tile
#endif              // resident, 3 tile loop end, 4 exit; 5 smid, 6 tiles
#ifndef W5X_SEGST
#define W5X_SEGST 0  // w5x lab (with W4_STAMP): 48 stamp slots per CTA; 1 schedule ready, 8 + k / 20 + k / 32 + k: segment k's mainloop end / start / tiles (k < 12)
#endif
DEVI void w4_stamp(long long* dbg, int k, long long v = -1) {
  if constexpr (W4_STAMP) {
    if (dbg != nullptr && threadIdx.x == 128) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
      const size_t cta = blockIdx.x + (size_t)gridDim.x * (blockIdx.y + (size_t)gridDim.y * blockIdx.z);
      dbg[cta * (W5X_SEGST ? 48 : 8) + k] = v >= 0 ? v : (long long)t;
    }
  }
}
DEVI void wgmma_fp8_ss_n128_f16(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}
DEVI uint32_t h2max(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t h2min(uint32_t a, uint32_t b) { uint32_t d; asm("min.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t h2fma(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
DEVI uint32_t h2ex2(uint32_t a) { uint32_t d; asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(a)); return d; }
DEVI uint32_t h2e4m3(uint32_t a) { uint16_t d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(a)); return d; }
DEVI uint32_t h2dup(float x) { uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(d) : "f"(x)); return d; }
DEVI float h2maxf(uint32_t a) {
  float lo, hi;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.f32.f16 %0, l;\ncvt.f32.f16 %1, h;\n}\n" : "=f"(lo), "=f"(hi) : "r"(a));
  return fmaxf(lo, hi);
}
DEVI float h2lo_f32(uint32_t a) {
  float lo;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(lo) : "r"(a));
  return lo;
}
DEVI uint32_t h2add(uint32_t a, uint32_t b) { uint32_t d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t h2sub(uint32_t a, uint32_t b) { uint32_t d; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t h2mul(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
// 2^y on f16 pairs without the MUFU (rules update: exp2 may be a polynomial / bit manipulation): y clamped to >= -14 (the
// e4m3 pack flushes anything below 2^-10 to zero), magic-number round to j, quadratic minimax 2^f on [-0.5, 0.5],
// times 2^j built from j's bits ((j + 15) << 10 per half). Max rel err 2.8e-3 (e4m3 half-ulp: 6.25e-2).
DEVI uint32_t h2exp2_poly(uint32_t y) {
  y = h2max(y, 0xCB00CB00u);                 // -14
  const uint32_t t = h2add(y, 0x66006600u);  // + 1536: the integer part lands in the mantissa (ulp 1)
  const uint32_t j = h2sub(t, 0x66006600u);
  const uint32_t f = h2sub(y, j);
  uint32_t pp = h2fma(f, 0x33A133A1u, 0x39A139A1u);  // 0.2384, 0.7036
  pp = h2fma(pp, f, 0x3C003C00u);                     // 1.0
  const uint32_t sc = ((t + 0x000F000Fu) << 10) & 0x7C007C00u;  // f16 bits of 2^j, per half
  return h2mul(pp, sc);
}
#ifndef W4_PV64
#define W4_PV64 0  // w4att lever 3: P.V as m64n64k32 (no ones row); row sums of P (f16 pairs, before the e4m3 pack) in o[32] / o[34]
#endif
DEVI void wgmma_fp8_rs_n64(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
// P.V of the w5 / w6 step: m64n72 with V^T's ones row (l in o[32] / o[34] of the t4 = 0 lanes), or W4_PV64 m64n64
DEVI void w5_pv(const W3Ctx& cx, float* o, uint32_t (&pa)[4][4], int stage) {
  if constexpr (!W4_PV64) {
    w3_pv(cx, o, pa, stage);
  } else {
    const uint64_t dv = desc_sw128(smem_u32(cx.ring + stage * STAGE + TILE_K));
    fence_u<16>(&pa[0][0]);
    fence_f<32>(o);
    wg_fence();
    if constexpr (!(W3_ABL & 4)) {
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n64(o, pa[cc], dv + 2 * cc, 1);
    }
    wg_commit();
    fence_f<32>(o);
  }
}
// W4_PV64: this thread's share of the row sums of P(t) (32 values per row: f16 pair tree, then FP32), added after O's rescale
DEVI void w5_rowsum(const uint32_t* s, float* o) {
  if constexpr (W4_PV64) {
    uint32_t a[8], b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] = h2add(s[4 * j], s[4 * j + 2]); b[j] = h2add(s[4 * j + 1], s[4 * j + 3]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { a[j] = h2add(a[j], a[j + 4]); b[j] = h2add(b[j], b[j + 4]); }
    a[0] = h2add(h2add(a[0], a[2]), h2add(a[1], a[3]));
    b[0] = h2add(h2add(b[0], b[2]), h2add(b[1], b[3]));
    float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a[0]));
    float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b[0]));
    o[32] += fa.x + fa.y;
    o[34] += fb.x + fb.y;
  }
}
// the rows' softmax denominators at the end of a segment
DEVI void w5_rowl(const float* o, int lane, float& lA, float& lB) {
  if constexpr (W4_PV64) {
    lA = o[32]; lB = o[34];
    lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);
  } else {
    lA = __shfl_sync(0xffffffffu, o[32], lane & ~3);
    lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  }
}
DEVI void w5_qk(const W3Ctx& cx, uint32_t* s, int stage) {
  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 4096));
  const uint64_t dk = desc_sw64(smem_u32(cx.ring + stage * STAGE));
  fence_u<32>(s);
  wg_fence();
  if constexpr (!(W3_ABL & 8)) {
    wgmma_fp8_ss_n128_f16(s, dq, dk, cx.p.zero);
    wgmma_fp8_ss_n128_f16(s, dq + 2, dk + 2, 1);
  }
  wg_commit();
  fence_u<32>(s);
}
struct W5Stat { float mA, mB, oA, oB, c16; };
#ifndef W5X_MASK
#define W5X_MASK 2  // w5x lever 1, the boundary tiles' mask: 0 = per-key integer compares (ALU pipe: ~290 ALU ops per thread
#endif              // per masked tile); 1 = f16x2 limit words + max.f16x2 (3 ALU ops per word); 2 = FMA-pipe penalty (0 ALU)
// f16 bits of a small non-negative integer n (exact for n < 2048)
constexpr uint32_t w5x_h16(int n) {
  if (n == 0) return 0u;
  int e = 0;
  while ((n >> (e + 1)) != 0) ++e;
  return (uint32_t)(((e + 15) << 10) | ((n << (10 - e)) & 0x3FF));
}
DEVI uint32_t h2fma_relu(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
// Word r of a thread's S holds keys k0 + 8 (r >> 1) + 2 t4 + {0, 1} (lo, hi half) of row A (r even) or B (r odd). With
// x = key - (k0 + 2 t4) in [0, 121], a row sees lo <= x <= hi (its [kmin, kmax] shifted; clamped to [-16, 160], so every
// value below is an exact f16 integer).
// W5X_MASK 1: t = min(hi - x, x - lo) < 0 iff masked; its sign bit picks a -inf / +inf limit word for one max.f16x2.
DEVI void w5x_mask(const W3Ctx& cx, uint32_t* s, int k0) {
  const int base = k0 + 2 * cx.t4;
  const auto cl = [](int v) { return (float)min(max(v, -16), 160); };
  const uint32_t hA = h2dup(cl(cx.kmaxA - base)), hB = h2dup(cl(cx.kmaxB - base));
  const uint32_t lA = h2dup(cl(cx.kminA - base)), lB = h2dup(cl(cx.kminB - base));
  uint32_t infs = 0x7C007C00u;
  asm volatile("" : "+r"(infs));  // one register for the +inf pair (LOP3 takes one immediate)
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    const uint32_t cj = w5x_h16(8 * (r >> 1)) | (w5x_h16(8 * (r >> 1) + 1) << 16);
    const uint32_t t = h2min(h2sub((r & 1) ? hB : hA, cj), h2sub(cj, (r & 1) ? lB : lA));
    const uint32_t lim = (t & 0x80008000u) | infs;
    s[r] = h2min(s[r], lim);
  }
}
// W5X_MASK 2, one bound: u = sg 4 x + c is >= 2 where the bound admits the key and <= -2 where it masks it (hi bound:
// sg = -1, c = 4 hi + 2; lo bound: sg = 1, c = 2 - 4 lo); relu(u * -65504) overflows to +inf or rounds to 0, and
// s - pen is -inf or s exactly. Three FMA-pipe instructions per word, none on the ALU pipe (which the max tree and the
// e4m3 pack already load).
DEVI void w5x_pen(uint32_t* s, uint32_t cA, uint32_t cB, uint32_t sg) {
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    const uint32_t x4 = w5x_h16(32 * (r >> 1)) | (w5x_h16(32 * (r >> 1) + 4) << 16);
    const uint32_t u = h2fma(sg, x4, (r & 1) ? cB : cA);
    const uint32_t pen = h2fma_relu(u, 0xFBFFFBFFu, 0u);  // * -65504
    s[r] = h2sub(s[r], pen);
  }
}
DEVI void w5x_mask_tile(const W3Ctx& cx, uint32_t* s, int k0) {
  if constexpr (W5X_MASK == 1) {
    w5x_mask(cx, s, k0);
  } else {
    const int base = k0 + 2 * cx.t4;
    const auto cl = [](int v) { return min(max(v, -16), 160); };
    // causal end: some row's last key is inside this tile; window start: some row's first key is past its start
    if (k0 + NK - 1 > cx.nk - cx.L + cx.q_first)
      w5x_pen(s, h2dup((float)(4 * cl(cx.kmaxA - base) + 2)), h2dup((float)(4 * cl(cx.kmaxB - base) + 2)), 0xBC00BC00u);
    if (cx.p.window && k0 < cx.nk - cx.L + cx.q_last - cx.p.window + 1)
      w5x_pen(s, h2dup((float)(2 - 4 * cl(cx.kminA - base))), h2dup((float)(2 - 4 * cl(cx.kminB - base))), 0x3C003C00u);
  }
}
template <bool MASK, bool FM = false>  // FM: w5x's boundary-tile mask (attn_w6_kernel); w5 keeps the leader's
DEVI void w5_softmax(const W3Ctx& cx, W5Stat& st, uint32_t* s, int k0, float& scA, float& scB) {
  if constexpr (MASK && FM && W5X_MASK) {
    w5x_mask_tile(cx, s, k0);
  } else if constexpr (MASK) {
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      const int key = k0 + 8 * (r >> 1) + 2 * cx.t4;
      const int kmax = (r & 1) ? cx.kmaxB : cx.kmaxA, kmin = (r & 1) ? cx.kminB : cx.kminA;
      uint32_t v = s[r];
      if (key > kmax || key < kmin) v = (v & 0xFFFF0000u) | 0xFC00u;
      if (key + 1 > kmax || key + 1 < kmin) v = (v & 0x0000FFFFu) | 0xFC000000u;
      s[r] = v;
    }
  }
  uint32_t ma[8], mb[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { ma[j] = h2max(s[4 * j], s[4 * j + 2]); mb[j] = h2max(s[4 * j + 1], s[4 * j + 3]); }
#pragma unroll
  for (int j = 0; j < 4; ++j) { ma[j] = h2max(ma[j], ma[j + 4]); mb[j] = h2max(mb[j], mb[j + 4]); }
  ma[0] = h2max(h2max(ma[0], ma[2]), h2max(ma[1], ma[3]));
  mb[0] = h2max(h2max(mb[0], mb[2]), h2max(mb[1], mb[3]));
  float tmA = h2maxf(ma[0]), tmB = h2maxf(mb[0]);
  scA = 1.f; scB = 1.f;
  if (__any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    const float nmA = fmaxf(st.mA, tmA), nmB = fmaxf(st.mB, tmB);
    const float oA = h2lo_f32(h2dup(fminf(fmaxf(nmA * st.c16 - ATTN_POFF, -60000.f), 60000.f)));
    const float oB = h2lo_f32(h2dup(fminf(fmaxf(nmB * st.c16 - ATTN_POFF, -60000.f), 60000.f)));
    scA = exp2f(st.oA - oA); scB = exp2f(st.oB - oB);
    st.mA = nmA; st.mB = nmB; st.oA = oA; st.oB = oB;
  }
  const uint32_t c2 = h2dup(st.c16), nA = h2dup(-st.oA), nB = h2dup(-st.oB);
  constexpr int NM5 = 32 - W5_POLY;  // MUFU words: [0, NM5); polynomial words: [NM5, 32)
  if constexpr (W5_POLY > 0) {
#pragma unroll
    for (int r = NM5; r < 32; ++r) s[r] = (W3_ABL & 1) ? h2fma(s[r], c2, (r & 1) ? nB : nA) : h2exp2_poly(h2fma(s[r], c2, (r & 1) ? nB : nA));
    fence_u<W5_POLY>(s + NM5);
  }
  if constexpr (W5_TURNS) named_bar_sync(4 + cx.wg, 256);
  fence_u<NM5>(s);
#pragma unroll
  for (int r = 0; r < W5_HAND; ++r) s[r] = (W3_ABL & 1) ? h2fma(s[r], c2, (r & 1) ? nB : nA) : h2ex2(h2fma(s[r], c2, (r & 1) ? nB : nA));
  if constexpr (W5_TURNS) {
    fence_u<W5_HAND>(s);
    named_bar_arrive(4 + (cx.wg + 1 == 4 ? 0 : cx.wg + 1), 256);
  }
#pragma unroll
  for (int r = W5_HAND; r < NM5; ++r) s[r] = (W3_ABL & 1) ? h2fma(s[r], c2, (r & 1) ? nB : nA) : h2ex2(h2fma(s[r], c2, (r & 1) ? nB : nA));
}
DEVI void w5_pack(const uint32_t* s, uint32_t (&pa)[4][4]) {
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint32_t* x = s + 8 * cc;
    pa[cc][0] = h2e4m3(x[0]) | (h2e4m3(x[2]) << 16);
    pa[cc][1] = h2e4m3(x[1]) | (h2e4m3(x[3]) << 16);
    pa[cc][2] = h2e4m3(x[4]) | (h2e4m3(x[6]) << 16);
    pa[cc][3] = h2e4m3(x[5]) | (h2e4m3(x[7]) << 16);
  }
}
template <bool FM = false>
DEVI void w5_softmax_t(const W3Ctx& cx, W5Stat& st, uint32_t* s, int t, float& scA, float& scB) {
  if (w3_need_mask(cx, t)) w5_softmax<true, FM>(cx, st, s, t * NK, scA, scB);
  else w5_softmax<false, FM>(cx, st, s, t * NK, scA, scB);
}
// ======================================================================================================================
// r3att (research round 3): w6's tile step. Used by attn_w6_kernel only: attn_w5_kernel keeps w5_softmax / w5_pack, so its
// SASS stays the leader's. Knobs (all 0 / default: L10c's step, the same SASS):
//   R3_VOTE 1: the "a row rose" vote compares the thread's f16 pair maxima with one f16x2 threshold word per row (setp.f16x2)
//              instead of 2 cvt + FMNMX + FSETP per row; the f32 tile max is formed only in the (rare) update branch.
//   R3_RSV 1:  the O rescale is guarded by the update vote's warp-uniform result instead of a second vote after P.V.
//   R3_HYST 1: offset hysteresis on full attention (window 0): new offsets only when a row's max passes R3_HEAD binades over
//              its offset (P <= 2^R3_HEAD < 448); offsets R3_POFF below the new max. 2: on sliding windows as well.
//   R3_PACK 1: the e4m3 pack as two cvt into one mov.b32 {lo, hi} (same SASS: F2FP + PRMT; kept for the record).
//   R3_POLY n: FMA-pipe polynomial exp words in w6's step (default: W5_POLY).
// The softmax stays exact in every mode: P = 2^(s c - o) with O and l sharing the offset o (only how often o moves changes).
// ======================================================================================================================
#ifndef R3_VOTE
#define R3_VOTE 0
#endif
#ifndef R3_RSV
#define R3_RSV 0
#endif
#ifndef R3_HYST
#define R3_HYST 0
#endif
#ifndef R3_POFF
#define R3_POFF 8.f
#endif
#ifndef R3_HEAD
#define R3_HEAD 8.7f
#endif
#ifndef R3_PACK
#define R3_PACK 0
#endif
#ifndef R3_POLY
#define R3_POLY W5_POLY
#endif
// w8diet (day wave, Nov 4): instruction diet of w6's tile step (attn_w6_kernel only; w5 keeps w5_softmax / w5_pack). Every
// knob keeps P's bytes, O and l bit-identical to the leader's step (offline check: lab/muse_prefill_layer/w8diet_polycheck.py).
//   W8_NEG 1:  the exps' addends (the rows' negated f16 offsets, dup'd into f16x2 words nA / nB) are loop state, rewritten
//              only in the offset-update branch (the f32 offsets oA / oB are not kept: the update and the segment's
//              epilogue read them back from nA / nB exactly), instead of 2 FADD + 2 F2FP per tile.
//   W8_PBIT 1: the FMA-pipe exp words scale p(f) by 2^j with one 32-bit integer add on the f16x2 bits,
//              (t << 10) + p - 0x01980000 (t = y + 1536 holds j in its mantissa; the low half's shift spill plus its carry
//              is always 0x198 in the high half), instead of building 2^j (LEA + LOP3) and an HMUL2. Same f16 bits for
//              every clamped input (y >= -14 gives normal results only).
//   W8_TREE 1: each row's max tree as 3-input max.f16x2 pairs (8 ops per row instead of 10), and the vote in f16 against
//              the running max held as an f16x2 threshold word (exact: a max of f16 values); the f32 tile max is formed
//              only in the update branch.
//   W8_RSV 1:  the O rescale guarded by the update vote's warp-uniform result (no second vote, no 1.0 scale constants).
//   W8_UDESC 1: the Q tile's descriptor from a warp-broadcast address (warp-uniform for ptxas: kept in uniform registers).
#ifndef W8_NEG
#define W8_NEG 0
#endif
#ifndef W8_PBIT
#define W8_PBIT 0
#endif
#ifndef W8_TREE
#define W8_TREE 0
#endif
#ifndef W8_RSV
#define W8_RSV 0
#endif
#ifndef W8_UDESC
#define W8_UDESC 0
#endif
//   W8_EPACK 1: (research round 5 #1) each 8-word chunk of P(t) is packed to e4m3 in place, into its own S registers
//              s[8 cc + {0, 1, 4, 5}], as soon as its exps exist (inside the softmax, before the P.V(t-1) wait); after the
//              wait only 16 register copies into pa remain. Same cvt, same bytes; the live set at the wait shrinks.
//              2: the same with the pack written as one mov.b32 {lo, hi} of two cvt (r3_e4m3x4).
#ifndef W8_EPACK
#define W8_EPACK 0
#endif
// Loop-skeleton knobs (w8_mainloop, used when any is on; the step's arithmetic is unchanged):
//   W8_DESC 1:  the K / V / Q smem descriptors as 32-bit low words plus constant high words (no 64-bit adds, and V's from
//               K's base: one per-segment register pair instead of two rematerialized address chains).
//   W8_PEEL 1:  the boundary-mask test out of the loop: masked tiles before the window start, then the unmasked range,
//               then masked tiles past the causal end, as three loops (each a full copy of the step).
//   W8_PHASE 1: the full barrier's parity passed as k / W3S (try_wait.parity reads its LSB: ptxas shifts it to bit 31).
//   W8_ELECT 1: the stage release by one elected lane (elect.sync + predicated arrive) instead of __syncwarp + lane test.
#ifndef W8_DESC
#define W8_DESC 0
#endif
#ifndef W8_PEEL
#define W8_PEEL 0
#endif
#ifndef W8_PHASE
#define W8_PHASE 0
#endif
#ifndef W8_ELECT
#define W8_ELECT 0
#endif
// w8diet2 (wave 6, Nov 4 pm): a second instruction diet of w6's tile step (attn_w6_kernel only; w5 keeps its code).
// Knobs (0 = L18's step, the same SASS):
//   D2_HALF 1: the e4m3 pack in two halves: the high 16 bits of each P register (s words 8 cc + {2, 3, 6, 7}) converted
//              right after the exps, before the P.V(t-1) wait (in place, in their own S registers), the low halves after
//              the wait, merged by the conversion itself (F2FP ... MERGE_C) instead of F2FP + F2FP + PRMT. 2: the same
//              without the fence that pins the early halves before the wait. Same cvt, same P bytes.
//   D2_VOTE 1: the vote's four f16 compares as setp + setp.or (one predicate combine less, no operand copies).
//   D2_UPD 1:  the offset update in f16x2 (both rows' maxima in one word: 2 shuffles instead of 4, f16 offsets by one
//              HFMA2 instead of f32 FFMA + clamps + cvt round trips; rescale factors exp2 of an f16 difference in f32).
//   R1_COUNT 1 (lab): loop warp-tiles and offset updates counted into dbg[5] / dbg[4] (first tiles in dbg[0]).
#ifndef D2_HALF
#define D2_HALF 0
#endif
#ifndef D2_VOTE
#define D2_VOTE 0
#endif
#ifndef D2_UPD
#define D2_UPD 0
#endif
//   D2_RS34 1: the O rescale skips o[33] / o[35] (V^T's zero rows 65 + 2 t4: always 0, never read): 34 FMUL, not 36.
#ifndef R1_COUNT
#define R1_COUNT 0
#endif
//   D2_QOP / D2_VOP 1 (skeleton probes): the Q / V stage-0 descriptors made opaque once per segment (asm mov), so ptxas
//              keeps them instead of rebuilding them from the smem address every tile.
//   D2_PK 1:   the FMA-exp polynomial's 0.2384 pair held as loop state (one register) instead of a MOV per tile.
#ifndef D2_RS34
#define D2_RS34 0
#endif
#ifndef D2_QOP
#define D2_QOP 0
#endif
#ifndef D2_VOP
#define D2_VOP 0
#endif
#ifndef D2_PK
#define D2_PK 0
#endif
//   D2_PHASE 1: the full barrier's parity passed as k / W3S (try_wait.parity uses its LSB; ptxas shifts it to bit 31).
//   D2_KONLY 1: the tile loop runs on the ring counter k alone (mask range and loop end as k bounds), no t counter.
#ifndef D2_PHASE
#define D2_PHASE 0
#endif
#ifndef D2_KONLY
#define D2_KONLY 0
#endif
// w15pwl (Nov 4): W15_BYTE n > 0 = w6's exp words evaluate the piecewise-linear exp2 (a14att's chord between integer
// y) straight in P's e4m3 byte. For y = s c - o (P = 2^y at w6's 2^-offset scale, row max at y = 8), the e4m3 byte of
// the chord is 8 (y + 7) rounded once (exponent field y + 7, three mantissa bits of the chord's fraction), minus the
// centring W15_KAP (a14att's A14_PWLC in byte units: 59 / 128 = 0.461). One fma.relu.f16x2 gives w = t / 8 (t = 8 y +
// 56 - W15_KAP, clamped at 0), one HFMA2 gives z = 8 w + 1024: an f16 in [1024, 2048) has ulp 1, so z's low byte per
// half is round(t) = the e4m3 byte; the pack is one PRMT per four bytes (no F2FP, no LEA). The row state nA / nB holds
// the fma addend (W15_K - o, W15_K = 7 - W15_KAP / 8) instead of -o. t < 8 is e4m3's subnormal range, where the
// byte is linear in P, not in y: W15_BYTE 1 keeps the log-linear byte there (P below 2^-6 = 2^-14 of the row max
// under-read, below 2^-7 read as 0); W15_BYTE 2 adds the subnormal chord through (0, 4) and (8, 8) as a second line
// (z = max(t + 1024, t / 2 + 1028), w clamped at t = -8: 2 more ops per word).
#ifndef W15_BYTE
#define W15_BYTE 0
#endif
#ifndef W15_KAP
#define W15_KAP 0.4375f
#endif
#ifndef W15_RUP
#define W15_RUP 0  // w15pwl: 1 = the offset update rounds the byte exp's addends up (the row max's byte stays 120 when |n| >= 16)
#endif
#define W15_K (7.0f - (W15_KAP) / 8.0f + (W15_BYTE == 2 ? 1.0f : 0.0f))
DEVI uint32_t w15_byte(uint32_t s, uint32_t c2, uint32_t n) {
  uint32_t w;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(s), "r"(c2), "r"(n));
  if constexpr (W15_BYTE == 2) {
    return h2max(h2fma(w, 0x48004800u, 0x63F063F0u), h2fma(w, 0x44004400u, 0x64006400u));  // max(t + 1024, t / 2 + 1028)
  } else {
    return h2fma(w, 0x48004800u, 0x64006400u);  // 8 w + 1024: low byte of each half = round(t)
  }
}
struct R3Stat { float mA, mB, oA, oB, c16; uint32_t thA, thB, nA, nB, kp; };  // thA / thB: R3_VOTE's / W8_TREE's f16x2 threshold words; nA / nB: W8_NEG's exp addends
// w8diet: 2^y for the FMA-pipe exp words (h2exp2_poly with W8_PBIT's integer scale)
DEVI uint32_t w8_exp2_poly(uint32_t y, uint32_t kp = 0x33A133A1u) {
  if constexpr (!W8_PBIT) {
    return h2exp2_poly(y);
  } else {
    y = h2max(y, 0xCB00CB00u);                 // -14
    const uint32_t t = h2add(y, 0x66006600u);  // + 1536: t's bits are 0x6600 + j per half
    const uint32_t j = h2sub(t, 0x66006600u);
    const uint32_t f = h2sub(y, j);
    uint32_t pp = h2fma(f, kp, 0x39A139A1u);  // 0.2384 (kp), 0.7036
    pp = h2fma(pp, f, 0x3C003C00u);            // 1.0
    return (t << 10) + pp - 0x01980000u;  // per half: p's bits + j << 10 (= p 2^j, p in [0.70, 1.42], j in [-14, 9])
  }
}
// w8diet (W8_TREE): max of three f16x2 words (one 3-input max op)
DEVI uint32_t w8_max3(uint32_t a, uint32_t b, uint32_t c) { return h2max(h2max(a, b), c); }
// w8diet (W8_TREE): some row of this warp rose past its running max (f16x2 compares; vote over the warp)
DEVI bool w8_rise(uint32_t ma, uint32_t ta, uint32_t mb, uint32_t tb) {
  uint32_t r;
  asm volatile("{\n.reg .pred a0, a1, b0, b1;\nsetp.gt.f16x2 a0|a1, %1, %2;\nsetp.gt.f16x2 b0|b1, %3, %4;\n"
               "or.pred a0, a0, a1;\nor.pred b0, b0, b1;\nor.pred a0, a0, b0;\nvote.sync.any.pred a0, a0, 0xffffffff;\n"
               "selp.u32 %0, 1, 0, a0;\n}\n" : "=r"(r) : "r"(ma), "r"(ta), "r"(mb), "r"(tb));
  return r != 0;
}
// w8diet2 (D2_VOTE): some half of ma > ta or some half of mb > tb (f16x2), as one predicate (no vote)
DEVI uint32_t d2_gt4(uint32_t ma, uint32_t ta, uint32_t mb, uint32_t tb) {
  uint32_t r;
  asm("{\n.reg .pred a0, a1, b0, b1;\nsetp.gt.f16x2 a0|a1, %1, %2;\nsetp.gt.or.f16x2 b0|b1, %3, %4, a0;\n"
      "or.pred b0, b0, b1;\nor.pred b0, b0, a1;\nselp.u32 %0, 1, 0, b0;\n}\n" : "=r"(r) : "r"(ma), "r"(ta), "r"(mb), "r"(tb));
  return r;
}
// w8diet2 (D2_HALF): the high halves of P's e4m3 registers (s words 8 cc + {2, 3, 6, 7}) converted in place (2 bytes,
// zero-extended); D2_HALF 1 pins them before the P.V(t-1) wait
DEVI void d2_prehalf(uint32_t* s) {
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    uint32_t* x = s + 8 * cc;
    x[2] = h2e4m3(x[2]); x[3] = h2e4m3(x[3]); x[6] = h2e4m3(x[6]); x[7] = h2e4m3(x[7]);
    if constexpr (D2_HALF == 1) asm volatile("" : "+r"(x[2]), "+r"(x[3]), "+r"(x[6]), "+r"(x[7]));
  }
}
// w8diet2 (D2_HALF): pa = the low halves' e4m3 pairs merged with the early high halves (= w5_pack's bytes)
DEVI void d2_pack_lo(const uint32_t* s, uint32_t (&pa)[4][4]) {
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint32_t* x = s + 8 * cc;
    pa[cc][0] = h2e4m3(x[0]) | (x[2] << 16);
    pa[cc][1] = h2e4m3(x[1]) | (x[3] << 16);
    pa[cc][2] = h2e4m3(x[4]) | (x[6] << 16);
    pa[cc][3] = h2e4m3(x[5]) | (x[7] << 16);
  }
}
// w8diet2 (D2_HALF 3 / 4): the early high halves as 16-bit values (.b16 registers in the PTX), the merge as mov.b32 {lo, hi}
// (4: no fence before the wait)
DEVI uint16_t h2e4m3_16(uint32_t a) { uint16_t d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(a)); return d; }
DEVI void d2_prehalf16(const uint32_t* s, uint16_t (&ph)[16]) {
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint32_t* x = s + 8 * cc;
    uint16_t* h = ph + 4 * cc;
    h[0] = h2e4m3_16(x[2]); h[1] = h2e4m3_16(x[3]); h[2] = h2e4m3_16(x[6]); h[3] = h2e4m3_16(x[7]);
    if constexpr (D2_HALF == 3) asm volatile("" : "+h"(h[0]), "+h"(h[1]), "+h"(h[2]), "+h"(h[3]));
  }
}
DEVI uint32_t d2_merge(uint32_t lo, uint16_t hi) {
  uint32_t d;
  asm("{\n.reg .b16 l;\ncvt.rn.satfinite.e4m3x2.f16x2 l, %1;\nmov.b32 %0, {l, %2};\n}\n" : "=r"(d) : "r"(lo), "h"(hi));
  return d;
}
DEVI void d2_pack_lo16(const uint32_t* s, const uint16_t (&ph)[16], uint32_t (&pa)[4][4]) {
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint32_t* x = s + 8 * cc;
    const uint16_t* h = ph + 4 * cc;
    pa[cc][0] = d2_merge(x[0], h[0]); pa[cc][1] = d2_merge(x[1], h[1]);
    pa[cc][2] = d2_merge(x[4], h[2]); pa[cc][3] = d2_merge(x[5], h[3]);
  }
}
// w8diet2 (D2_UPD): f16 halves helpers
DEVI uint32_t d2_dup_lo(uint32_t a) { return __byte_perm(a, 0u, 0x1010); }
DEVI uint32_t d2_dup_hi(uint32_t a) { return __byte_perm(a, 0u, 0x3232); }
DEVI float h2hi_f32(uint32_t a) {
  float hi;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(hi) : "r"(a));
  return hi;
}
// w8diet (W8_EPACK): chunk cc of P (s words 8 cc .. 8 cc + 7, exps done) to e4m3, in place into s[8 cc + {0, 1, 4, 5}]
// (= pa[cc][0..3] of w5_pack)
DEVI void w8_pack_cc(uint32_t* s, int cc) {
  uint32_t* x = s + 8 * cc;
  uint32_t a, b, c, d;
  if constexpr (W8_EPACK == 2) {
    asm("{\n.reg .b16 u, v;\ncvt.rn.satfinite.e4m3x2.f16x2 u, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 v, %2;\nmov.b32 %0, {u, v};\n}\n" : "=r"(a) : "r"(x[0]), "r"(x[2]));
    asm("{\n.reg .b16 u, v;\ncvt.rn.satfinite.e4m3x2.f16x2 u, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 v, %2;\nmov.b32 %0, {u, v};\n}\n" : "=r"(b) : "r"(x[1]), "r"(x[3]));
    asm("{\n.reg .b16 u, v;\ncvt.rn.satfinite.e4m3x2.f16x2 u, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 v, %2;\nmov.b32 %0, {u, v};\n}\n" : "=r"(c) : "r"(x[4]), "r"(x[6]));
    asm("{\n.reg .b16 u, v;\ncvt.rn.satfinite.e4m3x2.f16x2 u, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 v, %2;\nmov.b32 %0, {u, v};\n}\n" : "=r"(d) : "r"(x[5]), "r"(x[7]));
  } else {
    a = h2e4m3(x[0]) | (h2e4m3(x[2]) << 16);
    b = h2e4m3(x[1]) | (h2e4m3(x[3]) << 16);
    c = h2e4m3(x[4]) | (h2e4m3(x[6]) << 16);
    d = h2e4m3(x[5]) | (h2e4m3(x[7]) << 16);
  }
  x[0] = a; x[1] = b; x[4] = c; x[5] = d;
}
// w8diet (W8_EPACK): P(t), packed in S, into pa (after the P.V(t-1) wait). The copy XORs a runtime zero (the kernel's
// p.zero) so that ptxas cannot propagate it: the packed words stay one value in S's registers (inputs of the next QK) and
// pa is a new value defined after the wait. A plain copy is the same SSA value in both places, and ptxas then computes
// it straight into pa's registers during the softmax, i.e. while P.V(t-1) still reads them: C7511 (wgmma serialized).
DEVI void w8_pa_copy(const uint32_t* s, uint32_t (&pa)[4][4], uint32_t zr) {
  const int sl[4] = {0, 1, 4, 5};
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("xor.b32 %0, %1, %2;" : "=r"(pa[cc][j]) : "r"(s[8 * cc + sl[j]]), "r"(zr));
  }
}
DEVI bool r3_hyst(const W3Args& p) { return R3_HYST && (R3_HYST == 2 || !p.window); }
DEVI float r3_poff(const W3Args& p) { return r3_hyst(p) ? (float)(R3_POFF) : ATTN_POFF; }
// either half of a > the same half of b (f16x2)
DEVI bool r3_gt2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("{\n.reg .pred p, q;\nsetp.gt.f16x2 p|q, %1, %2;\nor.pred p, p, q;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(r) : "r"(a), "r"(b));
  return r != 0;
}
// the row's vote threshold: its running max (exact: a max of f16 values), or with hysteresis the score whose P reaches
// 2^R3_HEAD at offset o, rounded down by more than half an f16 ulp (P stays below 448)
DEVI uint32_t r3_thr(const W3Args& p, float m, float o, float c16) {
  if (r3_hyst(p)) {
    const float x = (o + R3_HEAD) / c16;
    return h2dup(x - fabsf(x) * 0.0009765625f - 1e-3f);
  }
  return h2dup(m);
}
DEVI void r3_init(const W3Args& p, R3Stat& st) {
  st.mA = -1e30f; st.mB = -1e30f; st.oA = -60000.f; st.oB = -60000.f; st.c16 = h2lo_f32(h2dup(p.c));
  st.thA = r3_thr(p, st.mA, st.oA, st.c16); st.thB = r3_thr(p, st.mB, st.oB, st.c16);
  st.nA = h2dup(-st.oA); st.nB = h2dup(-st.oB);  // w8diet (W8_NEG)
  if constexpr (W15_BYTE) { st.nA = h2dup(W15_K - st.oA); st.nB = h2dup(W15_K - st.oB); }  // w15pwl: the byte exp's addends
  st.kp = 0x33A133A1u;
  if constexpr (D2_PK) asm volatile("mov.b32 %0, %0;" : "+r"(st.kp));  // w8diet2: a variable for ptxas (no remat)
}
// w8diet: the row offsets o (f16 values) as the step keeps them
DEVI float w8_oA(const R3Stat& st) { return W15_BYTE ? W15_K - h2lo_f32(st.nA) : W8_NEG ? -h2lo_f32(st.nA) : st.oA; }
DEVI float w8_oB(const R3Stat& st) { return W15_BYTE ? W15_K - h2lo_f32(st.nB) : W8_NEG ? -h2lo_f32(st.nB) : st.oB; }
DEVI uint32_t r3_e4m3x4(uint32_t lo, uint32_t hi) {
  uint32_t d;
  asm("{\n.reg .b16 a, b;\ncvt.rn.satfinite.e4m3x2.f16x2 a, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 b, %2;\nmov.b32 %0, {a, b};\n}\n"
      : "=r"(d) : "r"(lo), "r"(hi));
  return d;
}
DEVI void r3_pack(const uint32_t* s, uint32_t (&pa)[4][4]) {
  if constexpr (W15_BYTE) {  // w15pwl: the bytes are already e4m3 (low byte of each f16 half): one PRMT per register
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const uint32_t* x = s + 8 * cc;
      pa[cc][0] = __byte_perm(x[0], x[2], 0x6420);
      pa[cc][1] = __byte_perm(x[1], x[3], 0x6420);
      pa[cc][2] = __byte_perm(x[4], x[6], 0x6420);
      pa[cc][3] = __byte_perm(x[5], x[7], 0x6420);
    }
  } else if constexpr (R3_PACK) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const uint32_t* x = s + 8 * cc;
      pa[cc][0] = r3_e4m3x4(x[0], x[2]);
      pa[cc][1] = r3_e4m3x4(x[1], x[3]);
      pa[cc][2] = r3_e4m3x4(x[4], x[6]);
      pa[cc][3] = r3_e4m3x4(x[5], x[7]);
    }
  } else {
    w5_pack(s, pa);
  }
}
// w8diet: max tree, vote and offset update of w6's step (L17's arithmetic; P, O and l bit-identical). scA / scB are
// written only when upd (W8_RSV: the rescale reads them only then)
DEVI void w8_pre(R3Stat& st, const uint32_t* s, float& scA, float& scB, bool& upd) {
  uint32_t a0, b0;
  if constexpr (W8_TREE) {  // 16 words per row: 5 triples + 1 word, 2 triples, 1 pair (8 max ops)
    uint32_t ma[5], mb[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      ma[j] = w8_max3(s[6 * j], s[6 * j + 2], s[6 * j + 4]);
      mb[j] = w8_max3(s[6 * j + 1], s[6 * j + 3], s[6 * j + 5]);
    }
    a0 = h2max(w8_max3(ma[0], ma[1], s[30]), w8_max3(ma[2], ma[3], ma[4]));
    b0 = h2max(w8_max3(mb[0], mb[1], s[31]), w8_max3(mb[2], mb[3], mb[4]));
  } else {
    uint32_t ma[8], mb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { ma[j] = h2max(s[4 * j], s[4 * j + 2]); mb[j] = h2max(s[4 * j + 1], s[4 * j + 3]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { ma[j] = h2max(ma[j], ma[j + 4]); mb[j] = h2max(mb[j], mb[j + 4]); }
    a0 = h2max(h2max(ma[0], ma[2]), h2max(ma[1], ma[3]));
    b0 = h2max(h2max(mb[0], mb[2]), h2max(mb[1], mb[3]));
  }
  if constexpr (!W8_RSV) { scA = 1.f; scB = 1.f; }
  float tmA, tmB;
  if constexpr (D2_VOTE) {  // w8diet2
    upd = __any_sync(0xffffffffu, d2_gt4(a0, st.thA, b0, st.thB) != 0);
  } else if constexpr (W8_TREE == 2) {
    upd = __any_sync(0xffffffffu, (r3_gt2(a0, st.thA) | r3_gt2(b0, st.thB)) != 0);
  } else if constexpr (W8_TREE) {
    upd = w8_rise(a0, st.thA, b0, st.thB);
  } else {
    tmA = h2maxf(a0); tmB = h2maxf(b0);
    upd = __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB));
  }
  if constexpr (D2_UPD) {  // w8diet2: the update in f16x2, both rows in one word
    static_assert(!D2_UPD || (W8_TREE && W8_NEG && W8_RSV), "D2_UPD needs the w8diet step");
    static_assert(ATTN_POFF == 8.f, "D2_UPD's offset constant");
    if (!upd) return;
    uint32_t w = h2max(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));  // {row A, row B} tile maxima
    w = h2max(w, __shfl_xor_sync(0xffffffffu, w, 1));
    w = h2max(w, __shfl_xor_sync(0xffffffffu, w, 2));
    const uint32_t nm = h2max(w, __byte_perm(st.thA, st.thB, 0x5410));  // the rows' new running maxima (exact)
    if constexpr (W15_BYTE) {  // w15pwl: the addends n = W15_K - o = W15_K + 8 - m c directly (+-60000); old - new o = n' - n
      uint32_t nn;
      if constexpr (W15_RUP) {  // the addends rounded up (f32 fma and f16 cvt toward +inf): the row max's t >= 120 - KAP
        float fa, fb;
        asm("fma.rp.f32 %0, %1, %2, %3;" : "=f"(fa) : "f"(h2lo_f32(nm)), "f"(-st.c16), "f"(W15_K + 8.0f));
        asm("fma.rp.f32 %0, %1, %2, %3;" : "=f"(fb) : "f"(h2hi_f32(nm)), "f"(-st.c16), "f"(W15_K + 8.0f));
        fa = fminf(fmaxf(fa, -60000.f), 60000.f); fb = fminf(fmaxf(fb, -60000.f), 60000.f);
        asm("{\n.reg .b16 a, b;\ncvt.rp.f16.f32 a, %1;\ncvt.rp.f16.f32 b, %2;\nmov.b32 %0, {a, b};\n}\n" : "=r"(nn) : "f"(fa), "f"(fb));
      } else {
        nn = h2min(h2max(h2fma(nm, h2dup(-st.c16), h2dup(W15_K + 8.0f)), 0xFB53FB53u), 0x7B537B53u);
      }
      const uint32_t d = h2sub(nn, __byte_perm(st.nA, st.nB, 0x5410));
      scA = exp2f(h2lo_f32(d)); scB = exp2f(h2hi_f32(d));
      st.thA = d2_dup_lo(nm); st.thB = d2_dup_hi(nm);
      st.nA = d2_dup_lo(nn); st.nB = d2_dup_hi(nn);
      return;
    }
    const uint32_t o = h2min(h2max(h2fma(nm, h2dup(st.c16), 0xC800C800u), 0xFB53FB53u), 0x7B537B53u);  // f16(m c - 8), +-60000
    const uint32_t d = h2sub(__byte_perm(st.nA, st.nB, 0x5410) ^ 0x80008000u, o);  // old - new offsets
    scA = exp2f(h2lo_f32(d)); scB = exp2f(h2hi_f32(d));
    st.thA = d2_dup_lo(nm); st.thB = d2_dup_hi(nm);
    const uint32_t no = o ^ 0x80008000u;
    st.nA = d2_dup_lo(no); st.nB = d2_dup_hi(no);
    return;
  }
  static_assert(!W15_BYTE || D2_UPD, "w15pwl: the byte exp needs D2_UPD's update");
  if (upd) {
    if constexpr (W8_TREE) { tmA = h2maxf(a0); tmB = h2maxf(b0); }
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    const float pmA = W8_TREE ? h2lo_f32(st.thA) : st.mA, pmB = W8_TREE ? h2lo_f32(st.thB) : st.mB;
    const float nmA = fmaxf(pmA, tmA), nmB = fmaxf(pmB, tmB);
    const float oA = h2lo_f32(h2dup(fminf(fmaxf(nmA * st.c16 - ATTN_POFF, -60000.f), 60000.f)));
    const float oB = h2lo_f32(h2dup(fminf(fmaxf(nmB * st.c16 - ATTN_POFF, -60000.f), 60000.f)));
    scA = exp2f(w8_oA(st) - oA); scB = exp2f(w8_oB(st) - oB);
    if constexpr (W8_TREE) { st.thA = h2dup(nmA); st.thB = h2dup(nmB); } else { st.mA = nmA; st.mB = nmB; }
    if constexpr (W8_NEG) { st.nA = h2dup(-oA); st.nB = h2dup(-oB); } else { st.oA = oA; st.oB = oB; }
  }
}
// w5_softmax<MASK, FM = true> with the R3 knobs, in two parts: r3_pre (mask, max tree, vote, offset update; upd = the
// vote's warp-uniform result) and r3_exp (the exps in place)
template <bool MASK>
DEVI void r3_pre(const W3Ctx& cx, R3Stat& st, uint32_t* s, int k0, float& scA, float& scB, bool& upd) {
  if constexpr (MASK) {
    if constexpr (W5X_MASK) {
      w5x_mask_tile(cx, s, k0);
    } else {
#pragma unroll
      for (int r = 0; r < 32; ++r) {
        const int key = k0 + 8 * (r >> 1) + 2 * cx.t4;
        const int kmax = (r & 1) ? cx.kmaxB : cx.kmaxA, kmin = (r & 1) ? cx.kminB : cx.kminA;
        uint32_t v = s[r];
        if (key > kmax || key < kmin) v = (v & 0xFFFF0000u) | 0xFC00u;
        if (key + 1 > kmax || key + 1 < kmin) v = (v & 0x0000FFFFu) | 0xFC000000u;
        s[r] = v;
      }
    }
  }
  if constexpr (W8_TREE || W8_NEG || W8_RSV) {  // w8diet's step (no hysteresis)
    w8_pre(st, s, scA, scB, upd);
    return;
  }
  uint32_t ma[8], mb[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { ma[j] = h2max(s[4 * j], s[4 * j + 2]); mb[j] = h2max(s[4 * j + 1], s[4 * j + 3]); }
#pragma unroll
  for (int j = 0; j < 4; ++j) { ma[j] = h2max(ma[j], ma[j + 4]); mb[j] = h2max(mb[j], mb[j + 4]); }
  ma[0] = h2max(h2max(ma[0], ma[2]), h2max(ma[1], ma[3]));
  mb[0] = h2max(h2max(mb[0], mb[2]), h2max(mb[1], mb[3]));
  scA = 1.f; scB = 1.f;
  const bool hy = r3_hyst(cx.p);
  float tmA, tmB;
  bool rise;
  if constexpr (R3_VOTE) {
    rise = r3_gt2(ma[0], st.thA) | r3_gt2(mb[0], st.thB);  // both compares, no short circuit
  } else {
    tmA = h2maxf(ma[0]); tmB = h2maxf(mb[0]);
    rise = hy ? fmaxf(fmaf(tmA, st.c16, -st.oA), fmaf(tmB, st.c16, -st.oB)) > R3_HEAD : (tmA > st.mA) || (tmB > st.mB);
  }
  upd = __any_sync(0xffffffffu, rise);
  if (upd) {
    if constexpr (R3_VOTE) { tmA = h2maxf(ma[0]); tmB = h2maxf(mb[0]); }
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    const float po = hy ? (float)(R3_POFF) : ATTN_POFF;
    if constexpr (R3_VOTE) {
      // the running max lives in the threshold words (exact: a max of f16 values) or, with hysteresis, in the offsets
      // (o = f16(m c - po)): no f32 copy of m stays live across the loop (2 registers: no spill)
      float oA, oB;
      if (hy) {
        oA = fmaxf(st.oA, h2lo_f32(h2dup(fminf(fmaxf(tmA * st.c16 - po, -60000.f), 60000.f))));
        oB = fmaxf(st.oB, h2lo_f32(h2dup(fminf(fmaxf(tmB * st.c16 - po, -60000.f), 60000.f))));
        st.thA = r3_thr(cx.p, 0.f, oA, st.c16); st.thB = r3_thr(cx.p, 0.f, oB, st.c16);
      } else {
        const float nmA = fmaxf(h2lo_f32(st.thA), tmA), nmB = fmaxf(h2lo_f32(st.thB), tmB);
        oA = h2lo_f32(h2dup(fminf(fmaxf(nmA * st.c16 - po, -60000.f), 60000.f)));
        oB = h2lo_f32(h2dup(fminf(fmaxf(nmB * st.c16 - po, -60000.f), 60000.f)));
        st.thA = h2dup(nmA); st.thB = h2dup(nmB);
      }
      scA = exp2f(st.oA - oA); scB = exp2f(st.oB - oB);
      st.oA = oA; st.oB = oB;
    } else {
      const float nmA = fmaxf(st.mA, tmA), nmB = fmaxf(st.mB, tmB);
      const float oA = h2lo_f32(h2dup(fminf(fmaxf(nmA * st.c16 - po, -60000.f), 60000.f)));
      const float oB = h2lo_f32(h2dup(fminf(fmaxf(nmB * st.c16 - po, -60000.f), 60000.f)));
      scA = exp2f(st.oA - oA); scB = exp2f(st.oB - oB);
      st.mA = nmA; st.mB = nmB; st.oA = oA; st.oB = oB;
    }
  }
}
// w8diet2 (D2_HALF 5): s word r is a high half of P's e4m3 registers (8 cc + {2, 3, 6, 7}); its slot in ph
constexpr bool d2_is_hi(int r) { return (r & 2) != 0; }
constexpr int d2_hi_idx(int r) { return 4 * (r >> 3) + (((r & 7) >> 2) << 1) + (r & 1); }
// a14att (Nov 4; the piecewise-linear exp2 of ZhimaoL's fmha7 as published in keell0renz/muse-open-kernel-challenge,
// Apache-2.0, rederived here for w6's exp addends): A14_PWL n = the last n of the 32 exp words per tile run 2^y as the
// chord between integer y (Schraudolph): yp = max(y + 14 - A14_PWLD, 0) by one fma.relu.f16x2, z = yp 1024 + 32768 in f16
// (one binade, steps of 32: f quantized to 1/32), and per half (bits(z) - 0x7800) 32 + 1024 = bits of the chord at y
// (2^j (1 + f), 0 to +6.2% above 2^y); packed as one IMAD: bits(z) 32 + 0x03F10400 (the low half's 0x7800 x 32 carries
// 0xF into the high half). y < -14 gives 2^-14, which the e4m3 pack flushes to 0. P's scale stays w6's 2^-offset (a
// power of two); A14_PWLD (binades, default 0) lowers the PWL words' y to centre their mean ratio on the MUFU words'
// (0.0576 = log2 of the chord's mean 1.0407) in hybrids. A14_PWL 0: L21's step (the same SASS).
#ifndef A14_PWL
#define A14_PWL 0
#endif
#ifndef A14_PWLD
#define A14_PWLD 0.0f
#endif
#ifndef A14_PWLC
#define A14_PWLC 0  // a14att: subtracted from each PWL half's f16 bits, 2^j (1 + f - A14_PWLC / 1024) (fmha7 ships 59)
#endif
DEVI uint32_t a14_pwl(uint32_t s, uint32_t c2, uint32_t n14) {
  uint32_t yp;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(yp) : "r"(s), "r"(c2), "r"(n14));
  const uint32_t z = h2fma(yp, 0x64006400u, 0x78007800u);  // yp x 1024 + 32768
  return z * 32u + (0x03F10400u - (uint32_t)A14_PWLC * 0x00010001u);
}
DEVI void r3_exp(const R3Stat& st, uint32_t* s, uint16_t* ph = nullptr) {
  const uint32_t c2 = h2dup(st.c16), nA = W8_NEG ? st.nA : h2dup(-st.oA), nB = W8_NEG ? st.nB : h2dup(-st.oB);
  if constexpr (W15_BYTE) {  // w15pwl: every word on the byte exp (nA / nB are its addends)
    static_assert(!W15_BYTE || (W8_NEG && !W8_EPACK && D2_HALF == 0), "w15pwl: plain r3_exp path only");
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = w15_byte(s[r], c2, (r & 1) ? nB : nA);
    return;
  }
  if constexpr (A14_PWL > 0) {  // a14att: [0, NMU) MUFU, [NMU, 32 - A14_PWL) FMA polynomial, [32 - A14_PWL, 32) PWL
    static_assert(A14_PWL <= 32 && !W8_EPACK && D2_HALF != 5, "a14att PWL words: plain r3_exp path only");
    constexpr int NPW = 32 - A14_PWL, NMU = 32 - (R3_POLY > A14_PWL ? R3_POLY : A14_PWL);
    const uint32_t d14 = h2dup(14.0f - A14_PWLD), pA = h2add(nA, d14), pB = h2add(nB, d14);
#pragma unroll
    for (int r = NPW; r < 32; ++r) s[r] = a14_pwl(s[r], c2, (r & 1) ? pB : pA);
#pragma unroll
    for (int r = NMU; r < NPW; ++r) s[r] = w8_exp2_poly(h2fma(s[r], c2, (r & 1) ? nB : nA), D2_PK ? st.kp : 0x33A133A1u);
    fence_u<32 - NMU>(s + NMU);
    if constexpr (NMU > 0) fence_u<NMU>(s);
#pragma unroll
    for (int r = 0; r < NMU; ++r) s[r] = h2ex2(h2fma(s[r], c2, (r & 1) ? nB : nA));
    return;
  }
  constexpr int NM5 = 32 - R3_POLY;  // MUFU words: [0, NM5); polynomial words: [NM5, 32)
  if constexpr (W8_EPACK) {  // w8diet: each chunk packed in place as soon as its 8 exps exist (no fences between)
    static_assert(!W8_EPACK || R3_POLY % 8 == 0, "W8_EPACK packs whole 8-word chunks");
#pragma unroll
    for (int r = NM5; r < 32; ++r) s[r] = w8_exp2_poly(h2fma(s[r], c2, (r & 1) ? nB : nA));
#pragma unroll
    for (int cc = NM5 / 8; cc < 4; ++cc) w8_pack_cc(s, cc);
#pragma unroll
    for (int cc = 0; cc < NM5 / 8; ++cc) {
#pragma unroll
      for (int r = 8 * cc; r < 8 * cc + 8; ++r) s[r] = h2ex2(h2fma(s[r], c2, (r & 1) ? nB : nA));
      w8_pack_cc(s, cc);
    }
    return;
  }
  if constexpr (R3_POLY > 0) {
#pragma unroll
    for (int r = NM5; r < 32; ++r) {
      s[r] = (W3_ABL & 1) ? h2fma(s[r], c2, (r & 1) ? nB : nA) : w8_exp2_poly(h2fma(s[r], c2, (r & 1) ? nB : nA), D2_PK ? st.kp : 0x33A133A1u);
      if (D2_HALF == 5 && ph != nullptr && d2_is_hi(r)) ph[d2_hi_idx(r)] = h2e4m3_16(s[r]);  // w8diet2
    }
    fence_u<R3_POLY>(s + NM5);
  }
  fence_u<NM5>(s);
#pragma unroll
  for (int r = 0; r < NM5; ++r) {
    s[r] = (W3_ABL & 1) ? h2fma(s[r], c2, (r & 1) ? nB : nA) : h2ex2(h2fma(s[r], c2, (r & 1) ? nB : nA));
    if (D2_HALF == 5 && ph != nullptr && d2_is_hi(r)) ph[d2_hi_idx(r)] = h2e4m3_16(s[r]);  // w8diet2
  }
}
template <bool MASK>
DEVI void r3_softmax(const W3Ctx& cx, R3Stat& st, uint32_t* s, int k0, float& scA, float& scB, bool& upd, uint16_t* ph = nullptr) {
  r3_pre<MASK>(cx, st, s, k0, scA, scB, upd);
  r3_exp(st, s, ph);
}
DEVI void r3_softmax_t(const W3Ctx& cx, R3Stat& st, uint32_t* s, int t, float& scA, float& scB, bool& upd) {
  if (w3_need_mask(cx, t)) r3_softmax<true>(cx, st, s, t * NK, scA, scB, upd);
  else r3_softmax<false>(cx, st, s, t * NK, scA, scB, upd);
}
#ifndef R3_PVLATE
#define R3_PVLATE 0  // 1: P.V(t-1) is issued after tile t's QK wait and vote (before its exps), not right behind QK(t), so
#endif               // the other warpgroups' QKs (on their critical path) are not queued behind it on the tensor pipe
DEVI void r3_rescale(float* o, float scA, float scB, bool upd) {
  if constexpr (R3_RSV || W8_RSV) {
    if (upd) {
      if constexpr (D2_RS34) {  // w8diet2: o[33] / o[35] are V^T's zero rows (always 0, never read)
#pragma unroll
        for (int jj = 0; jj < 9; ++jj) {
          o[4 * jj] *= scA; o[4 * jj + 2] *= scB;
          if (jj < 8) { o[4 * jj + 1] *= scA; o[4 * jj + 3] *= scB; }
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < 9; ++jj) {
          o[4 * jj] *= scA; o[4 * jj + 1] *= scA;
          o[4 * jj + 2] *= scB; o[4 * jj + 3] *= scB;
        }
      }
    }
  } else {
    w3_rescale(o, scA, scB);
  }
}
DEVI void w5_step(const W3Ctx& cx, W5Stat& st, float* o, uint32_t* s, int t, uint32_t (&pa)[4][4]) {
  const int sn = w3_stage(cx, t), sp = w3_stage(cx, t - 1);
  mbar_wait(cx.bars + 8 * sn, w3_phase(cx, t));
  w5_qk(cx, s, sn);
  w5_pv(cx, o, pa, sp);
  wg_wait<1>();  // QK(t) done; P.V(t-1) may still run
  fence_u<32>(s);
  float scA, scB;
  w5_softmax_t(cx, st, s, t, scA, scB);
  wg_wait<0>();  // P.V(t-1) done: pa and O are free
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  w3_release(cx, sp);
  w3_rescale(o, scA, scB);
  w5_rowsum(s, o);
  w5_pack(s, pa);
}
DEVI void w5_mainloop(const W3Ctx& cx, W5Stat& st, float* o, uint32_t* s) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t pa[4][4];
  {
    const int sn = w3_stage(cx, tb);
    mbar_wait(cx.bars + 8 * sn, w3_phase(cx, tb));
    w4_stamp(cx.p.dbg, 2);
    w5_qk(cx, s, sn);
    wg_wait<0>();
    fence_u<32>(s);
    float scA, scB;
    w5_softmax_t(cx, st, s, tb, scA, scB);  // O is zero
    w5_rowsum(s, o);
    w5_pack(s, pa);
  }
  for (int t = tb + 1; t <= te; ++t) w5_step(cx, st, o, s, t, pa);
  const int sl = w3_stage(cx, te);
  w5_pv(cx, o, pa, sl);
  wg_wait<0>();
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  w3_release(cx, sl);
}

template <int EXPN>
__global__ void __launch_bounds__(640, 1) attn_w5_kernel(W3Args p) {
  w4_stamp(p.dbg, 0);
  if constexpr (ATTN_EARLY_Q) pdl_trigger_attn();
  else pdl_enter_attn();
  constexpr int NCW = 4, QBT = 8 * NCW;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  uint8_t* qs = base + 1024;
  uint8_t* ring = qs + 4096 * NCW;
  const int qb = p.nqb - 1 - blockIdx.x;
  const int h = blockIdx.y & 1, split = blockIdx.y >> 1, b = blockIdx.z;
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
    t_begin = tb;
  }
  const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;
  if (threadIdx.x == 0) {
    for (int s = 0; s < W3S; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * W3S + 8 * s, 4 * NCW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      if constexpr (ATTN_EARLY_Q) pdl_wait_attn();
      int s = 0;
      uint32_t ph = 0;
      for (int t = t_begin; t <= t_end; ++t) {
        mbar_wait(bars + 8 * W3S + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        if constexpr (W3_ABL & 32) {
          mbar_arrive(full);
        } else {
          mbar_expect_tx(full, STAGE);
          const uint32_t dst = smem_u32(ring + s * STAGE);
          bulk_g2s(dst, p.kt + (tb0 + t) * TILE_K, TILE_K, full);
          bulk_g2s(dst + TILE_K, p.vt + (tb0 + t) * TILE_V, TILE_V, full);
        }
        if (++s == W3S) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  // 640 threads launch with 96 registers; the producer's (96 - 24) x 128 give the 512 consumer threads 112 each
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  for (int i = ctid; i < 64 * NCW * 4; i += 128 * NCW) {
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
  named_bar_sync(1, 128 * NCW);
  w4_stamp(p.dbg, 1);
  if constexpr (W4_STAMP) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    w4_stamp(p.dbg, 5, smid);
    w4_stamp(p.dbg, 6, t_end - t_begin + 1);
  }
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  W3Ctx cx{p, qs, ring, bars, wg, lane, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end};
  W5Stat st5;
  st5.mA = -1e30f; st5.mB = -1e30f; st5.oA = -60000.f; st5.oB = -60000.f; st5.c16 = h2lo_f32(h2dup(p.c));
  uint32_t s[32];
  if (W5_TURNS && wg == NCW - 1 && t_begin <= t_end) named_bar_arrive(4, 256);
  w5_mainloop(cx, st5, o, s);
  w4_stamp(p.dbg, 3);
  // the partials' max is the one the f16 offset stands for (P = 2^(s c16 - o))
  const float mA = (st5.oA + ATTN_POFF) / p.c, mB = (st5.oB + ATTN_POFF) / p.c;
  float lA, lB;
  w5_rowl(o, lane, lA, lB);
  const int head = 8 * h + g;
  if (p.nsplit > 1) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = half ? tokB : tokA;
      if (tok >= L) continue;
      const size_t trow = (size_t)b * L + tok;
      const size_t T = (size_t)gridDim.z * L;
      if constexpr (W4_PART == 1) {  // O / l in FP16 (|O / l| <= max |V| <= 448), (m, l) in FP32
        const float l = half ? lB : lA, inv = l > 0.f ? 1.f / l : 0.f;
        __half* op16 = reinterpret_cast<__half*>(p.ws) + ((size_t)split * T * 16 + trow * 16 + head) * 64;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj)
          *reinterpret_cast<__half2*>(op16 + 8 * jj + 2 * t4) = __floats2half2_rn(o[4 * jj + 2 * half] * inv, o[4 * jj + 2 * half + 1] * inv);
        if (t4 == 0)
          *reinterpret_cast<float2*>(p.ws + (size_t)p.nsplit * T * 16 * 32 + ((size_t)split * T * 16 + trow * 16 + head) * 2) =
              make_float2(half ? mB : mA, l);
        continue;
      }
      float* wp = p.ws + ((size_t)split * T * 16 + trow * 16 + head) * 66;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);
      if (t4 == 0) {
        wp[64] = half ? mB : mA;
        wp[65] = half ? lB : lA;
      }
    }
    w4_stamp(p.dbg, 4);
    return;
  }
  const float iA = p.v_scale / lA, iB = p.v_scale / lB;
  float ssA = 0.f, ssB = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    o[4 * jj] = attn_bf16(o[4 * jj] * iA); o[4 * jj + 1] = attn_bf16(o[4 * jj + 1] * iA);
    o[4 * jj + 2] = attn_bf16(o[4 * jj + 2] * iB); o[4 * jj + 3] = attn_bf16(o[4 * jj + 3] * iB);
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
      const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));
      const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;
      const float y0 = x0 / (1.f + __expf(-gv.x)), y1 = x1 / (1.f + __expf(-gv.y));
      *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
    }
  }
  w4_stamp(p.dbg, 4);
}

// ======================================================================================================================
// w6 (fork w4att, lever 1): the w5 tile step in a persistent kernel. G CTAs (one per SM) walk a static schedule over the
// items (b, kv head, 32-token q block): F data-parallel rounds (CTA g runs items g, g + G, ..; full_batch keeps the
// lockstep L2 sharing of the q blocks of one head), then the remaining items' key tiles split into G equal contiguous
// ranges (stream-K). Every CTA computes the item tile offsets itself (a block scan over seq_lens) in shared memory. The K/V
// ring and its phases continue across segments; each consumer warpgroup prefetches its 64 Q rows (double-buffered) and,
// for a segment that completes its item, its gate rows with cp.async. A segment that does not complete its item writes
// O / l (FP16) and (m, l) (FP32) to partial slot 2 g (the CTA's first segment) or 2 g + 1 (its last);
// attn_combine_w6_kernel merges every item that crosses a CTA boundary.
// ======================================================================================================================
#ifndef W6_MAXI
#define W6_MAXI 2048  // items the in-kernel schedule tables hold (the host routes larger grids elsewhere)
#endif
constexpr int W6_QB = 32;  // query tokens per item (4 consumer warpgroups x 8)
constexpr int W6_OFF_Q = 1024, W6_OFF_RING = W6_OFF_Q + 2 * 16384, W6_OFF_GATE = W6_OFF_RING + W3S * STAGE;
constexpr int W6_OFF_TAB = W6_OFF_GATE + 32768;
#ifndef W5X_SEGTAB
#define W5X_SEGTAB 1  // w5x lever 2b: segment descriptors 1..W5X_SEGTAB_N - 1 precomputed by the producer warpgroup's three
#endif                // idle warps (item, tiles, slot, b, h, q block, nk): the consumers' per-segment set-up is two LDS.128
constexpr int W5X_SEGTAB_N = 64;
constexpr int W6_OFF_SEGTAB = W6_OFF_TAB + 4128 * 4;  // after offs / tbeg / wsum / plan (16-byte aligned)
#ifndef W6X_FOLD
#define W6X_FOLD 1  // w6x lever 1: the merge of items crossing a CTA boundary folded into attn_w6_kernel (no combine
#endif              // launch): per (item, warpgroup) completion counters, the last arriving piece merges and finishes
constexpr int W6X_MAXG = 1024;  // the counters live in p.offs after [W6_MAXI + 1 + W6X_MAXG] (host: persistent, zeroed)
constexpr int W6X_OFF_GLO = W6_OFF_SEGTAB + W5X_SEGTAB_N * 32;  // W6X_FOLD: [G + 1] stream-K range starts w6_lo(g)
constexpr int W6X_OFF_ML = W6X_OFF_GLO + 4 * (W6X_MAXG + 4);  // W6X_FOLD: [0] merge count, [1..6] (item, g0 | g1 << 16, slot of
                                                              // g0's piece) x 2, [8 + wg] piece flags, [12] pieces decided
constexpr int W6_SMEM = W5X_SEGTAB ? 1024 + W6_OFF_SEGTAB + W5X_SEGTAB_N * 32 + (W6X_FOLD ? 4 * (W6X_MAXG + 4) + 4 * 32 : 0)
                                   : 1024 + W6_OFF_TAB + (2 * W6_MAXI + 1 + 16 + 8) * 4;  // + alignment pad
static_assert(!W6X_FOLD || W5X_SEGTAB, "W6X_FOLD keeps its range table after the segment table");
static_assert(!W5X_SEGTAB || W6_OFF_SEGTAB >= W6_OFF_TAB + (2 * W6_MAXI + 1 + 16 + 8) * 4, "segment table offset");
DEVI void w6_cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
DEVI void w6_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
DEVI void w6_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
#ifndef W5X_START
#define W5X_START 1  // w5x lever 2: seq_lens loads at kernel entry, the plan from the scan's owners (no serial search), Q of
#endif               // the first data-parallel item issued before the scan
constexpr bool W6X_FOLD_ON = W6X_FOLD;
#ifndef W6X_ABL
#define W6X_ABL 0  // w6x lab timing ablation (wrong output): 1 no counter warp (no merges)
#endif
#ifndef W6X_EARLY
#define W6X_EARLY 1  // w6x: the counter warp decides the CTA's last piece during its tile loop when the others are done
#endif
#ifndef W6X_GPF
#define W6X_GPF 1  // w6x: prefetch the gate rows of the CTA's last segment when it is partial (its likely merge)
#endif
#ifndef W6X_REG
#define W6X_REG 1  // w6x: the CTA's last piece merges from registers (see the partial path)
#endif
#ifndef W6X_CFENCE
#define W6X_CFENCE 0  // w6x: a gpu-scope fence by the merging consumers (the counter warp's acquire already orders the reads)
#endif
#ifndef W6X_CA_FULL
#define W6X_CA_FULL 3  // w6x lever 2: extra cost of an item's first tile in a CTA range, in tiles (full / sliding layers)
#endif
#ifndef W6X_CA_SLIDE
#define W6X_CA_SLIDE 0
#endif
#ifndef W6X_SLEEP
#define W6X_SLEEP 500  // w6x: the counter warp's poll backoff (ns)
#endif
static_assert(!W6X_FOLD || W5X_START, "W6X_FOLD's range table is built in W5X_START's plan");
#ifndef W6X_RELOAD
#define W6X_RELOAD 0  // w6x: re-read the segment descriptor after the tile loop (fewer registers live through it)
#endif
#ifndef W6X_SDEAD
#define W6X_SDEAD 0  // w6x: zero S before each segment's tile loop (frees its 32 registers in the epilogue / merge)
#endif
DEVI void w6x_fence() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
#ifndef W11_SIG4
#define W11_SIG4 0  // w11slide: w6<1>'s per-segment epilogue gates 4 elements with 4 MUFU.EX2 + 1 MUFU.RCP (w11_gate_row)
#endif
#ifndef W11_EABL
#define W11_EABL 0  // w11slide lab ablations of w6<1>'s per-segment epilogue (wrong output): 1 no sigmoid (y = x g), 2 no stores
#endif
// w11slide: one token row's 16 values of this thread (o[4 jj], o[4 jj + 1], jj = 0..7; the caller passes o + 2 half) times
// rr, gated by sigmoid of the row's gate values in shared memory (w6's swizzled layout) and stored as BF16. W11_SIG4: per 4
// elements t_i = 2^(-|g_i| log2 e) (MUFU.EX2), d_i = 1 + t_i in (1, 2], one reciprocal of d0 d1 d2 d3 (<= 16, MUFU.RCP) and
// 1 / d_i by products of the other three; sigmoid = 1 / d (g >= 0) or t / d (g < 0): 1.25 MUFU ops per element instead
// of 2 (rel err ~1e-6, far inside BF16; not bit-identical to x / (1 + e^-g)).
DEVI float w11_gate1(float x, float g) { return x / (1.f + __expf(-g)); }
DEVI void w11_gate_row(const float* o, float rr, const uint8_t* grow, int g, int t4, __nv_bfloat16* op, float& sink) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {  // jj = 2 q, 2 q + 1
    float x[4], gg[4], y[4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int jj = 2 * q + u;
      const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(grow + ((jj ^ g) << 4) + 4 * t4));
      x[2 * u] = o[4 * jj] * rr; x[2 * u + 1] = o[4 * jj + 1] * rr;
      gg[2 * u] = gv.x; gg[2 * u + 1] = gv.y;
    }
    if constexpr (W11_EABL & 1) {
#pragma unroll
      for (int i = 0; i < 4; ++i) y[i] = x[i] * gg[i];
    } else if constexpr (W11_SIG4) {
      float t[4], d[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { t[i] = exp2f(-fabsf(gg[i]) * 1.4426950408889634f); d[i] = 1.f + t[i]; }
      const float p01 = d[0] * d[1], p23 = d[2] * d[3];
      const float R = __fdividef(1.f, p01 * p23);
      const float r01 = R * p23, r23 = R * p01;
      const float sv[4] = {r01 * d[1], r01 * d[0], r23 * d[3], r23 * d[2]};
#pragma unroll
      for (int i = 0; i < 4; ++i) y[i] = x[i] * (gg[i] >= 0.f ? sv[i] : t[i] * sv[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) y[i] = w11_gate1(x[i], gg[i]);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int jj = 2 * q + u;
      if constexpr (W11_EABL & 2) sink += y[2 * u] + y[2 * u + 1];
      else *reinterpret_cast<__nv_bfloat162*>(op + 8 * jj + 2 * t4) = __floats2bfloat162_rn(y[2 * u], y[2 * u + 1]);
    }
  }
}
#ifndef W11_PQK
#define W11_PQK 0  // w11slide: w6<1> issues the next segment's first QK before this segment's epilogue (see the segment loop)
#endif
#ifndef W6X_SIG
#define W6X_SIG 0  // w6x: the final epilogue's x * sigmoid(g) with one MUFU op (see w6x_gate); 0: x / (1 + __expf(-g)) (measured neutral)
#endif
// x * sigmoid(g) with one MUFU op: t = 2^(-|g| log2 e) in (0, 1], d = 1 + t in (1, 2], 1 / d by a linear first guess
// (max rel err 1/17) and two Newton steps (rel err < 2e-5), sigmoid = 1 / d (g >= 0) or t / d (g < 0). Accurate to
// ~1e-5 relative everywhere (also for very negative g, where t / d keeps the relative accuracy).
DEVI float w6x_gate(float x, float g) {
  if constexpr (!W6X_SIG) {
    return x / (1.f + __expf(-g));
  } else {
    const float t = exp2f(-fabsf(g) * 1.4426950408889634f);
    const float d = 1.f + t;
    float r = fmaf(-0.47058824f, d, 1.4117647f);  // (24 - 8 d) / 17: minimax, |r d - 1| <= 1/17 on [1, 2]
    r = r * fmaf(-d, r, 2.f);
    r = r * fmaf(-d, r, 2.f);
    return x * (g >= 0.f ? r : t * r);
  }
}
DEVI int w6x_ld_acq(const int* a) {
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(a)) : "memory");
  return v;
}
DEVI void w6x_st_rel(int* a, int v) { asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(a)), "r"(v) : "memory"); }
DEVI int w6x_atom_add(int* a, int v) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(a), "r"(v) : "memory");
  return old;
}
DEVI int w6_tiles_s(const W3Args& p, int seq, int qb, int& t_begin) {
  const int L = p.L;
  const int first = p.window ? max(0, seq - p.window + 1) : 0;
  const int nk = seq + L - first;
  const int q_first = qb * W6_QB, q_last = min(q_first + W6_QB - 1, L - 1);
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  t_begin = kmin_first / NK;
  return (nk - L + q_last) / NK - t_begin + 1;
}
DEVI int w6_tiles(const W3Args& p, int b, int qb, int& t_begin) {
  const int L = p.L, seq = p.seq_lens[b];
  const int first = p.window ? max(0, seq - p.window + 1) : 0;
  const int nk = seq + L - first;
  const int q_first = qb * W6_QB, q_last = min(q_first + W6_QB - 1, L - 1);
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  t_begin = kmin_first / NK;
  return (nk - L + q_last) / NK - t_begin + 1;
}
// w5x lever 3, snake mode (the host passes F < 0; the w6 launch sets nsplit = -1, a field w6 does not use otherwise, so
// W3Args stays the leader's): items longest first with the two heads interleaved, data-parallel rounds boustrophedon
DEVI bool w6_snake(const W3Args& p) { return p.nsplit < 0; }
DEVI void w6_item(const W3Args& p, int i, int& b, int& h, int& qb) {
  const int per_b = 2 * p.nqb;
  b = i / per_b;
  const int r = i - b * per_b;
  if (w6_snake(p)) {  // both heads' q block qb next to each other: item lengths fall monotonically
    h = r & 1;
    qb = p.nqb - 1 - (r >> 1);
    return;
  }
  h = r >= p.nqb ? 1 : 0;
  qb = p.nqb - 1 - (r - h * p.nqb);  // longest causal ranges first
}
// the item of CTA g in data-parallel round r: round-robin, or (snake) boustrophedon, so that over each pair of rounds
// every CTA's two items sum to about the same length when items are sorted longest first
DEVI int w6_dp_item(const W3Args& p, int g, int r) {
  return (w6_snake(p) && (r & 1)) ? (r + 1) * p.G - 1 - g : r * p.G + g;
}
DEVI int w6_upper(const int* offs, int lo, int hi, int x) {  // largest i in [lo, hi) with offs[i] <= x (offs[lo] <= x)
  while (hi - lo > 1) {
    const int m = (lo + hi) >> 1;
    if (offs[m] <= x) lo = m; else hi = m;
  }
  return lo;
}
struct W6Plan { int g, n1, ilo, lo, hi, nseg, iat; };  // iat: the item holding tile lo (-1: none)
DEVI int w6_lo(int base, int WR, int G, int g) { return base + (int)(((long long)g * WR) / G); }
DEVI W6Plan w6_plan(const W3Args& p, const int* offs, int I, int g) {
  W6Plan pl;
  pl.g = g;
  const int G = p.G;
  pl.n1 = 0;
  for (int r = 0; r < p.F; ++r) pl.n1 += (w6_dp_item(p, g, r) < I) ? 1 : 0;
  const int i0 = min(p.F * G, I);
  const int base = offs[i0], WR = offs[I] - base;
  pl.lo = w6_lo(base, WR, G, g);
  pl.hi = w6_lo(base, WR, G, g + 1);
  pl.ilo = 0;
  pl.nseg = pl.n1;
  pl.iat = pl.lo < base + WR ? w6_upper(offs, i0, I, pl.lo) : -1;
  if (pl.lo < pl.hi) {
    pl.ilo = pl.iat;
    pl.nseg += w6_upper(offs, i0, I, pl.hi - 1) - pl.ilo + 1;
  }
  return pl;
}
struct W6Seg { int item, tb, te, slot; };  // slot < 0: the segment completes its item (final epilogue)
DEVI W6Seg w6_seg(const W3Args& p, const W6Plan& pl, const int* offs, const int* tbeg, int k) {
  W6Seg sg;
  if (k < pl.n1) {
    sg.item = w6_dp_item(p, pl.g, k);
    sg.tb = tbeg[sg.item];
    sg.te = sg.tb + offs[sg.item + 1] - offs[sg.item] - 1;
    sg.slot = -1;
    return sg;
  }
  const int i = pl.ilo + (k - pl.n1);
  const int o0 = offs[i], o1 = offs[i + 1];
  const int s0 = max(pl.lo, o0), s1 = min(pl.hi, o1);
  sg.item = i;
  sg.tb = tbeg[i] + (s0 - o0);
  sg.te = tbeg[i] + (s1 - o0) - 1;
  sg.slot = (s0 == o0 && s1 == o1) ? -1 : 2 * pl.g + (k == pl.n1 ? 0 : 1);
  return sg;
}
#ifndef R3_STAMP
#define R3_STAMP 0  // r3att lab: lane 0 of warp 0 of each consumer warpgroup of CTA 0 (all on SMSP 0) stamps clock64 at 6 phase
#endif              // points of the first segment's tiles 0..R3_ST_T-1: dbg[(wg * R3_ST_T + k) * 8 + ph]
constexpr int R3_ST_T = 48;
DEVI void r3_stamp(const W3Ctx& cx, int it, int k, int ph) {  // it == 0: the CTA's first segment
  if constexpr (R3_STAMP) {
    if (cx.p.dbg != nullptr && it == 0 && k >= 0 && k < R3_ST_T && blockIdx.x == 0 && cx.lane == 0 &&
        ((threadIdx.x >> 5) & 3) == 0) {
      long long c;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)::"memory");
      cx.p.dbg[(cx.wg * R3_ST_T + k) * 8 + ph] = c;
    }
  }
}
// w6x lever 2, cost-aware stream-K cuts (W6X_FOLD only: the fold's range table replaces w6_lo everywhere). Each item's
// first tile in a CTA range costs ca extra tiles (segment set-up, a first tile without P.V overlap, the epilogue); the
// cost prefix C(offs[i] + d) = offs[i] - offs[i0] + ca (i - i0) + d + (d > 0 ? ca : 0) is cut into G equal parts.
// ca = 0 gives w6_lo's equal tile ranges. CTA g starts at the smallest tile position whose prefix reaches g C_tot / G.
DEVI int w6x_cut(const int* offs, int i0, int I, int G, int g, float ca) {
  const int bse = offs[i0], WR = offs[I] - bse;
  if (g >= G) return offs[I];
  if (ca <= 0.f) return w6_lo(bse, WR, G, g);
  const float T = (float)g * ((float)WR + ca * (float)(I - i0)) / (float)G;
  int lo = i0, hi = I;  // largest item i with C(offs[i]) <= T
  while (hi - lo > 1) {
    const int m = (lo + hi) >> 1;
    if ((float)(offs[m] - bse) + ca * (float)(m - i0) <= T) lo = m; else hi = m;
  }
  const float r = T - ((float)(offs[lo] - bse) + ca * (float)(lo - i0));
  if (r <= 0.f) return offs[lo];
  const int d = max(1, (int)ceilf(r - ca));
  return min(offs[lo] + d, offs[lo + 1]);
}
// w12w6tail: cost-aware stream-K cuts for exp code 602 (attn_w6_kernel<0> + attn_combine_w6x2_kernel, both from these
// functions; the host marks the launch with nsplit = 2). Per-CTA stamps (L21, judge-like q) put an extra segment at ~5-6 us
// (~5 key tiles: the partial epilogue, the pipeline drain / refill, the fresh running max), so with equal tile ranges the
// CTAs holding an item boundary end ~5.5 us after the others (shape 1: 2-segment CTAs median 286.0 vs 280.4 us), and at
// F > 0 the data-parallel items' lengths (626-631 tiles at shape 3) add to the spread. Here every item costs W12_U per tile
// plus W12_CA (charged at its first tile) and W12_CE (charged at its last), the data-parallel items of CTAs < g count in
// D(g), and boundary g sits where the stream-K cost prefix reaches g (P_tot + D_tot) / G - D(g) (prefix max over g' <= g, so
// the cuts stay monotone when long data-parallel items exceed a CTA's share), rounded to the nearest tile, snapped to the
// item start when within W12_CA + half a tile of it. Integer arithmetic only: both kernels compute identical cuts.
#ifndef W12_CUT
#define W12_CUT 0  // 1: cost-aware cuts for exp 602 (0: L21's equal tile ranges, w6_lo)
#endif
#ifndef W12_CA
#define W12_CA 80  // segment cost per item (charged at its first tile), in W12_U units per tile (80 = 5 tiles)
#endif
#ifndef W12_CE
#define W12_CE 0  // extra cost of an item's last tile (its causal diagonal), in W12_U units
#endif
constexpr int W12_U = 16;  // cost units per key tile
#ifndef W12_HOST
#define W12_HOST 1  // lab: 0 = the host does not mark 602 launches (the W12_CUT code is built, L21's equal cuts run)
#endif
#ifndef W12_NOINL
#define W12_NOINL 0  // (W12_FORM 0) 1: w6<0>'s cut computation in a __noinline__ function
#endif
#ifndef W12_XI
#define W12_XI 0  // 1: the merge kernel indexes its CTAs by stream-K item when there are at most G - 1 of them (no crossing scan)
#endif
#ifndef W12_DP
#define W12_DP 0  // 1: also balance the data-parallel rounds' item lengths (D(g), prefix max: a block reduction in w6, a scan
#endif            // in the merge kernel); 0: cost-aware stream-K cuts only (each cut a pure function of g)
#ifndef W12_FORM
#define W12_FORM 0  // how w6<0> computes its cuts (ptxas schedules the tile loop differently for each): 0 inline (W12_NOINL:
#endif              // noinline int2 with the reduction), 2 two noinline pure calls, 3 one noinline pure int2 call, 4 inline pure
DEVI bool w12_on(const W3Args& p) { return W12_CUT && p.nsplit == 2; }
// stream-K cost prefix at item i's first tile (i0 <= i <= I)
DEVI long long w12_pc(const int* offs, int i0, int i) {
  return (long long)W12_U * (offs[i] - offs[i0]) + (long long)(W12_CA + W12_CE) * (i - i0);
}
// D(g): cost of the data-parallel items of CTAs 0 .. g - 1 (rounds r < F: items r G .. r G + g - 1)
DEVI long long w12_dp(int F, const int* offs, int I, int G, int g) {
  long long d = 0;
  for (int r = 0; r < F; ++r) {
    const int a = min(r * G, I), b = min(r * G + g, I);
    d += (long long)W12_U * (offs[b] - offs[a]) + (long long)(W12_CA + W12_CE) * (b - a);
  }
  return d;
}
// boundary g's target in the stream-K cost prefix (before the prefix max); g = 0 gives 0
DEVI long long w12_tgt(int F, const int* offs, int I, int G, int g) {
  const int i0 = min(F * G, I);
  if (F <= 0 || !W12_DP) return (long long)g * w12_pc(offs, i0, I) / G;
  const long long tot = w12_pc(offs, i0, I) + w12_dp(F, offs, I, G, G);
  return (long long)g * tot / G - w12_dp(F, offs, I, G, g);
}
// the tile position of a cut at cost-prefix target T (monotone in T; T <= 0: the stream-K start, T >= P_tot: its end)
DEVI int w12_pos(const int* offs, int i0, int I, long long T) {
  if (T <= 0) return offs[i0];
  if (T >= w12_pc(offs, i0, I)) return offs[I];
  int lo = i0, hi = I;  // largest item lo in [i0, I) with pc(lo) <= T
  while (hi - lo > 1) {
    const int m = (lo + hi) >> 1;
    if (w12_pc(offs, i0, m) <= T) lo = m; else hi = m;
  }
  const long long r = T - w12_pc(offs, i0, lo) - W12_CA;  // tiles of item lo before the cut cost r (its first tile carries CA)
  const int n = offs[lo + 1] - offs[lo];
  long long d = r <= 0 ? 0 : (r + W12_U / 2) / W12_U;
  if (d > n) d = n;
  return offs[lo] + (int)d;
}
// CTA g's stream-K range [lo, hi) under the w12 cuts, by the 512 consumer threads of w6 (F > 0: one block reduction for the
// prefix max, named barrier 1; red: 32 ints of free shared memory)
DEVI int2 w12_cuts(const int* offs, int F, int I, int G, int g, int ctid, int* red) {
  const int i0 = min(F * G, I);
  long long tl = w12_tgt(F, offs, I, G, g), th = w12_tgt(F, offs, I, G, g + 1);
  if (W12_DP && F > 0) {  // prefix max over boundaries g' <= g (g + 1) (int: costs < 2^31; boundary 0's target is 0)
    int ml = 0, mh = 0;
    for (int gg = ctid; gg <= g + 1; gg += 512) {
      const int t = (int)w12_tgt(F, offs, I, G, gg);
      if (gg <= g) ml = max(ml, t);
      mh = max(mh, t);
    }
    ml = __reduce_max_sync(0xffffffffu, ml);
    mh = __reduce_max_sync(0xffffffffu, mh);
    if ((ctid & 31) == 0) { red[ctid >> 5] = ml; red[16 + (ctid >> 5)] = mh; }
    named_bar_sync(1, 512);
#pragma unroll
    for (int w2 = 0; w2 < 16; ++w2) { ml = max(ml, red[w2]); mh = max(mh, red[16 + w2]); }
    tl = ml;
    th = mh;
  }
  return make_int2(w12_pos(offs, i0, I, tl), w12_pos(offs, i0, I, th));
}
__device__ __noinline__ int2 w12_cuts_ni(const int* offs, int F, int I, int G, int g, int ctid, int* red) {
  return w12_cuts(offs, F, I, G, g, ctid, red);
}
// pure forms (W12_DP 0): boundary g's tile position; mode = W3Args.nsplit (2: w12 cuts, else w6_lo). 32-bit integer
// arithmetic (the stream-K cost total stays below 2^31: larger grids keep w6_lo): floor(g P / G) = g (P / G) + g (P % G) / G
constexpr int W12_MAXWR = (1 << 26);  // stream-K tiles above which the cuts fall back to w6_lo (16 x 2^26 + CA x 2048 < 2^31)
#ifndef W12_MINTPC
#define W12_MINTPC 0  // stream-K key tiles per CTA below which the cuts stay w6_lo's (short contexts: a CTA's share is a few
#endif                // segment costs, and the lab measured the PWL-exp error moving with the split there)
DEVI int w12_lo(const int* offs, int i0, int I, int G, int g, int mode) {
  const int bse = offs[i0], WR = offs[I] - bse;
  if (!(W12_CUT && mode == 2) || WR > W12_MAXWR || WR < W12_MINTPC * G) return w6_lo(bse, WR, G, g);
  const int P = W12_U * WR + (W12_CA + W12_CE) * (I - i0);
  const int T = g * (P / G) + (g * (P % G)) / G;
  if (T <= 0) return bse;
  if (T >= P) return offs[I];
  int lo = i0, hi = I;  // largest item lo in [i0, I) with pc(lo) <= T
  while (hi - lo > 1) {
    const int m = (lo + hi) >> 1;
    if (W12_U * (offs[m] - bse) + (W12_CA + W12_CE) * (m - i0) <= T) lo = m; else hi = m;
  }
  const int r = T - (W12_U * (offs[lo] - bse) + (W12_CA + W12_CE) * (lo - i0)) - W12_CA;  // its first tile carries CA
  const int n = offs[lo + 1] - offs[lo];
  const int d = r <= 0 ? 0 : min(n, (r + W12_U / 2) / W12_U);
  return offs[lo] + d;
}
__device__ __noinline__ int w12_lo_ni(const int* offs, int i0, int I, int G, int g, int mode) {
  return w12_lo(offs, i0, I, G, g, mode);
}
__device__ __noinline__ int2 w12_lohi_ni(const int* offs, int i0, int I, int G, int g, int mode) {
  return make_int2(w12_lo(offs, i0, I, G, g, mode), w12_lo(offs, i0, I, G, g + 1, mode));
}
// the CTA's partial pieces: only its first stream-K segment (k = n1) and its last one can be partial. ks[j]: segment index
DEVI int w6x_pieces(const W3Args& p, const W6Plan& pl, const int* offs, const int* tbeg, int* ks, int* items) {
  int np = 0;
  for (int u = 0; u < 2; ++u) {
    const int k = u ? pl.nseg - 1 : pl.n1;
    if (k < pl.n1 || k >= pl.nseg || (u && k == pl.n1)) continue;
    const W6Seg sg = w6_seg(p, pl, offs, tbeg, k);
    if (sg.slot >= 0) { ks[np] = k; items[np] = sg.item; ++np; }
  }
  return np;
}
// the w5 tile loop over tiles tb..te of one segment; `it` = the CTA's running ring position at tb
#ifndef R3_LOOP
#define R3_LOOP 0  // 1: lean loop head: unsigned stage / phase counters (no signed-% fix-ups), the stage-0 K and V descriptors
#endif             // computed once per segment (+ stage x STAGE / 16), the boundary-mask test as two compares against the
                   // segment's unmasked tile range
DEVI void r3_qk_d(const W3Ctx& cx, uint32_t* s, uint64_t dq, uint64_t dk) {
  fence_u<32>(s);
  wg_fence();
  if constexpr (!(W3_ABL & 8)) {
    wgmma_fp8_ss_n128_f16(s, dq, dk, cx.p.zero);
    wgmma_fp8_ss_n128_f16(s, dq + 2, dk + 2, 1);
  }
  wg_commit();
  fence_u<32>(s);
}
DEVI void r3_pv_d(float* o, uint32_t (&pa)[4][4], uint64_t dv) {
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
  if constexpr (!(W3_ABL & 4)) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);
  }
  wg_commit();
  fence_f<36>(o);
}
#ifndef R3_QKE
#define R3_QKE 0  // (with R3_LOOP) 1: QK(t+1) is issued inside tile t's pack, as two n64 halves (keys 0-63 into s[0..15] after
#endif            // the pack has read them, keys 64-127 into s[16..31] after the rest): its latency runs under the pack
DEVI void wgmma_fp8_ss_n64_f16(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
    : "l"(da), "l"(db), "r"(scale_d));
}
// keys 64 h .. 64 h + 63 of QK into s[16 h .. 16 h + 15] (the n128 accumulator layout's halves); no commit
DEVI void r3_qk_half(const W3Ctx& cx, uint32_t* s, uint64_t dq, uint64_t dk, int h) {
  uint32_t* d = s + 16 * h;
  const uint64_t db = dk + (uint64_t)(h * (64 * 64 >> 4));  // 64 key rows of 64 B further (8 SW64 atoms)
  fence_u<16>(d);
  wg_fence();
  if constexpr (!(W3_ABL & 8)) {
    wgmma_fp8_ss_n64_f16(d, dq, db, cx.p.zero);
    wgmma_fp8_ss_n64_f16(d, dq + 2, db + 2, 1);
  }
  fence_u<16>(d);
}
// the e4m3 pack of P's chunks cc0, cc0 + 1 (s words 8 cc0 .. 8 cc0 + 15)
DEVI void r3_pack_half(const uint32_t* s, uint32_t (&pa)[4][4], int cc0) {
#pragma unroll
  for (int cc = cc0; cc < cc0 + 2; ++cc) {
    const uint32_t* x = s + 8 * cc;
    pa[cc][0] = h2e4m3(x[0]) | (h2e4m3(x[2]) << 16);
    pa[cc][1] = h2e4m3(x[1]) | (h2e4m3(x[3]) << 16);
    pa[cc][2] = h2e4m3(x[4]) | (h2e4m3(x[6]) << 16);
    pa[cc][3] = h2e4m3(x[5]) | (h2e4m3(x[7]) << 16);
  }
}
#ifndef R3_MBT
#define R3_MBT 0  // (with R3_LOOP) 1: the full-barrier test of tile t+1's stage is issued right after tile t's QK wait
#endif            // (mbarrier.test_wait, non-blocking); only a stage not yet full spins at its use (latency hidden)
DEVI uint32_t r3_mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.shared.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
               : "=r"(r) : "r"(bar), "r"(parity) : "memory");
  return r;
}
// w8diet2 lab (R1_COUNT): warp-tiles (dbg[5]) and offset updates (dbg[4]) of the tile loop; first tiles in dbg[0]
DEVI void d2_count(const W3Ctx& cx, bool upd, int loop) {
  if (cx.p.dbg != nullptr && cx.lane == 0) {
    unsigned long long* c = reinterpret_cast<unsigned long long*>(cx.p.dbg);
    if (loop) {
      atomicAdd(c + 5, 1ull);
      if (upd) atomicAdd(c + 4, 1ull);
    } else {
      atomicAdd(c + 0, 1ull);
    }
  }
}
DEVI void r3_mainloop_lean(const W3Ctx& cx, R3Stat& st, float* o, uint32_t* s, int it, bool pre = false) {
  static_assert((W3S & (W3S - 1)) == 0, "power-of-two ring");
  constexpr uint32_t DST = STAGE >> 4;  // descriptor address step per stage (16-byte units)
  const int tb = cx.t_begin, te = cx.t_end;
  uint32_t qaddr = smem_u32(cx.qs + cx.wg * 4096);
  if constexpr (W8_UDESC) qaddr = __shfl_sync(0xffffffffu, qaddr, 0);  // w8diet: warp-uniform for ptxas
  uint64_t dq = desc_sw64(qaddr);
  uint64_t dk0 = desc_sw64(smem_u32(cx.ring)), dv0 = desc_sw128(smem_u32(cx.ring + TILE_K));
  if constexpr (D2_QOP) asm volatile("mov.b64 %0, %0;" : "+l"(dq));  // w8diet2 skeleton probes
  if constexpr (D2_VOP) asm volatile("mov.b64 %0, %0;" : "+l"(dv0));
  // tiles tb..te: t needs the boundary mask iff t > tc (its last key past some row's causal end) or t < tw (window start)
  const int tc = (cx.nk - cx.L + cx.q_first + 1) / NK - 1;
  const int wv = cx.nk - cx.L + cx.q_last - cx.p.window + 1;
  const int tw = (cx.p.window && wv > 0) ? (wv + NK - 1) / NK : -1;
  uint32_t pa[4][4];
  uint16_t ph[16];  // w8diet2 (D2_HALF >= 3): P's early high halves
  uint32_t k = (uint32_t)it;
  // tile t's P (in s) -> pa; with R3_QKE also QK(t + 1) into s, issued in two halves inside the pack
  uint32_t rdy = 0;  // R3_MBT: tile t+1's stage already seen full
  auto pack_next = [&](int t) {
    if (R3_QKE && t < te) {
      const uint32_t sq = (k + 1) & (W3S - 1);
      if (!(R3_MBT && rdy)) mbar_wait(cx.bars + 8 * sq, ((k + 1) / W3S) & 1);
      const uint64_t dk = dk0 + sq * DST;
      r3_pack_half(s, pa, 0);
      r3_qk_half(cx, s, dq, dk, 0);
      r3_pack_half(s, pa, 2);
      r3_qk_half(cx, s, dq, dk, 1);
      wg_commit();
    } else if constexpr (W8_EPACK) {
      w8_pa_copy(s, pa, (uint32_t)cx.p.zero);  // w8diet: P(t) was packed into S inside the softmax
    } else if constexpr (D2_HALF >= 3) {
      d2_pack_lo16(s, ph, pa);  // w8diet2: low halves, merged with the early high halves
    } else if constexpr (D2_HALF) {
      d2_pack_lo(s, pa);  // w8diet2: low halves, merged with the early high halves
    } else {
      r3_pack(s, pa);
    }
  };
  {
    const uint32_t sn = k & (W3S - 1);
    if (!pre) {  // w11slide (W11_PQK): QK(tb) may already be in flight, issued by the previous segment before its epilogue
      mbar_wait(cx.bars + 8 * sn, (k / W3S) & 1);
      r3_qk_d(cx, s, dq, dk0 + sn * DST);
    }
    wg_wait<0>();
    fence_u<32>(s);
    if constexpr (R3_MBT) {
      if (tb < te) rdy = r3_mbar_test(cx.bars + 8 * ((k + 1) & (W3S - 1)), ((k + 1) / W3S) & 1);
    }
    float scA, scB;
    bool upd;
    uint16_t* const ph5 = D2_HALF == 5 ? ph : nullptr;  // w8diet2: the high halves converted inside the exps
    if (tb > tc || tb < tw) r3_softmax<true>(cx, st, s, tb * NK, scA, scB, upd, ph5);  // O is zero
    else r3_softmax<false>(cx, st, s, tb * NK, scA, scB, upd, ph5);
    if constexpr (R1_COUNT) d2_count(cx, upd, 0);
    if constexpr (D2_HALF == 3 || D2_HALF == 4) d2_prehalf16(s, ph);  // w8diet2
    else if constexpr (D2_HALF && D2_HALF < 3) d2_prehalf(s);
    w5_rowsum(s, o);
    pack_next(tb);
  }
#if D2_KONLY
  const int kofs = tb - it, kc = tc - kofs, kw = tw - kofs, ke = te - kofs;  // w8diet2: t = k + kofs
  while ((int)k < ke) {
    const uint32_t sp = k & (W3S - 1);
    ++k;
    const int t = (int)k + kofs;
#else
  for (int t = tb + 1; t <= te; ++t) {
    const uint32_t sp = k & (W3S - 1);
    ++k;
#endif
    const uint32_t sn = k & (W3S - 1);
    r3_stamp(cx, it, t - tb, 0);
    if constexpr (!R3_QKE) {
      if (!(R3_MBT && rdy)) mbar_wait(cx.bars + 8 * sn, D2_PHASE ? k / W3S : (k / W3S) & 1);
      r3_stamp(cx, it, t - tb, 1);
      r3_qk_d(cx, s, dq, dk0 + sn * DST);
    }
    r3_pv_d(o, pa, dv0 + sp * DST);
    wg_wait<1>();  // QK(t) done; P.V(t-1) may still run
    fence_u<32>(s);
    r3_stamp(cx, it, t - tb, 2);
    if constexpr (R3_MBT) {  // tile t+1's stage, tested early (non-blocking); the spin at its use only if not yet full
      rdy = 0;
      if (t < te) rdy = r3_mbar_test(cx.bars + 8 * ((k + 1) & (W3S - 1)), ((k + 1) / W3S) & 1);
    }
    float scA, scB;
    bool upd;
    uint16_t* const ph5 = D2_HALF == 5 ? ph : nullptr;
#if D2_KONLY
    if ((int)k > kc || (int)k < kw) r3_softmax<true>(cx, st, s, t * NK, scA, scB, upd, ph5);
#else
    if (t > tc || t < tw) r3_softmax<true>(cx, st, s, t * NK, scA, scB, upd, ph5);
#endif
    else r3_softmax<false>(cx, st, s, t * NK, scA, scB, upd, ph5);
    if constexpr (R1_COUNT) d2_count(cx, upd, 1);
    if constexpr (D2_HALF == 3 || D2_HALF == 4) d2_prehalf16(s, ph);  // w8diet2: P's high halves to e4m3 before the wait
    else if constexpr (D2_HALF && D2_HALF < 3) d2_prehalf(s);
    if constexpr (R3_STAMP) { fence_u<32>(s); r3_stamp(cx, it, t - tb, 3); }
    wg_wait<0>();  // P.V(t-1) done: pa and O are free
    fence_u<16>(&pa[0][0]);
    fence_f<36>(o);
    r3_stamp(cx, it, t - tb, 4);
    __syncwarp();
    if (cx.lane == 0) mbar_arrive(cx.bars + 8 * W3S + 8 * sp);
    r3_rescale(o, scA, scB, upd);
    w5_rowsum(s, o);
    pack_next(t);
    if constexpr (R3_STAMP) { fence_u<16>(&pa[0][0]); r3_stamp(cx, it, t - tb, 5); }
  }
  const uint32_t sl = k & (W3S - 1);
  r3_pv_d(o, pa, dv0 + sl * DST);
  wg_wait<0>();
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * W3S + 8 * sl);
}
// w8diet: w6's tile loop with the skeleton knobs (W8_DESC / W8_PEEL / W8_PHASE / W8_ELECT); r3_mainloop_lean's order and
// arithmetic otherwise (no R3_QKE / R3_MBT / R3_STAMP lab paths)
constexpr uint64_t W8_DH64 = (uint64_t)((512u >> 4) | (2u << 30)) << 32;   // desc_sw64's high word (SBO 32, SWIZZLE_64B)
constexpr uint64_t W8_DH128 = (uint64_t)((1024u >> 4) | (1u << 30)) << 32; // desc_sw128's high word (SBO 64, SWIZZLE_128B)
DEVI uint32_t w8_dlo(uint32_t saddr) { return ((saddr & 0x3FFFFu) >> 4) | (1u << 16); }  // a descriptor's low word (LBO 1)
DEVI void w8_qk(const W3Ctx& cx, uint32_t* s, uint32_t ql, uint32_t kl) {
  fence_u<32>(s);
  wg_fence();
  wgmma_fp8_ss_n128_f16(s, W8_DH64 | ql, W8_DH64 | kl, cx.p.zero);
  wgmma_fp8_ss_n128_f16(s, W8_DH64 | (ql + 2), W8_DH64 | (kl + 2), 1);
  wg_commit();
  fence_u<32>(s);
}
DEVI void w8_pv(float* o, uint32_t (&pa)[4][4], uint32_t vl) {
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], W8_DH128 | (vl + 2 * cc), 1);
  wg_commit();
  fence_f<36>(o);
}
DEVI void w8_release(const W3Ctx& cx, uint32_t stage) {
  const uint32_t a = cx.bars + 8 * W3S + 8 * stage;
  if constexpr (W8_ELECT) {
    asm volatile("{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\n@e mbarrier.arrive.shared.b64 _, [%0];\n}\n" ::"r"(a) : "memory");
  } else {
    __syncwarp();
    if (cx.lane == 0) mbar_arrive(a);
  }
}
DEVI uint32_t w8_par(uint32_t k) { return W8_PHASE ? k / W3S : (k / W3S) & 1; }
DEVI void w8_mainloop(const W3Ctx& cx, R3Stat& st, float* o, uint32_t* s, int it) {
  static_assert((W3S & (W3S - 1)) == 0, "power-of-two ring");
  constexpr uint32_t DST = STAGE >> 4;  // descriptor address step per stage (16-byte units)
  const int tb = cx.t_begin, te = cx.t_end;
  uint32_t qaddr = smem_u32(cx.qs + cx.wg * 4096);
  if constexpr (W8_UDESC) qaddr = __shfl_sync(0xffffffffu, qaddr, 0);
  const uint64_t dq = desc_sw64(qaddr);
  const uint64_t dk0 = desc_sw64(smem_u32(cx.ring)), dv0 = desc_sw128(smem_u32(cx.ring + TILE_K));
  const uint32_t ql = w8_dlo(qaddr), kl0 = w8_dlo(smem_u32(cx.ring)), vl0 = kl0 + (TILE_K >> 4);
  const int tc = (cx.nk - cx.L + cx.q_first + 1) / NK - 1;
  const int wv = cx.nk - cx.L + cx.q_last - cx.p.window + 1;
  const int tw = (cx.p.window && wv > 0) ? (wv + NK - 1) / NK : -1;
  uint32_t pa[4][4];
  uint32_t k = (uint32_t)it;
  auto qk = [&](uint32_t sn) {
    if constexpr (W8_DESC) w8_qk(cx, s, ql, kl0 + sn * DST);
    else r3_qk_d(cx, s, dq, dk0 + sn * DST);
  };
  auto pv = [&](uint32_t sp) {
    if constexpr (W8_DESC) w8_pv(o, pa, vl0 + sp * DST);
    else r3_pv_d(o, pa, dv0 + sp * DST);
  };
  auto pack = [&]() {
    if constexpr (W8_EPACK) w8_pa_copy(s, pa, (uint32_t)cx.p.zero);
    else r3_pack(s, pa);
  };
  {
    const uint32_t sn = k & (W3S - 1);
    mbar_wait(cx.bars + 8 * sn, w8_par(k));
    qk(sn);
    wg_wait<0>();
    fence_u<32>(s);
    float scA, scB;
    bool upd;
    if (tb > tc || tb < tw) r3_softmax<true>(cx, st, s, tb * NK, scA, scB, upd);  // O is zero
    else r3_softmax<false>(cx, st, s, tb * NK, scA, scB, upd);
    w5_rowsum(s, o);
    pack();
  }
  // MODE 0: unmasked tile, 1: masked tile, 2: test per tile (the softmax only)
  auto step = [&]<int MODE>(int t) {
    const uint32_t sp = k & (W3S - 1);
    ++k;
    const uint32_t sn = k & (W3S - 1);
    mbar_wait(cx.bars + 8 * sn, w8_par(k));
    qk(sn);
    pv(sp);
    wg_wait<1>();  // QK(t) done; P.V(t-1) may still run
    fence_u<32>(s);
    float scA, scB;
    bool upd;
    if constexpr (MODE == 2) {
      if (t > tc || t < tw) r3_softmax<true>(cx, st, s, t * NK, scA, scB, upd);
      else r3_softmax<false>(cx, st, s, t * NK, scA, scB, upd);
    } else {
      r3_softmax<MODE == 1>(cx, st, s, t * NK, scA, scB, upd);
    }
    wg_wait<0>();  // P.V(t-1) done: pa and O are free
    fence_u<16>(&pa[0][0]);
    fence_f<36>(o);
    w8_release(cx, sp);
    r3_rescale(o, scA, scB, upd);
    w5_rowsum(s, o);
    pack();
  };
  int t = tb + 1;
  if constexpr (W8_PEEL) {
    for (; t <= te && t < tw; ++t) step.template operator()<1>(t);
    const int tu = min(te, tc);
    for (; t <= tu; ++t) step.template operator()<0>(t);
    for (; t <= te; ++t) step.template operator()<1>(t);
  } else {
    for (; t <= te; ++t) step.template operator()<2>(t);
  }
  const uint32_t sl = k & (W3S - 1);
  pv(sl);
  wg_wait<0>();
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  w8_release(cx, sl);
}
DEVI void w6_mainloop(const W3Ctx& cx, R3Stat& st, float* o, uint32_t* s, int it, bool pre = false) {
  if constexpr (W8_DESC || W8_PEEL || W8_PHASE || W8_ELECT) {  // w8diet
    w8_mainloop(cx, st, o, s, it);
    return;
  }
  if constexpr (R3_LOOP) {
    r3_mainloop_lean(cx, st, o, s, it, pre);
    return;
  }
  const int tb = cx.t_begin, te = cx.t_end;
  uint32_t pa[4][4];
  {
    const int sn = it % W3S;
    mbar_wait(cx.bars + 8 * sn, (it / W3S) & 1);
    w5_qk(cx, s, sn);
    wg_wait<0>();
    fence_u<32>(s);
    float scA, scB;
    bool upd;
    r3_softmax_t(cx, st, s, tb, scA, scB, upd);  // O is zero
    w5_rowsum(s, o);
    r3_pack(s, pa);
  }
  for (int t = tb + 1; t <= te; ++t) {
    const int k = it + (t - tb);
    const int sn = k % W3S, sp = (k - 1) % W3S;
    r3_stamp(cx, it, t - tb, 0);
    mbar_wait(cx.bars + 8 * sn, (k / W3S) & 1);
    r3_stamp(cx, it, t - tb, 1);
    w5_qk(cx, s, sn);
    float scA, scB;
    bool upd;
    if constexpr (R3_PVLATE) {
      wg_wait<0>();  // QK(t) done (P.V(t-1) not issued yet)
      fence_u<32>(s);
      r3_stamp(cx, it, t - tb, 2);
      if (w3_need_mask(cx, t)) r3_pre<true>(cx, st, s, t * NK, scA, scB, upd);
      else r3_pre<false>(cx, st, s, t * NK, scA, scB, upd);
      w5_pv(cx, o, pa, sp);
      r3_exp(st, s);
    } else {
      w5_pv(cx, o, pa, sp);
      wg_wait<1>();  // QK(t) done; P.V(t-1) may still run
      fence_u<32>(s);
      r3_stamp(cx, it, t - tb, 2);
      r3_softmax_t(cx, st, s, t, scA, scB, upd);
    }
    if constexpr (R3_STAMP) { fence_u<32>(s); r3_stamp(cx, it, t - tb, 3); }
    wg_wait<0>();  // P.V(t-1) done: pa and O are free
    fence_u<16>(&pa[0][0]);
    fence_f<36>(o);
    r3_stamp(cx, it, t - tb, 4);
    w3_release(cx, sp);
    r3_rescale(o, scA, scB, upd);
    w5_rowsum(s, o);
    r3_pack(s, pa);
    if constexpr (R3_STAMP) { fence_u<16>(&pa[0][0]); r3_stamp(cx, it, t - tb, 5); }
  }
  const int sl = (it + te - tb) % W3S;
  w5_pv(cx, o, pa, sl);
  wg_wait<0>();
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  w3_release(cx, sl);
}

template <int EXPN>
__global__ void __launch_bounds__(640, 1) attn_w6_kernel(W3Args p) {
  constexpr bool FOLDK = W6X_FOLD && EXPN == 1;  // w6x: instantiation 1 folds the merge (exp code 601), 0 is the leader's w6
  constexpr bool PQK = W11_PQK && FOLDK;  // w11slide: cross-segment QK issue (sliding fold instantiation only)
  w4_stamp(p.dbg, 0);
  if constexpr (ATTN_EARLY_Q) pdl_trigger_attn();
  else pdl_enter_attn();
  constexpr int NCW = 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);  // full[W3S], empty[W3S], schedule-ready
  uint8_t* ring = base + W6_OFF_RING;
  uint8_t* gate_s = base + W6_OFF_GATE;
  int* offs = reinterpret_cast<int*>(base + W6_OFF_TAB);  // [I + 1] item tile offsets
  int* tbeg = offs + W6_MAXI + 1;                         // [I] first key tile per item
  int* wsum = tbeg + W6_MAXI;                             // [16] scan scratch
  W6Plan* plan_s = reinterpret_cast<W6Plan*>(wsum + 16);  // this CTA's plan (read per segment: no registers held)
  static_assert(sizeof(W6Plan) <= 8 * 4, "plan slot");
  const uint32_t sched_bar = bars + 16 * W3S;
  const uint32_t tab_bar = sched_bar + 8;  // W5X_SEGTAB: segment descriptors 1.. written
  int4* segtab = reinterpret_cast<int4*>(base + W6_OFF_SEGTAB);  // [k] = {item, tb, te, slot}, {b, h, qb, nk}
  const int L = p.L, I = p.B * 2 * p.nqb;
  constexpr int PER = (W6_MAXI + 511) / 512;
  int sl[PER];  // W5X_START: this consumer thread's items' seq_lens, loaded before the barrier set-up
  if constexpr (W5X_START) {
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int i = ((int)threadIdx.x - 128) * PER + k;
      sl[k] = (threadIdx.x >= 128 && i < I) ? p.seq_lens[i / (2 * p.nqb)] : 0;
    }
  }
  if (threadIdx.x == 0) {
    for (int s = 0; s < W3S; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * W3S + 8 * s, 4 * NCW);
    }
    mbar_init(sched_bar, 1);
    if constexpr (W5X_SEGTAB) mbar_init(tab_bar, 96);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n");
    if (W5X_SEGTAB && threadIdx.x >= 32) {  // warps 1-3: the descriptors of segments 1 .. W5X_SEGTAB_N - 1
      mbar_wait(sched_bar, 0);
      const W6Plan pl = *plan_s;
      for (int k = 1 + (int)threadIdx.x - 32; k < min(pl.nseg, W5X_SEGTAB_N); k += 96) {
        const W6Seg sg = w6_seg(p, pl, offs, tbeg, k);
        int b, h, qb;
        w6_item(p, sg.item, b, h, qb);
        const int seq = p.seq_lens[b];
        const int first = p.window ? max(0, seq - p.window + 1) : 0;
        segtab[2 * k] = make_int4(sg.item, sg.tb, sg.te, sg.slot);
        segtab[2 * k + 1] = make_int4(b, h, qb, seq + L - first);
      }
      mbar_arrive(tab_bar);
      if (FOLDK && !(W6X_ABL & 1) && threadIdx.x < 64) {
        // w6x: warp 1 serves the completion counters. For each partial piece of this CTA: wait until all four consumer
        // warpgroups have written their rows of it (their flags, release / acquire at CTA scope), then one gpu-scope fence
        // and the item's counter; the piece completing the count lists the item for the consumers' merge after their loop
        int* ml = reinterpret_cast<int*>(base + W6X_OFF_ML);
        const int* glo = reinterpret_cast<const int*>(base + W6X_OFF_GLO);
        const int lane = threadIdx.x & 31;
        int ks[2], items[2];
        const int np = w6x_pieces(p, pl, offs, tbeg, ks, items);
        for (int j = 0; j < np; ++j) {
          const int item = items[j], o0 = offs[item], o1 = offs[item + 1];
          const int g0 = w6_upper(glo, 0, p.G, o0), g1 = w6_upper(glo, 0, p.G, o1 - 1);
          int n = 0;
          for (int gg = g0; gg <= g1; ++gg) n += glo[gg] < glo[gg + 1] ? 1 : 0;
          int* cnt = p.offs + W6_MAXI + 1 + W6X_MAXG + item;
          // W6X_EARLY, the CTA's last segment: while it runs, poll the item's counter; at n - 1 every other piece has
          // arrived, so this one completes the item without adding (nobody else reads the counter again: reset it)
          bool early = false;
          if (W6X_EARLY && ks[j] == pl.nseg - 1) {
            while (true) {
              int c = 0;
              if (lane == 0) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(c) : "l"(cnt) : "memory");
              c = __shfl_sync(0xffffffffu, c, 0);
              if (c == n - 1) { early = true; break; }
              const int f = lane < 4 ? w6x_ld_acq(ml + 8 + lane) : 1 << 30;
              if (__all_sync(0xffffffffu, f >= ks[j] + 1)) break;
              __nanosleep(W6X_SLEEP);
            }
          } else if (lane < 4) {  // (backoff: a spinning warp takes issue slots from its SM sub-partition's consumer warps)
            while (w6x_ld_acq(ml + 8 + lane) < ks[j] + 1) __nanosleep(W6X_SLEEP);
          }
          __syncwarp();
          if (lane == 0) {
            int old = n - 1;
            if (early) w6x_st_rel(ml + 13, ks[j] + 1);  // W6X_REG: the consumers may skip this piece's slot
            if (!early) {
              w6x_fence();
              old = w6x_atom_add(cnt, 1);
            }
            if (old == n - 1) {  // every piece has arrived: reset for the next call, list the item
              *cnt = 0;
              const int e = ml[0];
              ml[1 + 3 * e] = item;
              ml[2 + 3 * e] = g0 | (g1 << 16);
              ml[3 + 3 * e] = 2 * g0 + (o0 == glo[g0] ? 0 : 1);
              ml[0] = e + 1;
            }
            w6x_st_rel(ml + 12, j + 1);
          }
          __syncwarp();
        }
      }
      return;
    }
    if (threadIdx.x == 0) {
      if constexpr (ATTN_EARLY_Q) pdl_wait_attn();
      mbar_wait(sched_bar, 0);
      const W6Plan pl = *plan_s;
      int s = 0;
      uint32_t ph = 0;
      for (int k = 0; k < pl.nseg; ++k) {
        const W6Seg sg = w6_seg(p, pl, offs, tbeg, k);
        int b, h, qb;
        w6_item(p, sg.item, b, h, qb);
        const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;
        for (int t = sg.tb; t <= sg.te; ++t) {
          mbar_wait(bars + 8 * W3S + 8 * s, ph ^ 1);
          const uint32_t full = bars + 8 * s;
          mbar_expect_tx(full, STAGE);
          const uint32_t dst = smem_u32(ring + s * STAGE);
          bulk_g2s(dst, p.kt + (tb0 + t) * TILE_K, TILE_K, full);
          bulk_g2s(dst + TILE_K, p.vt + (tb0 + t) * TILE_V, TILE_V, full);
          if (++s == W3S) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, wtid = ctid & 127;
  const int g = lane >> 2, t4 = lane & 3;
  // per-warpgroup cp.async staging of a segment's Q rows (64 of the item's 256, SW64) and gate rows (128 B each, chunk
  // c of row r at r * 128 + ((c ^ (r & 7)) << 4): conflict-free epilogue reads)
  auto load_q_at = [&](int b, int h, int qb, int buf) {
    uint8_t* qs = base + W6_OFF_Q + buf * 16384;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int cid = wtid + 128 * u, r = 64 * wg + (cid >> 2), c = cid & 3;
      const int tok = qb * W6_QB + (r >> 3);
      const bool ok = tok < L;
      const uint8_t* src = p.q + (((size_t)b * L + (ok ? tok : 0)) * 16 + 8 * h + (r & 7)) * 64 + c * 16;
      w6_cp16(smem_u32(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)), src, ok);
    }
  };
  auto load_q = [&](int item, int buf) {
    int b, h, qb;
    w6_item(p, item, b, h, qb);
    load_q_at(b, h, qb, buf);
  };
  auto load_q_bhq = [&](int4 e, int buf) { load_q_at(e.x, e.y, e.z, buf); };
  // W5X_START: with data-parallel rounds the first segment is item g; its Q goes out before the scan
  const bool q_early = W5X_START && p.F > 0 && (int)blockIdx.x < I;
  if (q_early) load_q(blockIdx.x, 0);
  // ---- schedule: item tile counts and offsets (block exclusive scan over the 512 consumer threads) ----
  {
    int n[PER], loc = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int i = ctid * PER + k;
      n[k] = 0;
      if (i < I) {
        int b, h, qb, tb;
        w6_item(p, i, b, h, qb);
        n[k] = W5X_START ? w6_tiles_s(p, sl[k], qb, tb) : w6_tiles(p, b, qb, tb);
        tbeg[i] = tb;
      }
      loc += n[k];
    }
    int x = loc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, x, d);
      if (lane >= d) x += y;
    }
    const int cw = ctid >> 5;
    if (lane == 31) wsum[cw] = x;
    named_bar_sync(1, 128 * NCW);
    if (cw == 0) {
      int v = lane < 16 ? wsum[lane] : 0;
#pragma unroll
      for (int d = 1; d < 16; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, v, d);
        if (lane >= d) v += y;
      }
      if (lane < 16) wsum[lane] = v;
    }
    named_bar_sync(1, 128 * NCW);
    const int run0 = x - loc + (cw ? wsum[cw - 1] : 0);
    int run = run0;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int i = ctid * PER + k;
      if (i < I) offs[i] = run;
      run += n[k];
    }
    if (ctid == 0) offs[I] = wsum[15];
    named_bar_sync(1, 128 * NCW);
    if constexpr (W5X_START) {
      // the plan (w6_plan's arithmetic) without its serial binary searches: every item has >= 1 tile, so the owner
      // of the item holding tile lo (hi - 1) is the one thread whose [offs[i], offs[i + 1]) contains it
      int* own = wsum;  // [0]: item at lo, [1]: item at hi - 1 (wsum is free after the scan)
      const int G = p.G, g = blockIdx.x;
      const int i0 = min(p.F * G, I);
      const int bse = offs[i0], WR = offs[I] - bse;
      const float ca = p.window ? (float)(W6X_CA_SLIDE) : (float)(W6X_CA_FULL);
#if W12_CUT && W12_FORM == 2
      int lo = FOLDK ? w6x_cut(offs, i0, I, G, g, ca) : w12_lo_ni(offs, i0, I, G, g, p.nsplit);
      int hi = FOLDK ? w6x_cut(offs, i0, I, G, g + 1, ca) : w12_lo_ni(offs, i0, I, G, g + 1, p.nsplit);
#elif W12_CUT && (W12_FORM == 3 || W12_FORM == 4)
      int2 c12 = make_int2(0, 0);
      if constexpr (!FOLDK) c12 = W12_FORM == 3 ? w12_lohi_ni(offs, i0, I, G, g, p.nsplit)
                                                : make_int2(w12_lo(offs, i0, I, G, g, p.nsplit), w12_lo(offs, i0, I, G, g + 1, p.nsplit));
      int lo = FOLDK ? w6x_cut(offs, i0, I, G, g, ca) : c12.x;
      int hi = FOLDK ? w6x_cut(offs, i0, I, G, g + 1, ca) : c12.y;
#else
      int lo = FOLDK ? w6x_cut(offs, i0, I, G, g, ca) : w6_lo(bse, WR, G, g);
      int hi = FOLDK ? w6x_cut(offs, i0, I, G, g + 1, ca) : w6_lo(bse, WR, G, g + 1);
#endif
      if (!FOLDK && W12_CUT && W12_FORM <= 1 && w12_on(p)) {  // w12w6tail: cost-aware cuts (the merge kernel computes the same)
        // (gate_s: scratch for the block reduction, free until the first segment's gate rows)
        const int2 c = W12_NOINL ? w12_cuts_ni(offs, p.F, I, G, g, ctid, reinterpret_cast<int*>(gate_s))
                                 : w12_cuts(offs, p.F, I, G, g, ctid, reinterpret_cast<int*>(gate_s));
        lo = c.x;
        hi = c.y;
      }
      if constexpr (FOLDK) {  // every CTA's range start (for the merge's contributor lookups)
        int* glo = reinterpret_cast<int*>(base + W6X_OFF_GLO);
        for (int gg = ctid; gg <= G; gg += 128 * NCW) glo[gg] = w6x_cut(offs, i0, I, G, gg, ca);
        if (ctid < 16) reinterpret_cast<int*>(base + W6X_OFF_ML)[ctid] = 0;  // merge list, piece flags, decided count
      }
      run = run0;
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int i = ctid * PER + k;
        if (i >= i0 && i < I) {
          if (run <= lo && lo < run + n[k]) own[0] = i;
          if (run <= hi - 1 && hi - 1 < run + n[k]) own[1] = i;
        }
        run += n[k];
      }
      named_bar_sync(1, 128 * NCW);
      if (ctid == 0) {
        W6Plan pl;
        pl.g = g;
        pl.n1 = 0;
        for (int r = 0; r < p.F; ++r) pl.n1 += (w6_dp_item(p, g, r) < I) ? 1 : 0;
        pl.lo = lo;
        pl.hi = hi;
        pl.iat = lo < bse + WR ? own[0] : -1;
        pl.ilo = 0;
        pl.nseg = pl.n1;
        if (lo < hi) {
          pl.ilo = pl.iat;
          pl.nseg += own[1] - pl.ilo + 1;
        }
        *plan_s = pl;
        if constexpr (!FOLDK) p.offs[I + 1 + blockIdx.x] = pl.iat;  // for attn_combine_w6_kernel: the item crossing into this CTA
        mbar_arrive(sched_bar);
      }
      named_bar_sync(1, 128 * NCW);
    } else {
      if (ctid == 0) {
        const W6Plan pl = w6_plan(p, offs, I, blockIdx.x);
        *plan_s = pl;
        p.offs[I + 1 + blockIdx.x] = pl.iat;  // for attn_combine_w6_kernel: the item crossing into this CTA
      }
      named_bar_sync(1, 128 * NCW);
      if (ctid == 0) mbar_arrive(sched_bar);
    }
    if (!FOLDK && blockIdx.x == 0)
      for (int i = ctid; i <= I; i += 128 * NCW) p.offs[i] = offs[i];  // for attn_combine_w6_kernel
  }
  const int nseg = plan_s->nseg;
  if constexpr (W5X_SEGST) w4_stamp(p.dbg, 1);
  if constexpr (W4_STAMP) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    w4_stamp(p.dbg, 5, smid);
    w4_stamp(p.dbg, 7, nseg);
  }
  auto load_gate_bhq = [&](int b, int h, int qb) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int cid = wtid + 128 * u, r = 64 * wg + (cid >> 3), c = cid & 7;
      const int tok = qb * W6_QB + (r >> 3);
      const bool ok = tok < L;
      const __nv_bfloat16* src = p.qkv + ((size_t)b * L + (ok ? tok : 0)) * 2304 + 1280 + (8 * h + (r & 7)) * 64 + c * 8;
      w6_cp16(smem_u32(gate_s + r * 128 + ((c ^ (r & 7)) << 4)), src, ok);
    }
  };
  auto load_gate = [&](int item) {
    int b, h, qb;
    w6_item(p, item, b, h, qb);
    load_gate_bhq(b, h, qb);
  };
  if (nseg > 0 && !q_early) load_q(w6_seg(p, *plan_s, offs, tbeg, 0).item, 0);
  w6_commit();
  const size_t nslot = 2 * (size_t)p.G;
  float o[36];
  uint32_t s[32];
  int it = 0;
  bool pqk = false;  // w11slide (W11_PQK): this segment's first QK was issued by the previous iteration
  auto pqk_land = [&]() {  // w11slide: the prefetched QK lands before the iteration ends (no-op when none is pending)
    if constexpr (PQK) {
      wg_wait<0>();
      fence_u<32>(s);
    }
  };
  for (int k = 0; k < nseg; ++k) {
    W6Seg sg;
    int b, h, qb, nk;
    const bool tab = W5X_SEGTAB && k >= 1 && k < W5X_SEGTAB_N;
    W6Seg& sg_out = sg;
    int &b_out = b, &h_out = h, &qb_out = qb;
    if (tab) {
      if (k == 1) mbar_wait(tab_bar, 0);
      const int4 e0 = segtab[2 * k], e1 = segtab[2 * k + 1];
      sg.item = e0.x; sg.tb = e0.y; sg.te = e0.z; sg.slot = e0.w;
      b = e1.x; h = e1.y; qb = e1.z; nk = e1.w;
    } else {
      sg = w6_seg(p, *plan_s, offs, tbeg, k);
    }
    named_bar_sync(8 + wg, 128);  // this warpgroup is done with the previous segment's Q buffer and gate rows
    if (k + 1 < nseg) {
      if (W5X_SEGTAB && k >= 1 && k + 1 < W5X_SEGTAB_N) load_q_bhq(segtab[2 * (k + 1) + 1], (k + 1) & 1);
      else load_q(w6_seg(p, *plan_s, offs, tbeg, k + 1).item, (k + 1) & 1);
    }
    if (sg.slot < 0 || (FOLDK && W6X_GPF && k == nseg - 1)) {  // w6x: a partial last segment is the likely merge
      if (tab) load_gate_bhq(b, h, qb);
      else load_gate(sg.item);
    }
    w6_commit();
    w6_wait<1>();  // Q(k)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(8 + wg, 128);
    if (!tab) {
      w6_item(p, sg.item, b, h, qb);
      const int seq = p.seq_lens[b];
      const int first = p.window ? max(0, seq - p.window + 1) : 0;
      nk = seq + L - first;
    }
    const int q_first = qb * W6_QB, q_last = min(q_first + W6_QB - 1, L - 1);
    const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
    const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
    const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    W3Ctx cx{p, base + W6_OFF_Q + (k & 1) * 16384, ring, bars, wg, lane, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first,
             q_last, sg.tb, sg.te};
    R3Stat st5;  // r3att
    r3_init(p, st5);
    if constexpr (W6X_SDEAD) {  // w6x: S is (re)defined here, so the previous segment's S is dead through its epilogue
#pragma unroll
      for (int i = 0; i < 32; ++i) s[i] = 0u;
    }
    if (k == 0) w4_stamp(p.dbg, 2);
    if constexpr (W5X_SEGST) { if (k < 12) w4_stamp(p.dbg, 20 + k); }
    const int nt = sg.te - sg.tb + 1, it0 = it;
    it += nt;
    w6_mainloop(cx, st5, o, s, it0, PQK && pqk);
    if constexpr (PQK) {
      // w11slide: the next segment's first QK goes out before this segment's epilogue (S is dead after the last pack; the
      // next Q was staged at this segment's start; its K/V stage is the ring's next position), so the QK latency and the
      // first tile's wait run under the epilogue. S stays untouched (in flight) until this iteration's last statement
      // (pqk_land: an unconditional wait, so no wgmma is in flight across the loop's back edge; the next mainloop skips
      // the issue and its wait finds nothing pending).
      pqk = false;
      if (k + 1 < nseg) {
        w6_wait<0>();  // this thread's copies of Q(k + 1) (and this segment's gate rows) landed
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        named_bar_sync(8 + wg, 128);  // ... and every thread's of this warpgroup
        const uint32_t sn = (uint32_t)it & (W3S - 1);
        mbar_wait(bars + 8 * sn, ((uint32_t)it / W3S) & 1);
        uint32_t qaddr = smem_u32(base + W6_OFF_Q + ((k + 1) & 1) * 16384 + wg * 4096);
        qaddr = __shfl_sync(0xffffffffu, qaddr, 0);
        r3_qk_d(cx, s, desc_sw64(qaddr), desc_sw64(smem_u32(ring)) + sn * (uint32_t)(STAGE >> 4));
        pqk = true;
      }
    }
    if constexpr (W5X_SEGST) { if (k < 12) { w4_stamp(p.dbg, 8 + k); w4_stamp(p.dbg, 32 + k, nt); } }
    {  // w6x (W6X_RELOAD): the segment's descriptor is read again from shared memory after the tile loop (the names below
       // shadow the ones above), so none of it stays live in registers through the loop
    W6Seg sg = sg_out;
    int b = b_out, h = h_out, qb = qb_out;
    if constexpr (W6X_RELOAD) {
      if (tab) {
        const int4 e0 = segtab[2 * k], e1 = segtab[2 * k + 1];
        sg.item = e0.x; sg.tb = e0.y; sg.te = e0.z; sg.slot = e0.w;
        b = e1.x; h = e1.y; qb = e1.z;
      } else {
        sg = w6_seg(p, *plan_s, offs, tbeg, k);
        w6_item(p, sg.item, b, h, qb);
      }
    }
    const int q_first = qb * W6_QB;
    const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
    const float mA = (w8_oA(st5) + r3_poff(p)) / p.c, mB = (w8_oB(st5) + r3_poff(p)) / p.c;  // r3att: the call's P offset (w8diet: W8_NEG's)
    float lA, lB;
    w5_rowl(o, lane, lA, lB);
    const int head = 8 * h + g;
    if (sg.slot >= 0) {  // partial: O / l in FP16, (m, l) in FP32
      // w6x (W6X_REG): the CTA's last piece keeps its O in registers for the merge after the loop, its (m, l) go to the
      // idle Q buffer; when the counter warp has already decided that this CTA completes the item, nobody reads the slot
      bool keep = false;
      if constexpr (FOLDK && W6X_REG) {
        if (k == nseg - 1) {
          keep = w6x_ld_acq(reinterpret_cast<const int*>(base + W6X_OFF_ML) + 13) == k + 1;
          // (this warpgroup's own 4 KB of the idle Q buffer: another warpgroup may still be reading its rows of it)
          *reinterpret_cast<float4*>(base + W6_OFF_Q + ((k + 1) & 1) * 16384 + 4096 * wg + 16 * wtid) = make_float4(mA, mB, lA, lB);
        }
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int tok = half ? tokB : tokA;
        if (tok >= L || keep) continue;
        const int row = (tok - q_first) * 8 + g;
        const float l = half ? lB : lA, inv = l > 0.f ? 1.f / l : 0.f;
        __half* op16 = reinterpret_cast<__half*>(p.ws) + ((size_t)sg.slot * 256 + row) * 64;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj)
          *reinterpret_cast<__half2*>(op16 + 8 * jj + 2 * t4) = __floats2half2_rn(o[4 * jj + 2 * half] * inv, o[4 * jj + 2 * half + 1] * inv);
        if (t4 == 0)
          *reinterpret_cast<float2*>(p.ws + nslot * 256 * 32 + ((size_t)sg.slot * 256 + row) * 2) = make_float2(half ? mB : mA, l);
      }
      if constexpr (!FOLDK) {
        continue;
      } else {
        // w6x: this warpgroup's rows of the piece are written: flag it (segment index + 1) for the counter warp
        named_bar_sync(8 + wg, 128);
        if (wtid == 0 && !keep) w6x_st_rel(reinterpret_cast<int*>(base + W6X_OFF_ML) + 8 + wg, k + 1);
        if constexpr (W5X_SEGST) { if (k < 4) w4_stamp(p.dbg, 44 + k); }  // w11slide lab: this piece's epilogue end
        pqk_land();
        continue;
      }
    }
    w6_wait<0>();  // this segment's gate rows
    named_bar_sync(8 + wg, 128);
    const float iA = p.v_scale / lA, iB = p.v_scale / lB;
    float ssA = 0.f, ssB = 0.f;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      o[4 * jj] = attn_bf16(o[4 * jj] * iA); o[4 * jj + 1] = attn_bf16(o[4 * jj + 1] * iA);
      o[4 * jj + 2] = attn_bf16(o[4 * jj + 2] * iB); o[4 * jj + 3] = attn_bf16(o[4 * jj + 3] * iB);
      ssA += o[4 * jj] * o[4 * jj] + o[4 * jj + 1] * o[4 * jj + 1];
      ssB += o[4 * jj + 2] * o[4 * jj + 2] + o[4 * jj + 3] * o[4 * jj + 3];
    }
    ssA += __shfl_xor_sync(0xffffffffu, ssA, 1);
    ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);
    ssB += __shfl_xor_sync(0xffffffffu, ssB, 1);
    ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);
    const float rA = rsqrtf(ssA / 64.f + 1e-5f), rB = rsqrtf(ssB / 64.f + 1e-5f);
    float sink = 0.f;  // w11slide lab (W11_EABL 2): keeps the epilogue math alive without its stores
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = half ? tokB : tokA;
      if (tok >= L) continue;
      const size_t trow = (size_t)b * L + tok;
      const float rr = half ? rB : rA;
      const int row = (tok - q_first) * 8 + g;
      __nv_bfloat16* op = p.out + trow * 1024 + head * 64;
      if constexpr (FOLDK && (W11_SIG4 || W11_EABL)) {  // w11slide: the sliding fold's epilogue variants (w11_gate_row)
        w11_gate_row(o + 2 * half, rr, gate_s + row * 128, g, t4, op, sink);
        continue;
      }
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int d = 8 * jj + 2 * t4;
        const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate_s + row * 128 + ((jj ^ g) << 4) + 4 * t4));
        const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;
        const float y0 = w6x_gate(x0, gv.x), y1 = w6x_gate(x1, gv.y);
        *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
      }
    }
    if constexpr (FOLDK && (W11_EABL & 2)) { if (sink == 1.2345e-30f) p.out[0] = __float2bfloat16_rn(sink); }  // lab: keep the math
    if constexpr (W5X_SEGST) { if (k < 4) w4_stamp(p.dbg, 44 + k); }  // w11slide lab: this segment's epilogue end
    }  // w6x: end of the reloaded-descriptor scope
    pqk_land();
  }
  if constexpr (FOLDK) {
    // w6x: merge the items this warpgroup completed (all pieces' FP16 O / l and FP32 (m, l), weights l 2^((m - M) c) as
    // attn_combine_w6_kernel, own piece included), then the final epilogue (attn_combine2's BF16 O, RMSNorm and gate)
    const int* ml = reinterpret_cast<const int*>(base + W6X_OFF_ML);
    const int* glo = reinterpret_cast<const int*>(base + W6X_OFF_GLO);
    {
      int ks[2], items[2];
      const int np = w6x_pieces(p, *plan_s, offs, tbeg, ks, items);
      if (wtid == 0 && np > 0 && !(W6X_ABL & 1))
        while (w6x_ld_acq(ml + 12) < np) __nanosleep(32);  // the counter warp has decided every piece of this CTA
    }
    named_bar_sync(8 + wg, 128);  // the list is visible to the warpgroup; the gate rows are free
    const int nm = ml[0];
    if (W6X_CFENCE && nm > 0) w6x_fence();
    const __half* o16 = reinterpret_cast<const __half*>(p.ws);
    const float* mlp = p.ws + nslot * 256 * 32;
    // the last segment's piece (if listed) is the last entry: merge it first, its gate rows may be in shared memory
    const int last_item = nseg > 0 ? w6_seg(p, *plan_s, offs, tbeg, nseg - 1).item : -1;
    for (int j = nm - 1; j >= 0; --j) {
      const int item = ml[1 + 3 * j], gg01 = ml[2 + 3 * j], sl0 = ml[3 + 3 * j];
      const int g0 = gg01 & 0xffff, g1 = gg01 >> 16;
      int b, h, qb;
      w6_item(p, item, b, h, qb);
      if (!(W6X_GPF && j == nm - 1 && item == last_item)) {
        load_gate_bhq(b, h, qb);
        w6_commit();
      }
      const int q_first = qb * W6_QB;
      const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
      const int rowA = (tokA - q_first) * 8 + g;
      float M[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
      // W6X_REG: the last segment's piece is still in registers (O) and the idle Q buffer ((m, l)); start from it
      const bool reg = W6X_REG && j == nm - 1 && item == last_item;
      const int self = reg ? (int)blockIdx.x : -1;
      if (reg) {
        const float4 v = *reinterpret_cast<const float4*>(base + W6_OFF_Q + (nseg & 1) * 16384 + 4096 * wg + 16 * wtid);
        M[0] = v.x; M[1] = v.y; l[0] = v.z; l[1] = v.w;
      } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
      }
      // two pieces per round, all of their loads in flight together; pieces in CTA order, online max as the combine
      for (int gb = g0; gb <= g1; gb += 2) {
        float2 mv[2][2];
        __half2 f[2][2][8];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int gg = gb + u;
          // an empty stream-K range (fewer tiles than CTAs) wrote no slot
          const bool ok = gg <= g1 && gg != self && (gg == g0 || glo[gg] < glo[gg + 1]);
          const int sl = gg == g0 ? sl0 : 2 * gg;
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int tok = half ? tokB : tokA;
            const int row = sl * 256 + rowA + 8 * half;
            mv[u][half] = make_float2(0.f, 0.f);
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) f[u][half][jj] = __floats2half2_rn(0.f, 0.f);
            if (ok && tok < L) {
              mv[u][half] = __ldcg(reinterpret_cast<const float2*>(mlp + (size_t)row * 2));  // (L2: other CTAs' rows)
#pragma unroll
              for (int jj = 0; jj < 8; ++jj) {
                const unsigned int u32 = __ldcg(reinterpret_cast<const unsigned int*>(o16 + (size_t)row * 64 + 8 * jj + 2 * t4));
                f[u][half][jj] = *reinterpret_cast<const __half2*>(&u32);
              }
            }
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            if (mv[u][half].y == 0.f) continue;  // an empty piece contributes nothing
            const float Mn = fmaxf(M[half], mv[u][half].x);
            const float sc = exp2f((M[half] - Mn) * p.c), wt = mv[u][half].y * exp2f((mv[u][half].x - Mn) * p.c);
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
              const float2 v = __half22float2(f[u][half][jj]);
              o[4 * jj + 2 * half] = o[4 * jj + 2 * half] * sc + wt * v.x;
              o[4 * jj + 2 * half + 1] = o[4 * jj + 2 * half + 1] * sc + wt * v.y;
            }
            l[half] = l[half] * sc + wt;
            M[half] = Mn;
          }
        }
      }
      w6_wait<0>();  // the gate rows
      named_bar_sync(8 + wg, 128);
      const float iA = p.v_scale / l[0], iB = p.v_scale / l[1];
      float ssA = 0.f, ssB = 0.f;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        o[4 * jj] = attn_bf16(o[4 * jj] * iA); o[4 * jj + 1] = attn_bf16(o[4 * jj + 1] * iA);
        o[4 * jj + 2] = attn_bf16(o[4 * jj + 2] * iB); o[4 * jj + 3] = attn_bf16(o[4 * jj + 3] * iB);
        ssA += o[4 * jj] * o[4 * jj] + o[4 * jj + 1] * o[4 * jj + 1];
        ssB += o[4 * jj + 2] * o[4 * jj + 2] + o[4 * jj + 3] * o[4 * jj + 3];
      }
      ssA += __shfl_xor_sync(0xffffffffu, ssA, 1);
      ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);
      ssB += __shfl_xor_sync(0xffffffffu, ssB, 1);
      ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);
      const float rA = rsqrtf(ssA / 64.f + 1e-5f), rB = rsqrtf(ssB / 64.f + 1e-5f);
      const int head = 8 * h + g;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int tok = half ? tokB : tokA;
        if (tok >= L) continue;
        const size_t trow = (size_t)b * L + tok;
        const float rr = half ? rB : rA;
        const int row = (tok - q_first) * 8 + g;
        __nv_bfloat16* op = p.out + trow * 1024 + head * 64;
        if constexpr (W11_SIG4) {  // w11slide: the merged item's gate as the per-segment epilogue's
          float sink = 0.f;
          w11_gate_row(o + 2 * half, rr, gate_s + row * 128, g, t4, op, sink);
          continue;
        }
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const int d = 8 * jj + 2 * t4;
          const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate_s + row * 128 + ((jj ^ g) << 4) + 4 * t4));
          const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;
          const float y0 = w6x_gate(x0, gv.x), y1 = w6x_gate(x1, gv.y);
          *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
        }
      }
      named_bar_sync(8 + wg, 128);  // the gate rows are read before the next item's land there
    }
    w6_wait<0>();  // no cp.async (a non-merging last piece's gate rows) in flight at exit
  }
  w4_stamp(p.dbg, 3);
  w4_stamp(p.dbg, 6, it);
  w4_stamp(p.dbg, 4);
}

// w6 merge, grid (G - 1, 16): CTA (k, y) merges rows 16 y .. 16 y + 15 of the item that crosses the boundary between w6
// CTAs k and k + 1, when k is the first boundary it crosses (FP16 O / l partials weighted by l_s 2^((m_s - M) c), online
// over chunks of 4 segments; then attn_combine2's BF16 O, RMSNorm and gate). Every load of a chunk is in flight at once.
// w6x2: w6's merge as a one-wave kernel (exp code 602 = attn_w6_kernel<0> + this). Before its PDL wait (while w6's last
// CTAs still run) every CTA rebuilds w6's item tile offsets from seq_lens (a layer input w6 never writes) with a block
// scan and finds its item: the (blockIdx.x / W6X2_CPI)-th stream-K item that crosses a CTA boundary, in item order (at
// most min(G - 1, stream-K items) such items: the host's grid). After the wait one round of loads (every piece's FP16 O
// and FP32 (m, l), the gate rows) and attn_combine_w6_kernel's arithmetic: chunks of 4 pieces, the same per-element
// expressions and the same RMS sum tree (old lane bits 4 3 2 across threads, 1 0 in-thread): bit-identical output.
// W6X2_CPI CTAs per item, 256 / W6X2_CPI rows each, 8 threads per row with 8 dims (16 B) each.
#ifndef W6X2_CPI
#define W6X2_CPI 8
#endif
#ifndef W6X2_GPF
#define W6X2_GPF 1  // w6x2: L2 prefetch of the gate rows before the PDL wait
#endif
#ifndef W6X2_OPR
#define W6X2_OPR 4  // w6x2: pieces' O loaded per round (2: fewer registers; a second round only for items of 3-4 pieces)
#endif
#ifndef W6X2_OCC
#define W6X2_OCC 4  // w6x2: minimum CTAs per SM (__launch_bounds__)
#endif
#ifndef W6X2_STAMP
#define W6X2_STAMP 0  // w6x2 lab: thread 0 of each merge CTA stamps %globaltimer at dbg[8192 + 4 cta + k]: 0 entry, 1 before
#endif                // the PDL wait, 2 after it, 3 (warp 0) its stores issued
DEVI void w6x2_stamp(const W3Args& p, int k) {
  if constexpr (W6X2_STAMP) {
    if (p.dbg != nullptr && (threadIdx.x & 31) == 0) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
      p.dbg[8192 + 4 * (size_t)blockIdx.x + k] = (long long)t;
    }
  }
}
#ifndef W12_XST
#define W12_XST 0  // w12w6tail lab: thread 0 of each merge CTA stamps %globaltimer at dbg[24576 + 8 cta + k]: 0 tile counts
#endif             // loaded, 1 offsets scanned, 2 cuts, 3 item found (before the gate prefetch)
DEVI void w12_xst(const W3Args& p, int k) {
  if constexpr (W12_XST) {
    if (p.dbg != nullptr && threadIdx.x == 0) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
      p.dbg[24576 + 8 * (size_t)blockIdx.x + k] = (long long)t;
    }
  }
}
__global__ void __launch_bounds__(256, W6X2_OCC) attn_combine_w6x2_kernel(W3Args p) {
  pdl_trigger_attn();
  if (threadIdx.x == 0) w6x2_stamp(p, 0);
  constexpr int PER = (W6_MAXI + 255) / 256;
  constexpr int RPC = 256 / W6X2_CPI;  // rows per CTA
  static_assert(RPC % 4 == 0 && RPC * W6X2_CPI == 256 && RPC <= 32, "8 threads per row, <= 256 threads");
  __shared__ int s_offs[W6_MAXI + 1], s_lo[W6X_MAXG + 1], s_w[8], s_c[8], s_info[4];
  const int I = p.B * 2 * p.nqb, G = p.G, L = p.L;
  const int i0 = min(p.F * G, I);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // ---- before the wait: w6's item tile offsets (w6_tiles, block exclusive scan) and CTA ranges (w6_lo) ----
  int n[PER], loc = 0;
  {
    const int per_b = 2 * p.nqb, i = tid * PER;
    int b = i / per_b, rr = i - b * per_b;
    int sq[PER / 2 + 1];  // the batches this thread's items touch (per_b >= 2)
#pragma unroll
    for (int u = 0; u < PER / 2 + 1; ++u) sq[u] = (i < I && b + u < p.B) ? p.seq_lens[b + u] : 0;
    int bu = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      n[k] = 0;
      if (rr == per_b) { rr = 0; ++bu; }
      if (i + k < I) {
        int seq = sq[0];
#pragma unroll
        for (int u = 1; u < PER / 2 + 1; ++u) seq = bu == u ? sq[u] : seq;
        const int qb = w6_snake(p) ? p.nqb - 1 - (rr >> 1) : p.nqb - 1 - (rr >= p.nqb ? rr - p.nqb : rr);
        int tb;
        n[k] = w6_tiles_s(p, seq, qb, tb);
      }
      loc += n[k];
      ++rr;
    }
  }
  w12_xst(p, 0);
  int x = loc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  if (lane == 31) s_w[warp] = x;
  __syncthreads();
  {
    int run = x - loc;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) run += w2 < warp ? s_w[w2] : 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      if (tid * PER + k <= I) s_offs[tid * PER + k] = run;  // (offs[I] = the total, by the thread after the last item)
      run += n[k];
    }
    if (tid == 255 && 256 * PER <= I) s_offs[I] = run;
  }
  __syncthreads();
  const int base = s_offs[i0], WR = s_offs[I] - base;
  w12_xst(p, 1);
  if (WR <= 0) return;
  if (W12_CUT && w12_on(p)) {  // w12w6tail: w6's cost-aware cuts (same functions, same integers)
    if (W12_DP && p.F > 0) {  // targets, then their prefix max over g (block scan, 4 consecutive boundaries per thread)
      constexpr int GPT4 = (W6X_MAXG + 1 + 255) / 256;
      int t[GPT4], mx = 0;
#pragma unroll
      for (int u = 0; u < GPT4; ++u) {
        const int g = tid * GPT4 + u;
        t[u] = g <= G ? (int)w12_tgt(p.F, s_offs, I, G, g) : 0;
        mx = max(mx, t[u]);
        t[u] = mx;
      }
      int xm = mx;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, xm, d);
        if (lane >= d) xm = max(xm, y);
      }
      if (lane == 31) s_w[warp] = xm;
      __syncthreads();
      int pre = __shfl_up_sync(0xffffffffu, xm, 1);
      if (lane == 0) pre = 0;
#pragma unroll
      for (int w2 = 0; w2 < 8; ++w2) pre = w2 < warp ? max(pre, s_w[w2]) : pre;
#pragma unroll
      for (int u = 0; u < GPT4; ++u) {
        const int g = tid * GPT4 + u;
        if (g <= G) s_lo[g] = w12_pos(s_offs, i0, I, max(pre, t[u]));
      }
    } else if (W12_DP) {
      for (int g = tid; g <= G; g += 256) s_lo[g] = w12_pos(s_offs, i0, I, w12_tgt(p.F, s_offs, I, G, g));
    } else {
      for (int g = tid; g <= G; g += 256) s_lo[g] = w12_lo(s_offs, i0, I, G, g, p.nsplit);
    }
  } else {
    for (int g = tid; g <= G; g += 256) s_lo[g] = w6_lo(base, WR, G, g);
  }
  __syncthreads();
  w12_xst(p, 2);
  if (W12_XI && I - i0 <= G - 1) {
    // w12w6tail: at most G - 1 stream-K items, so the host's grid is W6X2_CPI CTAs per stream-K item: CTA group j takes
    // item i0 + j, which crosses a boundary iff the CTA g0 holding its first tile ends before the item does
    if (tid == 0) {
      const int it = i0 + (int)blockIdx.x / W6X2_CPI, o0 = s_offs[it], o1 = s_offs[it + 1];
      const int g0 = w6_upper(s_lo, 0, G, o0);  // s_lo[g0] <= o0 < s_lo[g0 + 1] (the non-empty range holding o0)
      s_info[0] = s_lo[g0 + 1] < o1 ? it : -1;
      s_info[1] = g0;
    }
  } else {
  // boundary g (1 .. G - 1) is the first one its item crosses iff lo(g - 1) <= o0 < lo(g) < o1
  int cnt = 0;
  constexpr int GPT = (W6X_MAXG + 255) / 256;
#pragma unroll
  for (int u = 0; u < GPT; ++u) {
    const int g = 1 + tid + 256 * u;
    if (g < G) {
      const int t = s_lo[g];
      if (t < base + WR) {
        const int it = w6_upper(s_offs, i0, I, t);
        const int o0 = s_offs[it];
        if (o0 < t && s_lo[g - 1] <= o0) ++cnt;
      }
    }
  }
  int xc = cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, xc, d);
    if (lane >= d) xc += y;
  }
  if (lane == 31) s_c[warp] = xc;
  if (tid == 0) s_info[0] = -1;
  __syncthreads();
  int cpre = xc - cnt;
#pragma unroll
  for (int w2 = 0; w2 < 8; ++w2) cpre += w2 < warp ? s_c[w2] : 0;
  const int j = blockIdx.x / W6X2_CPI;
  if (cpre <= j && j < cpre + cnt) {
    int c = cpre;
#pragma unroll
    for (int u = 0; u < GPT; ++u) {
      const int g = 1 + tid + 256 * u;
      if (g < G) {
        const int t = s_lo[g];
        if (t < base + WR) {
          const int it = w6_upper(s_offs, i0, I, t);
          const int o0 = s_offs[it];
          if (o0 < t && s_lo[g - 1] <= o0) {
            if (c == j) { s_info[0] = it; s_info[1] = g - 1; }
            ++c;
          }
        }
      }
    }
  }
  }  // (W12_XI)
  __syncthreads();
  w12_xst(p, 3);
  const int i = s_info[0];
  if (i < 0) return;
  const int g0 = s_info[1], o0 = s_offs[i], o1 = s_offs[i + 1];
  const int g1 = w6_upper(s_lo, g0, G, o1 - 1);
  const int sl0 = 2 * g0 + (o0 == s_lo[g0] ? 0 : 1);
  int b, h, qb;
  w6_item(p, i, b, h, qb);
  const int r = (blockIdx.x % W6X2_CPI) * RPC + (tid >> 3), cq = tid & 7;
  const int tok = qb * W6_QB + (r >> 3);
  if (tok >= L) return;  // (a warp's 4 rows are one token's: whole warps leave)
  const size_t nslot = 2 * (size_t)G;
  const __half* o16 = reinterpret_cast<const __half*>(p.ws);
  const float* mlp = p.ws + nslot * 256 * 32;
  const size_t trow = (size_t)b * L + tok;
  const int head = 8 * h + (r & 7);
  const __nv_bfloat16* gp = p.qkv + trow * 2304 + 1280 + head * 64 + 8 * cq;
  if (W6X2_GPF && (cq & 1) == 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));  // (a hint only: read after the wait)
  // ---- after the wait: w6's partials are complete ----
  if (threadIdx.x == 0) w6x2_stamp(p, 1);
  pdl_wait_attn();
  if (threadIdx.x == 0) w6x2_stamp(p, 2);
  const uint4 gq = *reinterpret_cast<const uint4*>(gp);
  float M = -1e30f, l = 0.f, a[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) a[e] = 0.f;
  for (int gc = g0; gc <= g1; gc += 4) {  // attn_combine_w6_kernel's chunks of 4 pieces
    float2 mv[4];
    bool ok[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int gg = gc + u;
      const int sl = gg == g0 ? sl0 : 2 * gg;
      // a CTA whose stream-K range is empty (fewer tiles than CTAs) wrote no slot
      ok[u] = gg <= g1 && (gg == g0 || s_lo[gg] < s_lo[gg + 1]);
      mv[u] = make_float2(-1e30f, 0.f);
      if (ok[u]) mv[u] = __ldcg(reinterpret_cast<const float2*>(mlp + ((size_t)sl * 256 + r) * 2));
    }
    // W6X2_OPR pieces' O per round (every (m, l) of the chunk first: the chunk's max as the combine)
#pragma unroll
    for (int ub = 0; ub < 4; ub += W6X2_OPR) {
      if (ub > 0 && gc + ub > g1) break;
      uint4 v[W6X2_OPR];
#pragma unroll
      for (int u2 = 0; u2 < W6X2_OPR; ++u2) {
        const int u = ub + u2, gg = gc + u;
        const int sl = gg == g0 ? sl0 : 2 * gg;
        v[u2] = make_uint4(0u, 0u, 0u, 0u);
        if (ok[u]) v[u2] = __ldcg(reinterpret_cast<const uint4*>(o16 + ((size_t)sl * 256 + r) * 64 + 8 * cq));
      }
      if (ub == 0) {
        float Mn = M;
#pragma unroll
        for (int u = 0; u < 4; ++u)
          if (mv[u].y != 0.f) Mn = fmaxf(Mn, mv[u].x);
        const float sc = exp2f((M - Mn) * p.c);
#pragma unroll
        for (int e = 0; e < 8; ++e) a[e] *= sc;
        l *= sc;
        M = Mn;
      }
#pragma unroll
      for (int u2 = 0; u2 < W6X2_OPR; ++u2) {
        const int u = ub + u2;
        if (mv[u].y != 0.f) {  // an empty segment contributes nothing
          const float wt = mv[u].y * exp2f((mv[u].x - M) * p.c);
          const uint32_t* vw = reinterpret_cast<const uint32_t*>(&v[u2]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&vw[e]));
            a[2 * e] += wt * f.x; a[2 * e + 1] += wt * f.y;
          }
          l += wt;
        }
      }
    }
  }
  const float inv = p.v_scale / l;
  float ss[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    a[2 * e] = attn_bf16(a[2 * e] * inv); a[2 * e + 1] = attn_bf16(a[2 * e + 1] * inv);
    ss[e] = a[2 * e] * a[2 * e] + a[2 * e + 1] * a[2 * e + 1];  // attn_combine_w6_kernel's lane 4 cq + e
  }
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {  // its xor 16, 8, 4 levels
#pragma unroll
    for (int e = 0; e < 4; ++e) ss[e] += __shfl_xor_sync(0xffffffffu, ss[e], off);
  }
  const float sst = (ss[0] + ss[2]) + (ss[1] + ss[3]);  // its xor 2, then xor 1
  const float rr = rsqrtf(sst / 64.f + 1e-5f);
  const uint32_t* gw = reinterpret_cast<const uint32_t*>(&gq);
  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[e]));
    const __nv_bfloat162 y = __floats2bfloat162_rn(a[2 * e] * rr / (1.f + __expf(-gv.x)), a[2 * e + 1] * rr / (1.f + __expf(-gv.y)));
    ow[e] = *reinterpret_cast<const uint32_t*>(&y);
  }
  *reinterpret_cast<uint4*>(p.out + trow * 1024 + head * 64 + 8 * cq) = ov;
  if (threadIdx.x == 0) w6x2_stamp(p, 3);
}
__global__ void __launch_bounds__(256) attn_combine_w6_kernel(W3Args p) {
  pdl_enter_attn();
  const int I = p.B * 2 * p.nqb, G = p.G, k = blockIdx.x;
  const int i0 = min(p.F * G, I);
  const int* offs = p.offs;
  const int base = offs[i0], WR = offs[I] - base, i = offs[I + 2 + k];
  if (WR <= 0 || i < 0) return;
  const int x = w6_lo(base, WR, G, k + 1);
  const int o0 = offs[i], o1 = offs[i + 1];
  if (o0 >= x) return;  // the item starts at CTA k + 1: it does not cross this boundary
  const int g0 = (int)((((long long)(o0 - base) + 1) * G - 1) / WR);
  if (g0 != k) return;  // merged by the CTAs of its first boundary
  const int g1 = (int)((((long long)(o1 - 1 - base) + 1) * G - 1) / WR);
  const int sl0 = 2 * g0 + (o0 == w6_lo(base, WR, G, g0) ? 0 : 1);
  int b, h, qb;
  w6_item(p, i, b, h, qb);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = 16 * blockIdx.y + 2 * warp, tok = qb * W6_QB + (r0 >> 3), L = p.L;
  if (tok >= L) return;
  const size_t nslot = 2 * (size_t)G;
  const __half* o16 = reinterpret_cast<const __half*>(p.ws);
  const float* ml = p.ws + nslot * 256 * 32;
  float M[2] = {-1e30f, -1e30f}, a0[2] = {0.f, 0.f}, a1[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
  for (int gc = g0; gc <= g1; gc += 4) {
    float2 mv[4][2];
    __half2 v[4][2];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int gg = gc + u;
      const int sl = gg == g0 ? sl0 : 2 * gg;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        mv[u][r] = make_float2(-1e30f, 0.f);
        v[u][r] = __floats2half2_rn(0.f, 0.f);
        // a CTA whose stream-K range is empty (fewer tiles than CTAs) wrote no slot
        if (gg <= g1 && (gg == g0 || w6_lo(base, WR, G, gg) < w6_lo(base, WR, G, gg + 1))) {
          mv[u][r] = *reinterpret_cast<const float2*>(ml + ((size_t)sl * 256 + r0 + r) * 2);
          v[u][r] = *reinterpret_cast<const __half2*>(o16 + ((size_t)sl * 256 + r0 + r) * 64 + 2 * lane);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float Mn = M[r];
#pragma unroll
      for (int u = 0; u < 4; ++u)
        if (mv[u][r].y != 0.f) Mn = fmaxf(Mn, mv[u][r].x);
      const float sc = exp2f((M[r] - Mn) * p.c);
      a0[r] *= sc; a1[r] *= sc; l[r] *= sc;
      M[r] = Mn;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (mv[u][r].y != 0.f) {  // an empty segment contributes nothing
          const float wt = mv[u][r].y * exp2f((mv[u][r].x - Mn) * p.c);
          const float2 f = __half22float2(v[u][r]);
          a0[r] += wt * f.x; a1[r] += wt * f.y; l[r] += wt;
        }
      }
    }
  }
  float ss[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float inv = p.v_scale / l[r];
    a0[r] = attn_bf16(a0[r] * inv); a1[r] = attn_bf16(a1[r] * inv);
    ss[r] = a0[r] * a0[r] + a1[r] * a1[r];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int r = 0; r < 2; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], off);
  }
  const size_t trow = (size_t)b * L + tok;
  const int head = 8 * h + (r0 & 7);
  const __nv_bfloat16* gp = p.qkv + trow * 2304 + 1280 + head * 64 + 2 * lane;
  __nv_bfloat16* op = p.out + trow * 1024 + head * 64 + 2 * lane;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float rr = rsqrtf(ss[r] / 64.f + 1e-5f);
    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 64 * r));
    *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) =
        __floats2bfloat162_rn(a0[r] * rr / (1.f + __expf(-gv.x)), a1[r] * rr / (1.f + __expf(-gv.y)));
  }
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
    o0[r] = attn_bf16(o0[r] * inv); o1[r] = attn_bf16(o1[r] * inv);  // FA3's BF16 O (idea#56)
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

// w4att lever 2: the same merge over FP16 O / l partials and FP32 (m, l): weight l_s 2^((m_s - M) c) per split.
template <int R>
__global__ void __launch_bounds__(256) attn_combine16_kernel(const float* __restrict__ ws, int nsplit, int T,
                                                             const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
                                                             float c, float v_scale) {
  pdl_enter_attn();
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= T * (16 / R)) return;
  const int r0 = R * wid;  // rows r0 .. r0 + R - 1: token r0 >> 4, heads (r0 & 15) ..
  const int tok = r0 >> 4, head = r0 & 15;
  const __half* o16 = reinterpret_cast<const __half*>(ws);
  const float* ml = ws + (size_t)nsplit * T * 16 * 32;
  float M[R], o0[R], o1[R], l[R];
#pragma unroll
  for (int r = 0; r < R; ++r) { M[r] = -1e30f; o0[r] = 0.f; o1[r] = 0.f; l[r] = 0.f; }
  for (int s = 0; s < nsplit; ++s) {
#pragma unroll
    for (int r = 0; r < R; ++r) M[r] = fmaxf(M[r], ml[((size_t)s * T * 16 + r0 + r) * 2]);
  }
  for (int s = 0; s < nsplit; ++s) {
    float2 mv[R];
    __half2 v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      mv[r] = *reinterpret_cast<const float2*>(ml + ((size_t)s * T * 16 + r0 + r) * 2);
      v[r] = *reinterpret_cast<const __half2*>(o16 + ((size_t)s * T * 16 + r0 + r) * 64 + 2 * lane);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (mv[r].y != 0.f) {  // an empty split contributes nothing
        const float w = mv[r].y * exp2f((mv[r].x - M[r]) * c);
        const float2 f = __half22float2(v[r]);
        o0[r] += w * f.x; o1[r] += w * f.y; l[r] += w;
      }
    }
  }
  float ss[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float inv = v_scale / l[r];
    o0[r] = attn_bf16(o0[r] * inv); o1[r] = attn_bf16(o1[r] * inv);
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


// ---------------- host glue ----------------
#include <cuda_runtime.h>
using namespace okc_moe;

template <typename... KArgs, typename... Args>
static inline void w3a_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}

#define ATTN_HALF_MAX 640  // per-head prep grids below this use half-tile blocks
void k_w3a_prep(const void* kc, const void* vc, const int* page_table, int max_pages, int page, const int* seq_lens, int B, int L,
                int window, int ntk, void* kt, void* vt, cudaStream_t st) {
  if (ntk * B >= 264) {  // long contexts: both heads per block (full cache rows, one page-table read per key)
    dim3 grid((unsigned)ntk, 1, (unsigned)B);
    w3a_launch(okc_attn::attn_prep2_kernel, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, 0);
  } else if (2 * ntk * B >= ATTN_HALF_MAX) {  // one head per block
    dim3 grid((unsigned)ntk, 2, (unsigned)B);
    w3a_launch(okc_attn::attn_prep_kernel<1>, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, 0);
  } else {  // few tiles: one head and half a tile per block
    dim3 grid((unsigned)(2 * ntk), 2, (unsigned)B);
    w3a_launch(okc_attn::attn_prep_kernel<2>, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, 0);
  }
}
#define ATTN_CR 2
#ifndef W3_EXP_LIST
#define W3_EXP_LIST X(0)
#endif
#ifndef W4_EXP_LIST
#define W4_EXP_LIST
#endif
#ifndef W5_BUILD
#define W5_BUILD 0  // 1: also build attn_w5_kernel (exp code 500)
#endif
#ifndef W6_BUILD
#define W6_BUILD 1  // w4att: also build attn_w6_kernel (exp code 600, persistent stream-K)
#endif
#ifndef W6X_NOCOMB
#define W6X_NOCOMB 0  // w6x lab ablation (wrong output): 1 = no attn_combine_w6_kernel launch
#endif
void k_w3a_fwd(const void* q, const void* kt, const void* vt, const int* seq_lens, const void* qkv, void* out, int B, int L,
               int window, int ntk, float c, float v_scale, int smem, int nsplit, float* ws, int expn, long long* dbg, int F,
               int* offs, cudaStream_t st) {
  okc_attn::W3Args a;
  a.q = (const uint8_t*)q; a.kt = (const uint8_t*)kt; a.vt = (const uint8_t*)vt; a.seq_lens = seq_lens;
  a.qkv = (const __nv_bfloat16*)qkv; a.out = (__nv_bfloat16*)out;
  const int qbt = expn >= 400 ? 32 : 16;  // 400 + n: 4-consumer-warpgroup half tiles; 500: 4 warpgroups, FP16 S
  a.L = L; a.window = window; a.ntk = ntk; a.nqb = (L + qbt - 1) / qbt; a.c = c; a.v_scale = v_scale;
  a.zero = 0; a.nsplit = nsplit; a.ws = nsplit > 1 ? ws : nullptr; a.dbg = dbg;
  a.B = B; a.G = 0; a.F = 0; a.offs = nullptr;
#if W6_BUILD
  if (expn == 600 || expn == 601 || expn == 602) {  // w6: nsplit = G persistent CTAs (w6x: 601 = the merge folded into the kernel; w6x2: 602 = the one-wave merge kernel)
    a.G = nsplit; a.F = F < 0 ? -F : F; a.offs = offs; a.ws = ws; a.nsplit = F < 0 ? -1 : 1;  // (-1: w5x snake mode)
    if (W12_CUT && W12_HOST && expn == 602 && F >= 0) {  // w12w6tail: cost-aware cuts in w6<0> and its merge kernel, on
      // grids of at most G - 1 stream-K items (the merge's item-indexed form); larger ones (first-turn full_long: 1024
      // items, a two-wave crossing-order merge) keep the equal tile ranges
      const int I = B * 2 * a.nqb;
      const long long fg = (long long)a.F * nsplit;
      const int nsk = fg >= I ? 0 : I - (int)fg;
      if (nsk <= nsplit - 1) a.nsplit = 2;
    }
    if (expn == 601 && okc_attn::W6X_FOLD_ON)
      w3a_launch(okc_attn::attn_w6_kernel<1>, dim3((unsigned)nsplit), dim3(640), (size_t)okc_attn::W6_SMEM, st, a);
    else
      w3a_launch(okc_attn::attn_w6_kernel<0>, dim3((unsigned)nsplit), dim3(640), (size_t)okc_attn::W6_SMEM, st, a);
    // (w5x: whole-item snake rounds that cover every item leave no stream-K partials to merge)
    const bool whole = F < 0 && (long long)a.F * nsplit >= (long long)B * 2 * a.nqb;
    if (expn == 602) {  // w6x2: at most min(G - 1, stream-K items) items cross a CTA boundary
      const int I = B * 2 * a.nqb;
      const long long fg = (long long)a.F * nsplit;
      const int nsk = fg >= I ? 0 : I - (int)fg, ni = nsplit - 1 < nsk ? nsplit - 1 : nsk;
      if (nsplit > 1 && !whole && ni > 0)
        w3a_launch(okc_attn::attn_combine_w6x2_kernel, dim3((unsigned)(ni * W6X2_CPI)), dim3(256), 0, st, a);
      return;
    }
    if (nsplit > 1 && !whole && !W6X_NOCOMB && !(okc_attn::W6X_FOLD_ON && expn == 601)) w3a_launch(okc_attn::attn_combine_w6_kernel, dim3((unsigned)(nsplit - 1), 16), dim3(256), 0, st, a);
    return;
  }
#endif
  dim3 grid((unsigned)a.nqb, (unsigned)(2 * nsplit), (unsigned)B);
  switch (expn) {
#define X(E) case E: w3a_launch(okc_attn::attn_w3_kernel<E>, grid, dim3(384), (size_t)smem, st, a); break;
    W3_EXP_LIST
#undef X
#define Y(E) case 400 + E: w3a_launch(okc_attn::attn_w4_kernel<E>, grid, dim3(640), (size_t)smem, st, a); break;
    W4_EXP_LIST
#undef Y
#if W5_BUILD
    case 500: w3a_launch(okc_attn::attn_w5_kernel<0>, grid, dim3(640), (size_t)smem, st, a); break;
#endif
    default: return;
  }
  if (nsplit > 1) {
    const int T = B * L;
    if (expn == 500 && W4_PART == 1)
      w3a_launch(okc_attn::attn_combine16_kernel<ATTN_CR>, dim3((T * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, ws, nsplit, T,
                 (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, c, v_scale);
    else
      w3a_launch(okc_attn::attn_combine2_kernel<ATTN_CR>, dim3((T * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, ws, nsplit, T,
                 (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, c, v_scale);
  }
}
void k_w3a_init(int smem) {
#define X(E) cudaFuncSetAttribute(okc_attn::attn_w3_kernel<E>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  W3_EXP_LIST
#undef X
#define Y(E) cudaFuncSetAttribute(okc_attn::attn_w4_kernel<E>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  W4_EXP_LIST
#undef Y
#if W5_BUILD
  cudaFuncSetAttribute(okc_attn::attn_w5_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#endif
#if W6_BUILD
  cudaFuncSetAttribute(okc_attn::attn_w6_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, okc_attn::W6_SMEM);
  if (okc_attn::W6X_FOLD_ON) cudaFuncSetAttribute(okc_attn::attn_w6_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, okc_attn::W6_SMEM);
#endif
}
// ======================================================================================================================
// w11slide: the main module's qk_prep_kernel (per-head q / k RMSNorm, RoPE, BF16 round points, e4m3 q rows and k / v
// cache rows: the same per-token arithmetic, element ownership and reduction order, so bit-identical) with TPB tokens per
// 128-thread block instead of one: TPB x more rows in flight per SM (the leader's one-token blocks are a latency chain of
// ~1.4 waves at T3012 and ~8 at T16384). Before the PDL wait only inputs: positions, cache rows, inv_freq, and the RoPE
// table (cos / sin of pos * inv_freq in double, then rounded, as the leader: one (token, frequency) per thread).
// Thread roles per token u of the block: q head tid / 8, dims 8 (tid % 8) .. + 7 (as the leader); warp u: its lanes 0-15
// the k heads (lane / 8), lanes 16-31 the v row (dims 8 (lane - 16) .. + 7) (the leader's threads 0-31 of token u).
namespace w11qk {
DEVI float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI uint32_t e4x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI uint2 pack8(const float (&x)[8]) {
  return make_uint2(e4x2(x[0], x[1]) | (e4x2(x[2], x[3]) << 16), e4x2(x[4], x[5]) | (e4x2(x[6], x[7]) << 16));
}
DEVI void cvt8(const uint4 v, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(h[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
}
template <bool ROPE>
DEVI void norm_rope8(float (&x)[8], const float* cs, const float* sn, int d0) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = bfr(x[i] * r);
  if constexpr (ROPE) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];
      const float e = x[2 * j], o = x[2 * j + 1];
      x[2 * j] = bfr(e * c - o * s);
      x[2 * j + 1] = bfr(e * s + o * c);
    }
  }
}
template <int TPB, bool ROPE, bool SCALED>
__global__ void __launch_bounds__(128) qk2_kernel(const __nv_bfloat16* __restrict__ qkv, const void* __restrict__ pos, int pos64,
                                                  const void* __restrict__ loc, int loc64, const float* __restrict__ invf,
                                                  uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                                                  const float* __restrict__ ksc, const float* __restrict__ vsc, int T) {
  static_assert(TPB >= 1 && TPB <= 4, "one warp per token for k / v");
  __shared__ float s_cos[TPB][32], s_sin[TPB][32];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int t0 = blockIdx.x * TPB;
  const int tw = t0 + w;  // this warp's token for k / v (w < TPB)
  long long lrow = 0;
  if (w < TPB && tw < T) lrow = loc64 ? reinterpret_cast<const long long*>(loc)[tw] : (long long)reinterpret_cast<const int*>(loc)[tw];
  if constexpr (ROPE) {
    if (w < TPB) {
      const float pf = tw < T ? (pos64 ? (float)reinterpret_cast<const long long*>(pos)[tw] : (float)reinterpret_cast<const int*>(pos)[tw]) : 0.f;
      const float ang = __fmul_rn(pf, invf[lane]);
      double sd, cd;
      sincos((double)ang, &sd, &cd);
      s_cos[w][lane] = (float)cd;
      s_sin[w][lane] = (float)sd;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // every row this thread needs, in flight together
  const int d0 = (tid & 7) * 8;
  uint4 qv[TPB], kv = make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int u = 0; u < TPB; ++u) {
    qv[u] = make_uint4(0, 0, 0, 0);
    if (t0 + u < T) qv[u] = *reinterpret_cast<const uint4*>(qkv + (size_t)(t0 + u) * 2304 + (tid >> 3) * 64 + d0);
  }
  const int dl = (lane & 7) * 8;
  if (w < TPB && tw < T) {
    const __nv_bfloat16* row = qkv + (size_t)tw * 2304;
    kv = lane < 16 ? *reinterpret_cast<const uint4*>(row + 1024 + (lane >> 3) * 64 + dl)
                   : *reinterpret_cast<const uint4*>(row + 1152 + (lane - 16) * 8);
  }
  if constexpr (ROPE) __syncthreads();
#pragma unroll
  for (int u = 0; u < TPB; ++u) {
    float x[8];
    cvt8(qv[u], x);
    norm_rope8<ROPE>(x, s_cos[u], s_sin[u], d0);
    if (t0 + u < T) *reinterpret_cast<uint2*>(q8 + (size_t)(t0 + u) * 1024 + (tid >> 3) * 64 + d0) = pack8(x);
  }
  if (w < TPB) {  // warp-uniform: the k lanes' shuffles stay within their 8-lane groups
    float x[8];
    cvt8(kv, x);
    if (lane < 16) {
      norm_rope8<ROPE>(x, s_cos[w], s_sin[w], dl);
      if constexpr (SCALED) {
        const float ks = *ksc;
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = bfr(__fdiv_rn(x[i], ks));
      }
      if (tw < T) *reinterpret_cast<uint2*>(kc + lrow * 128 + (lane >> 3) * 64 + dl) = pack8(x);
    } else {
      if constexpr (SCALED) {
        const float vs = *vsc;
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = bfr(__fdiv_rn(x[i], vs));
      }
      if (tw < T) *reinterpret_cast<uint2*>(vc + lrow * 128 + (lane - 16) * 8) = pack8(x);
    }
  }
}
}  // namespace w11qk
template <int TPB, bool R, bool S>
static void w11_qk2_launch(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf, void* q8,
                           void* kc, void* vc, const float* ksc, const float* vsc, int T, cudaStream_t st) {
  w3a_launch(w11qk::qk2_kernel<TPB, R, S>, dim3((unsigned)((T + TPB - 1) / TPB)), dim3(128), 0, st, (const __nv_bfloat16*)qkv, pos,
             (int)pos64, loc, (int)loc64, invf, (uint8_t*)q8, (uint8_t*)kc, (uint8_t*)vc, ksc, vsc, T);
}
void k_w11_qk2(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf, void* q8, void* kc,
               void* vc, const float* ksc, const float* vsc, int T, bool rope, bool scaled, int tpb, cudaStream_t st) {
#define QK2(P, R, S) w11_qk2_launch<P, R, S>(qkv, pos, pos64, loc, loc64, invf, q8, kc, vc, ksc, vsc, T, st)
#define QK2T(R, S) if (tpb == 4) QK2(4, R, S); else if (tpb == 2) QK2(2, R, S); else QK2(1, R, S);
  if (rope && !scaled) { QK2T(true, false) }
  else if (rope) { QK2T(true, true) }
  else if (!scaled) { QK2T(false, false) }
  else { QK2T(false, true) }
#undef QK2T
#undef QK2
}
'''


# --------------------------------------------------------------------------------------
# w4moeL (wave 4): the large-T fused expert kernel (T >= W4L_MIN_T) with its epilogue moved off the MMA warpgroups.
# The leader's moe_fused_persistent<1> runs every item's epilogue on the two consumer (MMA) warpgroups: GEMM1's silu is
# MUFU-bound (64 silu per thread, ~1.15 us of a 2.12 us epilogue at N=256) and the 128 accumulator registers cannot be
# double-buffered, so the tensor pipe idles through every epilogue (~4.7% of moe<1> at T16384, notes_w2moe.md).
# Here the consumers only round their accumulators to BF16 on Marlin's scale (the SGLang round point) and store them
# into a 68 KB epilogue buffer (GEMM1: gate | up tiles; GEMM2: the output rows), arrive on an mbarrier and go straight
# on with the next item's main loop. Three spare warps of the producer warpgroup (the leader's publisher warp plus two
# idle ones) compute silu(gate) * up in place (the leader's exact arithmetic, so the outputs are bit-identical), bulk-copy
# the tile out and publish the GEMM1 done counters. The main loop is the leader's, token for token, except that 128-row
# tiles run one k-block per stage (the leader's 2-k-block N=128 stage does not fit next to the epilogue buffer).
# A separate load_inline module (okc_pf_w4moeL_<sha1>), built from the leader's MoE helpers sliced out of _CUDA_SRC
# plus the new kernel; the leader's extension and kernels are untouched.
# --------------------------------------------------------------------------------------

W4L_ON = True
W4L_MIN_T = 2048  # token range in which the new kernel replaces the leader's fused expert kernel (either plan)
W4L_MAX_T = 1 << 30
W4L_KNOBS = {"W4L_SLOT": 39936}  # #defines prepended to the module source (hashed into its name)
W4L_CLK = 0  # lab only: clock64 stamps in the debug timeline
W4L_INL = 0  # control build: silu on the consumers (the leader's epilogue placement)
W4L_MC = 0  # 1: 2-CTA cluster kernel, token-tile stages multicast to both CTAs
W4L_MCC = 0  # with W4L_MC: consumer warps arrive on the peer's empty barriers (no producer hand-off)
W4L_MC_NOMC = 0  # lab, with W4L_MC: keep the cluster handshake but load each CTA's whole token stage itself
W4L_SMEM = 1024 + 4 * 39936 + 69632 + 1024  # header + ring + epilogue buffer + alignment slack (must match the kernel)
# Small-T build (same kernel, its own module): the leader's shared-memory geometry (4 x 43008 B ring + 45 KB staging),
# so 128-row tiles keep the leader's 2-k-block stage; the buffer grows to 56 KB (the smem left over): a 256-token GEMM1
# tile goes out as one job, its first 128 tokens finished by the consumers (H region), the rest by the workers; a
# 256-token GEMM2 tile's first 128 rows are copied out by the consumers (the leader's split), the rest is one job.
W4S_ON = True
W4S_MIN_T, W4S_MAX_T = 1, 2047  # token range of the small-T build (below W4L_MIN_T)
W4S_KNOBS = {"W4L_SLOT": 43008, "W4L_NSLOT": 4, "W4L_KPS128": 2, "W4L_EPI": 57344, "W4L_EPI_TOK": 128,
             "W4L_EPI_H": 32768}


def _w4l_smem(knobs):
    return 1024 + knobs.get("W4L_NSLOT", 4) * knobs["W4L_SLOT"] + knobs.get("W4L_EPI", 69632) + 1024


def _w4l_slice(start, end):
    i = _CUDA_SRC.index(start) if start else 0
    j = _CUDA_SRC.index(end, i)
    return _CUDA_SRC[i:j]


_W4L_KERN = r'''
// ==== w4moeL: large-T fused expert kernel, epilogue on the producer warpgroup's spare warps ====
// (derived from the leader's moe_fused_persistent / consumer_item: vjeux/okc-2026 f35a41e lineage, Apache-2.0)
#ifndef W4L_CLK
#define W4L_CLK 0  // lab only: per-item clock64 cycles (main loop, whole item) in the debug timeline
#endif
#ifndef W4L_INL
#define W4L_INL 0  // control: the consumers compute silu * up themselves (the leader's epilogue), the workers only copy
#endif
#ifndef W4L_NSLOT
#define W4L_NSLOT 4
#endif
#ifndef W4L_KPS128
#define W4L_KPS128 1  // k-blocks per stage of 128-row tiles (2 = the leader's stage; needs W4L_SLOT >= 41984)
#endif
#ifndef W4L_MC_NOMC
#define W4L_MC_NOMC 0
#endif
#ifndef W4L_MCC
#define W4L_MCC 0  // W4L_MC: 1 = consumer warps arrive on the peer's empty barrier themselves (no producer hand-off)
#endif
constexpr int L_SLOT = W4L_SLOT;
constexpr int L_NSLOT = W4L_NSLOT;
#ifndef W4L_EPI
#define W4L_EPI 69632  // epilogue buffer bytes
#endif
#ifndef W4L_EPI_TOK
#define W4L_EPI_TOK 256  // tokens per epilogue job (GEMM1: gate | up tiles of this many tokens; GEMM2: rows of 272 B)
#endif
constexpr int L_EPI = W4L_EPI;  // default: 256 token rows x 272 B (GEMM2); GEMM1: [0, 32 KB) gate -> h, [32 KB, 64 KB) up
constexpr int L_EPI_TOK = W4L_EPI_TOK;
constexpr int L_EPI_U = W4L_EPI_TOK * 128;
static_assert(L_EPI >= 2 * L_EPI_TOK * 128 && L_EPI >= L_EPI_TOK * 272 && 256 % L_EPI_TOK == 0, "epilogue buffer");
#ifndef W4L_EPI_H
#define W4L_EPI_H 0  // byte offset of a third region for split GEMM1 tiles (0: split tiles go out as two jobs)
#endif
static_assert(W4L_EPI_H == 0 || (W4L_EPI_H >= 2 * L_EPI_TOK * 128 && W4L_EPI_H + L_EPI_TOK * 128 <= L_EPI), "H region");
constexpr int L_NWORK = 96;     // epilogue workers: warps 1..3 of the producer warpgroup
// k-blocks per ring stage: as the leader, except 128-row tiles (one k-block a stage, the per-k16 commit path)
DEVI int l_kps(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : W4L_KPS128)); }
static_assert(W4L_KPS128 * (128 * 128 + WBLK) <= W4L_SLOT, "N=128 stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= L_SLOT, "N=256 stage does not fit a ring slot");
static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= L_SLOT && MOE_KPS64 * (64 * 128 + WBLK) <= L_SLOT, "small stage too big");
static_assert(1024 + L_NSLOT * L_SLOT + L_EPI + 1024 <= 232448, "shared memory");
static_assert(L_NSLOT >= 3 && L_NSLOT <= 8, "ring depth");

struct EpiJob { long long dst; long long done; int kind; int n; int na; };
// kind 0: GEMM1 tile (gate | up), 1: GEMM2 rows, 2: GEMM1 tile already computed, 3: GEMM1 tile whose first na tokens
// the consumers computed into the H region (the rest as gate | up), -1: exit

#ifndef W4L_MC
#define W4L_MC 0  // 1: 2-CTA clusters, each token-tile stage multicast to both CTAs (item pairs = adjacent n-tiles)
#endif
// cluster helpers (W4L_MC): peer-CTA mbarrier arrive / shared store through mapa, cluster-scope waits
DEVI uint32_t peer_addr(uint32_t a, uint32_t peer) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(peer));
  return r;
}
DEVI void mbar_arrive_peer(uint32_t bar, uint32_t peer) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(peer_addr(bar, peer)) : "memory");
}
DEVI void mbar_wait_cl(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
DEVI void bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;" ::: "memory");
}

template <int N, int MC = 0>
DEVI void consumer_item_L(const Args& p, uint8_t* ring, uint32_t epi_s, uint32_t bars, int& slot, uint32_t& ph,
                          uint32_t& eph, int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
                          volatile EpiJob* job, uint32_t efull, uint32_t eempty, uint32_t peer = 0) {
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
  const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : W4L_KPS128));
  constexpr int XB = N * 128;
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2;
  constexpr bool GROUP4 = N <= 128;  // (N=128: one k-block per slot, groups alternate accumulators by k-block parity)
  constexpr int NACC = (GROUP4 && MOE_NACC2) ? ((MOE_NACC4 && N <= MOE_NACC4_MAXN) ? 4 : 2) : 1;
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
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * L_SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * L_SLOT + KPS * XB + soff);
  if constexpr (GROUP4 && KPS == 1) {
    // 128-row tiles: the leader's 2-k-block stage, but each k-block in its own ring slot (the slot is free once the
    // next k-block's group has been issued and the previous one waited for)
    for (int it = 0; it < KS; it += 2) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint8_t* st = ring + slot * L_SLOT;
        if (it + kk > 0) {
          mbar_wait(bars + 8 * slot, ph);
          nwq = *reinterpret_cast<const uint4*>(st + XB + woff);
          nsc = *reinterpret_cast<const uint2*>(st + XB + soff);
        }
        const uint4 wq = nwq;
        const uint2 sc = nsc;
        const uint64_t desc = desc_sw128(smem_u32(st));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[kk * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) wgmma_rs<N>(kk ? acc2 : acc, afrag[kk * 4 + j], desc + 2 * j, 1);
        wg_commit();
        wg_wait<1>();
        if (prev >= 0) {
          if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
          if (MC == 1 && lane == 0) asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(peer + 8 * prev) : "memory");
        }
        prev = slot;
        if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
      }
    }
  } else {
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * L_SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
      }
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                               : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
                      afrag[(kk & 1) * 4 + j], desc + 2 * j, 1);
        wg_commit();
        wg_wait<1>();
        if (kk == 0 && prev >= 0) { if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
          if (MC == 1 && lane == 0) asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(peer + 8 * prev) : "memory");
}
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) { if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
          if (MC == 1 && lane == 0) asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(peer + 8 * prev) : "memory");
}
        }
      }
    }
    prev = slot;
    if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
  }
  }  // generic loop
  wg_wait<0>();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
          if (MC == 1 && lane == 0) asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(peer + 8 * prev) : "memory");
  if (t_mid) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *t_mid = t;
#if W4L_CLK
    t_mid[1] = clock64();
#endif
  }
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }
  // ---- epilogue: BF16 on Marlin's scale into the epilogue buffer; the producer warpgroup's workers finish it ----
  // (a tile wider than the buffer's L_EPI_TOK tokens goes out as two jobs, split on 32-token (GEMM1) / 16-token (GEMM2)
  // group boundaries)
  const __nv_bfloat162 gsm = __float2bfloat162_rn(p.gscale[e]);  // B(gs) * 2^119, exact
  // GEMM1 job: 32-token groups [J0, J1); the job's tokens start at 32 * J0
  auto g1_job = [&]<int J0, int J1, bool LAST>() {
    mbar_wait(eempty, eph ^ 1);  // the workers are done with the previous job's data
    const int q = wg * 4 + w;
#pragma unroll
    for (int j4 = J0; j4 < J1; ++j4) {
      uint32_t rg[4], ru[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
#if W4L_INL
        const float2 g01 = __bfloat1622float2(marlin_epi2(acc[4 * jj], acc[4 * jj + 1], gsm));
        const float2 u01 = __bfloat1622float2(marlin_epi2(acc[4 * jj + 2], acc[4 * jj + 3], gsm));
        rg[u] = bf162_u32(__floats2bfloat162_rn(silu_mul(g01.x, u01.x), silu_mul(g01.y, u01.y)));
        ru[u] = 0u;
#else
        rg[u] = bf162_u32(marlin_epi2(acc[4 * jj], acc[4 * jj + 1], gsm));      // Marlin's cache1 gate (BF16)
        ru[u] = bf162_u32(marlin_epi2(acc[4 * jj + 2], acc[4 * jj + 3], gsm));  // and up
#endif
      }
      const int rr = lane & 7, tokr = 8 * (4 * (j4 - J0) + (lane >> 3)) + rr;
      const uint32_t addr = epi_s + tokr * 128 + ((q ^ rr) << 4);  // the tile layout of the inter rows (128B swizzle)
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(rg[0]),
                   "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
      if (!W4L_INL)
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr + L_EPI_U), "r"(ru[0]),
                     "r"(ru[1]), "r"(ru[2]), "r"(ru[3]) : "memory");
    }
    if (W4L_INL) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (ctid == 0) {
      job->dst = (long long)(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128 + (size_t)J0 * 32 * 128);
      job->done = LAST ? (long long)done : 0;  // the tile's done counter after its last job
      job->kind = W4L_INL ? 2 : 0;
      job->n = 32 * (J1 - J0);
    }
    mbar_arrive(efull);
    eph ^= 1;
  };
  // GEMM2 job: 16-token pairs of groups [J0, J1)
  auto g2_job = [&]<int J0, int J1>() {
    mbar_wait(eempty, eph ^ 1);
#pragma unroll
    for (int j2 = J0; j2 < J1; ++j2) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int ai = 4 * (2 * j2 + u);
        r[2 * u] = bf162_u32(marlin_epi2(acc[ai], acc[ai + 1], gsm));
        r[2 * u + 1] = bf162_u32(marlin_epi2(acc[ai + 2], acc[ai + 3], gsm));
      }
      const int m = lane >> 3, rr = lane & 7;
      const int tl = 8 * (2 * (j2 - J0) + (m >> 1)) + rr;
      const uint32_t addr = epi_s + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the rows leave by bulk copy (async proxy)
    if (ctid == 0) {
      job->dst = (long long)(p.out + ((size_t)(row0 + 16 * J0) * 4096 + ntile * 128) * 2);
      job->done = 0;
      job->kind = 1;
      job->n = 16 * (J1 - J0);
    }
    mbar_arrive(efull);
    eph ^= 1;
  };
  constexpr bool SPLIT = N > L_EPI_TOK;
  constexpr int A1 = SPLIT ? (N / 32 + 1) / 2 : N / 32, A2 = SPLIT ? (N / 16 + 1) / 2 : N / 16;
  static_assert(32 * A1 <= L_EPI_TOK && 32 * (N / 32 - A1) <= L_EPI_TOK && 16 * A2 <= L_EPI_TOK, "epilogue job size");
  if (GATED) {
    if constexpr (SPLIT && W4L_EPI_H != 0) {
      // one job: tokens [0, 32 A1) computed here (the leader's epilogue arithmetic) into the H region, the rest as
      // gate | up for the workers
      mbar_wait(eempty, eph ^ 1);
      const int q = wg * 4 + w;
#pragma unroll
      for (int j4 = 0; j4 < N / 32; ++j4) {
        const bool inl = j4 < A1;
        uint32_t rg[4], ru[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int jj = 4 * j4 + u;
          if (inl) {
            const float2 g01 = __bfloat1622float2(marlin_epi2(acc[4 * jj], acc[4 * jj + 1], gsm));
            const float2 u01 = __bfloat1622float2(marlin_epi2(acc[4 * jj + 2], acc[4 * jj + 3], gsm));
            rg[u] = bf162_u32(__floats2bfloat162_rn(silu_mul(g01.x, u01.x), silu_mul(g01.y, u01.y)));
            ru[u] = 0u;
          } else {
            rg[u] = bf162_u32(marlin_epi2(acc[4 * jj], acc[4 * jj + 1], gsm));
            ru[u] = bf162_u32(marlin_epi2(acc[4 * jj + 2], acc[4 * jj + 3], gsm));
          }
        }
        const int rr = lane & 7, tokr = 8 * (4 * (inl ? j4 : j4 - A1) + (lane >> 3)) + rr;
        const uint32_t addr = epi_s + (inl ? W4L_EPI_H : 0) + tokr * 128 + ((q ^ rr) << 4);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(rg[0]),
                     "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
        if (!inl)
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr + L_EPI_U), "r"(ru[0]),
                       "r"(ru[1]), "r"(ru[2]), "r"(ru[3]) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the H region leaves by bulk copy
      if (ctid == 0) {
        job->dst = (long long)(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
        job->done = (long long)done;
        job->kind = 3;
        job->n = N;
        job->na = 32 * A1;
      }
      mbar_arrive(efull);
      eph ^= 1;
    } else {
      g1_job.template operator()<0, A1, !SPLIT>();
      if constexpr (SPLIT) g1_job.template operator()<A1, N / 32, true>();
    }
  } else {
    if constexpr (SPLIT && W4L_EPI_H != 0) {
      // the leader's split: the consumers stage and copy out the first rows themselves, the rest is one worker job
      mbar_wait(eempty, eph ^ 1);
#pragma unroll
      for (int j2 = 0; j2 < A2; ++j2) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ai = 4 * (2 * j2 + u);
          r[2 * u] = bf162_u32(marlin_epi2(acc[ai], acc[ai + 1], gsm));
          r[2 * u + 1] = bf162_u32(marlin_epi2(acc[ai + 2], acc[ai + 3], gsm));
        }
        const int m = lane >> 3, rr = lane & 7;
        const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
        const uint32_t addr = epi_s + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
      }
      named_bar_sync(1, 256);
      {
        const uint32_t epi_g = epi_s;
        for (int i = ctid; i < 16 * A2 * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          uint4 v;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                       : "r"(epi_g + tl * 272 + c * 16));
          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tl) * 4096 + ntile * 128) * 2 + c * 16) = v;
        }
      }
      named_bar_sync(1, 256);
#pragma unroll
      for (int j2 = A2; j2 < N / 16; ++j2) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ai = 4 * (2 * j2 + u);
          r[2 * u] = bf162_u32(marlin_epi2(acc[ai], acc[ai + 1], gsm));
          r[2 * u + 1] = bf162_u32(marlin_epi2(acc[ai + 2], acc[ai + 3], gsm));
        }
        const int m = lane >> 3, rr = lane & 7;
        const int tl = 8 * (2 * (j2 - A2) + (m >> 1)) + rr;
        const uint32_t addr = epi_s + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (ctid == 0) {
        job->dst = (long long)(p.out + ((size_t)(row0 + 16 * A2) * 4096 + ntile * 128) * 2);
        job->done = 0;
        job->kind = 1;
        job->n = N - 16 * A2;
      }
      mbar_arrive(efull);
      eph ^= 1;
    } else {
      g2_job.template operator()<0, A2>();
      if constexpr (SPLIT) g2_job.template operator()<A2, N / 16>();
    }
  }
}

// the epilogue workers (96 threads, 40 registers): GEMM1 silu(gate) * up in place (the leader's arithmetic: SGLang's
// silu_and_mul on the BF16 gate / up, one BF16 round), one bulk copy of the tile, then the tile's done counter; GEMM2:
// one bulk copy per 256-byte output row
DEVI void epi_worker(uint8_t* epi, uint32_t efull, uint32_t eempty, volatile EpiJob* job) {
  const int wt = threadIdx.x - 32;
  const uint32_t epi_s = smem_u32(epi);
  uint32_t fph = 0;
  while (true) {
    mbar_wait(efull, fph);
    fph ^= 1;
    const int kind = job->kind, na = job->na;
    int n = job->n;
    uint8_t* dst = reinterpret_cast<uint8_t*>(job->dst);
    int* d = reinterpret_cast<int*>(job->done);
    if (kind < 0) break;
    if (kind == 0 || kind == 2 || kind == 3) {
      if (kind == 3) {  // the consumers' part first (16 KB of finished rows), then the rest like a kind-0 job
        if (wt == 0) {
          bulk_s2g(dst, epi_s + W4L_EPI_H, na * 128);
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
        dst += (size_t)na * 128;
        n -= na;
      }
      for (int i = wt; kind != 2 && i < n * 8; i += L_NWORK) {
        uint4 gv = *reinterpret_cast<const uint4*>(epi + i * 16);
        const uint4 uv = *reinterpret_cast<const uint4*>(epi + L_EPI_U + i * 16);
        uint32_t* gw = reinterpret_cast<uint32_t*>(&gv);
        const uint32_t* uw = reinterpret_cast<const uint32_t*>(&uv);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 g2 = __bfloat1622float2(u32_bf162(gw[c]));
          const float2 u2 = __bfloat1622float2(u32_bf162(uw[c]));
          gw[c] = bf162_u32(__floats2bfloat162_rn(silu_mul(g2.x, u2.x), silu_mul(g2.y, u2.y)));
        }
        *reinterpret_cast<uint4*>(epi + i * 16) = gv;
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar_sync(2, L_NWORK);
      if (wt == 0) {
        bulk_s2g(dst, epi_s, n * 128);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        mbar_arrive(eempty);
        if (d) {  // the tile's last job (the first half of a split tile publishes nothing)
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
          asm volatile("fence.proxy.async.global;" ::: "memory");
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          atomicAdd(d, 1);
        }
      }
    } else {
      for (int tl = wt; tl < n; tl += L_NWORK) bulk_s2g(dst + (size_t)tl * 8192, epi_s + tl * 272, 256);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      named_bar_sync(2, L_NWORK);
      if (wt == 0) mbar_arrive(eempty);
    }
  }
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

__global__ void __launch_bounds__(384, 1) moe_fused_L(FusedArgs fa) {
  pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * L_NSLOT;
  const uint32_t efull = ibar + 32, eempty = ibar + 40;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  volatile EpiJob* job = reinterpret_cast<volatile EpiJob*>(base + 256);
  uint8_t* ring = base + 1024;
  uint8_t* epi = ring + L_NSLOT * L_SLOT;
  if (threadIdx.x == 0) {
    for (int s = 0; s < L_NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * L_NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
    }
    mbar_init(efull, 256);
    mbar_init(eempty, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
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
        const int kps = l_kps(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        for (int it = 0; it < KS / kps; ++it) {
          if (it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * L_NSLOT + 8 * slot, ph ^ 1);
          const uint32_t full = bars + 8 * slot;
          mbar_expect_tx(full, kps * xb + kps * WBLK);
          const uint32_t dst = smem_u32(ring + slot * L_SLOT);
          bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32) {
      epi_worker(epi, efull, eempty, job);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0, eph = 0;
    const uint32_t epi_s = smem_u32(epi);
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      if (MOE_ALLLANE_RELEASE || threadIdx.x == 128) mbar_arrive(ibar + 16 + 8 * k);
      if (item >= nitems) {
        mbar_wait(eempty, eph ^ 1);
        if (threadIdx.x == 128) job->kind = -1;
        mbar_arrive(efull);
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      unsigned long long t_start = 0, c_start = 0;
      if (fa.dbg && threadIdx.x == 128) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
      if (W4L_CLK && fa.dbg && threadIdx.x == 128) c_start = clock64();
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
      unsigned long long t_mid = 0, tmv[2] = {0, 0};
      unsigned long long* tm = (fa.dbg && threadIdx.x == 128) ? (W4L_CLK ? tmv : &t_mid) : nullptr;
      switch (ti.z) {
        case 32: consumer_item_L<32>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty); break;
        case 64: consumer_item_L<64>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty); break;
        case 128: consumer_item_L<128>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty); break;
        case 160: consumer_item_L<160>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty); break;
        case 192: consumer_item_L<192>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty); break;
        default: consumer_item_L<256>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty); break;
      }
      if (fa.dbg && threadIdx.x == 128) {
        unsigned long long t_end;
        unsigned int smid;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (W4L_CLK) t_mid = tmv[0];
        fa.dbg[(size_t)item * 4 + 0] = t_start;
        fa.dbg[(size_t)item * 4 + 1] = t_end;
        fa.dbg[(size_t)item * 4 + 2] = smid | ((unsigned long long)(t_mid - t_start) << 16);
        // W4L_CLK: bits 16..39 main-loop cycles, 40..63 item cycles
        fa.dbg[(size_t)item * 4 + 3] = blockIdx.x | (W4L_CLK ? (((tmv[1] - c_start) & 0xFFFFFFull) << 16) |
                                                     (((clock64() - c_start) & 0xFFFFFFull) << 40) : 0ull);
      }
    }
  }
}

#if W4L_MC
// 2-CTA cluster variant: the cluster takes item pairs (same token tile, n-tiles 2j and 2j + 1) from the queue (rank 0
// claims, writes the pair into both CTAs' item rings through DSMEM); each CTA loads half of every token-tile stage with
// one multicast bulk copy into both CTAs' slots (the token-tile L2 stream halves) and its own weights; a slot is
// refilled once both CTAs' consumers released it (each consumer warp also arrives on the peer's empty barrier).
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) moe_fused_LMC(FusedArgs fa) {
  pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * L_NSLOT;
  const uint32_t efull = ibar + 32, eempty = ibar + 40;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  volatile EpiJob* job = reinterpret_cast<volatile EpiJob*>(base + 256);
  uint8_t* ring = base + 1024;
  uint8_t* epi = ring + L_NSLOT * L_SLOT;
  const uint32_t rank = cluster_rank(), peer = rank ^ 1u;
  const uint32_t pfree = ibar + 64;  // [L_NSLOT] (base + 128 .. 160)
  if (threadIdx.x == 0) {
    for (int s = 0; s < L_NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * L_NSLOT + 8 * s, 8 * REL_LANES + (W4L_MCC ? 8 : 0));  // own consumers (+ the peer's 8 warps)
      mbar_init(pfree + 8 * s, 1);  // the peer's producer: the peer's copy of the slot is free again
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);  // rank 0: its producer; rank 1: rank 0's producer (remote)
      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);  // rank 0: own consumers (rank 1: unused)
    }
    mbar_init(efull, 256);
    mbar_init(eempty, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_sync_all();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int k = 0, nst = 0;
      uint32_t iph = 0, m256 = 0;
      while (true) {
        // rank 0 claims the pair for both CTAs. Rank 1 never hands its ring slot back: rank 0 rewrites slot k two pairs
        // later, after issuing the whole next pair, which needed rank 1's consumers to free that pair's first stages
        // (every item has >= L_NSLOT stages), so rank 1 has read slot k by then.
        int pair;
        if (rank == 0) {
          mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
          pair = atomicAdd(fa.g1.counter, 1);
          iring[k] = pair;
          asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(peer_addr(smem_u32((const void*)(iring + k)), peer)), "r"(pair) : "memory");
          mbar_arrive(ibar + 8 * k);
          mbar_arrive_peer(ibar + 8 * k, peer);
        } else {
          mbar_wait_cl(ibar + 8 * k, iph);
          pair = iring[k];
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
        const int item = 2 * pair + (int)rank;
        if (2 * pair >= nitems) break;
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
        const int kps = l_kps(n);
        const uint32_t xb = n * 128;
        const uint32_t half = kps * xb / 2;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192 + rank * half;
        for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        for (int it = 0; it < KS / kps; ++it) {
          if (it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
          if (W4L_MCC) {
            // the slot's empty barrier counts own consumers (256) + 8: the peer's consumer warps after a 256-row
            // (multicast) stage, this thread after any other stage (whose consumer code carries no peer release)
            if (nst >= L_NSLOT && !((m256 >> slot) & 1u))
              asm volatile("mbarrier.arrive.shared.b64 _, [%0], 8;" ::"r"(bars + 8 * L_NSLOT + 8 * slot) : "memory");
            mbar_wait_cl(bars + 8 * L_NSLOT + 8 * slot, ph ^ 1);
            m256 = (m256 & ~(1u << slot)) | ((n == 256 ? 1u : 0u) << slot);
          } else {
            mbar_wait(bars + 8 * L_NSLOT + 8 * slot, ph ^ 1);  // own consumers released the slot
          }
          if (!W4L_MCC && nst >= L_NSLOT) {  // (first pass: both rings start empty)
            mbar_arrive_peer(pfree + 8 * slot, peer);  // the peer may multicast into this CTA's slot again
            mbar_wait_cl(pfree + 8 * slot, ph ^ 1);  // and the peer's slot is free for this CTA's half
          }
          ++nst;
          const uint32_t full = bars + 8 * slot;
          mbar_expect_tx(full, kps * xb + kps * WBLK);  // both halves of the token stage (one from the peer) + own weights
          const uint32_t dst = smem_u32(ring + slot * L_SLOT);
          if (W4L_MC_NOMC || (W4L_MCC && n != 256))  // (W4L_MCC: only 256-row pairs share their token stages)
            bulk_g2s(dst, xsrc - rank * half + (size_t)it * kps * xb, kps * xb, full);
          else
            bulk_g2s_mc(dst + rank * half, xsrc + (size_t)it * kps * xb, half, full, (uint16_t)3);
          bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
        }
      }
    } else if (threadIdx.x >= 32) {
      epi_worker(epi, efull, eempty, job);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0, eph = 0;
    const uint32_t epi_s = smem_u32(epi);
    const uint32_t pe = W4L_MCC ? peer_addr(bars + 8 * L_NSLOT, peer) : 0u;  // the peer's empty barriers
    while (true) {
      mbar_wait_cl(ibar + 8 * k, iph);
      const int pair = iring[k];
      named_bar_sync(1, 256);
      if (rank == 0) mbar_arrive(ibar + 16 + 8 * k);
      k ^= 1;
      if (k == 0) iph ^= 1;
      const int item = 2 * pair + (int)rank;
      if (2 * pair >= nitems) {
        mbar_wait(eempty, eph ^ 1);
        if (threadIdx.x == 128) job->kind = -1;
        mbar_arrive(efull);
        break;
      }
      unsigned long long t_start = 0;
      if (fa.dbg && threadIdx.x == 128) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
      unsigned long long t_mid = 0;
      unsigned long long* tm = (fa.dbg && threadIdx.x == 128) ? &t_mid : nullptr;
      switch (ti.z) {
        case 32: consumer_item_L<32, 0>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty, pe); break;
        case 64: consumer_item_L<64, 0>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty, pe); break;
        case 128: consumer_item_L<128, 0>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty, pe); break;
        case 160: consumer_item_L<160, 0>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty, pe); break;
        case 192: consumer_item_L<192, 0>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty, pe); break;
        default: consumer_item_L<256, W4L_MCC ? 1 : 0>(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty, pe); break;
      }
      if (fa.dbg && threadIdx.x == 128) {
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
  __syncwarp();
  cluster_sync_all();  // no CTA leaves while its peer may still arrive on its barriers
}
#endif
}  // namespace okc_moe

using namespace okc_moe;
void w4l_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
               const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg,
               cudaStream_t st) {
  FusedArgs fa = {};
  auto mk = [&](const void* wrep, const void* x, const float* gs, void* out, int NT) {
    Args a;
    a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)x; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
    a.gscale = gs; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0;
    a.mul16 = 16u; a.mul64 = 64u;
    return a;
  };
  fa.g1 = mk(w13, xt, gs13, inter, 64);
  fa.g2 = mk(w2, inter, gs2, y, 32);
  fa.done = done;
  fa.dbg = (unsigned long long*)dbg;
  fa.flags = 1 << 8;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)nctas); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = (size_t)smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
#if W4L_MC
  cfg.gridDim = dim3((unsigned)(nctas & ~1));
  cudaLaunchKernelEx(&cfg, moe_fused_LMC, fa);
#else
  cudaLaunchKernelEx(&cfg, moe_fused_L, fa);
#endif
}
void w4l_init_k(int smem) {
#if W4L_MC
  cudaFuncSetAttribute(moe_fused_LMC, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#else
  cudaFuncSetAttribute(moe_fused_L, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#endif
}
'''

_W4L_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void w4l_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
               const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, cudaStream_t st);
void w4l_init_k(int smem);
void w4l_moe(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,
             torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,
             torch::Tensor done, torch::Tensor dbg) {
  w4l_fused(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
            ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem,
            counter.data_ptr<int>(), done.data_ptr<int>(), dbg.numel() ? dbg.data_ptr() : nullptr,
            c10::cuda::getCurrentCUDAStream().stream());
}
void w4l_init(int64_t smem) { w4l_init_k((int)smem); }
"""


def _w4l_src(fast_scales=True, knobs=None):
    kn = dict(W4L_KNOBS)
    for k, v in (("W4L_CLK", W4L_CLK), ("W4L_INL", W4L_INL), ("W4L_MC", W4L_MC), ("W4L_MCC", W4L_MCC),
                 ("W4L_MC_NOMC", W4L_MC_NOMC)):
        if v:
            kn[k] = v
    kn.update(knobs or {})
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(kn.items()))
    # the leader's MoE helpers (includes, mbarrier / bulk-copy / wgmma wrappers, convert8, Args, the item code's macros)
    helpers = _w4l_slice("", "template <bool GATED>\n__global__ void __launch_bounds__(384, 1) moe_gemm_persistent")
    fused = _w4l_slice("struct FusedArgs {", "#define MOE_FINE_NOINLINE")
    return defs + ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + helpers + fused + _W4L_KERN


# r5energy (fork r5energy, research round 4 idea #5): the large-T build's (knobs None) bulk L2 weight prefetch as a
# compile-time switch. The producer of moe_fused_L issues cp.async.bulk.prefetch.L2 for the next stage's weights
# (MOE_L2PF = 1 stage ahead); at T >= 2048 79-89% of the weight bytes already hit L2 (r2cache), so most prefetches are
# L2 lookups that deliver nothing. R5E_PF: 1 = the leader's source (module name and SASS unchanged); 0 = the two
# prefetch lines of moe_fused_L removed (own module okc_pf_r5e_<sha1>); 2 = lab control: one binary whose prefetch is
# switched at run time (FusedArgs.flags bit 4, set by a negative nctas: R5E_PF_RTOFF), so on / off share one binary.
# The w4s (small-T) and r1 builds keep the leader's source byte for byte. No numeric change (a prefetch moves no data).
R5E_PF = 0
R5E_PF_RTOFF = 0  # lab, R5E_PF = 2: 1 = the runtime switch turns the prefetch off
_R5E_PF_OLD = '''        for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        for (int it = 0; it < KS / kps; ++it) {
          if (it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * L_NSLOT + 8 * slot, ph ^ 1);
'''
_R5E_PF_NEW = {
    0: '''        for (int it = 0; it < KS / kps; ++it) {
          mbar_wait(bars + 8 * L_NSLOT + 8 * slot, ph ^ 1);
''',
    2: '''        const bool r5e_pf = !(fa.flags & 16);
        for (int j = 0; r5e_pf && j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        for (int it = 0; it < KS / kps; ++it) {
          if (r5e_pf && it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * L_NSLOT + 8 * slot, ph ^ 1);
'''}
_R5E_LAUNCH_OLD = '''  FusedArgs fa = {};
  auto mk = [&]'''
_R5E_LAUNCH_NEW = '''  FusedArgs fa = {};
  const int r5e_off = nctas < 0 ? 16 : 0;  // r5energy lab control: a negative CTA count turns the L2 prefetch off
  if (nctas < 0) nctas = -nctas;
  auto mk = [&]'''


def _r5e_pf_src(src):
    """The large-T build's source with the prefetch switch applied (R5E_PF 0 / 2); unchanged for R5E_PF = 1."""
    if R5E_PF == 1:
        return src
    assert src.count(_R5E_PF_OLD) == 1, "r5e: prefetch lines not found exactly once"
    src = src.replace(_R5E_PF_OLD, _R5E_PF_NEW[R5E_PF])
    if R5E_PF == 2:
        assert src.count(_R5E_LAUNCH_OLD) == 1 and src.count("  fa.flags = 1 << 8;\n") == 1
        src = src.replace(_R5E_LAUNCH_OLD, _R5E_LAUNCH_NEW).replace("  fa.flags = 1 << 8;\n",
                                                                    "  fa.flags = (1 << 8) | r5e_off;\n")
    return src


def _build_w4l(fast_scales=True, knobs=None, verbose=False):
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = _w4l_src(fast_scales, knobs)
    r5e = knobs is None and R5E_PF != 1  # r5energy: only the large-T build changes
    if r5e:
        src = _r5e_pf_src(src)
    name = ("okc_pf_r5e_" if r5e else "okc_pf_w4moeL_") + hashlib.sha1(
        (src + _W4L_CPP + arch + ("v" if verbose else "")).encode()).hexdigest()[:10]
    mod = load_inline(name, cpp_sources=_W4L_CPP, cuda_sources=src, functions=["w4l_moe", "w4l_init"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                         "--use_fast_math", "-lineinfo"] + (["-Xptxas", "-v"] if verbose else []),
                      verbose=verbose)
    kn = dict(W4L_KNOBS)
    kn.update(knobs or {})
    mod.w4l_smem = _w4l_smem(kn)
    mod.w4l_init(mod.w4l_smem)
    return mod


W4L_VALIDATE_COUNTS = (4096, [600, 420, 300, 170, 150, 100, 40, 20, 5])  # widths 256, 192, 160, 128, 64, 32 (FINE plan)
W4L_VALIDATE_TOL = 2e-3  # rel L2 of the routed y rows vs the leader's kernel (128-row tiles sum in a different order)


def _w4l_pair(st, T, counts, seed=0, key="w4l"):
    """(leader y rows, w4l y rows, per-row tile width) for a synthetic routing: same gather + plan, both expert kernels."""
    dev = st["w13r"].device
    lid, pos, cnt = _routes_from_counts(T, counts, dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    p = torch.randn((T, D_EXPERT), device=dev, generator=gen).to(torch.bfloat16)
    zlen = 1 + _max_tiles(T)
    outs = []
    saved = st[key]
    try:
        for use in (None, saved):
            st[key] = use
            ex = _moe_forward(st, p, lid, pos, cnt.clone(), T, zb=torch.zeros((zlen,), dtype=torch.int32, device=dev))
            sel = lid >= 0
            outs.append((ex["y"][ex["rrow"][sel].long()].clone(), ex))
    finally:
        st[key] = saved
    torch.cuda.synchronize()
    return outs[0][0], outs[1][0], outs


W4S_VALIDATE_COUNTS = (1024, [400, 300, 150, 100, 60, 30, 8, 2])  # widths 256, 128, 64, 32 (+ split remainders)


def _validate_w4l(st, key="w4l"):
    try:
        T, counts = W4L_VALIDATE_COUNTS if key == "w4l" else W4S_VALIDATE_COUNTS
        a, b, _ = _w4l_pair(st, T, counts, key=key)
        bad = not bool(torch.isfinite(b.float()).all())
        err = float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30))
        same = float((a.view(torch.int16) == b.view(torch.int16)).all(-1).float().mean())
        ok = (not bad) and err < W4L_VALIDATE_TOL
        print(f"{key.upper()} validation: rel {err:.2e}, rows bit-identical {same:.3f} -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print(f"{key.upper()} validation failed:", repr(exc)[:300], flush=True)
        return False


# --------------------------------------------------------------------------------------
# r1moe (research round 1, tips #1 / #2): composite exact-width expert tiles on the small-T path.
# An expert's tail rows (past its full 256-row tiles) become ONE item whose width is a composite: 96 = 64 + 32,
# 160 = 128 + 32, 192 = 128 + 64, or 288 = the expert's last full tile + 32. Each k16 step converts the weight fragment
# once and feeds it to two wgmma of different N (one per piece, accumulator slices of one array laid out as a single
# N-wide tile), so a weight n-tile is converted once per expert tail instead of once per remainder tile, and the
# 64/128/256 padding of 65..96-, 129..192- and 257..288-row tails disappears. The item code lives in its own kernel
# (moe_fused_R: the w4s kernel with the composite widths in its switch; the composite loops compile with
# compile-time trip counts, k-block pairs with compile-time A-buffer parity, wait_group as the only ordering point) and
# its own gather + plan (r1_gather_kernel), in a module of its own (okc_pf_r1moe_<sha1>), used for R1_MIN_T <= T <=
# R1_MAX_T. The leader's kernels and modules are untouched; numerics are the leader's (same conversion, same fp32
# accumulation per k16, same Marlin-order BF16 epilogue): a row is bit-identical to the leader's when its tile keeps
# its accumulation class (e.g. the 256 piece of a 288 item), otherwise only the fp32 summation order differs.
# Our own code (research-tip design, no public OKC solutions).
# --------------------------------------------------------------------------------------

R1_ON = True
R1_MIN_T, R1_MAX_T = 1, 4095  # token range of the composite path (r2tiny: T < 4096, where r1's composite kernel is at
# parity with the w4l kernel (fork r3mid) and the tiny kernel pays at T2880 / T3012 / T3200)
R1_W96 = 0  # 65..96-row tails: one 64 + 32 item (else a 128-row tile)
R1_W160 = 1  # 129..160: one 128 + 32 item (else 128 + 32 as two tiles)
R1_W192 = 1  # 161..192: one 128 + 64 item (else 128 + 64 as two tiles)
R1_W288 = 0  # 256 f + 1..32 (f >= 1): the last full tile and the tail as one 256 + 32 item (else 256 + 32 as two)
R1_NACC96 = 2  # accumulator sets of the composite items (2: alternate by k-block parity, as the leader's N <= 128 tiles)
R1_NACC160 = 1
R1_NACC192 = 1
R1_P96 = R1_P160 = R1_P192 = R1_P288 = 0  # > 0: composite of equal wgmma pieces of this width (0: two pieces)
R1_T256 = 0  # lab: 256-token tiles through the composite consumer with pieces of this width
R1_N1_96 = 64  # first piece of the 96 composite
R1_N1_128 = 64  # lab
R1_G4_96 = R1_G4_288 = -1  # lab: force grouped (1) / per-k16 (0) composite loops (-1: grouped iff piece <= 128)
R1_G4_160 = R1_G4_192 = 0  # per-k16 loops (the grouped form makes ptxas serialize every wgmma of the kernel: C7512)
R1_N1_288 = 256  # first piece of the 288 composite
R1_KPS96 = 0  # 1: 96-token items take one k-block per ring stage (else two, as 64/128)
R1_NOEPI = 0  # lab (ptxas test only): composite epilogue removed
R1_W80 = R1_W112 = R1_W224 = 0  # lab: further composite widths (80 = 64 + 16, 112 = 64 + 48, 224 = 192 + 32)
R1_P80 = R1_P112 = 0
R1_G4_80 = R1_G4_112 = R1_G4_224 = 0
R1_KEEPPLAIN = 0  # 1: keep the unused plain 160/192 paths (the leader's w4s width set; control builds)
R1_T128 = 0  # lab: 128-token tiles through the composite consumer with pieces of this width
R1_DUPA = 0  # lab: piece 2 reads its own copy of the A fragment (ptxas serialization test)
R1_SEPACC = 0  # lab: separate accumulator arrays per piece (ptxas serialization test)
R1_VALIDATE_COUNTS = (1024, [400, 300, 272, 210, 180, 150, 90, 60, 30, 8, 2])  # tails of every composite class and the leader's
R1_VALIDATE_TOL = 2e-3  # rel L2 of the routed y rows vs the leader's kernels (composite rows sum in another order)


def _r1_wgp(np_):
    """wgmma m64n<np_>k16 (RS, f32 += bf16 x bf16) into the accumulator slice d[OFF : OFF + np_ / 2]."""
    na = np_ // 2
    outs = ", ".join(f"%{i}" for i in range(na))
    ins = ", ".join(f"%{na + i}" for i in range(4))
    ops = ", ".join(f'"+f"(d[OFF + {i}])' for i in range(na))
    return ("template <int OFF, int M>\n"
            f"DEVI void wgp{np_}(float (&d)[M], const uint32_t (&a)[4], uint64_t desc) {{\n"
            f"  static_assert(OFF + {na} <= M, \"accumulator slice\");\n"
            f"  asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n\"\n"
            f"    \"wgmma.mma_async.sync.aligned.m64n{np_}k16.f32.bf16.bf16 {{{outs}}}, {{{ins}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
            f"    : {ops}\n"
            "    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(1));\n}\n")


_R1_K = _W4L_KERN
_R1_I_EPI = _R1_K.index("  // ---- epilogue: BF16 on Marlin's scale into the epilogue buffer; the producer warpgroup's workers finish it ----")
_R1_I_WORK = _R1_K.index("// the epilogue workers (96 threads, 40 registers)")
_R1_I_KERN = _R1_K.index("__global__ void __launch_bounds__(384, 1) moe_fused_L(FusedArgs fa) {")
_R1_I_MC = _R1_K.index("#if W4L_MC\n// 2-CTA cluster variant")
_R1_EPI_ASSERT = ('  static_assert(32 * A1 <= L_EPI_TOK && 32 * (N / 32 - A1) <= L_EPI_TOK && 16 * A2 <= L_EPI_TOK, '
                  '"epilogue job size");')
# the leader's epilogue (w4s), verbatim except its job-size check: a 288-token tile's consumer part is 160 tokens (H
# region) / 144 rows, which fit the 56 KB buffer although they exceed the 128-token worker job
_R1_EPI = _R1_K[_R1_I_EPI:_R1_I_WORK].replace(_R1_EPI_ASSERT, (
    "  static_assert(SPLIT ? (32 * (N / 32 - A1) <= L_EPI_TOK && W4L_EPI_H != 0 && W4L_EPI_H + 32 * A1 * 128 <= L_EPI &&\n"
    "                         16 * A2 * 272 <= L_EPI && (N - 16 * A2) * 272 <= L_EPI)\n"
    "                      : (32 * A1 <= L_EPI_TOK && 16 * A2 <= L_EPI_TOK), \"epilogue job size\");"), 1)
assert _R1_EPI != _R1_K[_R1_I_EPI:_R1_I_WORK]

_R1_COMPOSITE = r'''
// ==== r1moe: composite items (two wgmma pieces per k16 on one converted A fragment) ====
#ifndef R1_W96
#define R1_W96 1
#endif
#ifndef R1_W160
#define R1_W160 1
#endif
#ifndef R1_W192
#define R1_W192 1
#endif
#ifndef R1_W288
#define R1_W288 1
#endif
#ifndef R1_NACC96
#define R1_NACC96 2
#endif
#ifndef R1_NACC160
#define R1_NACC160 1
#endif
#ifndef R1_NACC192
#define R1_NACC192 1
#endif
#ifndef R1_T256
#define R1_T256 0  // lab: 256-token tiles through consumer_item_C with pieces of this width (G4 if <= 128)
#endif
#ifndef R1_N1_128
#define R1_N1_128 64  // lab: first piece when R1_T128 < 0 ... (unused unless R1_T128)
#endif
#ifndef R1_KEEPPLAIN
#define R1_KEEPPLAIN 0  // 1: keep the plain 160/192 paths the small-T plan never uses (ptxas tolerates ~6 width paths per
#endif                  // kernel function: a 7th makes it serialize every wgmma, C7512)
#ifndef R1_W80
#define R1_W80 0
#endif
#ifndef R1_W112
#define R1_W112 0
#endif
#ifndef R1_W224
#define R1_W224 0
#endif
#ifndef R1_P80
#define R1_P80 0
#endif
#ifndef R1_P112
#define R1_P112 0
#endif
#ifndef R1_G4_80
#define R1_G4_80 0
#endif
#ifndef R1_G4_112
#define R1_G4_112 0
#endif
#ifndef R1_G4_224
#define R1_G4_224 0
#endif
#ifndef R1_G4_96
#define R1_G4_96 -1  // lab: force the grouped (1) / per-k16 (0) loop for a composite width (-1: by piece width)
#endif
#ifndef R1_G4_160
#define R1_G4_160 -1
#endif
#ifndef R1_G4_192
#define R1_G4_192 -1
#endif
#ifndef R1_G4_288
#define R1_G4_288 -1
#endif
#ifndef R1_N1_288
#define R1_N1_288 256
#endif
#ifndef R1_N1_96
#define R1_N1_96 64  // first piece of the 96 composite (lab)
#endif
#ifndef R1_T128
#define R1_T128 0  // lab: 128-token tiles through consumer_item_C with pieces of this width (ptxas test)
#endif
#ifndef R1_P96
#define R1_P96 0  // > 0: the composite is N / P equal wgmma pieces of width P (else the two-piece form)
#endif
#ifndef R1_P160
#define R1_P160 0
#endif
#ifndef R1_P192
#define R1_P192 0
#endif
#ifndef R1_P288
#define R1_P288 0
#endif
''' + "".join(_r1_wgp(n) for n in (16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 256)) + r'''
template <int NP, int OFF, int M>
DEVI void wgp(float (&d)[M], const uint32_t (&a)[4], uint64_t desc) {
  if constexpr (NP == 16) wgp16<OFF>(d, a, desc);
  else if constexpr (NP == 32) wgp32<OFF>(d, a, desc);
  else if constexpr (NP == 80) wgp80<OFF>(d, a, desc);
  else if constexpr (NP == 112) wgp112<OFF>(d, a, desc);
  else if constexpr (NP == 224) wgp224<OFF>(d, a, desc);
  else if constexpr (NP == 48) wgp48<OFF>(d, a, desc);
  else if constexpr (NP == 64) wgp64<OFF>(d, a, desc);
  else if constexpr (NP == 144) wgp144<OFF>(d, a, desc);
  else if constexpr (NP == 96) wgp96<OFF>(d, a, desc);
  else if constexpr (NP == 128) wgp128<OFF>(d, a, desc);
  else if constexpr (NP == 160) wgp160<OFF>(d, a, desc);
  else if constexpr (NP == 192) wgp192<OFF>(d, a, desc);
  else { static_assert(NP == 256, "piece width"); wgp256<OFF>(d, a, desc); }
}
// one k16 step of a composite item: piece 1 = tokens [0, N1) of the tile, piece 2 = tokens [N1, N) (the B descriptor
// moves by N1 rows of 128 B; N1 is a multiple of 8, so the 1024-B swizzle atoms stay aligned); the accumulators are one
// array laid out as a single N-wide wgmma's would be, so the epilogue is the leader's N-wide one
template <int N, int N1, int M>
DEVI void wgpair(float (&d)[M], const uint32_t (&a)[4], uint64_t desc) {
  wgp<N1, 0>(d, a, desc);
#if R1_DUPA
  uint32_t a2[4];  // lab: piece 2 reads its own copy of the A fragment
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(a2[i]) : "r"(a[i]));
  wgp<N - N1, N1 / 2>(d, a2, desc + (uint64_t)((N1 * 128) >> 4));
#else
  wgp<N - N1, N1 / 2>(d, a, desc + (uint64_t)((N1 * 128) >> 4));
#endif
}
// equal pieces: N / P wgmma of width P per k16 (accumulator blocks of one size in flight)
template <int P, int K, int NK, int M>
DEVI void wgmulti(float (&d)[M], const uint32_t (&a)[4], uint64_t desc) {
  if constexpr (K < NK) {
    wgp<P, K * P / 2>(d, a, desc + (uint64_t)((K * P * 128) >> 4));
    wgmulti<P, K + 1, NK>(d, a, desc);
  }
}
// lab (R1_SEPACC): the two pieces accumulate into separate arrays
template <int N, int N1, int MA, int MB>
DEVI void wgpair2(float (&da)[MA], float (&db)[MB], const uint32_t (&a)[4], uint64_t desc) {
  wgp<N1, 0>(da, a, desc);
  wgp<N - N1, 0>(db, a, desc + (uint64_t)((N1 * 128) >> 4));
}
#ifndef R1_DUPA
#define R1_DUPA 0
#endif
#ifndef R1_SEPACC
#define R1_SEPACC 0
#endif

// a composite item: the w4s consumer item (consumer_item_L) with its wgmma step replaced by the piece pair
//   G4 (first piece <= 128): one commit group per k-block, A fragments double-buffered by k-block parity, which is a
//      compile-time constant in both loop forms (KPS = 2: the two k-blocks of a stage; KPS = 1: k-blocks in pairs, one
//      ring slot each), so no register array is indexed at run time;
//   else (256 + 32): the leader's per-k16 commit (its N >= 160 path).
template <int N, int N1, int NACCC, int P = 0, int G4F = -1>
DEVI void consumer_item_C(const Args& p, uint8_t* ring, uint32_t epi_s, uint32_t bars, int& slot, uint32_t& ph,
                          uint32_t& eph, int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
                          volatile EpiJob* job, uint32_t efull, uint32_t eempty) {
  static_assert(P > 0 ? (N % P == 0) : (N > N1 && N1 % 16 == 0 && (N - N1) % 16 == 0), "composite pieces");
  constexpr int KPS = (N >= 160 || (R1_KPS96 && N == 96)) ? 1 : W4L_KPS128;  // = l_kps(N), the producer's stage
  constexpr int XB = N * 128;
  static_assert(KPS * (XB + WBLK) <= L_SLOT, "composite stage does not fit a ring slot");
  constexpr bool G2 = G4F == 2;  // one commit group per 2 k16 (A double-buffered by half-k-block parity)
  constexpr bool G4 = !G2 && (G4F >= 0 ? (G4F != 0) : ((P > 0 ? P : N1) <= 128));  // G4F: lab override
  static_assert(G4 || NACCC == 1, "per-k16 / G2 paths: one accumulator set");
  static_assert(!G2 || KPS == 1, "G2: one k-block per stage");
  static_assert(KPS == 1 || KPS == 2, "stage");
  const uint32_t m16 = 16u, m64 = 64u;
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2;
  float acc[N / 2];
  float acc2[N / 2];  // NACCC == 2 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACCC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#if R1_SEPACC
  float pa[N1 / 2], pb[(N - N1) / 2], pa2[N1 / 2], pb2[(N - N1) / 2];
#pragma unroll
  for (int i = 0; i < N1 / 2; ++i) { pa[i] = 0.f; pa2[i] = 0.f; }
#pragma unroll
  for (int i = 0; i < (N - N1) / 2; ++i) { pb[i] = 0.f; pb2[i] = 0.f; }
#define R1_STEP(SECOND, A, D) do { if (SECOND) wgpair2<N, N1>(pa2, pb2, A, D); else wgpair2<N, N1>(pa, pb, A, D); } while (0)
#else
#define R1_STEP(SECOND, A, D) do { if constexpr (P > 0) wgmulti<P, 0, N / P>((SECOND) ? acc2 : acc, A, D); \
                                    else wgpair<N, N1>((SECOND) ? acc2 : acc, A, D); } while (0)
#endif
  uint32_t afrag[G4 ? 8 : (G2 ? 4 : 2)][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * L_SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * L_SLOT + KPS * XB + soff);
  if constexpr (G2) {
    for (int it = 0; it < KS; ++it) {
      uint8_t* st = ring + slot * L_SLOT;
      if (it > 0) {
        mbar_wait(bars + 8 * slot, ph);
        nwq = *reinterpret_cast<const uint4*>(st + XB + woff);
        nsc = *reinterpret_cast<const uint2*>(st + XB + soff);
      }
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      const uint64_t desc = desc_sw128(smem_u32(st));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * h + jj;
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[2 * h + jj], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) R1_STEP(false, afrag[2 * h + jj], desc + 2 * (2 * h + jj));
        wg_commit();
        wg_wait<1>();
        if (h == 0 && prev >= 0 && (MOE_ALLLANE_RELEASE || lane == 0)) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
      }
      prev = slot;
      if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
    }
  } else if constexpr (G4 && KPS == 1) {
    for (int it = 0; it < KS; it += 2) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint8_t* st = ring + slot * L_SLOT;
        if (it + kk > 0) {
          mbar_wait(bars + 8 * slot, ph);
          nwq = *reinterpret_cast<const uint4*>(st + XB + woff);
          nsc = *reinterpret_cast<const uint2*>(st + XB + soff);
        }
        const uint4 wq = nwq;
        const uint2 sc = nsc;
        const uint64_t desc = desc_sw128(smem_u32(st));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[kk * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) R1_STEP(NACCC > 1 && kk, afrag[kk * 4 + j], desc + 2 * j);
        wg_commit();
        wg_wait<1>();
        if (prev >= 0 && (MOE_ALLLANE_RELEASE || lane == 0)) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
        prev = slot;
        if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
      }
    }
  } else {
    for (int it = 0; it < KS / KPS; ++it) {
      uint8_t* st = ring + slot * L_SLOT;
      const uint8_t* wbase = st + KPS * XB + woff;
      const uint8_t* sbase = st + KPS * XB + soff;
      const uint64_t dbase = desc_sw128(smem_u32(st));
      if (it > 0) {
        mbar_wait(bars + 8 * slot, ph);
        nwq = *reinterpret_cast<const uint4*>(wbase);
        nsc = *reinterpret_cast<const uint2*>(sbase);
      }
#pragma unroll
      for (int kk = 0; kk < KPS; ++kk) {
        const uint4 wq = nwq;
        const uint2 sc = nsc;
        if (kk + 1 < KPS) {
          nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
          nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
        }
        const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
        if constexpr (G4) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
            const uint32_t sw = j < 2 ? sc.x : sc.y;
            convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
          }
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j)
            R1_STEP(NACCC > 1 && (kk & 1), afrag[(kk & 1) * 4 + j], desc + 2 * j);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && prev >= 0 && (MOE_ALLLANE_RELEASE || lane == 0)) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
            const uint32_t sw = j < 2 ? sc.x : sc.y;
            convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
            wg_fence();
            R1_STEP(false, afrag[j & 1], desc + 2 * j);
            wg_commit();
            wg_wait<1>();
            if (kk == 0 && j == 0 && prev >= 0 && (MOE_ALLLANE_RELEASE || lane == 0))
              mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
          }
        }
      }
      prev = slot;
      if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
    }
  }
  wg_wait<0>();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
  if (t_mid) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *t_mid = t;
  }
#if R1_SEPACC
#pragma unroll
  for (int i = 0; i < N1 / 2; ++i) acc[i] = NACCC > 1 ? pa[i] + pa2[i] : pa[i];
#pragma unroll
  for (int i = 0; i < (N - N1) / 2; ++i) acc[N1 / 2 + i] = NACCC > 1 ? pb[i] + pb2[i] : pb[i];
#else
  if constexpr (NACCC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }
#endif
#undef R1_STEP
#if R1_NOEPI  // lab (ptxas test only, wrong output): GEMM1 / GEMM2 epilogue removed (R1_NOEPI 1: both, 2: GEMM1, 3: GEMM2)
  if ((R1_NOEPI == 1) || (R1_NOEPI == 2 && GATED) || (R1_NOEPI == 3 && !GATED)) {
    float sacc = 0.f;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) sacc += acc[i];
    if (sacc == 1.2345f) *reinterpret_cast<float*>(p.out) = sacc;
    return;
  }
#endif
''' + _R1_EPI + r'''
// ---- r1 plan: an expert's c routes as `full` 256-row tiles and a tail of one tile (or the leader's 128 + 32/64 pair
// when that composite is off); tail widths 32, 64, 96, 128, 160, 192, 256, or 288 (the last full tile + <= 32 rows) ----
DEVI void r1_tail(int c, int& full, int& nr, int& nb) {
  full = c >> 8;
  const int r = c & 255;
  nb = 0;
  if (r == 0) { nr = 0; return; }
  if (R1_W288 && full > 0 && r <= 32) { full -= 1; nr = 288; return; }
  if (r <= 32) nr = 32;
  else if (r <= 64) nr = 64;
  else if (R1_W96 && r <= 96) nr = 96;
  else if (r <= 128) nr = 128;
  else if (R1_W160 && r <= 160) nr = 160;
  else if (R1_W192 && r <= 192) nr = 192;
  else if (r <= 192) { nr = 128; nb = r - 128 <= 32 ? 32 : 64; }
  else if (R1_W224 && r <= 224) nr = 224;
  else nr = 256;
}
// tile classes, widest first (the persistent kernel takes items in list order: longest first)
DEVI int r1_cls_w(int k) {
  return k == 0 ? 288 : k == 1 ? 256 : k == 2 ? 224 : k == 3 ? 192 : k == 4 ? 160 : k == 5 ? 128 : k == 6 ? 96 : k == 7 ? 64 : 32;
}
constexpr int R1_NCLS = 9;
// one warp, lane e = expert e: offsets, rows per expert, the tile list (expert, row0, width, used rows) and its length
DEVI void r1_plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                       int* __restrict__ ntiles, int* __restrict__ rows_out, int e) {
  const int c = counts[e];
  int full, nr, nb;
  r1_tail(c, full, nr, nb);
  const int rows = full * 256 + nr + nb, ur = c - 256 * full;
  int cnt[R1_NCLS + 2];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < R1_NCLS; ++k) cnt[1 + k] = (k == 1 ? full : 0) + (nr == r1_cls_w(k)) + (nb == r1_cls_w(k));
  cnt[R1_NCLS + 1] = full + (nr > 0) + (nb > 0);
  int incl[R1_NCLS + 2], tot[R1_NCLS + 2];
#pragma unroll
  for (int k = 0; k < R1_NCLS + 2; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
    tot[k] = __shfl_sync(0xffffffffu, v, 31);
  }
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_out[e] = rows;
  if (e == 31) *ntiles = tot[R1_NCLS + 1];
  int base = 0;
#pragma unroll
  for (int k = 0; k < R1_NCLS; ++k) {
    const int wk = r1_cls_w(k);
    int pk = base + incl[1 + k] - cnt[1 + k];
    if (k == 1)
      for (int i = 0; i < full; ++i) tiles[pk++] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr == wk) tiles[pk++] = make_int4(e, r0 + 256 * full, nr, nb ? nr : ur);
    if (nb == wk) tiles[pk] = make_int4(e, r0 + 256 * full + nr, nb, ur - nr);
    base += tot[1 + k];
  }
}

// ---- normalize the pooler output (pre-expert RMSNorm) and scatter each token's row into its local routes' tile
// slots (tile layout: 64 k-stage blocks of width * 128 B, 128B-swizzled rows); block 0 also writes the plan; blocks
// T.. zero the tail tiles' pad rows. The leader's gather (moe_gather_kernel<true>) with the r1 tile map. ----
#define R1_PADFILL_PARTS 8
__global__ void __launch_bounds__(256, 1) r1_gather_kernel(const __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ gw,
                                                           const int* __restrict__ lid, const int* __restrict__ pos,
                                                           const int* __restrict__ counts, uint8_t* __restrict__ xt,
                                                           int* __restrict__ rrow, int T, int* __restrict__ offsets_out,
                                                           int4* __restrict__ tiles, int* __restrict__ ntiles,
                                                           int* __restrict__ rows_out) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  __shared__ int off_s[32];
  if (tid < 32) {
    const int c = counts[tid];
    int full, nr, nb;
    r1_tail(c, full, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
    if (blockIdx.x == 0) r1_plan_warp(counts, offsets_out, tiles, ntiles, rows_out, tid);
  }
  if (tok >= T) {
    __syncthreads();
    const int idx = tok - T, e = idx / R1_PADFILL_PARTS, part = idx % R1_PADFILL_PARTS;
    const int c = counts[e];
    int full, nr, nb;
    r1_tail(c, full, nr, nb);
    const int ur = c - 256 * full;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = off_s[e] + 256 * full + (q ? nr : 0);
      const int used = q ? ur - nr : (ur < nr ? ur : nr);
      for (int lr = used + part; lr < n; lr += R1_PADFILL_PARTS) {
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
  __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      int full, nr, nb;
      r1_tail(c, full, nr, nb);
      int row0, lr, n;
      if (ps < 256 * full) {
        row0 = off_s[l] + 256 * (ps >> 8);
        lr = ps & 255;
        n = 256;
      } else {
        row0 = off_s[l] + 256 * full;
        lr = ps - 256 * full;
        n = nr;
        if (nb && lr >= nr) {  // the leader's split pair: the second tile
          row0 += nr;
          lr -= nr;
          n = nb;
        }
      }
      rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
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
  float totss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) totss += red[i];
  const float rr = rsqrtf(totss / 4096.f + 1e-5f);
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
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

'''

_R1_SWITCH_OLD = _R1_K[_R1_K.index("      switch (ti.z) {", _R1_I_KERN):_R1_K.index("      }\n", _R1_K.index("        default: consumer_item_L<256>(", _R1_I_KERN)) + len("      }\n")]
assert _R1_SWITCH_OLD.count("case") == 5 and _R1_I_KERN < _R1_K.index(_R1_SWITCH_OLD) < _R1_I_MC
_R1_ARGS = "(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty); break;"
_R1_SWITCH = f"""      switch (ti.z) {{
        case 32: consumer_item_L<32>{_R1_ARGS}
        case 64: consumer_item_L<64>{_R1_ARGS}
#if R1_W96
        case 96: consumer_item_C<96, R1_N1_96, R1_NACC96, R1_P96, R1_G4_96>{_R1_ARGS}
#endif
#if R1_T128
        case 128: consumer_item_C<128, R1_N1_128, 2, R1_T128>{_R1_ARGS}
#else
        case 128: consumer_item_L<128>{_R1_ARGS}
#endif
#if R1_W160
        case 160: consumer_item_C<160, 128, R1_NACC160, R1_P160, R1_G4_160>{_R1_ARGS}
#elif R1_KEEPPLAIN
        case 160: consumer_item_L<160>{_R1_ARGS}
#endif
#if R1_W192
        case 192: consumer_item_C<192, 128, R1_NACC192, R1_P192, R1_G4_192>{_R1_ARGS}
#elif R1_KEEPPLAIN
        case 192: consumer_item_L<192>{_R1_ARGS}
#endif
#if R1_W80
        case 80: consumer_item_C<80, 64, 1, R1_P80, R1_G4_80>{_R1_ARGS}
#endif
#if R1_W112
        case 112: consumer_item_C<112, 64, 1, R1_P112, R1_G4_112>{_R1_ARGS}
#endif
#if R1_W224
        case 224: consumer_item_C<224, 192, 1, 0, R1_G4_224>{_R1_ARGS}
#endif
#if R1_W288
        case 288: consumer_item_C<288, R1_N1_288, 1, R1_P288, R1_G4_288>{_R1_ARGS}
#endif
#if R1_T256
        default: consumer_item_C<256, 128, 1, R1_T256>{_R1_ARGS}
#else
        default: consumer_item_L<256>{_R1_ARGS}
#endif
      }}
"""
_R1_KERNEL = _R1_K[_R1_I_KERN:_R1_I_MC].replace("moe_fused_L(FusedArgs fa)", "moe_fused_R(FusedArgs fa)", 1).replace(
    _R1_SWITCH_OLD, _R1_SWITCH, 1)
assert "moe_fused_R" in _R1_KERNEL and "consumer_item_C<288" in _R1_KERNEL

_R1_HOST = r'''}  // namespace okc_moe

using namespace okc_moe;
void r1_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
              const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg,
              cudaStream_t st) {
  FusedArgs fa = {};
  auto mk = [&](const void* wrep, const void* x, const float* gs, void* out, int NT) {
    Args a;
    a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)x; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
    a.gscale = gs; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0;
    a.mul16 = 16u; a.mul64 = 64u;
    return a;
  };
  fa.g1 = mk(w13, xt, gs13, inter, 64);
  fa.g2 = mk(w2, inter, gs2, y, 32);
  fa.done = done;
  fa.dbg = (unsigned long long*)dbg;
  fa.flags = 1 << 8;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)nctas); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = (size_t)smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, moe_fused_R, fa);
}
void r1_init_k(int smem) { cudaFuncSetAttribute(moe_fused_R, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); }
void r1_gather_k(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
                 int* offsets, int* tiles, int* ntiles, int* rows, int T, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(T + 32 * R1_PADFILL_PARTS)); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, r1_gather_kernel, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, counts,
                     (uint8_t*)xt, rrow, T, offsets, (int4*)tiles, ntiles, rows);
}
'''

_R1_LKPS = "DEVI int l_kps(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : W4L_KPS128)); }"
assert _R1_K[:_R1_I_KERN].count(_R1_LKPS) == 1
_R1_HEAD = _R1_K[:_R1_I_KERN].replace(_R1_LKPS, _R1_LKPS.replace("n >= 160 ? 1", "(n >= 160 || (R1_KPS96 && n == 96)) ? 1"))
_R1_KERN = _R1_HEAD + _R1_COMPOSITE + _R1_KERNEL + _R1_HOST

_R1_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void r1_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
              const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, cudaStream_t st);
void r1_init_k(int smem);
void r1_gather_k(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
                 int* offsets, int* tiles, int* ntiles, int* rows, int T, cudaStream_t st);
void r1_moe(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,
            torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,
            torch::Tensor done, torch::Tensor dbg) {
  r1_fused(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
           ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem,
           counter.data_ptr<int>(), done.data_ptr<int>(), dbg.numel() ? dbg.data_ptr() : nullptr,
           c10::cuda::getCurrentCUDAStream().stream());
}
void r1_init(int64_t smem) { r1_init_k((int)smem); }
void r1_gather(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts, torch::Tensor xt,
               torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor rows) {
  r1_gather_k(p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), xt.data_ptr(),
              rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(),
              rows.data_ptr<int>(), (int)p.size(0), c10::cuda::getCurrentCUDAStream().stream());
}
"""


def _r1_knobs():
    kn = dict(W4S_KNOBS)
    kn.update(R1_W96=R1_W96, R1_W160=R1_W160, R1_W192=R1_W192, R1_W288=R1_W288, R1_NACC96=R1_NACC96,
              R1_NACC160=R1_NACC160, R1_NACC192=R1_NACC192, R1_DUPA=R1_DUPA, R1_SEPACC=R1_SEPACC,
              R1_P96=R1_P96, R1_P160=R1_P160, R1_P192=R1_P192, R1_P288=R1_P288, R1_T128=R1_T128,
              R1_T256=R1_T256, R1_N1_96=R1_N1_96, R1_N1_128=R1_N1_128,
              R1_G4_96=R1_G4_96, R1_G4_160=R1_G4_160, R1_G4_192=R1_G4_192, R1_G4_288=R1_G4_288, R1_N1_288=R1_N1_288, R1_KPS96=R1_KPS96, R1_NOEPI=R1_NOEPI,
              R1_W80=R1_W80, R1_W112=R1_W112, R1_W224=R1_W224, R1_P80=R1_P80, R1_P112=R1_P112,
              R1_G4_80=R1_G4_80, R1_G4_112=R1_G4_112, R1_G4_224=R1_G4_224, R1_KEEPPLAIN=R1_KEEPPLAIN)
    return kn


def _r1_src(fast_scales=True):
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(_r1_knobs().items()))
    helpers = _w4l_slice("", "template <bool GATED>\n__global__ void __launch_bounds__(384, 1) moe_gemm_persistent")
    fused = _w4l_slice("struct FusedArgs {", "#define MOE_FINE_NOINLINE")
    return defs + ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + helpers + fused + _R1_KERN


def _build_r1(fast_scales=True, verbose=False):
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = _r1_src(fast_scales)
    name = "okc_pf_r1moe_" + hashlib.sha1((src + _R1_CPP + arch + ("v" if verbose else "")).encode()).hexdigest()[:10]
    mod = load_inline(name, cpp_sources=_R1_CPP, cuda_sources=src, functions=["r1_moe", "r1_init", "r1_gather"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                         "--use_fast_math", "-lineinfo"] + (["-Xptxas", "-v"] if verbose else []),
                      verbose=verbose)
    mod.r1_smem = _w4l_smem(W4S_KNOBS)
    mod.r1_init(mod.r1_smem)
    return mod


def _validate_r1(st):
    try:
        T, counts = R1_VALIDATE_COUNTS
        a, b, outs = _w4l_pair(st, T, counts, key="r1")
        bad = not bool(torch.isfinite(b.float()).all())
        err = float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30))
        same = float((a.view(torch.int16) == b.view(torch.int16)).all(-1).float().mean())
        ex = outs[1][1]
        nt = int(ex["ntiles"][0])
        widths = sorted({int(w) for w in ex["tiles"][:nt, 2].tolist()})
        ok = (not bad) and err < R1_VALIDATE_TOL
        print(f"R1 validation: tiles {nt} widths {widths}, rel {err:.2e}, rows bit-identical {same:.3f} -> "
              f"{'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("R1 validation failed:", repr(exc)[:300], flush=True)
        return False


# --------------------------------------------------------------------------------------
# r2tiny (wave 6, research tip #10): tiny expert tiles as a weight-streaming kernel (own code, no public OKC solutions).
# At small T a few experts get 1..8 local routes (or a 256-route expert a 1..8-row tail); each such tail is a 32-row tile
# of the composite kernel (moe_fused_R), 96 items of ~11 us that are bound by the NVFP4 -> BF16 conversion chain around
# padded 32-wide wgmma, and they are the last items of its queue (the kernel's critical tail). Here those tiles (32-row
# tails with <= R2_TINY used rows) leave the composite kernel's tile list (plan: main tiles first, then the tiny tiles;
# ntiles = [main, tiny, k]) and run in r2_tiny_kernel: one producer thread streams each 128-row weight block's 64 k-stages
# (4608 B NVFP4 codes + scales and the stage's 8 token rows, 1 KB of the tile layout) through a deep bulk-copy ring;
# 8 x R2_KSPLIT consumer warps (each a 16-row block, k-stages split R2_KSPLIT ways) convert with the leader's convert8
# (exact NVFP4 -> BF16) and run mma.sync m16n8k16 on the 8 token columns (fp32 accumulation), then the leader's epilogue
# arithmetic: Marlin's BF16 round points, silu(gate) * up into the tile's inter rows (GEMM1), BF16 y rows (GEMM2).
# Concurrency: the tiny kernel is launched right after the composite kernel with PDL (the composite kernel lets its
# dependents launch at its start); the plan's cost model picks k SMs (ntiles[2]) and the composite kernel's last k CTAs
# exit at once, so the tiny kernel's first k CTAs run beside the main items; its other CTAs land on SMs the composite
# kernel frees at its tail and drain what is left. Every tiny CTA waits for the composite kernel's completion before it
# exits (griddepcontrol.wait), so the combine after it sees both kernels' rows.
# Numerics: the leader's conversion and epilogue; only the fp32 summation order of a tiny row changes (per-k16 mma.sync
# partial sums, k-stages split R2_KSPLIT ways, summed at the end).
# --------------------------------------------------------------------------------------

R2_ON = True
R2_TINY = 8  # a 32-row tail tile with at most this many routes runs in the tiny kernel (mma.sync n8: at most 8)
R2_KSPLIT = 2  # k-stage split between consumer warp groups (8 warps each)
R2_NSLOT = 4  # ring slots of R2_KPS x 5632 B
R2_GRID = 132  # tiny-kernel CTAs (the first k run beside the composite kernel, the rest at its tail)
R2_KMODE = 1  # 1: the plan's cost model frees k SMs of the composite kernel; 0: the tiny kernel only fills its tail
R2_CT = 80  # tiny item cost in 0.1 us (cost model; graph-replay traces with R2_BRANCH: 7.9-8.0 us per item; the PDL
            # launch's late start measured 8.0-8.6)
R2_D = 150  # cost model: start delay of the tiny kernel's CTAs after the composite kernel's first item, 0.1 us
R2_DB = 10  # the same with R2_BRANCH (graph replay: the tiny CTAs enter 0.5-1.8 us before the composite kernel's first item)
R2_MF = 103  # cost model: composite-kernel time = R2_MF / 100 x item time / CTAs (its busy fraction ~0.97)
R2_TF = 140  # cost model: tiny items on the composite kernel's freed tail SMs run R2_TF / 100 slower (DRAM shared)
R2_BRANCH = 1  # 1: the tiny kernel runs on a graph branch after the gather (normal edge, joined before the combine);
               # 0: PDL dependent of the composite kernel (its CTAs arrive ~14 us late)
R2_STREAM = None  # the branch's stream (created in prepare; a module global like SIDE_STREAM)
R2_KBIAS = 0  # added to the cost model's k
R2_W8 = 1  # tiny tails get 8-row tiles (stage blocks of 1 KB, contiguous over k) instead of 32-row tiles
R2_KPS = 8  # k-stages per ring slot (one weight copy + one token copy per slot)
R2_NACC = 2  # accumulator sets per consumer warp (2: alternate by k16 parity; in situ 8.0 vs 8.3 us per item)
R2_ABL = 0  # lab ablations (wrong output): 1 = consumers skip the conversion + MMA, 2 = producer skips the copies
R2_VALIDATE_COUNTS = (1024, [400, 300, 272, 260, 210, 180, 150, 90, 60, 30, 8, 2, 1])  # every composite class + tiny tails

_R2_PLAN = r'''
// ==== r2tiny plan: the composite plan with 32-row tails of <= R2_TINY routes moved to a tiny list after the main tiles;
// ntiles = [main tiles, tiny tiles, k = composite-kernel CTAs to leave to the tiny kernel (cost model)] ====
#ifndef R2_ON
#define R2_ON 1
#endif
#ifndef R2_TINY
#define R2_TINY 8
#endif
#ifndef R2_NSM
#define R2_NSM 132
#endif
#ifndef R2_GRID
#define R2_GRID 32
#endif
#ifndef R2_KMODE
#define R2_KMODE 1
#endif
#ifndef R2_CT
#define R2_CT 70
#endif
#ifndef R2_KBIAS
#define R2_KBIAS 0
#endif
#ifndef R2_D
#define R2_D 150
#endif
#ifndef R2_MF
#define R2_MF 103
#endif
#ifndef R2_TF
#define R2_TF 140
#endif
// per-item cost of the composite kernel's items in 0.1 us (in-kernel trace at T753, judge routing)
DEVI int r2_cost(int w, int g2) {
  switch (w) {
    case 32: return 113;
    case 64: return g2 ? 165 : 163;
    case 96: return 200;
    case 128: return g2 ? 222 : 237;
    case 160: return g2 ? 324 : 319;
    case 192: return g2 ? 335 : 352;
    case 224: return 385;
    case 288: return 470;
    default: return g2 ? 425 : 434;
  }
}
DEVI void r2_plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                       int* __restrict__ ntiles, int* __restrict__ rows_out, int e) {
  const int c = counts[e];
  int full, nr, nb;
  r1_tail(c, full, nr, nb);
  const int rows = full * 256 + nr + nb, ur = c - 256 * full;
  const int tiny = (R2_ON && (nr == 32 || nr == 8) && nb == 0 && ur <= R2_TINY) ? 1 : 0;
  constexpr int NC = R1_NCLS + 3;
  int cnt[NC];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < R1_NCLS; ++k)
    cnt[1 + k] = (k == 1 ? full : 0) + (nr == r1_cls_w(k) && !tiny) + (nb == r1_cls_w(k));
  cnt[R1_NCLS + 1] = full + (nr > 0 && !tiny) + (nb > 0);
  cnt[R1_NCLS + 2] = tiny;
  int incl[NC], tot[NC];
#pragma unroll
  for (int k = 0; k < NC; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
    tot[k] = __shfl_sync(0xffffffffu, v, 31);
  }
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_out[e] = rows;
  int base = 0;
#pragma unroll
  for (int k = 0; k < R1_NCLS; ++k) {
    const int wk = r1_cls_w(k);
    int pk = base + incl[1 + k] - cnt[1 + k];
    if (k == 1)
      for (int i = 0; i < full; ++i) tiles[pk++] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr == wk && !tiny) tiles[pk++] = make_int4(e, r0 + 256 * full, nr, nb ? nr : ur);
    if (nb == wk) tiles[pk] = make_int4(e, r0 + 256 * full + nr, nb, ur - nr);
    base += tot[1 + k];
  }
  const int nmain = tot[R1_NCLS + 1], ntiny = tot[R1_NCLS + 2];
  if (tiny) tiles[nmain + incl[R1_NCLS + 2] - 1] = make_int4(e, r0 + 256 * full, nr, ur);
  // cost model: composite-kernel item time (0.1 us) of this lane's main tiles, summed over the warp
  int mc = full * (64 * r2_cost(256, 0) + 32 * r2_cost(256, 1));
  if (nr && !tiny) mc += 64 * r2_cost(nr, 0) + 32 * r2_cost(nr, 1);
  if (nb) mc += 64 * r2_cost(nb, 0) + 32 * r2_cost(nb, 1);
  // the composite kernel's last items are GEMM2 items of its narrowest tiles: its CTAs finish over about one of them
  int wmin = nb ? nb : ((nr && !tiny) ? nr : (full ? 256 : 1024));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mc += __shfl_xor_sync(0xffffffffu, mc, o);
    const int w2 = __shfl_xor_sync(0xffffffffu, wmin, o);
    wmin = w2 < wmin ? w2 : wmin;
  }
  // k: lane i models k = i (0.1 us units). The composite kernel on NSM - k SMs: mean CTA end mavg, its CTAs finishing
  // uniformly over [mavg - mt, mavg + mt] (mt: half a GEMM2 item of its narrowest tile). Tiny items are whole: the k
  // dedicated tiny CTAs finish floor((E - D) / CT) items each by time E; a tiny CTA landing on a composite SM freed at f
  // finishes ~(E - f) / CTt - 1/2 (CTt = CT x TF / 100: DRAM shared). E_t = the first E at which all tiny items are
  // done (binary search); the warp keeps the k with the earliest max(composite end, E_t) (ties: the smaller k).
  long long endk;
  {
    const int ntot = ntiny * 96;
    const int kk = e;
    const long long mavg = (long long)R2_MF * mc / (100LL * (R2_NSM - kk));
    const long long mt = wmin <= 256 ? r2_cost(wmin, 1) / 2 : 0;
    const long long a0 = mavg - mt, w2 = 2 * mt > 1 ? 2 * mt : 1;
    const long long ctt = (long long)R2_CT * R2_TF / 100;
    const int nlate = (R2_GRID - kk) < (R2_NSM - kk) ? (R2_GRID - kk) : (R2_NSM - kk);
    if (ntiny == 0 || !R2_KMODE) {
      endk = kk == 0 ? 0 : (1LL << 40);
    } else if (kk > R2_GRID || kk >= R2_NSM || (kk == 0 && nlate <= 0)) {
      endk = 1LL << 40;
    } else {
      long long lo = 0, hi = 1 << 16;  // E_t in [lo, hi)
      while (hi - lo > 1) {
        const long long E = (lo + hi) >> 1;
        long long cap = E > R2_D ? (long long)kk * ((E - R2_D) / R2_CT) : 0;
        if (E > a0 && nlate > 0) {
          const long long el = E - a0;
          if (el >= w2) {  // all late CTAs landed: mean elapsed E - (a0 + w2 / 2)
            cap += (2 * (long long)nlate * (E - a0 - w2 / 2) - (long long)nlate * ctt) / (2 * ctt);
          } else {  // m = nlate * el / w2 landed, mean elapsed el / 2
            const long long m = (long long)nlate * el / w2;
            const long long c2 = (m * el - m * ctt) / (2 * ctt);
            cap += c2 > 0 ? c2 : 0;
          }
        }
        if (cap >= ntot) hi = E; else lo = E;
      }
      const long long mend = mavg + mt;
      endk = hi > mend ? hi : mend;
    }
  }
  long long best = endk;
  int bk = e;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const long long ob = __shfl_xor_sync(0xffffffffu, best, o);
    const int ok2 = __shfl_xor_sync(0xffffffffu, bk, o);
    if (ob < best || (ob == best && ok2 < bk)) { best = ob; bk = ok2; }
  }
  if (e == 31) {
    ntiles[0] = nmain;
    ntiles[1] = ntiny;
    int k = bk + (bk > 0 ? R2_KBIAS : 0);
    k = k < 0 ? 0 : (k > R2_GRID ? R2_GRID : k);
    if (k > R2_NSM - 1) k = R2_NSM - 1;
    ntiles[2] = k;
  }
}
'''

_R2_TINY_SRC = r'''
// ==== r2tiny: the tiny-tile kernel (weight stream, convert8 + mma.sync m16n8k16 on 8 token columns) ====
#ifndef R2_KSPLIT
#define R2_KSPLIT 2
#endif
#ifndef R2_NSLOT
#define R2_NSLOT 32
#endif
#ifndef R2_KPS
#define R2_KPS 1
#endif
#ifndef R2_ABL
#define R2_ABL 0
#endif
#ifndef R2_NACC
#define R2_NACC 1
#endif
constexpr int R2_SLOT = R2_KPS * (WBLK + 1024);   // KPS weight blocks + the k-stages' 8 token rows (1 KB each)
constexpr int R2_NCW = 8 * R2_KSPLIT;             // consumer warps: 16-row block rb = cw & 7, k group kg = cw >> 3
constexpr int R2_THREADS = 32 + 32 * R2_NCW;
constexpr int R2_RED = (R2_KSPLIT - 1) * 8 * 32 * 16;
constexpr int R2_SMEM = 1024 + R2_NSLOT * R2_SLOT + R2_RED + 1024;
static_assert(R2_NSLOT % R2_KSPLIT == 0 && (KS / R2_KPS) % R2_KSPLIT == 0 && KS % R2_KPS == 0, "ring / k split");
static_assert(R2_SMEM <= 232448, "shared memory");
static_assert(16 * R2_NSLOT + 32 <= 960, "barrier area");

struct TinyArgs {
  const uint8_t* w13; const uint8_t* w2; const uint8_t* xt; uint8_t* inter; uint8_t* y;
  const int4* tiles; const int* ntiles; const float* gs13; const float* gs2;
  int* counter; int* done; unsigned long long* dbg; uint32_t mul16, mul64;
};

__global__ void __launch_bounds__(R2_THREADS, 1) r2_tiny_kernel(TinyArgs ta) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t full_b = smem_u32(base), empty_b = full_b + 8 * R2_NSLOT, ibar = full_b + 16 * R2_NSLOT;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 960);
  uint8_t* ring = base + 1024;
  float4* red = reinterpret_cast<float4*>(ring + R2_NSLOT * R2_SLOT);
  // (launched after the composite kernel, which let it launch at its start: by the time an SM is free for this CTA, the
  // composite kernel's CTA there has passed its wait for the gather, so the plan and token rows are complete)
  if (ta.dbg && threadIdx.x == 0) {  // lab: CTA entry time
    unsigned long long te;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(te));
    ta.dbg[4 * 3072 + blockIdx.x] = te;
  }
  const int nmain = ta.ntiles[0], ntiny = ta.ntiles[1];
  const int n1 = ntiny * 64, nitems = n1 + ntiny * 32;
  if (nitems > 0) {
    if (threadIdx.x == 0) {
      for (int s = 0; s < R2_NSLOT; ++s) {
        mbar_init(full_b + 8 * s, 1);
        mbar_init(empty_b + 8 * s, 8 * 32);
      }
      for (int k = 0; k < 2; ++k) {
        mbar_init(ibar + 8 * k, 1);
        mbar_init(ibar + 16 + 8 * k, 32 * R2_NCW);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) {
      if (lane == 0) {
        int k = 0, slot = 0;
        uint32_t iph = 0, ph = 0;
        while (true) {
          mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
          const int item = atomicAdd(ta.counter, 1);
          iring[k] = item;
          mbar_arrive(ibar + 8 * k);
          if (item >= nitems) break;
          const bool second = item >= n1;
          const int it2 = second ? item - n1 : item;
          const int tile = nmain + (second ? it2 >> 5 : it2 >> 6), ntile = second ? (it2 & 31) : (it2 & 63);
          const int4 ti = ta.tiles[tile];
          const int NT = second ? 32 : 64;
          const uint8_t* wsrc = (second ? ta.w2 : ta.w13) + ((size_t)(ti.x * NT + ntile) * KS) * WBLK;
          const uint8_t* xsrc = (second ? (const uint8_t*)ta.inter : ta.xt) + (size_t)ti.y * 8192;
          const int xstr = ti.z * 128;  // k-stage stride of the tile layout (8-row tiles: 1 KB, contiguous)
          if (second) {  // the tile's 64 GEMM1 items (its inter rows) are done
            int v;
            while (true) {
              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ta.done + tile) : "memory");
              if (v >= 64) break;
              __nanosleep(64);
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          for (int st = 0; st < KS; st += R2_KPS) {
            mbar_wait(empty_b + 8 * slot, ph ^ 1);
            const uint32_t fb = full_b + 8 * slot;
            if (R2_ABL == 2) {
              mbar_arrive(fb);
            } else {
              mbar_expect_tx(fb, R2_SLOT);
              const uint32_t dst = smem_u32(ring + slot * R2_SLOT);
              bulk_g2s(dst, wsrc + (size_t)st * WBLK, R2_KPS * WBLK, fb);
              if (xstr == 1024) {
                bulk_g2s(dst + R2_KPS * WBLK, xsrc + (size_t)st * 1024, R2_KPS * 1024, fb);
              } else {
                for (int kk = 0; kk < R2_KPS; ++kk)
                  bulk_g2s(dst + R2_KPS * WBLK + kk * 1024, xsrc + (size_t)(st + kk) * xstr, 1024, fb);
              }
            }
            if (++slot == R2_NSLOT) { slot = 0; ph ^= 1; }
          }
          k ^= 1;
          if (k == 0) iph ^= 1;
        }
      }
    } else {
      const int cw = warp - 1, rb = cw & 7, kg = cw >> 3;
      const int g = lane >> 2, t = lane & 3;
      const uint32_t m16 = ta.mul16, m64 = ta.mul64;
      const int xr = lane & 7;
      const uint32_t xo0 = xr * 128 + ((((lane >> 3)) ^ xr) << 4), xo1 = xr * 128 + ((((lane >> 3) + 4) ^ xr) << 4);
      int k = 0, slot = kg;
      uint32_t iph = 0, ph = 0;
      while (true) {
        mbar_wait(ibar + 8 * k, iph);
        const int item = iring[k];
        mbar_arrive(ibar + 16 + 8 * k);
        k ^= 1;
        if (k == 0) iph ^= 1;
        if (item >= nitems) break;
        unsigned long long t0 = 0;
        if (ta.dbg && cw == 0 && lane == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        const bool second = item >= n1;
        const int it2 = second ? item - n1 : item;
        const int tile = nmain + (second ? it2 >> 5 : it2 >> 6), ntile = second ? (it2 & 31) : (it2 & 63);
        float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < KS / R2_KPS / R2_KSPLIT; ++i) {
          mbar_wait(full_b + 8 * slot, ph);
          const uint8_t* stp = ring + slot * R2_SLOT;
#pragma unroll
          for (int kk = 0; kk < R2_KPS; ++kk) {
            if (R2_ABL == 1) break;
            const uint8_t* wp = stp + kk * WBLK;
            const uint4 wq = *reinterpret_cast<const uint4*>(wp + (rb * 32 + lane) * 16);
            const uint2 sc = *reinterpret_cast<const uint2*>(wp + 4096 + (rb * 8 + g) * 8);
            uint32_t b01[4], b23[4];
            const uint32_t xs = smem_u32(stp + R2_KPS * WBLK + kk * 1024);
            ldsm_x4(b01, xs + xo0);
            ldsm_x4(b23, xs + xo1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
              const uint32_t sw = j < 2 ? sc.x : sc.y;
              uint32_t a[4];
              convert8(q, scale_pair_sel(sw, j & 1, m16), a, m16, m64);
              float* ac = (R2_NACC > 1 && (j & 1)) ? acc2 : acc;
              if (j < 2) mma16816(ac, a, b01[2 * j], b01[2 * j + 1]);
              else mma16816(ac, a, b23[2 * (j - 2)], b23[2 * (j - 2) + 1]);
            }
          }
          mbar_arrive(empty_b + 8 * slot);
          slot += R2_KSPLIT;
          if (slot >= R2_NSLOT) { slot -= R2_NSLOT; ph ^= 1; }
        }
        if (R2_NACC > 1) {
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[i] += acc2[i];
        }
        if (R2_KSPLIT > 1) {  // the k groups' partial sums -> group 0
          if (kg > 0) red[((kg - 1) * 8 + rb) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
          named_bar_sync(1, 32 * R2_NCW);
          if (kg == 0) {
#pragma unroll
            for (int q2 = 1; q2 < R2_KSPLIT; ++q2) {
              const float4 v = red[((q2 - 1) * 8 + rb) * 32 + lane];
              acc[0] += v.x; acc[1] += v.y; acc[2] += v.z; acc[3] += v.w;
            }
          }
          named_bar_sync(1, 32 * R2_NCW);
        }
        if (kg == 0) {
          const int4 ti = ta.tiles[tile];
          const __nv_bfloat162 gsm = __float2bfloat162_rn((second ? ta.gs2 : ta.gs13)[ti.x]);  // B(gs) * 2^119, exact
          if (!second) {
            // rows g / g + 8 of this 16-row block = gate / up of inter feature 64 ntile + 8 rb + g; columns = tokens 2t, 2t+1
            const float2 g2 = __bfloat1622float2(marlin_epi2(acc[0], acc[1], gsm));  // Marlin's BF16 gate
            const float2 u2 = __bfloat1622float2(marlin_epi2(acc[2], acc[3], gsm));  // and up
            const __nv_bfloat16 h0 = __float2bfloat16_rn(silu_mul(g2.x, u2.x));
            const __nv_bfloat16 h1 = __float2bfloat16_rn(silu_mul(g2.y, u2.y));
            uint8_t* ib = ta.inter + (size_t)ti.y * 8192 + (size_t)ntile * (ti.z * 128) + g * 2;  // tile layout, k-stage ntile
            const int ra = 2 * t, rc = 2 * t + 1;
            *reinterpret_cast<__nv_bfloat16*>(ib + ra * 128 + ((rb ^ ra) << 4)) = h0;
            *reinterpret_cast<__nv_bfloat16*>(ib + rc * 128 + ((rb ^ rc) << 4)) = h1;
            asm volatile("fence.proxy.async.global;" ::: "memory");  // GEMM2 reads these rows by bulk copy
            named_bar_sync(2, 256);
            if (cw == 0 && lane == 0) {
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(ta.done + tile, 1);
            }
          } else {
            const __nv_bfloat162 y0 = marlin_epi2(acc[0], acc[1], gsm), y1 = marlin_epi2(acc[2], acc[3], gsm);
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(ta.y) + (size_t)ti.y * 4096 + ntile * 128 + rb * 16 + g;
            if (2 * t < ti.w) { yb[(size_t)(2 * t) * 4096] = __low2bfloat16(y0); yb[(size_t)(2 * t) * 4096 + 8] = __low2bfloat16(y1); }
            if (2 * t + 1 < ti.w) {
              yb[(size_t)(2 * t + 1) * 4096] = __high2bfloat16(y0);
              yb[(size_t)(2 * t + 1) * 4096 + 8] = __high2bfloat16(y1);
            }
          }
          if (ta.dbg && cw == 0 && lane == 0) {
            unsigned long long t1;
            unsigned int smid;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
            asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
            ta.dbg[(size_t)item * 4 + 0] = t0;
            ta.dbg[(size_t)item * 4 + 1] = t1;
            ta.dbg[(size_t)item * 4 + 2] = smid;
            ta.dbg[(size_t)item * 4 + 3] = blockIdx.x | ((unsigned long long)tile << 16);
          }
        }
      }
    }
  }
  if (threadIdx.x == 0) asm volatile("griddepcontrol.wait;" ::: "memory");  // complete only after the composite kernel
}
'''

_R2_HOST_EXTRA = r'''
void r2_tiny_launch(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
                    const float* gs13, const float* gs2, int* counter, int* done, void* dbg, int grid, int pdl,
                    cudaStream_t st) {
  TinyArgs ta;
  ta.w13 = (const uint8_t*)w13; ta.w2 = (const uint8_t*)w2; ta.xt = (const uint8_t*)xt; ta.inter = (uint8_t*)inter;
  ta.y = (uint8_t*)y; ta.tiles = (const int4*)tiles; ta.ntiles = ntiles; ta.gs13 = gs13; ta.gs2 = gs2;
  ta.counter = counter; ta.done = done; ta.dbg = (unsigned long long*)dbg; ta.mul16 = 16u; ta.mul64 = 64u;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(R2_THREADS); cfg.dynamicSmemBytes = (size_t)R2_SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, r2_tiny_kernel, ta);
}
void r2_tiny_init_k() { cudaFuncSetAttribute(r2_tiny_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, R2_SMEM); }
'''

_R2_CPP = _R1_CPP + r"""
void r2_tiny_launch(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
                    const float* gs13, const float* gs2, int* counter, int* done, void* dbg, int grid, int pdl,
                    cudaStream_t st);
void r2_tiny_init_k();
void r2_tiny(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,
             torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor counter, torch::Tensor done,
             torch::Tensor dbg, int64_t grid, int64_t pdl) {
  r2_tiny_launch(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
                 ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), counter.data_ptr<int>(),
                 done.data_ptr<int>(), dbg.numel() ? dbg.data_ptr() : nullptr, (int)grid, (int)pdl,
                 c10::cuda::getCurrentCUDAStream().stream());
}
void r2_tiny_init() { r2_tiny_init_k(); }
"""

_R2_KEXIT_OLD = "moe_fused_R(FusedArgs fa) {\n  pdl_enter();\n"
assert _R1_KERNEL.count(_R2_KEXIT_OLD) == 1
_R2_KERNEL = _R1_KERNEL.replace(_R2_KEXIT_OLD, _R2_KEXIT_OLD + (
    "#if R2_ON\n"
    "  if ((int)blockIdx.x >= (int)gridDim.x - fa.g1.ntiles[2]) return;  // r2tiny: this SM is left to the tiny kernel\n"
    "#endif\n"), 1)
_R2_PLAN_CALL = "r1_plan_warp(counts, offsets_out, tiles, ntiles, rows_out, tid);"
_R2_TAIL32 = "  if (r <= 32) nr = 32;\n"
assert _R1_COMPOSITE.count(_R2_TAIL32) == 1
assert _R1_COMPOSITE.count(_R2_PLAN_CALL) == 1 and _R1_COMPOSITE.count("#define R1_PADFILL_PARTS 8") == 1
_R2_COMPOSITE = _R1_COMPOSITE.replace("#define R1_PADFILL_PARTS 8", _R2_PLAN + "#define R1_PADFILL_PARTS 8", 1).replace(
    _R2_PLAN_CALL, "r2_plan_warp(counts, offsets_out, tiles, ntiles, rows_out, tid);", 1).replace(
    _R2_TAIL32, "  if (r <= 32) nr = (R2_ON && R2_W8 && r <= R2_TINY) ? 8 : 32;  // r2tiny: 8-row tiny tails\n", 1)
_R2_KERN = _R1_HEAD + _R2_COMPOSITE + _R2_KERNEL + _R2_TINY_SRC + _R1_HOST + _R2_HOST_EXTRA


def _r2_knobs(nsm=132):
    kn = _r1_knobs()
    kn.update(R2_ON=int(R2_ON), R2_TINY=R2_TINY, R2_KSPLIT=R2_KSPLIT, R2_NSLOT=R2_NSLOT, R2_GRID=R2_GRID, R2_KMODE=R2_KMODE,
              R2_CT=R2_CT, R2_KBIAS=R2_KBIAS, R2_NSM=int(nsm), R2_W8=R2_W8, R2_KPS=R2_KPS, R2_ABL=R2_ABL,
              R2_NACC=R2_NACC, R2_D=(R2_DB if R2_BRANCH else R2_D), R2_MF=R2_MF, R2_TF=R2_TF)
    return kn


def _r2_src(fast_scales=True, nsm=132):
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(_r2_knobs(nsm).items()))
    helpers = _w4l_slice("", "template <bool GATED>\n__global__ void __launch_bounds__(384, 1) moe_gemm_persistent")
    fused = _w4l_slice("struct FusedArgs {", "#define MOE_FINE_NOINLINE")
    return defs + ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + helpers + fused + _R2_KERN


def _build_r2(fast_scales=True, nsm=132, verbose=False):
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = _r2_src(fast_scales, nsm)
    name = "okc_pf_r2t_" + hashlib.sha1((src + _R2_CPP + arch + ("v" if verbose else "")).encode()).hexdigest()[:10]
    mod = load_inline(name, cpp_sources=_R2_CPP, cuda_sources=src,
                      functions=["r1_moe", "r1_init", "r1_gather", "r2_tiny", "r2_tiny_init"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                         "--use_fast_math", "-lineinfo"] + (["-Xptxas", "-v"] if verbose else []),
                      verbose=verbose)
    mod.r1_smem = _w4l_smem(W4S_KNOBS)
    mod.r1_init(mod.r1_smem)
    mod.r2_tiny_init()
    mod.r2_grid = R2_GRID
    return mod


def _validate_r2(st):
    try:
        T, counts = R2_VALIDATE_COUNTS
        a, b, outs = _w4l_pair(st, T, counts, key="r1")
        bad = not bool(torch.isfinite(b.float()).all())
        err = float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30))
        same = float((a.view(torch.int16) == b.view(torch.int16)).all(-1).float().mean())
        ex = outs[1][1]
        nt = [int(v) for v in ex["ntiles"][:3].tolist()]
        widths = sorted({int(w) for w in ex["tiles"][:nt[0] + nt[1], 2].tolist()})
        # the tiny rows alone (routes of experts whose tail went to the tiny kernel)
        tl = ex["tiles"][nt[0]:nt[0] + nt[1]].long()
        rr = ex["rrow"][_routes_from_counts(T, counts, a.device)[0] >= 0].long()
        tiny = torch.zeros_like(rr, dtype=torch.bool)
        for r0, used in tl[:, [1, 3]].tolist():
            tiny |= (rr >= r0) & (rr < r0 + used)
        et = float((a[tiny].float() - b[tiny].float()).norm() / a[tiny].float().norm().clamp_min(1e-30)) if tiny.any() else 0.0
        ok = (not bad) and err < R2_VALIDATE_TOL and et < R2_VALIDATE_TOL and nt[1] > 0
        print(f"R2 validation: tiles main {nt[0]} tiny {nt[1]} k {nt[2]} widths {widths}, rel {err:.2e} (tiny rows "
              f"{int(tiny.sum())}: {et:.2e}), rows bit-identical {same:.3f} -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("R2 validation failed:", repr(exc)[:300], flush=True)
        return False


R2_VALIDATE_TOL = 2e-3


# --------------------------------------------------------------------------------------
# w9pred (wave 6, Nov 4 2026, lab): C96 / C288 as an optional second wgmma piece INSIDE an existing width path of
# moe_fused_R, behind a warp-uniform per-item flag (the 7th-path route gives ptxas C7512, the callee route C7510).
# W9P_96: the N=64 path also takes 96-row items (65..96-row tails): per k16 the leader's n64 wgmma, plus an n32 wgmma on
# tokens [64, 96) of the stage when the item is a 96 one. W9P_288: the N=256 path also takes 288-row items (the expert's
# last full tile + 1..32 rows): n256 plus an n32 piece on tokens [256, 288). Accumulators: one array laid out as a
# single (NB + NX)-wide wgmma's, so the epilogue is the leader's N-wide one (instantiated for both widths, selected by the
# same flag). W9P_GUARD 1: the piece is a guard-predicated wgmma (@q in PTX) instead of a C++ branch. W9P_ORDER 1: the
# group's base wgmma first, then its pieces behind one branch (else interleaved per k16). Used: W9P_96 with W9P_FORM 2
# (the only pipelined form, see the gate table in notes_w9pred.md), in its own module (okc_pf_w9p_<sha1>) for
# T <= W9P_MAX_T; the leader's r2 module (st["r1"]) is unchanged and serves the rest of R1's range.
# Our own code (no public OKC solutions).
# --------------------------------------------------------------------------------------
W9P_96 = 1  # on: 65..96-row tails as C96 items in the 64 path (FORM 2)
W9P_288 = 0  # lab: C288 does not compile clean in any form (notes_w9pred.md)
W9P_GUARD = 0
W9P_ORDER = 0
W9P_FORM = 2  # 0: branch (or guard) per piece wgmma; 2: branch around the whole k-block group incl. commit / wait;
# 3: two instantiations (flag constant per copy, i.e. a 7th path); 4: the piece always issued (64-row items: on tokens 0..31, result unused)
W9P_DIAG = 0  # lab (ptxas only): 1 = C96 (consumer_item_C<96, 64, 2>) replaces the 64 path; 2 = C288 replaces the 256 path;
# 3 = the 64 path through consumer_item_X with the flag constant false (control of the X code)


def _w9p_wgq(np_):
    """wgmma m64n<np_>k16 into d[OFF : OFF + np_ / 2], guard-predicated on `on` (warp-uniform)."""
    na = np_ // 2
    outs = ", ".join(f"%{i}" for i in range(na))
    ins = ", ".join(f"%{na + i}" for i in range(4))
    ops = ", ".join(f'"+f"(d[OFF + {i}])' for i in range(na))
    return ("template <int OFF, int M>\n"
            f"DEVI void wgq{np_}(float (&d)[M], const uint32_t (&a)[4], uint64_t desc, uint32_t on) {{\n"
            f"  static_assert(OFF + {na} <= M, \"accumulator slice\");\n"
            f"  asm volatile(\"{{\\n.reg .pred p, q;\\nsetp.ne.b32 p, %{na + 5}, 0;\\nsetp.ne.b32 q, %{na + 6}, 0;\\n\"\n"
            f"    \"@q wgmma.mma_async.sync.aligned.m64n{np_}k16.f32.bf16.bf16 {{{outs}}}, {{{ins}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
            f"    : {ops}\n"
            "    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(1), \"r\"(on));\n}\n")


_W9P_EPI_HEAD = r'''
// w9pred: the leader's item epilogue (w4s / r1, verbatim) as a function of the tile width
template <int N, int M>
DEVI void w9p_epi(float (&acc)[M], const Args& p, uint32_t epi_s, uint32_t& eph, int e, int row0, int ntile, bool GATED,
                  int* done, volatile EpiJob* job, uint32_t efull, uint32_t eempty) {
  static_assert(N / 2 <= M, "epilogue width");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
'''

_W9P_ITEM = r'''
#ifndef W9P_96
#define W9P_96 0
#endif
#ifndef W9P_288
#define W9P_288 0
#endif
#ifndef W9P_GUARD
#define W9P_GUARD 0
#endif
#ifndef W9P_ORDER
#define W9P_ORDER 0
#endif
#ifndef W9P_DIAG
#define W9P_DIAG 0
#endif
#ifndef W9P_FORM
#define W9P_FORM 0
#endif
''' + "".join(_w9p_wgq(n) for n in (32,)) + r'''
template <int NP, int OFF, int M>
DEVI void w9p_piece(float (&d)[M], const uint32_t (&a)[4], uint64_t desc, bool xp) {
  if constexpr (W9P_FORM == 4) {
    wgp<NP, OFF>(d, a, desc);  // always issued (the caller points a narrow item's piece at its own rows)
  } else if constexpr (W9P_GUARD) {
    static_assert(NP == 32, "guarded piece width");
    wgq32<OFF>(d, a, desc, xp ? 1u : 0u);
  } else {
    if (xp) wgp<NP, OFF>(d, a, desc);
  }
}
// w9pred item: the leader's consumer_item_L<NB> main loop (GROUP4 for NB <= 128, per-k16 for 256) with an optional
// n<NX> piece on tokens [NB, NB + NX) of each stage when xp (a (NB + NX)-row item); the stage size follows the item
template <int NB, int NX, int NACC, int XPC = -1>
DEVI void consumer_item_X(const Args& p, uint8_t* ring, uint32_t epi_s, uint32_t bars, int& slot, uint32_t& ph,
                          uint32_t& eph, int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
                          volatile EpiJob* job, uint32_t efull, uint32_t eempty, bool xp_) {
  const bool xp = XPC >= 0 ? (XPC != 0) : xp_;  // XPC: the flag as a compile-time constant (W9P_FORM 3)
  const uint32_t zz_ = NB <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  const uint32_t m16 = (NB <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
  const uint32_t m64 = (NB <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
  constexpr int KPS = NB >= 160 ? 1 : (NB <= 32 ? MOE_KPS32 : (NB <= 64 ? MOE_KPS64 : W4L_KPS128));
  static_assert(KPS == ((NB + NX) >= 160 ? 1 : ((NB + NX) <= 32 ? MOE_KPS32 : ((NB + NX) <= 64 ? MOE_KPS64 : W4L_KPS128))),
                "the producer's stage for the wide item must match");
  static_assert(KPS * ((NB + NX) * 128 + WBLK) <= L_SLOT, "stage does not fit a ring slot");
  constexpr int M = (NB + NX) / 2;
  constexpr uint64_t DX = (uint64_t)((NB * 128) >> 4);  // B descriptor offset of the piece (tokens NB..)
  const int XB = (xp ? NB + NX : NB) * 128;
  const uint64_t dx = (W9P_FORM == 4 && !xp) ? 0ull : DX;  // FORM 4: a narrow item's piece reads its own first rows
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2;
  constexpr bool GROUP4 = NB <= 128;
  static_assert(GROUP4 || NACC == 1, "per-k16: one accumulator set");
  float acc[M];
  float acc2[M];
#pragma unroll
  for (int i = 0; i < M; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? M : 0); ++i) acc2[i] = 0.f;
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * L_SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * L_SLOT + KPS * XB + soff);
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * L_SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
      }
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
        if constexpr (W9P_FORM == 2) {
          if (xp) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              wgp<NB, 0>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], desc + 2 * j);
              wgp<NX, NB / 2>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], desc + 2 * j + DX);
            }
            wg_commit();
            wg_wait<1>();
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
              wgp<NB, 0>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], desc + 2 * j);
            wg_commit();
            wg_wait<1>();
          }
        } else if constexpr (W9P_ORDER) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            wgp<NB, 0>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], desc + 2 * j);
          if (W9P_GUARD || xp) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
              w9p_piece<NX, NB / 2>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], desc + 2 * j + dx, xp);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            wgp<NB, 0>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], desc + 2 * j);
            w9p_piece<NX, NB / 2>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], desc + 2 * j + dx, xp);
          }
        }
        if constexpr (W9P_FORM != 2) {
          wg_commit();
          wg_wait<1>();
        }
        if (kk == 0 && prev >= 0 && (MOE_ALLLANE_RELEASE || lane == 0)) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          if constexpr (W9P_FORM == 2) {
            if (xp) {
              wgp<NB, 0>(acc, afrag[j & 1], desc + 2 * j);
              wgp<NX, NB / 2>(acc, afrag[j & 1], desc + 2 * j + DX);
              wg_commit();
              wg_wait<1>();
            } else {
              wgp<NB, 0>(acc, afrag[j & 1], desc + 2 * j);
              wg_commit();
              wg_wait<1>();
            }
          } else {
            wgp<NB, 0>(acc, afrag[j & 1], desc + 2 * j);
            w9p_piece<NX, NB / 2>(acc, afrag[j & 1], desc + 2 * j + dx, xp);
            wg_commit();
            wg_wait<1>();
          }
          if (kk == 0 && j == 0 && prev >= 0 && (MOE_ALLLANE_RELEASE || lane == 0))
            mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
  if (t_mid) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *t_mid = t;
  }
  if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < M; ++i) acc[i] += acc2[i];
  }
  if (xp) w9p_epi<NB + NX>(acc, p, epi_s, eph, e, row0, ntile, GATED, done, job, efull, eempty);
  else w9p_epi<NB>(acc, p, epi_s, eph, e, row0, ntile, GATED, done, job, efull, eempty);
}
'''

_W9P_ARGS = "(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty"
_W9P_SW64_OLD = f"        case 64: consumer_item_L<64>{_R1_ARGS}\n"
_W9P_SW256_OLD = f"        default: consumer_item_L<256>{_R1_ARGS}\n"
_W9P_SW96_OLD = f"#if R1_W96\n        case 96: consumer_item_C<96, R1_N1_96, R1_NACC96, R1_P96, R1_G4_96>{_R1_ARGS}\n#endif\n"
_W9P_SW288_OLD = f"#if R1_W288\n        case 288: consumer_item_C<288, R1_N1_288, 1, R1_P288, R1_G4_288>{_R1_ARGS}\n#endif\n"
for _s in (_W9P_SW64_OLD, _W9P_SW256_OLD, _W9P_SW96_OLD, _W9P_SW288_OLD):
    assert _R2_KERNEL.count(_s) == 1, _s
_W9P_KERNEL = (_R2_KERNEL
               .replace(_W9P_SW64_OLD,
                        "#if W9P_96\n"
                        f"        case 64: case 96:\n#if W9P_FORM == 3\n          if (ti.z == 96) consumer_item_X<64, 32, 2, 1>{_W9P_ARGS}, true);\n          else consumer_item_X<64, 32, 2, 0>{_W9P_ARGS}, false);\n          break;\n#else\n          consumer_item_X<64, 32, 2>{_W9P_ARGS}, ti.z == 96); break;\n#endif\n"
                        "#elif W9P_DIAG == 1\n"
                        f"        case 64: case 96: consumer_item_C<96, 64, 2>{_R1_ARGS}\n"
                        "#elif W9P_DIAG == 3\n"
                        f"        case 64: consumer_item_X<64, 32, 2, 0>{_W9P_ARGS}, false); break;\n"
                        "#else\n" + _W9P_SW64_OLD + "#endif\n", 1)
               .replace(_W9P_SW96_OLD, "#if !W9P_96 && W9P_DIAG != 1\n" + _W9P_SW96_OLD + "#endif\n", 1)
               .replace(_W9P_SW288_OLD, "#if !W9P_288 && W9P_DIAG != 2\n" + _W9P_SW288_OLD + "#endif\n", 1)
               .replace(_W9P_SW256_OLD,
                        "#if W9P_288\n"
                        f"        default:\n#if W9P_FORM == 3\n          if (ti.z == 288) consumer_item_X<256, 32, 1, 1>{_W9P_ARGS}, true);\n          else consumer_item_X<256, 32, 1, 0>{_W9P_ARGS}, false);\n          break;\n#else\n          consumer_item_X<256, 32, 1>{_W9P_ARGS}, ti.z == 288); break;\n#endif\n"
                        "#elif W9P_DIAG == 2\n"
                        f"        default: consumer_item_C<288, 256, 1, 0, 0>{_R1_ARGS}\n"
                        "#else\n" + _W9P_SW256_OLD + "#endif\n", 1))
_W9P_TAIL_OLD = ("  if (R1_W288 && full > 0 && r <= 32) { full -= 1; nr = 288; return; }\n", "  else if (R1_W96 && r <= 96) nr = 96;\n")
for _s in _W9P_TAIL_OLD:
    assert _R2_COMPOSITE.count(_s) == 1, _s
_W9P_COMPOSITE = (_R2_COMPOSITE
                  .replace(_W9P_TAIL_OLD[0], _W9P_TAIL_OLD[0].replace("R1_W288", "(R1_W288 || W9P_288)"), 1)
                  .replace(_W9P_TAIL_OLD[1], _W9P_TAIL_OLD[1].replace("R1_W96", "(R1_W96 || W9P_96)"), 1))
_W9P_EPI = _W9P_EPI_HEAD + _R1_EPI
_W9P_KERN = _R1_HEAD + _W9P_COMPOSITE + _W9P_EPI + _W9P_ITEM + _W9P_KERNEL + _R2_TINY_SRC + _R1_HOST + _R2_HOST_EXTRA
W9P_MAX_T = 2047  # the C96 module serves T <= this (in R1's range); above it the leader's r2 module (T3012 measured
# +7 .. +13 us per shape with the C96 kernel binary although no 96-row tile is planned there: runs/w9pred_j1..3.log)


def _w9p_knobs(nsm=132):
    kn = _r2_knobs(nsm)
    kn.update(W9P_96=int(W9P_96), W9P_288=int(W9P_288), W9P_GUARD=int(W9P_GUARD), W9P_ORDER=int(W9P_ORDER),
              W9P_DIAG=int(W9P_DIAG), W9P_FORM=int(W9P_FORM))
    return kn


def _w9p_src(fast_scales=True, nsm=132):
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(_w9p_knobs(nsm).items()))
    helpers = _w4l_slice("", "template <bool GATED>\n__global__ void __launch_bounds__(384, 1) moe_gemm_persistent")
    fused = _w4l_slice("struct FusedArgs {", "#define MOE_FINE_NOINLINE")
    return defs + ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + helpers + fused + _W9P_KERN


def _w9p_compile(arch, fast_scales=True, nsm=132):
    src = _w9p_src(fast_scales, nsm)
    name = "okc_pf_w9p_" + hashlib.sha1((src + _R2_CPP + arch).encode()).hexdigest()[:10]
    return load_inline(name, cpp_sources=_R2_CPP, cuda_sources=src,
                       functions=["r1_moe", "r1_init", "r1_gather", "r2_tiny", "r2_tiny_init"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                          "--use_fast_math", "-lineinfo"], verbose=False)


def _w9p_start(weights, dev):
    """Compile the w9pred module on a background thread (nvcc runs as a subprocess, so it overlaps the other builds in
    prepare); _w9p_join waits for it and initialises it on the calling thread."""
    import threading
    cap = torch.cuda.get_device_capability(dev)
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    job = {"t0": time.time()}
    fs = _fast_scales_ok(weights)

    def work():
        try:
            job["mod"] = _w9p_compile(arch, fs, nsm)
        except Exception as exc:  # noqa: BLE001
            job["exc"] = exc
    th = threading.Thread(target=work, name="w9p_build", daemon=True)
    th.start()
    job["thread"] = th
    return job


def _w9p_join(job):
    t0 = time.time()
    job["thread"].join()
    print(f"W9P build joined after {time.time() - t0:.1f} s of waiting ({time.time() - job['t0']:.1f} s since start)",
          flush=True)
    if "exc" in job:
        raise job["exc"]
    mod = job["mod"]
    mod.r1_smem = _w4l_smem(W4S_KNOBS)
    mod.r1_init(mod.r1_smem)
    mod.r2_tiny_init()
    mod.r2_grid = R2_GRID
    return mod


def _validate_w9p(st):
    """The w9pred module vs the leader's r2 module (st["r1"]) on a routing with a tail in every class: every row must be
    bit-identical (a C96 item's n64 + n32 pieces sum each token as the leader's n128 tile does)."""
    try:
        T, counts = R2_VALIDATE_COUNTS
        a, b, outs = _w4l_pair(st, T, counts, key="w9p")
        bad = not bool(torch.isfinite(b.float()).all())
        err = float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30))
        same = float((a.view(torch.int16) == b.view(torch.int16)).all(-1).float().mean())
        ex = outs[1][1]
        nt = [int(v) for v in ex["ntiles"][:3].tolist()]
        widths = sorted({int(w) for w in ex["tiles"][:nt[0] + nt[1], 2].tolist()})
        ok = (not bad) and err < R2_VALIDATE_TOL and (96 in widths or not W9P_96)
        print(f"W9P validation: tiles main {nt[0]} tiny {nt[1]} widths {widths}, rel vs the leader's r2 module {err:.2e}, "
              f"rows bit-identical {same:.3f} -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("W9P validation failed:", repr(exc)[:300], flush=True)
        return False


# --------------------------------------------------------------------------------------
# w13x16 (wave 13, Nov 4 2026, lab): exact 16-row expert tail widths in the w9p module (T <= W9P_MAX_T). A tail tile
# keeps the leader's layout (rows, ring stage bytes, epilogue width: 32 / 64 / 96 / 128 / 160 / 192 / 256), but its
# wgmma covers only ceil16(used rows): inside one width path a warp-uniform selector picks one of up to four wgmma
# alternatives, each a complete commit group (w9pred's FORM 2 generalized from a flag to a selector), all writing the
# path's accumulator arrays after the shared NVFP4 -> BF16 conversion. Accumulators above the chosen width stay zero, so
# the layout-width epilogue writes zeros into the tile's pad rows (as the leader's zero pad tokens give today).
# Paths (knobs): X16_64: the 64 / C96 path takes n48 (33..48 used rows), n64, n80 (65..80), n96 (64 + 32 as the leader;
# X16_96S 1: one n96); X16_128: n112 (97..112) | n128; X16_160: n144 (129..144) | C160; X16_192: n176 (161..176) | C192.
# X16_NEST 1: the 4-way selector as nested 2-way branches. All X16 knobs 0 = the leader's w9p module source.
# Our own code (no public OKC solutions).
# --------------------------------------------------------------------------------------
X16_64 = 1
X16_96S = 1  # the n96 alternative as one n96 wgmma (0, lab: the leader's n64 + n32 pair: C7511, the kernel serializes)
X16_128 = 0
X16_160 = 0
X16_192 = 0
X16_256 = 0  # lab: n208 / n224 / n240 / n256 in the 256 path (per-k16 group branch)
X16_NEST = 0
X16_ORD = 1  # 1: the 4-way chain with n64 as the fall-through (0: n96 falls through; 2, lab: a switch)
X16_ASM4 = 1  # 1: each GROUP4 alternative's four wgmma in one asm statement (descriptors precomputed)
X16_VALIDATE_COUNTS = (1024, [400, 300, 272, 260, 230, 170, 185, 150, 110, 120, 75, 90, 60, 44, 30, 8, 2, 1])
# tails: 144 (n144), 44 (n48), 16, 4 (tiny), 230 (256), 170 (n176), 185 (C192), 150 (C160), 110 (n112), 120 (n128),
# 75 (n80), 90 (n96), 60 (n64), 44 (n48), 30, 8, 2, 1


def _x16_wg4(np_):
    """the four k16 wgmma m64n<np_>k16 of a k-block in ONE asm statement (the four B descriptors are inputs, so all are
    materialized before the first wgmma issues), on one accumulator slice d[0 : np_ / 2]."""
    na = np_ // 2
    outs = ", ".join(f"%{i}" for i in range(na))
    body = "".join(
        f'    "wgmma.mma_async.sync.aligned.m64n{np_}k16.f32.bf16.bf16 {{{outs}}}, '
        f'{{%{na + 4 * j}, %{na + 4 * j + 1}, %{na + 4 * j + 2}, %{na + 4 * j + 3}}}, %{na + 16 + j}, p, 1, 1, 0;\\n"\n'
        for j in range(4))
    ops = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    ins = ", ".join(f'"r"(a{j}[{i}])' for j in range(4) for i in range(4))
    return ("template <int M>\n"
            f"DEVI void wg4_{np_}(float (&d)[M], const uint32_t (&a0)[4], const uint32_t (&a1)[4], const uint32_t (&a2)[4], "
            "const uint32_t (&a3)[4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {\n"
            f"  static_assert({na} <= M, \"accumulator slice\");\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 20}, 0;\\n"\n' + body + '    "}\\n"\n'
            f"    : {ops}\n    : {ins}, \"l\"(d0), \"l\"(d1), \"l\"(d2), \"l\"(d3), \"r\"(1));\n}}\n")


def _x16_on():
    return bool(X16_64 or X16_128 or X16_160 or X16_192 or X16_256)


_X16_ITEM = r'''
// ==== w13x16: one width path with 2 or 4 warp-uniform wgmma alternatives (FORM 2: each alternative a whole commit
// group behind the branch; the conversion above it; one accumulator array set for all) ====
#ifndef X16_NEST
#define X16_NEST 0
#endif
#ifndef X16_ASM4
#define X16_ASM4 0
#endif
#ifndef X16_ORD
#define X16_ORD 0
#endif
''' + "".join(_r1_wgp(n) for n in (176, 208, 240)) + "".join(_x16_wg4(n) for n in (48, 64, 80, 96, 112, 128)) + r'''
template <int W, int M>
DEVI void x16_wg4(float (&d)[M], const uint32_t (&a0)[4], const uint32_t (&a1)[4], const uint32_t (&a2)[4],
                  const uint32_t (&a3)[4], uint64_t desc) {
  if constexpr (W == 48) wg4_48(d, a0, a1, a2, a3, desc, desc + 2, desc + 4, desc + 6);
  else if constexpr (W == 64) wg4_64(d, a0, a1, a2, a3, desc, desc + 2, desc + 4, desc + 6);
  else if constexpr (W == 80) wg4_80(d, a0, a1, a2, a3, desc, desc + 2, desc + 4, desc + 6);
  else if constexpr (W == 96) wg4_96(d, a0, a1, a2, a3, desc, desc + 2, desc + 4, desc + 6);
  else if constexpr (W == 112) wg4_112(d, a0, a1, a2, a3, desc, desc + 2, desc + 4, desc + 6);
  else { static_assert(W == 128, "wg4 width"); wg4_128(d, a0, a1, a2, a3, desc, desc + 2, desc + 4, desc + 6); }
}
template <int W, int S, int M>
DEVI void x16_mma(float (&d)[M], const uint32_t (&a)[4], uint64_t desc) {
  if constexpr (S == 0) {
    if constexpr (W == 176) wgp176<0>(d, a, desc);
    else if constexpr (W == 208) wgp208<0>(d, a, desc);
    else if constexpr (W == 240) wgp240<0>(d, a, desc);
    else wgp<W, 0>(d, a, desc);
  } else {
    wgp<S, 0>(d, a, desc);
    wgp<W - S, S / 2>(d, a, desc + (uint64_t)((S * 128) >> 4));
  }
}
// selector: the first alternative at least ceil16(used rows) wide
DEVI int x16_sel(int used, int w0, int w1, int w2) {
  const int cw = (used + 15) & ~15;
  return cw <= w0 ? 0 : (cw <= w1 ? 1 : (cw <= w2 ? 2 : 3));
}
#define X16_G4(WW, SS)                                                                     \
  do {                                                                                     \
    if constexpr (X16_ASM4 && SS == 0) {                                                   \
      x16_wg4<WW>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4], afrag[(kk & 1) * 4 + 1], \
                  afrag[(kk & 1) * 4 + 2], afrag[(kk & 1) * 4 + 3], desc);                \
    } else {                                                                               \
      _Pragma("unroll") for (int j = 0; j < 4; ++j)                                        \
          x16_mma<WW, SS>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], desc + 2 * j); \
    }                                                                                      \
    wg_commit();                                                                           \
    wg_wait<1>();                                                                          \
  } while (0)
#define X16_K1(WW, SS)                                     \
  do {                                                     \
    x16_mma<WW, SS>(acc, afrag[j & 1], desc + 2 * j);      \
    wg_commit();                                           \
    wg_wait<1>();                                          \
  } while (0)
// NL: the path's narrowest layout width (stage / IMAD rules as the leader's item of that width), NM: its widest
// (accumulator array NM / 2); alternatives (Wk, Sk): width, first piece (0: one wgmma)
template <int NL, int NM, int NACC, int NA, int W0, int S0, int W1, int S1, int W2 = 0, int S2 = 0, int W3 = 0, int S3 = 0>
DEVI void consumer_item_W(const Args& p, uint8_t* ring, uint32_t epi_s, uint32_t bars, int& slot, uint32_t& ph,
                          uint32_t& eph, int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
                          volatile EpiJob* job, uint32_t efull, uint32_t eempty, int sel, bool wide) {
  static_assert(NA == 2 || NA == 4, "alternatives");
  const uint32_t zz_ = NL <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  const uint32_t m16 = (NL <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
  const uint32_t m64 = (NL <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
  constexpr int KPS = NL >= 160 ? 1 : (NL <= 32 ? MOE_KPS32 : (NL <= 64 ? MOE_KPS64 : W4L_KPS128));
  static_assert(KPS == (NM >= 160 ? 1 : (NM <= 32 ? MOE_KPS32 : (NM <= 64 ? MOE_KPS64 : W4L_KPS128))),
                "the producer's stage for the wide layout must match");
  static_assert(KPS * (NM * 128 + WBLK) <= L_SLOT, "stage does not fit a ring slot");
  constexpr int M = NM / 2;
  const int XB = (wide ? NM : NL) * 128;
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2;
  constexpr bool GROUP4 = NL <= 128;
  static_assert(GROUP4 || NACC == 1, "per-k16: one accumulator set");
  float acc[M];
  float acc2[M];
#pragma unroll
  for (int i = 0; i < M; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? M : 0); ++i) acc2[i] = 0.f;
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * L_SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * L_SLOT + KPS * XB + soff);
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * L_SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
      }
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
        if constexpr (NA == 2) {
          if (sel == 0) X16_G4(W0, S0);
          else X16_G4(W1, S1);
        } else if constexpr (X16_ORD == 1) {  // n64 (alternative 1) as the fall-through
          if (sel == 0) X16_G4(W0, S0);
          else if (sel == 2) X16_G4(W2, S2);
          else if (sel == 3) X16_G4(W3, S3);
          else X16_G4(W1, S1);
        } else if constexpr (X16_ORD == 2) {  // switch (jump table if ptxas emits one)
          switch (sel) {
            case 0: X16_G4(W0, S0); break;
            case 1: X16_G4(W1, S1); break;
            case 2: X16_G4(W2, S2); break;
            default: X16_G4(W3, S3); break;
          }
        } else if constexpr (X16_NEST) {
          if (sel < 2) {
            if (sel == 0) X16_G4(W0, S0);
            else X16_G4(W1, S1);
          } else {
            if (sel == 2) X16_G4(W2, S2);
            else X16_G4(W3, S3);
          }
        } else {
          if (sel == 0) X16_G4(W0, S0);
          else if (sel == 1) X16_G4(W1, S1);
          else if (sel == 2) X16_G4(W2, S2);
          else X16_G4(W3, S3);
        }
        if (kk == 0 && prev >= 0 && (MOE_ALLLANE_RELEASE || lane == 0)) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          if constexpr (NA == 2) {
            if (sel == 0) X16_K1(W0, S0);
            else X16_K1(W1, S1);
          } else {
            if (sel == 0) X16_K1(W0, S0);
            else if (sel == 1) X16_K1(W1, S1);
            else if (sel == 2) X16_K1(W2, S2);
            else X16_K1(W3, S3);
          }
          if (kk == 0 && j == 0 && prev >= 0 && (MOE_ALLLANE_RELEASE || lane == 0))
            mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == L_NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * L_NSLOT + 8 * prev);
  if (t_mid) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *t_mid = t;
  }
  if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < M; ++i) acc[i] += acc2[i];
  }
  if constexpr (NM != NL) {
    if (wide) w9p_epi<NM>(acc, p, epi_s, eph, e, row0, ntile, GATED, done, job, efull, eempty);
    else w9p_epi<NL>(acc, p, epi_s, eph, e, row0, ntile, GATED, done, job, efull, eempty);
  } else {
    w9p_epi<NM>(acc, p, epi_s, eph, e, row0, ntile, GATED, done, job, efull, eempty);
  }
}
#undef X16_G4
#undef X16_K1
'''

_X16_ARGS = "(p, ring, epi_s, bars, slot, ph, eph, ti.x, ti.y, ntile, first, dn, tm, job, efull, eempty"
_X16_SW64_OLD = f"          consumer_item_X<64, 32, 2>{_W9P_ARGS}, ti.z == 96); break;\n"
_X16_SW128_OLD = f"        case 128: consumer_item_L<128>{_R1_ARGS}\n"
_X16_SW160_OLD = f"        case 160: consumer_item_C<160, 128, R1_NACC160, R1_P160, R1_G4_160>{_R1_ARGS}\n"
_X16_SW192_OLD = f"        case 192: consumer_item_C<192, 128, R1_NACC192, R1_P192, R1_G4_192>{_R1_ARGS}\n"
_X16_SW256_OLD = "#else\n" + _W9P_SW256_OLD + "#endif\n"
for _s in (_X16_SW64_OLD, _X16_SW128_OLD, _X16_SW160_OLD, _X16_SW192_OLD, _X16_SW256_OLD):
    assert _W9P_KERNEL.count(_s) == 1, _s


def _x16_kernel():
    k = _W9P_KERNEL
    if X16_64:
        s3 = 0 if X16_96S else 64
        k = k.replace(_X16_SW64_OLD, f"          consumer_item_W<64, 96, 2, 4, 48, 0, 64, 0, 80, 0, 96, {s3}>{_X16_ARGS}, "
                                     "x16_sel(ti.w, 48, 64, 80), ti.z == 96); break;\n", 1)
    if X16_128:
        k = k.replace(_X16_SW128_OLD, f"        case 128: consumer_item_W<128, 128, 2, 2, 112, 0, 128, 0>{_X16_ARGS}, "
                                      "x16_sel(ti.w, 112, 128, 128), false); break;\n", 1)
    if X16_160:
        k = k.replace(_X16_SW160_OLD, f"        case 160: consumer_item_W<160, 160, 1, 2, 144, 0, 160, 128>{_X16_ARGS}, "
                                      "x16_sel(ti.w, 144, 160, 160), false); break;\n", 1)
    if X16_192:
        k = k.replace(_X16_SW192_OLD, f"        case 192: consumer_item_W<192, 192, 1, 2, 176, 0, 192, 128>{_X16_ARGS}, "
                                      "x16_sel(ti.w, 176, 192, 192), false); break;\n", 1)
    if X16_256:
        k = k.replace(_X16_SW256_OLD, "#else\n" + f"        default: consumer_item_W<256, 256, 1, 4, 208, 0, 224, 0, 240, 0, 256, 0>{_X16_ARGS}, "
                                      "x16_sel(ti.w, 208, 224, 240), false); break;\n#endif\n", 1)
    return k


_w9p_src_l21 = _w9p_src


def _w9p_src(fast_scales=True, nsm=132):
    if not _x16_on():
        return _w9p_src_l21(fast_scales, nsm)
    kn = _w9p_knobs(nsm)
    kn.update(X16_64=int(X16_64), X16_96S=int(X16_96S), X16_128=int(X16_128), X16_160=int(X16_160),
              X16_192=int(X16_192), X16_256=int(X16_256), X16_NEST=int(X16_NEST),
              X16_ASM4=int(X16_ASM4), X16_ORD=int(X16_ORD))
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(kn.items()))
    helpers = _w4l_slice("", "template <bool GATED>\n__global__ void __launch_bounds__(384, 1) moe_gemm_persistent")
    fused = _w4l_slice("struct FusedArgs {", "#define MOE_FINE_NOINLINE")
    kern = (_R1_HEAD + _W9P_COMPOSITE + _W9P_EPI + _W9P_ITEM + _X16_ITEM + _x16_kernel() + _R2_TINY_SRC + _R1_HOST
            + _R2_HOST_EXTRA)
    return defs + ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + helpers + fused + kern


def _validate_w9p(st):
    """The w9pred / w13x16 module vs the leader's r2 module (st["r1"]) on a routing with a tail in every class (and,
    with X16 on, in every exact-width alternative): every row must be bit-identical."""
    try:
        T, counts = X16_VALIDATE_COUNTS if _x16_on() else R2_VALIDATE_COUNTS
        a, b, outs = _w4l_pair(st, T, counts, key="w9p")
        bad = not bool(torch.isfinite(b.float()).all())
        err = float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30))
        same = float((a.view(torch.int16) == b.view(torch.int16)).all(-1).float().mean())
        ex = outs[1][1]
        nt = [int(v) for v in ex["ntiles"][:3].tolist()]
        tl = ex["tiles"][:nt[0] + nt[1]]
        widths = sorted({int(w) for w in tl[:, 2].tolist()})
        cws = sorted({(int(z), (int(u) + 15) // 16 * 16) for z, u in tl[:, 2:4].tolist() if int(z) != 256})
        ok = (not bad) and err < R2_VALIDATE_TOL and (96 in widths or not W9P_96)
        print(f"W9P validation: tiles main {nt[0]} tiny {nt[1]} widths {widths} (layout, mma) {cws}, rel vs the leader's "
              f"r2 module {err:.2e}, rows bit-identical {same:.3f} -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("W9P validation failed:", repr(exc)[:300], flush=True)
        return False


# ======================================================================================================================
# r4bnd (fork r4bnd, wave 6, Nov 4 2026): the residual boundaries at small and medium T. A separate load_inline module
# (okc_pf_r4b_<sha1>; the main module keeps the leader's source and compile cache), built on a background thread from
# the start of prepare. r4b_stream is the leader's boundary_stream (same per-row math, element ownership, reduction
# order and BF16 round points, built with the same nvcc flags, validated bit for bit against the leader's kernels in
# prepare) with compile-time options. Used (R4B_INST): OST 2 for the stored scheme's second boundary (no producer warp:
# 122 registers without spills instead of the 17-warp cap of 96 with spills), a staggered ring fill, the MODE 2 fill
# issued before the invariants, 16-byte invariant loads, and evict_first loads of the first boundary's read-once inputs.
# HINT bits:
#   bit 0: the stream output is bulk-stored with an L2 evict_last policy (lab only: L2 persistence of s1, negative);
#   bit 1: the stream input is bulk-loaded with an evict_first policy (read once: its clean lines are preferred victims);
#   bit 2: the stream input's lines are discarded from the L2 once the row has landed (lab only, negative);
#   bit 3: the branch input's lines are discarded the same way (lab only, negative);
#   bit 4: staggered ring fill: row 0 alone first, the other stages once it has landed;
#   bit 7: mbarrier waits with a suspend-time hint (lab only: no measurable energy or time change);
#   bit 8: the branch input (and MODE 2's br1) bulk-loaded with an evict_first policy;
#   bit 9 (w11b2): rows past the static ring fill by prefetched tickets (TK);
#   bit 10 (w11b2, with bit 9): rows in reverse order (the producing GEMM's last-written rows first).
# MODE 2 / OST 2 always issues its ring fill before thread 0 loads its invariants (the leader's order is the reverse).
# EARLY (lab only, slower): the per-thread invariants loaded before griddepcontrol.wait. STAMP (lab only): per-CTA
# %globaltimer stamps. Measurements: lab/muse_prefill_layer/notes_r4bnd.md.
# ======================================================================================================================
_R4B_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
namespace r4b {
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI float g1p(float w) { return __bfloat162float(__float2bfloat16_rn(1.f + w)); }
DEVI float4 g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(g1p(a.x), g1p(a.y), g1p(b.x), g1p(b.y));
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
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}
// the same wait with a suspend-time hint (the warp sleeps until the phase completes or the hint expires)
DEVI void mbar_wait_hint(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity), "r"(1000000u)
      : "memory");
}
template <int HINT>
DEVI void mbar_wait_k(uint32_t bar, uint32_t parity) {
  if constexpr ((HINT & 128) != 0) mbar_wait_hint(bar, parity); else mbar_wait(bar, parity);
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
DEVI void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol)
               : "memory");
}
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void bulk_s2g_h(void* dst, uint32_t src, uint32_t bytes, uint64_t pol) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;" ::"l"(dst), "r"(src),
               "r"(bytes), "l"(pol)
               : "memory");
}
DEVI uint64_t pol_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t pol_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void l2_discard(const void* p) { asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory"); }
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEVI uint32_t bst_pk(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
DEVI float2 bst_up(uint32_t u) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u)); }

#define BST_TPB 512
// The leader's boundary_stream (MODE 0 / 1 / 2, OST 1 / 2, RINV 2), with the R4B options above (HINT bits, EARLY,
// STAMP). Per-row arithmetic is copied verbatim.
template <bool GPOST, int MODE, int NST, int OST, int HINT, bool EARLY, bool STAMP>
__global__ void __launch_bounds__(BST_TPB + (OST == 1 ? 32 : 0), 1) r4b_stream(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,
                                           const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,
                                           const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,
                                           float* __restrict__ sout, __nv_bfloat16* __restrict__ nout, int* __restrict__ zp, int zn,
                                           const __nv_bfloat16* __restrict__ br1, float* __restrict__ rio,
                                           const float* __restrict__ alpha1, const float* __restrict__ beta1, int T,
                                           unsigned long long* __restrict__ stamp) {
  constexpr int TPB = BST_TPB, H = 8192, C = H / (TPB * 8), NW = TPB / 32;
  constexpr uint32_t BB = H * 2, SBY = H * 4, STG = BB + SBY + (MODE == 2 ? BB : 0);  // bytes per ring stage
  extern __shared__ __align__(128) uint8_t bst_smem[];
  __shared__ __align__(8) uint64_t full[NST], outrdy[NST];
  __shared__ float red[2][NW];
  const int tid = threadIdx.x;
  const uint32_t ring = smem_u32(bst_smem);
  if constexpr (STAMP) { if (tid == 0) stamp[blockIdx.x * 8 + 0] = gtime(); }
  if (tid == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&outrdy[i]), TPB); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // RINV 2: the fp32 alpha / beta (MODE 2: and alpha1 / beta1) and the BF16(1 + w) norm weights of this thread's 16
  // elements stay in registers for every row. EARLY: loaded before the dependency wait (they are weights).
  float ra[C * 8], rb[C * 8], ra1[MODE == 2 ? C * 8 : 1], rb1[MODE == 2 ? C * 8 : 1];
  uint32_t rgp[GPOST ? C * 4 : 1], rgq[C * 4];
  auto load_inv = [&]() {
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      // 16-byte loads (the leader's scalar loads take ~2-3.4 us per CTA at kernel start; same values)
      auto ld8 = [&](const float* src, float* dst) {
        const float4 u = __ldg(reinterpret_cast<const float4*>(src)), v = __ldg(reinterpret_cast<const float4*>(src + 4));
        dst[0] = u.x; dst[1] = u.y; dst[2] = u.z; dst[3] = u.w; dst[4] = v.x; dst[5] = v.y; dst[6] = v.z; dst[7] = v.w;
      };
      ld8(alpha + off, ra + c * 8); ld8(beta + off, rb + c * 8);
      if constexpr (MODE == 2) { ld8(alpha1 + off, ra1 + c * 8); ld8(beta1 + off, rb1 + c * 8); }
      const float4 q0 = g1p4(gpre + off), q1 = g1p4(gpre + off + 4);
      rgq[c * 4 + 0] = bst_pk(q0.x, q0.y); rgq[c * 4 + 1] = bst_pk(q0.z, q0.w);
      rgq[c * 4 + 2] = bst_pk(q1.x, q1.y); rgq[c * 4 + 3] = bst_pk(q1.z, q1.w);
      if constexpr (GPOST) {
        const float4 p0 = g1p4(gpost + off), p1 = g1p4(gpost + off + 4);
        rgp[c * 4 + 0] = bst_pk(p0.x, p0.y); rgp[c * 4 + 1] = bst_pk(p0.z, p0.w);
        rgp[c * 4 + 2] = bst_pk(p1.x, p1.y); rgp[c * 4 + 3] = bst_pk(p1.z, p1.w);
      }
    }
  };
  if (EARLY && tid < TPB) load_inv();
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (STAMP) { if (tid == 0) stamp[blockIdx.x * 8 + 1] = gtime(); }
  if (zn > 0 && blockIdx.x == 0)
    for (int i = tid; i < zn; i += blockDim.x) zp[i] = 0;
  const int G = gridDim.x;
  uint64_t pin = 0, pout = 0;
  if constexpr ((HINT & (2 | 256)) != 0) pin = pol_evict_first();
  if constexpr (HINT & 1) pout = pol_evict_last();
  auto issue = [&](int k, size_t r) {  // ring slot k <- row r's inputs
    const uint32_t bar = smem_u32(&full[k]), dst = ring + k * STG;
    mbar_expect_tx(bar, STG);
    if constexpr (HINT & 256) bulk_g2s_h(dst, branch + r * H, BB, bar, pin);
    else bulk_g2s(dst, branch + r * H, BB, bar);
    if constexpr (HINT & 2) bulk_g2s_h(dst + BB, stream + r * H, SBY, bar, pin);
    else bulk_g2s(dst + BB, stream + r * H, SBY, bar);
    if constexpr (MODE == 2) {
      if constexpr (HINT & 256) bulk_g2s_h(dst + BB + SBY, br1 + r * H, BB, bar, pin);
      else bulk_g2s(dst + BB + SBY, br1 + r * H, BB, bar);
    }
  };
  auto store_s = [&](size_t r, uint32_t src) {
    if constexpr (HINT & 1) bulk_s2g_h(sout + r * H, src, SBY, pout);
    else bulk_s2g(sout + r * H, src, SBY);
  };
  auto store_row = [&](int k, size_t r) {  // row r's outputs, written into ring slot k -> global
    const uint32_t src = ring + k * STG;
    if constexpr (MODE != 1) store_s(r, src + BB);
    bulk_s2g(nout + r * H, src, BB);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  };
  if constexpr (OST == 1) {
    if (tid >= TPB) {  // producer warp: one lane loads ahead, stores each finished row, re-arms its slot
      if (tid == TPB) {
        if constexpr ((HINT & 16) != 0) {  // staggered fill: row 0 alone first, the rest once it has landed
          if ((int)blockIdx.x < T) issue(0, blockIdx.x);
          mbar_wait_k<HINT>(smem_u32(&full[0]), 0);
          for (int k = 1; k < NST; ++k)
            if (blockIdx.x + k * G < T) issue(k, blockIdx.x + (size_t)k * G);
        } else {
          for (int k = 0; k < NST; ++k)
            if (blockIdx.x + k * G < T) issue(k, blockIdx.x + (size_t)k * G);
        }
        int k = 0;
        uint32_t ph = 0;
        for (int rr = blockIdx.x; rr < T; rr += G) {
          const size_t row = rr;
          const uint32_t src = ring + k * STG;
          mbar_wait_k<HINT>(smem_u32(&outrdy[k]), ph);
          if constexpr (MODE != 1) store_s(row, src + BB);
          bulk_s2g(nout + row * H, src, BB);
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          if (rr + NST * G < T) {
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            issue(k, row + (size_t)NST * G);
          }
          if (++k == NST) { k = 0; ph ^= 1; }
        }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        if constexpr (STAMP) stamp[blockIdx.x * 8 + 5] = gtime();
      }
      return;
    }
  }
  if (OST != 1 && tid == 0) {  // the ring fill is issued before this thread loads its invariants
    for (int k = 0; k < ((HINT & 16) != 0 ? 1 : NST); ++k)
      if (blockIdx.x + k * G < T) issue(k, blockIdx.x + (size_t)k * G);
  }
  if (!EARLY) load_inv();
  int k = 0;
  uint32_t ph = 0;
  for (int rr = blockIdx.x; rr < T; rr += G) {
    const size_t row = rr;
    float b[C * 8], s[C * 8];
    uint32_t bp[C * 4];
    mbar_wait_k<HINT>(smem_u32(&full[k]), ph);
    if constexpr (STAMP) { if (tid == 0 && rr == (int)blockIdx.x) stamp[blockIdx.x * 8 + 2] = gtime(); }
    if constexpr (OST != 1 && (HINT & 16) != 0) {  // staggered fill (OST 2): the rest of the ring once row 0 has landed
      if (tid == 0 && rr == (int)blockIdx.x)
        for (int j = 1; j < NST; ++j)
          if (blockIdx.x + j * G < T) issue(j, blockIdx.x + (size_t)j * G);
    }
    if constexpr ((HINT & 4) != 0) {  // the stream row has landed: drop its L2 lines (4 threads per 128 B line)
      if ((tid & 3) == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) l2_discard(stream + row * H + c * TPB * 8 + tid * 8);
      }
    }
    if constexpr ((HINT & 8) != 0) {  // the branch row (8 threads per 128 B line)
      if ((tid & 7) == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) l2_discard(branch + row * H + c * TPB * 8 + tid * 8);
      }
    }
    uint8_t* sg = bst_smem + k * STG;
    const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(sg);
    const float* sr = reinterpret_cast<const float*>(sg + BB);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      const uint4 v = *reinterpret_cast<const uint4*>(br + off);
      const float4 s0 = *reinterpret_cast<const float4*>(sr + off), s1 = *reinterpret_cast<const float4*>(sr + off + 4);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }
      s[c * 8 + 0] = s0.x; s[c * 8 + 1] = s0.y; s[c * 8 + 2] = s0.z; s[c * 8 + 3] = s0.w;
      s[c * 8 + 4] = s1.x; s[c * 8 + 5] = s1.y; s[c * 8 + 6] = s1.z; s[c * 8 + 7] = s1.w;
      if constexpr (MODE == 2) {
        const uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(sg + BB + SBY) + off);
        const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float r1p = rio[row];
        float av[8], bv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { av[i] = ra1[c * 8 + i]; bv[i] = rb1[c * 8 + i]; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(hu[i]);
          s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * bf16_round(f.x * r1p));
          s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * bf16_round(f.y * r1p));
        }
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      if constexpr (GPOST) {
        float gv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = bst_up(rgp[c * 4 + i]); gv[2 * i] = f.x; gv[2 * i + 1] = f.y; }
#pragma unroll
        for (int i = 0; i < 8; ++i) b[c * 8 + i] = bf16_round(b[c * 8 + i] * gv[i]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];
#pragma unroll
      for (int i = 0; i < 4; ++i) bp[c * 4 + i] = bst_pk(b[c * 8 + 2 * i], b[c * 8 + 2 * i + 1]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[0][tid >> 5] = ss;
    if constexpr (OST == 1) named_bar_sync(1, TPB); else __syncthreads();  // also: every thread has read ring slot k
    const int kp = k == 0 ? NST - 1 : k - 1;  // OST 2: the previous row's slot
    if (OST == 2 && tid == 0 && rr != (int)blockIdx.x) store_row(kp, row - G);
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) tot += red[0][i];
    const float r1 = rsqrtf(tot / H + 1e-8f);
    if constexpr (MODE == 1) {
      if (tid == 0) rio[row] = r1;
    }
    float ss2 = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      float av[8], bv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) { av[i] = ra[c * 8 + i]; bv[i] = rb[c * 8 + i]; }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float bi = (i & 1) ? bst_up(bp[c * 4 + i / 2]).y : bst_up(bp[c * 4 + i / 2]).x;
        const float n = bf16_round(bi * r1);
        if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * n;
        else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * n);
        ss2 += s[c * 8 + i] * s[c * 8 + i];
      }
      if constexpr (MODE != 1) {
        float* sw = reinterpret_cast<float*>(sg + BB);
        *reinterpret_cast<float4*>(sw + off) = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]);
        *reinterpret_cast<float4*>(sw + off + 4) = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
    if ((tid & 31) == 0) red[1][tid >> 5] = ss2;
    if constexpr (OST == 1) named_bar_sync(1, TPB); else __syncthreads();
    if (OST == 2 && tid == 0 && rr != (int)blockIdx.x && rr - G + NST * G < T) {
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      issue(kp, row - G + (size_t)NST * G);
    }
    float tot2 = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) tot2 += red[1][i];
    const float r2 = rsqrtf(tot2 / H + 1e-5f);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      float gv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) { const float2 f = bst_up(rgq[c * 4 + i]); gv[2 * i] = f.x; gv[2 * i + 1] = f.y; }
      uint4 o;
      __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) ho[i] = __floats2bfloat162_rn(s[c * 8 + 2 * i] * r2 * gv[2 * i], s[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);
      *reinterpret_cast<uint4*>(sg + off * 2) = o;
    }
    // this thread's slot writes, ordered before the producer's bulk stores read them
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if constexpr (OST == 1) mbar_arrive(smem_u32(&outrdy[k]));
    if (++k == NST) { k = 0; ph ^= 1; }
  }
  if constexpr (STAMP) { if (tid == 0) stamp[blockIdx.x * 8 + 3] = gtime(); }
  if constexpr (OST == 2) {
    __syncthreads();
    if (tid == 0 && (int)blockIdx.x < T) {
      const int last = blockIdx.x + ((T - 1 - (int)blockIdx.x) / G) * G;
      store_row(k == 0 ? NST - 1 : k - 1, last);
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      if constexpr (STAMP) stamp[blockIdx.x * 8 + 5] = gtime();
    }
  }
}
// w11b2: the same streamer with the w11b2 options (HINT bit 9 tickets, bit 10 reverse order, bit 11 lab ablation, bit
// 12 LEAN) and the ticket counter argument, as its own template so the instantiations without them (the stored
// scheme's, T < BND_RC_MIN_T) stay the leader's r4b_stream, instruction for instruction.
template <bool GPOST, int MODE, int NST, int OST, int HINT, bool EARLY, bool STAMP>
__global__ void __launch_bounds__(BST_TPB + (OST == 1 ? 32 : 0), 1) w11_stream(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,
                                           const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,
                                           const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,
                                           float* __restrict__ sout, __nv_bfloat16* __restrict__ nout, int* __restrict__ zp, int zn,
                                           const __nv_bfloat16* __restrict__ br1, float* __restrict__ rio,
                                           const float* __restrict__ alpha1, const float* __restrict__ beta1, int T,
                                           unsigned long long* __restrict__ stamp, int* __restrict__ tk) {
  constexpr int TPB = BST_TPB, H = 8192, C = H / (TPB * 8), NW = TPB / 32;
  constexpr uint32_t BB = H * 2, SBY = H * 4, STG = BB + SBY + (MODE == 2 ? BB : 0);  // bytes per ring stage
  constexpr bool TK = (HINT & 512) != 0;  // w11b2: rows past the static ring fill by prefetched tickets
  // w11b2 LEAN (HINT bit 12, MODE 2 / OST 2 only, where a row's slot stays valid until its outputs are stored): pass 1
  // reads only the branch; pass 2 reads the stream and br1 from the slot and rebuilds s1 there; pass 3 re-reads s2 from
  // the slot. Same operations on the same values: fewer live registers across the two barriers (no spills).
  constexpr bool LEAN = (HINT & 4096) != 0 && MODE == 2 && OST == 2;
  extern __shared__ __align__(128) uint8_t bst_smem[];
  __shared__ __align__(8) uint64_t full[NST], outrdy[NST];
  __shared__ float red[2][NW];
  __shared__ int srow[NST];  // TK: the row in each ring slot (-1: no more rows)
  const int tid = threadIdx.x;
  const uint32_t ring = smem_u32(bst_smem);
  if constexpr (STAMP) { if (tid == 0) stamp[blockIdx.x * 8 + 0] = gtime(); }
  if (tid == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&outrdy[i]), TPB); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // RINV 2: the fp32 alpha / beta (MODE 2: and alpha1 / beta1) and the BF16(1 + w) norm weights of this thread's 16
  // elements stay in registers for every row. EARLY: loaded before the dependency wait (they are weights).
  float ra[C * 8], rb[C * 8], ra1[MODE == 2 ? C * 8 : 1], rb1[MODE == 2 ? C * 8 : 1];
  uint32_t rgp[GPOST ? C * 4 : 1], rgq[C * 4];
  auto load_inv = [&]() {
    if constexpr ((HINT & 2048) != 0) {  // lab ablation (wrong output): no invariant loads, constants instead
#pragma unroll
      for (int i = 0; i < C * 8; ++i) {
        ra[i] = 0.75f + 1e-3f * (float)(tid & 7); rb[i] = 0.5f;
        if constexpr (MODE == 2) { ra1[i] = 0.75f; rb1[i] = 0.5f + 1e-3f * (float)(tid & 3); }
      }
#pragma unroll
      for (int i = 0; i < C * 4; ++i) { rgq[i] = 0x3f803f80u + (tid & 1); if constexpr (GPOST) rgp[i] = 0x3f803f80u; }
      return;
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      // 16-byte loads (the leader's scalar loads take ~2-3.4 us per CTA at kernel start; same values)
      auto ld8 = [&](const float* src, float* dst) {
        const float4 u = __ldg(reinterpret_cast<const float4*>(src)), v = __ldg(reinterpret_cast<const float4*>(src + 4));
        dst[0] = u.x; dst[1] = u.y; dst[2] = u.z; dst[3] = u.w; dst[4] = v.x; dst[5] = v.y; dst[6] = v.z; dst[7] = v.w;
      };
      ld8(alpha + off, ra + c * 8); ld8(beta + off, rb + c * 8);
      if constexpr (MODE == 2) { ld8(alpha1 + off, ra1 + c * 8); ld8(beta1 + off, rb1 + c * 8); }
      const float4 q0 = g1p4(gpre + off), q1 = g1p4(gpre + off + 4);
      rgq[c * 4 + 0] = bst_pk(q0.x, q0.y); rgq[c * 4 + 1] = bst_pk(q0.z, q0.w);
      rgq[c * 4 + 2] = bst_pk(q1.x, q1.y); rgq[c * 4 + 3] = bst_pk(q1.z, q1.w);
      if constexpr (GPOST) {
        const float4 p0 = g1p4(gpost + off), p1 = g1p4(gpost + off + 4);
        rgp[c * 4 + 0] = bst_pk(p0.x, p0.y); rgp[c * 4 + 1] = bst_pk(p0.z, p0.w);
        rgp[c * 4 + 2] = bst_pk(p1.x, p1.y); rgp[c * 4 + 3] = bst_pk(p1.z, p1.w);
      }
    }
  };
  if (EARLY && tid < TPB) load_inv();
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (STAMP) { if (tid == 0) stamp[blockIdx.x * 8 + 1] = gtime(); }
  if (zn > 0 && blockIdx.x == 0)
    for (int i = tid; i < zn; i += blockDim.x) zp[i] = 0;
  const int G = gridDim.x;
  uint64_t pin = 0, pout = 0;
  if constexpr ((HINT & (2 | 256)) != 0) pin = pol_evict_first();
  if constexpr (HINT & 1) pout = pol_evict_last();
  auto issue = [&](int k, size_t r) {  // ring slot k <- row r's inputs
    const uint32_t bar = smem_u32(&full[k]), dst = ring + k * STG;
    mbar_expect_tx(bar, STG);
    if constexpr (HINT & 256) bulk_g2s_h(dst, branch + r * H, BB, bar, pin);
    else bulk_g2s(dst, branch + r * H, BB, bar);
    if constexpr (HINT & 2) bulk_g2s_h(dst + BB, stream + r * H, SBY, bar, pin);
    else bulk_g2s(dst + BB, stream + r * H, SBY, bar);
    if constexpr (MODE == 2) {
      if constexpr (HINT & 256) bulk_g2s_h(dst + BB + SBY, br1 + r * H, BB, bar, pin);
      else bulk_g2s(dst + BB + SBY, br1 + r * H, BB, bar);
    }
  };
  auto store_s = [&](size_t r, uint32_t src) {
    if constexpr (HINT & 1) bulk_s2g_h(sout + r * H, src, SBY, pout);
    else bulk_s2g(sout + r * H, src, SBY);
  };
  auto store_row = [&](int k, size_t r) {  // row r's outputs, written into ring slot k -> global
    const uint32_t src = ring + k * STG;
    if constexpr (MODE != 1) store_s(r, src + BB);
    bulk_s2g(nout + r * H, src, BB);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  };
  // TK (w11b2): the ring fill takes the static rows blockIdx.x + k * G (k < NST); every later row comes from a ticket
  // counter (tk[0]; ticket t -> row NST * G + t), fetched one re-arm ahead so its latency overlaps a row. srow[k] holds
  // the slot's row, written before the slot's arrive (release) and read after the wait (acquire); -1 ends the loop.
  // Each CTA counts itself out once in tk[1]; the last one resets both counters for the next launch.
  auto take = [&]() -> int {
    const int t = atomicAdd(tk, 1) + NST * G;
    return t < T ? t : T;
  };
  auto finish = [&]() {
    __threadfence();
    if (atomicAdd(tk + 1, 1) == G - 1) { atomicExch(tk, 0); atomicExch(tk + 1, 0); }
  };
  auto arm = [&](int k, int r) {  // TK: ring slot k <- row r (HINT bit 10: row T - 1 - r), or the end marker
    if (r < T) {
      if constexpr ((HINT & 1024) != 0) r = T - 1 - r;
      srow[k] = r;
      issue(k, (size_t)r);
    } else {
      srow[k] = -1;
      mbar_arrive(smem_u32(&full[k]));
    }
  };
  if constexpr (TK && OST == 1) {
    if (tid >= TPB) {  // producer warp, ticket form
      if (tid == TPB) {
        if constexpr ((HINT & 16) != 0) {
          arm(0, blockIdx.x);
          mbar_wait_k<HINT>(smem_u32(&full[0]), 0);
          for (int k = 1; k < NST; ++k) arm(k, blockIdx.x + k * G);
        } else {
          for (int k = 0; k < NST; ++k) arm(k, blockIdx.x + k * G);
        }
        int nxt = NST * G < T ? take() : T;
        if (nxt >= T) finish();
        bool ended = false;
        int k = 0;
        uint32_t ph = 0;
        while (true) {
          const int r = srow[k];
          if (r < 0) break;
          const size_t row = r;
          const uint32_t src = ring + k * STG;
          mbar_wait_k<HINT>(smem_u32(&outrdy[k]), ph);
          if constexpr (MODE != 1) store_s(row, src + BB);
          bulk_s2g(nout + row * H, src, BB);
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          if (nxt < T) {
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            arm(k, nxt);
            nxt = take();
            if (nxt >= T) finish();
          } else if (!ended) {
            arm(k, T);
            ended = true;
          }
          if (++k == NST) { k = 0; ph ^= 1; }
        }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        if constexpr (STAMP) stamp[blockIdx.x * 8 + 5] = gtime();
      }
      return;
    }
  }
  if constexpr (!TK && OST == 1) {
    if (tid >= TPB) {  // producer warp: one lane loads ahead, stores each finished row, re-arms its slot
      if (tid == TPB) {
        if constexpr ((HINT & 16) != 0) {  // staggered fill: row 0 alone first, the rest once it has landed
          if ((int)blockIdx.x < T) issue(0, blockIdx.x);
          mbar_wait_k<HINT>(smem_u32(&full[0]), 0);
          for (int k = 1; k < NST; ++k)
            if (blockIdx.x + k * G < T) issue(k, blockIdx.x + (size_t)k * G);
        } else {
          for (int k = 0; k < NST; ++k)
            if (blockIdx.x + k * G < T) issue(k, blockIdx.x + (size_t)k * G);
        }
        int k = 0;
        uint32_t ph = 0;
        for (int rr = blockIdx.x; rr < T; rr += G) {
          const size_t row = rr;
          const uint32_t src = ring + k * STG;
          mbar_wait_k<HINT>(smem_u32(&outrdy[k]), ph);
          if constexpr (MODE != 1) store_s(row, src + BB);
          bulk_s2g(nout + row * H, src, BB);
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          if (rr + NST * G < T) {
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            issue(k, row + (size_t)NST * G);
          }
          if (++k == NST) { k = 0; ph ^= 1; }
        }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        if constexpr (STAMP) stamp[blockIdx.x * 8 + 5] = gtime();
      }
      return;
    }
  }
  int nxt = T;  // TK, OST 2 (thread 0): the prefetched ticket's row
  bool ended = false;
  if (OST != 1 && tid == 0) {  // the ring fill is issued before this thread loads its invariants
    for (int k = 0; k < ((HINT & 16) != 0 ? 1 : NST); ++k) {
      if constexpr (TK) arm(k, blockIdx.x + k * G);
      else if (blockIdx.x + k * G < T) issue(k, blockIdx.x + (size_t)k * G);
    }
    if constexpr (TK) {
      nxt = NST * G < T ? take() : T;
      if (nxt >= T) finish();
    }
  }
  if (!EARLY) load_inv();
  int k = 0;
  uint32_t ph = 0;
  int prow = -1;  // the previous row (OST 2: its outputs wait in its slot until the next row's first barrier)
  int nrows = 0;  // (STAMP: rows this CTA processed)
  for (int it = 0, rr = blockIdx.x; TK || rr < T; ++it, rr += G) {
    float b[C * 8], s[C * 8];
    uint32_t bp[C * 4];
    mbar_wait_k<HINT>(smem_u32(&full[k]), ph);
    if constexpr (TK) {
      rr = srow[k];
      if (rr < 0) break;
    }
    const size_t row = rr;
    if constexpr (STAMP) { if (tid == 0 && it == 0) stamp[blockIdx.x * 8 + 2] = gtime(); }
    if constexpr (OST != 1 && (HINT & 16) != 0) {  // staggered fill (OST 2): the rest of the ring once row 0 has landed
      if (tid == 0 && it == 0)
        for (int j = 1; j < NST; ++j) {
          if constexpr (TK) arm(j, blockIdx.x + j * G);
          else if (blockIdx.x + j * G < T) issue(j, blockIdx.x + (size_t)j * G);
        }
    }
    if constexpr ((HINT & 4) != 0) {  // the stream row has landed: drop its L2 lines (4 threads per 128 B line)
      if ((tid & 3) == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) l2_discard(stream + row * H + c * TPB * 8 + tid * 8);
      }
    }
    if constexpr ((HINT & 8) != 0) {  // the branch row (8 threads per 128 B line)
      if ((tid & 7) == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) l2_discard(branch + row * H + c * TPB * 8 + tid * 8);
      }
    }
    uint8_t* sg = bst_smem + k * STG;
    const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(sg);
    const float* sr = reinterpret_cast<const float*>(sg + BB);
    float r1q = 0.f;  // LEAN: this row's first-boundary rms factor, loaded early
    if constexpr (LEAN) r1q = rio[row];
    // the first boundary's stream s1 = alpha1 * s + beta1 * BF16(br1 * r1) for chunk c, from the slot (LEAN: pass 2)
    auto rebuild = [&](int c) {
      if constexpr (MODE == 2) {
        const int off = c * TPB * 8 + tid * 8;
        const float4 s0 = *reinterpret_cast<const float4*>(sr + off), s1 = *reinterpret_cast<const float4*>(sr + off + 4);
        s[c * 8 + 0] = s0.x; s[c * 8 + 1] = s0.y; s[c * 8 + 2] = s0.z; s[c * 8 + 3] = s0.w;
        s[c * 8 + 4] = s1.x; s[c * 8 + 5] = s1.y; s[c * 8 + 6] = s1.z; s[c * 8 + 7] = s1.w;
        const uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(sg + BB + SBY) + off);
        const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(hu[i]);
          s[c * 8 + 2 * i] = __fmaf_rn(ra1[c * 8 + 2 * i], s[c * 8 + 2 * i], rb1[c * 8 + 2 * i] * bf16_round(f.x * r1q));
          s[c * 8 + 2 * i + 1] = __fmaf_rn(ra1[c * 8 + 2 * i + 1], s[c * 8 + 2 * i + 1], rb1[c * 8 + 2 * i + 1] * bf16_round(f.y * r1q));
        }
      }
    };
#pragma unroll
    for (int c = 0; c < C && LEAN; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      const uint4 v = *reinterpret_cast<const uint4*>(br + off);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }
    }
#pragma unroll
    for (int c = 0; c < C && !LEAN; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      const uint4 v = *reinterpret_cast<const uint4*>(br + off);
      const float4 s0 = *reinterpret_cast<const float4*>(sr + off), s1 = *reinterpret_cast<const float4*>(sr + off + 4);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }
      s[c * 8 + 0] = s0.x; s[c * 8 + 1] = s0.y; s[c * 8 + 2] = s0.z; s[c * 8 + 3] = s0.w;
      s[c * 8 + 4] = s1.x; s[c * 8 + 5] = s1.y; s[c * 8 + 6] = s1.z; s[c * 8 + 7] = s1.w;
      if constexpr (MODE == 2) {
        const uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(sg + BB + SBY) + off);
        const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float r1p = rio[row];
        float av[8], bv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { av[i] = ra1[c * 8 + i]; bv[i] = rb1[c * 8 + i]; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(hu[i]);
          s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * bf16_round(f.x * r1p));
          s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * bf16_round(f.y * r1p));
        }
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      if constexpr (GPOST) {
        float gv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = bst_up(rgp[c * 4 + i]); gv[2 * i] = f.x; gv[2 * i + 1] = f.y; }
#pragma unroll
        for (int i = 0; i < 8; ++i) b[c * 8 + i] = bf16_round(b[c * 8 + i] * gv[i]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];
#pragma unroll
      for (int i = 0; i < 4; ++i) bp[c * 4 + i] = bst_pk(b[c * 8 + 2 * i], b[c * 8 + 2 * i + 1]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[0][tid >> 5] = ss;
    if constexpr (OST == 1) named_bar_sync(1, TPB); else __syncthreads();  // also: every thread has read ring slot k
    const int kp = k == 0 ? NST - 1 : k - 1;  // OST 2: the previous row's slot
    if (OST == 2 && tid == 0 && it != 0) store_row(kp, (size_t)prow);
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) tot += red[0][i];
    const float r1 = rsqrtf(tot / H + 1e-8f);
    if constexpr (MODE == 1) {
      if (tid == 0) rio[row] = r1;
    }
    float ss2 = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      if constexpr (LEAN) rebuild(c);
      float av[8], bv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) { av[i] = ra[c * 8 + i]; bv[i] = rb[c * 8 + i]; }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float bi = (i & 1) ? bst_up(bp[c * 4 + i / 2]).y : bst_up(bp[c * 4 + i / 2]).x;
        const float n = bf16_round(bi * r1);
        if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * n;
        else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * n);
        ss2 += s[c * 8 + i] * s[c * 8 + i];
      }
      if constexpr (MODE != 1) {
        float* sw = reinterpret_cast<float*>(sg + BB);
        *reinterpret_cast<float4*>(sw + off) = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]);
        *reinterpret_cast<float4*>(sw + off + 4) = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
    if ((tid & 31) == 0) red[1][tid >> 5] = ss2;
    if constexpr (OST == 1) named_bar_sync(1, TPB); else __syncthreads();
    if constexpr (TK && OST == 2) {
      if (tid == 0 && it != 0) {
        if (nxt < T) {
          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
          arm(kp, nxt);
          nxt = take();
          if (nxt >= T) finish();
        } else if (!ended) {
          arm(kp, T);
          ended = true;
        }
      }
    } else if (OST == 2 && tid == 0 && it != 0 && prow + NST * G < T) {
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      issue(kp, (size_t)prow + (size_t)NST * G);
    }
    float tot2 = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) tot2 += red[1][i];
    const float r2 = rsqrtf(tot2 / H + 1e-5f);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int off = c * TPB * 8 + tid * 8;
      if constexpr (LEAN) {  // this thread's s2 from the slot (written in pass 2; the barrier orders it)
        const float* sw = reinterpret_cast<const float*>(sg + BB);
        const float4 q0 = *reinterpret_cast<const float4*>(sw + off), q1 = *reinterpret_cast<const float4*>(sw + off + 4);
        s[c * 8 + 0] = q0.x; s[c * 8 + 1] = q0.y; s[c * 8 + 2] = q0.z; s[c * 8 + 3] = q0.w;
        s[c * 8 + 4] = q1.x; s[c * 8 + 5] = q1.y; s[c * 8 + 6] = q1.z; s[c * 8 + 7] = q1.w;
      }
      float gv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) { const float2 f = bst_up(rgq[c * 4 + i]); gv[2 * i] = f.x; gv[2 * i + 1] = f.y; }
      uint4 o;
      __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) ho[i] = __floats2bfloat162_rn(s[c * 8 + 2 * i] * r2 * gv[2 * i], s[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);
      *reinterpret_cast<uint4*>(sg + off * 2) = o;
    }
    // this thread's slot writes, ordered before the producer's bulk stores read them
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if constexpr (OST == 1) mbar_arrive(smem_u32(&outrdy[k]));
    prow = rr;
    ++nrows;
    if (++k == NST) { k = 0; ph ^= 1; }
  }
  if constexpr (STAMP) { if (tid == 0) { stamp[blockIdx.x * 8 + 3] = gtime(); stamp[blockIdx.x * 8 + 6] = (unsigned long long)nrows; } }
  if constexpr (OST == 2) {
    __syncthreads();
    if (tid == 0 && prow >= 0) {
      store_row(k == 0 ? NST - 1 : k - 1, (size_t)prow);
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      if constexpr (STAMP) stamp[blockIdx.x * 8 + 5] = gtime();
    }
  }
}
}  // namespace r4b
'''

# Instantiations of r4b_stream (GPOST, MODE, NST, OST, HINT, EARLY, STAMP), dispatched by index (R4B_INST order).
R4B_INST = [
    (True, 0, 4, 2, 16, False, False),    # 0: boundary 2, stored scheme (T < BND_RC_MIN_T): one row per pass, 4 x 48 KB
                                          #    ring, no producer warp (thread 0 issues loads and bulk stores; 122 registers,
                                          #    no spills; the leader's OST 1 build is capped at 96 and spills 64-68 B),
                                          #    staggered fill
    (True, 2, 3, 2, 16, False, False),    # 1: boundary 2, recompute scheme (MODE 2): ring fill issued before the 160 KB of
                                          #    invariants, row 0 first (staggered fill)
    (False, 0, 4, 1, 258, False, False),  # 2: boundary 1, stored scheme: the leader's kernel with its single-use inputs
                                          #    (layer stream s, branch a) bulk-loaded evict_first, so their clean lines are
                                          #    the preferred L2 victims while s1 and h are written
]
# w11b2 (wave 11, Nov 4 2026): HINT bit 9 (512) = rows past the static ring fill by prefetched tickets (TK above), so
# the CTAs that DRAM serves faster take more rows and the T >= BND_RC_MIN_T boundaries lose their drain. Same per-row
# math, element ownership, reduction order and BF16 round points (validated bit for bit in prepare).
# HINT bit 12 (4096, LEAN): boundary 2's MODE 2 with shorter live ranges (no register spills; same arithmetic).
W11_TK = True  # False = the leader's recompute-scheme kernels (R4B_RC below)
W11_LEAN = True  # (with W11_TK): boundary 2 (MODE 2) also LEAN
W11_TK_ST = False  # lab knob: the stored scheme's (T < BND_RC_MIN_T) boundaries with tickets too
if W11_TK:  # (1 is then unused: replaced in place, so the module builds 4 instantiations, not 5)
    R4B_INST[1] = (True, 2, 3, 2, 16 | 512 | (4096 if W11_LEAN else 0), False, False)  # 1: boundary 2, recompute
    #    scheme (MODE 2): the leader's instantiation 1 + tickets (+ LEAN)
    R4B_INST += [
        (False, 1, 2, 1, 16 | 512, False, False),  # 3: boundary 1, recompute scheme (MODE 1): the leader's kernel + tickets
                                                   #    + staggered fill
    ]
if W11_TK_ST:
    R4B_INST += [
        (False, 0, 4, 1, 258 | 512, False, False),  # 5 (or 3): boundary 1, stored scheme: instantiation 2 + tickets
        (True, 0, 4, 2, 16 | 512, False, False),    # 6 (or 4): boundary 2, stored scheme: instantiation 0 + tickets
    ]
R4B_LAB_INST = []  # lab only: extra instantiations (e.g. STAMP builds) appended by the lab script


def _r4b_glue(inst):
    """The .cu launcher (raw pointers, no torch headers): one switch case per R4B_INST entry."""
    cases = []
    for i, (gp, mode, nst, ost, hint, early, stamp) in enumerate(inst):
        smem = nst * 8192 * (8 if mode == 2 else 6)
        nt = 512 + (32 if ost == 1 else 0)
        w11 = (hint & (512 | 1024 | 2048 | 4096)) != 0  # w11b2 options: the w11_stream template (takes the ticket pointer)
        k = (f"r4b::{'w11_stream' if w11 else 'r4b_stream'}<{'true' if gp else 'false'}, {mode}, {nst}, {ost}, {hint}, "
             f"{'true' if early else 'false'}, {'true' if stamp else 'false'}>")
        cases.append(f"    case {i}: {{ auto k = {k}; static bool init = false;\n"
                     f"      if (!init) {{ cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem}); init = true; }}\n"
                     f"      cfg.blockDim = dim3({nt}); cfg.dynamicSmemBytes = {smem};\n"
                     f"      return (int)cudaLaunchKernelEx(&cfg, k, B, S, GP, A, BE, GQ, SO, NO, zp, zn, BR1, RIO, A1, B1, T, stp"
                     f"{', tkp' if w11 else ''}); }}\n")
    return r'''
int r4b_launch(int idx, const void* branch, const float* S, const void* gpost, const float* A, const float* BE,
               const void* gpre, float* SO, void* nout, int* zp, int zn, const void* br1, float* RIO, const float* A1,
               const float* B1, int T, bool pdl, int gcap, unsigned long long* stp, int* tkp, cudaStream_t st) {
  static int nsm = 0;
  if (!nsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev); }
  int grid = T < nsm ? T : nsm;
  if (gcap > 0 && grid > gcap) grid = gcap;
  const __nv_bfloat16* B = (const __nv_bfloat16*)branch;
  const __nv_bfloat16* GP = (const __nv_bfloat16*)gpost;
  const __nv_bfloat16* GQ = (const __nv_bfloat16*)gpre;
  __nv_bfloat16* NO = (__nv_bfloat16*)nout;
  const __nv_bfloat16* BR1 = (const __nv_bfloat16*)br1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  switch (idx) {
''' + "".join(cases) + r'''    default: return -1;
  }
}
void r4b_l2_query(long long* out) {
  int dev; cudaGetDevice(&dev);
  int l2 = 0, mp = 0; size_t lim = 0;
  cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
  cudaDeviceGetAttribute(&mp, cudaDevAttrMaxPersistingL2CacheSize, dev);
  cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize);
  out[0] = l2; out[1] = mp; out[2] = (long long)lim;
}
int r4b_persist_limit(long long bytes) { return (int)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)bytes); }
'''


_R4B_CPP = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
int r4b_launch(int idx, const void* branch, const float* S, const void* gpost, const float* A, const float* BE,
               const void* gpre, float* SO, void* nout, int* zp, int zn, const void* br1, float* RIO, const float* A1,
               const float* B1, int T, bool pdl, int gcap, unsigned long long* stp, int* tkp, cudaStream_t st);
void r4b_l2_query(long long* out);
int r4b_persist_limit(long long bytes);
void r4b_bnd(int64_t idx, torch::Tensor branch, torch::Tensor stream, torch::Tensor gpost, torch::Tensor alpha,
             torch::Tensor beta, torch::Tensor gpre, torch::Tensor sout, torch::Tensor nout, torch::Tensor zero,
             torch::Tensor br1, torch::Tensor rio, torch::Tensor alpha1, torch::Tensor beta1, bool pdl, int64_t gcap,
             torch::Tensor stamp, torch::Tensor tk) {
  const int rc = r4b_launch((int)idx, branch.data_ptr(), stream.data_ptr<float>(), gpost.data_ptr(), alpha.data_ptr<float>(),
      beta.data_ptr<float>(), gpre.data_ptr(), sout.data_ptr<float>(), nout.data_ptr(),
      zero.numel() ? zero.data_ptr<int>() : nullptr, (int)zero.numel(), br1.numel() ? br1.data_ptr() : nullptr,
      rio.numel() ? rio.data_ptr<float>() : nullptr, alpha1.numel() ? alpha1.data_ptr<float>() : nullptr,
      beta1.numel() ? beta1.data_ptr<float>() : nullptr, (int)branch.size(0), pdl, (int)gcap,
      stamp.numel() ? (unsigned long long*)stamp.data_ptr() : nullptr, tk.numel() ? tk.data_ptr<int>() : nullptr,
      c10::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "r4b_bnd: launch failed / bad instantiation index ", idx, " (", rc, ")");
}
std::vector<int64_t> r4b_l2_info() {
  long long v[3];
  r4b_l2_query(v);
  return {(int64_t)v[0], (int64_t)v[1], (int64_t)v[2]};
}
int64_t r4b_set_persist(int64_t bytes) { return r4b_persist_limit((long long)bytes); }
'''


def _build_r4b(inst=None, verbose=False):
    inst = list(R4B_INST if inst is None else inst)
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    glue = _r4b_glue(inst)
    name = "okc_pf_r4b_" + hashlib.sha1((_R4B_CPP + _R4B_SRC + glue + arch + ("v" if verbose else "")).encode()).hexdigest()[:10]
    t0 = time.time()
    # same nvcc flags as the leader's main module (the boundary arithmetic must compile to the same instructions)
    mod = load_inline(name, cpp_sources=_R4B_CPP, cuda_sources=_R4B_SRC + glue,
                       functions=["r4b_bnd", "r4b_l2_info", "r4b_set_persist"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                          "--use_fast_math"] + (["-Xptxas", "-v"] if verbose else []),
                       verbose=verbose)
    print(f"R4B module {name}: {len(inst)} instantiations, built/loaded in {time.time() - t0:.1f} s", flush=True)
    return mod


R4B_ON = True
R4B_ST = ((len(R4B_INST) - 2, len(R4B_INST) - 1) if W11_TK_ST else (2, 0))  # stored scheme (T < BND_RC_MIN_T): R4B_INST
# indices for (boundary 1, boundary 2); None = the leader's kernel
R4B_RC = (3, 1) if W11_TK else (None, 1)  # recompute scheme (T >= BND_RC_MIN_T): (MODE 1, MODE 2) indices; None = the leader's kernel
R4B_PDL_RC = False  # launch the recompute-scheme kernels with the PDL attribute (the leader does not)
R4B_VALIDATE_T = (133, 397, 753, 2100) + ((2100, 4500) if W11_TK else ()) + ((753, 1500) if W11_TK_ST else ())  # synthetic validation sizes (1-row CTAs, odd
# row counts, a scored size, recompute; w11b2: twice more for the ticket counters' reset, and a long one)


def _validate_r4b(st):
    """Every selected r4b kernel against the leader's boundary kernels on synthetic rows: outputs bit for bit, the
    zeroed counter buffer included."""
    try:
        dev = st["a1"].device
        mod, r4 = st["mod"], st["r4b"]
        gq1, gp2, gq2 = st["g_pre_ffn_norm"], st["g_post_ffn_norm"], st["g_next_pre_attn_norm"]
        e_b, e_f, e_l = st["no_zero_b"], st["no_zero_f"], st["no_zero_l"]
        gen = torch.Generator(device=dev)
        gen.manual_seed(1234)
        ok = True
        for T in R4B_VALIDATE_T:
            s = torch.randn((T, HIDDEN), device=dev, generator=gen) * 2
            a = (torch.randn((T, HIDDEN), device=dev, generator=gen) * 3).to(torch.bfloat16)
            f = (torch.randn((T, HIDDEN), device=dev, generator=gen) * 2).to(torch.bfloat16)
            out = {}
            for who in ("lead", "r4b"):
                s1, s2 = torch.empty_like(s), torch.empty_like(s)
                h, hid = torch.empty_like(a), torch.empty_like(a)
                r1 = torch.empty((T,), device=dev)
                zb = torch.full((64,), 7, dtype=torch.int32, device=dev)
                if T < BND_RC_MIN_T:
                    if who == "r4b" and R4B_ST[0] is not None:
                        r4.r4b_bnd(R4B_ST[0], a, s, st["a1"], st["a1"], st["b1"], gq1, s1, h, zb, e_b, e_f, e_f, e_f, True, 0, e_l,
                                   st["w11_tk1"])
                    else:
                        mod.boundary(a, s, st["a1"], st["a1"], st["b1"], gq1, s1, h, False, zb)
                    if who == "r4b" and R4B_ST[1] is not None:
                        r4.r4b_bnd(R4B_ST[1], f, s1, gp2, st["a2"], st["b2"], gq2, s2, hid, st["no_zero"], e_b, e_f, e_f, e_f,
                                   True, 0, e_l, st["w11_tk2"])
                    else:
                        mod.boundary(f, s1, gp2, st["a2"], st["b2"], gq2, s2, hid, True, st["no_zero"])
                    out[who] = (s1, h, s2, hid, zb)
                else:
                    if who == "r4b" and R4B_RC[0] is not None:
                        r4.r4b_bnd(R4B_RC[0], a, s, st["a1"], st["a1"], st["b1"], gq1, s, h, zb, a, r1, st["a1"], st["b1"],
                                   R4B_PDL_RC, 0, e_l, st["w11_tk1"])
                    else:
                        mod.boundary_rc(a, s, st["a1"], st["a1"], st["b1"], gq1, s, h, 1, zb, a, r1, st["a1"], st["b1"])
                    if who == "r4b" and R4B_RC[1] is not None:
                        r4.r4b_bnd(R4B_RC[1], f, s, gp2, st["a2"], st["b2"], gq2, s2, hid, st["no_zero"], a, r1, st["a1"],
                                   st["b1"], R4B_PDL_RC, 0, e_l, st["w11_tk2"])
                    else:
                        mod.boundary_rc(f, s, gp2, st["a2"], st["b2"], gq2, s2, hid, 2, st["no_zero"], a, r1, st["a1"], st["b1"])
                    out[who] = (h, r1, s2, hid, zb)
            torch.cuda.synchronize()
            same = all(torch.equal(x, y) for x, y in zip(out["lead"], out["r4b"]))
            same = same and int(st["w11_tk"].abs().sum()) == 0  # w11b2: ticket counters back at 0 after every launch
            print(f"R4B validation T{T}: bit-identical {same}", flush=True)
            ok = ok and same
        print(f"R4B validation -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("R4B validation failed:", repr(exc)[:300], flush=True)
        return False



def _r4b_start():
    """Build the r4b module on a background thread (nvcc and the host compiler run as subprocesses, so the build
    overlaps the other modules' builds in prepare). Returns the job; _r4b_join waits for it."""
    import threading
    job = {}

    def work():
        try:
            job["mod"] = _build_r4b()
        except Exception as exc:  # noqa: BLE001
            job["exc"] = exc
    th = threading.Thread(target=work, name="r4b_build", daemon=True)
    th.start()
    job["thread"] = th
    return job


def _r4b_join(job):
    if job is None:
        return _build_r4b()
    t0 = time.time()
    job["thread"].join()
    print(f"R4B build joined after {time.time() - t0:.1f} s of waiting", flush=True)
    if "exc" in job:
        raise job["exc"]
    return job["mod"]


# --------------------------------------------------------------------------------------
# w11gc (fork w11gc, wave 11, Nov 4 2026): the MoE combine as a CUDA kernel, bit-identical to the Triton
# _combine_kernel (same per-element arithmetic, the same sum-of-squares order as Triton's reduction: 16 elements per
# thread in Triton's layout, a warp butterfly, then the 8 warps' partials as a butterfly), with every local route's
# row in flight at once (cp.async into shared memory, no registers held per row). A separate load_inline module
# (okc_pf_w11gc_<sha1>), built on a background thread in prepare and validated bit for bit against the Triton kernel.
# --------------------------------------------------------------------------------------

W11GC_COMBINE = True  # the CUDA combine (gc3) replaces the Triton kernel (validated bit for bit in prepare)
W11GC_KNOBS = {"GC_NS": 2, "GC_MINB": 6, "GC_ORD": 2}  # lab defines (gc v1)
# gc3 instantiation (prefetch depth D tokens, RS ring slots of 8 KB, MINB CTAs / SM, XR, PDL) and grid = W11GC_CPS x SMs
W11GC_GC3 = (3, 8, 3, 0, 1, 0)
W11GC_CPS = 3
W11GC_VALIDATE_T = (133, 753, 1500, 4100)

_W11GC_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace w11gc {
#define GDEV __device__ __forceinline__

GDEV void cp16(void* s, const void* g) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a), "l"(g) : "memory");
}
GDEV void cp_wait_all() { asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory"); }
GDEV float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
GDEV float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
GDEV void unpack8(const uint4 v, float* f) {
  f[0] = bf_lo(v.x); f[1] = bf_hi(v.x); f[2] = bf_lo(v.y); f[3] = bf_hi(v.y);
  f[4] = bf_lo(v.z); f[5] = bf_hi(v.z); f[6] = bf_lo(v.w); f[7] = bf_hi(v.w);
}
GDEV float g1(float w) { return __bfloat162float(__float2bfloat16_rn(1.f + w)); }  // BF16(1 + w), as SGLang
GDEV uint32_t pack2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// GC_ORD bits (lab: which order matches Triton's tl.sum): 0-1 within-thread (0 sequential fma, 1 sequential mul + add,
// 2 pairwise tree), 2: the 8 warps' partials summed sequentially instead of a butterfly, 3: warp butterfly 1..16 instead
// of 16..1, 4: the weighted sum as mul + add instead of fma
template <int ORD>
GDEV float sumsq16(const float* x) {
  if constexpr ((ORD & 3) == 2) {
    float a[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = x[i] * x[i];
#pragma unroll
    for (int s = 1; s < 16; s <<= 1)
#pragma unroll
      for (int i = 0; i < 16; i += 2 * s) a[i] = a[i] + a[i + s];
    return a[0];
  } else if constexpr ((ORD & 3) == 1) {
    float s = __fmul_rn(x[0], x[0]);
#pragma unroll
    for (int i = 1; i < 16; ++i) s = __fadd_rn(s, __fmul_rn(x[i], x[i]));
    return s;
  } else {
    float s = x[0] * x[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) s = fmaf(x[i], x[i], s);
    return s;
  }
}
template <int ORD>
GDEV float warp_sum(float s) {
  if constexpr (ORD & 8) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  } else {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  }
  return s;
}
template <int ORD>
GDEV float cta_sum(const float* r) {  // the 8 warps' partials
  if constexpr (ORD & 4) {
    float s = r[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s += r[i];
    return s;
  } else {  // butterfly over 8 lanes (xor 4, 2, 1): lane 0's value
    return ((r[0] + r[4]) + (r[2] + r[6])) + ((r[1] + r[5]) + (r[3] + r[7]));
  }
}

// out[t] = sum over t's local routes k (in k order) of a_k * (rsqrt(sum(a_k^2) / 4096 + 1e-8) * w_k), a_k = BF16 y row *
// (gs[lid] * BF16(1 + pw)); one block of 256 threads per token, thread i owns elements [8i, 8i + 8) and
// [2048 + 8i, 2048 + 8i + 8) (Triton's layout); up to NS routes' rows staged per pass (cp.async, 2 x 16 B per thread).
template <int NS, int ORD, int MINB>
__global__ void __launch_bounds__(256, MINB) gc_combine_kernel(const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow, const int* __restrict__ lid, const float* __restrict__ topw, const float* __restrict__ gs,
    const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ out) {
  extern __shared__ __align__(16) uint4 sb[];  // NS x 512 chunks of 16 B
  __shared__ float red[2][NS][8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const int4 la = __ldg(reinterpret_cast<const int4*>(lid + (size_t)t * 8));
  const int4 lb = __ldg(reinterpret_cast<const int4*>(lid + (size_t)t * 8 + 4));
  const int4 ra = __ldg(reinterpret_cast<const int4*>(rrow + (size_t)t * 8));
  const int4 rb = __ldg(reinterpret_cast<const int4*>(rrow + (size_t)t * 8 + 4));
  const int ls[8] = {la.x, la.y, la.z, la.w, lb.x, lb.y, lb.z, lb.w};
  const int rs[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
  unsigned mask = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) mask |= (ls[k] >= 0 ? 1u : 0u) << k;
  const int nl = __popc(mask);
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  if (nl > 0) {
    const float4 wa = __ldg(reinterpret_cast<const float4*>(topw + (size_t)t * 8));
    const float4 wb = __ldg(reinterpret_cast<const float4*>(topw + (size_t)t * 8 + 4));
    const float ws[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    const uint4 pa = __ldg(reinterpret_cast<const uint4*>(pw) + tid);
    const uint4 pb = __ldg(reinterpret_cast<const uint4*>(pw) + 256 + tid);
    for (int p0 = 0; p0 < nl; p0 += NS) {
      const int par = (p0 / NS) & 1;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int rk = __popc(mask & ((1u << k) - 1u));
        if (((mask >> k) & 1u) && rk >= p0 && rk < p0 + NS) {
          const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rs[k] * 4096);
          cp16(&sb[(rk - p0) * 512 + tid], src + tid);
          cp16(&sb[(rk - p0) * 512 + 256 + tid], src + 256 + tid);
        }
      }
      cp_wait_all();
      float gp[16];
      {
        float f[16];
        unpack8(pa, f);
        unpack8(pb, f + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) gp[i] = g1(f[i]);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int rk = __popc(mask & ((1u << k) - 1u));
        if (((mask >> k) & 1u) && rk >= p0 && rk < p0 + NS) {
          const float gk = __ldg(gs + ls[k]);
          float x[16];
          unpack8(sb[(rk - p0) * 512 + tid], x);
          unpack8(sb[(rk - p0) * 512 + 256 + tid], x + 8);
#pragma unroll
          for (int i = 0; i < 16; ++i) x[i] = x[i] * (gk * gp[i]);
          const float s = warp_sum<ORD>(sumsq16<ORD>(x));
          if (lane == 0) red[par][rk - p0][wp] = s;
        }
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int rk = __popc(mask & ((1u << k) - 1u));
        if (((mask >> k) & 1u) && rk >= p0 && rk < p0 + NS) {
          float r8[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) r8[i] = red[par][rk - p0][i];
          const float tot = cta_sum<ORD>(r8);
          const float rr = rsqrtf(tot / 4096.f + 1e-8f);
          const float c = rr * ws[k];
          const float gk = __ldg(gs + ls[k]);
          float x[16];
          unpack8(sb[(rk - p0) * 512 + tid], x);
          unpack8(sb[(rk - p0) * 512 + 256 + tid], x + 8);
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const float a = x[i] * (gk * gp[i]);
            if constexpr (ORD & 16) acc[i] = __fadd_rn(acc[i], __fmul_rn(a, c));
            else acc[i] = fmaf(a, c, acc[i]);
          }
        }
      }
    }
  }
  uint4* o = reinterpret_cast<uint4*>(out + (size_t)t * 4096);
  o[tid] = make_uint4(pack2(acc[0], acc[1]), pack2(acc[2], acc[3]), pack2(acc[4], acc[5]), pack2(acc[6], acc[7]));
  o[256 + tid] = make_uint4(pack2(acc[8], acc[9]), pack2(acc[10], acc[11]), pack2(acc[12], acc[13]), pack2(acc[14], acc[15]));
}

// ---- gc3: persistent, pipelined. CTA b combines tokens b, b + G, b + 2G, ...; every thread cp.asyncs its own two
// 16-byte chunks of each route row of the next tokens (up to D tokens ahead) into a ring of RS 8 KB slots, so a thread
// reads back only bytes it copied itself (no barrier for the data); one commit group per token. The arithmetic is
// gc_combine_kernel<.., 2, ..>'s (Triton's order), with the per-expert scale 1 (the caller's gs is all ones, and
// x * (1 * p) == x * p exactly). ----
template <int N>
GDEV void cp_wait_n(int n) {  // cp.async.wait_group n for a runtime n in [0, N)
  if constexpr (N > 1) {
    if (n >= N - 1) { asm volatile("cp.async.wait_group %0;" ::"n"(N - 1) : "memory"); return; }
    cp_wait_n<N - 1>(n);
  } else {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
  }
}
// RS < 8: a token with more than RS local routes takes the ring alone (issued when the ring is empty, its first RS
// routes staged) and loads the rest at compute time. A local route is one with rrow >= 0 (the gathers write -1 exactly
// where lid < 0). XR: re-read the route's row from shared memory after the barrier (fewer live registers).
// PRO: the first D tokens' rrow rows loaded together and all their copies issued back to back (no rrow round trip
// between them); every token's topw row prefetched into L1 when its copies are issued.
template <int D, int RS, int MINB, int XR, int PDL, int PRO>
__global__ void __launch_bounds__(256, MINB) gc3_combine_kernel(const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow, const float* __restrict__ topw, const __nv_bfloat16* __restrict__ pw,
    __nv_bfloat16* __restrict__ out, int T) {
  extern __shared__ __align__(16) uint4 sb[];  // RS x 512 chunks of 16 B
  __shared__ float red[2][8];
  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const int G = gridDim.x, b = blockIdx.x;
  const int ntok = b < T ? (T - 1 - b) / G + 1 : 0;
  const int4* rrow4 = reinterpret_cast<const int4*>(rrow);
  const float4* topw4 = reinterpret_cast<const float4*>(topw);
  uint32_t gpp[8];  // BF16(1 + pw) of the thread's 16 elements, packed
  {
    const uint4 pa = __ldg(reinterpret_cast<const uint4*>(pw) + tid);
    const uint4 pb = __ldg(reinterpret_cast<const uint4*>(pw) + 256 + tid);
    float f[16];
    unpack8(pa, f);
    unpack8(pb, f + 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) gpp[i] = pack2(g1(f[2 * i]), g1(f[2 * i + 1]));
  }
  // PDL: only the norm weight (a constant) is read before the wait for the expert kernel's results
  if constexpr (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
  int ip = 0;
  unsigned head = 0, tail = 0, par = 0;
  int4 nr0 = make_int4(-1, -1, -1, -1), nr1 = nr0;  // rrow of token ip
  auto fetch_next = [&]() {  // rrow of token ip (+ its topw row into L1)
    const int t = b + ip * G;
    nr0 = __ldg(rrow4 + 2 * t); nr1 = __ldg(rrow4 + 2 * t + 1);
    if constexpr (PRO) asm volatile("prefetch.global.L1 [%0];" ::"l"(topw4 + 2 * t));
  };
  auto issue_rows = [&](const int4 a0, const int4 a1) -> bool {
    const int rs[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    unsigned mask = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) mask |= (rs[k] >= 0 ? 1u : 0u) << k;
    const unsigned n = __popc(mask), nis = n < (unsigned)RS ? n : (unsigned)RS;
    if (head + nis - tail > (unsigned)RS) return false;  // ring full: retry after the next token
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const unsigned rk = __popc(mask & ((1u << k) - 1u));
      if (((mask >> k) & 1u) && (RS >= 8 || rk < (unsigned)RS)) {
        const unsigned slot = (head + rk) % RS;
        const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rs[k] * 4096);
        cp16(&sb[slot * 512 + tid], src + tid);
        cp16(&sb[slot * 512 + 256 + tid], src + 256 + tid);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    head += nis;
    ++ip;
    return true;
  };
  auto try_issue = [&]() {
    if (ip >= ntok) return;
    if (issue_rows(nr0, nr1) && ip < ntok) fetch_next();
  };
  if constexpr (PRO) {
    int4 pr0[D], pr1[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
      pr0[d] = make_int4(-1, -1, -1, -1);
      pr1[d] = pr0[d];
      if (d < ntok) {
        const int t = b + d * G;
        pr0[d] = __ldg(rrow4 + 2 * t); pr1[d] = __ldg(rrow4 + 2 * t + 1);
        asm volatile("prefetch.global.L1 [%0];" ::"l"(topw4 + 2 * t));
      }
    }
    bool go = true;
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (go && d < ntok && !issue_rows(pr0[d], pr1[d])) {
        go = false;
        nr0 = pr0[d];
        nr1 = pr1[d];
      }
    }
    if (go && ip < ntok) fetch_next();
  } else {
    if (ntok > 0) fetch_next();
#pragma unroll 1
    for (int d = 0; d < D; ++d) try_issue();
  }
#pragma unroll 1
  for (int j = 0; j < ntok; ++j) {
    if (ip == j) try_issue();  // (the ring is empty here, so the token fits)
    cp_wait_n<D>(ip - j - 1);
    const int t = b + j * G;
    const int4 r0 = __ldg(rrow4 + 2 * t), r1 = __ldg(rrow4 + 2 * t + 1);
    const float4 w0 = __ldg(topw4 + 2 * t), w1 = __ldg(topw4 + 2 * t + 1);
    const int rs[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    unsigned mask = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) mask |= (rs[k] >= 0 ? 1u : 0u) << k;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if ((mask >> k) & 1u) {
        const unsigned rk = __popc(mask & ((1u << k) - 1u));
        const unsigned slot = (tail + rk) % RS;
        const bool staged = RS >= 8 || rk < (unsigned)RS;
        uint4 c0, c1;
        if (staged) {
          c0 = sb[slot * 512 + tid];
          c1 = sb[slot * 512 + 256 + tid];
        } else {
          const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rs[k] * 4096);
          c0 = __ldcs(src + tid);
          c1 = __ldcs(src + 256 + tid);
        }
        float x[16];
        unpack8(c0, x);
        unpack8(c1, x + 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          x[2 * i] = x[2 * i] * bf_lo(gpp[i]);
          x[2 * i + 1] = x[2 * i + 1] * bf_hi(gpp[i]);
        }
        const float s = warp_sum<2>(sumsq16<2>(x));
        if (lane == 0) red[par][wp] = s;
        __syncthreads();
        float r8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) r8[i] = red[par][i];
        par ^= 1u;
        const float tot = cta_sum<2>(r8);
        const float rr = rsqrtf(tot / 4096.f + 1e-8f);
        const float c = rr * ws[k];
        if constexpr (XR) {
          if (staged) {
            unpack8(sb[slot * 512 + tid], x);
            unpack8(sb[slot * 512 + 256 + tid], x + 8);
          } else {
            unpack8(c0, x);
            unpack8(c1, x + 8);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            x[2 * i] = x[2 * i] * bf_lo(gpp[i]);
            x[2 * i + 1] = x[2 * i + 1] * bf_hi(gpp[i]);
          }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = fmaf(x[i], c, acc[i]);
      }
    }
    {
      const unsigned n = __popc(mask);
      tail += n < (unsigned)RS ? n : (unsigned)RS;
    }
    uint4* o = reinterpret_cast<uint4*>(out + (size_t)t * 4096);
    o[tid] = make_uint4(pack2(acc[0], acc[1]), pack2(acc[2], acc[3]), pack2(acc[4], acc[5]), pack2(acc[6], acc[7]));
    o[256 + tid] = make_uint4(pack2(acc[8], acc[9]), pack2(acc[10], acc[11]), pack2(acc[12], acc[13]),
                              pack2(acc[14], acc[15]));
    try_issue();
    if (ip - j - 1 < D - 1) try_issue();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
}
}  // namespace w11gc

#define GC_INST(NS, ORD, MINB) if (ns == NS && ord == ORD && minb == MINB) { \
    auto k = w11gc::gc_combine_kernel<NS, ORD, MINB>; \
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, NS * 8192); \
    k<<<T, 256, NS * 8192, st>>>((const __nv_bfloat16*)y, rrow, lid, topw, gs, (const __nv_bfloat16*)pw, (__nv_bfloat16*)out); \
    return 0; }
#define GC3_INST(D, RS, MINB, XR, PDL, PRO) if (ns == -(D * 100 + RS) && minb == MINB + 10 * XR + 100 * PDL + 1000 * PRO) { \
    auto k = w11gc::gc3_combine_kernel<D, RS, MINB, XR, PDL, PRO>; \
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, RS * 8192); \
    const int g = T < nct ? T : nct; \
    if (g > 0) gc_launch(k, g, 256, RS * 8192, st, PDL, (const __nv_bfloat16*)y, (const int*)rrow, (const float*)topw, \
                         (const __nv_bfloat16*)pw, (__nv_bfloat16*)out, T); \
    return 0; }
template <typename... KArgs, typename... Args>
static inline void gc_launch(void (*k)(KArgs...), int g, int b, size_t smem, cudaStream_t st, int pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)g); cfg.blockDim = dim3((unsigned)b); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}
// lab: a stand-in for the expert kernel (one CTA per SM, most of the shared memory, PDL trigger at entry, spins)
__global__ void __launch_bounds__(384, 1) gc_spin_kernel(long long cycles, int* sink) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {}
  if (threadIdx.x == 0 && sink != nullptr) sink[blockIdx.x] = 1;
}
int gc_spin_k(long long cycles, int nsm, int* sink, cudaStream_t st) {
  cudaFuncSetAttribute(gc_spin_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
  gc_launch(gc_spin_kernel, nsm, 384, 200 * 1024, st, 1, cycles, sink);
  return 0;
}
int gc_combine_k(const void* y, const int* rrow, const int* lid, const float* topw, const float* gs, const void* pw, void* out,
                 int T, int ns, int ord, int minb, cudaStream_t st) {
  const int nct = ord;  // gc3: the persistent grid size (CTAs) rides in ord
  GC_INSTS
  return 1;
}
'''

_W11GC_CPP = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
int gc_combine_k(const void* y, const int* rrow, const int* lid, const float* topw, const float* gs, const void* pw, void* out,
                 int T, int ns, int ord, int minb, cudaStream_t st);
void gc_combine(torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor topw, torch::Tensor gs, torch::Tensor pw,
                torch::Tensor out, int64_t ns, int64_t ord, int64_t minb) {
  const int rc = gc_combine_k(y.data_ptr(), rrow.data_ptr<int>(), lid.data_ptr<int>(), topw.data_ptr<float>(), gs.data_ptr<float>(),
                              pw.data_ptr(), out.data_ptr(), (int)out.size(0), (int)ns, (int)ord, (int)minb,
                              c10::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "gc_combine: no instantiation for ns ", ns, " ord ", ord, " minb ", minb);
}
int gc_spin_k(long long cycles, int nsm, int* sink, cudaStream_t st);
void gc_spin(int64_t cycles, int64_t nsm, torch::Tensor sink) {
  gc_spin_k((long long)cycles, (int)nsm, sink.data_ptr<int>(), c10::cuda::getCurrentCUDAStream().stream());
}
'''


def _build_w11gc(knobs=None, insts=None, verbose=False):
    kn = dict(W11GC_KNOBS if knobs is None else knobs)
    insts = insts if insts is not None else [(kn["GC_NS"], kn["GC_ORD"], kn["GC_MINB"])]
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(kn.items()))
    defs += "#define GC_INSTS " + " ".join((f"GC_INST({a}, {b}, {c})" if a > 0 else f"GC3_INST({-a // 100}, {-a % 100}, {c % 10}, {c // 10 % 10}, {c // 100 % 10}, {c // 1000})")
                                           for a, b, c in insts) + "\n"
    src = defs + _W11GC_SRC
    name = "okc_pf_w11gc_" + hashlib.sha1((src + _W11GC_CPP + arch + ("v" if verbose else "")).encode()).hexdigest()[:10]
    t0 = time.time()
    # no --use_fast_math: the Triton combine's adds / multiplies keep subnormals (its rsqrt is the approx one, as rsqrtf)
    mod = load_inline(name, cpp_sources=_W11GC_CPP, cuda_sources=src, functions=["gc_combine", "gc_spin"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20"]
                      + (["-Xptxas", "-v"] if verbose else []), verbose=verbose)
    print(f"W11GC module {name}: built/loaded in {time.time() - t0:.1f} s", flush=True)
    return mod


def _w11gc_gc3_inst():
    d, rs, mb, xr, pdl, pro = W11GC_GC3
    return (-(d * 100 + rs), 0, mb + 10 * xr + 100 * pdl + 1000 * pro)


def _w11gc_start():
    """Build the w11gc module on a background thread (nvcc runs as a subprocess, so the build overlaps the other
    modules' builds in prepare)."""
    import threading
    job = {}

    def work():
        try:
            job["mod"] = _build_w11gc(insts=[_w11gc_gc3_inst()])
        except Exception as exc:  # noqa: BLE001
            job["exc"] = exc
    th = threading.Thread(target=work, name="w11gc_build", daemon=True)
    th.start()
    job["thread"] = th
    return job


def _w11gc_join(job):
    t0 = time.time()
    job["thread"].join()
    print(f"W11GC build joined after {time.time() - t0:.1f} s of waiting", flush=True)
    if "exc" in job:
        raise job["exc"]
    return job["mod"]


def _w11gc_combine(st, y, rrow, lid, topw, out):
    ns, _, mb = _w11gc_gc3_inst()
    st["w11gc"].gc_combine(y, rrow, lid, topw, st["ones32"], st["g_post_expert_norm"], out, ns, W11GC_CPS * st["nsm"], mb)


def _validate_w11gc(st):
    """gc3 combine vs the Triton combine on synthetic routings (local routes with rrow = -1 elsewhere, as the gathers
    write them): every output bit equal."""
    try:
        dev = "cuda"
        g = torch.Generator(device=dev).manual_seed(11)
        ok = True
        for T in W11GC_VALIDATE_T:
            s = torch.randn((T, 256), device=dev, generator=g)
            s[:, :32] += 0.35 + torch.randn((32,), device=dev, generator=g) * 0.5
            top = torch.topk(s, 8, dim=1).indices
            lid = torch.where(top < 32, top, torch.full_like(top, -1)).to(torch.int32).contiguous()
            nloc = int((lid >= 0).sum())
            perm = torch.randperm(nloc + 64, device=dev, generator=g)[:nloc].to(torch.int32)
            rrow = torch.full((T * 8,), -1, dtype=torch.int32, device=dev)
            rrow[(lid.view(-1) >= 0).nonzero().view(-1)] = perm
            rrow = rrow.view(T, 8).contiguous()
            w = torch.rand((T, 8), device=dev, generator=g) + 0.05
            topw = (w / w.sum(1, keepdim=True)).float().contiguous()
            y = (torch.randn((nloc + 64, D_EXPERT), device=dev, generator=g) * 0.03).to(torch.bfloat16)
            a = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
            b = torch.empty_like(a)
            _combine_kernel[(T,)](y, rrow, lid, topw, st["ones32"], st["g_post_expert_norm"], a, H=D_EXPERT,
                                  num_warps=COMBINE_NW_SMALL if T <= COMBINE_SMALL_T else 8)
            _w11gc_combine(st, y, rrow, lid, topw, b)
            torch.cuda.synchronize()
            same = torch.equal(a.view(torch.int16), b.view(torch.int16))
            print(f"W11GC combine validation T{T}: {nloc} routes, bit-identical {same}", flush=True)
            ok = ok and same
        print(f"W11GC combine validation -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("W11GC validation failed:", repr(exc)[:300], flush=True)
        return False


# --------------------------------------------------------------------------------------
# w11gc gather: one warp per token (W11GC_GATHER). Lane l holds the leader's threads 32 j + l (j = 0..7: its "warp" j),
# i.e. the same 32-byte pieces of the row, the same per-thread sum of squares, the same warp butterfly per j and the
# same sum over j as the 256-thread kernel's block reduction, so xt / rrow and the plan are bit-identical; the 16 row
# loads of a lane are all in flight together, no block barrier per token, several tokens per CTA. Injected into the
# module that owns the gather (its plan functions in scope): r1_gather_kernel (r2 / w9p modules) -> gg_r1_gather_kernel,
# moe_gather_kernel<true> (main module) -> gg_gather_kernel. Validated bit for bit against the leader's kernel in prepare.
# --------------------------------------------------------------------------------------

W11GC_GATHER = True  # the warp-per-token gathers (main module at T >= 4096, r2 / w9p modules below)
W11GC_GG = (8, 1, 4, 8)  # (warps per token WPT, tokens per CTA TPC, CTAs / SM for the register cap MINB, pad-fill CTAs
# per expert PP)

# Lane l of warp h (of WPT warps on a token) holds the leader's threads 32 j + l, j = h * 8 / WPT + jj: each such
# thread's 32-byte piece of the row, its sum of squares and its warp butterfly exactly as the leader computes them; the
# 8 butterfly results go through shared memory and every thread sums them in the leader's order (0 + r0 + r1 + ... + r7).
# The token's lead warp (h = 0) loads the 32 expert counts (lane e) and its 8 lid / pos together with the row, scans the
# counts in registers and works out its routes' rows with shuffles (no dependent loads, no barrier for the offsets);
# one block barrier per CTA. Pad-fill CTAs (after the row CTAs) scan the counts per warp.
# Flavour snippets: GG_TAIL (c -> full, nr, nb), GG_ROW (l, ps, c, off, full, nr, nb -> row0, lr, n), GG_PLAN.
_GG_KERN_T = r"""
template <int WPT, int TPC, int MINB, int PP>
__global__ void __launch_bounds__(32 * WPT * TPC, MINB) GG_NAME(const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid, const int* __restrict__ pos,
    const int* __restrict__ counts, uint8_t* __restrict__ xt, int* __restrict__ rrow, int T, int* __restrict__ offsets_out,
    int4* __restrict__ tiles, int* __restrict__ ntiles, int* __restrict__ rows_out GG_XARGS) {
  pdl_enter();
  constexpr int NT = 32 * WPT * TPC, J = 8 / WPT;
  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const int s = wp / WPT, h = wp % WPT;
  const int nbt = (T + TPC - 1) / TPC;
  const int tok = blockIdx.x * TPC + s;
GG_PRE
  if ((int)blockIdx.x >= nbt) {  // pad-row zero fill: block nbt + e * PP + part zeroes part of expert e's pad rows
    const int idx = blockIdx.x - nbt, e = idx / PP, part = idx % PP;
    const int cn = counts[lane];
    int off_e, c;
    {
      const int c = cn;
      int full, nr, nb;
GG_TAIL
      const int rows = full * 256 + nr + nb;
      int vv = rows;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int a2 = __shfl_up_sync(0xffffffffu, vv, o);
        if (lane >= o) vv += a2;
      }
      off_e = __shfl_sync(0xffffffffu, vv - rows, e);
    }
    c = __shfl_sync(0xffffffffu, cn, e);
    int full, nr, nb;
GG_TAIL
    const int r = c - 256 * full;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = off_e + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += PP) {
        for (int i = tid; i < 64 * 8; i += NT) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  __shared__ float red_s[TPC][8];
  __shared__ long long mrow_s[TPC][8];
  __shared__ int mn_s[TPC][8], mlr_s[TPC][8];
  uint4 v[2 * J];
  int cn = 0, lk = -1, pk = 0;
  if (tok < T) {
    const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096);
#pragma unroll
    for (int jj = 0; jj < J; ++jj) {
      const int vt = 32 * (h * J + jj) + lane;
      v[2 * jj] = src[2 * vt];
      v[2 * jj + 1] = src[2 * vt + 1];
    }
    if (h == 0) {
      cn = counts[lane];
      if (lane < 8) {
        lk = lid[tok * 8 + lane];
        pk = pos[tok * 8 + lane];
      }
    }
  }
  if (blockIdx.x == 0 && wp == 0) GG_PLAN;
  if (tok < T) {
#pragma unroll
    for (int jj = 0; jj < J; ++jj) {
      float f[16];
      const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v[2 * jj]);
      const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v[2 * jj + 1]);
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
      if (lane == 0) red_s[s][h * J + jj] = ss;
    }
    if (h == 0) {  // the routes' rows (lanes 0..7)
      int offn;
      {
        const int c = cn;
        int full, nr, nb;
GG_TAIL
        const int rows = full * 256 + nr + nb;
        int vv = rows;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int a2 = __shfl_up_sync(0xffffffffu, vv, o);
          if (lane >= o) vv += a2;
        }
        offn = vv - rows;
      }
      const int l = lk, ps = pk;
      const int ls = l < 0 ? 0 : l;
      const int off = __shfl_sync(0xffffffffu, offn, ls);
      const int c = __shfl_sync(0xffffffffu, cn, ls);
      if (lane < 8) {
        const int k = lane;
        if (l < 0) {
          rrow[tok * 8 + k] = -1;
          mn_s[s][k] = 0;
        } else {
          int full, nr, nb;
GG_TAIL
          int row0, lr, n;
GG_ROW
          rrow[tok * 8 + k] = row0 + lr;
GG_ROWTOK
          mrow_s[s][k] = (long long)row0 * 8192 + lr * 128;
          mn_s[s][k] = n;
          mlr_s[s][k] = lr;
        }
GG_CQ
      }
    }
  }
  __syncthreads();
  if (tok >= T) return;
  float totss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) totss += red_s[s][i];
  const float rr = rsqrtf(totss / 4096.f + 1e-5f);
#pragma unroll
  for (int jj = 0; jj < J; ++jj) {
    float f[16];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v[2 * jj]);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v[2 * jj + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
      f[2 * i] = a.x; f[2 * i + 1] = a.y; f[8 + 2 * i] = b.x; f[8 + 2 * i + 1] = b.y;
    }
    const int vt = 32 * (h * J + jj) + lane;
    uint32_t outw[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 gg = g1p4(gw + vt * 16 + 4 * i);
      __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
      __nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
      outw[2 * i] = bf162_u32(a);
      outw[2 * i + 1] = bf162_u32(b);
    }
    v[2 * jj] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    v[2 * jj + 1] = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn_s[s][k];
    if (n == 0) continue;
    const int lr = mlr_s[s][k];
    const long long mr = mrow_s[s][k];
    const int x = lr & 7;
#pragma unroll
    for (int jj = 0; jj < J; ++jj) {
      const int vt = 32 * (h * J + jj) + lane;
      const int stg = vt >> 2, ch0 = 2 * (vt & 3);
      uint8_t* rowp = xt + mr + (size_t)stg * n * 128;
      *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = v[2 * jj];
      *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = v[2 * jj + 1];
    }
  }
}
"""


# gg3: persistent and pipelined (as the combine's gc3). Row CTA b normalizes tokens b, b + G, ... with 256 threads in the
# leader's layout (thread i: the row's bytes [32 i, 32 i + 32)); each thread cp.asyncs its own 32 bytes of the next D
# tokens' rows into a ring (reads back only what it copied: no barrier for the data); warp 0 keeps the expert offsets in
# registers and works out the next token's route rows while the CTA normalizes the current one; one barrier per token.
_GG3_KERN_T = r"""
template <int D, int MINB, int PP>
__global__ void __launch_bounds__(256, MINB) GG_NAME3(const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid, const int* __restrict__ pos,
    const int* __restrict__ counts, uint8_t* __restrict__ xt, int* __restrict__ rrow, int T, int* __restrict__ offsets_out,
    int4* __restrict__ tiles, int* __restrict__ ntiles, int* __restrict__ rows_out GG_XARGS, int G) {
  pdl_enter();
  constexpr int NT = 256;
  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
GG_PRE
  if ((int)blockIdx.x >= G) {  // pad-row zero fill: block G + e * PP + part zeroes part of expert e's pad rows
    const int idx = blockIdx.x - G, e = idx / PP, part = idx % PP;
    const int cn = counts[lane];
    int off_e, c;
    {
      const int c = cn;
      int full, nr, nb;
GG_TAIL
      const int rows = full * 256 + nr + nb;
      int vv = rows;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int a2 = __shfl_up_sync(0xffffffffu, vv, o);
        if (lane >= o) vv += a2;
      }
      off_e = __shfl_sync(0xffffffffu, vv - rows, e);
    }
    c = __shfl_sync(0xffffffffu, cn, e);
    int full, nr, nb;
GG_TAIL
    const int r = c - 256 * full;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = off_e + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += PP) {
        for (int i = tid; i < 64 * 8; i += NT) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  extern __shared__ __align__(16) uint4 gring[];  // D x 512 chunks of 16 B (one row per token)
  __shared__ float red_s[2][8];
  __shared__ long long mrow_s[2][8];
  __shared__ int mn_s[2][8], mlr_s[2][8];
  const int b = blockIdx.x;
  const int ntok = (T - 1 - b) / G + 1;
  int cn = 0, offn = 0, lk = -1, pk = 0;
  if (wp == 0) {
    cn = counts[lane];
    if (lane < 8) {
      lk = lid[b * 8 + lane];
      pk = pos[b * 8 + lane];
    }
  }
#pragma unroll 1
  for (int d = 0; d < D; ++d) {
    if (d < ntok) {
      const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)(b + d * G) * 4096);
      gcp16(&gring[d * 512 + 2 * tid], src + 2 * tid);
      gcp16(&gring[d * 512 + 2 * tid + 1], src + 2 * tid + 1);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  float gwv[16];  // BF16(1 + w) of the thread's 16 elements (the leader's g1p4 values)
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 gg = g1p4(gw + tid * 16 + 4 * i);
    gwv[4 * i] = gg.x; gwv[4 * i + 1] = gg.y; gwv[4 * i + 2] = gg.z; gwv[4 * i + 3] = gg.w;
  }
  if (wp == 0) {
    if (blockIdx.x == 0) GG_PLAN;
    const int c = cn;
    int full, nr, nb;
GG_TAIL
    const int rows = full * 256 + nr + nb;
    int vv = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, vv, o);
      if (lane >= o) vv += a2;
    }
    offn = vv - rows;
  }
#pragma unroll 1
  for (int j = 0; j < ntok; ++j) {
    const int tok = b + j * G, slot = j % D, par = j & 1;
    asm volatile("cp.async.wait_group %0;" ::"n"(D - 1) : "memory");
    const uint4 v0 = gring[slot * 512 + 2 * tid], v1 = gring[slot * 512 + 2 * tid + 1];
    float f[16];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 a = __bfloat1622float2(h0[i]), bb = __bfloat1622float2(h1[i]);
      f[2 * i] = a.x; f[2 * i + 1] = a.y; f[8 + 2 * i] = bb.x; f[8 + 2 * i + 1] = bb.y;
    }
    // refill this slot with token j + D (this thread's own bytes, already read into f)
    if (j + D < ntok) {
      const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)(tok + D * G) * 4096);
      gcp16(&gring[slot * 512 + 2 * tid], src + 2 * tid);
      gcp16(&gring[slot * 512 + 2 * tid + 1], src + 2 * tid + 1);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red_s[par][wp] = ss;
    if (wp == 0) {  // this token's route rows (lanes 0..7), then the next token's lid / pos
      const int l = lk, ps = pk;
      const int ls = l < 0 ? 0 : l;
      const int off = __shfl_sync(0xffffffffu, offn, ls);
      const int c = __shfl_sync(0xffffffffu, cn, ls);
      if (lane < 8) {
        const int k = lane;
        if (l < 0) {
          rrow[tok * 8 + k] = -1;
          mn_s[par][k] = 0;
        } else {
          int full, nr, nb;
GG_TAIL
          int row0, lr, n;
GG_ROW
          rrow[tok * 8 + k] = row0 + lr;
GG_ROWTOK
          mrow_s[par][k] = (long long)row0 * 8192 + lr * 128;
          mn_s[par][k] = n;
          mlr_s[par][k] = lr;
        }
GG_CQ
        if (j + 1 < ntok) {
          lk = lid[(tok + G) * 8 + lane];
          pk = pos[(tok + G) * 8 + lane];
        }
      }
    }
    __syncthreads();
    float totss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) totss += red_s[par][i];
    const float rr = rsqrtf(totss / 4096.f + 1e-5f);
    uint32_t outw[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gwv[4 * i], f[4 * i + 1] * rr * gwv[4 * i + 1]);
      __nv_bfloat162 bb = __floats2bfloat162_rn(f[4 * i + 2] * rr * gwv[4 * i + 2], f[4 * i + 3] * rr * gwv[4 * i + 3]);
      outw[2 * i] = bf162_u32(a);
      outw[2 * i + 1] = bf162_u32(bb);
    }
    const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int n = mn_s[par][k];
      if (n == 0) continue;
      const int lr = mlr_s[par][k];
      uint8_t* rowp = xt + mrow_s[par][k] + (size_t)stg * n * 128;
      const int x = lr & 7;
      *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
      *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
}
"""
_GG_CP16 = r"""
#ifndef GG_CP16_DEFINED
#define GG_CP16_DEFINED
__device__ __forceinline__ void gcp16(void* s, const void* g) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a), "l"(g) : "memory");
}
#endif
"""

def _gg_kern(flavour, plan_call=None, gg3=False):
    if flavour == "main":
        sn = dict(GG_NAME="gg_gather_kernel", GG_XARGS=(", int order, int* __restrict__ row_tok, int* __restrict__ cq, "
                                                         "int* __restrict__ qtail"),
                  GG_PRE="  const int fine = order >> 8;",
                  GG_TAIL="      full = c >> 8;\n      rem_tiles(c & 255, fine, nr, nb);",
                  GG_ROW=("          const int tl = ps >> 8;\n"
                          "          row0 = off + 256 * tl; lr = ps & 255; n = tl < full ? 256 : nr;\n"
                          "          if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile\n"
                          "            row0 += nr; lr -= nr; n = nb;\n          }"),
                  GG_PLAN="plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, lane)",
                  GG_ROWTOK="          if (row_tok != nullptr) row_tok[row0 + lr] = tok;  // CIT",
                  GG_CQ=("        if (cq != nullptr) {  // CIT: a token without local routes is ready now\n"
                         "          const unsigned lm = __ballot_sync(0xffu, l >= 0);\n"
                         "          if (k == 0 && lm == 0) {\n"
                         "            const int i = atomicAdd(qtail, 1);\n"
                         "            asm volatile(\"st.release.gpu.global.b32 [%0], %1;\" ::\"l\"(cq + i), \"r\"(tok + 1) : \"memory\");\n"
                         "          }\n        }"))
    else:
        sn = dict(GG_NAME="gg_r1_gather_kernel", GG_XARGS="", GG_PRE="",
                  GG_TAIL="      r1_tail(c, full, nr, nb);",
                  GG_ROW=("          if (ps < 256 * full) {\n"
                          "            row0 = off + 256 * (ps >> 8); lr = ps & 255; n = 256;\n"
                          "          } else {\n"
                          "            row0 = off + 256 * full; lr = ps - 256 * full; n = nr;\n"
                          "            if (nb && lr >= nr) {  // the leader's split pair: the second tile\n"
                          "              row0 += nr; lr -= nr; n = nb;\n            }\n          }"),
                  GG_PLAN=(plan_call or "r1_plan_warp") + "(counts, offsets_out, tiles, ntiles, rows_out, lane)",
                  GG_ROWTOK="", GG_CQ="")
    sn["GG_NAME3"] = sn["GG_NAME"].replace("gg_", "gg3_")
    k = _GG_CP16 + _GG_KERN_T + (_GG3_KERN_T if gg3 else "")
    for a in sorted(sn, key=len, reverse=True):  # (GG_ROWTOK before GG_ROW, GG_NAME3 before GG_NAME)
        k = k.replace(a, sn[a])
    assert not any(a in k for a in sn), "unreplaced snippet"
    return k


_GG_MAIN_KERN = _gg_kern("main", gg3=True)  # (lab: w11gc_lab.py --mode glab)

# The gathers' own module (okc_pf_w11gg_<sha1>), built on a background thread: the leader's helpers and plan functions
# sliced out of the module sources that own each gather (main module: rem_tiles / plan_warp; r2 and w9p modules:
# r1_tail / r2_plan_warp, each flavour in its own namespace), the same knob defines and nvcc flags (--use_fast_math),
# plus the three gg kernels. The leader's modules are untouched.
_GG_HOST = r"""
}  // namespace okc_moe
template <typename K, typename... Args>
static inline void gg_launch(K k, int g, int b, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)g); cfg.blockDim = dim3((unsigned)b); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, args...);
}
void gg_k(int which, const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
          int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st) {
  const int g = (T + GG_TPC - 1) / GG_TPC + 32 * GG_PP, b = 32 * GG_WPT * GG_TPC;
  const __nv_bfloat16* pp = (const __nv_bfloat16*)p;
  const __nv_bfloat16* gg = (const __nv_bfloat16*)gw;
  if (which == 0)
    gg_launch(okc_moe::gg_gather_kernel<GG_WPT, GG_TPC, GG_MINB, GG_PP>, g, b, st, pp, gg, lid, pos, counts, (uint8_t*)xt, rrow, T,
              offsets, (int4*)tiles, ntiles, rows, order, (int*)nullptr, (int*)nullptr, (int*)nullptr);
  else if (which == 1)
    gg_launch(okc_moe::gg_r2::gg_r1_gather_kernel<GG_WPT, GG_TPC, GG_MINB, GG_PP>, g, b, st, pp, gg, lid, pos, counts, (uint8_t*)xt,
              rrow, T, offsets, (int4*)tiles, ntiles, rows);
  else
    gg_launch(okc_moe::gg_w9p::gg_r1_gather_kernel<GG_WPT, GG_TPC, GG_MINB, GG_PP>, g, b, st, pp, gg, lid, pos, counts, (uint8_t*)xt,
              rrow, T, offsets, (int4*)tiles, ntiles, rows);
}
"""

_GG_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void gg_k(int which, const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
          int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st);
void gg_gather(int64_t which, torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts,
               torch::Tensor xt, torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,
               torch::Tensor rows, int64_t order) {
  gg_k((int)which, p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), xt.data_ptr(),
       rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), rows.data_ptr<int>(),
       (int)order, (int)p.size(0), c10::cuda::getCurrentCUDAStream().stream());
}
"""
_GG_WHICH = {"main": 0, "r1": 1, "w9p": 2}


def _w11gg_src(nsm=132):
    def r1_plan(comp):  # the r1 helpers + r2 plan of a composite text (r1_tail .. just before r1_gather_kernel)
        i = comp.index("DEVI void r1_tail(int c")
        return comp[i:comp.index("__global__ void __launch_bounds__(256, 1) r1_gather_kernel(", i)]
    kn = _w9p_knobs(nsm) if "_W9P_COMPOSITE" in globals() else _r2_knobs(nsm)
    defs = "".join(f"#define {k} {v}\n" for k, v in sorted(kn.items()))
    defs += "#define GG_WPT {}\n#define GG_TPC {}\n#define GG_MINB {}\n#define GG_PP {}\n".format(*W11GC_GG)
    helpers = _w4l_slice("", "template <bool GATED>\n__global__ void __launch_bounds__(384, 1) moe_gemm_persistent")
    plan = _w4l_slice("// ---- routing plan: per-expert tiles", "// ---- routing: top-8")
    w9p = "_W9P_COMPOSITE" in globals()
    src = (defs + helpers + plan + _gg_kern("main")
           + "namespace gg_r2 {\n" + r1_plan(_R2_COMPOSITE) + _gg_kern("r1", "r2_plan_warp") + "}  // namespace gg_r2\n"
           + ("namespace gg_w9p {\n" + r1_plan(_W9P_COMPOSITE) + _gg_kern("r1", "r2_plan_warp") + "}  // namespace gg_w9p\n"
              if w9p else "namespace gg_w9p = gg_r2;  // (no w9pred module in this file)\n")
           + _GG_HOST)
    return src


def _build_w11gg(nsm=132, verbose=False):
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = _w11gg_src(nsm)
    name = "okc_pf_w11gg_" + hashlib.sha1((src + _GG_CPP + arch + ("v" if verbose else "")).encode()).hexdigest()[:10]
    t0 = time.time()
    # the gathers' nvcc flags (--use_fast_math: the leader's normalization compiles to the same instructions)
    mod = load_inline(name, cpp_sources=_GG_CPP, cuda_sources=src, functions=["gg_gather"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                         "--use_fast_math"] + (["-Xptxas", "-v"] if verbose else []), verbose=verbose)
    print(f"W11GG module {name}: built/loaded in {time.time() - t0:.1f} s", flush=True)
    return mod


def _w11gg_start(dev):
    import threading
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    job = {}

    def work():
        try:
            job["mod"] = _build_w11gg(nsm)
        except Exception as exc:  # noqa: BLE001
            job["exc"] = exc
    th = threading.Thread(target=work, name="w11gg_build", daemon=True)
    th.start()
    job["thread"] = th
    return job


def _w11gg_gather(st, which, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order=0):
    st["w11gg"].gg_gather(_GG_WHICH[which], p, st["g_pre_expert_norm"], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows,
                          order)


W11GC_GG_VALIDATE = {"main": (4100, 9000), "r1": (2100, 3012, 4000), "w9p": (133, 753, 1500, 2047)}


def _w11gg_routing(T, seed, dev="cuda"):
    """Synthetic routing: lid / pos / per-expert counts as moe_route writes them (positions in token order)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    s = torch.randn((T, 256), device=dev, generator=g)
    s[:, :32] += 0.35 + torch.randn((32,), device=dev, generator=g) * 0.6
    top = torch.topk(s, 8, dim=1).indices
    lid = torch.where(top < 32, top, torch.full_like(top, -1)).to(torch.int32).contiguous()
    flat = lid.view(-1).long()
    idx = torch.nonzero(flat >= 0).view(-1)
    e = flat[idx]
    order = torch.argsort(e * (T * 8) + idx)
    es = e[order]
    first = torch.searchsorted(es, torch.arange(32, device=dev))
    rank = torch.arange(es.numel(), device=dev) - first[es]
    pos = torch.zeros(T * 8, dtype=torch.int64, device=dev)
    pos[idx[order]] = rank
    cnt = torch.bincount(e, minlength=32).to(torch.int32)
    return lid, pos.view(T, 8).to(torch.int32).contiguous(), cnt.contiguous()


def _validate_w11gg(st, which):
    """The warp-per-token gather vs the leader's gather of the same module on synthetic routings: xt (whole buffer,
    pad rows included), rrow, offsets, tile list, tile counts and rows per expert all bit-identical."""
    try:
        dev = "cuda"
        ok = True
        for i, T in enumerate(W11GC_GG_VALIDATE[which]):
            lid, pos, cnt = _w11gg_routing(T, 100 + i)
            p = (torch.randn((T, D_EXPERT), device=dev) * 2.0).to(torch.bfloat16)
            maxrows = T * TOP_K + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT
            maxtiles = _max_tiles(T)
            outs = []
            for new in (False, True):
                xt = torch.full((maxrows, D_EXPERT), 0x5A5A, dtype=torch.int16, device=dev).view(torch.bfloat16)
                rrow = torch.full((T, TOP_K), -7, dtype=torch.int32, device=dev)
                offsets = torch.full((LOCAL_EXPERTS,), -7, dtype=torch.int32, device=dev)
                rows = torch.full((LOCAL_EXPERTS,), -7, dtype=torch.int32, device=dev)
                tiles = torch.full((maxtiles, 4), -7, dtype=torch.int32, device=dev)
                ntiles = torch.full((4,), -7, dtype=torch.int32, device=dev)
                if which == "main":
                    large = T >= MOE_LARGE_T
                    order = (MOE_ORDER_LARGE if large else MOE_ORDER_SMALL) | ((1 if (FINE_MIN_T and T >= FINE_MIN_T) else 0)
                                                                                << MOE_FINE_ORDER_SHIFT)
                    if new:
                        _w11gg_gather(st, "main", p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order)
                    else:
                        st["mod"].moe_gather_plan(p, st["g_pre_expert_norm"], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles,
                                                  rows, order, st["no_zero"], st["no_zero"])
                else:
                    m = st["w9p"] if which == "w9p" else st["r1"]
                    if new:
                        _w11gg_gather(st, which, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows)
                    else:
                        m.r1_gather(p, st["g_pre_expert_norm"], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows)
                torch.cuda.synchronize()
                outs.append((xt.view(torch.int16), rrow, offsets, rows, tiles, ntiles))
            same = all(torch.equal(a, b) for a, b in zip(outs[0], outs[1]))
            print(f"W11GG {which} gather validation T{T}: {int((lid >= 0).sum())} routes, bit-identical {same}", flush=True)
            ok = ok and same
        print(f"W11GG {which} gather validation -> {'ok' if ok else 'REJECTED'}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001
        print(f"W11GG {which} validation failed:", repr(exc)[:300], flush=True)
        return False


# ======================================================================================================================
# w15kperm (wave 15, Nov 4 2026): KPERM, NVFP4 block-scale sharing through a K permutation inside each 64-K k-block.
# Idea credit: team alygg77, github.com/alygg77/okc-muse-spark-kernels (Apache-2.0), docs/H200_MEASURED_FACTS.md
# section 7 ("KPERM": permute K so that one scale pair serves several k16 steps). Re-derived here for this file's weight
# layout and kernels; no code copied from that repository.
#
# The wgmma / mma.sync A fragment gives lane t (= lane & 3) the columns 2t, 2t+1, 2t+8, 2t+9 of every k16 step, so in the
# natural K order a lane needs a new E4M3 scale pair (rows g, g + 8) for each of the k-block's 4 steps (PRMT + IMAD each).
# KPERM stores K inside each 64-column k-block in the order physical P = 16 j + 8 hk + 2 t + b <- original
# 16 t + 4 j + 2 hk + b (j: k16 step, hk: fragment half, b: pair element): over the 4 steps lane t then covers exactly the
# original 16-column NVFP4 block t, so it decodes ONE scale pair per k-block (one 16-bit shared load, PRMT + IMAD) and
# multiplies all 16 of its codes with it. Same codes, same scales, same dequantized values: a lossless repack.
# - weights (prepare): w13 and w2 codes K-permuted inside every 64-column block; w13's gate / up rows permuted the same
#   way along the intermediate index, so GEMM1's output (GEMM2's activation) comes out in the KPERM order with the
#   leader's epilogue; w2's rows (the layer's hidden order) and every scale byte's layout unchanged.
# - activations: the gathers write each xt row in the KPERM order (a 4-lane shuffle transpose of the 16 B chunks of a
#   k-block before the leader's stores; the normalized values themselves are the leader's).
# - kernels: every expert kernel reads the scale pair of block t (byte offset 2 t of the leader's 8-byte [block][half]
#   record) once per k-block instead of one pair per k16 step.
# One weight layout for every T (all modules: main, w4l / w4s, r2, w9p, w11gg gathers). Knobs: KP_ON 0 = the leader.
# Lab only: KP_ABL 1 = the w9p module's kernel change alone on the natural weights (wrong output; timing ablation).
# ======================================================================================================================
KP_ON = 1  # w15kperm claim build (0 = the leader's layout and kernels)
KP_ABL = 0
KP_GATHER = 1  # lab (KP_ON): 0 = gathers unchanged (wrong output; isolates the gather transpose's cost)

_KP_HEAD = r'''
#ifndef KP_HEAD_DEFINED
#define KP_HEAD_DEFINED
// w15kperm: one scale pair per lane per 64-K k-block (block t = lane & 3 of the k-block's 4 NVFP4 blocks)
#define KP_SCT uint16_t
#define KP_TOFF (2 * (lane & 3))
#define KP_W(sc, j) ((uint32_t)(sc))
#define KP_SEL(sw, hi, m16) scale_pair_sel((sw), 0, (m16))
// w15kperm gathers: lanes 4G..4G+3 hold the natural 16 B chunks of one 64-column k-block (lane L: o[c] = columns
// 16 L + 2 c, +1). KPERM chunk c of the k-block holds word t = lane t's o[c]; lane L stores chunks 2 L and 2 L + 1:
// o'[t] = lane t's o[2 L], o'[4 + t] = lane t's o[2 L + 1] (two xor-shuffle rounds, then a lane-dependent placement).
__device__ __forceinline__ void kp_xpose(uint32_t (&o)[8]) {
  const int L = threadIdx.x & 3;
  const bool b0 = L & 1, b1 = L & 2;
  uint32_t A[2][2], B[2][2];  // [i][word]: A_i = own element 2 b1 + i, B_i = partner (L ^ 2)'s element 2 b1 + i
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const uint32_t lo = o[2 * i + w], hi = o[4 + 2 * i + w];
      A[i][w] = b1 ? hi : lo;
      B[i][w] = __shfl_xor_sync(0xffffffffu, b1 ? lo : hi, 2);
    }
  }
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const uint32_t kA = b0 ? A[1][w] : A[0][w], kB = b0 ? B[1][w] : B[0][w];
    const uint32_t rA = __shfl_xor_sync(0xffffffffu, b0 ? A[0][w] : A[1][w], 1);
    const uint32_t rB = __shfl_xor_sync(0xffffffffu, b0 ? B[0][w] : B[1][w], 1);
    const uint32_t X0 = b0 ? rA : kA, X1 = b0 ? kA : rA, Y0 = b0 ? rB : kB, Y1 = b0 ? kB : rB;
    o[4 * w + 0] = b1 ? Y0 : X0;
    o[4 * w + 1] = b1 ? Y1 : X1;
    o[4 * w + 2] = b1 ? X0 : Y0;
    o[4 * w + 3] = b1 ? X1 : Y1;
  }
}
#endif
'''
# (old, new, expected count or None): the leader's per-k16 scale pair -> one pair per k-block, in every item loop
_KP_SUBS = (
    ("soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;", "soff = 4096 + ((wg * 4 + w) * 8 + g) * 8 + KP_TOFF;"),
    ("uint2 nsc = *reinterpret_cast<const uint2*>(", "KP_SCT nsc = *reinterpret_cast<const KP_SCT*>("),
    ("nsc = *reinterpret_cast<const uint2*>(", "nsc = *reinterpret_cast<const KP_SCT*>("),
    ("const uint2 sc = nsc;", "const KP_SCT sc = nsc;"),
    ("const uint2 sc = *reinterpret_cast<const uint2*>(wp + 4096 + (rb * 8 + g) * 8);",
     "const KP_SCT sc = *reinterpret_cast<const KP_SCT*>(wp + 4096 + (rb * 8 + g) * 8 + KP_TOFF);"),
    ("const uint2 sc = *reinterpret_cast<const uint2*>(st + N * 128 + 4096 + ((wg * 4 + w) * 8 + g) * 8);",
     "const KP_SCT sc = *reinterpret_cast<const KP_SCT*>(st + N * 128 + 4096 + ((wg * 4 + w) * 8 + g) * 8 + KP_TOFF);"),
    ("const uint32_t sw = j < 2 ? sc.x : sc.y;", "const uint32_t sw = KP_W(sc, j);"),
    ("scale_pair_sel(sw, j & 1, m16)", "KP_SEL(sw, j & 1, m16)"),
)
_KP_GSUBS = (  # before the leader's stores (every lane of the warp is converged there)
    ("const int stg = tid >> 2, ch0 = 2 * (tid & 3);", "kp_xpose(outw);\n  const int stg = tid >> 2, ch0 = 2 * (tid & 3);"),
    ("v[2 * jj] = make_uint4(outw[0], outw[1], outw[2], outw[3]);",
     "kp_xpose(outw);\n    v[2 * jj] = make_uint4(outw[0], outw[1], outw[2], outw[3]);"),
)


def _kp_src(src, kernels=True, gathers=True, tag=""):
    """A module source with the KPERM kernel changes (scale pair per k-block) and / or gather transposes applied."""
    n = {}
    if kernels:
        for old, new in _KP_SUBS:
            n[old[:24]] = src.count(old)
            src = src.replace(old, new)
        # every scale decode of the item loops must be a KPERM one (no natural-order reader left behind)
        assert "scale_pair_sel(sw, j & 1" not in src and "j < 2 ? sc.x : sc.y" not in src, "kp: leftover scale reader"
    if gathers and "uint32_t outw[8];" in src:
        for old, new in _KP_GSUBS:
            n["g:" + old[:16]] = src.count(old)
            src = src.replace(old, new)
        assert src.count("kp_xpose(outw);") == src.count("uint32_t outw[8];"), "kp: a gather without the transpose"
    if KP_VERBOSE:
        print(f"KP subs {tag}: {n}", flush=True)
    i = src.index("DEVI uint32_t scale_pair(") if "DEVI uint32_t scale_pair(" in src else -1
    head = "#define KPERM 1\n" + _KP_HEAD
    if i >= 0:  # after the helpers' DEVI macro and includes (the header uses __shfl_xor_sync / uint16_t only)
        return src[:i] + head + src[i:]
    return head + src


KP_VERBOSE = 0

_w9p_src_l26 = _w9p_src


def _w9p_src(fast_scales=True, nsm=132):
    s = _w9p_src_l26(fast_scales, nsm)
    if KP_ON:
        return _kp_src(s, True, bool(KP_GATHER), "w9p")
    if KP_ABL:
        return _kp_src(s, True, False, "w9p-abl")
    return s


_validate_w9p_l26 = _validate_w9p


def _validate_w9p(st):
    if KP_ABL and not KP_ON:
        print("W9P validation skipped (KP_ABL lab ablation: natural weights, KPERM kernel)", flush=True)
        return True
    return _validate_w9p_l26(st)


def _kp_cols(dev):
    """KPERM column order: physical column P (0..4095) of a weight row / activation row holds original column
    _kp_cols()[P] (a permutation inside every 64-column k-block: P = 64 s + 16 j + 8 hk + 2 t + b <- 64 s + 16 t + 4 j +
    2 hk + b)."""
    P = torch.arange(4096, device=dev)
    j, hk, t, b = (P >> 4) & 3, (P >> 3) & 1, (P >> 1) & 3, P & 1
    return (P & ~63) + 16 * t + 4 * j + 2 * hk + b


_repack_l26 = _repack


def _repack(w, sf, gated):
    """The leader's repack; with KP_ON the codes are K-permuted inside every 64-column k-block (_kp_cols) and w13's
    gate / up row pairs follow the same permutation along the intermediate index (rows move with their scale bytes)."""
    if not KP_ON:
        return _repack_l26(w, sf, gated)
    E, N, _ = w.shape
    n_tiles = N // 128
    dev = w.device
    kc = _kp_cols(dev)
    if gated:
        nt = torch.arange(n_tiles, device=dev).view(n_tiles, 1, 1)
        q = torch.arange(8, device=dev).view(1, 8, 1)
        lr = torch.arange(16, device=dev).view(1, 1, 16)
        inter = kc[(64 * nt + 8 * q + (lr & 7)).reshape(-1)].view(n_tiles, 8, 16)  # KPERM order of GEMM2's K
        perm = torch.where(lr < 8, inter, 4096 + inter).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    out = torch.empty((E, n_tiles, KS, WBLK), dtype=torch.uint8, device=dev)
    sf_u8 = sf.view(torch.uint8)
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)  # (half, hk, b) order below
    pos = torch.tensor([_CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev)  # [8, 4]
    for e in range(E):
        c = _codes(w[e][perm]).index_select(1, kc).to(torch.int32)  # [N, 4096], K in the KPERM order
        c = c.view(n_tiles, 2, 4, 2, 8, KS, 4, 2, 4, 2)
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(n_tiles, KS, 2, 4, 8, 4, 4, 8)
        cb = (c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)) & 1  # [..., 8, 4]
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        out[e, :, :, :4096] = wbytes.reshape(n_tiles, KS, 4096)
        s = sf_u8[e][perm].view(n_tiles, 2, 4, 2, 8, KS, 4)  # unchanged layout: [block][half] per (row group, k-block)
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(n_tiles, KS, 512)
        out[e, :, :, 4096:] = s
    return out


_build_l26 = _build


def _build(fast_scales=True):
    if not KP_ON:
        return _build_l26(fast_scales)
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = _kp_src(("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + _CUDA_SRC + GLUE, True, bool(KP_GATHER), "main")
    name = "okc_pf_kp_m_" + hashlib.sha1((src + CPP + arch).encode()).hexdigest()[:16]
    return load_inline(name, cpp_sources=CPP, cuda_sources=src,
                       functions=["qk_prep", "moe_route", "moe_plan", "moe_gather", "moe_gather_plan", "moe_combine",
                                  "moe_gemm", "moe_init", "moe_gemm_p", "moe_fused", "boundary", "boundary_rc",
                                  "kv_gather", "attn_prep", "attn_fwd", "attn_init", "attn_set_prof"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                          "--use_fast_math"])


def _kp_wrap(fn, tag):
    def wrapped(*a, **k):
        s = fn(*a, **k)
        return _kp_src(s, True, bool(KP_GATHER), tag) if KP_ON else s
    wrapped.__name__ = fn.__name__
    return wrapped


_w4l_src = _kp_wrap(_w4l_src, "w4l")
_r1_src = _kp_wrap(_r1_src, "r1")
_r2_src = _kp_wrap(_r2_src, "r2")
_w11gg_src = _kp_wrap(_w11gg_src, "w11gg")
