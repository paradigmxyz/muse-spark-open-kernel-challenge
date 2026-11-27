# claude-preftab-h COCC2F (11-05, mk_cocc.py -> mk_cocc2.py -> mk_cocc2f.py): C3FCF + combine_ng_cv1 (80 regs) on c3-type split calls, default on (#14554, #6743)
# claude-preftab-h c3fcf (11-05, mk_final.py skskew=2 skon=1 fmee=1): the C1-LW + C3-SKFE freeze candidate
# claude-preftab-h FCMB (11-05, mk_fcmb.py): combine_ng loads first (gate at entry, <= 4 slots in one round); bitwise-equal outputs
# claude-preftab-h C3-SKFE2 (11-05, mk_c3skfe2.py): + front-loaded stream-K tail chunks at c3 (SK_SKEW)
# claude-preftab-h C3-SKFE (11-05, mk_c3skfe.py): + SK-LASTWAVE at c3 with CQ-FM claims and early-exit gatherers (SK_ON, SK_FMEE)
# claude-preftab-h C1-LW5 (11-05, mk_c1lw5.py): + CMB2 (combine_ng tail rows: one round of pml + po loads)
# claude-preftab-h C1-LW4 (11-05, mk_c1lw4.py): + SKEW (interleaved tail segments, chunks shrinking with launch order)
# claude-preftab-h C1-LW3 (11-05, mk_c1lw3.py): + CMBILP (combine_ng tail rows, 8 loads in flight) + exact aligned-plan slots
# claude-preftab-h C1-LW2 (11-05, mk_c1lw2.py): + the segment-aligned tail plan (C1LW_ALIGN; one piece per tail CTA)
# claude-preftab-h C1-LW (11-05, okc/muse_prefill_layer/claude_preftab/mk_c1lw.py): c1's split full attention at nc 4, S 3 as one
# static SKLW wave (132 CTAs, CQ gather) + 132 PDL stream-K tail CTAs over the 12 left-over segments (claude-pfclaim2-h-sk's
# fmha7sk, XS slots); runtime switch C1LW_ON (False = RRF2's chain); C1-SK4 off
# claude-cqgk-h C1-SK4 (11-05, okc/muse_prefill_layer/claude_cqgk/mk_c1sk.py): c1's split full attention as gather_kp + one wave of
# 132 stream-K CTAs at nc 4 (claude-pfclaim2-h-sk's fmha7sk with no static CTAs, <= 4 pieces per item, 4 merge slots); c3's
# SK-LASTWAVE path is in the file but off (SK_ON 0); runtime switch C1SK_ON (False = RRF2's chain)
# claude-pfclaim2-h-sk SK-LASTWAVE (11-05, okc/muse_prefill_layer/claude_pfclaim2/sk/mk_sk.py): cqh1 d4d5e39a + the CQ split fmha7's
# partial last wave (c3: 120 of 132 SMs) re-split over 132 tail CTAs (<= 2 pieces each, 2 extra merge slots for the tail rows)
# claude-openleads-h RRF2 (11-05, claude_openleads/mk_rrf2.py): cqh1 d4d5e39a + the T753 router as K-slice partials summed in moe_route_lite on the side stream (no split-K reduce kernel before the pooler); RRF_ON 0 by default
# claude-pfclaim-h CLAIMQ (11-05, okc/muse_prefill_layer/claude_pfclaim/mk_claimq.py): split full attention (c1 / c3) runs
# no gather_kp: fmha7's producer warp 1 claims tiles from a per-(b, kvh) queue, gathers each once into KV-T, flags it;
# warp 0 acquires the flag before each tile's bulk load; runtime switch CQ_ON (False = the base chain)
# claude-pfclaim-h BND1 (11-05, okc/muse_prefill_layer/claude_pfclaim/mk_bnd1.py): farm keeps F0157 F0238 F0190 F0012 F0004
# F0099 F0088 as compile options / carveout on moe_wgs_prc, moe_wgs, moe_final_c, moe_wgtf (#5877 b1 arm)
# claude-pfkv-h KV-IN-FMHA7 (11-04, okc/muse_prefill_layer/claude_pfkv/mk_kvin_file.py): the split fmha7's producer warpgroup
# gathers every K | V^T slot straight from the paged FP8 cache (gather_kp's exact bytes), so split attention runs no gather_kp;
# runtime switches KVIN_ON / KVIN_WIN (False = the base chain)
# claude-pfgap-h ZPAD-PF (11-03, claude_pfgap_h/zpad/mk_zpad.py): ILPDB 419b858a + MoE pad rows zeroed so the pad columns' MMAs see a zero operand (BET2-ZO #8724); bitwise == off per route; runtime switch ZPAD_ON
# okc-research ILPDB (11-02, okc_research/ilpdb/mk_ilpdb.py; #10708): PIN4 67bc9d65 + the split full-attention fmha7 launched with no warpgroup ring and, at nc 3, Q from shared memory (ZH_ILPDB; bitwise == the row)
# ft-moe-fused HYB-TMFIX (11-01): the board row prefill_hyb_7c541de6 + fresh-prefill's TMFIX (mk_tmfix.py, #4199) on its MoE closure:
# the clone of a prepared state re-encodes its own MoE TMA maps (the drawn row's maps bake the original state's weight addresses)
# okc: problem=muse_prefill_layer
# ft-prefill-rul0 KEELL-HYB (abhishekgahlot2, 11-01): this file = the keell0renz file below (Apache-2.0, notices kept, body unchanged) + our own prefill MoE (appended at the end, from HYB_MIN_T tokens).
# team-lead (abhishekgahlot2) 11-01: keell0renz/muse-open-kernel-challenge 8e30e1b kernels/muse_prefill_layer.py (Apache-2.0), unchanged below this line; submitted by abhishekgahlot2 under the Apache License 2.0 with every notice retained.
# pf_n72: stack_s5_snap1.py + ZhimaoL/sglang okc/x-n72-naw b0a2c3433b okc_patch/_cuda_src_fmha.py N72 (PV and the softmax row sum as one m64n72k32 on an N-group-major V^T stage layout; gather_kp writes that layout; Apache-2.0), the commit's 23 code hunks applied verbatim.
# + ZhimaoL/sglang okc/cand12pre okc_patch/_cuda_src_fmha.py (prefill attention fmha7, Apache-2.0) on vjeux/okc-2026 muse_prefill_layer.py as published by alygg77/okc-muse-spark-kernels (Apache-2.0).
# + okc prefill patches (harness/make_pf.py): fmt=512, bnd1=128,false, ltpin, ltsweep
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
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

import hashlib

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl
from triton.language.extra import libdevice

try:  # FA3 (Hopper) from the judge image
    from sgl_kernel.flash_attn import flash_attn_with_kvcache as _fa3
except Exception:  # local testing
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
FINE_MIN_T = 512  # from this token count, remainder tiles round to 32 rows
SKINNY_TEST = False  # feasibility-test build: the fused MoE kernel at 2 CTAs/SM
CIT = False  # combine in the tail of the fused expert kernel (no combine launch)
GATHER_PLAN = True  # the gather kernel also writes the plan (one launch fewer)
MOE_SMEM_SM90 = 227 * 1024  # dynamic shared memory for the fused/persistent MoE kernels
MOE_SMEM_SM80 = 163 * 1024
MOE_SMEM_SKINNY_TEST = 100 * 1024

# --- Boundary ---
BND_RECOMPUTE = True  # second boundary rebuilds the fp32 stream from the first's RMS factor
BND_RC_MIN_T = 1024  # ft-prefill-rul0 knob split (was 8192) # ...from this token count (below it, the stored stream is cheaper)
BND_CUDA_MIN = 1  # token count from which the CUDA boundary kernel replaces the Triton one

# --- Router / combine ---
ROUTER_SERIAL_MAX = 1024  # ft-prefill-rul0 knob split (was 0) # T <= this: router GEMM on the main stream before the pooler
ROUTER_SERIAL_MIN = 1 << 30  # T >= this: the same (never, at the scored sizes)
ROUTER_LT = True  # False: the router GEMM always runs as torch.mm (no tuned split-K algorithm)
COMBINE_NW_SMALL = 8  # Triton combine warps at T <= COMBINE_SMALL_T
COMBINE_SMALL_T = 4096
COMBINE_PW_EARLY = tl.constexpr(False)  # Triton combine: norm weight loaded before the PDL wait
CUDA_COMBINE = False  # CUDA combine kernel (PDL): slower than Triton at the scored sizes
TRITON_PDL = False  # qk_prep and combine (Triton) launched with programmatic dependent launch

# --- Attention ---
QK_RAWLATE = 0  # OFF / combined barrier+widen / barrier-count-dependent widen
PF_CSPEC = 1
PF_BUNDLE = 1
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
LT_TOKENS = (753, 3012, 16384)  # token counts of the scored shapes; others use torch.mm
# T -> SMs left free for the router chain by sizing the pooler down (0/absent:
# torch.mm or the tuned algorithm). The router chain runs on a side stream
# during the pooler GEMM; at small T the pooler holds every SM, so the chain
# would wait for the pooler's end and land the top-8 on the critical path.
POOL_SM_RESERVE = {753: 4}  # ft-prefill-rul0 knob split (was {})
# (T, gemm) -> cuBLASLt heuristic signature (tile id, split-K, reduction,
# custom option): a fixed pick, so prepare never races near-equal algorithms.
LT_PIN = {(753, "router"): (33, 4, 2, 3), (16384, "o"): (201, 1, 0, 2),
          (16384, "unpooler"): (201, 1, 0, 2), (16384, "pooler"): (29, 1, 0, 1),
          (3012, "qkv"): (496, 1, 0, 5), (3012, "pooler"): (24, 1, 0, 7)}
# (T, gemm) -> cuBLASLt algo-66 sweep winners, best first: (layout, [algo id, tile, split-K, reduction, swizzle, custom option, stages,
# inner shape, cluster shape]); layout bit 0 = row-major descriptors (x as A), bit 1 = W pre-transposed. Each candidate is checked and
# raced against torch.mm in prepare; none kept -> the LT_PIN / tuning path below.
LT_PIN2 = {
    (753, "pooler"): [(2, [66, 32, 1, 0, 0, 7, 35, 0, 5]), (2, [66, 32, 1, 0, 0, 5, 35, 0, 2]), (2, [66, 32, 1, 0, 0, 5, 35, 0, 3])],
    (753, "unpooler"): [(2, [66, 32, 1, 0, 0, 5, 35, 0, 2]), (2, [66, 32, 1, 0, 0, 5, 35, 0, 5])],
    (753, "o"): [(0, [66, 495, 1, 0, 0, 7, 35, 0, 5])],
    (3012, "o"): [(0, [66, 189, 1, 0, 0, 2, 35, 0, 5]), (0, [66, 197, 1, 0, 0, 2, 35, 0, 5])],
    (3012, "qkv"): [(0, [66, 496, 1, 0, 0, 5, 35, 0, 2])],
    (16384, "o"): [(3, [66, 29, 1, 0, 0, 1, 35, 0, 3])],
}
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
GATHER_XY_ON = True  # claude-pfdense2-h GATHER-XY: read per call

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
    qe = qe * rq
    qo = qo * rq
    kh = tl.arange(0, 2)[:, None]  # Triton does not capture plain-int module globals
    ke = tl.load(row + 1024 + kh * 64 + 2 * i).to(tl.float32)  # Triton does not capture plain-int module globals
    ko = tl.load(row + 1024 + kh * 64 + 2 * i + 1).to(tl.float32)  # Triton does not capture plain-int module globals
    rk = tl.rsqrt((tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / 64.0 + 1e-5)[:, None]  # Triton does not capture plain-int module globals
    ke = ke * rk
    ko = ko * rk
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        ang = pos * tl.load(invf_ptr + i)
        c = libdevice.cos(ang)
        s = libdevice.sin(ang)
        qe, qo = qe * c - qo * s, qe * s + qo * c
        ke, ko = ke * c - ko * s, ke * s + ko * c
    qrow = q8_ptr + t.to(tl.int64) * 1024  # Triton does not capture plain-int module globals
    tl.store(qrow + h * 64 + 2 * i, _to_e4m3(qe))  # Triton does not capture plain-int module globals
    tl.store(qrow + h * 64 + 2 * i + 1, _to_e4m3(qo))  # Triton does not capture plain-int module globals
    loc = tl.load(loc_ptr + t).to(tl.int64)
    j = tl.arange(0, 64)[None, :]  # Triton does not capture plain-int module globals
    v = tl.load(row + 1152 + kh * 64 + j).to(tl.float32)  # Triton does not capture plain-int module globals
    if SCALED:
        ks = tl.load(ksc_ptr)
        vs = tl.load(vsc_ptr)
        ke = ke / ks
        ko = ko / ks
        v = v / vs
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
    if HAS_GPOST:
        b = b * (1.0 + tl.load(gpost_ptr + offs).to(tl.float32))
    r1 = tl.rsqrt(tl.sum(b * b, 0) / H + 1e-8)  # Triton does not capture plain-int module globals
    s = tl.load(alpha_ptr + offs) * tl.load(stream_ptr + base + offs) + tl.load(beta_ptr + offs) * (b * r1)
    if STORE_S:
        tl.store(sout_ptr + base + offs, s)
    r2 = tl.rsqrt(tl.sum(s * s, 0) / H + 1e-5)  # Triton does not capture plain-int module globals
    tl.store(nout_ptr + base + offs, (s * r2 * (1.0 + tl.load(gpre_ptr + offs).to(tl.float32))).to(tl.bfloat16))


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
    global SIDE_STREAM
    dev = weights["qkv_gate"].device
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
    st["w13_gs"] = weights["w13_gs"].float().contiguous()
    st["w2_gs"] = weights["w2_gs"].float().contiguous()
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
    st["dram16"] = _dram16_plans(st)  # okc-research DRAM16: 16K pooler / qkv wide-tile plans (bitwise-checked)
    torch.cuda.synchronize()
    st["attn_choice"] = _choose_attention(st, props)
    _zh_prepare(st)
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


LT_PIN2_RACE = 0.997  # a sweep pin is kept only if it measures this much faster than torch.mm on the machine running prepare


def _try_lt2(st, T, name, x, w, out, ref, ref_fn, t_ref, f32):
    """First LT_PIN2 candidate for (T, name) that this cuBLASLt accepts, matches torch.mm numerically and beats it in an
    alternating cold-L2 race; ("lt2", handle) or None (the heuristic pins / tuning then apply). Never raises."""
    cands = LT_PIN2.get((T, name))
    if not cands:
        return None
    lt = st["lt"]
    wn = LT_GEMMS[name][0]
    for lay, cfg in cands:
        try:
            wt = None
            if lay & 2:
                wt = st["lt2_wt"].get(wn) if st.get("lt2_wt") and wn in st["lt2_wt"] else w.t().contiguous()
            h = lt.lt2_add(T, w.shape[0], w.shape[1], f32, lay, cfg, st["lt_ws"].numel())
            if h < 0:
                print(f"LT2 T={T} {name}: lay {lay} cfg {cfg} not offered", flush=True)
                continue
            run = lambda: lt.lt2_run(h, x, w, wt if wt is not None else w, out, st["lt_ws"])
            run()
            torch.cuda.synchronize()
            err = _lt_rel_err(out, ref)
            if not err < LT_ALGO_TOL:
                print(f"LT2 T={T} {name}: lay {lay} cfg {cfg} mismatch {err:.3g}", flush=True)
                continue
            ta, tb = [], []
            for _ in range(3):
                ta.append(_time(run, reps=11))
                tb.append(_time(ref_fn, reps=11))
            a, b = min(ta), min(tb)
            print(f"LT2 T={T} {name}: lay {lay} cfg {cfg}: {a:.1f}us vs torch.mm {b:.1f}us (x{b / a:.3f})", flush=True)
            if a < b * LT_PIN2_RACE:
                if wt is not None:
                    st.setdefault("lt2_wt", {})[wn] = wt
                return ("lt2", h)
        except Exception as exc:  # noqa: BLE001
            print(f"LT2 T={T} {name}: lay {lay} failed: {repr(exc)[:200]}", flush=True)
    return None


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
            c2 = _try_lt2(st, T, name, x, w, out, ref, ref_fn, t_ref, f32)
            if c2 is not None:
                choice[(T, name)] = c2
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
        return _tune_lt(st)
    except Exception as exc:  # noqa: BLE001
        print("LT unavailable:", repr(exc)[:300], flush=True)
        return None


def _mm(st, x, name, side=False):
    """x [T, K] @ W[N, K]^T with the tuned cuBLASLt algorithm for this shape, else torch.mm."""
    T = x.shape[0]
    choice = st["lt_choice"].get((T, name)) if st.get("lt_choice") else None
    wn, f32 = LT_GEMMS[name]
    w = st[wn]
    if choice is None:
        return torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())
    out = torch.empty((T, w.shape[0]), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    if choice[0] == "lt2":
        st["lt"].lt2_run(choice[1], x, w, st.get("lt2_wt", {}).get(wn, w), out, st["lt_ws_side"] if side else st["lt_ws"])
        return out
    st["lt"].lt_run(choice[0], choice[1], x, w, out, st["lt_ws_side"] if side else st["lt_ws"])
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
    """FA3 paged FP8 attention (or the FP32 fallback when FA3 is unavailable)."""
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
    """Reference attention path (FA3 + norm-gate) for validating the own kernel."""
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
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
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
        st["mod"].qk_prep(qkv, data["positions"], data["cache_loc"], st["inv_freq"], q8, data["k_cache"].view(torch.uint8),
                          data["v_cache"].view(torch.uint8), data["k_scale"], data["v_scale"], bool(cfg["rope_theta"]),
                          cfg["kv_scale"] != 1.0, 2 if PF_BUNDLE and qkv.shape[0] <= ROUTER_SERIAL_MAX else 0)
    else:
        T = cfg["tokens"]
        _qk_prep_kernel[(T,)](qkv, data["positions"], data["cache_loc"], st["inv_freq"], q8,
                              data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["k_scale"],
                              data["v_scale"], ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, num_warps=4,
                              **(dict(PDL=True, launch_pdl=True) if TRITON_PDL else {}))


def _run_attention(st, data, q8, qkv, cfg, variant, pre):
    """Attention + norm-gate epilogue -> og [T, Q_SIZE]."""
    if variant is not None:
        ns = _attn_splits(cfg, data, variant, st["nsm"])
        sk = ATTN_SK.get(_attn_class(cfg), 0)
        if sk and variant in (8, 43) and cfg["batch"] * ((cfg["q_len"] + ATTN_SK_Q_BLOCK - 1) // ATTN_SK_Q_BLOCK) * 2 <= ATTN_SK_MAX_PAIRS:
            ns = -sk
        return _attn_custom(st, data, q8, qkv, cfg, nsplit=ns, variant=variant, pre=pre)
    # kernel_fn's FA3 path views q8 as FP8 (the reference path in _attn_ref passes the raw uint8 tensor).
    return _attention_norm_gate(data, q8.view(FP8), qkv, cfg)



# ---------------------------------------------------------------------------------------------- ZhimaoL fmha7
# + ZhimaoL/sglang okc/cand12pre python/sglang/kernels/ops/muse_spark_v12/okc_patch/_cuda_src_fmha.py (Apache-2.0),
# CUDA verbatim; host launcher zh_fmha_ng added here (fused o_norm * sigmoid(gate) epilogue / combine_ng).
ZH_FMHA = {"slide": True, "full_long": True, "full_short": True, "full_batch": True}
ZH_EXACT = False  # his shipped build: piecewise-linear exp2 on part of the tiles (P is FP8 e4m3 after it anyway)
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
    static constexpr bool PGK = ((OPT >> 34) & 1) != 0;   // claude-pfkv-h KV-IN-FMHA7: paged producer
    static constexpr bool CQ = ((OPT >> 35) & 1) != 0;    // claude-pfclaim-h CLAIMQ: claim-queue gather under fmha7
    static constexpr bool CQP = ((OPT >> 36) & 1) != 0;   // claude-pfclaim-h CLAIMQ: the tile's page loads in parallel
    static constexpr bool CQLA = ((OPT >> 37) & 1) != 0;  // claude-pfclaim-h CLAIMQ: the feeder reads up to 8 flags per acquire
    static constexpr bool SKLW = ((OPT >> 45) & 1) != 0;  // claude-pfclaim2-h-sk SK-LASTWAVE: 1-D grid, the partial last wave re-split
    static constexpr bool CQFM = ((OPT >> 47) & 1) != 0;  // claude-cqgk-h CQ-FM: front-major claim order (claude-preftab-h C3-SKFE)
    static constexpr bool CQEE = ((OPT >> 49) & 1) != 0;  // claude-preftab-h C3-SKFE: early-exit gatherers (1-D SK static grid)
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
            ok = (f0 * qk2f <= m[0] + (8.75f - Cfg<OPT>::EOFF)) & (f1 * qk2f <= m[1] + (8.75f - Cfg<OPT>::EOFF));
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
                thr[0] = __float2half2_rn((mn0 + (8.75f - Cfg<OPT>::EOFF)) / qk2f);
                thr[1] = __float2half2_rn((mn1 + (8.75f - Cfg<OPT>::EOFF)) / qk2f);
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
        ok = (f0 * qk2f <= m[0] + (8.75f - Cfg<OPT>::EOFF)) & (f1 * qk2f <= m[1] + (8.75f - Cfg<OPT>::EOFF));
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
            thr[0] = __float2half2_rn((mn0 + (8.75f - Cfg<OPT>::EOFF)) / qk2f);
            thr[1] = __float2half2_rn((mn1 + (8.75f - Cfg<OPT>::EOFF)) / qk2f);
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
        issue_qk_x<OPT>(s, qf, dqa, dqk + LCP_SL(sl));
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


// ---- claude-pfkv-h KV-IN-FMHA7 (11-04, OPT bit 34 = PGK): the producer warpgroup builds every slot's K | V^T image
// (pfg::gather_kp's exact bytes) straight from the paged FP8 cache, so no KV-T copy runs before fmha7. Producer warp w
// owns keys 32w..32w+31 of each 128-key tile: K by cp.async (16 B, zero-filled past len) into [kc4][key][16 B]; V by
// cp.async into a swizzled [key][64 B] staging tile, then ldmatrix.trans + two byte permutes per word + stmatrix into the
// [lcp ngm] V^T N-group-major layout (keys in pi_lane order). PGD tiles in flight per warp; full barriers count 4 warps.
constexpr int PGD = 2;           // tiles in flight per producer warp (= V staging tiles)
constexpr int PG_FULLN = 4;      // v2: every producer warp publishes each slot
constexpr int PG_LDN = 0;        // v2: no loaded barriers
constexpr int PG_VP = 80;        // V staging row pitch: 64 B + 16 B pad (ldmatrix rows on 8 distinct bank groups)
constexpr int PG_STG = 128 * PG_VP;   // V staging bytes per tile
DINL void pg_cpa2(unsigned d0, unsigned d1, const void* src) {   // src -> d0, src + 16 -> d1
    asm volatile("cp.async.cg.shared.global [%0], [%2], 16;\n\tcp.async.cg.shared.global [%1], [%2+16], 16;"
                 :: "r"(d0), "r"(d1), "l"(src) : "memory");
}
DINL void pg_cpa2z(unsigned d0, unsigned d1, const void* src, unsigned n) {   // n = 0: zero-fill, src unread
    asm volatile("cp.async.cg.shared.global [%0], [%2], 16, %3;\n\tcp.async.cg.shared.global [%1], [%2+16], 16, %3;"
                 :: "r"(d0), "r"(d1), "l"(src), "r"(n) : "memory");
}
DINL void pg_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DINL void pg_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DINL void pg_ldsm_t4(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DINL void pg_stsm4(unsigned a, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

template <int NST>
DINL void pg_produce(unsigned sbase, unsigned mb, unsigned stg, const unsigned char* __restrict__ kc,
                     const unsigned char* __restrict__ vc, const int* __restrict__ ptb, int pagelog,
                     int kb0, int NT, int len, int kvh, int kst) {
    const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3;
    // copy lane map: 2 lanes per key, each 32 B (chunks c0 = 2 (lane & 1), c0 + 1) of keys lane / 2 and 16 + lane / 2
    const int kq = lane >> 1, c0 = 2 * (lane & 1);
    const unsigned kofs = (unsigned)(c0 * 2048 + (32 * w + kq) * 16);               // K [kc4][key][16 B]
    const unsigned vofs = (unsigned)(w * 32 * PG_VP + kq * PG_VP + c0 * 16);        // V staging [key][80 B]
    const unsigned gofs = (unsigned)(kvh * 64 + c0 * 16);
    // transpose lane map: ldmatrix / stmatrix matrix mx = lane / 8, row rx = lane % 8
    const int mx = lane >> 3, rx = lane & 7;
    const unsigned lofs = (unsigned)(w * 32 * PG_VP + (8 * (mx & 1) + rx) * PG_VP + (mx >> 1) * 16);
    const unsigned sofs = (unsigned)(8192 + (2 * (mx >> 1) + (rx >> 2)) * 1024 + 256 * w + (2 * (rx & 3) + (mx & 1)) * 16);
    const int pmask = (1 << pagelog) - 1;
    const int kp0 = kst + (kb0 << 7) + 32 * w + lane;   // this lane's absolute page-table key in tile 0
    int pnx = (NT > 0 && kp0 - kst < len) ? __ldg(ptb + (kp0 >> pagelog)) : -1;   // page of the next issue (one ahead)
    // tile j's copies into slot j % NST (K) and staging j % PGD (V); one commit group per tile
    auto issue = [&](int j) {
        const int pg = pnx;
        const int pn = kp0 + ((j + 1) << 7);
        pnx = (j + 1 < NT && pn - kst < len) ? __ldg(ptb + (pn >> pagelog)) : -1;
        if (j >= NST) mbar_wait_sleep(mb + NST * 8 + (j & (NST - 1)) * 8, ((j / NST) - 1) & 1);
        const unsigned sk = sbase + LCP_SS(j & (NST - 1)) + kofs;
        const unsigned sv = stg + (unsigned)(j & (PGD - 1)) * PG_STG + vofs;
        const int rb = (pg << pagelog) | ((kp0 + (j << 7)) & pmask);
        const unsigned ra = (unsigned)__shfl_sync(0xFFFFFFFFu, rb, kq);
        const unsigned rc = (unsigned)__shfl_sync(0xFFFFFFFFu, rb, 16 + kq);
        if (((kb0 + j) << 7) + 128 <= len) {   // a full tile: every key valid
            const unsigned oa = ra * 128u + gofs, oc = rc * 128u + gofs;   // the cache is < 4 GB
            pg_cpa2(sk, sk + 2048, kc + oa);
            pg_cpa2(sv, sv + 16, vc + oa);
            pg_cpa2(sk + 256, sk + 2048 + 256, kc + oc);
            pg_cpa2(sv + 16 * PG_VP, sv + 16 * PG_VP + 16, vc + oc);
        } else {   // the tile holding len: keys past it zero-filled, never read
            const int p0 = ((kb0 + j) << 7) + 32 * w + kq;
            const unsigned na = p0 < len ? 16u : 0u, nb = p0 + 16 < len ? 16u : 0u;
            const unsigned oa = (na ? ra : 0u) * 128u + gofs, oc = (nb ? rc : 0u) * 128u + gofs;
            pg_cpa2z(sk, sk + 2048, kc + oa, na);
            pg_cpa2z(sv, sv + 16, vc + oa, na);
            pg_cpa2z(sk + 256, sk + 2048 + 256, kc + oc, nb);
            pg_cpa2z(sv + 16 * PG_VP, sv + 16 * PG_VP + 16, vc + oc, nb);
        }
        pg_commit();
    };
#pragma unroll 1
    for (int j = 0; j < PGD; j++) {
        if (j < NT) issue(j);
        else pg_commit();
    }
#pragma unroll 1
    for (int j = 0; j < NT; j++) {
        pg_wait<PGD - 1>();   // tile j's copies (this lane's) have landed
        __syncwarp();
        const unsigned sl = sbase + LCP_SS(j & (NST - 1)) + sofs;
        const unsigned la = stg + (unsigned)(j & (PGD - 1)) * PG_STG + lofs;
#pragma unroll
        for (int g = 0; g < 4; g++) {
            unsigned v0, v1, v2, v3;
            pg_ldsm_t4(la + (g >> 1) * 16 * PG_VP + (g & 1) * 32, v0, v1, v2, v3);
            pg_stsm4(sl + (g & 1) * 4096 + (g >> 1) * 128,
                     __byte_perm(v0, v1, 0x6420), __byte_perm(v0, v1, 0x7531),
                     __byte_perm(v2, v3, 0x6420), __byte_perm(v2, v3, 0x7531));
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(mb + (j & (NST - 1)) * 8);
        if (j + PGD < NT) issue(j + PGD);
        else pg_commit();
    }
}

// ---- claude-pfclaim-h CLAIMQ (11-05, OPT bit 35 = CQ): one producer warp gathers whole 128-key tiles with pg_produce's
// copies and transposes (K by cp.async into [kc4][key][16 B], V by cp.async into the [key][80 B] staging tile, then
// ldmatrix.trans + byte permutes + stmatrix into V^T N-group-major) into an smem image = gather_kp's exact bytes, bulk-stores
// it to its KV-T tile and releases the tile's flag; the feeder acquires the flag before the tile's bulk load.
constexpr int CQ_IMG = 16384;   // one tile's K | V^T image (SB)
DINL void cq_wait(const int* f) {   // acquire tile flag == 1, then order the async-proxy (bulk) load after it
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
    while (v == 0) {
        __nanosleep(64);
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
}
DINL int cq_ldr(const int* f) {
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
    return v;
}
DINL int cq_scan(const int* f, int n) {   // the ready prefix of f[0 .. min(n, 8)) (>= 1): one batch of relaxed loads, one acquire fence
    int v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = i < n ? cq_ldr(f + i) : 0;
    while (v[0] == 0) {
        __nanosleep(64);
        v[0] = cq_ldr(f);
    }
    int r = 1;
    bool go = true;
#pragma unroll
    for (int i = 1; i < 8; i++) {
        go = go && v[i] != 0;
        r += go ? 1 : 0;
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");   // relaxed loads + this fence = acquire of every flag read
    asm volatile("fence.proxy.async.global;" ::: "memory");
    return r;
}
template <bool PAR>
DINL void cq_gather(unsigned img, unsigned stg, const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
                    const int* __restrict__ ptb, int pagelog, int len, int kvh, int blk, unsigned char* gdst, int* flag) {
    const int lane = threadIdx.x & 31;
    const int kq = lane >> 1, c0 = 2 * (lane & 1);
    const unsigned gofs = (unsigned)(kvh * 64 + c0 * 16);
    const int pmask = (1 << pagelog) - 1;
    if constexpr (PAR) {
    int rw[4];   // the row of key lane + 32 w (pg_produce's one page load per key), then rows by shuffle
#pragma unroll
    for (int w = 0; w < 4; w++) {
        const int p = (blk << 7) + 32 * w + lane;
        rw[w] = p < len ? (int)((__ldg(ptb + (p >> pagelog)) << pagelog) | (p & pmask)) : 0;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {   // keys 16 j + kq; keys at or past len zero-filled, never read
        const int k = 16 * j + kq;
        const unsigned r = (unsigned)__shfl_sync(0xFFFFFFFFu, rw[j >> 1], 16 * (j & 1) + kq);
        const unsigned n = (blk << 7) + k < len ? 16u : 0u;
        const unsigned o = r * 128u + gofs;   // the cache is < 4 GB
        const unsigned sk = img + (unsigned)(c0 * 2048 + k * 16), sv = stg + (unsigned)(k * PG_VP + c0 * 16);
        pg_cpa2z(sk, sk + 2048, kc + o, n);
        pg_cpa2z(sv, sv + 16, vc + o, n);
    }
    } else {
#pragma unroll 1
    for (int k = kq; k < 128; k += 16) {   // keys 16 j + kq (j = 0..7); keys at or past len zero-filled, never read
        const int p = (blk << 7) + k;
        const unsigned n = p < len ? 16u : 0u;
        const unsigned r = n ? (unsigned)((__ldg(ptb + (p >> pagelog)) << pagelog) | (p & pmask)) : 0u;
        const unsigned o = r * 128u + gofs;   // the cache is < 4 GB
        const unsigned sk = img + (unsigned)(c0 * 2048 + k * 16), sv = stg + (unsigned)(k * PG_VP + c0 * 16);
        pg_cpa2z(sk, sk + 2048, kc + o, n);
        pg_cpa2z(sv, sv + 16, vc + o, n);
    }
    }
    pg_commit();
    pg_wait<0>();
    __syncwarp();
    const int mx = lane >> 3, rx = lane & 7;
#pragma unroll 1
    for (int w = 0; w < 4; w++) {
        const unsigned la = stg + (unsigned)(w * 32 * PG_VP + (8 * (mx & 1) + rx) * PG_VP + (mx >> 1) * 16);
        const unsigned sl = img + (unsigned)(8192 + (2 * (mx >> 1) + (rx >> 2)) * 1024 + 256 * w + (2 * (rx & 3) + (mx & 1)) * 16);
#pragma unroll
        for (int g = 0; g < 4; g++) {
            unsigned v0, v1, v2, v3;
            pg_ldsm_t4(la + (g >> 1) * 16 * PG_VP + (g & 1) * 32, v0, v1, v2, v3);
            pg_stsm4(sl + (g & 1) * 4096 + (g >> 1) * 128,
                     __byte_perm(v0, v1, 0x6420), __byte_perm(v0, v1, 0x7531),
                     __byte_perm(v2, v3, 0x6420), __byte_perm(v2, v3, 0x7531));
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n\t"
                     "cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;"
                     :: "l"(gdst), "r"(img), "r"((unsigned)CQ_IMG) : "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flag), "r"(1) : "memory");
    }
    __syncwarp();
}
DINL int cq_front(int z, int S, int NT0, int NTL) { return z >= S ? NTL : (NT0 * z) / S; }   // NT0 * z < 2^31

// ---- claude-pfclaim2-h-sk SK-LASTWAVE (11-05, OPT bit 45 = SKLW): the tail CTAs of a 1-D CQ grid (see zh_fmha_cq). Segment s of the
// partial wave = static CTA Lt + s, index r = R0 + s = x + QT y inside split layer S - 1 (R0 = Lt - QT Y (S - 1)).
struct SkPc { int b, kvh, qs, kb0, nt, slot, emp; };   // emp: empty slots past slot (written by the segment's last piece)
DINL void sk_seg(SkPc& g, int s, int R0, int QT, int S, int QB, int L, int capblks, const int* __restrict__ lens) {
    const int r = R0 + s, y = r / QT;
    g.b = y >> 1;
    g.kvh = y & 1;
    g.qs = (QT - 1 - (r - y * QT)) * QB;
    const int len = lens[g.b];
    const int NTF = min(capblks, (min(len - L + g.qs + QB, len) + 127) >> 7);
    g.kb0 = (NTF * (S - 1)) / S;   // fmha7's split bounds at z = S - 1 (NTF * S < 2^31)
    g.nt = NTF - g.kb0;
}
// claude-preftab-h C3-SKFE2: the stream-K chunk edges, front-loaded by skn / 64 (skn 0 = W v / nk)
DINL int sk_edge(int W, int v, int nk, int skn) { return (int)((long long)W * v * (64LL * nk + (long long)skn * (nk - v)) / (64LL * nk * nk)); }
// one warp: tail CTA u of nk runs tiles [W u / nk, W (u + 1) / nk) of the T segments' W tiles; returns its piece count (<= 2)
DINL int sk_plan(SkPc (&pc)[2], int u, int nk, int R0, int T, int QT, int S, int QB, int L, int capblks, const int* __restrict__ lens,
                   int XS, bool aln = false, bool skw = false, int skn = 0) {   // claude-cqgk-h C1-SK4: XS = extra slots per segment (pieces <= XS + 1)
    if (aln && skw) {   // claude-preftab-h C1-LW4 SKEW: segment u % T, chunk j = u / T, chunks shrink with j (later launch, less work)
        const int sg = u % T, j = u / T, kc = (nk - sg + T - 1) / T;
        sk_seg(pc[0], sg, R0, QT, S, QB, L, capblks, lens);
        const long long n = pc[0].nt, dk = 64LL * (kc > 1 ? kc - 1 : 1), den = dk * kc;   // b_j = n j (dk + (kc - j) kc) / (dk kc)
        const int a = (int)(n * j * (dk + (long long)(kc - j) * kc) / den), b = (int)(n * (j + 1) * (dk + (long long)(kc - j - 1) * kc) / den);
        pc[0].kb0 += a;
        pc[0].nt = b - a;
        pc[0].slot = S - 1 + j;
        pc[0].emp = j == kc - 1 ? XS - j : 0;
        return 1;
    }
    if (aln) {   // claude-preftab-h C1-LW2: segment s owns CTAs [s nk / T, (s + 1) nk / T), one piece each (T < nk, kc - 1 <= XS)
        const int sg = (int)(((long long)(u + 1) * T - 1) / nk);
        const int u0 = (int)((long long)sg * nk / T), kc = (int)((long long)(sg + 1) * nk / T) - u0, j = u - u0;
        sk_seg(pc[0], sg, R0, QT, S, QB, L, capblks, lens);
        const int n = pc[0].nt, a = (int)((long long)n * j / kc);
        pc[0].kb0 += a;
        pc[0].nt = (int)((long long)n * (j + 1) / kc) - a;
        pc[0].slot = S - 1 + j;
        pc[0].emp = j == kc - 1 ? XS - j : 0;
        return 1;
    }
    const int lane = threadIdx.x & 31;
    int n5[5], tot = 0, mn = 1 << 30, mx = 0;
#pragma unroll
    for (int j = 0; j < 5; j++) {   // the lane's segments 5 lane .. 5 lane + 4 (host: T < nsm <= 160)
        n5[j] = 0;
        if (5 * lane + j < T) {
            sk_seg(pc[0], 5 * lane + j, R0, QT, S, QB, L, capblks, lens);
            n5[j] = pc[0].nt;
            mn = min(mn, n5[j]);
            mx = max(mx, n5[j]);
        }
        tot += n5[j];
    }
    int inc = tot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xFFFFFFFFu, inc, o);
        if (lane >= o) inc += v;
    }
    const int W = __shfl_sync(0xFFFFFFFFu, inc, 31);
    mn = (int)__reduce_min_sync(0xFFFFFFFFu, (unsigned)mn);
    mx = (int)__reduce_max_sync(0xFFFFFFFFu, (unsigned)mx);
    const int cmax = sk_edge(W, 1, nk, skn), cmin = W - sk_edge(W, nk - 1, nk, skn);   // claude-preftab-h C3-SKFE2: largest / smallest chunk
    if (!(mn > (skn ? cmax : (W + nk - 1) / nk) && mx <= XS * (skn ? cmin : W / nk))) {   // a chunk could hold 3 pieces or a segment 4: the static wave
        if (u >= T) return 0;
        sk_seg(pc[0], u, R0, QT, S, QB, L, capblks, lens);
        pc[0].slot = S - 1;
        pc[0].emp = XS;
        return 1;
    }
    const int c0 = sk_edge(W, u, nk, skn), c1 = sk_edge(W, u + 1, nk, skn);   // claude-preftab-h C3-SKFE2 (skn 0: W u / nk)
    int s0 = 5 * lane, p0 = inc - tot;   // walk the lane's segments up to the one holding tile c0
    bool go = true;
#pragma unroll
    for (int j = 0; j < 5; j++) {
        go = go && p0 + n5[j] <= c0;
        if (go) {
            p0 += n5[j];
            s0++;
        }
    }
    const int src = __ffs(__ballot_sync(0xFFFFFFFFu, inc - tot <= c0 && c0 < inc)) - 1;
    s0 = __shfl_sync(0xFFFFFFFFu, s0, src);
    p0 = __shfl_sync(0xFFFFFFFFu, p0, src);
    sk_seg(pc[0], s0, R0, QT, S, QB, L, capblks, lens);
    const int n0 = pc[0].nt, a = c0 - p0;
    int u0 = (int)(((long long)(p0 + 1) * nk - 1) / W);   // claude-cqgk-h: the chunk holding the segment's first tile
    if (skn) {   // claude-preftab-h C3-SKFE2: the skewed edges move it by a chunk or two
        while (u0 > 0 && sk_edge(W, u0, nk, skn) > p0) u0--;
        while (u0 + 1 < nk && sk_edge(W, u0 + 1, nk, skn) <= p0) u0++;
    }
    const int k = u - u0;   // pieces of the segment in earlier chunks
    pc[0].kb0 += a;
    pc[0].nt = min(c1 - p0, n0) - a;
    pc[0].slot = S - 1 + k;
    pc[0].emp = c1 >= p0 + n0 ? XS - k : 0;
    if (c1 <= p0 + n0) return 1;
    sk_seg(pc[1], s0 + 1, R0, QT, S, QB, L, capblks, lens);
    const int n1 = pc[1].nt;
    pc[1].nt = c1 - p0 - n0;
    pc[1].slot = S - 1;
    pc[1].emp = pc[1].nt == n1 ? XS : 0;
    return 2;
}
// the tail kernel (grid nsm, launched with PDL after the Lt static CTAs, which trigger at entry; inlined into fmha7 it re-laid the
// static main loop 509 -> 524 instructions): the plan (warp 0) -> smem; the producer feeds every piece's flagged KV-T tiles back to
// back (ring count continues); consumers run fmha7p's item body per piece (Q load, state init, block7 at ring offset g0, SPLIT
// epilogue into the piece's slot). The feeder's griddepcontrol.wait keeps this grid from completing before the static one.
template <int NST, long long OPT>
__global__ void __launch_bounds__(Cfg<OPT>::THREADS, 1) fmha7sk(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt, __half* __restrict__ po,
    float2* __restrict__ pml, const int* __restrict__ lens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, float smqk_log2e, int B, int L, int capblks, int gstride, const int* __restrict__ cqz)
{
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr int QB = 8 * NC;
    constexpr bool PP = C::PP;
    static_assert(C::CQ && C::HOIST && !C::INL && !C::PW && !C::PIPE && !C::DBP && !C::PEEL && !C::TRACE && !(C::ABL & 16) && !C::PIN,
                  "SKLW: the CQ split nc 4 build's path only");
    constexpr int win = 0;
    const int tid = threadIdx.x;
    const int Lt = (gstride >> 5) & 0x1FFF, S = gstride & 31;   // gstride = XS << 24 | ALN << 23 | SKW << 22 | SKN << 18 | Lt << 5 | S (the split epilogue never reads it)
    const int SKN = (gstride >> 18) & 15;   // claude-preftab-h C3-SKFE2: the stream-K tail's front-loading (0 = uniform)
    const bool SKW = (((unsigned)gstride >> 22) & 1u) != 0;   // claude-preftab-h C1-LW4: the skewed interleaved tail plan
    const bool ALN = (((unsigned)gstride >> 23) & 1u) != 0;   // claude-preftab-h C1-LW2: the segment-aligned tail plan
    const int XSG = (int)((unsigned)gstride >> 24);   // claude-preftab-h C1-LW: > 0 = the tail's extra slots per segment
    const int QT = (L + QB - 1) / QB, Y = 2 * B, R0 = Lt - QT * Y * (S - 1);
    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SBS;
    constexpr unsigned PLO = (NST * SBS + 512 + (C::QSM ? 4 * 4096 : 0) + 1023) & ~1023u;   // past fmha7's Q tiles
    int* plan = reinterpret_cast<int*>(smem + PLO);   // [np | 7 ints per piece]
    if (tid < 32) {
        SkPc pc[2];
        const int np = sk_plan(pc, (int)blockIdx.x, (int)gridDim.x, R0, QT * Y - R0, QT, S, QB, L, capblks, lens, XSG > 0 ? XSG : (Lt == 0 ? 3 : 2), ALN, SKW, SKN);
        if (tid == 0) {
            plan[0] = np;
#pragma unroll
            for (int p = 0; p < 2; p++) {
                int* w = plan + 1 + 7 * p;
                w[0] = pc[p].b; w[1] = pc[p].kvh; w[2] = pc[p].qs; w[3] = pc[p].kb0; w[4] = pc[p].nt; w[5] = pc[p].slot; w[6] = pc[p].emp;
            }
        }
    }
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
    const int np = plan[0];
    const int wg = tid >> 7;
    if (wg == 0) {   // producer warpgroup: warp 0 lane 0 acquires each tile's flag, then bulk-loads it (the CQ feeder per piece)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
        if (tid == 0) {
            int g0 = 0;
            for (int p = 0; p < np; p++) {
                const int* w = plan + 1 + 7 * p;
                const int gy = w[0] * 2 + w[1], kb0 = w[3], nt = w[4];
                const int* flg = cqz + Y + (size_t)gy * capblks + kb0;
                const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)gy * capblks + kb0) * SB;
                for (int kt = 0; kt < nt; kt++) {
                    const int gt = g0 + kt, ps = gt % NST, pr = gt / NST;
                    if (Lt > 0) cq_wait(flg + kt);   // claude-cqgk-h C1-SK4: Lt 0 = gather_kp completed first (plain launch)
                    if (pr > 0) {
                        if (OPT & 1) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                        else mbar_wait(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                    }
                    mbar_expect_tx(mb + ps * 8, SB);
                    bulk_g2s(smem + LCP_SS(ps), src + (size_t)kt * SB, SB, mb + ps * 8);
                }
                g0 += nt;
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");   // the static grid completed: combine_ng (stream order) sees both
        }
        return;
    }
    if (NC == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else reg_alloc_160();
    const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0);   // [lcp u] warp-uniform -> UR
    const bool pthr = false;
    const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);   // [lcp u]
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;
    unsigned long long* tr = nullptr;
    const float qk2f = k_scale[0] * smqk_log2e;
    const __half2 qk2h2 = __float2half2_rn(qk2f);
    const float vs = v_scale[0];
    const unsigned long long dones = make_desc(sbase + NST * SBS + 256, 128, 128);
    const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16);
    const unsigned dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);   // [lcp ngm] LBO 128 B
    const unsigned qsm = sbase + NST * SBS + 512 + cw * 4096;
    const unsigned dqa = ((qsm >> 4) & 0x3FFF) | (64u << 16);
    const unsigned k32 = 32u + (unsigned)(__float_as_uint(qk2f) == 0x7FC00001u);
    const size_t rows = (size_t)B * L * 16;
    Prod pd{0, 0, nullptr};
    int g0 = 0;
    for (int p = 0; p < np; p++) {
        const int* w = plan + 1 + 7 * p;
        const int b = w[0], kvh = w[1], qs = w[2], kb0 = w[3], NT = w[4];
        const int len = lens[b];
        const int ctx = len - L;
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
        __half2 thr[2] = {__float2half2_rn((M_INIT + (8.75f - Cfg<OPT>::EOFF)) / qk2f), __float2half2_rn((M_INIT + (8.75f - Cfg<OPT>::EOFF)) / qk2f)};
        float acc[36];
#pragma unroll
        for (int i = 0; i < 36; i++) acc[i] = 0.f;
        unsigned pk[16];
        if (C::QSM) {   // the previous piece's last wgmma (wgmma_wait<0> below) read this warpgroup's Q tile
#pragma unroll
            for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
                for (int rr = 0; rr < 2; rr++)
#pragma unroll
                    for (int hk = 0; hk < 2; hk++) {
                        const unsigned qa = qsm + (2 * sl2 + hk) * 1024 + (wiw * 2 + rr) * 128 + h * 16 + 4 * t;
                        asm volatile("st.shared.u32 [%0], %1;" :: "r"(qa), "r"(qf[4 * sl2 + rr + 2 * hk]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            named_bar_sync(8 + cw, 128);
        }
        const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0);   // [lcp u]
        const int dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
        unsigned rdy = 0;
        if (NT > 0) {
            {
                unsigned s[32];
                const unsigned sl0 = (unsigned)g0 & (NST - 1);
                mbar_wait(mb + sl0 * 8, ((unsigned)g0 / NST) & 1);
                issue_qk_x<OPT>(s, qf, dqa, dqk + LCP_SL(sl0));
                wgmma_wait<0>();
                fence_ubank(s);
                const int j0 = kb0 << 7;
                softmax7<0, OPT>(s, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t, 0, lim - (win - 1));
                softmax_cvt<OPT>(s, pk);
            }
            if (PP && NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
            for (int kt = 1; kt < NT; kt++)   // block7 at ring position g0 + kt; its key block (kb0 - g0) + (g0 + kt) = kb0 + kt
                block7<NST, 0, OPT, 1>(g0 + kt, pk, pk, acc, l, m, al, nmc, nmr, thr, qf, mb, cw, sbase, dqk, dpv, dones, kb0 - g0,
                                       dgt, lim, t, win, qk2f, qk2h2, tr, k32, rdy, pd, pthr, dqa);
            if (PP && NT > 1 && cw == 0) named_bar_sync(1, 256);
            const unsigned sll = (unsigned)(g0 + NT - 1) & (NST - 1);
            issue_pvl72_h<OPT>(acc, pk, dpv + LCP_SL(sll));
            wgmma_wait<0>();
            fence_fbank(acc);
            l[0] += acc[32];
            l[1] += acc[34];
            mbar_arrive(mb + NST * 8 + sll * 8);   // the piece's last stage goes back to the producer
        }
        const float inv0 = vs / fmaxf(l[0], 1e-37f);
        const float inv1 = vs / fmaxf(l[1], 1e-37f);
        const int slot = w[5], emp = w[6];
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            if (tok >= L) continue;
            const float inv = rr ? inv1 : inv0;
            const size_t row = ((size_t)slot * B * L + (size_t)b * L + tok) * 16 + kvh * 8 + h;
            __half* op = po + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __half2 o2 = __floats2half2_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<__half2*>(op + 8 * j) = o2;
            }
            if (t == 0) {
                pml[row] = make_float2(m[rr], l[rr]);
                for (int e = 1; e <= emp; e++) pml[row + e * rows] = make_float2(M_INIT, 0.f);   // the segment's later slots: empty
            }
        }
        g0 += NT;
    }
}

template <int NST, int SPLIT, int WIN, long long OPT>
__global__ void __launch_bounds__(Cfg<OPT>::THREADS, 1) fmha7(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out, __half* __restrict__ po, float2* __restrict__ pml,
    const int* __restrict__ lens,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float smqk_log2e, int B, int L, int capblks, int win,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps,
    const unsigned char* __restrict__ kcg, const unsigned char* __restrict__ vcg,
    const int* __restrict__ ptg, int pts, int pagelog, const int* __restrict__ seqg)   // claude-pfkv-h: PGK only
{
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr int QB = 8 * NC;
    constexpr bool HOIST = C::HOIST;
    const int tid = threadIdx.x;
    if constexpr (C::SKLW) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // claude-pfclaim2-h-sk: the tail grid may launch
    // SKLW: static CTA c of the 1-D grid of Lt keeps the 3-D grid's (x, y, z) = (c % QT, c / QT % Y, c / (QT Y)); else the grid's own
    const unsigned gX = C::SKLW ? (unsigned)((L + QB - 1) / QB) : gridDim.x, gY = C::SKLW ? 2u * B : gridDim.y;
    const unsigned gZ = C::SKLW ? (unsigned)(gstride & 31) : gridDim.z;
    const unsigned bX = C::SKLW ? blockIdx.x % gX : blockIdx.x, bY = C::SKLW ? blockIdx.x / gX % gY : blockIdx.y;
    const unsigned bZ = C::SKLW ? blockIdx.x / (gX * gY) : blockIdx.z;
    const int b = bY >> 1, kvh = bY & 1;
    const int qs = (gX - 1 - bX) * QB;
    const int pkst = (C::PGK && WIN) ? max(seqg[b] - (win - 1), 0) : 0;   // claude-pfkv-h PGK: absolute window start
    const int len = lens[b] - pkst;   // PGK + WIN: lens holds the full length (no gather_kp lens_out)
    const int ctx = len - L;
    const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
    const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
    int kb0 = KLO, kb1 = NTF;
    if (SPLIT) {
        kb0 = KLO + (int)(((long long)(NTF - KLO) * bZ) / gZ);
        kb1 = KLO + (int)(((long long)(NTF - KLO) * (bZ + 1)) / gZ);
    }
    const int NT = kb1 - kb0;
    const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + kb0) * SB;

    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SBS;
    if (tid < NST) {
        mbar_init(mb + tid * 8, C::PGK ? PG_FULLN : 1);   // claude-pfkv-h PGK: the producer's publishing warps
        if (C::PGK && PG_LDN && tid < PGD) mbar_init(mb + 128 + tid * 8, PG_LDN);   // claude-pfkv-h v3: staging loaded
        mbar_init(mb + NST * 8 + tid * 8, 128 * NC);
    }
    if (tid >= 64 && tid < 128)
        reinterpret_cast<unsigned*>(smem + NST * SBS + 256)[tid - 64] = 0x38383838u;   // e4m3 1.0
    for (int i = tid; i < NST * 256; i += blockDim.x)   // [lcp ngm] each slot's 1 KB ones group (N72's 9th N group)
        reinterpret_cast<unsigned*>(smem + (i >> 8) * SBS + 16384)[i & 255] = 0x38383838u;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (C::CQEE && tid == 32) *reinterpret_cast<volatile int*>(smem + NST * SBS + 248) = 0;   // claude-preftab-h C3-SKFE: done count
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
        if constexpr (C::PGK) {   // claude-pfkv-h KV-IN-FMHA7: the warpgroup gathers the paged cache itself
            static_assert(!C::PW && !C::INL, "PGK: producer warpgroup only");
            asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
            constexpr unsigned PGSO = (NST * SBS + 512 + (C::QSM ? 4 * 4096 : 0) + 1023) & ~1023u;
            pg_produce<NST>(sbase, mb, sbase + PGSO, kcg, vcg, ptg + (size_t)b * pts, pagelog, kb0, NT, len, kvh, pkst);
            return;
        }
        if constexpr (C::CQ) {   // claude-pfclaim-h CLAIMQ: warp 0 lane 0 feeds the ring from flagged KV-T tiles, warp 1 gathers
            static_assert(!C::PW && !C::INL && !C::PGK && SPLIT && !WIN, "CQ: split full attention, producer warpgroup");
            asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
            int* cqz = const_cast<int*>(seqg);   // CQ: [B * 2 claim counters | B * 2 * capblks tile flags], zeroed per call
            int* flg = cqz + gY + (size_t)bY * capblks;
            const int pw = tid >> 5;
            if (pw == 0) {
                if (tid == 0) {
                    int rdy = 0;
                    for (int kt = 0; kt < NT; kt++) {
                        const int ps = kt % NST, pr = kt / NST;
                        if constexpr (C::CQLA) {
                            if (kt >= rdy) rdy = kt + cq_scan(flg + kb0 + kt, NT - kt);
                        } else cq_wait(flg + kb0 + kt);
                        if (pr > 0) {
                            if (OPT & 1) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                            else mbar_wait(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                        }
                        mbar_expect_tx(mb + ps * 8, SB);
                        bulk_g2s(smem + LCP_SS(ps), src + (size_t)kt * SB, SB, mb + ps * 8);
                    }
                }
            } else if (pw == 1) {
                constexpr unsigned CQSO = (NST * SBS + 512 + (C::QSM ? 4 * 4096 : 0) + 1023) & ~1023u;
                const int S = gZ;
                const int NT0 = min(capblks, (min(ctx + QB, len) + 127) >> 7);   // the shortest q-tile's tiles (qs 0)
                const int NTL = min(capblks, (len + 127) >> 7);                   // every tile holding keys
                int M = 0;
                for (int z = 0; z < S; z++) M = max(M, cq_front(z + 1, S, NT0, NTL) - cq_front(z, S, NT0, NTL));
                int* ctr = cqz + bY;
                unsigned char* kvb = const_cast<unsigned char*>(kvt) + (size_t)bY * capblks * SB;
                const int* ptb = ptg + (size_t)b * pts;
                bool eek = true;   // claude-preftab-h C3-SKFE: false = this CTA's gatherer may stop once its consumers are done
                if constexpr (C::CQEE) {   // the group's highest-indexed static CTA (1-D: c = x + QT (y + Y z), c < Lt) drains the queue
                    static_assert(C::SKLW, "CQEE: the 1-D SK static grid only");
                    const int Lt1 = (int)gridDim.x, lz = (int)gX * ((int)bY + (int)gY * (S - 1));
                    const int last = lz + (int)gX - 1 < Lt1 ? lz + (int)gX - 1 : (lz < Lt1 ? Lt1 - 1 : (int)gX - 1 + (int)gX * ((int)bY + (int)gY * (S - 2)));
                    eek = (int)blockIdx.x == last;
                }
                for (;;) {
                    if constexpr (C::CQEE)
                        if (!eek && *reinterpret_cast<volatile int*>(smem + NST * SBS + 248) >= NC) break;   // claude-preftab-h C3-SKFE
                    int c = 0;
                    if ((tid & 31) == 0) c = atomicAdd(ctr, 1);
                    c = __shfl_sync(0xFFFFFFFFu, c, 0);
                    int z, i;
                    if constexpr (C::CQFM) {   // claude-cqgk-h CQ-FM: front-major past the heads (claims start at S * G, cq_head)
                        const int G = C::SKLW ? (gstride >> 5) : gstride;   // SKLW: gstride = G << 5 | S
                        const int u = c - S * G, n = M - G;
                        if (n <= 0 || u / n >= S) break;
                        z = u / n;
                        i = G + u % n;
                    } else {
                        z = c % S;
                        i = c / S;
                        if (i >= M) break;
                    }
                    const int blk = cq_front(z, S, NT0, NTL) + i;
                    if (blk >= cq_front(z + 1, S, NT0, NTL)) continue;
                    cq_gather<C::CQP>(sbase + CQSO, sbase + CQSO + CQ_IMG, kcg, vcg, ptb, pagelog, len, kvh, blk,
                              kvb + (size_t)blk * SB, flg + blk);
                }
            }
            return;
        }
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
    __half2 thr[2] = {__float2half2_rn((M_INIT + (8.75f - Cfg<OPT>::EOFF)) / qk2f), __float2half2_rn((M_INIT + (8.75f - Cfg<OPT>::EOFF)) / qk2f)};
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
                if (HOIST) issue_qk_x<OPT>(s, qf, dqa, dqk);
                else issue_qk(s, qf, sbase);
                wgmma_wait<0>();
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
            const size_t row = ((size_t)bZ * B * L + (size_t)b * L + tok) * 16 + kvh * 8 + h;
            __half* op = po + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __half2 o2 = __floats2half2_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<__half2*>(op + 8 * j) = o2;
            }
            if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
        }
    }
    if constexpr (C::CQ && C::CQEE)   // claude-preftab-h C3-SKFE: this warpgroup's epilogue is done (the gatherer stops at NC)
        if ((tid & 127) == 0) atomicAdd(reinterpret_cast<int*>(smem + NST * SBS + 248), 1);
}

// ft-prefill-rul0 PERSIST: block7 with the ring position g0 + kt (block7p); kt still indexes the item's keys
template <int NST, int WIN, long long OPT, int MASK = 1>
DINL void block7p(int kt, int g0, unsigned (&pkc)[16], unsigned (&pkn)[16], float (&acc)[36], float (&l)[2], float (&m)[2],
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
    float lblk[4];
    const unsigned sl = HOIST ? ((unsigned)(kt + g0) & (NST - 1)) : (unsigned)((kt + g0) % NST);
    const unsigned slp = HOIST ? ((unsigned)(kt + g0 - 1) & (NST - 1)) : (unsigned)((kt + g0 - 1) % NST);
    STAMP(0);
    if (!C::PREF || !rdy) mbar_wait(mb + sl * 8, HOIST ? (((unsigned)(kt + g0) / NST) & 1) : (((kt + g0) / NST) & 1));
    STAMP(1);
    if (PP) named_bar_sync(1 + cw, 256);
    STAMP(2);
    if (C::ABL & 16) {
#pragma unroll
        for (int j = 0; j < 32; j++) s[j] = qf[j & 7] + (unsigned)kt * 0x00010001u;
        fence_ubank(pkc);
#pragma unroll
    } else if (HOIST) {
        issue_qk_x<OPT>(s, qf, dqa, dqk + LCP_SL(sl));
        issue_pvl72_h<OPT>(acc, pkc, dpv + LCP_SL(slp));
    } else {
        issue_qk(s, qf, sbase + LCP_SS(sl));
        issue_pvl72_h<OPT>(acc, pkc, dpv + LCP_SL(slp));
    }
    if (PP) named_bar_arrive(1 + (cw + 1) % NC, 256);
    // the next stage's full barrier, tested now so the test latency hides under the QK wait
    if (C::PREF) rdy = mbar_test(mb + ((unsigned)(kt + g0 + 1) & (NST - 1)) * 8, ((unsigned)(kt + g0 + 1) / NST) & 1);
    STAMP(3);
    wgmma_wait<1>();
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

// ft-prefill-rul0 PERSIST (FMHA7-SPLIT #9447 bundle): fmha7's non-split windowed path as a persistent grid (see mk_pers.py)
template <int NST, int WIN, long long OPT>
__global__ void __launch_bounds__(Cfg<OPT>::THREADS, 1) fmha7p(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ lens,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float smqk_log2e, int B, int L, int capblks, int win,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps, int gx, int nitems)
{
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr int QB = 8 * NC;
    constexpr bool HOIST = C::HOIST;
    constexpr bool PP = C::PP;
    static_assert(HOIST && !C::INL && !C::PW && !C::PIPE && !C::DBP && !C::PEEL && !C::TRACE && !(C::ABL & 16) && !C::PIN,
                  "fmha7p carries the nc 3 / nc 4 builds' path only");
    const int tid = threadIdx.x;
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
    if (wg == 0) {   // the producer warpgroup: one thread streams every item's K / V tiles through the ring
        reg_dealloc_24();
        if (tid == 0) {
            int g0 = 0;
            for (int it = blockIdx.x; it < nitems; it += gridDim.x) {
                const int b = (it / gx) >> 1, kvh = (it / gx) & 1;
                const int qs = (gx - 1 - it % gx) * QB;
                const int len = lens[b];
                const int ctx = len - L;
                const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
                const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
                const int NT = NTF - KLO;
                const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + KLO) * SB;
                for (int kt = 0; kt < NT; kt++) {
                    const int gt = g0 + kt, ps = gt % NST, pr = gt / NST;
                    if (pr > 0) {
                        if (OPT & 1) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                        else mbar_wait(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                    }
                    mbar_expect_tx(mb + ps * 8, SB);
                    bulk_g2s(smem + LCP_SS(ps), src + (size_t)kt * SB, SB, mb + ps * 8);
                }
                g0 += NT;
            }
        }
        return;
    }
    if (NC == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else reg_alloc_160();
    const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0);   // [lcp u] warp-uniform -> UR
    const bool pthr = false;
    const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);   // [lcp u]
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;
    unsigned long long* tr = nullptr;
    const float qk2f = k_scale[0] * smqk_log2e;
    const __half2 qk2h2 = __float2half2_rn(qk2f);
    const float vs = v_scale[0];
    const unsigned long long dones = make_desc(sbase + NST * SBS + 256, 128, 128);
    const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16);
    const unsigned dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);   // [lcp ngm] LBO 128 B
    const unsigned qsm = sbase + NST * SBS + 512 + cw * 4096;
    const unsigned dqa = ((qsm >> 4) & 0x3FFF) | (64u << 16);
    const unsigned k32 = 32u + (unsigned)(__float_as_uint(qk2f) == 0x7FC00001u);
    Prod pd{0, 0, nullptr};
    int g0 = 0;
    for (int it = blockIdx.x; it < nitems; it += gridDim.x) {
        const int b = (it / gx) >> 1, kvh = (it / gx) & 1;
        const int qs = (gx - 1 - it % gx) * QB;
        const int len = lens[b];
        const int ctx = len - L;
        const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
        const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
        const int kb0 = KLO;
        const int NT = NTF - KLO;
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
        __half2 thr[2] = {__float2half2_rn((M_INIT + (8.75f - Cfg<OPT>::EOFF)) / qk2f), __float2half2_rn((M_INIT + (8.75f - Cfg<OPT>::EOFF)) / qk2f)};
        float acc[36];
#pragma unroll
        for (int i = 0; i < 36; i++) acc[i] = 0.f;
        unsigned pk[16];
        if (C::QSM) {
#pragma unroll
            for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
                for (int rr = 0; rr < 2; rr++)
#pragma unroll
                    for (int hk = 0; hk < 2; hk++) {
                        const unsigned qa = qsm + (2 * sl2 + hk) * 1024 + (wiw * 2 + rr) * 128 + h * 16 + 4 * t;
                        asm volatile("st.shared.u32 [%0], %1;" :: "r"(qa), "r"(qf[4 * sl2 + rr + 2 * hk]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            named_bar_sync(8 + cw, 128);
        }
        const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0);   // [lcp u] lens[b] is a load
        const int dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
        unsigned rdy = 0;
        if (NT > 0) {
            {
                unsigned s[32];
                const unsigned sl0 = (unsigned)g0 & (NST - 1);
                mbar_wait(mb + sl0 * 8, ((unsigned)g0 / NST) & 1);
                issue_qk_x<OPT>(s, qf, dqa, dqk + LCP_SL(sl0));
                wgmma_wait<0>();
                fence_ubank(s);
                const int j0 = kb0 << 7;
                softmax7<WIN, OPT>(s, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                                   WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
                softmax_cvt<OPT>(s, pk);
            }
            if (PP && NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
            for (int kt = 1; kt < NT; kt++)
                block7p<NST, WIN, OPT, 1>(kt, g0, pk, pk, acc, l, m, al, nmc, nmr, thr, qf, mb, cw, sbase, dqk, dpv, dones, kb0, dgt,
                                          lim, t, win, qk2f, qk2h2, tr, k32, rdy, pd, pthr, dqa);
            if (PP && NT > 1 && cw == 0) named_bar_sync(1, 256);
            const unsigned sll = (unsigned)(g0 + NT - 1) & (NST - 1);
            issue_pvl72_h<OPT>(acc, pk, dpv + LCP_SL(sll));
            wgmma_wait<0>();
            fence_fbank(acc);
            l[0] += acc[32];
            l[1] += acc[34];
            mbar_arrive(mb + NST * 8 + sll * 8);   // PERSIST: the item's last stage goes back to the producer
        }
        const float inv0 = vs / fmaxf(l[0], 1e-37f);
        const float inv1 = vs / fmaxf(l[1], 1e-37f);
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            if (tok >= L) continue;
            const float inv = rr ? inv1 : inv0;
            if (gate != nullptr) {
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
            } else {
                __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                              acc[4 * j + 2 * rr + 1] * inv);
                    *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
                }
            }
        }
        g0 += NT;
    }
}

static int g_bundle_gsm = 0;
static long long g_bundle_gsm_ran = 0;
static int g_zh_pers = 0;  // ft-prefill-rul0 ZH_PERS: 1 = the non-split windowed fmha7 runs as fmha7p (persistent)
static int g_zh_ilpdb = 1;  // okc-research ILPDB (#10708): 1 = the split full-attention fmha7 launches with no warpgroup ring (OPT bit 11) and, at nc 3, QSM (bit 23); 0 = the row's launch
static long long g_zh_ilpdb_ran[2] = {0, 0};  // okc-research ILPDB: split full-attention launches, [0] the row's / [1] ILPDB (the gate's served count)
#define PERS_MIN 4  // fmha7p only where a CTA runs >= PERS_MIN items

template <int NST, int SPLIT, int WIN, long long OPT>
static void launch_fmha7(dim3 grid, cudaStream_t stream,
                         const unsigned char* qp, const unsigned char* kp, __nv_bfloat16* op,
                         __half* pop, float2* pmp,
                         const int* lens, const float* ks, const float* vs,
                         float smqk, int B, int L, int capblks, int win,
                         const __nv_bfloat16* gate, int gstride, float ng_eps);
template <int NST, int WIN, long long OPT, int MODE>
__global__ void __launch_bounds__(Cfg<OPT>::THREADS, 1) fmha7p_ct(
    const unsigned char* __restrict__, const unsigned char* __restrict__,
    __nv_bfloat16* __restrict__, const int* __restrict__,
    const float* __restrict__, const float* __restrict__, float, int, int, int, int,
    const __nv_bfloat16* __restrict__, int, float, int, int);

template <int NST, int WIN, long long OPT>
static void launch_fmha7p(dim3 grid, cudaStream_t stream, const unsigned char* qp, const unsigned char* kp, __nv_bfloat16* op,
                          const int* lens, const float* ks, const float* vs, float smqk, int B, int L, int capblks, int win,
                          const __nv_bfloat16* gate, int gstride, float ng_eps) {
    // GSM-CT late: measured c5 family, exact row arithmetic; null-gate stays row.
    if constexpr (OPT == 4706010455LL) {
        if (g_bundle_gsm && gate != nullptr) {
            auto ct = fmha7p_ct<NST, WIN, OPT, 1>;
            static const int ct_nsm = [ct]() {
                cudaFuncSetAttribute(ct, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    NST * SBS + 512 + (Cfg<OPT>::QSM ? 4 * 4096 : 0) + 8 * Cfg<OPT>::NC * 1024);
                int dev = 0, count = 0;
                cudaGetDevice(&dev);
                cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev);
                return count;
            }();
            const int total = (int)(grid.x * grid.y);
            const int per_cta = (total + ct_nsm - 1) / ct_nsm;
            if (per_cta >= PERS_MIN) {
                const int blocks = (total + per_cta - 1) / per_cta;
                ++g_bundle_gsm_ran;
                ct<<<blocks, Cfg<OPT>::THREADS,
                    NST * SBS + 512 + (Cfg<OPT>::QSM ? 4 * 4096 : 0) + 8 * Cfg<OPT>::NC * 1024, stream>>>(
                    qp, kp, op, lens, ks, vs, smqk, B, L, capblks, win, gate, gstride, ng_eps, (int)grid.x, total);
                return;
            }
        }
    }
    auto fn = fmha7p<NST, WIN, OPT>;
    static int nsm = 0;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, NST * SBS + 512 + 4 * 4096);
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        set = true;
    }
    const int items = (int)(grid.x * grid.y), per = (items + nsm - 1) / nsm, G = (items + per - 1) / per;
    if (per < PERS_MIN) {  // too few items per CTA to pay (c2: 2, #9533): fmha7's own launch, unchanged
        launch_fmha7<NST, 0, WIN, OPT>(grid, stream, qp, kp, op, nullptr, nullptr, lens, ks, vs, smqk, B, L, capblks, win, gate, gstride, ng_eps);
        return;
    }
    fn<<<G, Cfg<OPT>::THREADS, NST * SBS + 512 + (Cfg<OPT>::QSM ? 4 * 4096 : 0), stream>>>(qp, kp, op, lens, ks, vs, smqk, B, L, capblks,
                                                                                         win, gate, gstride, ng_eps, (int)grid.x, items);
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
                                                                                           gate, gstride, ng_eps, nullptr, nullptr, nullptr, 0, 0, nullptr);
}

template <long long OPT>
static void run_fmha7(dim3 grid, cudaStream_t st, const unsigned char* qp, const unsigned char* kp,
                      __nv_bfloat16* op, __half* pop, float2* pmp, const int* lp, const float* ks,
                      const float* vsp, float smqk, int B, int L, int capblks, int S, int win,
                      const __nv_bfloat16* gate = nullptr, int gstride = 0, float ng_eps = 0.f) {
    if (S <= 1) {
#if !PG_NOWIN
        if (win > 0 && g_zh_pers) launch_fmha7p<8, 1, OPT>(grid, st, qp, kp, op, lp, ks, vsp, smqk, B, L, capblks, win, gate, gstride, ng_eps);  // ft-prefill-rul0 PERSIST
        else if (win > 0) launch_fmha7<8, 0, 1, OPT>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, win, gate, gstride, ng_eps);
        else
#endif
        launch_fmha7<8, 0, 0, OPT>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, 0, gate, gstride, ng_eps);
    } else {
#if !PG_NOWIN
        if (win > 0) launch_fmha7<8, 1, 1, OPT>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, win, nullptr, 0, 0.f);
        else
#endif
        if (g_zh_ilpdb) {  // okc-research ILPDB (#10708): no warpgroup ring + QSM at nc 3; the same wgmmas on the same operands, bitwise == the row's launch
            launch_fmha7<8, 1, 0, OPT | 2048LL | (Cfg<OPT>::NC == 3 ? (1LL << 23) : 0LL)>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, 0, nullptr, 0, 0.f);
            g_zh_ilpdb_ran[1]++;
        } else {
            launch_fmha7<8, 1, 0, OPT>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, 0, nullptr, 0, 0.f);
            g_zh_ilpdb_ran[0]++;
        }
    }
}


// claude-pfkv-h KV-IN-FMHA7: the split full-attention fmha7 (ILPDB form) with the paged producer (OPT bit 34)
template <int NST, int WIN, long long OPT>
static void launch_fmha7g(dim3 grid, cudaStream_t stream, const unsigned char* qp, __half* pop, float2* pmp,
                          const int* lens, const float* ks, const float* vs, float smqk, int B, int L, int capblks, int win,
                          const unsigned char* kcg, const unsigned char* vcg, const int* ptg, int pts, int pagelog,
                          const int* seqg) {
    auto fn = fmha7<NST, 1, WIN, OPT>;
    constexpr int SMEM = ((NST * SBS + 512 + (Cfg<OPT>::QSM ? 4 * 4096 : 0) + 1023) & ~1023) + PGD * PG_STG;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        set = true;
    }
    fn<<<grid, Cfg<OPT>::THREADS, SMEM, stream>>>(qp, nullptr, nullptr, pop, pmp, lens, ks, vs, smqk, B, L, capblks, win,
                                                  nullptr, 0, 0.f, kcg, vcg, ptg, pts, pagelog, seqg);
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
// claude-pfclaim2-h-sk SK-LASTWAVE: SKQB > 0 (the CTA's tokens) = a tail row (its layer S - 1 index x + QT y >= skr0, x = QT - 1 -
// tok / SKQB) also merges slots S and S + 1, reading po only where l > 0 (an empty slot's po is never written)
template <int SKQB = 0>
__global__ void __launch_bounds__(256) combine_ng(
    const __half* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int S,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps, int skr0 = 0, int skl = 1, int skqt = 1, int skx = 2,
    int skilp = 0)   // claude-preftab-h CMBILP: 1 = the slot loops in batches of 8 loads; 2 = CMB2, one round of loads (SKQB > 0 only)
{
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    const bool live = row < rows;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    uint4 gv = make_uint4(0u, 0u, 0u, 0u);   // claude-preftab-h FCMB: the gate slice loads at entry (used after the norm)
    if (live) gv = *reinterpret_cast<const uint4*>(gate + (size_t)(row >> 4) * gstride + (row & 15) * 64 + c * 8);
    if (live) {
        int SS = S;
        if constexpr (SKQB > 0) {
            const int tk = row >> 4, bb = tk / skl;
            if (skqt - 1 - (tk - bb * skl) / SKQB + skqt * (2 * bb + ((row >> 3) & 1)) >= skr0) SS = S + skx;   // claude-cqgk-h C1-SK4: skx extra slots
        }
        float M = M_INIT;
        if (SS <= 4 && !(SKQB > 0 && skilp == 1)) {   // claude-preftab-h FCMB: <= 4 slots, one round of loads, same max / order / skips
            float2 ml4[4];
            uint4 v4[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                ml4[i] = i < SS ? pml[(size_t)i * rows + row] : make_float2(M_INIT, 0.f);
                v4[i] = i < SS ? *reinterpret_cast<const uint4*>(po + ((size_t)i * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) M = fmaxf(M, ml4[i].x);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if (!(i < SS && !(SKQB > 0 && i >= S && ml4[i].y == 0.f))) continue;
                const float w = ml4[i].y * exp2f(ml4[i].x - M);
                wsum += w;
                const unsigned vv[4] = {v4[i].x, v4[i].y, v4[i].z, v4[i].w};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float2 f = __half22float2(u32h2(vv[k]));
                    a[2 * k] += w * f.x;
                    a[2 * k + 1] += w * f.y;
                }
            }
        } else if (SKQB > 0 && skilp == 2 && SS <= 16) {   // claude-preftab-h CMB2: one round of loads (pml + po of every slot), same max / order / skips
            float2 ml[16];
            uint4 vq[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                ml[i] = i < SS ? pml[(size_t)i * rows + row] : make_float2(M_INIT, 0.f);
                vq[i] = i < SS ? *reinterpret_cast<const uint4*>(po + ((size_t)i * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int i = 0; i < 16; i++) M = fmaxf(M, ml[i].x);
#pragma unroll
            for (int i = 0; i < 16; i++) {
                if (!(i < SS && !(i >= S && ml[i].y == 0.f))) continue;
                const float w = ml[i].y * exp2f(ml[i].x - M);
                wsum += w;
                const unsigned vv[4] = {vq[i].x, vq[i].y, vq[i].z, vq[i].w};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float2 f = __half22float2(u32h2(vv[k]));
                    a[2 * k] += w * f.x;
                    a[2 * k + 1] += w * f.y;
                }
            }
        } else if (SKQB > 0 && skilp) {   // claude-preftab-h CMBILP: 8 slots' loads in flight, the loop's max / merge order and skips unchanged
            for (int s0 = 0; s0 < SS; s0 += 8) {
                float mx8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) mx8[i] = s0 + i < SS ? pml[(size_t)(s0 + i) * rows + row].x : M_INIT;
#pragma unroll
                for (int i = 0; i < 8; i++) M = fmaxf(M, mx8[i]);
            }
            for (int s0 = 0; s0 < SS; s0 += 8) {
                float2 ml8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) ml8[i] = s0 + i < SS ? pml[(size_t)(s0 + i) * rows + row] : make_float2(M_INIT, 0.f);
                uint4 v8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const bool ok = s0 + i < SS && !(s0 + i >= S && ml8[i].y == 0.f);
                    v8[i] = ok ? *reinterpret_cast<const uint4*>(po + ((size_t)(s0 + i) * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (!(s0 + i < SS && !(s0 + i >= S && ml8[i].y == 0.f))) continue;
                    const float w = ml8[i].y * exp2f(ml8[i].x - M);
                    wsum += w;
                    const unsigned vv[4] = {v8[i].x, v8[i].y, v8[i].z, v8[i].w};
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float2 f = __half22float2(u32h2(vv[k]));
                        a[2 * k] += w * f.x;
                        a[2 * k + 1] += w * f.y;
                    }
                }
            }
        } else
        for (int s = 0; s < SS; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
        if (!(SKQB > 0 && skilp) && !(SS <= 4))   // claude-preftab-h FCMB: rows with <= 4 slots merged above
        for (int s = 0; s < SS; s++) {
            const float2 ml = pml[(size_t)s * rows + row];
            if (SKQB > 0 && s >= S && ml.y == 0.f) continue;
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
    // claude-preftab-h FCMB: gv was loaded at entry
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

template <int NS>
__global__ void __launch_bounds__(256) combine_ng_fs(
    const __half* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int unused_S,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps, int skr0 = 0, int skl = 1, int skqt = 1, int skx = 2,
    int skilp = 0)   // claude-preftab-h CMBILP: 1 = the slot loops in batches of 8 loads; 2 = CMB2, one round of loads (SKQB > 0 only)
{
    constexpr int SKQB = 0, S = NS;
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    const bool live = row < rows;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    uint4 gv = make_uint4(0u, 0u, 0u, 0u);   // claude-preftab-h FCMB: the gate slice loads at entry (used after the norm)
    if (live) gv = *reinterpret_cast<const uint4*>(gate + (size_t)(row >> 4) * gstride + (row & 15) * 64 + c * 8);
    if (live) {
        int SS = S;
        if constexpr (SKQB > 0) {
            const int tk = row >> 4, bb = tk / skl;
            if (skqt - 1 - (tk - bb * skl) / SKQB + skqt * (2 * bb + ((row >> 3) & 1)) >= skr0) SS = S + skx;   // claude-cqgk-h C1-SK4: skx extra slots
        }
        float M = M_INIT;
        if (SS <= 4 && !(SKQB > 0 && skilp == 1)) {   // claude-preftab-h FCMB: <= 4 slots, one round of loads, same max / order / skips
            float2 ml4[4];
            uint4 v4[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                ml4[i] = i < SS ? pml[(size_t)i * rows + row] : make_float2(M_INIT, 0.f);
                v4[i] = i < SS ? *reinterpret_cast<const uint4*>(po + ((size_t)i * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) M = fmaxf(M, ml4[i].x);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if (!(i < SS && !(SKQB > 0 && i >= S && ml4[i].y == 0.f))) continue;
                const float w = ml4[i].y * exp2f(ml4[i].x - M);
                wsum += w;
                const unsigned vv[4] = {v4[i].x, v4[i].y, v4[i].z, v4[i].w};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float2 f = __half22float2(u32h2(vv[k]));
                    a[2 * k] += w * f.x;
                    a[2 * k + 1] += w * f.y;
                }
            }
        } else if (SKQB > 0 && skilp == 2 && SS <= 16) {   // claude-preftab-h CMB2: one round of loads (pml + po of every slot), same max / order / skips
            float2 ml[16];
            uint4 vq[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                ml[i] = i < SS ? pml[(size_t)i * rows + row] : make_float2(M_INIT, 0.f);
                vq[i] = i < SS ? *reinterpret_cast<const uint4*>(po + ((size_t)i * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int i = 0; i < 16; i++) M = fmaxf(M, ml[i].x);
#pragma unroll
            for (int i = 0; i < 16; i++) {
                if (!(i < SS && !(i >= S && ml[i].y == 0.f))) continue;
                const float w = ml[i].y * exp2f(ml[i].x - M);
                wsum += w;
                const unsigned vv[4] = {vq[i].x, vq[i].y, vq[i].z, vq[i].w};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float2 f = __half22float2(u32h2(vv[k]));
                    a[2 * k] += w * f.x;
                    a[2 * k + 1] += w * f.y;
                }
            }
        } else if (SKQB > 0 && skilp) {   // claude-preftab-h CMBILP: 8 slots' loads in flight, the loop's max / merge order and skips unchanged
            for (int s0 = 0; s0 < SS; s0 += 8) {
                float mx8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) mx8[i] = s0 + i < SS ? pml[(size_t)(s0 + i) * rows + row].x : M_INIT;
#pragma unroll
                for (int i = 0; i < 8; i++) M = fmaxf(M, mx8[i]);
            }
            for (int s0 = 0; s0 < SS; s0 += 8) {
                float2 ml8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) ml8[i] = s0 + i < SS ? pml[(size_t)(s0 + i) * rows + row] : make_float2(M_INIT, 0.f);
                uint4 v8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const bool ok = s0 + i < SS && !(s0 + i >= S && ml8[i].y == 0.f);
                    v8[i] = ok ? *reinterpret_cast<const uint4*>(po + ((size_t)(s0 + i) * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (!(s0 + i < SS && !(s0 + i >= S && ml8[i].y == 0.f))) continue;
                    const float w = ml8[i].y * exp2f(ml8[i].x - M);
                    wsum += w;
                    const unsigned vv[4] = {v8[i].x, v8[i].y, v8[i].z, v8[i].w};
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float2 f = __half22float2(u32h2(vv[k]));
                        a[2 * k] += w * f.x;
                        a[2 * k + 1] += w * f.y;
                    }
                }
            }
        } else
        for (int s = 0; s < SS; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
        if (!(SKQB > 0 && skilp) && !(SS <= 4))   // claude-preftab-h FCMB: rows with <= 4 slots merged above
        for (int s = 0; s < SS; s++) {
            const float2 ml = pml[(size_t)s * rows + row];
            if (SKQB > 0 && s >= S && ml.y == 0.f) continue;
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
    // claude-preftab-h FCMB: gv was loaded at entry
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

// CMBSTATIC: specialization changes no split plan, data, arithmetic, or launch dimensions.
static int g_pf_cspec = 0;
static long long g_pf_cspec_ran = 0;
static int g_pf_cspec_last = 0;
static void launch_combine_fs(cudaStream_t st, const __half* po, const float2* pml,
    __nv_bfloat16* out, int rows, int S, const __nv_bfloat16* gate, int gstride, float ng_eps) {
    const int blocks = (rows * 8 + 255) / 256;
    if (g_pf_cspec && S >= 2 && S <= 4) {
        ++g_pf_cspec_ran;
        g_pf_cspec_last = S;
        if (S == 2) combine_ng_fs<2><<<blocks, 256, 0, st>>>(po, pml, out, rows, S, gate, gstride, ng_eps);
        else if (S == 3) combine_ng_fs<3><<<blocks, 256, 0, st>>>(po, pml, out, rows, S, gate, gstride, ng_eps);
        else combine_ng_fs<4><<<blocks, 256, 0, st>>>(po, pml, out, rows, S, gate, gstride, ng_eps);
    } else combine_ng<<<blocks, 256, 0, st>>>(po, pml, out, rows, S, gate, gstride, ng_eps);
}
// claude-preftab-h COCC2: combine_ng copy without the CMB2 branch (cv1: 80 regs, 3 CTAs / SM) for split calls without the C1-LW tail
template <int SKQB = 0>
__global__ void __launch_bounds__(256) combine_ng_cv1(
    const __half* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int S,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps, int skr0 = 0, int skl = 1, int skqt = 1, int skx = 2,
    int skilp = 0)   // claude-preftab-h CMBILP: 1 = the slot loops in batches of 8 loads; 2 = CMB2, one round of loads (SKQB > 0 only)
{
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    const bool live = row < rows;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    uint4 gv = make_uint4(0u, 0u, 0u, 0u);   // claude-preftab-h FCMB: the gate slice loads at entry (used after the norm)
    if (live) gv = *reinterpret_cast<const uint4*>(gate + (size_t)(row >> 4) * gstride + (row & 15) * 64 + c * 8);
    if (live) {
        int SS = S;
        if constexpr (SKQB > 0) {
            const int tk = row >> 4, bb = tk / skl;
            if (skqt - 1 - (tk - bb * skl) / SKQB + skqt * (2 * bb + ((row >> 3) & 1)) >= skr0) SS = S + skx;   // claude-cqgk-h C1-SK4: skx extra slots
        }
        float M = M_INIT;
        if (SS <= 4 && !(SKQB > 0 && skilp == 1)) {   // claude-preftab-h FCMB: <= 4 slots, one round of loads, same max / order / skips
            float2 ml4[4];
            uint4 v4[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                ml4[i] = i < SS ? pml[(size_t)i * rows + row] : make_float2(M_INIT, 0.f);
                v4[i] = i < SS ? *reinterpret_cast<const uint4*>(po + ((size_t)i * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) M = fmaxf(M, ml4[i].x);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if (!(i < SS && !(SKQB > 0 && i >= S && ml4[i].y == 0.f))) continue;
                const float w = ml4[i].y * exp2f(ml4[i].x - M);
                wsum += w;
                const unsigned vv[4] = {v4[i].x, v4[i].y, v4[i].z, v4[i].w};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float2 f = __half22float2(u32h2(vv[k]));
                    a[2 * k] += w * f.x;
                    a[2 * k + 1] += w * f.y;
                }
            }
        } else if (false && SKQB > 0 && skilp == 2 && SS <= 16) {   // claude-preftab-h CMB2: one round of loads (pml + po of every slot), same max / order / skips
            float2 ml[16];
            uint4 vq[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                ml[i] = i < SS ? pml[(size_t)i * rows + row] : make_float2(M_INIT, 0.f);
                vq[i] = i < SS ? *reinterpret_cast<const uint4*>(po + ((size_t)i * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int i = 0; i < 16; i++) M = fmaxf(M, ml[i].x);
#pragma unroll
            for (int i = 0; i < 16; i++) {
                if (!(i < SS && !(i >= S && ml[i].y == 0.f))) continue;
                const float w = ml[i].y * exp2f(ml[i].x - M);
                wsum += w;
                const unsigned vv[4] = {vq[i].x, vq[i].y, vq[i].z, vq[i].w};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float2 f = __half22float2(u32h2(vv[k]));
                    a[2 * k] += w * f.x;
                    a[2 * k + 1] += w * f.y;
                }
            }
        } else if (SKQB > 0 && skilp) {   // claude-preftab-h CMBILP: 8 slots' loads in flight, the loop's max / merge order and skips unchanged
            for (int s0 = 0; s0 < SS; s0 += 8) {
                float mx8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) mx8[i] = s0 + i < SS ? pml[(size_t)(s0 + i) * rows + row].x : M_INIT;
#pragma unroll
                for (int i = 0; i < 8; i++) M = fmaxf(M, mx8[i]);
            }
            for (int s0 = 0; s0 < SS; s0 += 8) {
                float2 ml8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) ml8[i] = s0 + i < SS ? pml[(size_t)(s0 + i) * rows + row] : make_float2(M_INIT, 0.f);
                uint4 v8[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const bool ok = s0 + i < SS && !(s0 + i >= S && ml8[i].y == 0.f);
                    v8[i] = ok ? *reinterpret_cast<const uint4*>(po + ((size_t)(s0 + i) * rows + row) * 64 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (!(s0 + i < SS && !(s0 + i >= S && ml8[i].y == 0.f))) continue;
                    const float w = ml8[i].y * exp2f(ml8[i].x - M);
                    wsum += w;
                    const unsigned vv[4] = {v8[i].x, v8[i].y, v8[i].z, v8[i].w};
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float2 f = __half22float2(u32h2(vv[k]));
                        a[2 * k] += w * f.x;
                        a[2 * k + 1] += w * f.y;
                    }
                }
            }
        } else
        for (int s = 0; s < SS; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
        if (!(SKQB > 0 && skilp) && !(SS <= 4))   // claude-preftab-h FCMB: rows with <= 4 slots merged above
        for (int s = 0; s < SS; s++) {
            const float2 ml = pml[(size_t)s * rows + row];
            if (SKQB > 0 && s >= S && ml.y == 0.f) continue;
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
    // claude-preftab-h FCMB: gv was loaded at entry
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

// claude-pfdense2-h GATHER-XY: gather_kp with x and y swapped
__global__ void __launch_bounds__(256) gather_kp_xy(
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt, const int* __restrict__ lens, const int* __restrict__ seq,
    int* __restrict__ lens_out, int pt_stride, int pagelog, int capblks, int L, int win)
{
    __shared__ __align__(16) unsigned char sv[128 * 68];
    const int b = blockIdx.x >> 1, kvh = blockIdx.x & 1;
    const int blk = blockIdx.y;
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

// claude-pfclaim-h CLAIMQ HEAD: gather_kp's exact bytes for the first G tiles of each split front, so fmha7 starts on ready
// tiles (its queues start past them); flags those tiles, zeroes the rest of the control buffer. fmha7's launch is a full
// dependency on this kernel, so plain stores are enough. Grid (G, B * 2, S).
__global__ void __launch_bounds__(256) cq_head(
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt, const int* __restrict__ lens, int* __restrict__ cqz,
    int pt_stride, int pagelog, int capblks, int L, int QB)
{
    __shared__ __align__(16) unsigned char sv[128 * 68];
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int G = gridDim.x, S = gridDim.z, z = blockIdx.z;
    const int len = lens[b];
    const int NT0 = min(capblks, (min(len - L + QB, len) + 127) >> 7), NTL = min(capblks, (len + 127) >> 7);
    const int f0 = (NT0 * z) / S, f1 = z + 1 >= S ? NTL : (NT0 * (z + 1)) / S;
    const int blk = f0 + blockIdx.x;
    const int tid = threadIdx.x;
    int* flg = cqz + gridDim.y + (size_t)blockIdx.y * capblks;
    if (blockIdx.x == 0 && z == 0 && tid == 0) cqz[blockIdx.y] = S * G;   // the queue starts past the heads
    if (blockIdx.x == G - 1)
        for (int t = f0 + G + tid; t < f1; t += 256) flg[t] = 0;          // the rest of this front's flags
    if (blk >= f1) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        return;
    }
    if (tid == 0) flg[blk] = 1;
    const bool old_blk = (blk << 7) + 127 < len - L;
    unsigned char* tile = kvt + ((size_t)blockIdx.y * capblks + blk) * SB;
    long rowb[2]; bool val[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2;
        const int pos = (blk << 7) + key;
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

// claude-pfkv-h KV-IN-FMHA7: split full attention straight from the paged cache (no gatherp / KV-T), then combine_ng
void zh_fmha_pg(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                torch::Tensor out, torch::Tensor po, torch::Tensor pml, torch::Tensor lens, torch::Tensor k_scale,
                torch::Tensor v_scale, double smqk_log2e, int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps, int64_t pt_stride, int64_t pagelog,
                torch::Tensor seq, int64_t win) {
  TORCH_CHECK(S > 1, "zh_fmha_pg: split attention only");
  dim3 grid3((L + 23) / 24, B * 2, S), grid4((L + 31) / 32, B * 2, S);
  auto st = at::cuda::getCurrentCUDAStream();
  auto qp = reinterpret_cast<const unsigned char*>(q.data_ptr());
  auto pop = reinterpret_cast<__half*>(po.data_ptr());
  auto pmp = reinterpret_cast<float2*>(pml.data_ptr());
  const int* lp = lens.data_ptr<int>();
  const float *ks = k_scale.data_ptr<float>(), *vsp = v_scale.data_ptr<float>();
  auto kcg = reinterpret_cast<const unsigned char*>(k_cache.data_ptr());
  auto vcg = reinterpret_cast<const unsigned char*>(v_cache.data_ptr());
  const int* ptg = page_table.data_ptr<int>();
  const int* sq = win > 0 ? seq.data_ptr<int>() : nullptr;
  // the row's launches: full = the ILPDB form (no warpgroup ring, QSM at nc 3); window = the plain split form
  if (win > 0 && nc == 4)
    pgfa::launch_fmha7g<8, 1, PFMHA_OPT4 | (1LL << 34)>(grid4, st, qp, pop, pmp, lp, ks, vsp, (float)smqk_log2e,
        (int)B, (int)L, (int)capblks, (int)win, kcg, vcg, ptg, (int)pt_stride, (int)pagelog, sq);
  else if (win > 0)
    pgfa::launch_fmha7g<8, 1, PFMHA_OPT3 | (1LL << 34)>(grid3, st, qp, pop, pmp, lp, ks, vsp, (float)smqk_log2e,
        (int)B, (int)L, (int)capblks, (int)win, kcg, vcg, ptg, (int)pt_stride, (int)pagelog, sq);
  else if (nc == 4)
    pgfa::launch_fmha7g<8, 0, PFMHA_OPT4 | 2048LL | (1LL << 34)>(grid4, st, qp, pop, pmp, lp, ks, vsp, (float)smqk_log2e,
        (int)B, (int)L, (int)capblks, 0, kcg, vcg, ptg, (int)pt_stride, (int)pagelog, nullptr);
  else
    pgfa::launch_fmha7g<8, 0, PFMHA_OPT3 | 2048LL | (1LL << 23) | (1LL << 34)>(grid3, st, qp, pop, pmp, lp, ks, vsp,
        (float)smqk_log2e, (int)B, (int)L, (int)capblks, 0, kcg, vcg, ptg, (int)pt_stride, (int)pagelog, nullptr);
  const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  const int rows = (int)(B * L * 16);
  pgfa::launch_combine_fs(st,
      reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, (int)S, gp, (int)gstride, (float)ng_eps);
}

void zh_cq_head(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table, torch::Tensor lens,
                torch::Tensor cqz, int64_t pt_stride, int64_t pagelog, int64_t capblks, int64_t B, int64_t L, int64_t S, int64_t nc,
                int64_t G, int64_t pdl) {
    TORCH_CHECK(cqz.numel() >= B * 2 * (capblks + 1), "zh_cq_head: control buffer too small");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)G, (unsigned)(B * 2), (unsigned)S); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, pfg::cq_head,
        reinterpret_cast<const unsigned char*>(k_cache.data_ptr()),
        reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
        reinterpret_cast<unsigned char*>(kvt.data_ptr()),
        (const int*)page_table.data_ptr<int>(), (const int*)lens.data_ptr<int>(), cqz.data_ptr<int>(),
        (int)pt_stride, (int)pagelog, (int)capblks, (int)L, (int)(8 * nc));
}

// claude-pfclaim-h CLAIMQ: split full attention, the ILPDB launch + OPT bit 35 (claim-queue gather), then combine_ng
template <long long OPT>
static void launch_fmha7cq(dim3 grid, cudaStream_t stream, const unsigned char* qp, const unsigned char* kp, __half* pop,
                           float2* pmp, const int* lens, const float* ks, const float* vs, float smqk, int B, int L,
                           int capblks, const unsigned char* kcg, const unsigned char* vcg, const int* ptg, int pts,
                           int pagelog, int* cqz, bool small, int gs) {   // claude-pfclaim2-h-sk: gs = Lt << 5 | S (SKLW)
    auto fn = pgfa::fmha7<8, 1, 0, OPT>;
    constexpr int SMEM = ((8 * pgfa::SBS + 512 + (pgfa::Cfg<OPT>::QSM ? 4 * 4096 : 0) + 1023) & ~1023) + pgfa::CQ_IMG + pgfa::PG_STG;
    const int smem = small ? SMEM - pgfa::CQ_IMG - pgfa::PG_STG : SMEM;   // small: only when nothing is gathered (decomposition)
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        set = true;
    }
    fn<<<grid, pgfa::Cfg<OPT>::THREADS, smem, stream>>>(qp, kp, nullptr, pop, pmp, lens, ks, vs, smqk, B, L, capblks, 0,
                                                        nullptr, gs, 0.f, kcg, vcg, ptg, pts, pagelog, cqz);
}

// claude-pfclaim2-h-sk SK-LASTWAVE: the tail grid (nk CTAs), programmatic stream serialization after the static fmha7 launch
template <long long OPT>
static void launch_fmha7sk(int nk, cudaStream_t stream, const unsigned char* qp, const unsigned char* kp, __half* pop, float2* pmp,
                           const int* lens, const float* ks, const float* vs, float smqk, int B, int L, int capblks, int* cqz, int gs, bool pdl = true) {
    auto fn = pgfa::fmha7sk<8, OPT>;
    constexpr int SMEM = ((8 * pgfa::SBS + 512 + (pgfa::Cfg<OPT>::QSM ? 4 * 4096 : 0) + 1023) & ~1023) + 1024;   // + the plan
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        set = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(nk); cfg.blockDim = dim3(pgfa::Cfg<OPT>::THREADS); cfg.dynamicSmemBytes = SMEM; cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;   // claude-cqgk-h C1-SK4: plain after gather_kp
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fn, qp, kp, pop, pmp, lens, ks, vs, smqk, B, L, capblks, gs, (const int*)cqz);
}

void zh_fmha_cq(torch::Tensor q, torch::Tensor kvt, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                torch::Tensor out, torch::Tensor po, torch::Tensor pml, torch::Tensor lens, torch::Tensor k_scale,
                torch::Tensor v_scale, double smqk_log2e, int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps, int64_t pt_stride, int64_t pagelog, torch::Tensor cqz, int64_t par) {
  TORCH_CHECK(S > 1 || (par & 512), "zh_fmha_cq: split attention only (S 1: C1-SK4)");
  TORCH_CHECK(cqz.numel() >= B * 2 * (capblks + 1), "zh_fmha_cq: control buffer too small");
  dim3 grid3((L + 23) / 24, B * 2, S), grid4((L + 31) / 32, B * 2, S);
  auto st = at::cuda::getCurrentCUDAStream();
  auto qp = reinterpret_cast<const unsigned char*>(q.data_ptr());
  auto kp = reinterpret_cast<const unsigned char*>(kvt.data_ptr());
  auto pop = reinterpret_cast<__half*>(po.data_ptr());
  auto pmp = reinterpret_cast<float2*>(pml.data_ptr());
  const int* lp = lens.data_ptr<int>();
  const float *ks = k_scale.data_ptr<float>(), *vsp = v_scale.data_ptr<float>();
  auto kcg = reinterpret_cast<const unsigned char*>(k_cache.data_ptr());
  auto vcg = reinterpret_cast<const unsigned char*>(v_cache.data_ptr());
  const int* ptg = page_table.data_ptr<int>();
  int* cz = cqz.data_ptr<int>();
  // the shipped CQ form (claude-pfclaim-h #5903 / #5963: serial page loads + cq_head); par is the decomposition's and must be 0
  TORCH_CHECK((par & ~(3840LL | (31LL << 12) | (7LL << 17) | (63LL << 20) | (15LL << 26) | (3LL << 30))) == 0, "zh_fmha_cq: this file builds only the shipped form (+ par bit 8 = SK-LASTWAVE, bit 9 = C1-SK4, bit 10 = C1-LW, bits 12-16 its extra slots, bit 11 = C1-LW2's aligned plan)");
  const int lwx = (par & 1024) ? (int)((par >> 12) & 31) : 0;   // claude-preftab-h C1-LW: one full wave + a partial one, lwx tail slots
  TORCH_CHECK(!(par & 1024) || ((par & 256) && lwx >= 2), "zh_fmha_cq: C1-LW needs par bit 8 and >= 2 extra slots");
  // claude-pfclaim2-h-sk SK-LASTWAVE (par bit 8, nc 4): a grid of >= 2 full waves + a partial one inside the last split layer runs as
  // Lt static CTAs (1-D grid) + a PDL tail grid of nsm CTAs (the tail plan holds <= 160 segments; po / pml carry S + 2 slots)
  static int nsm = 0;
  if (nsm == 0) {
    int dv = 0;
    cudaGetDevice(&dv);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dv);
  }
  const int QT = (int)((L + 31) / 32), YQ = QT * 2 * (int)B, n = YQ * (int)S, Lt = n / nsm * nsm;
  const int skx = lwx > 0 ? lwx : 2;   // claude-preftab-h C1-LW: the tail's extra slots
  const bool sk = (par & 256) && nc == 4 && n > (lwx > 0 ? 1 : 2) * nsm && Lt < n && n - Lt <= YQ && nsm <= 160 &&
                  po.numel() >= (S + skx) * B * L * 16 * 64 && pml.numel() >= (S + skx) * B * L * 16 * 2;
  TORCH_CHECK(!(par & 1024) || sk, "zh_fmha_cq: C1-LW asked for a grid it does not fit");
  // claude-cqgk-h C1-SK4 (par bit 9): <= nsm nc 4 items at S 1 run as nsm stream-K tail CTAs (Lt 0, 4 slots), after gather_kp
  const bool c1sk = (par & 512) && nc == 4 && S == 1 && YQ <= nsm && nsm <= 160 &&
                    po.numel() >= 4 * B * L * 16 * 64 && pml.numel() >= 4 * B * L * 16 * 2;
  TORCH_CHECK(!(par & 512) || c1sk, "zh_fmha_cq: C1-SK4 needs nc 4, S 1, <= nsm items and 4 po / pml slots");
  if (c1sk)
    launch_fmha7sk<PFMHA_OPT4 | 2048LL | (1LL << 35) | (1LL << 45)>(nsm, st, qp, kp, pop, pmp, lp, ks, vsp, (float)smqk_log2e,
        (int)B, (int)L, (int)capblks, cz, 1, false);
  else if (sk) {
    // claude-preftab-h C3-SKFE (par bit 25, c3's SK grid only, never C1-LW's): CQ-FM + early-exit gatherers, gstride = G << 5 | S
    const int feG = (int)((par >> 20) & 31);
    if ((par & (1LL << 25)) && lwx == 0 && feG > 0)
      launch_fmha7cq<PFMHA_OPT4 | 2048LL | (1LL << 35) | (1LL << 45) | (1LL << 47) | (1LL << 49)>(dim3(Lt), st, qp, kp, pop, pmp, lp, ks, vsp,
          (float)smqk_log2e, (int)B, (int)L, (int)capblks, kcg, vcg, ptg, (int)pt_stride, (int)pagelog, cz, false, (feG << 5) | (int)S);
    else
    launch_fmha7cq<PFMHA_OPT4 | 2048LL | (1LL << 35) | (1LL << 45)>(dim3(Lt), st, qp, kp, pop, pmp, lp, ks, vsp,
        (float)smqk_log2e, (int)B, (int)L, (int)capblks, kcg, vcg, ptg, (int)pt_stride, (int)pagelog, cz, false, (Lt << 5) | (int)S);
    launch_fmha7sk<PFMHA_OPT4 | 2048LL | (1LL << 35) | (1LL << 45)>(nsm, st, qp, kp, pop, pmp, lp, ks, vsp, (float)smqk_log2e,
        (int)B, (int)L, (int)capblks, cz, (lwx << 24) | ((lwx > 0 && (par & 2048)) ? (1 << 23) : 0) | ((lwx > 0 && (par & 2048) && (par & (1LL << 18))) ? (1 << 22) : 0) | (lwx == 0 ? (int)((par >> 26) & 15) << 18 : 0) | (Lt << 5) | (int)S);   // claude-preftab-h C1-LW: lwx in bits 24+; C1-LW2: bit 23 = the aligned plan
  } else if (nc == 4)
    launch_fmha7cq<PFMHA_OPT4 | 2048LL | (1LL << 35)>(grid4, st, qp, kp, pop, pmp, lp, ks, vsp, (float)smqk_log2e, (int)B, (int)L,
        (int)capblks, kcg, vcg, ptg, (int)pt_stride, (int)pagelog, cz, false, 0);
  else
    launch_fmha7cq<PFMHA_OPT3 | 2048LL | (1LL << 23) | (1LL << 35)>(grid3, st, qp, kp, pop, pmp, lp, ks, vsp, (float)smqk_log2e,
        (int)B, (int)L, (int)capblks, kcg, vcg, ptg, (int)pt_stride, (int)pagelog, cz, false, 0);
  const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  const int rows = (int)(B * L * 16);
  if (c1sk)
    pgfa::combine_ng<32><<<(rows * 8 + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, 1, gp, (int)gstride, (float)ng_eps, 0, (int)L, QT, 3);
  else if (sk) {   // claude-preftab-h COCC: par bits 30-31 pick the combine_ng<32> instance
    const int cv = (int)((par >> 30) & 3);
    if (cv == 1) pgfa::combine_ng_cv1<32><<<(rows * 8 + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, (int)S, gp, (int)gstride, (float)ng_eps, Lt - YQ * ((int)S - 1),
        (int)L, QT, skx, lwx > 0 ? ((par & (1LL << 19)) ? 2 : ((par & (1LL << 17)) ? 1 : 0)) : 0);
    else pgfa::combine_ng<32><<<(rows * 8 + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, (int)S, gp, (int)gstride, (float)ng_eps, Lt - YQ * ((int)S - 1),
        (int)L, QT, skx, lwx > 0 ? ((par & (1LL << 19)) ? 2 : ((par & (1LL << 17)) ? 1 : 0)) : 0);
  }   // claude-preftab-h C1-LW: skx tail slots; C1-LW3: par bit 17 = CMBILP
  else
  pgfa::launch_combine_fs(st,
      reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, (int)S, gp, (int)gstride, (float)ng_eps);
}

void zh_set_pers(int64_t v) { pgfa::g_zh_pers = (int)v; }  // ft-prefill-rul0 ZH_PERS
void zh_set_ilpdb(int64_t v) { pgfa::g_zh_ilpdb = (int)v; }  // okc-research ILPDB
int64_t zh_ilpdb_ran(int64_t a) {  // okc-research ILPDB: split full-attention launches so far, a = 0 the row's / 1 ILPDB
    TORCH_CHECK(a >= 0 && a < 2, "ILPDB: unknown counter ", a);
    return pgfa::g_zh_ilpdb_ran[a];
}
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
    if (nc == 4)
        pgfa::run_fmha7<PFMHA_OPT4>(grid4, st, qp, kp, op, pop, pmp, lp, ks, vsp, (float)smqk_log2e, (int)B, (int)L,
                                  (int)capblks, (int)S, (int)win, gate, (int)gstride, (float)ng_eps);
    else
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
             int64_t capblks, int64_t B, int64_t L, int64_t win, int64_t pdl) {
    cudaLaunchConfig_t cfg = {};  // ft-prefill-rul0 ATT-PDL: pdl = 1 adds programmatic stream serialization
    const bool xy = pdl & 2;  // claude-pfdense2-h GATHER-XY
    cfg.gridDim = xy ? dim3((unsigned)(B * 2), (unsigned)capblks) : dim3((unsigned)capblks, (unsigned)(B * 2)); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = (pdl & 1) ? 1 : 0;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, xy ? pfg::gather_kp_xy : pfg::gather_kp,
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
    pgfa::launch_combine_fs(at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, (int)S, gp, (int)gstride, (float)ng_eps);
  }
}


namespace pgfa {
template <int NST, int WIN, long long OPT, int MODE>
__global__ void __launch_bounds__(Cfg<OPT>::THREADS, 1) fmha7p_ct(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ lens,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float smqk_log2e, int B, int L, int capblks, int win,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps, int gx, int nitems)
{
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr int QB = 8 * NC;
    constexpr bool HOIST = C::HOIST;
    constexpr bool PP = C::PP;
    static_assert(HOIST && !C::INL && !C::PW && !C::PIPE && !C::DBP && !C::PEEL && !C::TRACE && !(C::ABL & 16) && !C::PIN,
                  "fmha7p carries the nc 3 / nc 4 builds' path only");
    const int tid = threadIdx.x;
    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SBS;
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 128 * NC);
    }
    constexpr int GOFF = NST * SBS + 512 + (C::QSM ? 4 * 4096 : 0);   // ZH_GSM: the item's gate rows, QB x 1 KB
    constexpr bool gs = MODE != 0; // non-null gate is a host dispatch contract
    if constexpr (gs) if (tid == 0) { mbar_init(mb + 128, 1); mbar_init(mb + 136, 128 * NC); }   // ZH_GSM: gate full / gate free
    if (tid >= 64 && tid < 128)
        reinterpret_cast<unsigned*>(smem + NST * SBS + 256)[tid - 64] = 0x38383838u;   // e4m3 1.0
    for (int i = tid; i < NST * 256; i += blockDim.x)   // [lcp ngm] each slot's 1 KB ones group (N72's 9th N group)
        reinterpret_cast<unsigned*>(smem + (i >> 8) * SBS + 16384)[i & 255] = 0x38383838u;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const int wg = tid >> 7;
    if (wg == 0) {   // the producer warpgroup: one thread streams every item's K / V tiles through the ring
        reg_dealloc_24();
        if (tid == 0) {
            int g0 = 0, jg = 0;
            for (int it = blockIdx.x; it < nitems; it += gridDim.x) {
                const int b = (it / gx) >> 1, kvh = (it / gx) & 1;
                const int qs = (gx - 1 - it % gx) * QB;
                const int len = lens[b];
                const int ctx = len - L;
                const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
                const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
                const int NT = NTF - KLO;
                const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + KLO) * SB;
                if constexpr (MODE == 2) {   // ZH_GSM: stage this item's gate rows before its first K / V issue
                    const int nrow = min(QB, L - qs);
                    if (jg > 0) mbar_wait(mb + 136, (jg - 1) & 1);   // the consumers are done with the previous item's rows
                    mbar_expect_tx(mb + 128, (unsigned)nrow * 1024u);
                    for (int r = 0; r < nrow; r++)
                        bulk_g2s(smem + GOFF + r * 1024, gate + (size_t)(b * L + qs + r) * gstride + kvh * 512, 1024u, mb + 128);
                }
                for (int kt = 0; kt < NT; kt++) {
                    const int gt = g0 + kt, ps = gt % NST, pr = gt / NST;
                    if (pr > 0) {
                        if (OPT & 1) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                        else mbar_wait(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                    }
                    mbar_expect_tx(mb + ps * 8, SB);
                    bulk_g2s(smem + LCP_SS(ps), src + (size_t)kt * SB, SB, mb + ps * 8);
                }
                if constexpr (MODE == 1) {   // ZH_GSM: stage this item's gate rows after its last K / V issue
                    const int nrow = min(QB, L - qs);
                    if (jg > 0) mbar_wait(mb + 136, (jg - 1) & 1);   // the consumers are done with the previous item's rows
                    mbar_expect_tx(mb + 128, (unsigned)nrow * 1024u);
                    for (int r = 0; r < nrow; r++)
                        bulk_g2s(smem + GOFF + r * 1024, gate + (size_t)(b * L + qs + r) * gstride + kvh * 512, 1024u, mb + 128);
                }
                jg++;
                g0 += NT;
            }
        }
        return;
    }
    if (NC == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else reg_alloc_160();
    const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0);   // [lcp u] warp-uniform -> UR
    const bool pthr = false;
    const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);   // [lcp u]
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;
    unsigned long long* tr = nullptr;
    const float qk2f = k_scale[0] * smqk_log2e;
    const __half2 qk2h2 = __float2half2_rn(qk2f);
    const float vs = v_scale[0];
    const unsigned long long dones = make_desc(sbase + NST * SBS + 256, 128, 128);
    const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16);
    const unsigned dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);   // [lcp ngm] LBO 128 B
    const unsigned qsm = sbase + NST * SBS + 512 + cw * 4096;
    const unsigned dqa = ((qsm >> 4) & 0x3FFF) | (64u << 16);
    const unsigned k32 = 32u + (unsigned)(__float_as_uint(qk2f) == 0x7FC00001u);
    Prod pd{0, 0, nullptr};
    int g0 = 0, jg = 0;
    for (int it = blockIdx.x; it < nitems; it += gridDim.x) {
        const int b = (it / gx) >> 1, kvh = (it / gx) & 1;
        const int qs = (gx - 1 - it % gx) * QB;
        const int len = lens[b];
        const int ctx = len - L;
        const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
        const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
        const int kb0 = KLO;
        const int NT = NTF - KLO;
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
        __half2 thr[2] = {__float2half2_rn((M_INIT + (8.75f - Cfg<OPT>::EOFF)) / qk2f), __float2half2_rn((M_INIT + (8.75f - Cfg<OPT>::EOFF)) / qk2f)};
        float acc[36];
#pragma unroll
        for (int i = 0; i < 36; i++) acc[i] = 0.f;
        unsigned pk[16];
        if (C::QSM) {
#pragma unroll
            for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
                for (int rr = 0; rr < 2; rr++)
#pragma unroll
                    for (int hk = 0; hk < 2; hk++) {
                        const unsigned qa = qsm + (2 * sl2 + hk) * 1024 + (wiw * 2 + rr) * 128 + h * 16 + 4 * t;
                        asm volatile("st.shared.u32 [%0], %1;" :: "r"(qa), "r"(qf[4 * sl2 + rr + 2 * hk]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            named_bar_sync(8 + cw, 128);
        }
        const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0);   // [lcp u] lens[b] is a load
        const int dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
        unsigned rdy = 0;
        if (NT > 0) {
            {
                unsigned s[32];
                const unsigned sl0 = (unsigned)g0 & (NST - 1);
                mbar_wait(mb + sl0 * 8, ((unsigned)g0 / NST) & 1);
                issue_qk_x<OPT>(s, qf, dqa, dqk + LCP_SL(sl0));
                wgmma_wait<0>();
                fence_ubank(s);
                const int j0 = kb0 << 7;
                softmax7<WIN, OPT>(s, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                                   WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
                softmax_cvt<OPT>(s, pk);
            }
            if (PP && NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
            for (int kt = 1; kt < NT; kt++)
                block7p<NST, WIN, OPT, 1>(kt, g0, pk, pk, acc, l, m, al, nmc, nmr, thr, qf, mb, cw, sbase, dqk, dpv, dones, kb0, dgt,
                                          lim, t, win, qk2f, qk2h2, tr, k32, rdy, pd, pthr, dqa);
            if (PP && NT > 1 && cw == 0) named_bar_sync(1, 256);
            const unsigned sll = (unsigned)(g0 + NT - 1) & (NST - 1);
            issue_pvl72_h<OPT>(acc, pk, dpv + LCP_SL(sll));
            wgmma_wait<0>();
            fence_fbank(acc);
            l[0] += acc[32];
            l[1] += acc[34];
            mbar_arrive(mb + NST * 8 + sll * 8);   // PERSIST: the item's last stage goes back to the producer
        }
        const float inv0 = vs / fmaxf(l[0], 1e-37f);
        const float inv1 = vs / fmaxf(l[1], 1e-37f);
        if (gs) mbar_wait(mb + 128, jg & 1);   // ZH_GSM: this item's gate rows are in smem
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            if (tok >= L) continue;
            const float inv = rr ? inv1 : inv0;
            if (gs || gate != nullptr) {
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
                const __nv_bfloat16* gp = gs ? reinterpret_cast<const __nv_bfloat16*>(smem + GOFF) + (size_t)(tok - qs) * 512 + h * 64 + 2 * t
                                             : gate + (size_t)(b * L + tok) * gstride + (kvh * 8 + h) * 64 + 2 * t;
                __nv_bfloat16* op = out + r * 64 + 2 * t;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));
                    const float y0 = xv[2 * j] * rstd * (1.0f / (1.0f + __expf(-g2.x)));
                    const float y1 = xv[2 * j + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y)));
                    __nv_bfloat162 o2 = __floats2bfloat162_rn(y0, y1);
                    *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
                }
            } else {
                __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                              acc[4 * j + 2 * rr + 1] * inv);
                    *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
                }
            }
        }
        if (gs) mbar_arrive(mb + 136);   // ZH_GSM: done with this item's gate rows
        jg++;
        g0 += NT;
    }
}

template __global__ void fmha7p_ct<8, 1, 4706010455LL, 0>(const unsigned char*, const unsigned char*, __nv_bfloat16*, const int*, const float*, const float*, float, int, int, int, int, const __nv_bfloat16*, int, float, int, int);
template __global__ void fmha7p_ct<8, 1, 4706010455LL, 1>(const unsigned char*, const unsigned char*, __nv_bfloat16*, const int*, const float*, const float*, float, int, int, int, int, const __nv_bfloat16*, int, float, int, int);
template __global__ void fmha7p_ct<8, 1, 4706010455LL, 2>(const unsigned char*, const unsigned char*, __nv_bfloat16*, const int*, const float*, const float*, float, int, int, int, int, const __nv_bfloat16*, int, float, int, int);
}

void pf_cspec_set(int64_t v) { pgfa::g_pf_cspec = (int)v; }
int64_t pf_cspec_ran() { return pgfa::g_pf_cspec_ran; }
int64_t pf_cspec_last() { return pgfa::g_pf_cspec_last; }
void zh_set_bundle(int64_t v) { pgfa::g_bundle_gsm = (int)v; }
int64_t zh_bundle_ran() { return pgfa::g_bundle_gsm_ran; }
"""
ZH_CPP = r"""
void zh_fmha_ng(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps);
void gatherp(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table,
             torch::Tensor lens, torch::Tensor seq, torch::Tensor lens_out, int64_t pt_stride, int64_t pagelog,
             int64_t capblks, int64_t B, int64_t L, int64_t win, int64_t pdl);
void pf_cspec_set(int64_t v);
int64_t pf_cspec_ran();
int64_t pf_cspec_last();
void zh_set_bundle(int64_t v);
int64_t zh_bundle_ran();
void zh_cq_head(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table, torch::Tensor lens,
                torch::Tensor cqz, int64_t pt_stride, int64_t pagelog, int64_t capblks, int64_t B, int64_t L, int64_t S, int64_t nc,
                int64_t G, int64_t pdl);
void zh_set_pers(int64_t v);
void zh_set_ilpdb(int64_t v);
int64_t zh_ilpdb_ran(int64_t a);
void zh_fmha_pg(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                torch::Tensor out, torch::Tensor po, torch::Tensor pml, torch::Tensor lens, torch::Tensor k_scale,
                torch::Tensor v_scale, double smqk_log2e, int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps, int64_t pt_stride, int64_t pagelog,
                torch::Tensor seq, int64_t win);
void zh_fmha_cq(torch::Tensor q, torch::Tensor kvt, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                torch::Tensor out, torch::Tensor po, torch::Tensor pml, torch::Tensor lens, torch::Tensor k_scale,
                torch::Tensor v_scale, double smqk_log2e, int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps, int64_t pt_stride, int64_t pagelog, torch::Tensor cqz, int64_t par);
"""
_ZH = {}


def _zh_build():
    try:
        major = torch.cuda.get_device_capability()[0]
        if major < 9:
            return
        _ZH["ext"] = load_inline(
            name="astra_bundle_zh_exact_v1_kvin1_cq1_preffinal_cs1" if ZH_EXACT else "astra_bundle_zh_w175a_kvin1_cq1_preffinal_cs1",  # claude-pfclaim-h CLAIMQ: own build  # claude-pfkv-h KV-IN: own build  # okc-research ILPDB: own build (A / B in one process)
            cpp_sources=[ZH_CPP], cuda_sources=[ZH_CUDA_SRC], functions=["zh_fmha_ng", "zh_fmha_pg", "zh_fmha_cq", "zh_cq_head", "gatherp", "zh_set_pers", "zh_set_ilpdb", "zh_ilpdb_ran", "zh_set_bundle", "zh_bundle_ran", "pf_cspec_set", "pf_cspec_ran", "pf_cspec_last"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"]
            + (["-DPFMHA_EXACT=1"] if ZH_EXACT else []), verbose=False)
    except Exception as exc:  # noqa: BLE001
        _ZH["err"] = repr(exc)[-600:]


import threading as _zh_threading
_ZH_THREAD = _zh_threading.Thread(target=_zh_build, daemon=True)
_ZH_THREAD.start()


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


CQ_ON = 5  # claude-pfclaim-h CLAIMQ (runtime switch, read per call): 0 = the base chain; 1 = split full attention gathers KV-T inside fmha7, no gather_kp; 3 = + the page loads in parallel; 2 / 4 = gather_kp + the fmha7 CQ instance of 1 / 3, nothing to gather (decomposition); 5 / 6 = 1 / 3 + the cq_head head start; 7 = 5 + batched flag reads; 8 = 2 without the gather smem
CQ_G = 24  # claude-pfclaim-h CLAIMQ HEAD: tiles per split front gathered before fmha7 (fmha7 takes ~0.8 us per tile, its first queue tile lands after ~4-12 us e)
C1SK_ON = False  # claude-preftab-h: off (killed #14117) # claude-cqgk-h C1-SK4 (runtime switch, read per call): where the nc 4 items fit one wave at S 1 (c1), gather_kp + 132 stream-K CTAs at nc 4
SK_SKEW = 2  # claude-preftab-h C3-SKFE2 (runtime switch, read per call): c3's stream-K tail chunks front-loaded by SK_SKEW / 64 (0 = uniform; par bits 26-29)
SK_FMEE = True  # claude-preftab-h C3-SKFE (runtime switch, read per call): c3's SK static grid claims front-major (CQ-FM) and its gatherers stop once their consumers finish, except each group's last static CTA (par bit 25, G in bits 20-24)
COMB_CV = 1  # claude-preftab-h COCC2 (runtime switch, read per call): combine_ng<32> instance on split calls without the C1-LW tail (lwx == 0), 0 row / 1 no CMB2 (80 regs); C1-LW calls keep the row's kernel
C1LW_CMB2 = True  # claude-preftab-h C1-LW5 (runtime switch, read per call): combine_ng's tail rows load every slot in one round (par bit 19)
C1LW_SKEW = True  # claude-preftab-h C1-LW4 (runtime switch, read per call): with C1LW_ALIGN, interleaved segments + chunks shrinking with launch order (par bit 18)
C1LW_CMBILP = True  # claude-preftab-h C1-LW3 (runtime switch, read per call): combine_ng's tail-row slot loops 8 loads at a time (par bit 17)
C1LW_ALIGN = True  # claude-preftab-h C1-LW2 (runtime switch, read per call): the tail's segment-aligned plan (one piece per tail CTA; par bit 11)
C1LW_ON = True  # claude-preftab-h C1-LW (runtime switch, read per call): where nc 4 at S = nsm // YQ + 1 is one full wave + a partial last layer (c1: 144 = 132 + 12), the partial layer's segments run as nsm PDL tail CTAs (zh_fmha_cq par bits 8 + 10)
CQ_SPREAD = 4  # claude-pfclaim-h CLAIMQ: only where q_len * split * CQ_SPREAD <= the page table's capacity (balanced split fronts)
SK_ON = 1  # claude-preftab-h C3-SKFE: on (c3) # claude-cqgk-h: was off # claude-pfclaim2-h-sk SK-LASTWAVE (runtime switch, read per call): 1 = a CQ grid of >= 2 full waves + a partial one re-splits the partial wave's tiles over nsm tail CTAs (zh_fmha_cq par bit 8, nc 4); 0 = cqh1's static grid
KVIN_ON = True  # claude-pfkv-h KV-IN-FMHA7 (runtime switch, read per call): split attention reads the paged cache inside fmha7
KVIN_WIN = True  # claude-pfkv-h KV-IN-FMHA7: the sliding-window split launch (c0: -1.60 us vs gather_kp + fmha7, #13316)
KVIN_FULL = False  # claude-pfkv-h KV-IN-FMHA7: the full split launch (c1 / c3): slower (+39 / +142 us, #13316), off


def _zh_kvin(st, data, q8, qkv, cfg):
    """claude-pfkv-h KV-IN-FMHA7: _zh_attn's split launch without gatherp / KV-T; None where the base chain runs."""
    if not KVIN_ON:
        return None
    B, L, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    if (window and not KVIN_WIN) or (not window and not KVIN_FULL):
        return None
    pt = data["page_table"]
    max_len = pt.shape[1] * page
    cap = ((min(window - 1 + L, max_len) if window else max_len) + 255) & ~255
    capblks = cap // 128
    ntf = min(capblks, (window + 23) // 128 + 2) if window else capblks
    nc, split = _zh_pick(L, ntf, B, st.get("nsm", 132))
    if split <= 1:
        return None
    ext = st["zh"]
    dev = q8.device
    T = B * L
    fast = ATT_FAST and B * (((min(window - 1 + L, max_len) if window else max_len) + 255) // 256 * 2) >= ATT_PDL_MIN_BLKS
    lens_full = data["cache_seqlens"] if (fast or ATT_FOLD) and data["cache_seqlens"].dtype == torch.int32 else (data["seq_lens"] + L).to(torch.int32)
    seq = data["seq_lens"].to(torch.int32) if window else lens_full[:0]
    out = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=dev)
    po = torch.empty((split, T * HQ, HD), dtype=torch.float16, device=dev)
    pml = torch.empty((split, T * HQ, 2), dtype=torch.float32, device=dev)
    smqk = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    ext.zh_fmha_pg(q8.view(torch.uint8), data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), pt, out, po, pml,
                   lens_full, data["k_scale"], data["v_scale"], smqk, B, L, capblks, split, nc, qkv[:, Q_SIZE + 2 * KV_SIZE:],
                   QKV_SIZE, RMS_EPS, pt.stride(0), page.bit_length() - 1, seq, window)
    return out


def _zh_attn(st, data, q8, qkv, cfg):
    """og [T, 1024] bf16 = o_norm(attention) * sigmoid(gate), by his gather_kp + fmha7 (+ combine_ng)."""
    st["zh"].pf_cspec_set(int(PF_CSPEC))
    og = _zh_kvin(st, data, q8, qkv, cfg)  # claude-pfkv-h KV-IN-FMHA7
    if og is not None:
        return og
    ext = st["zh"]
    B, L, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    dev = q8.device
    T = B * L
    pt = data["page_table"]
    pagelog = page.bit_length() - 1
    max_len = pt.shape[1] * page
    fast = ATT_FAST and B * (((min(window - 1 + L, max_len) if window else max_len) + 255) // 256 * 2) >= ATT_PDL_MIN_BLKS  # ft-prefill-rul0 ATT-PDL gated: gather blocks
    lens_full = data["cache_seqlens"] if (fast or ATT_FOLD) and data["cache_seqlens"].dtype == torch.int32 else (data["seq_lens"] + L).to(torch.int32)  # ft-prefill-rul0 ATT-PDL: the input holds seq_lens + q_len; okc-research ATT-FOLD: also where the PDL gather is off
    cap = ((min(window - 1 + L, max_len) if window else max_len) + 255) & ~255
    capblks = cap // 128
    kvt = torch.empty((B * 2 * capblks, 16384), dtype=torch.uint8, device=dev)
    kc = data["k_cache"].view(torch.uint8)
    vc = data["v_cache"].view(torch.uint8)
    if CQ_ON and not window:  # claude-pfclaim-h CLAIMQ
        nc, split = _zh_pick(L, capblks, B, st.get("nsm", 132))
        lwx = 0  # claude-preftab-h C1-LW: the tail's extra slots (0 = off)
        if C1LW_ON and CQ_ON == 5:
            _nsm = st.get("nsm", 132)
            _yq = ((L + 31) // 32) * B * 2
            _s = _nsm // _yq + 1
            _t = _yq * _s - _nsm
            _x = -(-_nsm // max(_t, 1)) + (-1 if C1LW_ALIGN else 2)  # claude-preftab-h C1-LW3: the aligned plan needs kc - 1 slots
            if 2 <= _s <= 8 and 0 < _t <= _yq and _s + _x <= 24 and _nsm <= 160 and _t < _nsm and capblks >= 384 and _t * capblks >= 12 * _s * _nsm and L * _s * CQ_SPREAD <= max_len:
                nc, split, lwx = 4, _s, _x
        if split > 1 and L * split * CQ_SPREAD <= max_len:
            if C1SK_ON and CQ_ON == 5 and nc == 3 and ((L + 31) // 32) * B * 2 <= st.get("nsm", 132):  # claude-cqgk-h C1-SK4
                ext.gatherp(kc, vc, kvt, pt, lens_full, lens_full[:0], lens_full[:0], pt.stride(0), pagelog, capblks, B, L, 0, int(fast) | (2 if GATHER_XY_ON else 0))
                out = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=dev)
                po = torch.empty((4, T * HQ, HD), dtype=torch.float16, device=dev)
                pml = torch.empty((4, T * HQ, 2), dtype=torch.float32, device=dev)
                cqz = torch.empty((B * 2 * (capblks + 1),), dtype=torch.int32, device=dev)  # never read: Lt 0 acquires no flags
                smqk = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
                ext.zh_fmha_cq(q8.view(torch.uint8), kvt, kc, vc, pt, out, po, pml, lens_full, data["k_scale"], data["v_scale"], smqk,
                               B, L, capblks, 1, 4, qkv[:, Q_SIZE + 2 * KV_SIZE:], QKV_SIZE, RMS_EPS, pt.stride(0), pagelog, cqz, 512)
                return out
            if CQ_ON in (2, 4, 8):  # decomposition: gather_kp first, then fmha7's CQ instance with every flag set and every queue empty
                ext.gatherp(kc, vc, kvt, pt, lens_full, lens_full[:0], lens_full[:0], pt.stride(0), pagelog, capblks, B, L, 0, int(fast) | (2 if GATHER_XY_ON else 0))
            out = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=dev)
            nsl = split + (lwx if lwx else (2 if SK_ON else 0))  # claude-pfclaim2-h-sk SK-LASTWAVE: slots S, S + 1 hold the tail pieces (claude-preftab-h C1-LW: S .. S + lwx - 1)
            po = torch.empty((nsl, T * HQ, HD), dtype=torch.float16, device=dev)
            pml = torch.empty((nsl, T * HQ, 2), dtype=torch.float32, device=dev)
            if CQ_ON in (5, 6, 7):  # head start: cq_head zeroes the control buffer and gathers the fronts' first CQ_G tiles
                cqz = torch.empty((B * 2 * (capblks + 1),), dtype=torch.int32, device=dev)
                ext.zh_cq_head(kc, vc, kvt, pt, lens_full, cqz, pt.stride(0), pagelog, capblks, B, L, split, nc, CQ_G, int(fast))
            else:
                cqz = torch.full((B * 2 * (capblks + 1),), (1 << 24) if CQ_ON in (2, 4, 8) else 0, dtype=torch.int32, device=dev)
            smqk = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
            ext.zh_fmha_cq(q8.view(torch.uint8), kvt, kc, vc, pt, out, po, pml, lens_full, data["k_scale"], data["v_scale"], smqk,
                           B, L, capblks, split, nc, qkv[:, Q_SIZE + 2 * KV_SIZE:], QKV_SIZE, RMS_EPS, pt.stride(0), pagelog, cqz, (1 if CQ_ON in (3, 4, 6) else 0) | (2 if CQ_ON == 7 else 0) | (4 if CQ_ON == 8 else 0) | (256 if SK_ON or lwx else 0) | (((1 << 25) | (CQ_G << 20)) if SK_FMEE and SK_ON and not lwx and 0 < CQ_G < 32 else 0) | ((min(int(SK_SKEW), 15) << 26) if SK_ON and not lwx else 0) | ((1024 | (lwx << 12) | (2048 if C1LW_ALIGN else 0) | ((1 << 17) if C1LW_CMBILP else 0) | ((1 << 18) if C1LW_SKEW else 0) | ((1 << 19) if C1LW_CMB2 else 0)) if lwx else 0) | (((int(COMB_CV) & 3) << 30) if SK_ON and not lwx else 0))  # claude-preftab-h C1-LW: par bits 10, 12-16 (C1-LW2: 11)
            return out
    if window:
        lens = torch.empty_like(lens_full)
        ext.gatherp(kc, vc, kvt, pt, lens_full, data["seq_lens"].to(torch.int32), lens, pt.stride(0), pagelog, capblks,
                    B, L, window, int(fast) | (2 if GATHER_XY_ON else 0))  # ft-prefill-rul0 ATT-PDL: 1 = a PDL launch; claude-pfdense2-h GATHER-XY: 2 = the swapped grid
        ntf = min(capblks, (window + 23) // 128 + 2)
    else:
        lens = lens_full
        none = lens_full[:0]
        ext.gatherp(kc, vc, kvt, pt, lens_full, none, none, pt.stride(0), pagelog, capblks, B, L, 0, int(fast) | (2 if GATHER_XY_ON else 0))  # ft-prefill-rul0 ATT-PDL; claude-pfdense2-h GATHER-XY
        ntf = capblks
    nc, split = _zh_pick(L, ntf, B, st.get("nsm", 132))
    out = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=dev)
    if split > 1:
        po = torch.empty((split, T * HQ, HD), dtype=torch.float16, device=dev)
        pml = torch.empty((split, T * HQ, 2), dtype=torch.float32, device=dev)
    else:
        po = pml = out
    smqk = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    ext.zh_set_bundle(int(PF_BUNDLE))
    ext.zh_set_pers(1 if ZH_PERS else 0)  # ft-prefill-rul0 ZH_PERS (FMHA7-SPLIT PERSIST)
    ext.zh_set_ilpdb(1 if ZH_ILPDB else 0)  # okc-research ILPDB (#10708)
    ext.zh_fmha_ng(q8.view(torch.uint8), kvt, out, po, pml, lens, data["k_scale"], data["v_scale"], smqk, B, L, capblks,
                   split, window, nc, qkv[:, Q_SIZE + 2 * KV_SIZE:], QKV_SIZE, RMS_EPS)
    return out


def _zh_ok(st, cfg):
    return st.get("zh") is not None and ZH_FMHA.get(_attn_class(cfg), False) and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0


def _zh_prepare(st):
    """Join the build, then compare against our own kernel on the scored classes; on any mismatch, stay off."""
    _ZH_THREAD.join()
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


def kernel_fn(data, state):
    st = state
    cfg = data["config"]
    T = cfg["tokens"]
    dev = data["attn_input"].device
    hyb = HYB_ON and T >= HYB_MIN_T  # ft-prefill-rul0 KEELL-HYB
    # --- attention ---
    av = _attn_variant(st, cfg)
    zh = _zh_ok(st, cfg)
    pre = None
    split = not zh and av is not None and T <= PREP_SPLIT_MAX_T and PREP_SPLIT.get("slide" if cfg["window"] else "full", False)
    if split and not PREP_SPLIT_AFTER:
        pre = _attn_prep_split(st, data, cfg)
    ev0 = None
    if split and PREP_SPLIT_AFTER:
        ev0 = torch.cuda.Event()
        ev0.record()
    qkv = _mm(st, data["attn_input"], "qkv")
    if ev0 is not None:
        pre = _attn_prep_split(st, data, cfg, ev0)
    q8 = torch.empty((T, Q_SIZE), dtype=torch.uint8, device=dev)
    _run_qk_prep(st, data, qkv, q8, cfg)
    og = _zh_attn(st, data, q8, qkv, cfg) if zh else _run_attention(st, data, q8, qkv, cfg, av, pre)
    a = _mm(st, og, "o")
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    maxtiles = _max_tiles(T)
    use_cit = CIT and MOE_MODE_SMALL == "fused" and MOE_MODE_LARGE == "fused" and GATHER_PLAN
    # zb layout: [per-expert counts: LOCAL_EXPERTS | work counter: 1 | tile done: maxtiles
    #             | (CIT: GEMM2 done: maxtiles | head, tail, error, pad: 4)]
    zlen = LOCAL_EXPERTS + 1 + maxtiles + ((maxtiles + 4) if use_cit else 0)
    recompute = T >= BND_CUDA_MIN and BND_RECOMPUTE and T >= BND_RC_MIN_T
    if recompute:  # the first boundary keeps only the branch's rms factor; the second rebuilds the fp32 stream from it
        zb = torch.empty((zlen,), dtype=torch.int32, device=dev)
        r1 = torch.empty((T,), dtype=torch.float32, device=dev)
        st["mod"].boundary_rc(a, data["stream"], st["a1"], st["a1"], st["b1"], st["g_pre_ffn_norm"], data["stream"], h, 1, zb,
                              a, r1, st["a1"], st["b1"])
    elif T >= BND_CUDA_MIN:  # the boundary kernel also zeroes zb (counts | work counter | tile done)
        stream1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
        zb = torch.empty((zlen,), dtype=torch.int32, device=dev)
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
        if hyb and RLITE_ON:  # claude-pfdense-h RLITE: ids / topw only (lid / pos / cnt feed only the non-hyb path)
            _route_lite(logits, st["router_bias"], ids, topw, T)
        else:
            st["mod"].moe_route(logits, st["router_bias"], data["local_start"], ids, topw, lid, pos, cnt,
                                ctok[:T] if use_cit else st["no_zero"], ctok[T:2 * T] if use_cit else st["no_zero"])  # one warp per token
        hprep = M_route_prep(ids, topw, data["local_start"], st["hyb_moe"]) if hyb else None  # ft-prefill-rul0 KEELL-HYB: our routing tables, on the side stream
    # --- experts ---
    p = _mm(st, h, "pooler")
    main.wait_stream(side)
    moe = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if cit is not None:
        cit["out"] = moe
    if hyb:  # ft-prefill-rul0 KEELL-HYB: our norm_scatter, moe_wgt / moe_wgs, moe_final_c on keell's routing
        moe = M_experts(p, hprep, st["hyb_moe"], (st["hyb_pre_w32"], RMS_EPS))
    else:
        ex = _moe_forward(st, p, lid, pos, cnt, T, zb=zb[LOCAL_EXPERTS:], cit=cit)
        y, rrow = ex["y"], ex["rrow"]
        if cit is not None:
            pass  # combined in the fused kernel's tail
        elif CUDA_COMBINE:  # one block per token, PDL (the per-expert scale is 1: st["ones32"])
            st["mod"].moe_combine(y, rrow, lid, topw, st["g_post_expert_norm"], moe)
        elif TRITON_PDL:
            _combine_kernel[(T,)](y, rrow, lid, topw, st["ones32"], st["g_post_expert_norm"], moe, H=D_EXPERT, PDL=True, num_warps=8,
                              launch_pdl=True)
        else:
            _combine_kernel[(T,)](y, rrow, lid, topw, st["ones32"], st["g_post_expert_norm"], moe, H=D_EXPERT,
                                  num_warps=COMBINE_NW_SMALL if T <= COMBINE_SMALL_T else 8)
    f = _mm(st, moe, "unpooler")
    stream2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    if recompute:
        st["mod"].boundary_rc(f, data["stream"], st["g_post_ffn_norm"], st["a2"], st["b2"], st["g_next_pre_attn_norm"], stream2,
                              hidden, 2, st["no_zero"], a, r1, st["a1"], st["b1"])
    elif T >= BND_CUDA_MIN:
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
    xn = (pf * torch.rsqrt(pf.pow(2).mean(-1, keepdim=True) + RMS_EPS) * (1.0 + gw.float())).to(torch.bfloat16)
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
    name = "okc_prefill_moe_" + hashlib.sha1((src + CPP + arch).encode()).hexdigest()[:16]
    return load_inline(name, cpp_sources=CPP, cuda_sources=src,
                       functions=["qk_prep", "moe_route", "moe_plan", "moe_gather", "moe_gather_plan", "moe_combine",
                                  "moe_gemm", "moe_init", "moe_gemm_p", "moe_fused", "boundary", "boundary_rc", 'boundary_g1p81', 'boundary_g1p82',
                                  "kv_gather", "attn_prep", "attn_fwd", "attn_init", "attn_set_prof"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++20",
                                          "--use_fast_math"])


def _build_lt():
    name = "okc_prefill_lt_" + hashlib.sha1((LT_GLUE + LT_CPP).encode()).hexdigest()[:16]
    # Host-only code: compiled by the host compiler (no nvcc), linked against cuBLASLt.
    return load_inline(name, cpp_sources=[LT_CPP, LT_GLUE],
                       functions=["lt_plan", "lt_plan_sm", "lt_nalgo", "lt_info", "lt_run", "lt2_add", "lt2_run", "lt2_set_sm", "lt3h_plan"],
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
               void* vc, const float* ksc, const float* vsc, int T, bool rope, bool scaled, int early, cudaStream_t st);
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
             torch::Tensor vc, torch::Tensor ksc, torch::Tensor vsc, bool rope, bool scaled, int early) {
  k_qk_prep(qkv.data_ptr(), pos.data_ptr(), pos.element_size() == 8, loc.data_ptr(), loc.element_size() == 8, invf.data_ptr<float>(),
            q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), ksc.data_ptr<float>(), vsc.data_ptr<float>(), (int)qkv.size(0), rope, scaled, early, cur());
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
#define BND_TPB 512
#define BND_HINT false
template <bool R, bool S, typename PT, typename LT>
static void qk_prep_launch(const void* qkv, const void* pos, const void* loc, const float* invf, void* q8, void* kc, void* vc,
                           const float* ksc, const float* vsc, int T, cudaStream_t st) {
  okc_launch(qk_prep_kernel<R, S, PT, LT>, dim3(T), dim3(128), 0, st, (const __nv_bfloat16*)qkv, (const PT*)pos, (const LT*)loc, invf,
             (uint8_t*)q8, (uint8_t*)kc, (uint8_t*)vc, ksc, vsc);
}
template <int E, bool R, bool S, typename PT, typename LT>
static void qk_early_launch(const void* qkv, const void* pos, const void* loc, const float* invf, void* q8, void* kc, void* vc,
                           const float* ksc, const float* vsc, int T, cudaStream_t st) {
  okc_launch(qk_prep_rawlate_kernel<E, R, S, PT, LT>, dim3(T), dim3(128), 0, st,
    (const __nv_bfloat16*)qkv, (const PT*)pos, (const LT*)loc, invf, (uint8_t*)q8, (uint8_t*)kc, (uint8_t*)vc, ksc, vsc);
}
template <bool R, bool S, typename PT, typename LT>
static void qk_early_select(const void* qkv, const void* pos, const void* loc, const float* invf, void* q8, void* kc, void* vc,
                           const float* ksc, const float* vsc, int T, int early, cudaStream_t st) {
  if (early == 1) qk_early_launch<1, R, S, PT, LT>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);
  else if (early == 2) qk_early_launch<2, R, S, PT, LT>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);
  else qk_prep_launch<R, S, PT, LT>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);
}
void k_qk_prep(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf, void* q8, void* kc,
               void* vc, const float* ksc, const float* vsc, int T, bool rope, bool scaled, int early, cudaStream_t st) {
#define QKP(R, S) \
  if (pos64 && loc64) qk_early_select<R, S, long long, long long>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, early, st); \
  else if (pos64) qk_early_select<R, S, long long, int>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, early, st); \
  else if (loc64) qk_early_select<R, S, int, long long>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, early, st); \
  else qk_early_select<R, S, int, int>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, early, st);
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
    boundary_kernel<128, false, false, 1><<<T, 128, 0, st>>>((const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn,
                                                                        (const __nv_bfloat16*)br1, rio, alpha1, beta1);
  else
    boundary_kernel<BND_TPB, true, BND_HINT, 2><<<T, BND_TPB, 0, st>>>((const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn,
                                                                       (const __nv_bfloat16*)br1, rio, alpha1, beta1);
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
// Norm weights stay BF16 exactly as given; kernels form 1 + w in fp32 when they load them (the same value an fp32
// (1 + w) table would hold). g1p4: 4 consecutive weights (8-byte aligned) -> 1 + w.
DEVI float4 g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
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

// SwiGLU's x * sigmoid(x) as 0.5 x (1 + tanh(x / 2)): one MUFU op instead of exp + reciprocal (the epilogue is
// MUFU-bound and the tensor cores idle during it)
DEVI float silu_fast(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * x * (1.f + t);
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
  const float cs = p.gscale[e] * 128.f;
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
        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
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

template <int EARLY, bool ROPE, bool SCALED, typename PT, typename LT>
__global__ void __launch_bounds__(128) qk_prep_rawlate_kernel(const __nv_bfloat16* __restrict__ qkv, const PT* __restrict__ pos,
                                                      const LT* __restrict__ loc, const float* __restrict__ invf,
                                                      uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                                                      const float* __restrict__ ksc, const float* __restrict__ vsc) {
  __shared__ float s_cos[32], s_sin[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  float pf = 0.f;
  if (ROPE && tid < 32) pf = (float)pos[t];  // positions / cache rows are inputs, not the predecessor's results
  const long long lrow = tid < 32 ? (long long)loc[t] : 0;
  pdl_enter();
  const __nv_bfloat16* row = qkv + (size_t)t * 2304;
  const int d0 = (tid & 7) * 8;
  uint4 raw;
  const __nv_bfloat16* qp = row + (tid >> 3) * 64 + d0;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
    : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "l"(qp) : "memory");
  if constexpr (ROPE) {
    if (tid < 32) {
      const float ang = __fmul_rn(pf, invf[tid]);
      double sd, cd;
      sincos((double)ang, &sd, &cd);
      s_cos[tid] = (float)cd;
      s_sin[tid] = (float)sd;
    }
  }
  {
    float x[8];
    if constexpr (ROPE && EARLY == 2) {
      asm volatile("{ .reg .u32 count, bits, hi, v<8>; .reg .pred yes; setp.eq.u32 yes, 0, 0; bar.red.popc.u32 count, 0, 128, yes; shr.u32 bits, count, 3; shl.b32 v0, %8, bits; shr.u32 hi, %8, bits; shl.b32 v1, hi, bits; shl.b32 v2, %9, bits; shr.u32 hi, %9, bits; shl.b32 v3, hi, bits; shl.b32 v4, %10, bits; shr.u32 hi, %10, bits; shl.b32 v5, hi, bits; shl.b32 v6, %11, bits; shr.u32 hi, %11, bits; shl.b32 v7, hi, bits; mov.b32 %0, v0; mov.b32 %1, v1; mov.b32 %2, v2; mov.b32 %3, v3; mov.b32 %4, v4; mov.b32 %5, v5; mov.b32 %6, v6; mov.b32 %7, v7; }"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]), "=f"(x[7])
        : "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w) : "memory");
    } else if constexpr (ROPE) {
      asm volatile("{ .reg .b16 h<8>; bar.sync 0; mov.b32 {h0,h1}, %8; mov.b32 {h2,h3}, %9; mov.b32 {h4,h5}, %10; mov.b32 {h6,h7}, %11; cvt.f32.bf16 %0, h0; cvt.f32.bf16 %1, h1; cvt.f32.bf16 %2, h2; cvt.f32.bf16 %3, h3; cvt.f32.bf16 %4, h4; cvt.f32.bf16 %5, h5; cvt.f32.bf16 %6, h6; cvt.f32.bf16 %7, h7; }"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]), "=f"(x[7])
        : "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w) : "memory");
    } else {
      asm volatile("{ .reg .b16 h<8>; mov.b32 {h0,h1}, %8; mov.b32 {h2,h3}, %9; mov.b32 {h4,h5}, %10; mov.b32 {h6,h7}, %11; cvt.f32.bf16 %0, h0; cvt.f32.bf16 %1, h1; cvt.f32.bf16 %2, h2; cvt.f32.bf16 %3, h3; cvt.f32.bf16 %4, h4; cvt.f32.bf16 %5, h5; cvt.f32.bf16 %6, h6; cvt.f32.bf16 %7, h7; }"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]), "=f"(x[7])
        : "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w) : "memory");
    }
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
#define BND_RC_MINB 2  // MODE 2 at 512 threads compiled to 74 registers (1 block/SM, half the bytes in flight)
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

LT_CPP = r'''
#include <torch/extension.h>
int64_t lt_plan(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos);
int64_t lt_plan_sm(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos, int64_t sm_count);
int64_t lt3h_plan(int64_t M, int64_t N, int64_t K, int64_t nb, int64_t ws_bytes, int64_t max_algos);
int64_t lt_nalgo(int64_t id);
std::vector<int64_t> lt_info(int64_t id, int64_t algo);
int64_t lt2_add(int64_t m, int64_t n, int64_t k, bool out_f32, int64_t lay, std::vector<int64_t> cfg, int64_t ws_bytes);
void lt2_set_sm(int64_t sm);
void lt2_run(int64_t h, torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor out, torch::Tensor ws);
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

// ---- explicit-config cuBLASLt algorithms (algo 66 sweep winners; layouts as in the bf16 board's LTCPP) ----
// layout bit 0: row-major descriptors with x as A (else column-major, W as A); bit 1: W pre-transposed [K, N] (wt)
struct Lt2Algo { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; int lay; size_t ws; };
static std::vector<Lt2Algo> g_lt2;
static bool lt2_set(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {
  if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
// cfg: CUBLASLT_ALGO_CONFIG_{ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID}
// returns a handle, or -1 when this cuBLASLt does not offer / accept the configuration
static int32_t g_lt2_sm = 0;  // claude-pfdense2-h: SM target of later lt2_add plans (0 = none)
void lt2_set_sm(int64_t sm) { g_lt2_sm = (int32_t)sm; }
int64_t lt2_add(int64_t m, int64_t n, int64_t k, bool out_f32, int64_t lay, std::vector<int64_t> cfg, int64_t ws_bytes) {
  if (cfg.size() != 9) return -1;
  if (!g_lt && cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return -1;
  Lt2Algo r{};
  r.lay = (int)lay;
  const bool row = lay & 1, pk = lay & 2;
  const cudaDataType_t ct = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
  if (cublasLtMatmulDescCreate(&r.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return -1;
  if (g_lt2_sm > 0) cublasLtMatmulDescSetAttribute(r.op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &g_lt2_sm, sizeof(g_lt2_sm));
  cublasOperation_t ta = !row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N, tb = row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(r.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(r.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (row) {
    cublasLtMatrixLayoutCreate(&r.a, CUDA_R_16BF, m, k, k);
    cublasLtMatrixLayoutCreate(&r.b, CUDA_R_16BF, pk ? k : n, pk ? n : k, pk ? n : k);
    cublasLtMatrixLayoutCreate(&r.c, ct, m, n, n);
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto d : {r.a, r.b, r.c}) cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));
  } else {
    cublasLtMatrixLayoutCreate(&r.a, CUDA_R_16BF, pk ? n : k, pk ? k : n, pk ? n : k);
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
void lt2_run(int64_t h, torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor out, torch::Tensor ws) {
  const Lt2Algo& r = g_lt2.at(h);
  const float alpha = 1.f, beta = 0.f;
  const void* wp = (r.lay & 2) ? wt.data_ptr() : w.data_ptr();
  const void* a = (r.lay & 1) ? x.data_ptr() : wp;
  const void* b = (r.lay & 1) ? wp : x.data_ptr();
  auto s = cublasLtMatmul(g_lt, r.op, &alpha, a, r.a, b, r.b, &beta, out.data_ptr(), r.c, out.data_ptr(), r.c, &r.algo,
                          ws.data_ptr(), (size_t)ws.numel(), c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul (lt2) failed: ", (int)s);
}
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
// claude-openleads-h RRF2: lt_plan's column-major view as nb K-slices of K / nb in one strided-batch GEMM (out [nb][M][N] FP32 partials),
// heuristic results with split-K 1 only (no reduce kernel); run with lt_run like any plan. -1 when nb does not divide K.
int64_t lt3h_plan(int64_t M, int64_t N, int64_t K, int64_t nb, int64_t ws_bytes, int64_t max_algos) {
  if (nb < 1 || K % nb) return -1;
  if (!g_lt) TORCH_CHECK(cublasLtCreate(&g_lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  auto* p = new LtPlan();
  TORCH_CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "desc");
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  const int64_t ks = K / nb, sc = M * N;
  cublasLtMatrixLayoutCreate(&p->la, CUDA_R_16BF, ks, N, K);
  cublasLtMatrixLayoutCreate(&p->lb, CUDA_R_16BF, ks, M, K);
  cublasLtMatrixLayoutCreate(&p->lc, CUDA_R_32F, N, M, N);
  const int32_t bc = (int32_t)nb;
  for (auto d : {p->la, p->lb, p->lc}) cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
  cublasLtMatrixLayoutSetAttribute(p->la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &ks, sizeof(ks));
  cublasLtMatrixLayoutSetAttribute(p->lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &ks, sizeof(ks));
  cublasLtMatrixLayoutSetAttribute(p->lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = (uint64_t)ws_bytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  std::vector<cublasLtMatmulHeuristicResult_t> all(max_algos);
  int n = 0;
  cublasLtMatmulAlgoGetHeuristic(g_lt, p->op, p->la, p->lb, p->lc, p->lc, pref, (int)max_algos, all.data(), &n);
  cublasLtMatmulPreferenceDestroy(pref);
  for (int i = 0; i < n; i++) {
    int sk = 1;
    size_t sz = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&all[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
    if (all[i].state == CUBLAS_STATUS_SUCCESS && sk <= 1) p->res.push_back(all[i]);
  }
  g_lt_plans.push_back(p);
  return (int64_t)g_lt_plans.size() - 1;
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








# ---- ft-prefill-rul0 KEELL-HYB: our prefill row's MoE closure (closure.py on 37af105f, verbatim) ----
from typing import TypedDict

import torch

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

import ctypes

import triton

import triton.language as tl

M_KD = 4096          # D_HIDDEN == D_EXPERT

M_N_LOCAL = 32       # M_experts on this GPU (ep8)

M__SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
#define M_KD 4096
#define NSTEP 64
#define LDX 72

__device__ __forceinline__ void cp16(u32 dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ u32 bmul(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ u32 rotr(u32 q, int n) { return __funnelshift_r(q, q, n); }
// one repacked word (8 E2M1 codes, see M__BITS) -> the four bf16x2 A-fragment registers of one m16n8k16 block:
// each pair lands as code * 2^-126 (E2M1 bits placed at BF16 bits 15, 8:6), times the scale carrying 2^119.
__device__ __forceinline__ void dec(u32 q, u32 s0, u32 s1, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmul(rotr(q, 2) & 0x81C081C0u, s0);
  p1 = bmul(rotr(q, 6) & 0x81C081C0u, s1);
  p2 = bmul(rotr(q, 12) & 0x81C081C0u, s0);
  p3 = bmul((q & 0x80C080C0u) | (rotr(q, 8) & 0x01000100u), s1);
}
__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two E4M3 scales (low 16 bits of v: row r0, row r0+8) -> bf16x2 (s, s) each, times 2^119 (exact)
__device__ __forceinline__ void scale2(u32 v, u32& s0, u32& s1) {
  u32 h;
  asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }" : "=r"(h) : "r"(v));
  float f0, f1;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }" : "=f"(f0), "=f"(f1) : "r"(h));
  f0 *= 6.646139978924579e35f;
  f1 *= 6.646139978924579e35f;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s0) : "f"(f0));
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s1) : "f"(f1));
}
// programmatic dependent launch: wait for the previous grid's results / let the next grid start early
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// four E4M3 scale bytes (all positive normals) -> bf16x2 (s, s) * 2^119 each, exact: bf16 bits of an E4M3 normal b
// times 2^119 are ((b & 0x7F) << 4) + (239 << 7); prmt duplicates byte i into both halves, imad shifts and biases
__device__ __forceinline__ void scale4_fast(u32 v, u32& a0, u32& a1, u32& b0, u32& b1) {
  a0 = __byte_perm(v, 0, 0x4040) * 16u + 0x77807780u;
  a1 = __byte_perm(v, 0, 0x4141) * 16u + 0x77807780u;
  b0 = __byte_perm(v, 0, 0x4242) * 16u + 0x77807780u;
  b1 = __byte_perm(v, 0, 0x4343) * 16u + 0x77807780u;
}
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }

// One warp (lane = local expert, its count in cnt): M_experts ordered by count (largest first) -> off[e] = first
// position of expert e (M_experts in index order), unit table (expert, first position, count <= tc) in rank order and
// nunits[0].
__device__ __forceinline__ void units_warp(const int* cnt, int* off, int* order, int tc, int* __restrict__ units,
                                           int* __restrict__ nunits) {
  const int zp = (tc >> 16) & 1, rs = (tc >> 17) & 1, fd = (tc >> 18) & 1;  // prefsmall: ZPAD bit 16, UNIT-RS bit 17; claude-pfgap-h ZPAD: bit 16 of tc = pad each expert's rows to the wgmma N of its last unit
  tc &= 0xffff;
  const int tid = threadIdx.x & 31;
  const unsigned F = 0xffffffffu;
  const int c = cnt[tid];
  const int rr = c % tc;  // ZPAD: the last unit's tokens -> its width (moe_wgs 8 / 16 / 24 up to WGS_MAX 24; moe_wgt 48 / 64 / 96 / 128)
  const int cp = (zp && rr) ? c - rr + (fd && c > tc && rr <= 24 ? 32 : rr <= 24 ? ((rr + 7) & ~7) : rr <= 48 ? 48 : rr <= 64 ? 64 : rr <= 96 ? 96 : 128) : c;  // claude-tailb2-h FOLDPAD: a fold expert's last unit reserves 160 rows (moe_wgtf's TMA extent)
  int r = 0;
#pragma unroll 8
  for (int j = 0; j < 32; ++j) {
    const int cj = __shfl_sync(F, c, j);
    r += cj > c || (cj == c && j < tid);
  }
  int inc = cp;  // positions: M_experts in index order (ZPAD: padded sizes; cp == c when off)
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }
  off[tid] = inc - cp;
  order[r] = tid;
  __syncwarp();
  const int e = order[tid];  // expert at rank tid
  const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - cp, e);
  const int fo = fd && ce > tc && ce % tc != 0 && ce % tc <= 24;  // claude-tailb-h FOLD (tc bit 18): last full unit + <= 24-token tail = one unit
  const int nu = (ce + tc - 1) / tc - fo;
  int ub = nu;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }
  if (tid == 31) nunits[0] = ub;
  int u = ub - nu;
  if (!rs && !fo) {
    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
  } else {  // UNIT-RS (tc 128): same unit count and rows, 128s then 96s then the rest (short unit last, so ZPAD's pad stays at the expert's end)
    const int f = ce / tc, rem = ce - f * tc;
    const int n96 = (rem >= 49 && rem <= 64 && f >= 1) ? 1 : (rem >= 25 && rem <= 32) ? min(f, 2) : 0;
    const int nfull = f - n96 - fo, u0 = u;  // FOLD: rem 1..24 has n96 = 0, so the last unit is 128 + rem
    for (int s = 0; s < ce; ++u) {
      const int i = u - u0, l = i < nfull ? tc : i < nfull + n96 ? 96 : ce - s;
      units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = l;
      s += l;
    }
  }
  __syncwarp();
}

// routes -> units (expert, first position, count <= tc), M_experts largest first; stok[position] = token,
// pos[pair] = position or -1. Any number of pairs (one CTA, strided loops; ranks parked in pos). Also zeroes the
// per-position sums of squares and the per-unit gate/up done counters.
__global__ void __launch_bounds__(1024) moe_prep(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc,
    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
    float* __restrict__ sumsq, int* __restrict__ done, int ndone) {
  __shared__ int cnt[32], off[32], order[32];
  const int tid = threadIdx.x;
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = tid; i < ndone; i += 1024) done[i] = 0;
  for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;
  __syncthreads();
  for (int p = tid; p < npairs; p += 1024) {
    const int e = ids[p] - lstart;
    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside its expert for now
  }
  __syncthreads();
  if (tid < 32) units_warp(cnt, off, order, tc, units, nunits);
  __syncthreads();
  for (int p = tid; p < npairs; p += 1024) {
    const int rk = pos[p];
    if (rk >= 0) { const int q = off[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }
  }
}

__device__ __forceinline__ void bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cp4(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}

// One work item: unit u (expert, positions [start, start+len)), CTA tile ct. A down item prefetches its first weight
// stages, then waits until done[u] reaches need (all gate/up tiles of unit u written), or with no counters for the
// whole previous grid (pdl_wait, first item of a CTA). A gate/up item bumps done[u] when written.
// MODE 1: inter[pos][n] = bf16(silu(gate) * up); a warp owns 16 gate rows + the matching 16 up rows (tile pair).
// MODE 2: Y[pos][n] = bf16 y, sumsq[pos] += sum (y * bf16(1 + w))^2; a warp owns 32 rows (tile pair 2p, 2p+1).
// KS warps share one tile pair, each a K/KS slice (reduced through shared memory); a CTA holds 4/KS pairs.
// Warps with the same K slice share the x tile (bar.sync per slice group). Codes and scales of a warp's step
// arrive by cp.async (16 + 16 + 4 bytes per lane); x rows of the unit's tokens likewise.
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW>
__device__ __forceinline__ void gemm_item(const int u, const int ct, const bool pdl_wait, const uint4* __restrict__ W,
    const u32* __restrict__ S, const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
    const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, unsigned char* smem_raw, int* __restrict__ done, int need) {
  constexpr int TC = 8 * G;
  constexpr int TT = MODE == 1 ? 512 : 256;      // 16-row tiles per matrix
  constexpr int TP = MODE == 1 ? 256 : 128;      // tile pairs per matrix
  constexpr int NTG = 4 / KS;
  constexpr int KST = NSTEP / KS;
  constexpr int XST = TC * LDX;
  constexpr int GT = 32 * NTG;
  constexpr int XCH = (TC * 8 + GT - 1) / GT;
  constexpr int WSB = 4 * 2 * 32 * 16 + 4 * 32 * 4;  // weights + scales per stage (bytes)
  u16* xs = (u16*)smem_raw;                                         // [ST][KS][TC][LDX]
  unsigned char* wsb = smem_raw + ST * KS * XST * 2;                // [ST][codes 4x2x32x16 | scales 4x32x4]
  float* red = (float*)(wsb + ST * WSB);                            // [4 warps][8G][32]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kp = warp % KS, tg = warp / KS, gi = tg * 32 + lane;
  const int r0 = lane >> 2, c2 = (lane & 3) * 2;
  const uint4* wq = (const uint4*)(wsb + (warp * 2 * 32 + lane) * 16);
  const u32* wsv = (const u32*)(wsb + 4 * 2 * 32 * 16 + (warp * 32 + lane) * 4);
  const u32 wsm = (u32)__cvta_generic_to_shared(wq);
  const u32 ssm = (u32)__cvta_generic_to_shared(wsv);
  const int e = __ldcg(units + 3 * u), start = __ldcg(units + 3 * u + 1), len = __ldcg(units + 3 * u + 2);
  const int ng = (len + 7) >> 3;
  const int nt = ct * NTG + tg;
  const int t0 = MODE == 1 ? nt : 2 * nt, t1 = MODE == 1 ? 256 + nt : 2 * nt + 1;
  const int k0 = kp * KST;
  const uint4* w0 = W + ((size_t)(e * TT + t0) * NSTEP + k0) * 32 + lane;
  const uint4* w1 = W + ((size_t)(e * TT + t1) * NSTEP + k0) * 32 + lane;
  const u32* sp = S + ((size_t)(e * TP + nt) * NSTEP + k0) * 32 + lane;
  u16* xg = xs + kp * XST;
  const u32 xsm = (u32)__cvta_generic_to_shared(xg);
  const u16* xsrc[XCH];
  bool xok[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {
    const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
    xok[i] = idx < TC * 8 && row < len;
    const int srow = xok[i] ? (MODE == 1 ? __ldcg(stok + start + row) : start + row) : 0;
    xsrc[i] = X + (size_t)srow * M_KD + k0 * 64 + ch * 8;
    if (idx < TC * 8 && row >= len && row < ng * 8) {
#pragma unroll
      for (int b = 0; b < ST; ++b) *(uint4*)(xg + b * KS * XST + row * LDX + ch * 8) = make_uint4(0, 0, 0, 0);
    }
  }
  auto load_x = [&](int buf, int step) {
#pragma unroll
    for (int i = 0; i < XCH; ++i) {
      if (xok[i]) {
        const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
        cp16(xsm + (u32)((buf * KS * XST + row * LDX + ch * 8) * 2), xsrc[i] + step * 64, 16);
      }
    }
  };
  auto load_w = [&](int buf, int step) {
    cp16(wsm + buf * WSB, w0 + step * 32, 16);
    cp16(wsm + buf * WSB + 512, w1 + step * 32, 16);
    cp4(ssm + buf * WSB, sp + step * 32);
  };
  constexpr bool SPLIT = MODE == 2;  // down item: prefetch weights, then wait for the intermediate
  if (SPLIT) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); cp_commit(); }
    if (done) {  // wait until this unit's gate/up items are all written (need = gate/up items per unit)
      if (tid == 0) {
        int v;
        while (true) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");
          if (v >= need) break;
          __nanosleep(32);
        }
      }
      __syncthreads();
    } else if (pdl_wait) griddep_wait();
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_x(s, s);
    cp_commit();
  } else {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
  }
  float acc[2][G][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[a][g][i] = 0.f;
  for (int s0 = 0; s0 < KST; s0 += ST) {
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 sa0, sa1, sb0, sb1;
      if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
      else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
      u32 A[4][4], B[4][4];
      dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
      dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
      dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
      dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
      dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
      dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
      dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
      dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
      const u16* xr = xg + buf * KS * XST + r0 * LDX + (lane & 3) * 16;
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g >= ng) break;
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  if (KS > 1) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[(warp * 8 * G + (a * G + g) * 4 + i) * 32 + lane] = acc[a][g][i];
    __syncthreads();
    if (kp == 0) {
#pragma unroll
      for (int w = 1; w < KS; ++w)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int g = 0; g < G; ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[a][g][i] += red[((warp + w) * 8 * G + (a * G + g) * 4 + i) * 32 + lane];
    }
  }
  if (kp == 0) {
    const float gs = GS[e] * 128.0f;
    float w1v[4];
    if (MODE == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) w1v[i] = bf2f(nw1[t0 * 16 + r0 + 8 * i]);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tk = g * 8 + c2 + i;
        float ss = 0.f;
        if (tk < len) {
          const size_t prow = (size_t)(start + tk) * M_KD;
          if (MODE == 1) {
            u16* o = inter + prow + nt * 16 + r0;  // gate, up and their SiLU product rounded to BF16 as in SGLang
            float gt = bf2f(f2bf(acc[0][g][i] * gs)), up = bf2f(f2bf(acc[1][g][i] * gs));
            o[0] = f2bf(gt / (1.0f + __expf(-gt)) * up);
            gt = bf2f(f2bf(acc[0][g][2 + i] * gs)); up = bf2f(f2bf(acc[1][g][2 + i] * gs));
            o[8] = f2bf(gt / (1.0f + __expf(-gt)) * up);
          } else {
            u16* o = Y + prow + t0 * 16 + r0;  // y rounded to BF16 as in SGLang; z = y * bf16(1 + w) in FP32
            const u16 y0 = f2bf(acc[0][g][i] * gs), y1 = f2bf(acc[0][g][2 + i] * gs);
            const u16 y2 = f2bf(acc[1][g][i] * gs), y3 = f2bf(acc[1][g][2 + i] * gs);
            o[0] = y0; o[8] = y1; o[16] = y2; o[24] = y3;
            const float z0 = bf2f(y0) * w1v[0], z1 = bf2f(y1) * w1v[1], z2 = bf2f(y2) * w1v[2], z3 = bf2f(y3) * w1v[3];
            ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
          }
        }
        if (MODE == 2) {  // sum over the 8 lanes holding this token's rows
          ss += __shfl_xor_sync(0xffffffffu, ss, 4);
          ss += __shfl_xor_sync(0xffffffffu, ss, 8);
          ss += __shfl_xor_sync(0xffffffffu, ss, 16);
          if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);
        }
      }
    }
  }
  __syncthreads();
  if (MODE == 1 && done && tid == 0) {  // publish: this CTA's tile of unit u is written
    __threadfence();
    atomicAdd(done + u, 1);
  }
}

// One GEMM per launch, persistent CTAs taking items (unit x CTA tile, units largest first) round-robin.
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW>
__global__ void __launch_bounds__(128) moe_gemm(const uint4* __restrict__ W, const u32* __restrict__ S,
    const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
    const int* __restrict__ nunits, const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  constexpr int NC = (MODE == 1 ? 64 : 32) * KS;
  if (MODE == 1) griddep_wait();  // routing tables from moe_prep
  griddep_launch();
  const int total = __ldcg(nunits) * NC;
  bool first = MODE == 2;  // the down GEMM waits for the gate/up GEMM after its first weight prefetch
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    gemm_item<MODE, G, ST, KS, FASTS, SYNCW>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
                                              done, need);
    first = false;
  }
  if (first && !done) griddep_wait();  // no item: still order before dependents
}

// out[t] = sum over local slots s: w[t,s] * z * rsqrt(sumsq/4096 + 1e-8), z = y[pos] * bf16(1 + post_norm_w), FP32
__global__ void __launch_bounds__(256) moe_final(const u16* __restrict__ Y, const int* __restrict__ pos,
    const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out) {
  // 8 columns per thread. pos and tw (routing prep) and nw1 (a weight) are complete before the GEMMs start: read
  // before the wait for the down GEMM, so only its outputs (Y, sumsq) are read after it.
  const int t = blockIdx.x, col = blockIdx.y * 2048 + threadIdx.x * 8;
  int ps[8];
  float ws[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { ps[s] = pos[t * 8 + s]; ws[s] = tw[t * 8 + s]; }
  const uint4 wv = *(const uint4*)(nw1 + col);  // BF16(1 + w), widened
  const u32 wr[4] = {wv.x, wv.y, wv.z, wv.w};
  float w[8], acc[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w[2 * i] = bf2f((u16)(wr[i] & 0xFFFF));
    w[2 * i + 1] = bf2f((u16)(wr[i] >> 16));
    acc[2 * i] = 0.f;
    acc[2 * i + 1] = 0.f;
  }
  griddep_wait();
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = ps[s];
    if (p >= 0) {
      const float r = ws[s] * rsqrtf(__ldcg(sumsq + p) * (1.0f / M_KD) + 1e-8f);
      const uint4 y = __ldcg((const uint4*)(Y + (size_t)p * M_KD + col));
      const u32 yr[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[2 * i] += bf2f((u16)(yr[i] & 0xFFFF)) * w[2 * i] * r;
        acc[2 * i + 1] += bf2f((u16)(yr[i] >> 16)) * w[2 * i + 1] * r;
      }
    }
  }
  uint4 v;
  v.x = (u32)f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16);
  v.y = (u32)f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16);
  v.z = (u32)f2bf(acc[4]) | ((u32)f2bf(acc[5]) << 16);
  v.w = (u32)f2bf(acc[6]) | ((u32)f2bf(acc[7]) << 16);
  *(uint4*)(out + (size_t)t * M_KD + col) = v;
}

// moe_final_c<D, G, MINB> (box 2): moe_final_q's persistent items and staging (16 threads, 4-B copies); eight threads compact each item's local
// slots (slot order kept) into a shared list, then every thread issues the sumsq / Y loads of up to G local slots at
// once and accumulates them in that order (moe_final's operation order); more than G local slots take another batch.
template <int D, int G, int MINB>
__global__ void __launch_bounds__(256, MINB) moe_final_c(const u16* __restrict__ Y, const int* __restrict__ pos,
    const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
    const int nitems) {
  __shared__ __align__(16) int sp[D + 1][8];
  __shared__ __align__(16) float sw[D + 1][8];
  __shared__ int clp[8];
  __shared__ float clw[8];
  __shared__ int cln;
  const int col = (blockIdx.x & 1) * 2048 + threadIdx.x * 8;
  const uint4 wv = *(const uint4*)(nw1 + col);
  const u32 wr[4] = {wv.x, wv.y, wv.z, wv.w};
  float wf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) { wf[2 * i] = bf2f((u16)(wr[i] & 0xFFFF)); wf[2 * i + 1] = bf2f((u16)(wr[i] >> 16)); }
  const int tid = threadIdx.x;
  auto stage_in = [&](int w, int b) {  // 4-B copies: pos / tw may be views at any 4-B offset
    if (tid < 16 && w < nitems) {
      const int t = w >> 1;
      const u32 dst = (u32)__cvta_generic_to_shared(tid < 8 ? (void*)&sp[b][tid] : (void*)&sw[b][tid - 8]);
      const void* src = tid < 8 ? (const void*)(pos + t * 8 + tid) : (const void*)(tw + t * 8 + tid - 8);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
    }
    cp_commit();
  };
  int w = blockIdx.x;
#pragma unroll
  for (int d = 0; d < D; ++d) stage_in(w + d * (int)gridDim.x, d);
  griddep_wait();
  for (int k = 0; w < nitems; ++k, w += gridDim.x) {
    stage_in(w + D * (int)gridDim.x, (k + D) % (D + 1));
    cp_wait<D>();
    __syncthreads();  // item k's pos / tw landed; every thread is past item k - 1's reads of the list
    const int b = k % (D + 1), t = w >> 1;
    if (tid < 8) {
      const int p = sp[b][tid];
      const unsigned msk = __ballot_sync(0xffu, p >= 0);
      if (p >= 0) { const int r = __popc(msk & ((1u << tid) - 1u)); clp[r] = p; clw[r] = sw[b][tid]; }
      if (tid == 0) cln = __popc(msk);
    }
    __syncthreads();
    const int n = cln;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int j0 = 0; j0 < n; j0 += G) {
      uint4 yv[G];
      float sv[G];
#pragma unroll
      for (int j = 0; j < G; ++j) {
        if (j0 + j < n) { const int p = clp[j0 + j]; yv[j] = __ldcg((const uint4*)(Y + (size_t)p * M_KD + col)); sv[j] = __ldcg(sumsq + p); }
      }
#pragma unroll
      for (int j = 0; j < G; ++j) {
        if (j0 + j < n) {
          const float r = clw[j0 + j] * rsqrtf(sv[j] * (1.0f / M_KD) + 1e-8f);
          const u32 yr[4] = {yv[j].x, yv[j].y, yv[j].z, yv[j].w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc[2 * i] += bf2f((u16)(yr[i] & 0xFFFF)) * wf[2 * i] * r;
            acc[2 * i + 1] += bf2f((u16)(yr[i] >> 16)) * wf[2 * i + 1] * r;
          }
        }
      }
    }
    uint4 v;
    v.x = (u32)f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16);
    v.y = (u32)f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16);
    v.z = (u32)f2bf(acc[4]) | ((u32)f2bf(acc[5]) << 16);
    v.w = (u32)f2bf(acc[6]) | ((u32)f2bf(acc[7]) << 16);
    *(uint4*)(out + (size_t)t * M_KD + col) = v;
  }
}
"""

def M__wgmma_fn(n: int) -> str:
    """CUDA source of wg<n>: d[64 x n] += A[64 x 16] (registers, m16n8k16 fragment layout per warp) * B[n x 16]
    (shared-memory descriptor), FP32 accumulate."""
    k = n // 2
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(k))
    regs = ",".join(f"%{i}" for i in range(k))
    return (f"__device__ __forceinline__ void wg{n}(float* d, const u32* a, u64 b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
            f'{{%{k},%{k + 1},%{k + 2},%{k + 3}}}, %{k + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'    : {outs}\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}}\n')

M__SRC_WG = r"""
typedef unsigned long long u64;
// shared-memory matrix descriptor: K-major, 128B swizzle, 8-row groups 1024 B apart
__device__ __forceinline__ u64 wg_desc(u32 a) {
  return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// dec() with both rows' scales in one register (row r0 low half, r0 + 8 high half; the multiply selects the half)
__device__ __forceinline__ u32 bmulh(u32 a, u32 s, bool hi) {
  u32 b;
  if (hi) asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {h, h}; }" : "=r"(b) : "r"(s));
  else asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {l, l}; }" : "=r"(b) : "r"(s));
  return bmul(a, b);
}
// box 1's layout (M__BITS_N, the MoE tab's nh): (a0, a1) in place; (a2, a3) 4 bits low, placed by q * k16 (an IMAD on
// the FMA pipe); (a4, a5) rotate by 2 except the mantissa bit, placed by q * k64; (a6, a7) rotate by 6. 7 ALU + 2 IMAD
__device__ __forceinline__ void dec2n(u32 q, u32 s, u32 k16, u32 k64, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmulh(q & 0x81C081C0u, s, false);
  p1 = bmulh((q * k16) & 0x81C081C0u, s, true);
  p2 = bmulh(((q * k64) & 0x00400040u) | (rotr(q, 2) & 0x81808180u), s, false);
  p3 = bmulh(rotr(q, 6) & 0x81C081C0u, s, true);
}
// box3 DEC8 (layout M__BITS_N8): dec2n's registers from 5 LOP3 + 2 SHF + 1 IMAD; the masked multiply by kc = 4228 places the
// three shifted copies of q & 0x001B001B without carries (check_layout.py). (okc/reviews/moe_dec8/dec8sw_f7ec0234.py)
__device__ __forceinline__ void dec8(u32 q, u32 s, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmulh(q & 0x81C081C0u, s, false);
  p1 = bmulh(rotr(q, 22) & 0x81C081C0u, s, true);
  p2 = bmulh(((q & 0x001B001Bu) * kc) & 0x81C081C0u, s, false);
  p3 = bmulh(rotr(q, 19) & 0x81C081C0u, s, true);
}
__device__ __forceinline__ void dec2(u32 q, u32 s, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmulh(rotr(q, 2) & 0x81C081C0u, s, false);
  p1 = bmulh(rotr(q, 6) & 0x81C081C0u, s, true);
  p2 = bmulh(rotr(q, 12) & 0x81C081C0u, s, false);
  p3 = bmulh((q & 0x80C080C0u) | (rotr(q, 8) & 0x01000100u), s, true);
}
// scale4_fast two scales per register: (byte 0, byte 1) -> tile 0's rows r0 | r0 + 8, (byte 2, byte 3) -> tile 1's.
// k16 must be 16 but unknown to ptxas, so the multiply-add stays an IMAD on the FMA pipe (not a shift-add on the ALU)
__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {
  sa = __byte_perm(v, 0, 0x4140) * k16 + 0x77807780u;
  sb = __byte_perm(v, 0, 0x4342) * k16 + 0x77807780u;
}
""" + "".join(M__wgmma_fn(n) for n in (32, 48, 64, 96, 128)) + r"""
template <int N> __device__ __forceinline__ void wgn(float* d, const u32* a, u64 b) {
  if constexpr (N == 32) wg32(d, a, b);
  else if constexpr (N == 64) wg64(d, a, b);
  else if constexpr (N == 48) wg48(d, a, b);  // moescale N48
  else if constexpr (N == 96) wg96(d, a, b);
  else wg128(d, a, b);
}
// keep the compiler from moving accumulator accesses across wgmma issue / wait points (else ptxas serializes)
template <int R> __device__ __forceinline__ void wg_pin(float (&acc)[2][R]) {
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < R; ++i) asm volatile("" : "+f"(acc[t][i]) :: "memory");
}
// position of physical column p (0..63) of a 64-wide K step in the fragments' K order: L = 16 j + kk holds
// p = 16 c + 4 j + v with kk = 2 c + (v & 1) + 8 (v >> 1)
__device__ __forceinline__ int wg_linv(int p) { return 16 * ((p >> 2) & 3) + 2 * (p >> 4) + (p & 1) + 8 * ((p >> 1) & 1); }

// xg[pos[p]] = x[p / 8] for every local pair p (pos from moe_prep: expert-sorted, contiguous per unit), each
// 64-wide K step reordered as wg_linv says (the K order of the decoded weight fragments): output 16-B chunk c of a
// step holds physical words c, 8 + c, 16 + c, 24 + c. One warp per pair (strided), lanes over the row's 512 chunks.
__global__ void __launch_bounds__(256) moe_xgather(const u32* __restrict__ x, const int* __restrict__ pos, int npairs,
                                                    uint4* __restrict__ xg) {
  griddep_wait();
  griddep_launch();
  const int lane = threadIdx.x & 31;
  for (int p = blockIdx.x * 8 + (threadIdx.x >> 5); p < npairs; p += gridDim.x * 8) {
    const int q = __ldcg(pos + p);
    if (q < 0) continue;
    const u32* src = x + (size_t)(p >> 3) * (M_KD / 2);
    uint4* dst = xg + (size_t)q * (M_KD / 8);
#pragma unroll 4
    for (int i = lane; i < M_KD / 8; i += 32) {
      const u32* w = src + (i >> 3) * 32 + (i & 7);
      dst[i] = make_uint4(w[0], w[8], w[16], w[24]);
    }
  }
}

#ifdef ITEM_TL
__device__ long long wg_items[2][16384][4];  // probe: per item, per consumer warpgroup start/end (globaltimer)
__device__ __forceinline__ long long wg_gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#endif

// Large batches: the routing prep over many CTAs (one CTA took 80 us at 16K tokens). moe_prep_a: each CTA counts its
// M_PREP_PAIRS pairs per local expert, parks each pair's rank in its CTA's bucket in pos and zeroes their sums of
// squares; the last CTA to finish turns the counts into the unit table and, in ccnt, each CTA's first position per
// expert. moe_prep_b: pos = that base + rank, stok[pos] = token.
__global__ void __launch_bounds__(1024) moe_prep_a(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,
    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,
    int* __restrict__ ticket) {
  __shared__ int cnt[32], off[32], order[32];
  __shared__ int last;
  const int tid = threadIdx.x, b = blockIdx.x;
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;
  __syncthreads();
  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);
  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {
    sumsq[p] = 0.f;
    const int e = ids[p] - lstart;
    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA's bucket of its expert
  }
  __syncthreads();
  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (tid < 32) {
    int c = 0;
    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }
    cnt[tid] = c;
    __syncwarp();
    units_warp(cnt, off, order, tc, units, nunits);
    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];
    if (tid == 0) *ticket = 0;  // ready for the next call
  }
}

__global__ void __launch_bounds__(1024) moe_prep_b(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, const int* __restrict__ ccnt, int* __restrict__ stok, int* __restrict__ pos) {
  __shared__ int base[32];
  griddep_wait();
  griddep_launch();
  const int tid = threadIdx.x, b = blockIdx.x;
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) base[tid] = __ldcg(ccnt + b * 32 + tid);
  __syncthreads();
  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);
  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {
    const int rk = pos[p];
    if (rk >= 0) { const int q = base[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }
  }
}

#ifndef M_A2P_PAIRS
#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)
#endif
// claude-pfgap-h ZPAD: zero each unit's pad rows [start + len, start + N) of xg and inter, N = the wgmma width the unit runs at,
// so the pad columns' MMAs read zeros (BET2-ZO #8724); block 0 zeroes sumsq's position headroom [p, ph). Same unit table as
// moe_wgt / moe_wgs (units, nunits), so these are exactly the rows their pad columns read.
__global__ void __launch_bounds__(256) moe_prep_padzero(const int* __restrict__ units, const int* __restrict__ nunits,
    uint4* __restrict__ xg, uint4* __restrict__ inter, float* __restrict__ sumsq, int p, int ph) {
  const int u = blockIdx.x;
  if (u == 0) for (int i = p + (int)threadIdx.x; i < ph; i += 256) sumsq[i] = 0.f;
  if (u >= nunits[0]) return;
  const int start = units[3 * u + 1], len = units[3 * u + 2];
  const int n = len <= 24 ? ((len + 7) & ~7) : len <= 48 ? 48 : len <= 64 ? 64 : len <= 96 ? 96 : len <= 128 ? 128 : 160;  // claude-tailb-h FOLD: 129..152-token units; claude-tailb2-h FOLDPAD: zeroed to 160 rows (the TMA extent)
  const uint4 z = {0u, 0u, 0u, 0u};
  const long long b = (long long)(start + len) * 512;  // 4096 bf16 = 512 uint4 per row
  for (int i = (int)threadIdx.x; i < (n - len) * 512; i += 256) { xg[b + i] = z; inter[b + i] = z; }
}

__global__ void __launch_bounds__(1024) moe_prep_b1k(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, const int* __restrict__ ccnt, int* __restrict__ stok, int* __restrict__ pos) {
  __shared__ int base[32];
  griddep_wait();
  griddep_launch();
  const int tid = threadIdx.x, b = blockIdx.x;
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) base[tid] = __ldcg(ccnt + b * 32 + tid);
  __syncthreads();
  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);
  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {
    const int rk = pos[p];
    if (rk >= 0) { const int q = base[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }
  }
}

// TMA / mbarrier helpers (sm_90a)
struct __align__(64) TMap { u64 v[16]; };  // CUtensorMap, passed by value (__grid_constant__)
__device__ __forceinline__ void mbar_init(u32 a, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 a, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 a, u32 parity) {
  u32 ok;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void tma_2d(u32 dst, const TMap* tm, int c0, int c1, u32 bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(u32 dst, const TMap* tm, int c0, int c1, int c2, u32 bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}

__device__ __forceinline__ u32 wg_word(const uint4& q, int j) { return j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w; }
// two floats -> bf16x2, round to nearest even (one F2FP): lo -> bits 0-15, hi -> bits 16-31; halves back to float
__device__ __forceinline__ u32 bf2pack(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bflo(u32 v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bfhi(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }
// reduce-scatter step over lane ^ x: keep half of v[0..N) (the upper half if hi), add the partner's copy of it
template <int N> __device__ __forceinline__ void wg_rs(float* v, const bool hi, const int x) {
#pragma unroll
  for (int k = 0; k < N / 2; ++k) {
    const float send = hi ? v[k] : v[k + N / 2], keep = hi ? v[k + N / 2] : v[k];
    v[k] = keep + __shfl_xor_sync(0xffffffffu, send, x);
  }
}
// SiLU of a BF16-rounded gate as g / (1 + e^-g), e^-g = 2^(-g log2 e) like __expf but flush-to-zero (only a denormal
// e^-g is flushed, and 1 + denormal == 1 in FP32: same result, without __expf's denormal-range fix-up)
__device__ __forceinline__ float wg_silu_t(float g) {  // lab epi 12: g sigmoid(g) = 0.5 g (1 + tanh(0.5 g)), one MUFU
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
  return 0.5f * g * (1.0f + t);
}
__device__ __forceinline__ float wg_silu(float g) {
  float t;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(t) : "f"(g * -1.4426950408889634f));
  return __fdividef(g, 1.0f + t);
}

template <bool T> __device__ __forceinline__ float wg_act(float g) { return T ? wg_silu_t(g) : wg_silu(g); }  // lab epi

// Stage ring of the wgmma GEMMs: buffer b = [token tile 128 x 64 bf16, 128B-swizzled (16 KB)][codes of the CTA's
// 16 tiles, 512 B each: gate/up mode 8 gate tiles then 8 up tiles, down mode tiles in order][scales of its 8 tile
// pairs, 128 B each]; full[b] (TMA bytes) and empty[b] (8 consumer warps) mbarriers.
#define WG_XB 16384
#define WG_SB (WG_XB + 16 * 512 + 8 * 128)

// Consumer side of one item: unit of len <= 32 Q tokens (N = 32 Q per wgmma), ring stages g0 .. g0 + 63. Per 64-wide
// step, per k16 block j: one wgmma per tile of the warp's pair on fragments decoded just before; the decode of block
// j + 1 runs while they execute (a warpgroup's own ALU work does not overlap its wgmmas otherwise). After block 0 of
// step s, step s - 1's wgmmas are done and its buffer is released; after block 2 the next step's codes and scales are
// read (their shared-memory latency hides under blocks 2-3). lw: consumer warp 0..7 (the item's tile pair);
// red/wgbar: its warpgroup's reduce area [4 warps][128] and named barrier; dcount: the unit's done counter (gate/up).
template <int MODE, int Q, int ST, bool FASTS, int EPI, bool NH, int NW = 32 * Q, bool D8 = false>  // moescale N48: NW = wgmma N
__device__ __forceinline__ void wg_titem(const int e, const int start, const int len, const int rt, const int g0,
    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,
    const int lw, const int wgbar, int* __restrict__ dcount) {
  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;
  const int pr = rt * 8 + lw;
  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish
  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores
  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature's K slot is its index
  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)
  float gsr;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));
  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)
  if (MODE == 2) {
    const u16* wp = nw1 + 32 * pr + r0;
    u16 a, b, c2, d;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));
    wv0 = (u32)a | ((u32)b << 16);
    wv1 = (u32)c2 | ((u32)d << 16);
  }
  float acc[2][16 * Q];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < 16 * Q; ++i) acc[t][i] = 0.f;
  wg_pin<16 * Q>(acc);
  uint4 q0, q1, n0, n1;
  u32 nv;
  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp's codes, scales
    mbar_wait(bars + 8 * b, ph);
    const unsigned char* p = smem + b * WG_SB + WG_XB;
    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);
    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);
    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);
  };
  u32 A[2][2][4];
  u32 sa, sb;
  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe
  const u32 k64 = k16 << 2;  // NH: dec2n's second run-time multiplier
  u32 kc = 0;  // box3 DEC8: dec8's run-time 4228 (one IMAD, no shift chain)
  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
  auto scales = [&](u32 sv) {
    if (FASTS) scale4_pair(sv, k16, sa, sb);
    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }
  };
  auto decode = [&](int j, int buf) {  // block j of the current step's codes -> A[buf]
    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)
      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    } else if (NH) {  // codes packed with M__BITS_N
      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    } else {
      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    }
  };
  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions
  fetch(b, ph, q0, q1, nv);
  scales(nv);
  decode(0, 0);
  for (int s = 0; s < NSTEP; ++s) {
    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);
    const u64 d0 = wg_desc(sbase + b * WG_SB);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wg_fence();
      wgn<NW>(acc[0], A[j & 1][0], d0 + 2 * j);
      wgn<NW>(acc[1], A[j & 1][1], d0 + 2 * j);
      wg_commit();
      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)
      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));
      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);
      if (j < 3) {
        decode(j + 1, (j + 1) & 1);
      } else if (s + 1 < NSTEP) {
        q0 = n0;
        q1 = n1;
        scales(nv);
        decode(0, 0);
      }
    }
    b = bn;
    ph = pn;
  }
  wg_wait<0>();
  wg_pin<16 * Q>(acc);
  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));
  const float gs = gsr * 128.0f;
  if (MODE == 1 && STG1) {  // lab epi 2 / 14 / 17: stage the warpgroup's [tokens][64 features], then 16-B row stores
    const int f0 = 16 * pr + r0, f1 = f0 + 8;
    const int base = f0 & ~63, p0 = wg_linv(f0 & 63), p1 = wg_linv(f1 & 63);  // base = 128 rt + 64 (lw >> 2)
    u16* stg = (u16*)(smem + ST * WG_SB + 16 * ST + 8 * 128 * 4) + (lw >> 2) * (128 * 64);
#pragma unroll
    for (int i = 0; i < 4 * Q; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)
      const int tk = 8 * i + 2 * c;
      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);
      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);
      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));
      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));
      const int s0 = (tk & 7), s1 = ((tk + 1) & 7);
      stg[tk * 64 + (((p0 >> 3) ^ s0) << 3) + (p0 & 7)] = (u16)h0;
      stg[tk * 64 + (((p1 >> 3) ^ s0) << 3) + (p1 & 7)] = (u16)h1;
      stg[(tk + 1) * 64 + (((p0 >> 3) ^ s1) << 3) + (p0 & 7)] = (u16)(h0 >> 16);
      stg[(tk + 1) * 64 + (((p1 >> 3) ^ s1) << 3) + (p1 & 7)] = (u16)(h1 >> 16);
    }
    bar(wgbar, 128);  // the warpgroup's 4 warps have staged their 16 features each
    const int wt = threadIdx.x & 127;
    uint4 v[2 * Q];
#pragma unroll
    for (int k = 0; k < 2 * Q; ++k) {  // 32 Q tokens x 8 chunks of 16 B over 128 threads
      const int ch = wt + 128 * k, t = ch >> 3, j = ch & 7;
      v[k] = *(const uint4*)(stg + t * 64 + ((j ^ (t & 7)) << 3));
    }
#pragma unroll
    for (int k = 0; k < 2 * Q; ++k) {
      const int ch = wt + 128 * k, t = ch >> 3, j = ch & 7;
      if (t < len) *(uint4*)(inter + (size_t)(start + t) * M_KD + base + 8 * j) = v[k];
    }
    bar(wgbar, 128);  // every thread's stores precede the release below (cumulative); the staging is free again
    if (dcount && wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 4;" ::"l"(dcount) : "memory");
  } else if (MODE == 1) {
    const int f0 = 16 * pr + r0, f1 = f0 + 8;
    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);
#pragma unroll
    for (int i = 0; i < 4 * Q; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)
      const int tk = 8 * i + 2 * c;
      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);
      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);
      const u32 h0 = EPI == 11 ? bf2pack(bflo(g0) * 0.5f * bflo(u0), bfhi(g0) * 0.5f * bfhi(u0))
                   : bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));
      const u32 h1 = EPI == 11 ? bf2pack(bflo(g1) * 0.5f * bflo(u1), bfhi(g1) * 0.5f * bfhi(u1))
                   : bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));
      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1
        const bool odd = r0 & 1;
        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);
        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;
        const int sl = odd ? o1 - 1 : o0;
        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);
        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);
      } else {
        if (EPI != 9 && (EPI == 10 ? len < 0 : tk < len)) {
          u16* o = inter + (size_t)(start + tk) * M_KD;
          o[o0] = (u16)h0;
          o[o1] = (u16)h1;
        }
        if (EPI != 9 && (EPI == 10 ? len < 0 : tk + 1 < len)) {
          u16* o = inter + (size_t)(start + tk + 1) * M_KD;
          o[o0] = (u16)(h0 >> 16);
          o[o1] = (u16)(h1 >> 16);
        }
      }
    }
    if (dcount) {  // publish: this warp's slice of the unit is written (the down GEMM waits for all of them)
      if (REL) {  // lab epi: the warp barrier orders every lane's stores before lane 0's gpu-scope release
        __syncwarp();
        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");
      } else {
        if (EPI != 8) __threadfence();
        __syncwarp();
        if (lane == 0) atomicAdd(dcount, 1);
      }
    }
  } else {
    const int fa = 32 * pr + r0;
    const u32 dstg = sbase + ST * WG_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp's 2 x 512 B
    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened
    constexpr int NV = 8 * Q;
    float v[NV];  // v[2 i + h]: this thread's 4 rows of token 8 i + 2 c + h's sum of (y (1 + w))^2
#pragma unroll
    for (int i = 0; i < 4 * Q; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)
      const int tk = 8 * i + 2 * c;
      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);
      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);
      v[2 * i] = 0.f;
      v[2 * i + 1] = 0.f;
      if (STG2) {  // lab epi 16 / 17: block i's [8 tokens][32 rows] transposed into shared memory, then 16-B row stores
        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1's __syncwarp orders block i's reads before block i + 2's writes
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");
        __syncwarp();
        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7
        uint4 q;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");
        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;
      }
      if (tk < len) {
        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)
          u16* o = Y + (size_t)(start + tk) * M_KD + fa;
          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;
        }
        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;
        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
      if (tk + 1 < len) {
        if (!STG2 && (EPI == 15 ? len < 0 : true)) {
          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;
          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);
        }
        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;
        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
    }
    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16 (the same pairings as a butterfly, so the same FP32 sums),
    // each step keeping half the values: lane r0 ends with v[k] = token of index Q rev3(r0) + k, k < Q
    wg_rs<NV>(v, r0 & 1, 4);
    wg_rs<NV / 2>(v, (r0 >> 1) & 1, 8);
    wg_rs<NV / 4>(v, r0 >> 2, 16);
    const int rv = ((r0 & 1) << 2) | (r0 & 2) | (r0 >> 2);
#pragma unroll
    for (int k = 0; k < Q; ++k) {
      const int m = Q * rv + k;
      red[((threadIdx.x >> 5) & 3) * 128 + 8 * (m >> 1) + 2 * c + (m & 1)] = v[k];
    }
    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)
    for (int t = threadIdx.x & 127; t < len; t += 128) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];
      if (EPI == 13 ? len < 0 : true) atomicAdd(sumsq + start + t, s);
    }
    bar(wgbar, 128);  // red is free again
  }
}

// MODE 1: gate/up GEMM, item = (unit, 8 tile pairs): consumer warp w owns gate tile 8 rt + w and up tile
// 256 + 8 rt + w, out inter[pos][linv-ordered feature] = bf16(silu(gate) * up).
// MODE 2: down GEMM, item = (unit, 8 tile pairs): warp w owns tiles 2 p, 2 p + 1 (p = 8 rt + w), out
// Y[pos][row] = bf16 y and sumsq[pos] += sum (y * bf16(1 + w))^2 (CTA-reduced, one atomic per token).
// 384 threads: warpgroup 0 produces (one thread: per stage one TMA of the unit's 128-row token tile, tmx:
// [positions, 4096] bf16 expert-sorted, and 24 bulk copies of the 8 consumer warps' weight chunks; registers given
// back with setmaxnreg), warpgroups 1-2 consume. Persistent CTAs, items round-robin (static: producer and
// consumers walk the same list).
// done (optional): per-unit counters (zeroed by moe_prep). Gate/up: each consumer warp adds 1 per item once its
// slice is written (8 x 32 per unit). Down: no grid-wide wait for the gate/up GEMM; the producer waits for its unit's
// count before that unit's token-tile TMA, so down work starts on SMs the gate/up GEMM's tail leaves idle.
template <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false>  // moescale N48; box3 DEC8
__global__ void __launch_bounds__(384, 1) moe_wgt(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,
    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,
    const float* __restrict__ GS, const int* __restrict__ units,
    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, int* __restrict__ done) {
  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;
  extern __shared__ unsigned char wg_smem_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);
  const u32 sbase = (raw + 1023) & ~1023u;
  unsigned char* smem = wg_smem_raw + (sbase - raw);
  const u32 bars = sbase + ST * WG_SB;  // full[ST], empty[ST]
  float* red = (float*)(smem + ST * WG_SB + 16 * ST);  // [8 warps][128 tokens]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (MODE == 1 || !done) griddep_wait();  // down with counters: per-unit waits below instead
  griddep_launch();
  const int total = nunits[0] * NRT;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int g = 0;
      for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int u = item / NRT, rt = item % NRT;
        const int e = units[3 * u], start = units[3 * u + 1], nq = (units[3 * u + 2] + 31) >> 5;
        // token tile box: rows start .. start + 32 nq' - 1 (nq' = 1, 2 or 4), K step s
        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;
        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;
        if (MODE == 2 && done) {  // this unit's intermediate rows written by the gate/up GEMM
          while (true) {
            int v;
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");
            if (v >= 8 * 32) break;
            __nanosleep(128);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)
        }
        for (int s = 0; s < NSTEP; ++s, ++g) {
          const int b = g % ST;
          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);
          const u32 fb = bars + 8 * b, sb = sbase + b * WG_SB;
          mbar_expect(fb, WG_SB - WG_XB + xbytes);
          tma_2d(sb, tm, 64 * s, start, fb);
          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])
            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 8 * rt, fb);
            tma_3d(sb + WG_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);
          } else {          // 16 tiles x 512 B
            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 16 * rt, fb);
          }
          tma_3d(sb + WG_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = warp - 4;  // consumer warp 0..7
  int g0 = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {
#ifdef ITEM_TL
    const long long t_item = wg_gtime();
#endif
    const int u = item / NRT, rt = item % NRT;
    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];
    const int nq = (len + 31) >> 5;
    if (nq >= 4) wg_titem<MODE, 4, ST, FASTS, EPI, NH, 128, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else if (nq == 3) wg_titem<MODE, 3, ST, FASTS, EPI, NH, 96, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else if constexpr (N48) {  // moescale N48: 25-48 tokens on the m64n48 K loop with the 64-token epilogue
      if (len > 48) wg_titem<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
      else wg_titem<MODE, 2, ST, FASTS, EPI, NH, 48, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    }
    else if (nq == 2) wg_titem<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else wg_titem<MODE, 1, ST, FASTS, EPI, NH, 32, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
#ifdef ITEM_TL
    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)
      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;
      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();
    }
#endif
  }
}

template <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false>  // moescale N48; box3 DEC8
__global__ void __launch_bounds__(384, 1) moe_wgt_prc1(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,
    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,
    const float* __restrict__ GS, const int* __restrict__ units,
    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, int* __restrict__ done) {
  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;
  extern __shared__ unsigned char wg_smem_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);
  const u32 sbase = (raw + 1023) & ~1023u;
  unsigned char* smem = wg_smem_raw + (sbase - raw);
  const u32 bars = sbase + ST * WG_SB;  // full[ST], empty[ST]
  float* red = (float*)(smem + ST * WG_SB + 16 * ST);  // [8 warps][128 tokens]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (MODE == 1 || !done) griddep_wait();  // down with counters: per-unit waits below instead
  griddep_launch();
  const int total = nunits[0] * NRT;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int b = 0, phase = 1;
      bool primed = false;  // no empty wait on the initial traversal
      for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int u = item / NRT, rt = item % NRT;
        const int e = units[3 * u], start = units[3 * u + 1], nq = (units[3 * u + 2] + 31) >> 5;
        // token tile box: rows start .. start + 32 nq' - 1 (nq' = 1, 2 or 4), K step s
        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;
        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;
        if (MODE == 2 && done) {  // this unit's intermediate rows written by the gate/up GEMM
          while (true) {
            int v;
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");
            if (v >= 8 * 32) break;
            __nanosleep(128);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)
        }
        for (int s = 0; s < NSTEP; ++s) {
          if (primed) mbar_wait(bars + 8 * (ST + b), phase);
          const u32 fb = bars + 8 * b, sb = sbase + b * WG_SB;
          mbar_expect(fb, WG_SB - WG_XB + xbytes);
          tma_2d(sb, tm, 64 * s, start, fb);
          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])
            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 8 * rt, fb);
            tma_3d(sb + WG_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);
          } else {          // 16 tiles x 512 B
            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 16 * rt, fb);
          }
          tma_3d(sb + WG_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs
          ++b;
          if (b == ST) {
            b = 0; phase ^= 1; primed = true;
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = warp - 4;  // consumer warp 0..7
  int g0 = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {
#ifdef ITEM_TL
    const long long t_item = wg_gtime();
#endif
    const int u = item / NRT, rt = item % NRT;
    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];
    const int nq = (len + 31) >> 5;
    if (nq >= 4) wg_titem<MODE, 4, ST, FASTS, EPI, NH, 128, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else if (nq == 3) wg_titem<MODE, 3, ST, FASTS, EPI, NH, 96, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else if constexpr (N48) {  // moescale N48: 25-48 tokens on the m64n48 K loop with the 64-token epilogue
      if (len > 48) wg_titem<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
      else wg_titem<MODE, 2, ST, FASTS, EPI, NH, 48, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    }
    else if (nq == 2) wg_titem<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else wg_titem<MODE, 1, ST, FASTS, EPI, NH, 32, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
#ifdef ITEM_TL
    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)
      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;
      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();
    }
#endif
  }
}

template <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false>  // moescale N48; box3 DEC8
__global__ void __launch_bounds__(384, 1) moe_wgt_prc2(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,
    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,
    const float* __restrict__ GS, const int* __restrict__ units,
    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, int* __restrict__ done) {
  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;
  extern __shared__ unsigned char wg_smem_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);
  const u32 sbase = (raw + 1023) & ~1023u;
  unsigned char* smem = wg_smem_raw + (sbase - raw);
  const u32 bars = sbase + ST * WG_SB;  // full[ST], empty[ST]
  float* red = (float*)(smem + ST * WG_SB + 16 * ST);  // [8 warps][128 tokens]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (MODE == 1 || !done) griddep_wait();  // down with counters: per-unit waits below instead
  griddep_launch();
  const int total = nunits[0] * NRT;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int b = 0, phase = 1;
      bool primed = false;  // no empty wait on the initial traversal
      u32 fb = bars, sb = sbase;
      for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int u = item / NRT, rt = item % NRT;
        const int e = units[3 * u], start = units[3 * u + 1], nq = (units[3 * u + 2] + 31) >> 5;
        // token tile box: rows start .. start + 32 nq' - 1 (nq' = 1, 2 or 4), K step s
        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;
        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;
        if (MODE == 2 && done) {  // this unit's intermediate rows written by the gate/up GEMM
          while (true) {
            int v;
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");
            if (v >= 8 * 32) break;
            __nanosleep(128);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)
        }
        for (int s = 0; s < NSTEP; ++s) {
          if (primed) mbar_wait(bars + 8 * (ST + b), phase);
          mbar_expect(fb, WG_SB - WG_XB + xbytes);
          tma_2d(sb, tm, 64 * s, start, fb);
          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])
            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 8 * rt, fb);
            tma_3d(sb + WG_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);
          } else {          // 16 tiles x 512 B
            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 16 * rt, fb);
          }
          tma_3d(sb + WG_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs
          ++b;
          fb += 8; sb += WG_SB;
          if (b == ST) {
            b = 0; phase ^= 1; primed = true;
            fb = bars; sb = sbase;
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = warp - 4;  // consumer warp 0..7
  int g0 = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {
#ifdef ITEM_TL
    const long long t_item = wg_gtime();
#endif
    const int u = item / NRT, rt = item % NRT;
    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];
    const int nq = (len + 31) >> 5;
    if (nq >= 4) wg_titem<MODE, 4, ST, FASTS, EPI, NH, 128, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else if (nq == 3) wg_titem<MODE, 3, ST, FASTS, EPI, NH, 96, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else if constexpr (N48) {  // moescale N48: 25-48 tokens on the m64n48 K loop with the 64-token epilogue
      if (len > 48) wg_titem<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
      else wg_titem<MODE, 2, ST, FASTS, EPI, NH, 48, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    }
    else if (nq == 2) wg_titem<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
    else wg_titem<MODE, 1, ST, FASTS, EPI, NH, 32, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);
#ifdef ITEM_TL
    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)
      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;
      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();
    }
#endif
  }
}

"""

M_WGS_MAX = 24

M_WGS_EXITW = True  # prefill-attn mk_exitw.py: only the last moe_wgs<2> CTA to exit waits for moe_wgt's down grid

M_WGS_BK = True  # research mk_wgsbk2.py: moe_wgs consumer K loop with trimmed bookkeeping (wg_sitem<..., BK>)

M_WGS_GU_CTAS, M_WGS_DN_CTAS = 2, 1  # moe_wgs CTAs per SM, gate/up and down

M_WGS_CTAS = max(M_WGS_GU_CTAS, M_WGS_DN_CTAS)  # 2: compact 13 KB stages

M__SRC_WGS = (f"#define WGS_MAX {M_WGS_MAX}\n#define WGS_XB 4096\n#define WGS_SB (WGS_XB + 16 * 512 + 8 * 128)\n"
              f"#define WGS_GU_CTAS {M_WGS_GU_CTAS}\n#define WGS_DN_CTAS {M_WGS_DN_CTAS}\n") + "".join(M__wgmma_fn(n) for n in (8, 16, 24)) + r"""
template <int N> __device__ __forceinline__ void wgs(float* d, const u32* a, u64 b) {
  if constexpr (N == 8) wg8(d, a, b);
  else if constexpr (N == 16) wg16(d, a, b);
  else wg24(d, a, b);
}

template <int MODE, int NB, int ST, bool FASTS, int EPI, bool NH, bool BK = false, bool D8 = false, int KB = 0>
__device__ __forceinline__ void wg_sitem(const int e, const int start, const int len, const int rt, const int g0,
    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,
    const int lw, const int wgbar, int* __restrict__ dcount) {
  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;
  const int pr = rt * 8 + lw;
  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish
  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores
  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature's K slot is its index
  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)
  float gsr;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));
  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)
  if (MODE == 2) {
    const u16* wp = nw1 + 32 * pr + r0;
    u16 a, b, c2, d;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));
    wv0 = (u32)a | ((u32)b << 16);
    wv1 = (u32)c2 | ((u32)d << 16);
  }
  float acc[2][4 * NB];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < 4 * NB; ++i) acc[t][i] = 0.f;
  wg_pin<4 * NB>(acc);
  uint4 q0, q1, n0, n1;
  u32 nv;
  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp's codes, scales
    mbar_wait(bars + 8 * b, ph);
    const unsigned char* p = smem + b * WGS_SB + WGS_XB;
    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);
    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);
    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);
  };
  u32 A[2][2][4];
  u32 sa, sb;
  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe
  const u32 k64 = k16 << 2;  // NH: dec2n's second run-time multiplier
  u32 kc = 0;  // box3 DEC8: dec8's run-time 4228 (one IMAD, no shift chain)
  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
  auto scales = [&](u32 sv) {
    if (FASTS) scale4_pair(sv, k16, sa, sb);
    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }
  };
  auto decode = [&](int j, int buf) {  // block j of the current step's codes -> A[buf]
    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)
      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    } else if (NH) {  // codes packed with M__BITS_N
      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    } else {
      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    }
  };
  if constexpr (BK && KB == 4) {  // fresh-prefill diet: any MODE the host names
  // moe-mech KB4: research bk's ring walk with one wgmma group per step (its 4 k16 blocks, 8 HGMMAs); the next step's 8 dec8
  // chains run under it, into the other half of a 2-step A buffer (bk's alternating step pairs keep the indices static)
  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB4: DEC8 and bk's peeled step pairs");
  u32 AK0[4][2][4], AK1[4][2][4];  // [block][tile][fragment] for even / odd steps
  auto dq4 = [&](u32 (&a)[4][2][4], const uint4& c0, const uint4& c1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dec8(wg_word(c0, j), sa, kc, a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3]);
      dec8(wg_word(c1, j), sb, kc, a[j][1][0], a[j][1][1], a[j][1][2], a[j][1][3]);
    }
  };
  int b = g0 % ST, ph = (g0 / ST) & 1;
  int bprev = b == 0 ? ST - 1 : b - 1;
  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries
  fetch(b, ph, q0, q1, nv);
  scales(nv);
  dq4(AK0, q0, q1);
  auto step = [&](u32 (&ac)[4][2][4], u32 (&an)[4][2][4], uint4& m0, uint4& m1, const bool first, const bool last) {
    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wgs<8 * NB>(acc[0], ac[j][0], dcur + 2 * j);
      wgs<8 * NB>(acc[1], ac[j][1], dcur + 2 * j);
    }
    wg_commit();
    wg_wait<1>();  // the previous step's group done: an free, the previous stage released
    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
    if (!last) {
      fetch(bn, pn, m0, m1, nv);
      scales(nv);
      dq4(an, m0, m1);
    }
    bprev = b;
    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);
    b = bn;
    ph = pn;
  };
  step(AK0, AK1, n0, n1, true, false);   // step 0: codes in q, next in n
  for (int s = 1; s + 1 < NSTEP; s += 2) {
    step(AK1, AK0, q0, q1, false, false);  // odd step: decode the next (even) step's q into AK0
    step(AK0, AK1, n0, n1, false, false);  // even step: next codes in n
  }
  step(AK1, AK0, q0, q1, false, true);   // step NSTEP - 1 (odd)
  wg_wait<0>();
  wg_pin<4 * NB>(acc);
  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
  } else if constexpr (BK && KB == 2) {  // fresh-prefill diet: any MODE the host names
  // moe-mech KB2: research bk's ring walk (peeled first / last steps, alternating code registers) with two k16 blocks per
  // wgmma group; the next group's 4 dec8 chains run under the current one
  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB2: DEC8 and bk's peeled step pairs");
  u32 AK[2][2][2][4];  // [group][block in group][tile][fragment]
  auto dqk = [&](int j, u32 (&a)[2][4], const uint4& c0, const uint4& c1) {
    dec8(wg_word(c0, j), sa, kc, a[0][0], a[0][1], a[0][2], a[0][3]);
    dec8(wg_word(c1, j), sb, kc, a[1][0], a[1][1], a[1][2], a[1][3]);
  };
  int b = g0 % ST, ph = (g0 / ST) & 1;
  int bprev = b == 0 ? ST - 1 : b - 1;
  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries
  fetch(b, ph, q0, q1, nv);
  scales(nv);
  dqk(0, AK[0][0], q0, q1);
  dqk(1, AK[0][1], q0, q1);
  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {
    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);
    wg_fence();
    wgs<8 * NB>(acc[0], AK[0][0][0], dcur);
    wgs<8 * NB>(acc[1], AK[0][0][1], dcur);
    wgs<8 * NB>(acc[0], AK[0][1][0], dcur + 2);
    wgs<8 * NB>(acc[1], AK[0][1][1], dcur + 2);
    wg_commit();
    wg_wait<1>();  // the previous step's second group done: AK[1] free, the previous stage released
    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
    if (!last) fetch(bn, pn, m0, m1, nv);
    dqk(2, AK[1][0], c0, c1);
    dqk(3, AK[1][1], c0, c1);
    wg_fence();
    wgs<8 * NB>(acc[0], AK[1][0][0], dcur + 4);
    wgs<8 * NB>(acc[1], AK[1][0][1], dcur + 4);
    wgs<8 * NB>(acc[0], AK[1][1][0], dcur + 6);
    wgs<8 * NB>(acc[1], AK[1][1][1], dcur + 6);
    wg_commit();
    wg_wait<1>();  // this step's first group done: AK[0] free
    if (!last) {
      scales(nv);
      dqk(0, AK[0][0], m0, m1);
      dqk(1, AK[0][1], m0, m1);
    }
    bprev = b;
    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);
    b = bn;
    ph = pn;
  };
  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n
  for (int s = 1; s + 1 < NSTEP; s += 2) {
    step(n0, n1, q0, q1, false, false);  // odd step: codes in n
    step(q0, q1, n0, n1, false, false);  // even step: codes in q
  }
  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)
  wg_wait<0>();
  wg_pin<4 * NB>(acc);
  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
  } else if constexpr (BK) {
  // research bk: the parent's operations in the parent's order; running ring state, peeled first / last steps,
  // alternating code registers (see mk_wgsbk.py)
  static_assert(NSTEP % 2 == 0 && NSTEP >= 4, "bk peels step 0 and step NSTEP - 1 around pairs");
  auto decodeq = [&](int j, int buf, const uint4& c0, const uint4& c1) {
    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)
      dec8(wg_word(c0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec8(wg_word(c1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    } else if (NH) {
      dec2n(wg_word(c0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec2n(wg_word(c1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    } else {
      dec2(wg_word(c0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec2(wg_word(c1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    }
  };
  int b = g0 % ST, ph = (g0 / ST) & 1;
  int bprev = b == 0 ? ST - 1 : b - 1;
  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries
  fetch(b, ph, q0, q1, nv);
  scales(nv);
  decodeq(0, 0, q0, q1);
  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {
    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wg_fence();
      wgs<8 * NB>(acc[0], A[j & 1][0], dcur + 2 * j);
      wgs<8 * NB>(acc[1], A[j & 1][1], dcur + 2 * j);
      wg_commit();
      wg_wait<1>();
      if (j == 0 && !first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
      if (j == 2 && !last) fetch(bn, pn, m0, m1, nv);
      if (j < 3) decodeq(j + 1, (j + 1) & 1, c0, c1);
      else if (!last) { scales(nv); decodeq(0, 0, m0, m1); }
    }
    bprev = b;
    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);
    b = bn;
    ph = pn;
  };
  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n
  for (int s = 1; s + 1 < NSTEP; s += 2) {
    step(n0, n1, q0, q1, false, false);  // odd step: codes in n
    step(q0, q1, n0, n1, false, false);  // even step: codes in q
  }
  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)
  wg_wait<0>();
  wg_pin<4 * NB>(acc);
  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
  } else {
  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions
  fetch(b, ph, q0, q1, nv);
  scales(nv);
  decode(0, 0);
  for (int s = 0; s < NSTEP; ++s) {
    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);
    const u64 d0 = wg_desc(sbase + b * WGS_SB);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wg_fence();
      wgs<8 * NB>(acc[0], A[j & 1][0], d0 + 2 * j);
      wgs<8 * NB>(acc[1], A[j & 1][1], d0 + 2 * j);
      wg_commit();
      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)
      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));
      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);
      if (j < 3) {
        decode(j + 1, (j + 1) & 1);
      } else if (s + 1 < NSTEP) {
        q0 = n0;
        q1 = n1;
        scales(nv);
        decode(0, 0);
      }
    }
    b = bn;
    ph = pn;
  }
  wg_wait<0>();
  wg_pin<4 * NB>(acc);
  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));
  }
  const float gs = gsr * 128.0f;
  if (MODE == 1) {
    const int f0 = 16 * pr + r0, f1 = f0 + 8;
    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);
#pragma unroll
    for (int i = 0; i < NB; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)
      const int tk = 8 * i + 2 * c;
      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);
      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);
      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));
      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));
      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1
        const bool odd = r0 & 1;
        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);
        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;
        const int sl = odd ? o1 - 1 : o0;
        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);
        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);
      } else {
        if (tk < len) {
          u16* o = inter + (size_t)(start + tk) * M_KD;
          o[o0] = (u16)h0;
          o[o1] = (u16)h1;
        }
        if (tk + 1 < len) {
          u16* o = inter + (size_t)(start + tk + 1) * M_KD;
          o[o0] = (u16)(h0 >> 16);
          o[o1] = (u16)(h1 >> 16);
        }
      }
    }
    if (dcount) {  // publish: this warp's slice of the unit is written (the down GEMM waits for all of them)
      if (REL) {  // lab epi: the warp barrier orders every lane's stores before lane 0's gpu-scope release
        __syncwarp();
        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");
      } else {
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicAdd(dcount, 1);
      }
    }
  } else {
    const int fa = 32 * pr + r0;
    const u32 dstg = sbase + ST * WGS_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp's 2 x 512 B
    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened
    constexpr int NV = 2 * NB;
    float v[NV];  // v[2 i + h]: this thread's 4 rows of token 8 i + 2 c + h's sum of (y (1 + w))^2
#pragma unroll
    for (int i = 0; i < NB; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)
      const int tk = 8 * i + 2 * c;
      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);
      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);
      v[2 * i] = 0.f;
      v[2 * i + 1] = 0.f;
      if (STG2) {  // lab epi 16 / 17: block i's [8 tokens][32 rows] transposed into shared memory, then 16-B row stores
        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1's __syncwarp orders block i's reads before block i + 2's writes
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");
        __syncwarp();
        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7
        uint4 q;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");
        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;
      }
      if (tk < len) {
        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)
          u16* o = Y + (size_t)(start + tk) * M_KD + fa;
          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;
        }
        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;
        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
      if (tk + 1 < len) {
        if (!STG2 && (EPI == 15 ? len < 0 : true)) {
          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;
          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);
        }
        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;
        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
    }
    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16: moe_wgt's reduce-scatter halves its values three times;
    // NV = 2 NB values cannot be halved three times, so the same butterfly runs as an all-reduce (same pairings,
    // same FP32 sums) and the r0 == 0 lanes write every token's warp sum
#pragma unroll
    for (int k = 0; k < NV; ++k) {
      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 4);
      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);
      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);
    }
    if (r0 == 0) {
#pragma unroll
      for (int k = 0; k < NV; ++k) red[((threadIdx.x >> 5) & 3) * 128 + 8 * (k >> 1) + 2 * c + (k & 1)] = v[k];
    }
    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)
    for (int t = threadIdx.x & 127; t < len; t += 128) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];
      atomicAdd(sumsq + start + t, s);
    }
    bar(wgbar, 128);  // red is free again
  }
}

__device__ int wgs_exit_ticket;  // EXITW: moe_wgs<2> CTAs whose TMA issuer is done; the last one resets it
template <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool EXITW = false, bool BK = false, bool D8 = false, int KB = 0>
__global__ void __launch_bounds__(384, MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) moe_wgs(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,
    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,
    const float* __restrict__ GS, const int* __restrict__ units,
    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, int* __restrict__ done) {
  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;
  extern __shared__ unsigned char wg_smem_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);
  const u32 sbase = (raw + 1023) & ~1023u;
  unsigned char* smem = wg_smem_raw + (sbase - raw);
  const u32 bars = sbase + ST * WGS_SB;  // full[ST], empty[ST]
  float* red = (float*)(smem + ST * WGS_SB + 16 * ST);  // [8 warps][128 tokens]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (!done) griddep_wait();  // gate/up: moe_wgt (before it in the stream) waited for the gather before triggering it;
                              // down: per-unit waits below
  griddep_launch();
  const int ub = nunits[0], total = nunits[1] * NRT;  // the small units follow moe_wgt's ub big ones
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int g = 0;
      for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int u = item / NRT, rt = item % NRT;
        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], nq = 1;  // <= 32 rows: the 32-row box
        // token tile box: rows start .. start + 32 nq' - 1 (nq' = 1, 2 or 4), K step s
        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;
        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;
        if (MODE == 2 && done) {  // this unit's intermediate rows written by the gate/up GEMM
          while (true) {
            int v;
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + ub + u) : "memory");
            if (v >= 8 * 32) break;
            __nanosleep(128);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)
        }
        for (int s = 0; s < NSTEP; ++s, ++g) {
          const int b = g % ST;
          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);
          const u32 fb = bars + 8 * b, sb = sbase + b * WGS_SB;
          mbar_expect(fb, WGS_SB - WGS_XB + xbytes);
          tma_2d(sb, tm, 64 * s, start, fb);
          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])
            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 8 * rt, fb);
            tma_3d(sb + WGS_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);
          } else {          // 16 tiles x 512 B
            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 16 * rt, fb);
          }
          tma_3d(sb + WGS_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs
        }
      }
      if constexpr (MODE == 2 && EXITW) {  // one ticket per CTA after its last TMA issue; only the last issuer waits
        if (atomicAdd(&wgs_exit_ticket, 1) == (int)gridDim.x - 1) {
          griddep_wait();  // so the grid still can't complete before moe_wgt's down grid
          wgs_exit_ticket = 0;  // every CTA has taken its ticket: ready for the next replay
        }
      }
    }
    return;
  }
  if ((MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n" ::: "memory");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = warp - 4;  // consumer warp 0..7
  int g0 = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {
#ifdef ITEM_TL
    const long long t_item = wg_gtime();
#endif
    const int u = item / NRT, rt = item % NRT;
    const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], len = units[3 * (ub + u) + 2];
    const int nq = (len + 7) >> 3;  // 8-token groups: N = 8 nq
    if (nq >= 3) wg_sitem<MODE, 3, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);
    else if (nq == 2) wg_sitem<MODE, 2, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);
    else wg_sitem<MODE, 1, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);
#ifdef ITEM_TL
    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)
      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;
      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();
    }
#endif
  }
  if constexpr (MODE == 2 && !EXITW) griddep_wait();  // the last GEMM before moe_final: exit only once moe_wgt's
                                                      // down grid is done (EXITW: the producer's ticket does it)
}


__global__ void __launch_bounds__(1024) moe_prep_a2(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,
    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,
    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {
  __shared__ int cnt[32], off[32], order[32];
  __shared__ int last;
  const int tid = threadIdx.x, b = blockIdx.x;
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;
  __syncthreads();
  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);
  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {
    sumsq[p] = 0.f;
    const int e = ids[p] - lstart;
    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA's bucket of its expert
  }
  __syncthreads();
  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (tid < 32) {
    int c = 0;
    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }
    cnt[tid] = c;
    __syncwarp();
    units_warp(cnt, off, order, tc, units, nunits);
    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)
      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;
      const int nu = nunits[0];
      int nb = 0, nf = 0;
      for (int i0 = 0; i0 < nu; i0 += 32) {
        const int i = i0 + tid;
        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));
      }
      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]
      for (int i0 = 0; i0 < nu; i0 += 32) {
        const int i = i0 + tid;
        const bool ok = i < nu;
        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;
        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;
        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);
        if (ok) {
          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);
          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;
        }
        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);
      }
      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }
    }
    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];
    if (tid == 0) *ticket = 0;  // ready for the next call
  }
}

#ifndef M_A2P_PAIRS
#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)
#endif
__global__ void __launch_bounds__(1024) moe_prep_a2p(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,
    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,
    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {
  __shared__ int cnt[32], off[32], order[32];
  __shared__ int part[32][33];  // web-latency a2p: per warp slice, per expert
  __shared__ int last;
  const int tid = threadIdx.x, b = blockIdx.x;
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;
  __syncthreads();
  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);
  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {
    sumsq[p] = 0.f;
    const int e = ids[p] - lstart;
    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA's bucket of its expert
  }
  __syncthreads();
  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  {  // web-latency a2p: the per-expert exclusive prefix over CTAs by all 32 warps (a slice of CTAs each, then a 32 x 32 scan)
    const int w = tid >> 5, e = tid & 31, nbk = (int)gridDim.x, per = (nbk + 31) >> 5;
    const int j0 = min(nbk, w * per), j1 = min(nbk, j0 + per);
    int s = 0;
    for (int j = j0; j < j1; ++j) s += __ldcg(ccnt + j * 32 + e);
    part[w][e] = s;
    __syncthreads();
    int c = 0;
    for (int u = 0; u < w; ++u) c += part[u][e];
    if (w == 31) cnt[e] = c + s;
    for (int j = j0; j < j1; ++j) { const int v = __ldcg(ccnt + j * 32 + e); ccnt[j * 32 + e] = c; c += v; }
    __syncthreads();
  }
  if (tid < 32) {
    units_warp(cnt, off, order, tc, units, nunits);
    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)
      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;
      const int nu = nunits[0];
      int nb = 0, nf = 0;
      for (int i0 = 0; i0 < nu; i0 += 32) {
        const int i = i0 + tid;
        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));
      }
      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]
      for (int i0 = 0; i0 < nu; i0 += 32) {
        const int i = i0 + tid;
        const bool ok = i < nu;
        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;
        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;
        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);
        if (ok) {
          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);
          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;
        }
        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);
      }
      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }
    }
  }
  __syncthreads();
  for (int i = tid; i < (int)gridDim.x * 32; i += 1024) ccnt[i] += off[i & 31];  // web-latency a2p: all threads
  if (tid == 0) *ticket = 0;  // ready for the next call
}

"""

M__KERNELS: dict[str, object] = {}

M__OCC: dict[str, int] = {}

M__BITS = [(8, 0, 0), (9, 0, 1), (10, 0, 2), (17, 0, 3), (24, 1, 0), (25, 1, 1), (26, 1, 2), (1, 1, 3),
         (12, 2, 0), (13, 2, 1), (14, 2, 2), (21, 2, 3), (28, 3, 0), (29, 3, 1), (30, 3, 2), (5, 3, 3),
         (18, 4, 0), (19, 4, 1), (20, 4, 2), (27, 4, 3), (2, 5, 0), (3, 5, 1), (4, 5, 2), (11, 5, 3),
         (6, 6, 0), (7, 6, 1), (16, 6, 2), (15, 6, 3), (22, 7, 0), (23, 7, 1), (0, 7, 2), (31, 7, 3)]

M_WGS1_OPTS = {"moe_wgs<1, 6, true, 20, true, false, true, true, 2>": ["--maxrregcount=112"]}
# claude-pfclaim-h BND1: exact-name options, ahead of M_WGS1_OPTS (whose parent-name lookups the narrow / prc builds keep)
M_BND1_OPTS = {"moe_wgs<1, 6, true, 20, true, false, true, true, 2>": ["--maxrregcount=112", "--ptxas-options=-dscm=cs"],  # F0190
               "moe_wgs<2, 12, true, 20, true, true, true, true>": ["--maxrregcount=96"],  # F0238
               "moe_wgs_prc<2, 12, true, 20, true, true, true, true>": ["--maxrregcount=80"]}  # F0157
M_BND1_CV100 = ("moe_wgtf<2, 6, true, 20, true, false, true, 2>", "moe_wgtf<1, 6, true, 20, true, false, true, 2>")  # F0099 / F0088

def M__kernel(name: str, smem: int = 0):
    k = M__KERNELS.get(name)
    if k is None:
        if name.startswith(("moe_wgs", "moe_prep_a2")):  # small-unit kernels (v13s): the large path's source + M__SRC_WGS
            k = torch.cuda._compile_kernel(M__SRC + M_WG_DEFS + f"#define M_PREP_PAIRS {M_PREP_PAIRS}\n" + M__SRC_WG + M__SRC_WGS,
                                           name, compute_capability="90a",
                                           nvcc_options=M_BND1_OPTS.get(name, M_WGS1_OPTS.get(name)))  # sweep SWEEP-PFMOE #4107: a schedule pick, no arithmetic change
        elif name.startswith(("moe_wgt", "moe_xgather", "moe_prep_")):  # large-M path (sm_90a)
            k = torch.cuda._compile_kernel(M__SRC + M_WG_DEFS + f"#define M_PREP_PAIRS {M_PREP_PAIRS}\n" + M__SRC_WG, name,
                                           compute_capability="90a")
        else:
            k = torch.cuda._compile_kernel(M__SRC, name)
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        M__KERNELS[name] = k
    return k

class M__LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_char * 64)]

class M__LaunchConfig(ctypes.Structure):
    _fields_ = [("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3), ("smem", ctypes.c_uint),
                ("stream", ctypes.c_void_p), ("attrs", ctypes.POINTER(M__LaunchAttr)), ("nattrs", ctypes.c_uint)]

def M__launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    """Launch a compiled kernel on the current stream. Tensors pass as pointers, ints as int32, None as a null
    pointer. pdl=True makes it a programmatic dependent of the previous launch on the stream
    (CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION), which CUDA graphs capture as such an edge."""
    k = M__kernel(name, smem)
    keep = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_void_p(0) if a is None
            else a if isinstance(a, (ctypes.Array, ctypes._SimpleCData)) else ctypes.c_int(a)
            for a in args]  # ctypes arrays and scalars (c_float): by value
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    attr = M__LaunchAttr(id=6)  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value = (1).to_bytes(4, "little") + bytes(60)
    use = pdl and M_USE_PDL
    cfg = M__LaunchConfig((ctypes.c_uint * 3)(*grid), (ctypes.c_uint * 3)(*block), smem,
                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                        ctypes.pointer(attr) if use else None, 1 if use else 0)
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg), k.func, params, None)
    if rc != 0 and use:  # fresh-attn LFB: a refused PDL attribute: the same launch without it
        cfg.attrs, cfg.nattrs = None, 0
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg), k.func, params, None)
    assert rc == 0, f"cuLaunchKernelEx({name}) failed: {rc}"

def M__occupancy(name: str, smem: int) -> int:
    """Resident CTAs per SM for a compiled kernel (CUDA occupancy API)."""
    if name not in M__OCC:
        n = ctypes.c_int()
        lib = torch.cuda._utils._get_gpu_runtime_library()
        assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), M__kernel(name, smem).func, 128, smem) == 0
        M__OCC[name] = max(1, n.value)
    return M__OCC[name]

M_ST_SMALL = 4  # cp.async stages for batches up to 64

M_ST_LARGE = 4

M_CFG_8 = (1, 4, 4)     # 1..8 tokens

M_CFG_16 = (2, 2, 2)    # 9..16

M_CFG_64 = (2, 2, 2)    # 17..64

M_CFG_BIG = (4, 1, 1)   # 65..511

M_CFG_HUGE = (8, 1, 1)  # 512+ (prefill-sized: fewer re-decodes of each expert's weights)

def M__config(m: int) -> tuple[int, int, int, int]:
    """(token groups G, K split gate/up, K split down, pipeline stages) for batch m."""
    if m <= 8:
        return (*M_CFG_8, M_ST_SMALL)
    if m <= 16:
        return (*M_CFG_16, M_ST_SMALL)
    if m <= 64:
        return (*M_CFG_64, M_ST_SMALL)
    if m < 512:
        return (*M_CFG_BIG, M_ST_LARGE)
    return (*M_CFG_HUGE, M_ST_LARGE)

M_USE_PDL = True    # launch each kernel as a programmatic dependent of the previous one

def M__gemm_smem(g: int, ks: int, st: int) -> int:
    return st * (ks * 8 * g * 72 * 2 + 4096 + 512) + (4 * 8 * g * 32 * 4 if ks > 1 else 0)

M_SYNCWARP_MIN_M = 2  # from this batch, one-warp K slices sync with __syncwarp (5 CTAs/SM for G=1) instead of a

M_UNIT_WAIT = True  # down items wait for their unit's gate/up items (counters), not for the whole gate/up GEMM

M_FAST_SCALES = True  # use the integer E4M3 -> BF16 scale path when M_prepare() finds every scale a positive normal

M__FAST = {"ok": False}

def M__gemm_name(mode: int, g: int, ks: int, st: int, m: int) -> str:
    fast = "true" if M_FAST_SCALES and M__FAST["ok"] else "false"
    syncw = "true" if m >= M_SYNCWARP_MIN_M else "false"
    return f"moe_gemm<{mode}, {g}, {st}, {ks}, {fast}, {syncw}>"

M_LARGE_MIN = 480  # batches from here take the wgmma path (graph replay v10 vs this: 448 347 vs 344 us, 512 379 vs 341)

M_WG_UNIT = 128   # tokens per unit on the wgmma path (one 128-row token tile)

M_PREP_PAIRS = 4096  # routed pairs per CTA of the large path's two-kernel routing prep

A2P_ON = True  # prefill-attn A2P (web-latency's a2p, #3386 step 0): at p >= A2P_MIN_PAIRS the prep runs moe_prep_a2p / _b1k

M_A2P_PAIRS = 1024  # pairs per CTA there (the CUDA text's #define M_A2P_PAIRS)

A2P_MIN_PAIRS = 65536  # the 16K cases (T x top-k 8); T3012 / T753 keep the 4096-pair prep

M_PREP_MULTI_MIN = 0  # from this batch (and M_LARGE_MIN) the routing prep runs over many CTAs (moe_prep_a / _b)

M_NSTEP_PY = M_KD // 64  # 64-wide K steps

M_WG_ST = 6       # stages of the wgmma path's TMA ring

M_N48 = 1  # moescale: 1 = moe_wgt<..., N48> (units of 25-48 tokens on wgmma N 48); 0 = the parent's moe_wgt

M_N48_MIN = 512  # moescale N48 from here; box7 re-time 10-26 01:0x (box21, 13.0.88, seed-balanced): T753 s -1.01,

M_WG_DEFS = ""    # extra #defines for the large path's source (probes: "#define ITEM_TL\n" = per-item timeline)

def M__wg_smem(st: int) -> int:
    return 1024 + st * (16384 + 8 * 1152) + 16 * st + 8 * 128 * 4 + M__epi_smem(True)  # align slack, ring, mbarriers, CTA reduce (+ lab epi staging)

M_NH = 1  # lab nh (mk_nh.py): moe_wgt / moe_wgs decode the M__BITS_N code copy with dec2n

M_D8 = 1  # prefill-attn mk_d8.py: 1 = moe_wgt / moe_wgs decode the M__BITS_N8 copies with box3's dec8 (bitwise

M_EPI = 20  # lab epi (mk_epi.py): moe_wgt / moe_wgs epilogue variant (template parameter)

def M__wg_name(mode: int, st: int, n48=None) -> str:
    n48 = M_N48 if n48 is None else n48
    return (f"moe_wgt<{mode}, {st}, {'true' if M_FAST_SCALES and M__FAST['ok'] else 'false'}, {M_EPI}, {'true' if M_NH else 'false'}"
            + ((", true, true>" if n48 else ", false, true>") if M_D8  # prefill-attn mk_d8.py: box3 DEC8
               else ", true>" if n48 else ">"))  # moescale N48: the OFF name is the parent's, so its kernel is the parent's

def M__wgs_name(mode: int, st: int) -> str:
    xw = mode == 2 and M_WGS_EXITW
    return (f"moe_wgs<{mode}, {st}, {'true' if M_FAST_SCALES and M__FAST['ok'] else 'false'}, {M_EPI}, {'true' if M_NH else 'false'}"
            + (f", {'true' if xw else 'false'}, {'true' if M_WGS_BK else 'false'}, true>" if M_D8  # box3 DEC8
               else f", {'true' if xw else 'false'}, true>" if M_WGS_BK else ", true>" if xw else ">"))  # OFF: the parent's names

def M__epi_smem(large: bool) -> int:
    """lab epi staging bytes after the CTA reduce area: gate/up 32 KB (large kernel only), down 8 KB"""
    return 32768 if large and M_EPI in (2, 14, 17) else 8192 if M_EPI in (16, 17, 19, 20) else 0

def M__wgs_smem(st: int) -> int:
    return M__wg_smem(st) if M_WGS_CTAS == 1 else 1024 + st * (4096 + 8 * 1152) + 16 * st + 8 * 128 * 4 + M__epi_smem(False)

def M__tmap(t: torch.Tensor, dtype: int, dims, strides, box, swizzle: int) -> ctypes.Array:
    """CUtensorMap (cuTensorMapEncodeTiled) over t's memory: dims/box in elements (innermost first), strides in bytes
    of dims 1.., out-of-bounds elements read as zeros. Encoded on the host (a captured graph keeps the bytes)."""
    n = len(dims)
    tm = (ctypes.c_uint64 * 16)()
    rc = torch.cuda._utils._get_gpu_runtime_library().cuTensorMapEncodeTiled(
        tm, dtype, n, ctypes.c_void_p(t.data_ptr()), (ctypes.c_uint64 * n)(*dims), (ctypes.c_uint64 * (n - 1))(*strides),
        (ctypes.c_uint32 * n)(*box), (ctypes.c_uint32 * n)(*([1] * n)), 0, swizzle, 3, 0)  # interleave none, L2 256B
    assert rc == 0, f"cuTensorMapEncodeTiled failed: {rc}"
    return tm

def M__tmap_rows(t: torch.Tensor, rows: int = 128) -> ctypes.Array:
    """Token tiles of a bf16 [n, 4096] tensor: `rows` rows x 64 columns per box, 128B swizzle (the wgmma B layout)."""
    return M__tmap(t, 9, (M_KD, t.shape[0]), (t.stride(0) * 2,), (64, rows), 3)  # BFLOAT16, SWIZZLE_128B

def M__tmap_weights(state: dict) -> None:
    """Tensor maps over the packed codes [expert * tiles][64 steps][512 B] and scales [expert * pairs][64][128 B]
    (as uint16): one box = one K step of 8 consecutive tiles (gate/up: twice per stage), 16 tiles (down), 8 pairs."""
    for w, sc, tiles, box_tiles in (("w13", "s13", 512, 8), ("w2", "s2", 256, 16)):
        state["tm_" + w] = M__tmap(state[w], 1, (256, M_NSTEP_PY, M_N_LOCAL * tiles), (512, 512 * M_NSTEP_PY), (256, 1, box_tiles), 0)
        state["tm_" + sc] = M__tmap(state[sc], 1, (64, M_NSTEP_PY, M_N_LOCAL * tiles // 2), (128, 128 * M_NSTEP_PY), (64, 1, 8), 0)
        if w == "w13" and "w13p" in state:  # box 7 mk_w13p: the row-permuted copy (same layout of boxes)
            state["tm_w13p"] = M__tmap(state["w13p"], 1, (256, M_NSTEP_PY, M_N_LOCAL * tiles), (512, 512 * M_NSTEP_PY), (256, 1, box_tiles), 0)
            state["tm_s13p"] = M__tmap(state["s13p"], 1, (64, M_NSTEP_PY, M_N_LOCAL * tiles // 2), (128, 128 * M_NSTEP_PY), (64, 1, 8), 0)
        if w + "n" in state:  # nh copy (same layout of boxes)
            state["tm_" + w + "n"] = M__tmap(state[w + "n"], 1, (256, M_NSTEP_PY, M_N_LOCAL * tiles), (512, 512 * M_NSTEP_PY), (256, 1, box_tiles), 0)
        k8 = w + ("p8" if w == "w13" else "n8")  # box3 DEC8 copies (same layout of boxes)
        if k8 in state:
            state["tm_" + k8] = M__tmap(state[k8], 1, (256, M_NSTEP_PY, M_N_LOCAL * tiles), (512, 512 * M_NSTEP_PY), (256, 1, box_tiles), 0)
    state["tm_ptr"] = M__tm_key(state)  # fresh-prefill TMFIX: the addresses these maps bake


M__TM_KEYS = ("w13", "s13", "w2", "s2", "w13p", "s13p", "w13n", "w2n", "w13p8", "w2n8")  # fresh-prefill TMFIX: every mapped tensor


def M__tm_key(state: dict) -> tuple:
    return tuple(state[k].data_ptr() for k in M__TM_KEYS if k in state)

def M__experts_wg(x: torch.Tensor, prep: dict, state: dict, norm=None) -> torch.Tensor:
    """Large-M M_experts(): moe_xgather (x rows in expert order, fragment K order; with norm = (FP32 weight, eps)
    _norm_scatter_kernel instead: the RMSNorm x * rsqrt(mean x^2 + eps) * weight once per token, written to each of its
    routes), the two wgmma GEMMs, moe_final."""
    if state.get("tm_ptr") != M__tm_key(state):  # fresh-prefill TMFIX (STATECOPY L4191): a cloned state re-encodes its own maps
        M__tmap_weights(state)
    m = prep["m"]
    p = m * 8
    dev = x.device
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    xg = prep["xg"] if "xg" in prep else torch.empty((p, M_KD), dtype=torch.bfloat16, device=dev)  # claude-pfgap-h ZPAD
    grid = (min((p + 7) // 8, 8 * sms), 1, 1)
    if norm is None:
        M__launch("moe_xgather", grid, (256, 1, 1), [x, prep["pos"], p, xg], pdl=True)
    else:
        w, eps = norm
        assert w.dtype == torch.float32 and w.shape == (M_KD,) and w.is_contiguous()
        _norm_scatter_kernel[(m,)](x, w, prep["pos"], xg, N=M_KD, eps=eps, BLOCK=M_KD, EARLY=m < 2048, num_warps=8,
                                   launch_pdl=True)
    inter = prep["inter"] if "inter" in prep else torch.empty((p, M_KD), dtype=torch.bfloat16, device=dev)  # claude-pfgap-h ZPAD
    y = torch.empty((xg.shape[0], M_KD), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, M_KD), dtype=torch.bfloat16, device=dev)
    smem = M__wg_smem(M_WG_ST)
    for mode, w, sc, gs, xin, nrt in ((1, "w13", "s13", "gs13", xg, 32), (2, "w2", "s2", "gs2", inter, 16)):
        p13 = mode == 1 and M_EPI in (19, 20)  # box 7 mk_w13p
        args = [M__tmap_rows(xin), M__tmap_rows(xin, 64), M__tmap_rows(xin, 32),
                state["tm_w13p8" if M_D8 else "tm_w13p"] if p13 else state["tm_" + w + ("n8" if M_D8 else "n" if M_NH else "")], state["tm_s13p"] if p13 else state["tm_" + sc], state[gs],
                prep["units2"], prep["nunits2"], inter, y, prep["sumsq"], state["nw1"], prep["done"]]
        grid = (min(prep["max_units"] * nrt, sms), 1, 1)
        bundle_name = M__wg_name(mode, M_WG_ST, M_N48 and m >= M_N48_MIN)
        bundle_args = args
        if PF_BUNDLE and m >= 8192:
            assert bundle_name.startswith("moe_wgt_prc2<")
            bundle_name = bundle_name.replace("moe_wgt_prc2<", "moe_wgt_bundle<", 1)
            if mode == 2:
                bundle_args = args.copy()
                bundle_args[-2] = state["bundle_nw4"]
        M__launch(bundle_name, grid, (384, 1, 1), bundle_args, smem, pdl=True)   # units of > M_WGS_MAX tokens (moescale N48 at >= M_N48_MIN tokens only)
        if prep.get("fold") and not FOLD_ORDER:  # claude-tailb-h FOLD: the fold units on moe_wgtf, between the big and the tiny pass
            M__launch(M__wgtf_name(mode, prep["fold"]), (min(prep["max_fold"] * nrt, FOLD_CTAS), 1, 1), (384, 1, 1), args, M__wgtf_smem(), pdl=True)
        ctas = M_WGS_GU_CTAS if mode == 1 else M_WGS_DN_CTAS
        tiny_name = M__wgs_name(mode, M_WG_ST)
        tiny_args = args
        if m <= 1024 and (M_NARROW_X & (1 << (mode - 1))):
            tiny_name = tiny_name.replace("moe_wgs<", "moe_wgs_narrow<", 1)
            tiny_args = [M__tmap_rows(xin, 24), M__tmap_rows(xin, 16), M__tmap_rows(xin, 8)] + args[3:]
        tiny_name = M__wgs_prc_name(tiny_name, mode, m)
        M__launch(tiny_name, (min(prep["max_units"] * nrt, ctas * sms), 1, 1), (384, 1, 1), tiny_args,
                  M__wgs_smem(M_WG_ST, mode), pdl=True)  # the small ones (fresh-prefill diet: mode-1 ring depth)
        if prep.get("fold") and FOLD_ORDER:  # claude-tailb2-h CO-RUN: the fold units after the tiny pass
            M__launch(M__wgtf_name(mode, prep["fold"]), (min(prep["max_fold"] * nrt, FOLD_CTAS), 1, 1), (384, 1, 1), args, M__wgtf_smem(), pdl=True)
    if M_FIN_NAME == "moe_final":  # the original one-CTA-per-(token, half) kernel (kept for paired A/B)
        M__launch("moe_final", (m, 2, 1), (256, 1, 1), [y, prep["pos"], prep["tw"], prep["sumsq"], state["nw1"], out], pdl=True)
    else:
        M__launch(M_FIN_NAME, (min(2 * m, M__fin_ctas(sms)), 1, 1), (256, 1, 1),
                  [y, prep["pos"], prep["tw"], prep["sumsq"], state["nw1"], out, 2 * m], pdl=True)  # box 2: persistent
    return out

M_FIN_NAME = "moe_final_c<2, 3, 6>"  # box 2 (mk_fin.py): the large path's moe_final

def M__fin_ctas(sms: int) -> int:
    """Persistent grid of the large path's moe_final: SMs x its resident CTAs (256 threads), even (a CTA keeps its half)."""
    if "fin" not in M__OCC:
        n = ctypes.c_int()
        lib = torch.cuda._utils._get_gpu_runtime_library()
        assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), M__kernel(M_FIN_NAME).func, 256, 0) == 0
        M__OCC["fin"] = max(1, n.value)
    c = sms * M__OCC["fin"]
    return c - (c & 1)

M__BITS_N = [(6, 0, 0), (7, 0, 1), (8, 0, 2), (15, 0, 3), (22, 1, 0), (23, 1, 1), (24, 1, 2), (31, 1, 3), (2, 2, 0), (3, 2, 1), (4, 2, 2), (11, 2, 3), (18, 3, 0), (19, 3, 1), (20, 3, 2), (27, 3, 3), (0, 4, 0), (9, 4, 1), (10, 4, 2), (17, 4, 3), (16, 5, 0), (25, 5, 1), (26, 5, 2), (1, 5, 3), (12, 6, 0), (13, 6, 1), (14, 6, 2), (21, 6, 3), (28, 7, 0), (29, 7, 1), (30, 7, 2), (5, 7, 3)]  # box 1's nh layout (dec2n)

M__BITS_N8 = [(6, 0, 0), (7, 0, 1), (8, 0, 2), (15, 0, 3), (22, 1, 0), (23, 1, 1), (24, 1, 2), (31, 1, 3), (28, 2, 0), (29, 2, 1), (30, 2, 2), (5, 2, 3), (12, 3, 0), (13, 3, 1), (14, 3, 2), (21, 3, 3), (4, 4, 0), (0, 4, 1), (1, 4, 2), (3, 4, 3), (20, 5, 0), (16, 5, 1), (17, 5, 2), (19, 5, 3), (25, 6, 0), (26, 6, 1), (27, 6, 2), (2, 6, 3), (9, 7, 0), (10, 7, 1), (11, 7, 2), (18, 7, 3)]  # box3 DEC8 layout (dec8; check_layout.py)

def M__w13_perm(device) -> torch.Tensor:
    """Row order of the EPI 19 gate/up copy (box 7 mk_w13p): new row 16 T + r <- feature F(T, r) of each half."""
    t = torch.arange(M_KD // 16, device=device)[:, None]
    r = torch.arange(16, device=device)[None, :]
    f = (64 * (t >> 2) + 16 * ((r & 7) >> 1) + 4 * (t & 3) + 2 * (r >> 3) + (r & 1)).reshape(-1)
    return torch.cat([f, f + M_KD])

def M__pack_codes(w: torch.Tensor, bits=None) -> torch.Tensor:
    """uint8 [N, K/2] (low nibble = even k) -> uint8 [N/16, 64, 32, 16]: per (16-row tile, 64-wide K step), lane
    r0*4+c gets rows r0, r0+8 at k = 64*step + 16c + 4j + v (j = MMA k16 block, v = 0..3) as 4 words (word j =
    block j); a0..a7 = (r0,v0), (r0,v1), (r0+8,v0), (r0+8,v1), (r0,v2), (r0,v3), (r0+8,v2), (r0+8,v3), the
    m16n8k16 A fragment, placed bit by bit as M__BITS says."""
    n = w.shape[0]
    codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, M_KD)
    c = codes.view(n // 16, 2, 8, 64, 4, 4, 4).to(torch.int64)  # [tile, h (row r0 / r0+8), r0, step, c, j, v]
    vals = [c[:, h, ..., v] for h, v in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3))]
    word = torch.zeros_like(vals[0])
    for bit, i, b in (bits or M__BITS):
        word |= ((vals[i] >> b) & 1) << bit
    by = torch.stack([((word >> (8 * i)) & 0xFF).to(torch.uint8) for i in range(4)], -1)  # [tile, r0, step, c, j, 4]
    return by.permute(0, 2, 1, 3, 4, 5).contiguous().view(n // 16, 64, 32, 16)

def M__pack_scales(sf: torch.Tensor, mode: int) -> torch.Tensor:
    """float8_e4m3fn [N, 256] -> uint8 [pairs, 64, 32, 4]: per (tile pair, 64-wide K step), lane r0*4+c gets the
    scales of k16-block 4*step + c for rows r0, r0+8 of the pair's first tile, then of its second tile. Pairs:
    (t, 256 + t) for gate/up (mode 1), (2t, 2t + 1) for down (mode 2)."""
    n = sf.shape[0]
    s = sf.view(torch.uint8).view(n // 16, 2, 8, 64, 4)  # [tile, h, r0, step, c]
    s = s.view(2, n // 32, 2, 8, 64, 4) if mode == 1 else s.view(n // 32, 2, 2, 8, 64, 4).transpose(0, 1)
    return s.permute(1, 4, 3, 5, 0, 2).contiguous().view(n // 32, 64, 32, 4)  # [pair, step, r0, c, tile, h]

def M_prepare(weights: Weights) -> dict:
    lo, n = 0, M_N_LOCAL  # ep8: this GPU's M_experts 0-31
    w13 = torch.stack([M__pack_codes(weights["w13"][e]) for e in range(lo, lo + n)])
    s13 = torch.stack([M__pack_scales(weights["w13_sf"][e], 1) for e in range(lo, lo + n)])
    w2 = torch.stack([M__pack_codes(weights["w2"][e]) for e in range(lo, lo + n)])
    w13n = torch.stack([M__pack_codes(weights["w13"][e], M__BITS_N) for e in range(lo, lo + n)])  # nh: wgmma path
    w2n = torch.stack([M__pack_codes(weights["w2"][e], M__BITS_N) for e in range(lo, lo + n)])
    pm = M__w13_perm(weights["w13"].device)  # box 7 mk_w13p: rows of the EPI 19 copy (full-sector gate/up stores)
    w13p = torch.stack([M__pack_codes(weights["w13"][e][pm], M__BITS_N) for e in range(lo, lo + n)])
    s13p = torch.stack([M__pack_scales(weights["w13_sf"][e][pm], 1) for e in range(lo, lo + n)])
    w13p8 = torch.stack([M__pack_codes(weights["w13"][e][pm], M__BITS_N8) for e in range(lo, lo + n)])  # box3 DEC8 copies
    w2n8 = torch.stack([M__pack_codes(weights["w2"][e], M__BITS_N8) for e in range(lo, lo + n)])
    # integer scale conversion is exact for positive normal E4M3 (sign 0, exponent field 1..15); else the cvt path
    M__FAST["ok"] = all(bool(((b & 0x80) == 0).all() and ((b & 0x78) != 0).all())
                      for b in (weights["w13_sf"][lo:lo + n].view(torch.uint8), weights["w2_sf"][lo:lo + n].view(torch.uint8)))
    s2 = torch.stack([M__pack_scales(weights["w2_sf"][e], 2) for e in range(lo, lo + n)])
    for m in (1, 2, 16, 64, 128, 512):
        g, ks1, ks2, st = M__config(m)
        for mode, ks in ((1, ks1), (2, ks2)):
            M__occupancy(M__gemm_name(mode, g, ks, st, m), M__gemm_smem(g, ks, st))
    for mode in (1, 2):
        M__kernel(M__wg_name(mode, M_WG_ST, 0), M__wg_smem(M_WG_ST))
        M__kernel(M__wg_name(mode, M_WG_ST, 1), M__wg_smem(M_WG_ST))  # moescale N48: both, for same-module A/B
        M__kernel(M__wgs_name(mode, M_WG_ST), M__wgs_smem(M_WG_ST, mode))  # fresh-prefill DNST: the mode's own ring depth
    for name in ("moe_xgather", "moe_prep_a", "moe_prep_a2", "moe_prep_b", "moe_prep_padzero"):  # claude-pfgap-h ZPAD
        M__kernel(name)
    M__kernel("moe_prep")
    M__kernel("moe_final")
    M__fin_ctas(torch.cuda.get_device_properties(0).multi_processor_count)  # compiles M_FIN_NAME
    torch.cuda.synchronize()
    state = {
        "local": (lo, n),
        "w13": w13, "s13": s13, "gs13": weights["w13_gs"][lo:lo + n].float().contiguous(),
        "w2": w2, "s2": s2, "gs2": weights["w2_gs"][lo:lo + n].float().contiguous(),
        "w13n": w13n, "w2n": w2n, "w13p": w13p, "s13p": s13p, "w13p8": w13p8, "w2n8": w2n8,
        "nw1": (1.0 + weights["post_norm_w"].float()).to(torch.bfloat16).contiguous(),  # BF16(1 + w) as SGLang, kept BF16
        "ticket": torch.zeros(1, dtype=torch.int32, device=w13.device),  # moe_prep_a's last-CTA counter (self-resetting)
    }
    M__tmap_weights(state)
    return state

def M_route_prep(topk_ids: torch.Tensor, topk_weights: torch.Tensor, local_start, state: dict) -> dict:
    """Routing only (moe_prep): no hidden states needed, so it can run early on a side stream. local_start is an
    int or a device int32 tensor of shape [1] (read on the GPU, graph-safe). Returns the tables M_experts() uses."""
    ids = topk_ids.contiguous()
    assert ids.dim() == 2 and ids.shape[1] == 8, "top-8 routing"
    m = ids.shape[0]
    p = m * 8
    tc = M_WG_UNIT if m >= M_LARGE_MIN else 8 * M__config(m)[0]
    max_units = M_N_LOCAL + (p + tc - 1) // tc
    dev = ids.device
    zp = ZPAD_ON and M_LARGE_MIN <= m and (PF_BUNDLE or m <= ZPAD_MAX_T) and tc == 128  # claude-pfgap-h ZPAD (read per call; T753 / T3012 only, #11682: 16K +4.8..+8 us)
    ph = p + ZPAD_ROWS if zp else p  # position headroom for the padded expert rows (< 32 per expert)
    fold = FOLD_ON if FOLD_ON and tc == 128 and M_LARGE_MIN <= m and not (PF_BUNDLE and m >= 8192) else 0  # claude-tailb-h FOLD (read per call; no 16K twin)
    iw = torch.empty(4 * max_units + 1 + p + ph, dtype=torch.int32, device=dev)
    iw2 = torch.empty(3 * max_units + 3, dtype=torch.int32, device=dev)  # v13s: units2 (big, then small), nunits2
    units2, nunits2 = iw2[:3 * max_units], iw2[3 * max_units:]
    o = 3 * max_units
    units, nunits, done = iw[:o], iw[o:o + 1], iw[o + 1:o + 1 + max_units]
    stok, pos = iw[o + 1 + max_units:o + 1 + max_units + ph], iw[o + 1 + max_units + ph:]
    sumsq = torch.empty(ph, dtype=torch.float32, device=dev)
    zbuf = {}
    dev_ls = isinstance(local_start, torch.Tensor)
    ls0, lsp = (0, local_start) if dev_ls else (int(local_start), None)
    if m >= M_LARGE_MIN and m >= M_PREP_MULTI_MIN:  # many pairs: the prep over CTAs of M_PREP_PAIRS pairs each
        a2p = A2P_ON and p >= A2P_MIN_PAIRS  # prefill-attn A2P: 1024-pair CTAs + the parallel last-CTA prefix
        pp = M_A2P_PAIRS if a2p else M_PREP_PAIRS
        nb = (p + pp - 1) // pp
        ccnt = torch.empty(nb * 32, dtype=torch.int32, device=dev)
        M__launch("moe_prep_a2p" if a2p else "moe_prep_a2", (nb, 1, 1), (1024, 1, 1),
                [ids, p, ls0, lsp, tc | (int(zp) << 16) | (int(RS_ON and m >= M_LARGE_MIN) << 17) | (int(fold != 0) << 18), units, nunits, pos, sumsq, done, max_units, ccnt, state["ticket"], units2, nunits2])
        M__launch("moe_prep_b1k" if a2p else "moe_prep_b", (nb, 1, 1), (1024, 1, 1), [ids, p, ls0, lsp, ccnt, stok, pos], pdl=True)
        if zp:  # claude-pfgap-h ZPAD: gate/up input and down input with their pad rows zeroed here, on the side stream under the pooler
            zbuf = {"xg": torch.empty((ph, M_KD), dtype=torch.bfloat16, device=dev),
                    "inter": torch.empty((ph, M_KD), dtype=torch.bfloat16, device=dev)}
            M__launch("moe_prep_padzero", (max_units, 1, 1), (256, 1, 1), [units, nunits, zbuf["xg"], zbuf["inter"], sumsq, p, ph])
    else:
        M__launch("moe_prep", (1, 1, 1), (1024, 1, 1),
                [ids, p, ls0, lsp, tc, units, nunits, stok, pos, sumsq, done, max_units])
    return {"m": m, "max_units": max_units, "units": units, "nunits": nunits, "units2": units2, "nunits2": nunits2,
            "fold": fold, "max_fold": min(M_N_LOCAL, p // 129),  # claude-tailb-h FOLD
            "stok": stok, "pos": pos,
            "sumsq": sumsq, "done": done, "tw": topk_weights.contiguous(), **zbuf}

def M_experts(x: torch.Tensor, prep: dict, state: dict, norm=None) -> torch.Tensor:
    """The gate/up GEMM, down GEMM and weighted norm-sum for the routes in prep: bfloat16 [T, 4096]. norm = (FP32
    weight [4096], eps): x is the un-normalized input and its RMSNorm (x * rsqrt(mean x^2 + eps) * weight, BF16)
    is applied here first (fused into the large path's gather)."""
    x = x.contiguous()
    m = prep["m"]
    assert x.shape == (m, M_KD) and x.dtype == torch.bfloat16
    if m >= M_LARGE_MIN:
        return M__experts_wg(x, prep, state, norm)
    assert norm is None, "the fused RMSNorm is a large-batch path option (m >= M_LARGE_MIN)"
    p = m * 8
    g, ks1, ks2, st = M__config(m)
    dev = x.device
    inter = torch.empty((p, M_KD), dtype=torch.bfloat16, device=dev)
    y = torch.empty((p, M_KD), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, M_KD), dtype=torch.bfloat16, device=dev)
    for mode, ks, w, sc, gs, xin, nc in ((1, ks1, "w13", "s13", "gs13", x, 64 * ks1), (2, ks2, "w2", "s2", "gs2", inter, 32 * ks2)):
        smem = M__gemm_smem(g, ks, st)
        name = M__gemm_name(mode, g, ks, st, m)
        grid = min(prep["max_units"] * nc, torch.cuda.get_device_properties(dev).multi_processor_count * M__occupancy(name, smem))
        M__launch(name, (grid, 1, 1), (128, 1, 1), [state[w], state[sc], state[gs], xin, prep["units"], prep["nunits"],
                                                  prep["stok"], inter, y, prep["sumsq"], state["nw1"],
                                                  prep["done"] if M_UNIT_WAIT else None, 64 * ks1], smem, pdl=True)
    M__launch("moe_final", (m, 2, 1), (256, 1, 1), [y, prep["pos"], prep["tw"], prep["sumsq"], state["nw1"], out], pdl=True)
    return out

@triton.jit
def _norm_scatter_kernel(x, w, pos, xg, N: tl.constexpr, eps, BLOCK: tl.constexpr, EARLY: tl.constexpr = False):
    """_rmsnorm_w_kernel's row (the same code and launch, so the same bits), written straight to each of the token's
    local routes in moe_xgather's fragment K order: in each 64-element group, element 2 (a + 8 m) + h goes to
    2 (4 a + m) + h. pos [T * 8]: the route's row in xg, -1 for another GPU's expert. Launched as a programmatic dependent
    of the pooler GEMM; EARLY lets the gate/up GEMM after it launch at once (it waits for this grid before reading)."""
    tl.extra.cuda.gdc_wait()
    if EARLY:
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    v = tl.load(x + row * N + c, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(v * v, 0) / N + eps)
    g = tl.load(w + c, mask=m, other=0.0).to(tl.float32)
    y = (v * r * g).to(tl.bfloat16)
    y = tl.reshape(tl.permute(tl.reshape(y, (BLOCK // 64, 4, 8, 2)), (0, 2, 1, 3)), (BLOCK,))
    for s in tl.static_range(8):
        q = tl.load(pos + row * 8 + s)
        tl.store(xg + q * N + c, y, mask=q >= 0)

M_KB2 = 0  # moe-mech KB2: 0 = parent; 2 = KB2 (2 k16 blocks per group); 4 = KB4 (a whole step per group); moe_wgs<2>

M_KB2_GU = 2  # fresh-prefill TINY-UNIFORM-DIET (merged 10-28, #3962: T753 -0.56 / -0.52 us both orders): the same groups on the tiny gate/up moe_wgs<1> (0 = parent; 2 / 4)

M_DN_ST = 12  # fresh-prefill DNST (merged 10-28, #4035: T753 -1.37 / -1.25 us both orders; moe-mech #3973): moe_wgs<2>'s ring depth (0 = M_WG_ST, today 6; 10 / 12 at 146 / 173 KB, 1 CTA/SM)

M_WGS_ST1 = 0  # fresh-prefill TINY-UNIFORM-DIET: moe_wgs<1>'s ring depth (0 = M_WG_ST, today 6; 4 = a power-of-two ring)

_kb2_wgs_name = M__wgs_name

_kb2_wgs_smem = M__wgs_smem

def M__wgs_name(mode: int, st: int) -> str:  # moe-mech KB2 + fresh-prefill diet: DEC8 names only
    if mode == 1 and M_WGS_ST1:
        st = M_WGS_ST1
    if mode == 2 and M_DN_ST:  # fresh-prefill DNST (moe-mech #3973)
        st = M_DN_ST
    n = _kb2_wgs_name(mode, st)
    kb = M_KB2 if mode == 2 else M_KB2_GU
    return n[:-1] + f", {kb}>" if kb and M_D8 else n

def M__wgs_smem(st: int, mode: int = 0) -> int:  # fresh-prefill diet: moe_wgs<1>'s ring depth
    return _kb2_wgs_smem(M_WGS_ST1 if mode == 1 and M_WGS_ST1 else M_DN_ST if mode == 2 and M_DN_ST else st)


# ---- ft-prefill-rul0 KEELL-HYB: our prefill MoE (abhishekgahlot2's prefill row 37af105f) from HYB_MIN_T tokens ----
HYB_ON = True  # runtime switch (read per call): False = keell's own MoE path
HYB_MIN_T = 512  # from this many tokens the MoE runs on our kernels (judge profiles: ours faster at 753, 3012 and 16384 tokens; one threshold, not a shape list)
_hyb_prepare_keell = prepare


def prepare(weights):
    st = _hyb_prepare_keell(weights)
    st["hyb_moe"] = M_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                               "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                               "post_norm_w": weights["post_expert_norm"]})
    st["hyb_pre_w32"] = (weights["pre_expert_norm"] + 1.0).float().contiguous()  # bf16(1 + w), as our row's norm module gives it
    torch.cuda.synchronize()
    return st


# ---- okc-research DRAM16 (mk_dram.py; FIRSTTURN.md Bet 2 step 1): 16K pooler / qkv on 256x160 1x2x1 tiles (fewer DRAM re-reads) ----
M_DRAM16 = 1  # per-call bitmask: 1 = pooler 16K wide, 2 = qkv 16K wide, 4 = both on pin twins (plan-path A/A); 0 = the row
# (T, name) -> (wide config, pin-twin config); config = [algo, tile, split-K, reduction, swizzle, custom, stages, inner, cluster].
# Wide: step 0's best bitwise arm (#8892). Twins: the row's picks (128x160 2x1 custom 1; 192x192 2x1 custom 4) with explicit clusters.
_DRAM16_CFG = {
    (16384, "pooler"): ([66, 503, 1, 0, 0, 15, 35, 0, 5], [66, 29, 1, 0, 0, 1, 35, 0, 3]),  # ft-prefill-rul0 BUNDLE-PIN2: okc-research #9032 wide pick 256x168 1x2x1 custom 15 (c5 -22.41 us on DRAM16, bitwise)
    (16384, "qkv"): ([66, 502, 1, 0, 0, 7, 35, 0, 5], [66, 209, 1, 0, 0, 4, 35, 0, 3]),
}


def _dram16_plans(st):
    """(T, name, kind) -> ("lt2", handle) for every plan whose output is bitwise the row's own pick on a random input."""
    out = {}
    lt = st.get("lt")
    if lt is None or not st.get("lt_choice"):
        print("DRAM16 no cuBLASLt picks: every arm is the row", flush=True)
        return out
    gen = torch.Generator(device="cuda").manual_seed(16)
    for (T, name), cfgs in _DRAM16_CFG.items():
        wn, f32 = LT_GEMMS[name]
        w = st[wn]
        x = (torch.randn((T, w.shape[1]), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
        base = _mm(st, x, name)
        for kind, cfg in zip(("wide", "twin"), cfgs):
            h = lt.lt2_add(T, w.shape[0], w.shape[1], f32, 0, cfg, st["lt_ws"].numel())
            ok = h >= 0
            if ok:
                o = torch.empty_like(base)
                lt.lt2_run(h, x, w, w, o, st["lt_ws"])
                torch.cuda.synchronize()
                ok = bool(torch.equal(o, base))
            print(f"DRAM16 T={T} {name} {kind} cfg {cfg}: {'kept (bitwise == the row pick)' if ok else 'REJECTED (not offered or not bitwise)'}",
                  flush=True)
            if ok:
                out[(T, name, kind)] = ("lt2", h)
        del x, base
    torch.cuda.empty_cache()
    return out


_dram16_row_mm = _mm


def _mm(st, x, name, side=False):
    """The row's _mm; with M_DRAM16 set, the 16K pooler / qkv call runs on its DRAM16 plan instead of the row's pick."""
    k = int(M_DRAM16)
    kind = "twin" if k & 4 else "wide" if (name == "pooler" and k & 1) or (name == "qkv" and k & 2) else None
    alt = st.get("dram16", {}).get((x.shape[0], name, kind)) if kind else None
    if alt is None:
        return _dram16_row_mm(st, x, name, side)
    ch, key = st["lt_choice"], (x.shape[0], name)
    prev = ch.get(key)
    ch[key] = alt
    try:
        return _dram16_row_mm(st, x, name, side)
    finally:
        if prev is None:
            del ch[key]
        else:
            ch[key] = prev


# ---- ft-prefill-rul0 ATT-PDL (PUSH2 prefill form A): the q / k prep -> gather edge as PDL, the lens add folded into the input ----
ATT_FAST = True  # runtime switch (read per call): False = the row b9139838's exact attention chain
ATT_PDL_MIN_BLKS = 64  # requests x gather blocks (128 keys) from which ATT_FAST applies (#8671: c0's ~24 lost, c1 / c2's 631 / 96 won)


# ---- ft-prefill-rul0 BUNDLE-PIN (team-lead 22:5x): the 16K qkv GEMM pinned to the row's usual pick (okc-research #2666 twin, bitwise),
# so prepare never races near-equal algorithms there (LT_PIN is read by _init_lt in prepare, after this line runs) ----
LT_PIN[(16384, "qkv")] = (209, 1, 0, 4)  # (tile id, split-K, reduction, custom option): 192x192, custom 4


# ---- okc-research ATT-FOLD (mk_fold.py; PREFILL-MAP form 1): the lens fold without the PDL gather where ATT_FAST's gate is off ----
ATT_FOLD = True  # runtime switch (read per call): True = lens_full from data["cache_seqlens"] at every case; False = the bundle


# ---- ft-prefill-rul0 ZH_PERS (mk_pers.py; FMHA7-SPLIT #9447 bundle, PERSIST): the non-split windowed fmha7 (c2 / c5) as the persistent fmha7p ----
ZH_PERS = True  # runtime switch (read per call): True = fmha7p for the split-1 windowed attention


# ---- okc-research ILPDB (okc/muse_prefill_layer/okc_research/ilpdb/mk_ilpdb.py on the row 67bc9d65; #10708): the split full-attention fmha7
# (c1 / c3 / c4 / c6 / c7) launches with no warpgroup ring and, at nc 3, Q from shared memory: bitwise == the row's launch, -2.0 / -2.8% of the
# call at c1, -0.5% at c3 (RP1 #3536) ----
ZH_ILPDB = True  # runtime switch (read per call): True = the ILPDB launch; False = the row's
ZH_AA = False  # no effect: the A/A arm's flip in hyb_run.py --switch ZH_AA


# ---- claude-pfgap-h ZPAD-PF (okc/muse_prefill_layer/claude_pfgap_h/zpad/mk_zpad.py on ILPDB 419b858a): each local expert's rows padded to
# the wgmma width of its last unit and the pad rows of xg / inter zeroed on the side stream (moe_prep_padzero), so moe_wgt / moe_wgs pad
# columns multiply zeros (BET2-ZO #8724 operand-driven clock); per-route GEMM rows bitwise == off ----
FOLD_ON = 2  # claude-tailb-h FOLD (mk_fold.py), read per call: 0 = st3, 152 = FOLD152, 1 = FOLDX (N 136 / 144 / 152)
RS_ON = True  # prefsmall UNIT-RS (mk_st3.py), read per call in M_route_prep: tc bit 17
ZPAD_ON = True  # runtime switch (read per call in M_route_prep): False = the base's packed layout
ZPAD_ROWS = 1024  # position headroom: > 32 experts x 31 (the widest pad, 65 -> 96 or 97 -> 128 rows)
ZPAD_MAX_T = 4096  # largest token count that pads: c0..c3 gain (#11682 K: c0 -1.86, c2 -2.10 us); 16K pads 0.5% of rows and read +4.8..+8 us at c5
assert M_WGS_MAX == 24 and M_WG_UNIT == 128, "ZPAD's width rule (units_warp, moe_prep_padzero) assumes WGS_MAX 24 and 128-token units"


# C0-NARROW-X: tiny producer only, fixed 4096-byte reservation and consumers.
M_NARROW_X = 1  # per-call bitmask: 0 OFF, 1 GU, 3 GU+DN
_nx_old_producer = """        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], nq = 1;  // <= 32 rows: the 32-row box
        // token tile box: rows start .. start + 32 nq' - 1 (nq' = 1, 2 or 4), K step s
        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;
        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;"""
_nx_new_producer = """        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1];
        const int len = units[3 * (ub + u) + 2];
        const TMap* tm = len <= 8 ? &tmx32 : len <= 16 ? &tmx64 : &tmx;
        const u32 xbytes = (len <= 8 ? 8 : len <= 16 ? 16 : 24) * 128;"""
assert M__SRC_WGS.count(_nx_old_producer) == 1
assert M__SRC_WGS.count(" moe_wgs(") == 1
_nx_source = M__SRC_WGS.replace(_nx_old_producer, _nx_new_producer).replace(" moe_wgs(", " moe_wgs_narrow(")
_nx_parent_kernel = M__kernel


def M__kernel(name: str, smem: int = 0):
    if not name.startswith("moe_wgs_narrow<"):
        return _nx_parent_kernel(name, smem)
    k = M__KERNELS.get(name)
    if k is None:
        parent_name = name.replace("moe_wgs_narrow<", "moe_wgs<", 1)
        k = torch.cuda._compile_kernel(M__SRC + M_WG_DEFS + f"#define M_PREP_PAIRS {M_PREP_PAIRS}\n" + M__SRC_WG + _nx_source,
                                       name, compute_capability="90a", nvcc_options=M_WGS1_OPTS.get(parent_name))
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        M__KERNELS[name] = k
    return k

# SCOUT2 PRC: runtime launch-name switch; caches already key on full kernel name.
M_WGT_PRC = 2
M_WGT_PRC_MODES = (1, 2)
_PRC_BASE_WG_NAME = M__wg_name
def M__wg_name(mode, st, n48=None):
    name = _PRC_BASE_WG_NAME(mode, st, n48)
    arm = M_WGT_PRC if mode in M_WGT_PRC_MODES else 0
    assert arm in (0, 1, 2)
    return name.replace("moe_wgt<", f"moe_wgt_prc{arm}<", 1) if arm else name

assert M__SRC_WGS.count('\ntemplate <int N> __device__ __forceinline__ void wgs(float* d, const u32* a, u64 b) {\n  if constexpr (N == 8) wg8(d, a, b);\n  else if constexpr (N == 16) wg16(d, a, b);\n  else wg24(d, a, b);\n}\n\ntemplate <int MODE, int NB, int ST, bool FASTS, int EPI, bool NH, bool BK = false, bool D8 = false, int KB = 0>\n__device__ __forceinline__ void wg_sitem(const int e, const int start, const int len, const int rt, const int g0,\n    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,\n    const int lw, const int wgbar, int* __restrict__ dcount) {\n  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;\n  const int pr = rt * 8 + lw;\n  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish\n  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores\n  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature\'s K slot is its index\n  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)\n  float gsr;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));\n  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)\n  if (MODE == 2) {\n    const u16* wp = nw1 + 32 * pr + r0;\n    u16 a, b, c2, d;\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));\n    wv0 = (u32)a | ((u32)b << 16);\n    wv1 = (u32)c2 | ((u32)d << 16);\n  }\n  float acc[2][4 * NB];\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n#pragma unroll\n    for (int i = 0; i < 4 * NB; ++i) acc[t][i] = 0.f;\n  wg_pin<4 * NB>(acc);\n  uint4 q0, q1, n0, n1;\n  u32 nv;\n  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp\'s codes, scales\n    mbar_wait(bars + 8 * b, ph);\n    const unsigned char* p = smem + b * WGS_SB + WGS_XB;\n    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);\n    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);\n    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);\n  };\n  u32 A[2][2][4];\n  u32 sa, sb;\n  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe\n  const u32 k64 = k16 << 2;  // NH: dec2n\'s second run-time multiplier\n  u32 kc = 0;  // box3 DEC8: dec8\'s run-time 4228 (one IMAD, no shift chain)\n  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }\n  auto scales = [&](u32 sv) {\n    if (FASTS) scale4_pair(sv, k16, sa, sb);\n    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }\n  };\n  auto decode = [&](int j, int buf) {  // block j of the current step\'s codes -> A[buf]\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {  // codes packed with M__BITS_N\n      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  if constexpr (BK && KB == 4) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB4: research bk\'s ring walk with one wgmma group per step (its 4 k16 blocks, 8 HGMMAs); the next step\'s 8 dec8\n  // chains run under it, into the other half of a 2-step A buffer (bk\'s alternating step pairs keep the indices static)\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB4: DEC8 and bk\'s peeled step pairs");\n  u32 AK0[4][2][4], AK1[4][2][4];  // [block][tile][fragment] for even / odd steps\n  auto dq4 = [&](u32 (&a)[4][2][4], const uint4& c0, const uint4& c1) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      dec8(wg_word(c0, j), sa, kc, a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3]);\n      dec8(wg_word(c1, j), sb, kc, a[j][1][0], a[j][1][1], a[j][1][2], a[j][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dq4(AK0, q0, q1);\n  auto step = [&](u32 (&ac)[4][2][4], u32 (&an)[4][2][4], uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wgs<8 * NB>(acc[0], ac[j][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], ac[j][1], dcur + 2 * j);\n    }\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s group done: an free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) {\n      fetch(bn, pn, m0, m1, nv);\n      scales(nv);\n      dq4(an, m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(AK0, AK1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(AK1, AK0, q0, q1, false, false);  // odd step: decode the next (even) step\'s q into AK0\n    step(AK0, AK1, n0, n1, false, false);  // even step: next codes in n\n  }\n  step(AK1, AK0, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK && KB == 2) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB2: research bk\'s ring walk (peeled first / last steps, alternating code registers) with two k16 blocks per\n  // wgmma group; the next group\'s 4 dec8 chains run under the current one\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB2: DEC8 and bk\'s peeled step pairs");\n  u32 AK[2][2][2][4];  // [group][block in group][tile][fragment]\n  auto dqk = [&](int j, u32 (&a)[2][4], const uint4& c0, const uint4& c1) {\n    dec8(wg_word(c0, j), sa, kc, a[0][0], a[0][1], a[0][2], a[0][3]);\n    dec8(wg_word(c1, j), sb, kc, a[1][0], a[1][1], a[1][2], a[1][3]);\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dqk(0, AK[0][0], q0, q1);\n  dqk(1, AK[0][1], q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[0][0][0], dcur);\n    wgs<8 * NB>(acc[1], AK[0][0][1], dcur);\n    wgs<8 * NB>(acc[0], AK[0][1][0], dcur + 2);\n    wgs<8 * NB>(acc[1], AK[0][1][1], dcur + 2);\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s second group done: AK[1] free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) fetch(bn, pn, m0, m1, nv);\n    dqk(2, AK[1][0], c0, c1);\n    dqk(3, AK[1][1], c0, c1);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[1][0][0], dcur + 4);\n    wgs<8 * NB>(acc[1], AK[1][0][1], dcur + 4);\n    wgs<8 * NB>(acc[0], AK[1][1][0], dcur + 6);\n    wgs<8 * NB>(acc[1], AK[1][1][1], dcur + 6);\n    wg_commit();\n    wg_wait<1>();  // this step\'s first group done: AK[0] free\n    if (!last) {\n      scales(nv);\n      dqk(0, AK[0][0], m0, m1);\n      dqk(1, AK[0][1], m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK) {\n  // research bk: the parent\'s operations in the parent\'s order; running ring state, peeled first / last steps,\n  // alternating code registers (see mk_wgsbk.py)\n  static_assert(NSTEP % 2 == 0 && NSTEP >= 4, "bk peels step 0 and step NSTEP - 1 around pairs");\n  auto decodeq = [&](int j, int buf, const uint4& c0, const uint4& c1) {\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(c0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(c1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {\n      dec2n(wg_word(c0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(c1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(c0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(c1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decodeq(0, 0, q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], dcur + 2 * j);\n      wg_commit();\n      wg_wait<1>();\n      if (j == 0 && !first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n      if (j == 2 && !last) fetch(bn, pn, m0, m1, nv);\n      if (j < 3) decodeq(j + 1, (j + 1) & 1, c0, c1);\n      else if (!last) { scales(nv); decodeq(0, 0, m0, m1); }\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else {\n  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decode(0, 0);\n  for (int s = 0; s < NSTEP; ++s) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    const u64 d0 = wg_desc(sbase + b * WGS_SB);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], d0 + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], d0 + 2 * j);\n      wg_commit();\n      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)\n      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);\n      if (j < 3) {\n        decode(j + 1, (j + 1) & 1);\n      } else if (s + 1 < NSTEP) {\n        q0 = n0;\n        q1 = n1;\n        scales(nv);\n        decode(0, 0);\n      }\n    }\n    b = bn;\n    ph = pn;\n  }\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n  }\n  const float gs = gsr * 128.0f;\n  if (MODE == 1) {\n    const int f0 = 16 * pr + r0, f1 = f0 + 8;\n    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)\n      const int tk = 8 * i + 2 * c;\n      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);\n      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));\n      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));\n      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1\n        const bool odd = r0 & 1;\n        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);\n        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;\n        const int sl = odd ? o1 - 1 : o0;\n        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);\n        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);\n      } else {\n        if (tk < len) {\n          u16* o = inter + (size_t)(start + tk) * M_KD;\n          o[o0] = (u16)h0;\n          o[o1] = (u16)h1;\n        }\n        if (tk + 1 < len) {\n          u16* o = inter + (size_t)(start + tk + 1) * M_KD;\n          o[o0] = (u16)(h0 >> 16);\n          o[o1] = (u16)(h1 >> 16);\n        }\n      }\n    }\n    if (dcount) {  // publish: this warp\'s slice of the unit is written (the down GEMM waits for all of them)\n      if (REL) {  // lab epi: the warp barrier orders every lane\'s stores before lane 0\'s gpu-scope release\n        __syncwarp();\n        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");\n      } else {\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) atomicAdd(dcount, 1);\n      }\n    }\n  } else {\n    const int fa = 32 * pr + r0;\n    const u32 dstg = sbase + ST * WGS_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp\'s 2 x 512 B\n    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened\n    constexpr int NV = 2 * NB;\n    float v[NV];  // v[2 i + h]: this thread\'s 4 rows of token 8 i + 2 c + h\'s sum of (y (1 + w))^2\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)\n      const int tk = 8 * i + 2 * c;\n      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);\n      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      v[2 * i] = 0.f;\n      v[2 * i + 1] = 0.f;\n      if (STG2) {  // lab epi 16 / 17: block i\'s [8 tokens][32 rows] transposed into shared memory, then 16-B row stores\n        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1\'s __syncwarp orders block i\'s reads before block i + 2\'s writes\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");\n        __syncwarp();\n        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7\n        uint4 q;\n        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)\n                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");\n        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;\n      }\n      if (tk < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)\n          u16* o = Y + (size_t)(start + tk) * M_KD + fa;\n          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;\n        }\n        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;\n        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n      if (tk + 1 < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {\n          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;\n          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);\n        }\n        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;\n        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n    }\n    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16: moe_wgt\'s reduce-scatter halves its values three times;\n    // NV = 2 NB values cannot be halved three times, so the same butterfly runs as an all-reduce (same pairings,\n    // same FP32 sums) and the r0 == 0 lanes write every token\'s warp sum\n#pragma unroll\n    for (int k = 0; k < NV; ++k) {\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 4);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);\n    }\n    if (r0 == 0) {\n#pragma unroll\n      for (int k = 0; k < NV; ++k) red[((threadIdx.x >> 5) & 3) * 128 + 8 * (k >> 1) + 2 * c + (k & 1)] = v[k];\n    }\n    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)\n    for (int t = threadIdx.x & 127; t < len; t += 128) {\n      float s = 0.f;\n#pragma unroll\n      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];\n      atomicAdd(sumsq + start + t, s);\n    }\n    bar(wgbar, 128);  // red is free again\n  }\n}\n\n__device__ int wgs_exit_ticket;  // EXITW: moe_wgs<2> CTAs whose TMA issuer is done; the last one resets it\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool EXITW = false, bool BK = false, bool D8 = false, int KB = 0>\n__global__ void __launch_bounds__(384, MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) moe_wgs(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WGS_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WGS_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (!done) griddep_wait();  // gate/up: moe_wgt (before it in the stream) waited for the gather before triggering it;\n                              // down: per-unit waits below\n  griddep_launch();\n  const int ub = nunits[0], total = nunits[1] * NRT;  // the small units follow moe_wgt\'s ub big ones\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int g = 0;\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], nq = 1;  // <= 32 rows: the 32-row box\n        // token tile box: rows start .. start + 32 nq\' - 1 (nq\' = 1, 2 or 4), K step s\n        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;\n        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + ub + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s, ++g) {\n          const int b = g % ST;\n          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);\n          const u32 fb = bars + 8 * b, sb = sbase + b * WGS_SB;\n          mbar_expect(fb, WGS_SB - WGS_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WGS_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WGS_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n        }\n      }\n      if constexpr (MODE == 2 && EXITW) {  // one ticket per CTA after its last TMA issue; only the last issuer waits\n        if (atomicAdd(&wgs_exit_ticket, 1) == (int)gridDim.x - 1) {\n          griddep_wait();  // so the grid still can\'t complete before moe_wgt\'s down grid\n          wgs_exit_ticket = 0;  // every CTA has taken its ticket: ready for the next replay\n        }\n      }\n    }\n    return;\n  }\n  if ((MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], len = units[3 * (ub + u) + 2];\n    const int nq = (len + 7) >> 3;  // 8-token groups: N = 8 nq\n    if (nq >= 3) wg_sitem<MODE, 3, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else if (nq == 2) wg_sitem<MODE, 2, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else wg_sitem<MODE, 1, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n  if constexpr (MODE == 2 && !EXITW) griddep_wait();  // the last GEMM before moe_final: exit only once moe_wgt\'s\n                                                      // down grid is done (EXITW: the producer\'s ticket does it)\n}\n\n\n__global__ void __launch_bounds__(1024) moe_prep_a2(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);\n  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  if (tid < 32) {\n    int c = 0;\n    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }\n    cnt[tid] = c;\n    __syncwarp();\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];\n    if (tid == 0) *ticket = 0;  // ready for the next call\n  }\n}\n\n#ifndef M_A2P_PAIRS\n#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)\n#endif\n__global__ void __launch_bounds__(1024) moe_prep_a2p(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int part[32][33];  // web-latency a2p: per warp slice, per expert\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);\n  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  {  // web-latency a2p: the per-expert exclusive prefix over CTAs by all 32 warps (a slice of CTAs each, then a 32 x 32 scan)\n    const int w = tid >> 5, e = tid & 31, nbk = (int)gridDim.x, per = (nbk + 31) >> 5;\n    const int j0 = min(nbk, w * per), j1 = min(nbk, j0 + per);\n    int s = 0;\n    for (int j = j0; j < j1; ++j) s += __ldcg(ccnt + j * 32 + e);\n    part[w][e] = s;\n    __syncthreads();\n    int c = 0;\n    for (int u = 0; u < w; ++u) c += part[u][e];\n    if (w == 31) cnt[e] = c + s;\n    for (int j = j0; j < j1; ++j) { const int v = __ldcg(ccnt + j * 32 + e); ccnt[j * 32 + e] = c; c += v; }\n    __syncthreads();\n  }\n  if (tid < 32) {\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n  }\n  __syncthreads();\n  for (int i = tid; i < (int)gridDim.x * 32; i += 1024) ccnt[i] += off[i & 31];  // web-latency a2p: all threads\n  if (tid == 0) *ticket = 0;  // ready for the next call\n}\n\n') == 1
_WPRC_SRC = M__SRC_WGS.replace('\ntemplate <int N> __device__ __forceinline__ void wgs(float* d, const u32* a, u64 b) {\n  if constexpr (N == 8) wg8(d, a, b);\n  else if constexpr (N == 16) wg16(d, a, b);\n  else wg24(d, a, b);\n}\n\ntemplate <int MODE, int NB, int ST, bool FASTS, int EPI, bool NH, bool BK = false, bool D8 = false, int KB = 0>\n__device__ __forceinline__ void wg_sitem(const int e, const int start, const int len, const int rt, const int g0,\n    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,\n    const int lw, const int wgbar, int* __restrict__ dcount) {\n  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;\n  const int pr = rt * 8 + lw;\n  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish\n  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores\n  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature\'s K slot is its index\n  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)\n  float gsr;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));\n  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)\n  if (MODE == 2) {\n    const u16* wp = nw1 + 32 * pr + r0;\n    u16 a, b, c2, d;\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));\n    wv0 = (u32)a | ((u32)b << 16);\n    wv1 = (u32)c2 | ((u32)d << 16);\n  }\n  float acc[2][4 * NB];\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n#pragma unroll\n    for (int i = 0; i < 4 * NB; ++i) acc[t][i] = 0.f;\n  wg_pin<4 * NB>(acc);\n  uint4 q0, q1, n0, n1;\n  u32 nv;\n  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp\'s codes, scales\n    mbar_wait(bars + 8 * b, ph);\n    const unsigned char* p = smem + b * WGS_SB + WGS_XB;\n    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);\n    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);\n    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);\n  };\n  u32 A[2][2][4];\n  u32 sa, sb;\n  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe\n  const u32 k64 = k16 << 2;  // NH: dec2n\'s second run-time multiplier\n  u32 kc = 0;  // box3 DEC8: dec8\'s run-time 4228 (one IMAD, no shift chain)\n  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }\n  auto scales = [&](u32 sv) {\n    if (FASTS) scale4_pair(sv, k16, sa, sb);\n    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }\n  };\n  auto decode = [&](int j, int buf) {  // block j of the current step\'s codes -> A[buf]\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {  // codes packed with M__BITS_N\n      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  if constexpr (BK && KB == 4) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB4: research bk\'s ring walk with one wgmma group per step (its 4 k16 blocks, 8 HGMMAs); the next step\'s 8 dec8\n  // chains run under it, into the other half of a 2-step A buffer (bk\'s alternating step pairs keep the indices static)\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB4: DEC8 and bk\'s peeled step pairs");\n  u32 AK0[4][2][4], AK1[4][2][4];  // [block][tile][fragment] for even / odd steps\n  auto dq4 = [&](u32 (&a)[4][2][4], const uint4& c0, const uint4& c1) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      dec8(wg_word(c0, j), sa, kc, a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3]);\n      dec8(wg_word(c1, j), sb, kc, a[j][1][0], a[j][1][1], a[j][1][2], a[j][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dq4(AK0, q0, q1);\n  auto step = [&](u32 (&ac)[4][2][4], u32 (&an)[4][2][4], uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wgs<8 * NB>(acc[0], ac[j][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], ac[j][1], dcur + 2 * j);\n    }\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s group done: an free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) {\n      fetch(bn, pn, m0, m1, nv);\n      scales(nv);\n      dq4(an, m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(AK0, AK1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(AK1, AK0, q0, q1, false, false);  // odd step: decode the next (even) step\'s q into AK0\n    step(AK0, AK1, n0, n1, false, false);  // even step: next codes in n\n  }\n  step(AK1, AK0, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK && KB == 2) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB2: research bk\'s ring walk (peeled first / last steps, alternating code registers) with two k16 blocks per\n  // wgmma group; the next group\'s 4 dec8 chains run under the current one\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB2: DEC8 and bk\'s peeled step pairs");\n  u32 AK[2][2][2][4];  // [group][block in group][tile][fragment]\n  auto dqk = [&](int j, u32 (&a)[2][4], const uint4& c0, const uint4& c1) {\n    dec8(wg_word(c0, j), sa, kc, a[0][0], a[0][1], a[0][2], a[0][3]);\n    dec8(wg_word(c1, j), sb, kc, a[1][0], a[1][1], a[1][2], a[1][3]);\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dqk(0, AK[0][0], q0, q1);\n  dqk(1, AK[0][1], q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[0][0][0], dcur);\n    wgs<8 * NB>(acc[1], AK[0][0][1], dcur);\n    wgs<8 * NB>(acc[0], AK[0][1][0], dcur + 2);\n    wgs<8 * NB>(acc[1], AK[0][1][1], dcur + 2);\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s second group done: AK[1] free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) fetch(bn, pn, m0, m1, nv);\n    dqk(2, AK[1][0], c0, c1);\n    dqk(3, AK[1][1], c0, c1);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[1][0][0], dcur + 4);\n    wgs<8 * NB>(acc[1], AK[1][0][1], dcur + 4);\n    wgs<8 * NB>(acc[0], AK[1][1][0], dcur + 6);\n    wgs<8 * NB>(acc[1], AK[1][1][1], dcur + 6);\n    wg_commit();\n    wg_wait<1>();  // this step\'s first group done: AK[0] free\n    if (!last) {\n      scales(nv);\n      dqk(0, AK[0][0], m0, m1);\n      dqk(1, AK[0][1], m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK) {\n  // research bk: the parent\'s operations in the parent\'s order; running ring state, peeled first / last steps,\n  // alternating code registers (see mk_wgsbk.py)\n  static_assert(NSTEP % 2 == 0 && NSTEP >= 4, "bk peels step 0 and step NSTEP - 1 around pairs");\n  auto decodeq = [&](int j, int buf, const uint4& c0, const uint4& c1) {\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(c0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(c1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {\n      dec2n(wg_word(c0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(c1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(c0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(c1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decodeq(0, 0, q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], dcur + 2 * j);\n      wg_commit();\n      wg_wait<1>();\n      if (j == 0 && !first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n      if (j == 2 && !last) fetch(bn, pn, m0, m1, nv);\n      if (j < 3) decodeq(j + 1, (j + 1) & 1, c0, c1);\n      else if (!last) { scales(nv); decodeq(0, 0, m0, m1); }\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else {\n  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decode(0, 0);\n  for (int s = 0; s < NSTEP; ++s) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    const u64 d0 = wg_desc(sbase + b * WGS_SB);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], d0 + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], d0 + 2 * j);\n      wg_commit();\n      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)\n      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);\n      if (j < 3) {\n        decode(j + 1, (j + 1) & 1);\n      } else if (s + 1 < NSTEP) {\n        q0 = n0;\n        q1 = n1;\n        scales(nv);\n        decode(0, 0);\n      }\n    }\n    b = bn;\n    ph = pn;\n  }\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n  }\n  const float gs = gsr * 128.0f;\n  if (MODE == 1) {\n    const int f0 = 16 * pr + r0, f1 = f0 + 8;\n    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)\n      const int tk = 8 * i + 2 * c;\n      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);\n      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));\n      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));\n      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1\n        const bool odd = r0 & 1;\n        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);\n        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;\n        const int sl = odd ? o1 - 1 : o0;\n        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);\n        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);\n      } else {\n        if (tk < len) {\n          u16* o = inter + (size_t)(start + tk) * M_KD;\n          o[o0] = (u16)h0;\n          o[o1] = (u16)h1;\n        }\n        if (tk + 1 < len) {\n          u16* o = inter + (size_t)(start + tk + 1) * M_KD;\n          o[o0] = (u16)(h0 >> 16);\n          o[o1] = (u16)(h1 >> 16);\n        }\n      }\n    }\n    if (dcount) {  // publish: this warp\'s slice of the unit is written (the down GEMM waits for all of them)\n      if (REL) {  // lab epi: the warp barrier orders every lane\'s stores before lane 0\'s gpu-scope release\n        __syncwarp();\n        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");\n      } else {\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) atomicAdd(dcount, 1);\n      }\n    }\n  } else {\n    const int fa = 32 * pr + r0;\n    const u32 dstg = sbase + ST * WGS_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp\'s 2 x 512 B\n    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened\n    constexpr int NV = 2 * NB;\n    float v[NV];  // v[2 i + h]: this thread\'s 4 rows of token 8 i + 2 c + h\'s sum of (y (1 + w))^2\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)\n      const int tk = 8 * i + 2 * c;\n      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);\n      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      v[2 * i] = 0.f;\n      v[2 * i + 1] = 0.f;\n      if (STG2) {  // lab epi 16 / 17: block i\'s [8 tokens][32 rows] transposed into shared memory, then 16-B row stores\n        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1\'s __syncwarp orders block i\'s reads before block i + 2\'s writes\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");\n        __syncwarp();\n        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7\n        uint4 q;\n        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)\n                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");\n        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;\n      }\n      if (tk < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)\n          u16* o = Y + (size_t)(start + tk) * M_KD + fa;\n          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;\n        }\n        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;\n        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n      if (tk + 1 < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {\n          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;\n          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);\n        }\n        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;\n        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n    }\n    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16: moe_wgt\'s reduce-scatter halves its values three times;\n    // NV = 2 NB values cannot be halved three times, so the same butterfly runs as an all-reduce (same pairings,\n    // same FP32 sums) and the r0 == 0 lanes write every token\'s warp sum\n#pragma unroll\n    for (int k = 0; k < NV; ++k) {\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 4);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);\n    }\n    if (r0 == 0) {\n#pragma unroll\n      for (int k = 0; k < NV; ++k) red[((threadIdx.x >> 5) & 3) * 128 + 8 * (k >> 1) + 2 * c + (k & 1)] = v[k];\n    }\n    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)\n    for (int t = threadIdx.x & 127; t < len; t += 128) {\n      float s = 0.f;\n#pragma unroll\n      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];\n      atomicAdd(sumsq + start + t, s);\n    }\n    bar(wgbar, 128);  // red is free again\n  }\n}\n\n__device__ int wgs_exit_ticket;  // EXITW: moe_wgs<2> CTAs whose TMA issuer is done; the last one resets it\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool EXITW = false, bool BK = false, bool D8 = false, int KB = 0>\n__global__ void __launch_bounds__(384, MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) moe_wgs(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WGS_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WGS_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (!done) griddep_wait();  // gate/up: moe_wgt (before it in the stream) waited for the gather before triggering it;\n                              // down: per-unit waits below\n  griddep_launch();\n  const int ub = nunits[0], total = nunits[1] * NRT;  // the small units follow moe_wgt\'s ub big ones\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int g = 0;\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], nq = 1;  // <= 32 rows: the 32-row box\n        // token tile box: rows start .. start + 32 nq\' - 1 (nq\' = 1, 2 or 4), K step s\n        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;\n        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + ub + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s, ++g) {\n          const int b = g % ST;\n          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);\n          const u32 fb = bars + 8 * b, sb = sbase + b * WGS_SB;\n          mbar_expect(fb, WGS_SB - WGS_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WGS_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WGS_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n        }\n      }\n      if constexpr (MODE == 2 && EXITW) {  // one ticket per CTA after its last TMA issue; only the last issuer waits\n        if (atomicAdd(&wgs_exit_ticket, 1) == (int)gridDim.x - 1) {\n          griddep_wait();  // so the grid still can\'t complete before moe_wgt\'s down grid\n          wgs_exit_ticket = 0;  // every CTA has taken its ticket: ready for the next replay\n        }\n      }\n    }\n    return;\n  }\n  if ((MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], len = units[3 * (ub + u) + 2];\n    const int nq = (len + 7) >> 3;  // 8-token groups: N = 8 nq\n    if (nq >= 3) wg_sitem<MODE, 3, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else if (nq == 2) wg_sitem<MODE, 2, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else wg_sitem<MODE, 1, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n  if constexpr (MODE == 2 && !EXITW) griddep_wait();  // the last GEMM before moe_final: exit only once moe_wgt\'s\n                                                      // down grid is done (EXITW: the producer\'s ticket does it)\n}\n\n\n__global__ void __launch_bounds__(1024) moe_prep_a2(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);\n  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  if (tid < 32) {\n    int c = 0;\n    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }\n    cnt[tid] = c;\n    __syncwarp();\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];\n    if (tid == 0) *ticket = 0;  // ready for the next call\n  }\n}\n\n#ifndef M_A2P_PAIRS\n#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)\n#endif\n__global__ void __launch_bounds__(1024) moe_prep_a2p(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int part[32][33];  // web-latency a2p: per warp slice, per expert\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);\n  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  {  // web-latency a2p: the per-expert exclusive prefix over CTAs by all 32 warps (a slice of CTAs each, then a 32 x 32 scan)\n    const int w = tid >> 5, e = tid & 31, nbk = (int)gridDim.x, per = (nbk + 31) >> 5;\n    const int j0 = min(nbk, w * per), j1 = min(nbk, j0 + per);\n    int s = 0;\n    for (int j = j0; j < j1; ++j) s += __ldcg(ccnt + j * 32 + e);\n    part[w][e] = s;\n    __syncthreads();\n    int c = 0;\n    for (int u = 0; u < w; ++u) c += part[u][e];\n    if (w == 31) cnt[e] = c + s;\n    for (int j = j0; j < j1; ++j) { const int v = __ldcg(ccnt + j * 32 + e); ccnt[j * 32 + e] = c; c += v; }\n    __syncthreads();\n  }\n  if (tid < 32) {\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n  }\n  __syncthreads();\n  for (int i = tid; i < (int)gridDim.x * 32; i += 1024) ccnt[i] += off[i & 31];  // web-latency a2p: all threads\n  if (tid == 0) *ticket = 0;  // ready for the next call\n}\n\n', '\ntemplate <int N> __device__ __forceinline__ void wgs(float* d, const u32* a, u64 b) {\n  if constexpr (N == 8) wg8(d, a, b);\n  else if constexpr (N == 16) wg16(d, a, b);\n  else wg24(d, a, b);\n}\n\ntemplate <int MODE, int NB, int ST, bool FASTS, int EPI, bool NH, bool BK = false, bool D8 = false, int KB = 0>\n__device__ __forceinline__ void wg_sitem(const int e, const int start, const int len, const int rt, const int g0,\n    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,\n    const int lw, const int wgbar, int* __restrict__ dcount) {\n  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;\n  const int pr = rt * 8 + lw;\n  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish\n  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores\n  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature\'s K slot is its index\n  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)\n  float gsr;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));\n  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)\n  if (MODE == 2) {\n    const u16* wp = nw1 + 32 * pr + r0;\n    u16 a, b, c2, d;\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));\n    wv0 = (u32)a | ((u32)b << 16);\n    wv1 = (u32)c2 | ((u32)d << 16);\n  }\n  float acc[2][4 * NB];\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n#pragma unroll\n    for (int i = 0; i < 4 * NB; ++i) acc[t][i] = 0.f;\n  wg_pin<4 * NB>(acc);\n  uint4 q0, q1, n0, n1;\n  u32 nv;\n  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp\'s codes, scales\n    mbar_wait(bars + 8 * b, ph);\n    const unsigned char* p = smem + b * WGS_SB + WGS_XB;\n    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);\n    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);\n    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);\n  };\n  u32 A[2][2][4];\n  u32 sa, sb;\n  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe\n  const u32 k64 = k16 << 2;  // NH: dec2n\'s second run-time multiplier\n  u32 kc = 0;  // box3 DEC8: dec8\'s run-time 4228 (one IMAD, no shift chain)\n  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }\n  auto scales = [&](u32 sv) {\n    if (FASTS) scale4_pair(sv, k16, sa, sb);\n    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }\n  };\n  auto decode = [&](int j, int buf) {  // block j of the current step\'s codes -> A[buf]\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {  // codes packed with M__BITS_N\n      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  if constexpr (BK && KB == 4) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB4: research bk\'s ring walk with one wgmma group per step (its 4 k16 blocks, 8 HGMMAs); the next step\'s 8 dec8\n  // chains run under it, into the other half of a 2-step A buffer (bk\'s alternating step pairs keep the indices static)\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB4: DEC8 and bk\'s peeled step pairs");\n  u32 AK0[4][2][4], AK1[4][2][4];  // [block][tile][fragment] for even / odd steps\n  auto dq4 = [&](u32 (&a)[4][2][4], const uint4& c0, const uint4& c1) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      dec8(wg_word(c0, j), sa, kc, a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3]);\n      dec8(wg_word(c1, j), sb, kc, a[j][1][0], a[j][1][1], a[j][1][2], a[j][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dq4(AK0, q0, q1);\n  auto step = [&](u32 (&ac)[4][2][4], u32 (&an)[4][2][4], uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wgs<8 * NB>(acc[0], ac[j][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], ac[j][1], dcur + 2 * j);\n    }\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s group done: an free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) {\n      fetch(bn, pn, m0, m1, nv);\n      scales(nv);\n      dq4(an, m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(AK0, AK1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(AK1, AK0, q0, q1, false, false);  // odd step: decode the next (even) step\'s q into AK0\n    step(AK0, AK1, n0, n1, false, false);  // even step: next codes in n\n  }\n  step(AK1, AK0, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK && KB == 2) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB2: research bk\'s ring walk (peeled first / last steps, alternating code registers) with two k16 blocks per\n  // wgmma group; the next group\'s 4 dec8 chains run under the current one\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB2: DEC8 and bk\'s peeled step pairs");\n  u32 AK[2][2][2][4];  // [group][block in group][tile][fragment]\n  auto dqk = [&](int j, u32 (&a)[2][4], const uint4& c0, const uint4& c1) {\n    dec8(wg_word(c0, j), sa, kc, a[0][0], a[0][1], a[0][2], a[0][3]);\n    dec8(wg_word(c1, j), sb, kc, a[1][0], a[1][1], a[1][2], a[1][3]);\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dqk(0, AK[0][0], q0, q1);\n  dqk(1, AK[0][1], q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[0][0][0], dcur);\n    wgs<8 * NB>(acc[1], AK[0][0][1], dcur);\n    wgs<8 * NB>(acc[0], AK[0][1][0], dcur + 2);\n    wgs<8 * NB>(acc[1], AK[0][1][1], dcur + 2);\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s second group done: AK[1] free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) fetch(bn, pn, m0, m1, nv);\n    dqk(2, AK[1][0], c0, c1);\n    dqk(3, AK[1][1], c0, c1);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[1][0][0], dcur + 4);\n    wgs<8 * NB>(acc[1], AK[1][0][1], dcur + 4);\n    wgs<8 * NB>(acc[0], AK[1][1][0], dcur + 6);\n    wgs<8 * NB>(acc[1], AK[1][1][1], dcur + 6);\n    wg_commit();\n    wg_wait<1>();  // this step\'s first group done: AK[0] free\n    if (!last) {\n      scales(nv);\n      dqk(0, AK[0][0], m0, m1);\n      dqk(1, AK[0][1], m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK) {\n  // research bk: the parent\'s operations in the parent\'s order; running ring state, peeled first / last steps,\n  // alternating code registers (see mk_wgsbk.py)\n  static_assert(NSTEP % 2 == 0 && NSTEP >= 4, "bk peels step 0 and step NSTEP - 1 around pairs");\n  auto decodeq = [&](int j, int buf, const uint4& c0, const uint4& c1) {\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(c0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(c1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {\n      dec2n(wg_word(c0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(c1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(c0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(c1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decodeq(0, 0, q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], dcur + 2 * j);\n      wg_commit();\n      wg_wait<1>();\n      if (j == 0 && !first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n      if (j == 2 && !last) fetch(bn, pn, m0, m1, nv);\n      if (j < 3) decodeq(j + 1, (j + 1) & 1, c0, c1);\n      else if (!last) { scales(nv); decodeq(0, 0, m0, m1); }\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else {\n  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decode(0, 0);\n  for (int s = 0; s < NSTEP; ++s) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    const u64 d0 = wg_desc(sbase + b * WGS_SB);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], d0 + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], d0 + 2 * j);\n      wg_commit();\n      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)\n      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);\n      if (j < 3) {\n        decode(j + 1, (j + 1) & 1);\n      } else if (s + 1 < NSTEP) {\n        q0 = n0;\n        q1 = n1;\n        scales(nv);\n        decode(0, 0);\n      }\n    }\n    b = bn;\n    ph = pn;\n  }\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n  }\n  const float gs = gsr * 128.0f;\n  if (MODE == 1) {\n    const int f0 = 16 * pr + r0, f1 = f0 + 8;\n    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)\n      const int tk = 8 * i + 2 * c;\n      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);\n      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));\n      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));\n      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1\n        const bool odd = r0 & 1;\n        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);\n        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;\n        const int sl = odd ? o1 - 1 : o0;\n        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);\n        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);\n      } else {\n        if (tk < len) {\n          u16* o = inter + (size_t)(start + tk) * M_KD;\n          o[o0] = (u16)h0;\n          o[o1] = (u16)h1;\n        }\n        if (tk + 1 < len) {\n          u16* o = inter + (size_t)(start + tk + 1) * M_KD;\n          o[o0] = (u16)(h0 >> 16);\n          o[o1] = (u16)(h1 >> 16);\n        }\n      }\n    }\n    if (dcount) {  // publish: this warp\'s slice of the unit is written (the down GEMM waits for all of them)\n      if (REL) {  // lab epi: the warp barrier orders every lane\'s stores before lane 0\'s gpu-scope release\n        __syncwarp();\n        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");\n      } else {\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) atomicAdd(dcount, 1);\n      }\n    }\n  } else {\n    const int fa = 32 * pr + r0;\n    const u32 dstg = sbase + ST * WGS_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp\'s 2 x 512 B\n    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened\n    constexpr int NV = 2 * NB;\n    float v[NV];  // v[2 i + h]: this thread\'s 4 rows of token 8 i + 2 c + h\'s sum of (y (1 + w))^2\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)\n      const int tk = 8 * i + 2 * c;\n      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);\n      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      v[2 * i] = 0.f;\n      v[2 * i + 1] = 0.f;\n      if (STG2) {  // lab epi 16 / 17: block i\'s [8 tokens][32 rows] transposed into shared memory, then 16-B row stores\n        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1\'s __syncwarp orders block i\'s reads before block i + 2\'s writes\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");\n        __syncwarp();\n        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7\n        uint4 q;\n        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)\n                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");\n        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;\n      }\n      if (tk < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)\n          u16* o = Y + (size_t)(start + tk) * M_KD + fa;\n          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;\n        }\n        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;\n        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n      if (tk + 1 < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {\n          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;\n          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);\n        }\n        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;\n        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n    }\n    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16: moe_wgt\'s reduce-scatter halves its values three times;\n    // NV = 2 NB values cannot be halved three times, so the same butterfly runs as an all-reduce (same pairings,\n    // same FP32 sums) and the r0 == 0 lanes write every token\'s warp sum\n#pragma unroll\n    for (int k = 0; k < NV; ++k) {\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 4);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);\n    }\n    if (r0 == 0) {\n#pragma unroll\n      for (int k = 0; k < NV; ++k) red[((threadIdx.x >> 5) & 3) * 128 + 8 * (k >> 1) + 2 * c + (k & 1)] = v[k];\n    }\n    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)\n    for (int t = threadIdx.x & 127; t < len; t += 128) {\n      float s = 0.f;\n#pragma unroll\n      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];\n      atomicAdd(sumsq + start + t, s);\n    }\n    bar(wgbar, 128);  // red is free again\n  }\n}\n\n__device__ int wgs_exit_ticket;  // EXITW: moe_wgs<2> CTAs whose TMA issuer is done; the last one resets it\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool EXITW = false, bool BK = false, bool D8 = false, int KB = 0>\n__global__ void __launch_bounds__(384, MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) moe_wgs_prc(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WGS_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WGS_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (!done) griddep_wait();  // gate/up: moe_wgt (before it in the stream) waited for the gather before triggering it;\n                              // down: per-unit waits below\n  griddep_launch();\n  const int ub = nunits[0], total = nunits[1] * NRT;  // the small units follow moe_wgt\'s ub big ones\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int b = 0, phase = 1;\n      bool primed = false;\n      u32 fb = bars, sb = sbase;\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], nq = 1;  // <= 32 rows: the 32-row box\n        // token tile box: rows start .. start + 32 nq\' - 1 (nq\' = 1, 2 or 4), K step s\n        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;\n        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + ub + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s) {\n          if (primed) mbar_wait(bars + 8 * (ST + b), phase);\n          mbar_expect(fb, WGS_SB - WGS_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WGS_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WGS_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n          ++b;\n          fb += 8; sb += WGS_SB;\n          if (b == ST) {\n            b = 0; phase ^= 1; primed = true;\n            fb = bars; sb = sbase;\n          }\n        }\n      }\n      if constexpr (MODE == 2 && EXITW) {  // one ticket per CTA after its last TMA issue; only the last issuer waits\n        if (atomicAdd(&wgs_exit_ticket, 1) == (int)gridDim.x - 1) {\n          griddep_wait();  // so the grid still can\'t complete before moe_wgt\'s down grid\n          wgs_exit_ticket = 0;  // every CTA has taken its ticket: ready for the next replay\n        }\n      }\n    }\n    return;\n  }\n  if ((MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], len = units[3 * (ub + u) + 2];\n    const int nq = (len + 7) >> 3;  // 8-token groups: N = 8 nq\n    if (nq >= 3) wg_sitem<MODE, 3, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else if (nq == 2) wg_sitem<MODE, 2, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else wg_sitem<MODE, 1, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n  if constexpr (MODE == 2 && !EXITW) griddep_wait();  // the last GEMM before moe_final: exit only once moe_wgt\'s\n                                                      // down grid is done (EXITW: the producer\'s ticket does it)\n}\n\n\n__global__ void __launch_bounds__(1024) moe_prep_a2(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);\n  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  if (tid < 32) {\n    int c = 0;\n    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }\n    cnt[tid] = c;\n    __syncwarp();\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];\n    if (tid == 0) *ticket = 0;  // ready for the next call\n  }\n}\n\n#ifndef M_A2P_PAIRS\n#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)\n#endif\n__global__ void __launch_bounds__(1024) moe_prep_a2p(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int part[32][33];  // web-latency a2p: per warp slice, per expert\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);\n  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  {  // web-latency a2p: the per-expert exclusive prefix over CTAs by all 32 warps (a slice of CTAs each, then a 32 x 32 scan)\n    const int w = tid >> 5, e = tid & 31, nbk = (int)gridDim.x, per = (nbk + 31) >> 5;\n    const int j0 = min(nbk, w * per), j1 = min(nbk, j0 + per);\n    int s = 0;\n    for (int j = j0; j < j1; ++j) s += __ldcg(ccnt + j * 32 + e);\n    part[w][e] = s;\n    __syncthreads();\n    int c = 0;\n    for (int u = 0; u < w; ++u) c += part[u][e];\n    if (w == 31) cnt[e] = c + s;\n    for (int j = j0; j < j1; ++j) { const int v = __ldcg(ccnt + j * 32 + e); ccnt[j * 32 + e] = c; c += v; }\n    __syncthreads();\n  }\n  if (tid < 32) {\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n  }\n  __syncthreads();\n  for (int i = tid; i < (int)gridDim.x * 32; i += 1024) ccnt[i] += off[i & 31];  // web-latency a2p: all threads\n  if (tid == 0) *ticket = 0;  // ready for the next call\n}\n\n')
assert _nx_source.count('\ntemplate <int N> __device__ __forceinline__ void wgs(float* d, const u32* a, u64 b) {\n  if constexpr (N == 8) wg8(d, a, b);\n  else if constexpr (N == 16) wg16(d, a, b);\n  else wg24(d, a, b);\n}\n\ntemplate <int MODE, int NB, int ST, bool FASTS, int EPI, bool NH, bool BK = false, bool D8 = false, int KB = 0>\n__device__ __forceinline__ void wg_sitem(const int e, const int start, const int len, const int rt, const int g0,\n    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,\n    const int lw, const int wgbar, int* __restrict__ dcount) {\n  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;\n  const int pr = rt * 8 + lw;\n  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish\n  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores\n  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature\'s K slot is its index\n  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)\n  float gsr;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));\n  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)\n  if (MODE == 2) {\n    const u16* wp = nw1 + 32 * pr + r0;\n    u16 a, b, c2, d;\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));\n    wv0 = (u32)a | ((u32)b << 16);\n    wv1 = (u32)c2 | ((u32)d << 16);\n  }\n  float acc[2][4 * NB];\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n#pragma unroll\n    for (int i = 0; i < 4 * NB; ++i) acc[t][i] = 0.f;\n  wg_pin<4 * NB>(acc);\n  uint4 q0, q1, n0, n1;\n  u32 nv;\n  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp\'s codes, scales\n    mbar_wait(bars + 8 * b, ph);\n    const unsigned char* p = smem + b * WGS_SB + WGS_XB;\n    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);\n    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);\n    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);\n  };\n  u32 A[2][2][4];\n  u32 sa, sb;\n  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe\n  const u32 k64 = k16 << 2;  // NH: dec2n\'s second run-time multiplier\n  u32 kc = 0;  // box3 DEC8: dec8\'s run-time 4228 (one IMAD, no shift chain)\n  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }\n  auto scales = [&](u32 sv) {\n    if (FASTS) scale4_pair(sv, k16, sa, sb);\n    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }\n  };\n  auto decode = [&](int j, int buf) {  // block j of the current step\'s codes -> A[buf]\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {  // codes packed with M__BITS_N\n      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  if constexpr (BK && KB == 4) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB4: research bk\'s ring walk with one wgmma group per step (its 4 k16 blocks, 8 HGMMAs); the next step\'s 8 dec8\n  // chains run under it, into the other half of a 2-step A buffer (bk\'s alternating step pairs keep the indices static)\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB4: DEC8 and bk\'s peeled step pairs");\n  u32 AK0[4][2][4], AK1[4][2][4];  // [block][tile][fragment] for even / odd steps\n  auto dq4 = [&](u32 (&a)[4][2][4], const uint4& c0, const uint4& c1) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      dec8(wg_word(c0, j), sa, kc, a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3]);\n      dec8(wg_word(c1, j), sb, kc, a[j][1][0], a[j][1][1], a[j][1][2], a[j][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dq4(AK0, q0, q1);\n  auto step = [&](u32 (&ac)[4][2][4], u32 (&an)[4][2][4], uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wgs<8 * NB>(acc[0], ac[j][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], ac[j][1], dcur + 2 * j);\n    }\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s group done: an free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) {\n      fetch(bn, pn, m0, m1, nv);\n      scales(nv);\n      dq4(an, m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(AK0, AK1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(AK1, AK0, q0, q1, false, false);  // odd step: decode the next (even) step\'s q into AK0\n    step(AK0, AK1, n0, n1, false, false);  // even step: next codes in n\n  }\n  step(AK1, AK0, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK && KB == 2) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB2: research bk\'s ring walk (peeled first / last steps, alternating code registers) with two k16 blocks per\n  // wgmma group; the next group\'s 4 dec8 chains run under the current one\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB2: DEC8 and bk\'s peeled step pairs");\n  u32 AK[2][2][2][4];  // [group][block in group][tile][fragment]\n  auto dqk = [&](int j, u32 (&a)[2][4], const uint4& c0, const uint4& c1) {\n    dec8(wg_word(c0, j), sa, kc, a[0][0], a[0][1], a[0][2], a[0][3]);\n    dec8(wg_word(c1, j), sb, kc, a[1][0], a[1][1], a[1][2], a[1][3]);\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dqk(0, AK[0][0], q0, q1);\n  dqk(1, AK[0][1], q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[0][0][0], dcur);\n    wgs<8 * NB>(acc[1], AK[0][0][1], dcur);\n    wgs<8 * NB>(acc[0], AK[0][1][0], dcur + 2);\n    wgs<8 * NB>(acc[1], AK[0][1][1], dcur + 2);\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s second group done: AK[1] free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) fetch(bn, pn, m0, m1, nv);\n    dqk(2, AK[1][0], c0, c1);\n    dqk(3, AK[1][1], c0, c1);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[1][0][0], dcur + 4);\n    wgs<8 * NB>(acc[1], AK[1][0][1], dcur + 4);\n    wgs<8 * NB>(acc[0], AK[1][1][0], dcur + 6);\n    wgs<8 * NB>(acc[1], AK[1][1][1], dcur + 6);\n    wg_commit();\n    wg_wait<1>();  // this step\'s first group done: AK[0] free\n    if (!last) {\n      scales(nv);\n      dqk(0, AK[0][0], m0, m1);\n      dqk(1, AK[0][1], m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK) {\n  // research bk: the parent\'s operations in the parent\'s order; running ring state, peeled first / last steps,\n  // alternating code registers (see mk_wgsbk.py)\n  static_assert(NSTEP % 2 == 0 && NSTEP >= 4, "bk peels step 0 and step NSTEP - 1 around pairs");\n  auto decodeq = [&](int j, int buf, const uint4& c0, const uint4& c1) {\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(c0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(c1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {\n      dec2n(wg_word(c0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(c1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(c0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(c1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decodeq(0, 0, q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], dcur + 2 * j);\n      wg_commit();\n      wg_wait<1>();\n      if (j == 0 && !first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n      if (j == 2 && !last) fetch(bn, pn, m0, m1, nv);\n      if (j < 3) decodeq(j + 1, (j + 1) & 1, c0, c1);\n      else if (!last) { scales(nv); decodeq(0, 0, m0, m1); }\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else {\n  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decode(0, 0);\n  for (int s = 0; s < NSTEP; ++s) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    const u64 d0 = wg_desc(sbase + b * WGS_SB);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], d0 + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], d0 + 2 * j);\n      wg_commit();\n      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)\n      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);\n      if (j < 3) {\n        decode(j + 1, (j + 1) & 1);\n      } else if (s + 1 < NSTEP) {\n        q0 = n0;\n        q1 = n1;\n        scales(nv);\n        decode(0, 0);\n      }\n    }\n    b = bn;\n    ph = pn;\n  }\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n  }\n  const float gs = gsr * 128.0f;\n  if (MODE == 1) {\n    const int f0 = 16 * pr + r0, f1 = f0 + 8;\n    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)\n      const int tk = 8 * i + 2 * c;\n      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);\n      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));\n      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));\n      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1\n        const bool odd = r0 & 1;\n        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);\n        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;\n        const int sl = odd ? o1 - 1 : o0;\n        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);\n        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);\n      } else {\n        if (tk < len) {\n          u16* o = inter + (size_t)(start + tk) * M_KD;\n          o[o0] = (u16)h0;\n          o[o1] = (u16)h1;\n        }\n        if (tk + 1 < len) {\n          u16* o = inter + (size_t)(start + tk + 1) * M_KD;\n          o[o0] = (u16)(h0 >> 16);\n          o[o1] = (u16)(h1 >> 16);\n        }\n      }\n    }\n    if (dcount) {  // publish: this warp\'s slice of the unit is written (the down GEMM waits for all of them)\n      if (REL) {  // lab epi: the warp barrier orders every lane\'s stores before lane 0\'s gpu-scope release\n        __syncwarp();\n        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");\n      } else {\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) atomicAdd(dcount, 1);\n      }\n    }\n  } else {\n    const int fa = 32 * pr + r0;\n    const u32 dstg = sbase + ST * WGS_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp\'s 2 x 512 B\n    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened\n    constexpr int NV = 2 * NB;\n    float v[NV];  // v[2 i + h]: this thread\'s 4 rows of token 8 i + 2 c + h\'s sum of (y (1 + w))^2\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)\n      const int tk = 8 * i + 2 * c;\n      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);\n      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      v[2 * i] = 0.f;\n      v[2 * i + 1] = 0.f;\n      if (STG2) {  // lab epi 16 / 17: block i\'s [8 tokens][32 rows] transposed into shared memory, then 16-B row stores\n        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1\'s __syncwarp orders block i\'s reads before block i + 2\'s writes\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");\n        __syncwarp();\n        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7\n        uint4 q;\n        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)\n                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");\n        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;\n      }\n      if (tk < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)\n          u16* o = Y + (size_t)(start + tk) * M_KD + fa;\n          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;\n        }\n        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;\n        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n      if (tk + 1 < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {\n          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;\n          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);\n        }\n        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;\n        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n    }\n    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16: moe_wgt\'s reduce-scatter halves its values three times;\n    // NV = 2 NB values cannot be halved three times, so the same butterfly runs as an all-reduce (same pairings,\n    // same FP32 sums) and the r0 == 0 lanes write every token\'s warp sum\n#pragma unroll\n    for (int k = 0; k < NV; ++k) {\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 4);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);\n    }\n    if (r0 == 0) {\n#pragma unroll\n      for (int k = 0; k < NV; ++k) red[((threadIdx.x >> 5) & 3) * 128 + 8 * (k >> 1) + 2 * c + (k & 1)] = v[k];\n    }\n    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)\n    for (int t = threadIdx.x & 127; t < len; t += 128) {\n      float s = 0.f;\n#pragma unroll\n      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];\n      atomicAdd(sumsq + start + t, s);\n    }\n    bar(wgbar, 128);  // red is free again\n  }\n}\n\n__device__ int wgs_exit_ticket;  // EXITW: moe_wgs<2> CTAs whose TMA issuer is done; the last one resets it\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool EXITW = false, bool BK = false, bool D8 = false, int KB = 0>\n__global__ void __launch_bounds__(384, MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) moe_wgs_narrow(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WGS_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WGS_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (!done) griddep_wait();  // gate/up: moe_wgt (before it in the stream) waited for the gather before triggering it;\n                              // down: per-unit waits below\n  griddep_launch();\n  const int ub = nunits[0], total = nunits[1] * NRT;  // the small units follow moe_wgt\'s ub big ones\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int g = 0;\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1];\n        const int len = units[3 * (ub + u) + 2];\n        const TMap* tm = len <= 8 ? &tmx32 : len <= 16 ? &tmx64 : &tmx;\n        const u32 xbytes = (len <= 8 ? 8 : len <= 16 ? 16 : 24) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + ub + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s, ++g) {\n          const int b = g % ST;\n          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);\n          const u32 fb = bars + 8 * b, sb = sbase + b * WGS_SB;\n          mbar_expect(fb, WGS_SB - WGS_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WGS_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WGS_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n        }\n      }\n      if constexpr (MODE == 2 && EXITW) {  // one ticket per CTA after its last TMA issue; only the last issuer waits\n        if (atomicAdd(&wgs_exit_ticket, 1) == (int)gridDim.x - 1) {\n          griddep_wait();  // so the grid still can\'t complete before moe_wgt\'s down grid\n          wgs_exit_ticket = 0;  // every CTA has taken its ticket: ready for the next replay\n        }\n      }\n    }\n    return;\n  }\n  if ((MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], len = units[3 * (ub + u) + 2];\n    const int nq = (len + 7) >> 3;  // 8-token groups: N = 8 nq\n    if (nq >= 3) wg_sitem<MODE, 3, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else if (nq == 2) wg_sitem<MODE, 2, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else wg_sitem<MODE, 1, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n  if constexpr (MODE == 2 && !EXITW) griddep_wait();  // the last GEMM before moe_final: exit only once moe_wgt\'s\n                                                      // down grid is done (EXITW: the producer\'s ticket does it)\n}\n\n\n__global__ void __launch_bounds__(1024) moe_prep_a2(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);\n  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  if (tid < 32) {\n    int c = 0;\n    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }\n    cnt[tid] = c;\n    __syncwarp();\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];\n    if (tid == 0) *ticket = 0;  // ready for the next call\n  }\n}\n\n#ifndef M_A2P_PAIRS\n#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)\n#endif\n__global__ void __launch_bounds__(1024) moe_prep_a2p(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int part[32][33];  // web-latency a2p: per warp slice, per expert\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);\n  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  {  // web-latency a2p: the per-expert exclusive prefix over CTAs by all 32 warps (a slice of CTAs each, then a 32 x 32 scan)\n    const int w = tid >> 5, e = tid & 31, nbk = (int)gridDim.x, per = (nbk + 31) >> 5;\n    const int j0 = min(nbk, w * per), j1 = min(nbk, j0 + per);\n    int s = 0;\n    for (int j = j0; j < j1; ++j) s += __ldcg(ccnt + j * 32 + e);\n    part[w][e] = s;\n    __syncthreads();\n    int c = 0;\n    for (int u = 0; u < w; ++u) c += part[u][e];\n    if (w == 31) cnt[e] = c + s;\n    for (int j = j0; j < j1; ++j) { const int v = __ldcg(ccnt + j * 32 + e); ccnt[j * 32 + e] = c; c += v; }\n    __syncthreads();\n  }\n  if (tid < 32) {\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n  }\n  __syncthreads();\n  for (int i = tid; i < (int)gridDim.x * 32; i += 1024) ccnt[i] += off[i & 31];  // web-latency a2p: all threads\n  if (tid == 0) *ticket = 0;  // ready for the next call\n}\n\n') == 1
_WPRC_NARROW_SRC = _nx_source.replace('\ntemplate <int N> __device__ __forceinline__ void wgs(float* d, const u32* a, u64 b) {\n  if constexpr (N == 8) wg8(d, a, b);\n  else if constexpr (N == 16) wg16(d, a, b);\n  else wg24(d, a, b);\n}\n\ntemplate <int MODE, int NB, int ST, bool FASTS, int EPI, bool NH, bool BK = false, bool D8 = false, int KB = 0>\n__device__ __forceinline__ void wg_sitem(const int e, const int start, const int len, const int rt, const int g0,\n    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,\n    const int lw, const int wgbar, int* __restrict__ dcount) {\n  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;\n  const int pr = rt * 8 + lw;\n  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish\n  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores\n  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature\'s K slot is its index\n  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)\n  float gsr;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));\n  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)\n  if (MODE == 2) {\n    const u16* wp = nw1 + 32 * pr + r0;\n    u16 a, b, c2, d;\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));\n    wv0 = (u32)a | ((u32)b << 16);\n    wv1 = (u32)c2 | ((u32)d << 16);\n  }\n  float acc[2][4 * NB];\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n#pragma unroll\n    for (int i = 0; i < 4 * NB; ++i) acc[t][i] = 0.f;\n  wg_pin<4 * NB>(acc);\n  uint4 q0, q1, n0, n1;\n  u32 nv;\n  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp\'s codes, scales\n    mbar_wait(bars + 8 * b, ph);\n    const unsigned char* p = smem + b * WGS_SB + WGS_XB;\n    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);\n    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);\n    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);\n  };\n  u32 A[2][2][4];\n  u32 sa, sb;\n  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe\n  const u32 k64 = k16 << 2;  // NH: dec2n\'s second run-time multiplier\n  u32 kc = 0;  // box3 DEC8: dec8\'s run-time 4228 (one IMAD, no shift chain)\n  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }\n  auto scales = [&](u32 sv) {\n    if (FASTS) scale4_pair(sv, k16, sa, sb);\n    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }\n  };\n  auto decode = [&](int j, int buf) {  // block j of the current step\'s codes -> A[buf]\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {  // codes packed with M__BITS_N\n      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  if constexpr (BK && KB == 4) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB4: research bk\'s ring walk with one wgmma group per step (its 4 k16 blocks, 8 HGMMAs); the next step\'s 8 dec8\n  // chains run under it, into the other half of a 2-step A buffer (bk\'s alternating step pairs keep the indices static)\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB4: DEC8 and bk\'s peeled step pairs");\n  u32 AK0[4][2][4], AK1[4][2][4];  // [block][tile][fragment] for even / odd steps\n  auto dq4 = [&](u32 (&a)[4][2][4], const uint4& c0, const uint4& c1) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      dec8(wg_word(c0, j), sa, kc, a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3]);\n      dec8(wg_word(c1, j), sb, kc, a[j][1][0], a[j][1][1], a[j][1][2], a[j][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dq4(AK0, q0, q1);\n  auto step = [&](u32 (&ac)[4][2][4], u32 (&an)[4][2][4], uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wgs<8 * NB>(acc[0], ac[j][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], ac[j][1], dcur + 2 * j);\n    }\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s group done: an free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) {\n      fetch(bn, pn, m0, m1, nv);\n      scales(nv);\n      dq4(an, m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(AK0, AK1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(AK1, AK0, q0, q1, false, false);  // odd step: decode the next (even) step\'s q into AK0\n    step(AK0, AK1, n0, n1, false, false);  // even step: next codes in n\n  }\n  step(AK1, AK0, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK && KB == 2) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB2: research bk\'s ring walk (peeled first / last steps, alternating code registers) with two k16 blocks per\n  // wgmma group; the next group\'s 4 dec8 chains run under the current one\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB2: DEC8 and bk\'s peeled step pairs");\n  u32 AK[2][2][2][4];  // [group][block in group][tile][fragment]\n  auto dqk = [&](int j, u32 (&a)[2][4], const uint4& c0, const uint4& c1) {\n    dec8(wg_word(c0, j), sa, kc, a[0][0], a[0][1], a[0][2], a[0][3]);\n    dec8(wg_word(c1, j), sb, kc, a[1][0], a[1][1], a[1][2], a[1][3]);\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dqk(0, AK[0][0], q0, q1);\n  dqk(1, AK[0][1], q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[0][0][0], dcur);\n    wgs<8 * NB>(acc[1], AK[0][0][1], dcur);\n    wgs<8 * NB>(acc[0], AK[0][1][0], dcur + 2);\n    wgs<8 * NB>(acc[1], AK[0][1][1], dcur + 2);\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s second group done: AK[1] free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) fetch(bn, pn, m0, m1, nv);\n    dqk(2, AK[1][0], c0, c1);\n    dqk(3, AK[1][1], c0, c1);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[1][0][0], dcur + 4);\n    wgs<8 * NB>(acc[1], AK[1][0][1], dcur + 4);\n    wgs<8 * NB>(acc[0], AK[1][1][0], dcur + 6);\n    wgs<8 * NB>(acc[1], AK[1][1][1], dcur + 6);\n    wg_commit();\n    wg_wait<1>();  // this step\'s first group done: AK[0] free\n    if (!last) {\n      scales(nv);\n      dqk(0, AK[0][0], m0, m1);\n      dqk(1, AK[0][1], m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK) {\n  // research bk: the parent\'s operations in the parent\'s order; running ring state, peeled first / last steps,\n  // alternating code registers (see mk_wgsbk.py)\n  static_assert(NSTEP % 2 == 0 && NSTEP >= 4, "bk peels step 0 and step NSTEP - 1 around pairs");\n  auto decodeq = [&](int j, int buf, const uint4& c0, const uint4& c1) {\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(c0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(c1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {\n      dec2n(wg_word(c0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(c1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(c0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(c1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decodeq(0, 0, q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], dcur + 2 * j);\n      wg_commit();\n      wg_wait<1>();\n      if (j == 0 && !first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n      if (j == 2 && !last) fetch(bn, pn, m0, m1, nv);\n      if (j < 3) decodeq(j + 1, (j + 1) & 1, c0, c1);\n      else if (!last) { scales(nv); decodeq(0, 0, m0, m1); }\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else {\n  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decode(0, 0);\n  for (int s = 0; s < NSTEP; ++s) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    const u64 d0 = wg_desc(sbase + b * WGS_SB);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], d0 + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], d0 + 2 * j);\n      wg_commit();\n      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)\n      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);\n      if (j < 3) {\n        decode(j + 1, (j + 1) & 1);\n      } else if (s + 1 < NSTEP) {\n        q0 = n0;\n        q1 = n1;\n        scales(nv);\n        decode(0, 0);\n      }\n    }\n    b = bn;\n    ph = pn;\n  }\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n  }\n  const float gs = gsr * 128.0f;\n  if (MODE == 1) {\n    const int f0 = 16 * pr + r0, f1 = f0 + 8;\n    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)\n      const int tk = 8 * i + 2 * c;\n      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);\n      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));\n      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));\n      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1\n        const bool odd = r0 & 1;\n        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);\n        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;\n        const int sl = odd ? o1 - 1 : o0;\n        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);\n        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);\n      } else {\n        if (tk < len) {\n          u16* o = inter + (size_t)(start + tk) * M_KD;\n          o[o0] = (u16)h0;\n          o[o1] = (u16)h1;\n        }\n        if (tk + 1 < len) {\n          u16* o = inter + (size_t)(start + tk + 1) * M_KD;\n          o[o0] = (u16)(h0 >> 16);\n          o[o1] = (u16)(h1 >> 16);\n        }\n      }\n    }\n    if (dcount) {  // publish: this warp\'s slice of the unit is written (the down GEMM waits for all of them)\n      if (REL) {  // lab epi: the warp barrier orders every lane\'s stores before lane 0\'s gpu-scope release\n        __syncwarp();\n        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");\n      } else {\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) atomicAdd(dcount, 1);\n      }\n    }\n  } else {\n    const int fa = 32 * pr + r0;\n    const u32 dstg = sbase + ST * WGS_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp\'s 2 x 512 B\n    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened\n    constexpr int NV = 2 * NB;\n    float v[NV];  // v[2 i + h]: this thread\'s 4 rows of token 8 i + 2 c + h\'s sum of (y (1 + w))^2\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)\n      const int tk = 8 * i + 2 * c;\n      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);\n      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      v[2 * i] = 0.f;\n      v[2 * i + 1] = 0.f;\n      if (STG2) {  // lab epi 16 / 17: block i\'s [8 tokens][32 rows] transposed into shared memory, then 16-B row stores\n        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1\'s __syncwarp orders block i\'s reads before block i + 2\'s writes\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");\n        __syncwarp();\n        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7\n        uint4 q;\n        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)\n                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");\n        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;\n      }\n      if (tk < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)\n          u16* o = Y + (size_t)(start + tk) * M_KD + fa;\n          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;\n        }\n        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;\n        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n      if (tk + 1 < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {\n          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;\n          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);\n        }\n        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;\n        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n    }\n    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16: moe_wgt\'s reduce-scatter halves its values three times;\n    // NV = 2 NB values cannot be halved three times, so the same butterfly runs as an all-reduce (same pairings,\n    // same FP32 sums) and the r0 == 0 lanes write every token\'s warp sum\n#pragma unroll\n    for (int k = 0; k < NV; ++k) {\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 4);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);\n    }\n    if (r0 == 0) {\n#pragma unroll\n      for (int k = 0; k < NV; ++k) red[((threadIdx.x >> 5) & 3) * 128 + 8 * (k >> 1) + 2 * c + (k & 1)] = v[k];\n    }\n    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)\n    for (int t = threadIdx.x & 127; t < len; t += 128) {\n      float s = 0.f;\n#pragma unroll\n      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];\n      atomicAdd(sumsq + start + t, s);\n    }\n    bar(wgbar, 128);  // red is free again\n  }\n}\n\n__device__ int wgs_exit_ticket;  // EXITW: moe_wgs<2> CTAs whose TMA issuer is done; the last one resets it\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool EXITW = false, bool BK = false, bool D8 = false, int KB = 0>\n__global__ void __launch_bounds__(384, MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) moe_wgs_narrow(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WGS_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WGS_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (!done) griddep_wait();  // gate/up: moe_wgt (before it in the stream) waited for the gather before triggering it;\n                              // down: per-unit waits below\n  griddep_launch();\n  const int ub = nunits[0], total = nunits[1] * NRT;  // the small units follow moe_wgt\'s ub big ones\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int g = 0;\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1];\n        const int len = units[3 * (ub + u) + 2];\n        const TMap* tm = len <= 8 ? &tmx32 : len <= 16 ? &tmx64 : &tmx;\n        const u32 xbytes = (len <= 8 ? 8 : len <= 16 ? 16 : 24) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + ub + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s, ++g) {\n          const int b = g % ST;\n          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);\n          const u32 fb = bars + 8 * b, sb = sbase + b * WGS_SB;\n          mbar_expect(fb, WGS_SB - WGS_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WGS_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WGS_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n        }\n      }\n      if constexpr (MODE == 2 && EXITW) {  // one ticket per CTA after its last TMA issue; only the last issuer waits\n        if (atomicAdd(&wgs_exit_ticket, 1) == (int)gridDim.x - 1) {\n          griddep_wait();  // so the grid still can\'t complete before moe_wgt\'s down grid\n          wgs_exit_ticket = 0;  // every CTA has taken its ticket: ready for the next replay\n        }\n      }\n    }\n    return;\n  }\n  if ((MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], len = units[3 * (ub + u) + 2];\n    const int nq = (len + 7) >> 3;  // 8-token groups: N = 8 nq\n    if (nq >= 3) wg_sitem<MODE, 3, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else if (nq == 2) wg_sitem<MODE, 2, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else wg_sitem<MODE, 1, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n  if constexpr (MODE == 2 && !EXITW) griddep_wait();  // the last GEMM before moe_final: exit only once moe_wgt\'s\n                                                      // down grid is done (EXITW: the producer\'s ticket does it)\n}\n\n\n__global__ void __launch_bounds__(1024) moe_prep_a2(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);\n  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  if (tid < 32) {\n    int c = 0;\n    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }\n    cnt[tid] = c;\n    __syncwarp();\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];\n    if (tid == 0) *ticket = 0;  // ready for the next call\n  }\n}\n\n#ifndef M_A2P_PAIRS\n#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)\n#endif\n__global__ void __launch_bounds__(1024) moe_prep_a2p(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int part[32][33];  // web-latency a2p: per warp slice, per expert\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);\n  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  {  // web-latency a2p: the per-expert exclusive prefix over CTAs by all 32 warps (a slice of CTAs each, then a 32 x 32 scan)\n    const int w = tid >> 5, e = tid & 31, nbk = (int)gridDim.x, per = (nbk + 31) >> 5;\n    const int j0 = min(nbk, w * per), j1 = min(nbk, j0 + per);\n    int s = 0;\n    for (int j = j0; j < j1; ++j) s += __ldcg(ccnt + j * 32 + e);\n    part[w][e] = s;\n    __syncthreads();\n    int c = 0;\n    for (int u = 0; u < w; ++u) c += part[u][e];\n    if (w == 31) cnt[e] = c + s;\n    for (int j = j0; j < j1; ++j) { const int v = __ldcg(ccnt + j * 32 + e); ccnt[j * 32 + e] = c; c += v; }\n    __syncthreads();\n  }\n  if (tid < 32) {\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n  }\n  __syncthreads();\n  for (int i = tid; i < (int)gridDim.x * 32; i += 1024) ccnt[i] += off[i & 31];  // web-latency a2p: all threads\n  if (tid == 0) *ticket = 0;  // ready for the next call\n}\n\n', '\ntemplate <int N> __device__ __forceinline__ void wgs(float* d, const u32* a, u64 b) {\n  if constexpr (N == 8) wg8(d, a, b);\n  else if constexpr (N == 16) wg16(d, a, b);\n  else wg24(d, a, b);\n}\n\ntemplate <int MODE, int NB, int ST, bool FASTS, int EPI, bool NH, bool BK = false, bool D8 = false, int KB = 0>\n__device__ __forceinline__ void wg_sitem(const int e, const int start, const int len, const int rt, const int g0,\n    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,\n    const int lw, const int wgbar, int* __restrict__ dcount) {\n  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;\n  const int pr = rt * 8 + lw;\n  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish\n  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores\n  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature\'s K slot is its index\n  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)\n  float gsr;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));\n  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)\n  if (MODE == 2) {\n    const u16* wp = nw1 + 32 * pr + r0;\n    u16 a, b, c2, d;\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));\n    wv0 = (u32)a | ((u32)b << 16);\n    wv1 = (u32)c2 | ((u32)d << 16);\n  }\n  float acc[2][4 * NB];\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n#pragma unroll\n    for (int i = 0; i < 4 * NB; ++i) acc[t][i] = 0.f;\n  wg_pin<4 * NB>(acc);\n  uint4 q0, q1, n0, n1;\n  u32 nv;\n  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp\'s codes, scales\n    mbar_wait(bars + 8 * b, ph);\n    const unsigned char* p = smem + b * WGS_SB + WGS_XB;\n    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);\n    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);\n    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);\n  };\n  u32 A[2][2][4];\n  u32 sa, sb;\n  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe\n  const u32 k64 = k16 << 2;  // NH: dec2n\'s second run-time multiplier\n  u32 kc = 0;  // box3 DEC8: dec8\'s run-time 4228 (one IMAD, no shift chain)\n  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }\n  auto scales = [&](u32 sv) {\n    if (FASTS) scale4_pair(sv, k16, sa, sb);\n    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }\n  };\n  auto decode = [&](int j, int buf) {  // block j of the current step\'s codes -> A[buf]\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {  // codes packed with M__BITS_N\n      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  if constexpr (BK && KB == 4) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB4: research bk\'s ring walk with one wgmma group per step (its 4 k16 blocks, 8 HGMMAs); the next step\'s 8 dec8\n  // chains run under it, into the other half of a 2-step A buffer (bk\'s alternating step pairs keep the indices static)\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB4: DEC8 and bk\'s peeled step pairs");\n  u32 AK0[4][2][4], AK1[4][2][4];  // [block][tile][fragment] for even / odd steps\n  auto dq4 = [&](u32 (&a)[4][2][4], const uint4& c0, const uint4& c1) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      dec8(wg_word(c0, j), sa, kc, a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3]);\n      dec8(wg_word(c1, j), sb, kc, a[j][1][0], a[j][1][1], a[j][1][2], a[j][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dq4(AK0, q0, q1);\n  auto step = [&](u32 (&ac)[4][2][4], u32 (&an)[4][2][4], uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wgs<8 * NB>(acc[0], ac[j][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], ac[j][1], dcur + 2 * j);\n    }\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s group done: an free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) {\n      fetch(bn, pn, m0, m1, nv);\n      scales(nv);\n      dq4(an, m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(AK0, AK1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(AK1, AK0, q0, q1, false, false);  // odd step: decode the next (even) step\'s q into AK0\n    step(AK0, AK1, n0, n1, false, false);  // even step: next codes in n\n  }\n  step(AK1, AK0, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK && KB == 2) {  // fresh-prefill diet: any MODE the host names\n  // moe-mech KB2: research bk\'s ring walk (peeled first / last steps, alternating code registers) with two k16 blocks per\n  // wgmma group; the next group\'s 4 dec8 chains run under the current one\n  static_assert(D8 && NSTEP % 2 == 0 && NSTEP >= 4, "KB2: DEC8 and bk\'s peeled step pairs");\n  u32 AK[2][2][2][4];  // [group][block in group][tile][fragment]\n  auto dqk = [&](int j, u32 (&a)[2][4], const uint4& c0, const uint4& c1) {\n    dec8(wg_word(c0, j), sa, kc, a[0][0], a[0][1], a[0][2], a[0][3]);\n    dec8(wg_word(c1, j), sb, kc, a[1][0], a[1][1], a[1][2], a[1][3]);\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  dqk(0, AK[0][0], q0, q1);\n  dqk(1, AK[0][1], q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[0][0][0], dcur);\n    wgs<8 * NB>(acc[1], AK[0][0][1], dcur);\n    wgs<8 * NB>(acc[0], AK[0][1][0], dcur + 2);\n    wgs<8 * NB>(acc[1], AK[0][1][1], dcur + 2);\n    wg_commit();\n    wg_wait<1>();  // the previous step\'s second group done: AK[1] free, the previous stage released\n    if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n    if (!last) fetch(bn, pn, m0, m1, nv);\n    dqk(2, AK[1][0], c0, c1);\n    dqk(3, AK[1][1], c0, c1);\n    wg_fence();\n    wgs<8 * NB>(acc[0], AK[1][0][0], dcur + 4);\n    wgs<8 * NB>(acc[1], AK[1][0][1], dcur + 4);\n    wgs<8 * NB>(acc[0], AK[1][1][0], dcur + 6);\n    wgs<8 * NB>(acc[1], AK[1][1][1], dcur + 6);\n    wg_commit();\n    wg_wait<1>();  // this step\'s first group done: AK[0] free\n    if (!last) {\n      scales(nv);\n      dqk(0, AK[0][0], m0, m1);\n      dqk(1, AK[0][1], m0, m1);\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else if constexpr (BK) {\n  // research bk: the parent\'s operations in the parent\'s order; running ring state, peeled first / last steps,\n  // alternating code registers (see mk_wgsbk.py)\n  static_assert(NSTEP % 2 == 0 && NSTEP >= 4, "bk peels step 0 and step NSTEP - 1 around pairs");\n  auto decodeq = [&](int j, int buf, const uint4& c0, const uint4& c1) {\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(c0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(c1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {\n      dec2n(wg_word(c0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(c1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(c0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(c1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;\n  int bprev = b == 0 ? ST - 1 : b - 1;\n  u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decodeq(0, 0, q0, q1);\n  auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], dcur + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], dcur + 2 * j);\n      wg_commit();\n      wg_wait<1>();\n      if (j == 0 && !first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n      if (j == 2 && !last) fetch(bn, pn, m0, m1, nv);\n      if (j < 3) decodeq(j + 1, (j + 1) & 1, c0, c1);\n      else if (!last) { scales(nv); decodeq(0, 0, m0, m1); }\n    }\n    bprev = b;\n    dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);\n    b = bn;\n    ph = pn;\n  };\n  step(q0, q1, n0, n1, true, false);   // step 0: codes in q, next in n\n  for (int s = 1; s + 1 < NSTEP; s += 2) {\n    step(n0, n1, q0, q1, false, false);  // odd step: codes in n\n    step(q0, q1, n0, n1, false, false);  // even step: codes in q\n  }\n  step(n0, n1, q0, q1, false, true);   // step NSTEP - 1 (odd)\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));\n  } else {\n  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decode(0, 0);\n  for (int s = 0; s < NSTEP; ++s) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    const u64 d0 = wg_desc(sbase + b * WGS_SB);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgs<8 * NB>(acc[0], A[j & 1][0], d0 + 2 * j);\n      wgs<8 * NB>(acc[1], A[j & 1][1], d0 + 2 * j);\n      wg_commit();\n      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)\n      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);\n      if (j < 3) {\n        decode(j + 1, (j + 1) & 1);\n      } else if (s + 1 < NSTEP) {\n        q0 = n0;\n        q1 = n1;\n        scales(nv);\n        decode(0, 0);\n      }\n    }\n    b = bn;\n    ph = pn;\n  }\n  wg_wait<0>();\n  wg_pin<4 * NB>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n  }\n  const float gs = gsr * 128.0f;\n  if (MODE == 1) {\n    const int f0 = 16 * pr + r0, f1 = f0 + 8;\n    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)\n      const int tk = 8 * i + 2 * c;\n      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);\n      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));\n      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));\n      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1\n        const bool odd = r0 & 1;\n        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);\n        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;\n        const int sl = odd ? o1 - 1 : o0;\n        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);\n        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);\n      } else {\n        if (tk < len) {\n          u16* o = inter + (size_t)(start + tk) * M_KD;\n          o[o0] = (u16)h0;\n          o[o1] = (u16)h1;\n        }\n        if (tk + 1 < len) {\n          u16* o = inter + (size_t)(start + tk + 1) * M_KD;\n          o[o0] = (u16)(h0 >> 16);\n          o[o1] = (u16)(h1 >> 16);\n        }\n      }\n    }\n    if (dcount) {  // publish: this warp\'s slice of the unit is written (the down GEMM waits for all of them)\n      if (REL) {  // lab epi: the warp barrier orders every lane\'s stores before lane 0\'s gpu-scope release\n        __syncwarp();\n        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");\n      } else {\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) atomicAdd(dcount, 1);\n      }\n    }\n  } else {\n    const int fa = 32 * pr + r0;\n    const u32 dstg = sbase + ST * WGS_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp\'s 2 x 512 B\n    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened\n    constexpr int NV = 2 * NB;\n    float v[NV];  // v[2 i + h]: this thread\'s 4 rows of token 8 i + 2 c + h\'s sum of (y (1 + w))^2\n#pragma unroll\n    for (int i = 0; i < NB; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)\n      const int tk = 8 * i + 2 * c;\n      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);\n      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      v[2 * i] = 0.f;\n      v[2 * i + 1] = 0.f;\n      if (STG2) {  // lab epi 16 / 17: block i\'s [8 tokens][32 rows] transposed into shared memory, then 16-B row stores\n        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1\'s __syncwarp orders block i\'s reads before block i + 2\'s writes\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");\n        __syncwarp();\n        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7\n        uint4 q;\n        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)\n                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");\n        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;\n      }\n      if (tk < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)\n          u16* o = Y + (size_t)(start + tk) * M_KD + fa;\n          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;\n        }\n        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;\n        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n      if (tk + 1 < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {\n          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;\n          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);\n        }\n        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;\n        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n    }\n    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16: moe_wgt\'s reduce-scatter halves its values three times;\n    // NV = 2 NB values cannot be halved three times, so the same butterfly runs as an all-reduce (same pairings,\n    // same FP32 sums) and the r0 == 0 lanes write every token\'s warp sum\n#pragma unroll\n    for (int k = 0; k < NV; ++k) {\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 4);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);\n      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);\n    }\n    if (r0 == 0) {\n#pragma unroll\n      for (int k = 0; k < NV; ++k) red[((threadIdx.x >> 5) & 3) * 128 + 8 * (k >> 1) + 2 * c + (k & 1)] = v[k];\n    }\n    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)\n    for (int t = threadIdx.x & 127; t < len; t += 128) {\n      float s = 0.f;\n#pragma unroll\n      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];\n      atomicAdd(sumsq + start + t, s);\n    }\n    bar(wgbar, 128);  // red is free again\n  }\n}\n\n__device__ int wgs_exit_ticket;  // EXITW: moe_wgs<2> CTAs whose TMA issuer is done; the last one resets it\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool EXITW = false, bool BK = false, bool D8 = false, int KB = 0>\n__global__ void __launch_bounds__(384, MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) moe_wgs_narrow_prc(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WGS_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WGS_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (!done) griddep_wait();  // gate/up: moe_wgt (before it in the stream) waited for the gather before triggering it;\n                              // down: per-unit waits below\n  griddep_launch();\n  const int ub = nunits[0], total = nunits[1] * NRT;  // the small units follow moe_wgt\'s ub big ones\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int b = 0, phase = 1;\n      bool primed = false;\n      u32 fb = bars, sb = sbase;\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1];\n        const int len = units[3 * (ub + u) + 2];\n        const TMap* tm = len <= 8 ? &tmx32 : len <= 16 ? &tmx64 : &tmx;\n        const u32 xbytes = (len <= 8 ? 8 : len <= 16 ? 16 : 24) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + ub + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s) {\n          if (primed) mbar_wait(bars + 8 * (ST + b), phase);\n          mbar_expect(fb, WGS_SB - WGS_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WGS_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WGS_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n          ++b;\n          fb += 8; sb += WGS_SB;\n          if (b == ST) {\n            b = 0; phase ^= 1; primed = true;\n            fb = bars; sb = sbase;\n          }\n        }\n      }\n      if constexpr (MODE == 2 && EXITW) {  // one ticket per CTA after its last TMA issue; only the last issuer waits\n        if (atomicAdd(&wgs_exit_ticket, 1) == (int)gridDim.x - 1) {\n          griddep_wait();  // so the grid still can\'t complete before moe_wgt\'s down grid\n          wgs_exit_ticket = 0;  // every CTA has taken its ticket: ready for the next replay\n        }\n      }\n    }\n    return;\n  }\n  if ((MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], len = units[3 * (ub + u) + 2];\n    const int nq = (len + 7) >> 3;  // 8-token groups: N = 8 nq\n    if (nq >= 3) wg_sitem<MODE, 3, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else if (nq == 2) wg_sitem<MODE, 2, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n    else wg_sitem<MODE, 1, ST, FASTS, EPI, NH, BK, D8, KB>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + ub + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n  if constexpr (MODE == 2 && !EXITW) griddep_wait();  // the last GEMM before moe_final: exit only once moe_wgt\'s\n                                                      // down grid is done (EXITW: the producer\'s ticket does it)\n}\n\n\n__global__ void __launch_bounds__(1024) moe_prep_a2(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);\n  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  if (tid < 32) {\n    int c = 0;\n    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }\n    cnt[tid] = c;\n    __syncwarp();\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];\n    if (tid == 0) *ticket = 0;  // ready for the next call\n  }\n}\n\n#ifndef M_A2P_PAIRS\n#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)\n#endif\n__global__ void __launch_bounds__(1024) moe_prep_a2p(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int part[32][33];  // web-latency a2p: per warp slice, per expert\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);\n  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  {  // web-latency a2p: the per-expert exclusive prefix over CTAs by all 32 warps (a slice of CTAs each, then a 32 x 32 scan)\n    const int w = tid >> 5, e = tid & 31, nbk = (int)gridDim.x, per = (nbk + 31) >> 5;\n    const int j0 = min(nbk, w * per), j1 = min(nbk, j0 + per);\n    int s = 0;\n    for (int j = j0; j < j1; ++j) s += __ldcg(ccnt + j * 32 + e);\n    part[w][e] = s;\n    __syncthreads();\n    int c = 0;\n    for (int u = 0; u < w; ++u) c += part[u][e];\n    if (w == 31) cnt[e] = c + s;\n    for (int j = j0; j < j1; ++j) { const int v = __ldcg(ccnt + j * 32 + e); ccnt[j * 32 + e] = c; c += v; }\n    __syncthreads();\n  }\n  if (tid < 32) {\n    units_warp(cnt, off, order, tc, units, nunits);\n    {  // stable partition into units2: units of more than WGS_MAX tokens (moe_wgt) first, then the small ones (moe_wgs)\n      const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;\n      const int nu = nunits[0];\n      int nb = 0, nf = 0;\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX)); nf += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > 128));\n      }\n      nb -= nf; int pb = 0, ps = nb, pf = nu - nf;  // claude-tailb-h FOLD: [big][small][fold 129..152]\n      for (int i0 = 0; i0 < nu; i0 += 32) {\n        const int i = i0 + tid;\n        const bool ok = i < nu;\n        const int ue = ok ? units[3 * i] : 0, us = ok ? units[3 * i + 1] : 0, ul = ok ? units[3 * i + 2] : 0;\n        const bool big = ok && ul > WGS_MAX && ul <= 128, fol = ok && ul > 128;\n        const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big && !fol), bf = __ballot_sync(F, fol);\n        if (ok) {\n          const int dst = big ? pb + __popc(bb & lt) : fol ? pf + __popc(bf & lt) : ps + __popc(bs & lt);\n          units2[3 * dst] = ue; units2[3 * dst + 1] = us; units2[3 * dst + 2] = ul;\n        }\n        pb += __popc(bb); ps += __popc(bs); pf += __popc(bf);\n      }\n      if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb - nf; nunits2[2] = nf; }\n    }\n  }\n  __syncthreads();\n  for (int i = tid; i < (int)gridDim.x * 32; i += 1024) ccnt[i] += off[i & 31];  // web-latency a2p: all threads\n  if (tid == 0) *ticket = 0;  // ready for the next call\n}\n\n')

# WGS-PRC producer carry; the narrow maps and T<=1024 guard stay in the parent.
M_WGS_PRC = 3  # per-call mask: GU=1, DN=2, both=3
def M__wgs_prc_name(name, mode, m):
    if not PF_BUNDLE or m > 1024 or not (M_WGS_PRC & (1 << (mode - 1))):
        return name
    return name.replace("moe_wgs_narrow<", "moe_wgs_narrow_prc<", 1) if name.startswith("moe_wgs_narrow<") else name.replace("moe_wgs<", "moe_wgs_prc<", 1)

_WPRC_PARENT_KERNEL = M__kernel
def M__kernel(name: str, smem: int = 0):
    if not name.startswith(("moe_wgs_prc<", "moe_wgs_narrow_prc<")):
        return _WPRC_PARENT_KERNEL(name, smem)
    k = M__KERNELS.get(name)
    if k is None:
        narrow = name.startswith("moe_wgs_narrow_prc<")
        parent_name = name.replace("moe_wgs_narrow_prc<", "moe_wgs<", 1).replace("moe_wgs_prc<", "moe_wgs<", 1)
        src = _WPRC_NARROW_SRC if narrow else _WPRC_SRC
        k = torch.cuda._compile_kernel(M__SRC + M_WG_DEFS + f"#define M_PREP_PAIRS {M_PREP_PAIRS}\n" + M__SRC_WG + src,
                                       name, compute_capability="90a", nvcc_options=M_BND1_OPTS.get(name, M_WGS1_OPTS.get(parent_name)))
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        M__KERNELS[name] = k
    return k

# PF-G1P8-MODE0: uint4 transport on the existing stored-stream regime.
_G1P8_PARENT = "template <int TPB, bool GPOST, bool STREAMHINT, int MODE = 0>\n__global__ void __launch_bounds__(TPB, MODE == 2 ? BND_RC_MINB : (TPB <= 512 ? 2 : 1)) boundary_kernel(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,\n                                           const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,\n                                           const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,\n                                           float* __restrict__ sout, __nv_bfloat16* __restrict__ nout, int* __restrict__ zp = nullptr, int zn = 0,\n                                           const __nv_bfloat16* __restrict__ br1 = nullptr, float* __restrict__ rio = nullptr,\n                                           const float* __restrict__ alpha1 = nullptr, const float* __restrict__ beta1 = nullptr) {\n  pdl_enter();\n  // block 0 also zeroes the MoE's per-call counters (counts | work counter | tile done): saves a fill kernel\n  if (zn > 0 && blockIdx.x == 0)\n    for (int i = threadIdx.x; i < zn; i += TPB) zp[i] = 0;\n  constexpr int H = 8192, C = H / (TPB * 8), NW = TPB / 32;\n  const size_t row = blockIdx.x;\n  const int tid = threadIdx.x;\n  __shared__ float red[2][NW];\n  float b[C * 8], s[C * 8];\n  const __nv_bfloat16* br = branch + row * H;\n  const float* sr = stream + row * H;\n#pragma unroll\n  for (int c = 0; c < C; ++c) {\n    const int off = c * TPB * 8 + tid * 8;\n    uint4 v; float4 s0, s1;\n    if (STREAMHINT) { v = __ldcs(reinterpret_cast<const uint4*>(br + off)); s0 = __ldcs(reinterpret_cast<const float4*>(sr + off)); s1 = __ldcs(reinterpret_cast<const float4*>(sr + off + 4)); }\n    else { v = *reinterpret_cast<const uint4*>(br + off); s0 = *reinterpret_cast<const float4*>(sr + off); s1 = *reinterpret_cast<const float4*>(sr + off + 4); }\n    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }\n    s[c * 8 + 0] = s0.x; s[c * 8 + 1] = s0.y; s[c * 8 + 2] = s0.z; s[c * 8 + 3] = s0.w;\n    s[c * 8 + 4] = s1.x; s[c * 8 + 5] = s1.y; s[c * 8 + 6] = s1.z; s[c * 8 + 7] = s1.w;\n    if constexpr (MODE == 2) {\n      const uint4 u = *reinterpret_cast<const uint4*>(br1 + row * H + off);\n      const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);\n      const float r1p = rio[row];\n      const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha1 + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha1 + off + 4));\n      const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta1 + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta1 + off + 4));\n      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};\n      const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        const float2 f = __bfloat1622float2(hu[i]);\n        s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * (f.x * r1p));\n        s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * (f.y * r1p));\n      }\n    }\n  }\n  float ss = 0.f;\n#pragma unroll\n  for (int c = 0; c < C; ++c) {\n    const int off = c * TPB * 8 + tid * 8;\n    if constexpr (GPOST) {\n      const float4 g0 = g1p4(gpost + off), g1 = g1p4(gpost + off + 4);\n      b[c * 8 + 0] *= g0.x; b[c * 8 + 1] *= g0.y; b[c * 8 + 2] *= g0.z; b[c * 8 + 3] *= g0.w;\n      b[c * 8 + 4] *= g1.x; b[c * 8 + 5] *= g1.y; b[c * 8 + 6] *= g1.z; b[c * 8 + 7] *= g1.w;\n    }\n#pragma unroll\n    for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];\n  }\n#pragma unroll\n  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n  if ((tid & 31) == 0) red[0][tid >> 5] = ss;\n  __syncthreads();\n  float tot = 0.f;\n#pragma unroll\n  for (int i = 0; i < NW; ++i) tot += red[0][i];\n  const float r1 = rsqrtf(tot / H + 1e-8f);\n  if constexpr (MODE == 1) {\n    if (tid == 0) rio[row] = r1;\n  }\n  float ss2 = 0.f;\n  float* so = sout + row * H;\n#pragma unroll\n  for (int c = 0; c < C; ++c) {\n    const int off = c * TPB * 8 + tid * 8;\n    const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + off + 4));\n    const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta + off + 4));\n    const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};\n    const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * (b[c * 8 + i] * r1);\n      else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * (b[c * 8 + i] * r1));  // MODE 2 rebuilds it identically\n      ss2 += s[c * 8 + i] * s[c * 8 + i];\n    }\n    if constexpr (MODE != 1) {\n      float4 o0 = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]), o1 = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);\n      if (STREAMHINT) { __stcs(reinterpret_cast<float4*>(so + off), o0); __stcs(reinterpret_cast<float4*>(so + off + 4), o1); }\n      else { *reinterpret_cast<float4*>(so + off) = o0; *reinterpret_cast<float4*>(so + off + 4) = o1; }\n    }\n  }\n#pragma unroll\n  for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);\n  if ((tid & 31) == 0) red[1][tid >> 5] = ss2;\n  __syncthreads();\n  float tot2 = 0.f;\n#pragma unroll\n  for (int i = 0; i < NW; ++i) tot2 += red[1][i];\n  const float r2 = rsqrtf(tot2 / H + 1e-5f);\n  __nv_bfloat16* no = nout + row * H;\n#pragma unroll\n  for (int c = 0; c < C; ++c) {\n    const int off = c * TPB * 8 + tid * 8;\n    const float4 g0 = g1p4(gpre + off), g1 = g1p4(gpre + off + 4);\n    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};\n    uint4 o;\n    __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) ho[i] = __floats2bfloat162_rn(s[c * 8 + 2 * i] * r2 * gv[2 * i], s[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);\n    if (STREAMHINT) __stcs(reinterpret_cast<uint4*>(no + off), o); else *reinterpret_cast<uint4*>(no + off) = o;\n  }\n}"
_G1P8_TWIN = 'DEVI unsigned gshort2(unsigned w, float x, float y, float r) {\n  unsigned o;\n  asm("{ .reg .b32 lo, hi; .reg .f32 a, b, u, v; shl.b32 lo, %1, 16; and.b32 hi, %1, 0xffff0000; mov.b32 a, lo; mov.b32 b, hi; add.rn.ftz.f32 a, a, 0f3f800000; add.rn.ftz.f32 b, b, 0f3f800000; mul.rn.ftz.f32 u, %2, %4; mul.rn.ftz.f32 v, %3, %4; mul.rn.ftz.f32 u, u, a; mul.rn.ftz.f32 v, v, b; cvt.rn.bf16x2.f32 %0, v, u; }" : "=r"(o) : "r"(w), "f"(x), "f"(y), "f"(r));\n  return o;\n}\nDEVI uint2 gshort4(unsigned w0, unsigned w1, float x0, float x1, float x2, float x3, float r) {\n  uint2 o;\n  asm("{ .reg .b32 lo, hi; .reg .f32 a, b, u, v; .reg .b32 p, q; shl.b32 lo, %2, 16; and.b32 hi, %2, 0xffff0000; mov.b32 a, lo; mov.b32 b, hi; add.rn.ftz.f32 a, a, 0f3f800000; add.rn.ftz.f32 b, b, 0f3f800000; mul.rn.ftz.f32 u, %4, %8; mul.rn.ftz.f32 v, %5, %8; mul.rn.ftz.f32 u, u, a; mul.rn.ftz.f32 v, v, b; cvt.rn.bf16x2.f32 p, v, u; shl.b32 lo, %3, 16; and.b32 hi, %3, 0xffff0000; mov.b32 a, lo; mov.b32 b, hi; add.rn.ftz.f32 a, a, 0f3f800000; add.rn.ftz.f32 b, b, 0f3f800000; mul.rn.ftz.f32 u, %6, %8; mul.rn.ftz.f32 v, %7, %8; mul.rn.ftz.f32 u, u, a; mul.rn.ftz.f32 v, v, b; cvt.rn.bf16x2.f32 q, v, u; mov.b32 %0, p; mov.b32 %1, q; }" : "=r"(o.x), "=r"(o.y) : "r"(w0), "r"(w1), "f"(x0), "f"(x1), "f"(x2), "f"(x3), "f"(r));\n  return o;\n}\ntemplate <int TPB, bool GPOST, bool STREAMHINT, int MODE, int PACK>\n__global__ void __launch_bounds__(TPB, MODE == 2 ? BND_RC_MINB : (TPB <= 512 ? 2 : 1)) boundary_kernel_g1p8(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,\n                                           const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,\n                                           const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,\n                                           float* __restrict__ sout, __nv_bfloat16* __restrict__ nout, int* __restrict__ zp = nullptr, int zn = 0,\n                                           const __nv_bfloat16* __restrict__ br1 = nullptr, float* __restrict__ rio = nullptr,\n                                           const float* __restrict__ alpha1 = nullptr, const float* __restrict__ beta1 = nullptr) {\n  pdl_enter();\n  // block 0 also zeroes the MoE\'s per-call counters (counts | work counter | tile done): saves a fill kernel\n  if (zn > 0 && blockIdx.x == 0)\n    for (int i = threadIdx.x; i < zn; i += TPB) zp[i] = 0;\n  constexpr int H = 8192, C = H / (TPB * 8), NW = TPB / 32;\n  const size_t row = blockIdx.x;\n  const int tid = threadIdx.x;\n  __shared__ float red[2][NW];\n  float b[C * 8], s[C * 8];\n  const __nv_bfloat16* br = branch + row * H;\n  const float* sr = stream + row * H;\n#pragma unroll\n  for (int c = 0; c < C; ++c) {\n    const int off = c * TPB * 8 + tid * 8;\n    uint4 v; float4 s0, s1;\n    if (STREAMHINT) { v = __ldcs(reinterpret_cast<const uint4*>(br + off)); s0 = __ldcs(reinterpret_cast<const float4*>(sr + off)); s1 = __ldcs(reinterpret_cast<const float4*>(sr + off + 4)); }\n    else { v = *reinterpret_cast<const uint4*>(br + off); s0 = *reinterpret_cast<const float4*>(sr + off); s1 = *reinterpret_cast<const float4*>(sr + off + 4); }\n    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }\n    s[c * 8 + 0] = s0.x; s[c * 8 + 1] = s0.y; s[c * 8 + 2] = s0.z; s[c * 8 + 3] = s0.w;\n    s[c * 8 + 4] = s1.x; s[c * 8 + 5] = s1.y; s[c * 8 + 6] = s1.z; s[c * 8 + 7] = s1.w;\n    if constexpr (MODE == 2) {\n      const uint4 u = *reinterpret_cast<const uint4*>(br1 + row * H + off);\n      const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);\n      const float r1p = rio[row];\n      const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha1 + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha1 + off + 4));\n      const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta1 + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta1 + off + 4));\n      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};\n      const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        const float2 f = __bfloat1622float2(hu[i]);\n        s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * (f.x * r1p));\n        s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * (f.y * r1p));\n      }\n    }\n  }\n  float ss = 0.f;\n#pragma unroll\n  for (int c = 0; c < C; ++c) {\n    const int off = c * TPB * 8 + tid * 8;\n    if constexpr (GPOST) {\n      const float4 g0 = g1p4(gpost + off), g1 = g1p4(gpost + off + 4);\n      b[c * 8 + 0] *= g0.x; b[c * 8 + 1] *= g0.y; b[c * 8 + 2] *= g0.z; b[c * 8 + 3] *= g0.w;\n      b[c * 8 + 4] *= g1.x; b[c * 8 + 5] *= g1.y; b[c * 8 + 6] *= g1.z; b[c * 8 + 7] *= g1.w;\n    }\n#pragma unroll\n    for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];\n  }\n#pragma unroll\n  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n  if ((tid & 31) == 0) red[0][tid >> 5] = ss;\n  __syncthreads();\n  float tot = 0.f;\n#pragma unroll\n  for (int i = 0; i < NW; ++i) tot += red[0][i];\n  const float r1 = rsqrtf(tot / H + 1e-8f);\n  if constexpr (MODE == 1) {\n    if (tid == 0) rio[row] = r1;\n  }\n  float ss2 = 0.f;\n  float* so = sout + row * H;\n#pragma unroll\n  for (int c = 0; c < C; ++c) {\n    const int off = c * TPB * 8 + tid * 8;\n    const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + off + 4));\n    const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta + off + 4));\n    const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};\n    const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * (b[c * 8 + i] * r1);\n      else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * (b[c * 8 + i] * r1));  // MODE 2 rebuilds it identically\n      ss2 += s[c * 8 + i] * s[c * 8 + i];\n    }\n    if constexpr (MODE != 1) {\n      float4 o0 = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]), o1 = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);\n      if (STREAMHINT) { __stcs(reinterpret_cast<float4*>(so + off), o0); __stcs(reinterpret_cast<float4*>(so + off + 4), o1); }\n      else { *reinterpret_cast<float4*>(so + off) = o0; *reinterpret_cast<float4*>(so + off + 4) = o1; }\n    }\n  }\n#pragma unroll\n  for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);\n  if ((tid & 31) == 0) red[1][tid >> 5] = ss2;\n  __syncthreads();\n  float tot2 = 0.f;\n#pragma unroll\n  for (int i = 0; i < NW; ++i) tot2 += red[1][i];\n  const float r2 = rsqrtf(tot2 / H + 1e-5f);\n  __nv_bfloat16* no = nout + row * H;\n#pragma unroll\n  for (int c = 0; c < C; ++c) {\n    const int off = c * TPB * 8 + tid * 8;\n    const uint4 gw = __ldg(reinterpret_cast<const uint4*>(gpre + off));\n    uint4 o;\n    if constexpr (PACK == 1) {\n      const uint2 lo = gshort4(gw.x, gw.y, s[c*8], s[c*8+1], s[c*8+2], s[c*8+3], r2);\n      o.x = lo.x; o.y = lo.y;\n      const uint2 hi = gshort4(gw.z, gw.w, s[c*8+4], s[c*8+5], s[c*8+6], s[c*8+7], r2);\n      o.z = hi.x; o.w = hi.y;\n    } else {\n      o.x = gshort2(gw.x, s[c*8], s[c*8+1], r2);\n      o.y = gshort2(gw.y, s[c*8+2], s[c*8+3], r2);\n      o.z = gshort2(gw.z, s[c*8+4], s[c*8+5], r2);\n      o.w = gshort2(gw.w, s[c*8+6], s[c*8+7], r2);\n    }\n    if (STREAMHINT) __stcs(reinterpret_cast<uint4*>(no + off), o); else *reinterpret_cast<uint4*>(no + off) = o;\n  }\n}'
assert _CUDA_SRC.count(_G1P8_PARENT) == 1
_CUDA_SRC = _CUDA_SRC.replace(_G1P8_PARENT, _G1P8_PARENT + "\n" + _G1P8_TWIN, 1)
GLUE += '\nvoid k_boundary_g1p81(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,\n                const void* gpre, float* sout, void* nout, int T, bool has_gpost, cudaStream_t st, int* zp, int zn) {\n  if (has_gpost)\n    okc_launch(boundary_kernel_g1p8<BND_TPB, true, BND_HINT, 0, 1>, dim3(T), dim3(BND_TPB), 0, st, (const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn, (const __nv_bfloat16*)nullptr, (float*)nullptr, (const float*)nullptr, (const float*)nullptr);\n  else\n    okc_launch(boundary_kernel_g1p8<BND_TPB, false, BND_HINT, 0, 1>, dim3(T), dim3(BND_TPB), 0, st, (const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn, (const __nv_bfloat16*)nullptr, (float*)nullptr, (const float*)nullptr, (const float*)nullptr);\n}\n\nvoid k_boundary_g1p82(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,\n                const void* gpre, float* sout, void* nout, int T, bool has_gpost, cudaStream_t st, int* zp, int zn) {\n  if (has_gpost)\n    okc_launch(boundary_kernel_g1p8<BND_TPB, true, BND_HINT, 0, 2>, dim3(T), dim3(BND_TPB), 0, st, (const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn, (const __nv_bfloat16*)nullptr, (float*)nullptr, (const float*)nullptr, (const float*)nullptr);\n  else\n    okc_launch(boundary_kernel_g1p8<BND_TPB, false, BND_HINT, 0, 2>, dim3(T), dim3(BND_TPB), 0, st, (const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout, (__nv_bfloat16*)nout, zp, zn, (const __nv_bfloat16*)nullptr, (float*)nullptr, (const float*)nullptr, (const float*)nullptr);\n}\n'
CPP += '\nvoid k_boundary_g1p81(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,\n                const void* gpre, float* sout, void* nout, int T, bool has_gpost, cudaStream_t st, int* zp, int zn);\nvoid boundary_g1p81(torch::Tensor branch, torch::Tensor stream, torch::Tensor gpost, torch::Tensor alpha, torch::Tensor beta,\n              torch::Tensor gpre, torch::Tensor sout, torch::Tensor nout, bool has_gpost, torch::Tensor zero) {\n  k_boundary_g1p81(branch.data_ptr(), stream.data_ptr<float>(), gpost.data_ptr(), alpha.data_ptr<float>(), beta.data_ptr<float>(),\n             gpre.data_ptr(), sout.data_ptr<float>(), nout.data_ptr(), (int)branch.size(0), has_gpost, cur(),\n             zero.numel() ? zero.data_ptr<int>() : nullptr, (int)zero.numel());\n}\n\nvoid k_boundary_g1p82(const void* branch, const float* stream, const void* gpost, const float* alpha, const float* beta,\n                const void* gpre, float* sout, void* nout, int T, bool has_gpost, cudaStream_t st, int* zp, int zn);\nvoid boundary_g1p82(torch::Tensor branch, torch::Tensor stream, torch::Tensor gpost, torch::Tensor alpha, torch::Tensor beta,\n              torch::Tensor gpre, torch::Tensor sout, torch::Tensor nout, bool has_gpost, torch::Tensor zero) {\n  k_boundary_g1p82(branch.data_ptr(), stream.data_ptr<float>(), gpost.data_ptr(), alpha.data_ptr<float>(), beta.data_ptr<float>(),\n             gpre.data_ptr(), sout.data_ptr<float>(), nout.data_ptr(), (int)branch.size(0), has_gpost, cur(),\n             zero.numel() ? zero.data_ptr<int>() : nullptr, (int)zero.numel());\n}\n'
M_G1P8 = 2
_G1P8_COUNTS = {}

class _G1p8Module:
    def __init__(self, native):
        self.native = native

    def __getattr__(self, name):
        return getattr(self.native, name)

    def _call(self, name, args):
        arm = M_G1P8
        assert arm in (0, 1, 2)
        mode = int(args[8]) if name == 'boundary_rc' else 0
        target = name + f'_g1p8{arm}' if arm and name == 'boundary' else name
        key = f'{arm}:{mode}:{target}'
        _G1P8_COUNTS[key] = _G1P8_COUNTS.get(key, 0) + 1
        return getattr(self.native, target)(*args)

    def boundary(self, *args):
        return self._call('boundary', args)

    def boundary_rc(self, *args):
        return self._call('boundary_rc', args)

_g1p8_prepare = prepare
def prepare(weights):
    state = _g1p8_prepare(weights)
    state['mod'] = _G1p8Module(state['mod'])
    return state

# Whole-bundle switch. OFF is exactly the MODE0-short2 head dispatch.
_BUNDLE_WG_SOURCE = '\ntypedef unsigned long long u64;\n// shared-memory matrix descriptor: K-major, 128B swizzle, 8-row groups 1024 B apart\n__device__ __forceinline__ u64 wg_desc(u32 a) {\n  return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\n// dec() with both rows\' scales in one register (row r0 low half, r0 + 8 high half; the multiply selects the half)\n__device__ __forceinline__ u32 bmulh(u32 a, u32 s, bool hi) {\n  u32 b;\n  if (hi) asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {h, h}; }" : "=r"(b) : "r"(s));\n  else asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {l, l}; }" : "=r"(b) : "r"(s));\n  return bmul(a, b);\n}\n// box 1\'s layout (M__BITS_N, the MoE tab\'s nh): (a0, a1) in place; (a2, a3) 4 bits low, placed by q * k16 (an IMAD on\n// the FMA pipe); (a4, a5) rotate by 2 except the mantissa bit, placed by q * k64; (a6, a7) rotate by 6. 7 ALU + 2 IMAD\n__device__ __forceinline__ void dec2n(u32 q, u32 s, u32 k16, u32 k64, u32& p0, u32& p1, u32& p2, u32& p3) {\n  p0 = bmulh(q & 0x81C081C0u, s, false);\n  p1 = bmulh((q * k16) & 0x81C081C0u, s, true);\n  p2 = bmulh(((q * k64) & 0x00400040u) | (rotr(q, 2) & 0x81808180u), s, false);\n  p3 = bmulh(rotr(q, 6) & 0x81C081C0u, s, true);\n}\n// box3 DEC8 (layout M__BITS_N8): dec2n\'s registers from 5 LOP3 + 2 SHF + 1 IMAD; the masked multiply by kc = 4228 places the\n// three shifted copies of q & 0x001B001B without carries (check_layout.py). (okc/reviews/moe_dec8/dec8sw_f7ec0234.py)\n__device__ __forceinline__ void dec8(u32 q, u32 s, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {\n  p0 = bmulh(q & 0x81C081C0u, s, false);\n  p1 = bmulh(rotr(q, 22) & 0x81C081C0u, s, true);\n  p2 = bmulh(((q & 0x001B001Bu) * kc) & 0x81C081C0u, s, false);\n  p3 = bmulh(rotr(q, 19) & 0x81C081C0u, s, true);\n}\n__device__ __forceinline__ void dec2(u32 q, u32 s, u32& p0, u32& p1, u32& p2, u32& p3) {\n  p0 = bmulh(rotr(q, 2) & 0x81C081C0u, s, false);\n  p1 = bmulh(rotr(q, 6) & 0x81C081C0u, s, true);\n  p2 = bmulh(rotr(q, 12) & 0x81C081C0u, s, false);\n  p3 = bmulh((q & 0x80C080C0u) | (rotr(q, 8) & 0x01000100u), s, true);\n}\n// scale4_fast two scales per register: (byte 0, byte 1) -> tile 0\'s rows r0 | r0 + 8, (byte 2, byte 3) -> tile 1\'s.\n// k16 must be 16 but unknown to ptxas, so the multiply-add stays an IMAD on the FMA pipe (not a shift-add on the ALU)\n__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {\n  sa = __byte_perm(v, 0, 0x4140) * k16 + 0x77807780u;\n  sb = __byte_perm(v, 0, 0x4342) * k16 + 0x77807780u;\n}\n__device__ __forceinline__ void wg32(float* d, const u32* a, u64 b) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n__device__ __forceinline__ void wg48(float* d, const u32* a, u64 b) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n__device__ __forceinline__ void wg64(float* d, const u32* a, u64 b) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n__device__ __forceinline__ void wg96(float* d, const u32* a, u64 b) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n__device__ __forceinline__ void wg128(float* d, const u32* a, u64 b) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n\ntemplate <int N> __device__ __forceinline__ void wgn(float* d, const u32* a, u64 b) {\n  if constexpr (N == 32) wg32(d, a, b);\n  else if constexpr (N == 64) wg64(d, a, b);\n  else if constexpr (N == 48) wg48(d, a, b);  // moescale N48\n  else if constexpr (N == 96) wg96(d, a, b);\n  else wg128(d, a, b);\n}\n// keep the compiler from moving accumulator accesses across wgmma issue / wait points (else ptxas serializes)\ntemplate <int R> __device__ __forceinline__ void wg_pin(float (&acc)[2][R]) {\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n#pragma unroll\n    for (int i = 0; i < R; ++i) asm volatile("" : "+f"(acc[t][i]) :: "memory");\n}\n// position of physical column p (0..63) of a 64-wide K step in the fragments\' K order: L = 16 j + kk holds\n// p = 16 c + 4 j + v with kk = 2 c + (v & 1) + 8 (v >> 1)\n__device__ __forceinline__ int wg_linv(int p) { return 16 * ((p >> 2) & 3) + 2 * (p >> 4) + (p & 1) + 8 * ((p >> 1) & 1); }\n\n// xg[pos[p]] = x[p / 8] for every local pair p (pos from moe_prep: expert-sorted, contiguous per unit), each\n// 64-wide K step reordered as wg_linv says (the K order of the decoded weight fragments): output 16-B chunk c of a\n// step holds physical words c, 8 + c, 16 + c, 24 + c. One warp per pair (strided), lanes over the row\'s 512 chunks.\n__global__ void __launch_bounds__(256) moe_xgather(const u32* __restrict__ x, const int* __restrict__ pos, int npairs,\n                                                    uint4* __restrict__ xg) {\n  griddep_wait();\n  griddep_launch();\n  const int lane = threadIdx.x & 31;\n  for (int p = blockIdx.x * 8 + (threadIdx.x >> 5); p < npairs; p += gridDim.x * 8) {\n    const int q = __ldcg(pos + p);\n    if (q < 0) continue;\n    const u32* src = x + (size_t)(p >> 3) * (M_KD / 2);\n    uint4* dst = xg + (size_t)q * (M_KD / 8);\n#pragma unroll 4\n    for (int i = lane; i < M_KD / 8; i += 32) {\n      const u32* w = src + (i >> 3) * 32 + (i & 7);\n      dst[i] = make_uint4(w[0], w[8], w[16], w[24]);\n    }\n  }\n}\n\n#ifdef ITEM_TL\n__device__ long long wg_items[2][16384][4];  // probe: per item, per consumer warpgroup start/end (globaltimer)\n__device__ __forceinline__ long long wg_gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\n#endif\n\n// Large batches: the routing prep over many CTAs (one CTA took 80 us at 16K tokens). moe_prep_a: each CTA counts its\n// M_PREP_PAIRS pairs per local expert, parks each pair\'s rank in its CTA\'s bucket in pos and zeroes their sums of\n// squares; the last CTA to finish turns the counts into the unit table and, in ccnt, each CTA\'s first position per\n// expert. moe_prep_b: pos = that base + rank, stok[pos] = token.\n__global__ void __launch_bounds__(1024) moe_prep_a(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,\n    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,\n    int* __restrict__ ticket) {\n  __shared__ int cnt[32], off[32], order[32];\n  __shared__ int last;\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);\n  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {\n    sumsq[p] = 0.f;\n    const int e = ids[p] - lstart;\n    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside this CTA\'s bucket of its expert\n  }\n  __syncthreads();\n  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  if (tid < 32) {\n    int c = 0;\n    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }\n    cnt[tid] = c;\n    __syncwarp();\n    units_warp(cnt, off, order, tc, units, nunits);\n    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];\n    if (tid == 0) *ticket = 0;  // ready for the next call\n  }\n}\n\n__global__ void __launch_bounds__(1024) moe_prep_b(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, const int* __restrict__ ccnt, int* __restrict__ stok, int* __restrict__ pos) {\n  __shared__ int base[32];\n  griddep_wait();\n  griddep_launch();\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) base[tid] = __ldcg(ccnt + b * 32 + tid);\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_PREP_PAIRS);\n  for (int p = b * M_PREP_PAIRS + tid; p < p1; p += 1024) {\n    const int rk = pos[p];\n    if (rk >= 0) { const int q = base[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }\n  }\n}\n\n#ifndef M_A2P_PAIRS\n#define M_A2P_PAIRS 1024  // prefill-attn A2P: pairs per CTA of the a2p prep (= Python M_A2P_PAIRS)\n#endif\n// claude-pfgap-h ZPAD: zero each unit\'s pad rows [start + len, start + N) of xg and inter, N = the wgmma width the unit runs at,\n// so the pad columns\' MMAs read zeros (BET2-ZO #8724); block 0 zeroes sumsq\'s position headroom [p, ph). Same unit table as\n// moe_wgt / moe_wgs (units, nunits), so these are exactly the rows their pad columns read.\n__global__ void __launch_bounds__(256) moe_prep_padzero(const int* __restrict__ units, const int* __restrict__ nunits,\n    uint4* __restrict__ xg, uint4* __restrict__ inter, float* __restrict__ sumsq, int p, int ph) {\n  const int u = blockIdx.x;\n  if (u == 0) for (int i = p + (int)threadIdx.x; i < ph; i += 256) sumsq[i] = 0.f;\n  if (u >= nunits[0]) return;\n  const int start = units[3 * u + 1], len = units[3 * u + 2];\n  const int n = len <= 24 ? ((len + 7) & ~7) : len <= 48 ? 48 : len <= 64 ? 64 : len <= 96 ? 96 : 128;\n  const uint4 z = {0u, 0u, 0u, 0u};\n  const long long b = (long long)(start + len) * 512;  // 4096 bf16 = 512 uint4 per row\n  for (int i = (int)threadIdx.x; i < (n - len) * 512; i += 256) { xg[b + i] = z; inter[b + i] = z; }\n}\n\n__global__ void __launch_bounds__(1024) moe_prep_b1k(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, const int* __restrict__ ccnt, int* __restrict__ stok, int* __restrict__ pos) {\n  __shared__ int base[32];\n  griddep_wait();\n  griddep_launch();\n  const int tid = threadIdx.x, b = blockIdx.x;\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) base[tid] = __ldcg(ccnt + b * 32 + tid);\n  __syncthreads();\n  const int p1 = min(npairs, (b + 1) * M_A2P_PAIRS);\n  for (int p = b * M_A2P_PAIRS + tid; p < p1; p += 1024) {\n    const int rk = pos[p];\n    if (rk >= 0) { const int q = base[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }\n  }\n}\n\n// TMA / mbarrier helpers (sm_90a)\nstruct __align__(64) TMap { u64 v[16]; };  // CUtensorMap, passed by value (__grid_constant__)\n__device__ __forceinline__ void mbar_init(u32 a, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }\n__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }\n__device__ __forceinline__ void mbar_expect(u32 a, u32 bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");\n}\n__device__ __forceinline__ void mbar_wait(u32 a, u32 parity) {\n  u32 ok;\n  do {\n    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"\n                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");\n  } while (!ok);\n}\n__device__ __forceinline__ void tma_2d(u32 dst, const TMap* tm, int c0, int c1, u32 bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory");\n}\n__device__ __forceinline__ void tma_3d(u32 dst, const TMap* tm, int c0, int c1, int c2, u32 bar) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"\n               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");\n}\n\n__device__ __forceinline__ u32 wg_word(const uint4& q, int j) { return j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w; }\n// two floats -> bf16x2, round to nearest even (one F2FP): lo -> bits 0-15, hi -> bits 16-31; halves back to float\n__device__ __forceinline__ u32 bf2pack(float lo, float hi) {\n  u32 r;\n  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));\n  return r;\n}\n__device__ __forceinline__ float bflo(u32 v) { return __uint_as_float(v << 16); }\n__device__ __forceinline__ float bfhi(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }\n// reduce-scatter step over lane ^ x: keep half of v[0..N) (the upper half if hi), add the partner\'s copy of it\ntemplate <int N> __device__ __forceinline__ void wg_rs(float* v, const bool hi, const int x) {\n#pragma unroll\n  for (int k = 0; k < N / 2; ++k) {\n    const float send = hi ? v[k] : v[k + N / 2], keep = hi ? v[k + N / 2] : v[k];\n    v[k] = keep + __shfl_xor_sync(0xffffffffu, send, x);\n  }\n}\n// SiLU of a BF16-rounded gate as g / (1 + e^-g), e^-g = 2^(-g log2 e) like __expf but flush-to-zero (only a denormal\n// e^-g is flushed, and 1 + denormal == 1 in FP32: same result, without __expf\'s denormal-range fix-up)\n__device__ __forceinline__ float wg_silu_t(float g) {  // lab epi 12: g sigmoid(g) = 0.5 g (1 + tanh(0.5 g)), one MUFU\n  float t;\n  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));\n  return 0.5f * g * (1.0f + t);\n}\n__device__ __forceinline__ float wg_silu(float g) {\n  float t;\n  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(t) : "f"(g * -1.4426950408889634f));\n  return __fdividef(g, 1.0f + t);\n}\n\ntemplate <bool T> __device__ __forceinline__ float wg_act(float g) { return T ? wg_silu_t(g) : wg_silu(g); }  // lab epi\n\n// Stage ring of the wgmma GEMMs: buffer b = [token tile 128 x 64 bf16, 128B-swizzled (16 KB)][codes of the CTA\'s\n// 16 tiles, 512 B each: gate/up mode 8 gate tiles then 8 up tiles, down mode tiles in order][scales of its 8 tile\n// pairs, 128 B each]; full[b] (TMA bytes) and empty[b] (8 consumer warps) mbarriers.\n#define WG_XB 16384\n#define WG_SB (WG_XB + 16 * 512 + 8 * 128)\n\n// Consumer side of one item: unit of len <= 32 Q tokens (N = 32 Q per wgmma), ring stages g0 .. g0 + 63. Per 64-wide\n// step, per k16 block j: one wgmma per tile of the warp\'s pair on fragments decoded just before; the decode of block\n// j + 1 runs while they execute (a warpgroup\'s own ALU work does not overlap its wgmmas otherwise). After block 0 of\n// step s, step s - 1\'s wgmmas are done and its buffer is released; after block 2 the next step\'s codes and scales are\n// read (their shared-memory latency hides under blocks 2-3). lw: consumer warp 0..7 (the item\'s tile pair);\n// red/wgbar: its warpgroup\'s reduce area [4 warps][128] and named barrier; dcount: the unit\'s done counter (gate/up).\ntemplate <int MODE, int Q, int ST, bool FASTS, int EPI, bool NH, int NW = 32 * Q, bool D8 = false>  // moescale N48: NW = wgmma N\n__device__ __forceinline__ void wg_titem_drain(const int e, const int start, const int len, const int rt, const int g0,\n    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,\n    const int lw, const int wgbar, int* __restrict__ dcount) {\n  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;\n  const int pr = rt * 8 + lw;\n  constexpr bool TANH = EPI == 12 || EPI >= 14, REL = EPI == 1 || EPI == 12 || EPI >= 14;  // lab epi: tanh silu, release publish\n  constexpr bool STG1 = EPI == 2 || EPI == 14 || EPI == 17, STG2 = EPI == 16 || EPI == 17 || EPI == 19 || EPI == 20;  // lab epi: staged gate/up, down stores\n  constexpr bool W13P = EPI == 19 || EPI == 20, PAIRST = EPI == 20;  // mk_w13p2: lane-pair u32 stores  // box 7 mk_w13p: gate/up rows permuted at prepare, so a feature\'s K slot is its index\n  // loaded now, used by the epilogue (asm volatile keeps the loads ahead of the main loop)\n  float gsr;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));\n  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w) of rows fa, fa + 8 (wv0) and fa + 16, fa + 24 (wv1)\n  if (MODE == 2) {\n    const u16* wp = nw1 + (32 * pr + 4 * r0);\n    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"\n                 : "=r"(wv0), "=r"(wv1) : "l"(wp));\n  }\n  float acc[2][16 * Q];\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n#pragma unroll\n    for (int i = 0; i < 16 * Q; ++i) acc[t][i] = 0.f;\n  wg_pin<16 * Q>(acc);\n  uint4 q0, q1, n0, n1;\n  u32 nv;\n  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {  // wait for stage b, read this warp\'s codes, scales\n    mbar_wait(bars + 8 * b, ph);\n    const unsigned char* p = smem + b * WG_SB + WG_XB;\n    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);\n    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);\n    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);\n  };\n  u32 A[2][2][4];\n  u32 sa, sb;\n  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas: the scale shift stays an IMAD on the FMA pipe\n  const u32 k64 = k16 << 2;  // NH: dec2n\'s second run-time multiplier\n  u32 kc = 0;  // box3 DEC8: dec8\'s run-time 4228 (one IMAD, no shift chain)\n  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }\n  auto scales = [&](u32 sv) {\n    if (FASTS) scale4_pair(sv, k16, sa, sb);\n    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }\n  };\n  auto decode = [&](int j, int buf) {  // block j of the current step\'s codes -> A[buf]\n    if (D8) {  // box3 DEC8: codes packed with M__BITS_N8 (prefill-attn mk_d8.py)\n      dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else if (NH) {  // codes packed with M__BITS_N\n      dec2n(wg_word(q0, j), sa, k16, k64, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2n(wg_word(q1, j), sb, k16, k64, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    } else {\n      dec2(wg_word(q0, j), sa, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);\n      dec2(wg_word(q1, j), sb, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);\n    }\n  };\n  int b = g0 % ST, ph = (g0 / ST) & 1;  // ring stage of the current step and its phase, advanced without divisions\n  fetch(b, ph, q0, q1, nv);\n  scales(nv);\n  decode(0, 0);\n  static_assert(NSTEP >= 2, "final step peel");\n  for (int s = 0; s < NSTEP - 1; ++s) {\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    const u64 d0 = wg_desc(sbase + b * WG_SB);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgn<NW>(acc[0], A[j & 1][0], d0 + 2 * j);\n      wgn<NW>(acc[1], A[j & 1][1], d0 + 2 * j);\n      wg_commit();\n      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)\n      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n      if (j == 2) fetch(bn, pn, n0, n1, nv);\n      if (j < 3) {\n        decode(j + 1, (j + 1) & 1);\n      } else {\n        q0 = n0;\n        q1 = n1;\n        scales(nv);\n        decode(0, 0);\n      }\n    }\n    b = bn;\n    ph = pn;\n  }\n  { // Last K64 step: no next fetch/decode; final wait0 subsumes wait1.\n    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);\n    const u64 d0 = wg_desc(sbase + b * WG_SB);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      wg_fence();\n      wgn<NW>(acc[0], A[j & 1][0], d0 + 2 * j);\n      wgn<NW>(acc[1], A[j & 1][1], d0 + 2 * j);\n      wg_commit();\n      if (j == 3) wg_wait<0>(); else wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)\n      if (j == 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n      if (j < 3) {\n        decode(j + 1, (j + 1) & 1);\n      }\n    }\n    b = bn;\n    ph = pn;\n  }\n  wg_pin<16 * Q>(acc);\n  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));\n  const float gs = gsr * 128.0f;\n  if (MODE == 1 && STG1) {  // lab epi 2 / 14 / 17: stage the warpgroup\'s [tokens][64 features], then 16-B row stores\n    const int f0 = 16 * pr + r0, f1 = f0 + 8;\n    const int base = f0 & ~63, p0 = wg_linv(f0 & 63), p1 = wg_linv(f1 & 63);  // base = 128 rt + 64 (lw >> 2)\n    u16* stg = (u16*)(smem + ST * WG_SB + 16 * ST + 8 * 128 * 4) + (lw >> 2) * (128 * 64);\n#pragma unroll\n    for (int i = 0; i < 4 * Q; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)\n      const int tk = 8 * i + 2 * c;\n      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);\n      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      const u32 h0 = bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));\n      const u32 h1 = bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));\n      const int s0 = (tk & 7), s1 = ((tk + 1) & 7);\n      stg[tk * 64 + (((p0 >> 3) ^ s0) << 3) + (p0 & 7)] = (u16)h0;\n      stg[tk * 64 + (((p1 >> 3) ^ s0) << 3) + (p1 & 7)] = (u16)h1;\n      stg[(tk + 1) * 64 + (((p0 >> 3) ^ s1) << 3) + (p0 & 7)] = (u16)(h0 >> 16);\n      stg[(tk + 1) * 64 + (((p1 >> 3) ^ s1) << 3) + (p1 & 7)] = (u16)(h1 >> 16);\n    }\n    bar(wgbar, 128);  // the warpgroup\'s 4 warps have staged their 16 features each\n    const int wt = threadIdx.x & 127;\n    uint4 v[2 * Q];\n#pragma unroll\n    for (int k = 0; k < 2 * Q; ++k) {  // 32 Q tokens x 8 chunks of 16 B over 128 threads\n      const int ch = wt + 128 * k, t = ch >> 3, j = ch & 7;\n      v[k] = *(const uint4*)(stg + t * 64 + ((j ^ (t & 7)) << 3));\n    }\n#pragma unroll\n    for (int k = 0; k < 2 * Q; ++k) {\n      const int ch = wt + 128 * k, t = ch >> 3, j = ch & 7;\n      if (t < len) *(uint4*)(inter + (size_t)(start + t) * M_KD + base + 8 * j) = v[k];\n    }\n    bar(wgbar, 128);  // every thread\'s stores precede the release below (cumulative); the staging is free again\n    if (dcount && wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 4;" ::"l"(dcount) : "memory");\n  } else if (MODE == 1) {\n    const int f0 = 16 * pr + r0, f1 = f0 + 8;\n    const int o0 = W13P ? f0 : (f0 & ~63) + wg_linv(f0 & 63), o1 = W13P ? f1 : (f1 & ~63) + wg_linv(f1 & 63);\n#pragma unroll\n    for (int i = 0; i < 4 * Q; ++i) {  // rows f0 / f1, tokens tk (low halves) and tk + 1 (high halves)\n      const int tk = 8 * i + 2 * c;\n      const u32 g0 = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), u0 = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs);\n      const u32 g1 = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs), u1 = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      const u32 h0 = EPI == 11 ? bf2pack(bflo(g0) * 0.5f * bflo(u0), bfhi(g0) * 0.5f * bfhi(u0))\n                   : bf2pack(wg_act<TANH>(bflo(g0)) * bflo(u0), wg_act<TANH>(bfhi(g0)) * bfhi(u0));\n      const u32 h1 = EPI == 11 ? bf2pack(bflo(g1) * 0.5f * bflo(u1), bfhi(g1) * 0.5f * bfhi(u1))\n                   : bf2pack(wg_act<TANH>(bflo(g1)) * bflo(u1), wg_act<TANH>(bfhi(g1)) * bfhi(u1));\n      if (PAIRST) {  // box 7 mk_w13p2: the even lane stores slots o0, o0 + 1; the odd lane o1 - 1, o1\n        const bool odd = r0 & 1;\n        const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);\n        const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;\n        const int sl = odd ? o1 - 1 : o0;\n        if (tk < len) *(u32*)(inter + (size_t)(start + tk) * M_KD + sl) = __byte_perm(lo2, hi2, 0x5410);\n        if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * M_KD + sl) = __byte_perm(lo2, hi2, 0x7632);\n      } else {\n        if (EPI != 9 && (EPI == 10 ? len < 0 : tk < len)) {\n          u16* o = inter + (size_t)(start + tk) * M_KD;\n          o[o0] = (u16)h0;\n          o[o1] = (u16)h1;\n        }\n        if (EPI != 9 && (EPI == 10 ? len < 0 : tk + 1 < len)) {\n          u16* o = inter + (size_t)(start + tk + 1) * M_KD;\n          o[o0] = (u16)(h0 >> 16);\n          o[o1] = (u16)(h1 >> 16);\n        }\n      }\n    }\n    if (dcount) {  // publish: this warp\'s slice of the unit is written (the down GEMM waits for all of them)\n      if (REL) {  // lab epi: the warp barrier orders every lane\'s stores before lane 0\'s gpu-scope release\n        __syncwarp();\n        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");\n      } else {\n        if (EPI != 8) __threadfence();\n        __syncwarp();\n        if (lane == 0) atomicAdd(dcount, 1);\n      }\n    }\n  } else {\n    const int fa = 32 * pr + r0;\n    const u32 dstg = sbase + ST * WG_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;  // lab epi 16 / 17: this warp\'s 2 x 512 B\n    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened\n    constexpr int NV = 8 * Q;\n    float v[NV];  // v[2 i + h]: this thread\'s 4 rows of token 8 i + 2 c + h\'s sum of (y (1 + w))^2\n#pragma unroll\n    for (int i = 0; i < 4 * Q; ++i) {  // rows fa, fa + 8, fa + 16, fa + 24; tokens tk (low halves), tk + 1 (high)\n      const int tk = 8 * i + 2 * c;\n      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);\n      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);\n      v[2 * i] = 0.f;\n      v[2 * i + 1] = 0.f;\n      if (STG2) {  // lab epi 16 / 17: block i\'s [8 tokens][32 rows] transposed into shared memory, then 16-B row stores\n        const u32 sb = dstg + (i & 1) * 512;  // 2 buffers: block i + 1\'s __syncwarp orders block i\'s reads before block i + 2\'s writes\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                     :: "r"(sb + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");\n        __syncwarp();\n        const int t2 = lane >> 2;  // token 8 i + t2, rows 32 pr + 8 (lane & 3) .. + 7\n        uint4 q;\n        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)\n                     : "r"(sb + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");\n        if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * M_KD + 32 * pr + 8 * (lane & 3)) = q;\n      }\n      if (tk < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {  // lab epi 15: timing only (stores off, values kept)\n          u16* o = Y + (size_t)(start + tk) * M_KD + fa;\n          o[0] = (u16)ya; o[8] = (u16)yb; o[16] = (u16)yc; o[24] = (u16)yd;\n        }\n        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;\n        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n      if (tk + 1 < len) {\n        if (!STG2 && (EPI == 15 ? len < 0 : true)) {\n          u16* o = Y + (size_t)(start + tk + 1) * M_KD + fa;\n          o[0] = (u16)(ya >> 16); o[8] = (u16)(yb >> 16); o[16] = (u16)(yc >> 16); o[24] = (u16)(yd >> 16);\n        }\n        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;\n        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;\n      }\n    }\n    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16 (the same pairings as a butterfly, so the same FP32 sums),\n    // each step keeping half the values: lane r0 ends with v[k] = token of index Q rev3(r0) + k, k < Q\n    wg_rs<NV>(v, r0 & 1, 4);\n    wg_rs<NV / 2>(v, (r0 >> 1) & 1, 8);\n    wg_rs<NV / 4>(v, r0 >> 2, 16);\n    const int rv = ((r0 & 1) << 2) | (r0 & 2) | (r0 >> 2);\n#pragma unroll\n    for (int k = 0; k < Q; ++k) {\n      const int m = Q * rv + k;\n      red[((threadIdx.x >> 5) & 3) * 128 + 8 * (m >> 1) + 2 * c + (m & 1)] = v[k];\n    }\n    bar(wgbar, 128);  // each warpgroup reduces its own 4 warps (no barrier between warpgroups)\n    for (int t = threadIdx.x & 127; t < len; t += 128) {\n      float s = 0.f;\n#pragma unroll\n      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];\n      if (EPI == 13 ? len < 0 : true) atomicAdd(sumsq + start + t, s);\n    }\n    bar(wgbar, 128);  // red is free again\n  }\n}\n\n// MODE 1: gate/up GEMM, item = (unit, 8 tile pairs): consumer warp w owns gate tile 8 rt + w and up tile\n// 256 + 8 rt + w, out inter[pos][linv-ordered feature] = bf16(silu(gate) * up).\n// MODE 2: down GEMM, item = (unit, 8 tile pairs): warp w owns tiles 2 p, 2 p + 1 (p = 8 rt + w), out\n// Y[pos][row] = bf16 y and sumsq[pos] += sum (y * bf16(1 + w))^2 (CTA-reduced, one atomic per token).\n// 384 threads: warpgroup 0 produces (one thread: per stage one TMA of the unit\'s 128-row token tile, tmx:\n// [positions, 4096] bf16 expert-sorted, and 24 bulk copies of the 8 consumer warps\' weight chunks; registers given\n// back with setmaxnreg), warpgroups 1-2 consume. Persistent CTAs, items round-robin (static: producer and\n// consumers walk the same list).\n// done (optional): per-unit counters (zeroed by moe_prep). Gate/up: each consumer warp adds 1 per item once its\n// slice is written (8 x 32 per unit). Down: no grid-wide wait for the gate/up GEMM; the producer waits for its unit\'s\n// count before that unit\'s token-tile TMA, so down work starts on SMs the gate/up GEMM\'s tail leaves idle.\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false>  // moescale N48; box3 DEC8\n__global__ void __launch_bounds__(384, 1) moe_wgt(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WG_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WG_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (MODE == 1 || !done) griddep_wait();  // down with counters: per-unit waits below instead\n  griddep_launch();\n  const int total = nunits[0] * NRT;\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int g = 0;\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * u], start = units[3 * u + 1], nq = (units[3 * u + 2] + 31) >> 5;\n        // token tile box: rows start .. start + 32 nq\' - 1 (nq\' = 1, 2 or 4), K step s\n        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;\n        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s, ++g) {\n          const int b = g % ST;\n          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);\n          const u32 fb = bars + 8 * b, sb = sbase + b * WG_SB;\n          mbar_expect(fb, WG_SB - WG_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WG_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WG_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n        }\n      }\n    }\n    return;\n  }\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];\n    const int nq = (len + 31) >> 5;\n    if (nq >= 4) wg_titem_drain<MODE, 4, ST, FASTS, EPI, NH, 128, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else if (nq == 3) wg_titem_drain<MODE, 3, ST, FASTS, EPI, NH, 96, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else if constexpr (N48) {  // moescale N48: 25-48 tokens on the m64n48 K loop with the 64-token epilogue\n      if (len > 48) wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n      else wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 48, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    }\n    else if (nq == 2) wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else wg_titem_drain<MODE, 1, ST, FASTS, EPI, NH, 32, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n}\n\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false>  // moescale N48; box3 DEC8\n__global__ void __launch_bounds__(384, 1) moe_wgt_prc1(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WG_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WG_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (MODE == 1 || !done) griddep_wait();  // down with counters: per-unit waits below instead\n  griddep_launch();\n  const int total = nunits[0] * NRT;\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int b = 0, phase = 1;\n      bool primed = false;  // no empty wait on the initial traversal\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * u], start = units[3 * u + 1], nq = (units[3 * u + 2] + 31) >> 5;\n        // token tile box: rows start .. start + 32 nq\' - 1 (nq\' = 1, 2 or 4), K step s\n        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;\n        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s) {\n          if (primed) mbar_wait(bars + 8 * (ST + b), phase);\n          const u32 fb = bars + 8 * b, sb = sbase + b * WG_SB;\n          mbar_expect(fb, WG_SB - WG_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WG_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WG_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n          ++b;\n          if (b == ST) {\n            b = 0; phase ^= 1; primed = true;\n          }\n        }\n      }\n    }\n    return;\n  }\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];\n    const int nq = (len + 31) >> 5;\n    if (nq >= 4) wg_titem_drain<MODE, 4, ST, FASTS, EPI, NH, 128, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else if (nq == 3) wg_titem_drain<MODE, 3, ST, FASTS, EPI, NH, 96, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else if constexpr (N48) {  // moescale N48: 25-48 tokens on the m64n48 K loop with the 64-token epilogue\n      if (len > 48) wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n      else wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 48, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    }\n    else if (nq == 2) wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else wg_titem_drain<MODE, 1, ST, FASTS, EPI, NH, 32, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n}\n\ntemplate <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false>  // moescale N48; box3 DEC8\n__global__ void __launch_bounds__(384, 1) moe_wgt_bundle(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,\n    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,\n    const float* __restrict__ GS, const int* __restrict__ units,\n    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int* __restrict__ done) {\n  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;\n  extern __shared__ unsigned char wg_smem_raw[];\n  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);\n  const u32 sbase = (raw + 1023) & ~1023u;\n  unsigned char* smem = wg_smem_raw + (sbase - raw);\n  const u32 bars = sbase + ST * WG_SB;  // full[ST], empty[ST]\n  float* red = (float*)(smem + ST * WG_SB + 16 * ST);  // [8 warps][128 tokens]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (MODE == 1 || !done) griddep_wait();  // down with counters: per-unit waits below instead\n  griddep_launch();\n  const int total = nunits[0] * NRT;\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");\n    if (warp == 0 && lane == 0) {\n      int b = 0, phase = 1;\n      bool primed = false;  // no empty wait on the initial traversal\n      u32 fb = bars, sb = sbase;\n      for (int item = blockIdx.x; item < total; item += gridDim.x) {\n        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * u], start = units[3 * u + 1], nq = (units[3 * u + 2] + 31) >> 5;\n        // token tile box: rows start .. start + 32 nq\' - 1 (nq\' = 1, 2 or 4), K step s\n        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;\n        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;\n        if (MODE == 2 && done) {  // this unit\'s intermediate rows written by the gate/up GEMM\n          while (true) {\n            int v;\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");\n            if (v >= 8 * 32) break;\n            __nanosleep(128);\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)\n        }\n        for (int s = 0; s < NSTEP; ++s) {\n          if (primed) mbar_wait(bars + 8 * (ST + b), phase);\n          mbar_expect(fb, WG_SB - WG_XB + xbytes);\n          tma_2d(sb, tm, 64 * s, start, fb);\n          if (MODE == 1) {  // tmw boxes: 8 tiles x 512 B of one K step (codes [tile][step][512 B])\n            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 8 * rt, fb);\n            tma_3d(sb + WG_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);\n          } else {          // 16 tiles x 512 B\n            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 16 * rt, fb);\n          }\n          tma_3d(sb + WG_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);  // scales of the 8 pairs\n          ++b;\n          fb += 8; sb += WG_SB;\n          if (b == ST) {\n            b = 0; phase ^= 1; primed = true;\n            fb = bars; sb = sbase;\n          }\n        }\n      }\n    }\n    return;\n  }\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");\n  const int cw = warp - 4;  // consumer warp 0..7\n  int g0 = 0;\n  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {\n#ifdef ITEM_TL\n    const long long t_item = wg_gtime();\n#endif\n    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];\n    const int nq = (len + 31) >> 5;\n    if (nq >= 4) wg_titem_drain<MODE, 4, ST, FASTS, EPI, NH, 128, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else if (nq == 3) wg_titem_drain<MODE, 3, ST, FASTS, EPI, NH, 96, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else if constexpr (N48) {  // moescale N48: 25-48 tokens on the m64n48 K loop with the 64-token epilogue\n      if (len > 48) wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n      else wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 48, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    }\n    else if (nq == 2) wg_titem_drain<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n    else wg_titem_drain<MODE, 1, ST, FASTS, EPI, NH, 32, D8>(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, red + (cw >> 2) * 512, cw, 1 + (cw >> 2), done ? done + u : nullptr);\n#ifdef ITEM_TL\n    if ((threadIdx.x & 127) == 0 && item < 16384) {  // per consumer warpgroup: start, end (globaltimer ns)\n      wg_items[MODE - 1][item][2 * (cw >> 2)] = t_item;\n      wg_items[MODE - 1][item][2 * (cw >> 2) + 1] = wg_gtime();\n    }\n#endif\n  }\n}\n\n'

_bundle_prepare_moe = M_prepare
def M_prepare(weights):
    state = _bundle_prepare_moe(weights)
    state["bundle_nw4"] = state["nw1"].view(128, 4, 8).transpose(1, 2).contiguous()
    return state

_bundle_kernel_parent = M__kernel
def M__kernel(name, smem=0):
    if not name.startswith("moe_wgt_bundle<"):
        return _bundle_kernel_parent(name, smem)
    k = M__KERNELS.get(name)
    if k is None:
        k = torch.cuda._compile_kernel(M__SRC + M_WG_DEFS + f"#define M_PREP_PAIRS {M_PREP_PAIRS}\n" + _BUNDLE_WG_SOURCE,
                                       name, compute_capability="90a")
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        M__KERNELS[name] = k
    return k


# ---- claude-tailb-h FOLD (okc/muse_prefill_layer/claude_tailb/mk_fold.py): moe_wgtf = moe_wgt_prc2 on the fold units (129..152 tokens) at Q 5,
# from a copy of M__SRC_WG (160-row x stage, [4][160] reduce area), compiled only for moe_wgtf names: every other kernel's input is untouched ----
FOLD_CTAS = 64  # moe_wgtf grid: 2 fold units per wave at gate/up (32 items each), 4 at down; persistent CTAs cover any count
FOLD_ARMS = (2,)  # compiled at prepare
FOLD_ORDER = 0  # claude-tailb2-h CO-RUN (mk_co.py), read per call: 0 = wgt -> wgtf -> wgs (FOLDX), 1 = wgt -> wgs -> wgtf


def _tailb_src(src):
    def r(t, old, new, n=1):
        assert t.count(old) == n, ("tailb anchor", old[:70], t.count(old), n)
        return t.replace(old, new)
    tpl = ("template <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false>  // moescale N48; box3 DEC8\n"
           "__global__ void __launch_bounds__(384, 1) moe_wgt_prc2(")
    assert src.count(tpl) == 1 and src.rstrip().endswith("}")  # moe_wgt_prc2 is M__SRC_WG's last kernel
    head, k = src[:src.index(tpl)], src[src.index(tpl):]
    head = r(head, "template <int N> __device__ __forceinline__ void wgn(",
             "".join(M__wgmma_fn(n) for n in (136, 144, 152)) + "template <int N> __device__ __forceinline__ void wgn(")
    head = r(head, "else wg128(d, a, b);", "else if constexpr (N == 136) wg136(d, a, b);\n  else if constexpr (N == 144) wg144(d, a, b);\n"
             "  else if constexpr (N == 152) wg152(d, a, b);\n  else wg128(d, a, b);")
    head = r(head, "#define WG_XB 16384", "#define WG_XB 20480  // tailb: 160 token rows per stage (WG_SB 29,696 = 29 x 1024)")
    head = r(head, "8 * 128 * 4", "8 * 160 * 4", 2)
    head = r(head, "red[((threadIdx.x >> 5) & 3) * 128 + 8 * (m >> 1)", "red[((threadIdx.x >> 5) & 3) * 160 + 8 * (m >> 1)")
    head = r(head, "s += red[w * 128 + t];", "s += red[w * 160 + t];")
    k = r(k, tpl, "__device__ int wgtf_exit_ticket;  // tailb: moe_wgtf<2> CTAs past their last TMA issue; the last one resets it\n"
          "template <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false, int NWF = 152>  // NWF 152: N152 only, else 136 / 144 / 152\n"
          "__global__ void __launch_bounds__(384, 1) moe_wgtf(")
    k = r(k, "  if (MODE == 1 || !done) griddep_wait();  // down with counters: per-unit waits below instead\n  griddep_launch();\n  const int total = nunits[0] * NRT;\n",
          "  static_assert(!(EPI == 2 || EPI == 14 || EPI == 17), \"tailb: the STG1 staging is sized for 128 tokens\");\n"
          "  if (!done) griddep_wait();  // tailb: with counters no wait, as moe_wgs: moe_wgt waited for the gather before triggering\n"
          "  griddep_launch();\n"
          "  const int ub = nunits[0] + nunits[1], total = nunits[2] * NRT;  // tailb: the fold units follow the big and the small ones\n"
          "  if ((int)blockIdx.x >= total) {  // tailb: no item here: leave at once (MODE 2 still takes its exit ticket)\n"
          "    if (MODE == 2 && tid == 0 && atomicAdd(&wgtf_exit_ticket, 1) == (int)gridDim.x - 1) { griddep_wait(); wgtf_exit_ticket = 0; }\n"
          "    return;\n"
          "  }\n")
    k = r(k, "        const int u = item / NRT, rt = item % NRT;\n        const int e = units[3 * u], start = units[3 * u + 1], nq = (units[3 * u + 2] + 31) >> 5;",
          "        const int u = ub + item / NRT, rt = item % NRT;\n        const int e = units[3 * u], start = units[3 * u + 1];")
    k = r(k, "        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;\n        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;",
          "        const TMap* tm = &tmx;\n        const u32 xbytes = 160 * 128;  // tailb: the 128-row box + a 32-row box at row 128")
    k = r(k, "          tma_2d(sb, tm, 64 * s, start, fb);",
          "          tma_2d(sb, tm, 64 * s, start, fb);\n          tma_2d(sb + 128 * 128, &tmx32, 64 * s, start + 128, fb);  // tailb: rows 128..159")
    k = r(k, "        }\n      }\n    }\n    return;\n  }\n  asm volatile(\"setmaxnreg.inc.sync.aligned.u32 232;",
          "        }\n      }\n"
          "      if (MODE == 2 && atomicAdd(&wgtf_exit_ticket, 1) == (int)gridDim.x - 1) {  // tailb: only the last issuer waits, so the grid\n"
          "        griddep_wait();  // can't complete before moe_wgt's down grid (moe_wgs<2>'s exit wait covers only this grid)\n"
          "        wgtf_exit_ticket = 0;  // every CTA has taken its ticket: ready for the next replay\n"
          "      }\n"
          "    }\n    return;\n  }\n  asm volatile(\"setmaxnreg.inc.sync.aligned.u32 232;")
    c0 = "    const int u = item / NRT, rt = item % NRT;\n    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];\n    const int nq = (len + 31) >> 5;\n"
    c1 = "    else wg_titem<MODE, 1, ST, FASTS, EPI, NH, 32, D8>("
    assert k.count(c0) == 1 and k.count(c1) == 1
    i0 = k.index(c0)
    i1 = k.index("\n", k.index(c1, i0)) + 1
    call = "(e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, rw, cw, 1 + (cw >> 2), dc);\n"
    k = k[:i0] + (
        "    const int u = ub + item / NRT, rt = item % NRT;  // tailb: a fold unit, 129..152 tokens\n"
        "    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];\n"
        "    float* rw = red + (cw >> 2) * 640;  // tailb: the warpgroup's reduce area [4 warps][160 tokens]\n"
        "    int* dc = done ? done + u : nullptr;\n"
        "    if constexpr (NWF == 152 || (MODE == 2 && NWF == 1)) wg_titem<MODE, 5, ST, FASTS, EPI, NH, 152, D8>" + call +  # FOLDX: by length at gate/up only (its 3-instance down spilled 8 B, E2B cc2)
        "    else if (len > 144) wg_titem<MODE, 5, ST, FASTS, EPI, NH, 152, D8>" + call +
        "    else if (len > 136 || (MODE == 2 && NWF == 2)) wg_titem<MODE, 5, ST, FASTS, EPI, NH, 144, D8>" + call +
        "    else if constexpr (!(MODE == 2 && NWF == 2)) wg_titem<MODE, 5, ST, FASTS, EPI, NH, 136, D8>" + call) + k[i1:]
    return head + k


_TAILB_SRC = _tailb_src(M__SRC_WG)


def M__wgtf_name(mode, nwf):
    name = _PRC_BASE_WG_NAME(mode, M_WG_ST, 0)  # the parent's moe_wgt<...> template arguments
    assert name.startswith("moe_wgt<") and name.endswith(">"), name
    return "moe_wgtf<" + name[len("moe_wgt<"):-1] + f", {nwf}>"


def M__wgtf_smem():
    return M__wg_smem(M_WG_ST) + M_WG_ST * (160 * 128 - 16384) + 8 * 32 * 4  # x stage 128 -> 160 rows, reduce area [8][128] -> [8][160]


_tailb_kernel_parent = M__kernel
def M__kernel(name, smem=0):
    if not name.startswith("moe_wgtf<"):
        return _tailb_kernel_parent(name, smem)
    k = M__KERNELS.get(name)
    if k is None:
        k = torch.cuda._compile_kernel(M__SRC + M_WG_DEFS + f"#define M_PREP_PAIRS {M_PREP_PAIRS}\n" + _TAILB_SRC,
                                       name, compute_capability="90a",
                                       nvcc_options=["--ptxas-options=--register-usage-level=10"])  # glm16 ar1: ptxas rul10 on moe_wgtf (SWEEP-PFMOE #4160's winning class; the fold kernel shipped unswept)
        if name in M_BND1_CV100:  # claude-pfclaim-h BND1 F0099 / F0088: CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100 %
            rc = torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func, 9, 100)
            assert rc == 0, f"cuFuncSetAttribute: {rc}"
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        M__KERNELS[name] = k
    return k


_tailb_prepare_parent = M_prepare
def M_prepare(weights):
    state = _tailb_prepare_parent(weights)
    for mode in (1, 2):
        for nwf in FOLD_ARMS:
            M__kernel(M__wgtf_name(mode, nwf), M__wgtf_smem())
    return state


# ---- claude-pfdense-h NVJD3 (mk_nvjd3.py; fresh-prefill NVJD-M #1871 ported to this file's _mm): under capture, the 4-byte cuBLASLt
# memset that sits between a GEMM's producer and its nvjet follows the previous call on the same workspace instead ----
NVJD_ON = True  # read at capture time: False = the parent's graph
_NVJD = {"rt": None, "cap": None, "last": {}, "rewired": 0, "skipped": {}}


class _NvjdEdge(ctypes.Structure):  # cudaGraphEdgeData
    _fields_ = [("from_port", ctypes.c_ubyte), ("to_port", ctypes.c_ubyte), ("type", ctypes.c_ubyte),
                ("reserved", ctypes.c_ubyte * 5)]


class _NvjdMemset(ctypes.Structure):  # cudaMemsetParams
    _fields_ = [("dst", ctypes.c_void_p), ("pitch", ctypes.c_size_t), ("value", ctypes.c_uint), ("elementSize", ctypes.c_uint),
                ("width", ctypes.c_size_t), ("height", ctypes.c_size_t)]


def _nvjd_rt():
    """the CUDA >= 13 runtime torch uses (a 12.x one is also mapped on our boxes and returns errors for 13.x graphs)"""
    if _NVJD["rt"] is None:
        _NVJD["rt"] = False
        for p in dict.fromkeys(line.split()[-1] for line in open("/proc/self/maps") if "libcudart.so" in line):
            lib, v = ctypes.CDLL(p), ctypes.c_int(0)
            if lib.cudaRuntimeGetVersion(ctypes.byref(v)) == 0 and v.value >= 13000:
                _NVJD["rt"] = lib
                break
    return _NVJD["rt"] or None


def _nvjd_capture(rt, stream):
    """(capture id, graph, dependency nodes) of a capturing stream, else None"""
    st, cid, g = ctypes.c_int(0), ctypes.c_ulonglong(0), ctypes.c_void_p()
    deps, eds, n = ctypes.POINTER(ctypes.c_void_p)(), ctypes.POINTER(_NvjdEdge)(), ctypes.c_size_t(0)
    if rt.cudaStreamGetCaptureInfo(stream, ctypes.byref(st), ctypes.byref(cid), ctypes.byref(g), ctypes.byref(deps),
                                   ctypes.byref(eds), ctypes.byref(n)) != 0 or st.value != 1:
        return None
    return cid.value, g, [deps[i] for i in range(n.value)]


def _nvjd_deps(rt, node):
    n = ctypes.c_size_t(0)
    if rt.cudaGraphNodeGetDependencies(ctypes.c_void_p(node), None, None, ctypes.byref(n)) != 0:
        return None
    arr, eds = (ctypes.c_void_p * n.value)(), (_NvjdEdge * n.value)()
    if n.value and rt.cudaGraphNodeGetDependencies(ctypes.c_void_p(node), arr, eds, ctypes.byref(n)) != 0:
        return None
    return list(arr[:n.value]), eds


def _nvjd_type(rt, node):
    t = ctypes.c_int(-1)
    return t.value if rt.cudaGraphNodeGetType(ctypes.c_void_p(node), ctypes.byref(t)) == 0 else -1


def _nvjd_skip(rt, why):
    _NVJD["skipped"][why] = _NVJD["skipped"].get(why, 0) + 1
    rt.cudaGetLastError()  # never leave a runtime error for torch's next launch check
    return None


def _nvjd_rewire(rt, pre, stream, ws):
    cid, g, before = pre
    if _NVJD["cap"] != cid:
        _NVJD["cap"], _NVJD["last"] = cid, {}
    key = id(ws)
    prev = _NVJD["last"].get(key, 0)  # 0: this plan's first call in this capture; None: an earlier call's GEMM is unknown
    _NVJD["last"][key] = None  # until this call's GEMM node is known, a later call of this plan stays in the chain
    post = _nvjd_capture(rt, stream)
    if post is None or post[0] != cid or len(post[2]) != 1:
        return _nvjd_skip(rt, "tail")
    nv = post[2][0]
    if _nvjd_type(rt, nv) != 0:  # cudaGraphNodeTypeKernel
        return _nvjd_skip(rt, "tail not a kernel")
    _NVJD["last"][key] = nv  # rewired or not, the plan's next memset in this graph must follow this GEMM
    if prev is None:
        return _nvjd_skip(rt, "earlier call unknown")
    d = _nvjd_deps(rt, nv)
    if d is None or len(d[0]) != 1 or _nvjd_type(rt, d[0][0]) != 2:  # cudaGraphNodeTypeMemset
        return _nvjd_skip(rt, "no memset -> nvjet")
    ms = d[0][0]
    dm = _nvjd_deps(rt, ms)
    if dm is None or sorted(dm[0]) != sorted(before) or not before:
        return _nvjd_skip(rt, "memset deps")
    p = _NvjdMemset()
    if rt.cudaGraphMemsetNodeGetParams(ctypes.c_void_p(ms), ctypes.byref(p)) != 0:
        return _nvjd_skip(rt, "memset params")
    nbytes, lo = p.elementSize * p.width * max(1, p.height), ws.data_ptr()
    if not (p.dst and lo <= p.dst and p.dst + nbytes <= lo + ws.numel() and p.height <= 1):
        return _nvjd_skip(rt, "memset outside ws")
    k, ptr = len(dm[0]), ctypes.c_void_p
    fr = (ptr * k)(*dm[0])
    if rt.cudaGraphAddDependencies(g, fr, (ptr * k)(*([nv] * k)), None, ctypes.c_size_t(k)) != 0:
        return _nvjd_skip(rt, "add deps -> nvjet")
    if prev and rt.cudaGraphAddDependencies(g, (ptr * 1)(prev), (ptr * 1)(ms), None, ctypes.c_size_t(1)) != 0:
        return _nvjd_skip(rt, "add prev -> memset")
    if rt.cudaGraphRemoveDependencies(g, fr, (ptr * k)(*([ms] * k)), dm[1], ctypes.c_size_t(k)) != 0:
        return _nvjd_skip(rt, "remove deps -> memset")
    _NVJD["rewired"] += 1
    return None



_nvjd_parent_mm = _mm


def _mm(st, x, name, side=False):
    rt = _nvjd_rt() if NVJD_ON and torch.cuda.is_current_stream_capturing() else None
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    pre = _nvjd_capture(rt, stream) if rt else None
    out = _nvjd_parent_mm(st, x, name, side)
    if pre is not None:
        _nvjd_rewire(rt, pre, stream, st["lt_ws_side"] if side else st["lt_ws"])
    return out


# ---- claude-pfdense-h RLITE (mk_rlite.py): moe_route_lite = keell's moe_route_kernel math (same expressions, NVRTC --use_fast_math as
# his module builds) writing ids / topw only; launched with PDL like okc_launch ----
RLITE_ON = True  # read per call: False = keell's moe_route
_RLITE_SRC = r"""
#define ROUTE_WARPS 16
extern "C" __global__ void __launch_bounds__(ROUTE_WARPS * 32) moe_route_lite(const float* __restrict__ logits,
    const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wout, int T) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int t = blockIdx.x * ROUTE_WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  const float* lg = logits + (unsigned long long)t * 512;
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
    for (int j = 1; j < 8; ++j) {
      if (bv[j] > bvv) { bvv = bv[j]; be = lane + 32 * j; }
    }
    {
      const unsigned u = __float_as_uint(bvv);
      const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
      const unsigned mk = __reduce_max_sync(0xffffffffu, key);
      be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (unsigned)be : 0xffffffffu);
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
      if (lane + 32 * j == be) bv[j] = __int_as_float(0xff800000);  // -INFINITY (NVRTC has no math.h)
    }
  }
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) sum += sel_s[k];
  int e_mine = sel_e[0];
  float sk = sel_s[0];
#pragma unroll
  for (int k = 1; k < 8; ++k) {
    if (lane == k) { e_mine = sel_e[k]; sk = sel_s[k]; }
  }
  if (lane < 8) {
    ids[t * 8 + lane] = e_mine;
    wout[t * 8 + lane] = sk / (sum + 1e-15f);
  }
}
"""
_RLITE_K = {}


def _route_lite(logits, bias, ids, topw, T):
    k = _RLITE_K.get("k")
    if k is None:
        k = _RLITE_K["k"] = torch.cuda._compile_kernel(_RLITE_SRC, "moe_route_lite", compute_capability="90a",
                                                         nvcc_options=["--use_fast_math"])
    keep = [ctypes.c_void_p(logits.data_ptr()), ctypes.c_void_p(bias.data_ptr()), ctypes.c_void_p(ids.data_ptr()),
            ctypes.c_void_p(topw.data_ptr()), ctypes.c_int(T)]
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    attr = M__LaunchAttr(id=6)  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, as keell's okc_launch sets it
    attr.value = (1).to_bytes(4, "little") + bytes(60)
    cfg = M__LaunchConfig((ctypes.c_uint * 3)((T + 15) // 16, 1, 1), (ctypes.c_uint * 3)(512, 1, 1), 0,
                          ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ctypes.pointer(attr), 1)
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg), k.func, params, None)
    assert rc == 0, f"cuLaunchKernelEx(moe_route_lite) failed: {rc}"


_rlite_prepare_parent = prepare


def prepare(weights):
    st = _rlite_prepare_parent(weights)
    t = torch.zeros((16, 512), dtype=torch.float32, device="cuda")  # compiles moe_route_lite here, never under capture
    _route_lite(t, st["router_bias"], torch.empty((16, 8), dtype=torch.int32, device="cuda"),
                torch.empty((16, 8), dtype=torch.float32, device="cuda"), 16)
    torch.cuda.synchronize()
    return st


# ---- claude-pfdense-h GSW (mk_gsw.py; full bitwise cuBLASLt sweep #5283 at T753 / T3012): per-call alternative plans, DRAM16-style ----
GSW_ON = True  # read per call: False = the row's picks
_GSW_CFG = {(753, "o"): [66, 32, 1, 0, 1, 15, 35, 0, 2], (753, "qkv"): [66, 165, 1, 0, 0, 12, 35, 0, 2],
            (3012, "o"): [66, 408, 1, 0, 0, 9, 35, 0, 3], (3012, "unpooler"): [66, 408, 1, 0, 1, 9, 35, 0, 3]}


def _gsw_plans(st):
    """(T, name) -> ("lt2", handle) for every _GSW_CFG plan whose output is bitwise the row's own pick on a random input."""
    out = {}
    lt = st.get("lt")
    if lt is None or st.get("lt_choice") is None:
        print("GSW no cuBLASLt: every call is the row", flush=True)
        return out
    gen = torch.Generator(device="cuda").manual_seed(17)
    for (T, name), cfg in _GSW_CFG.items():
        wn, f32 = LT_GEMMS[name]
        w = st[wn]
        x = (torch.randn((T, w.shape[1]), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
        base = _mm(st, x, name)
        h = lt.lt2_add(T, w.shape[0], w.shape[1], f32, 0, cfg, st["lt_ws"].numel())
        ok = h >= 0
        if ok:
            o = torch.empty_like(base)
            lt.lt2_run(h, x, w, w, o, st["lt_ws"])
            torch.cuda.synchronize()
            ok = bool(torch.equal(o, base))
        print(f"GSW T={T} {name} cfg {cfg}: {'kept (bitwise == the row pick)' if ok else 'REJECTED'}", flush=True)
        if ok:
            out[(T, name)] = ("lt2", h)
        del x, base
    torch.cuda.empty_cache()
    return out


_gsw_prepare_parent = prepare


def prepare(weights):
    global GSW_ON
    st = _gsw_prepare_parent(weights)
    on, GSW_ON = GSW_ON, False  # the bitwise reference is the row's own pick
    try:
        st["gsw"] = _gsw_plans(st)
    finally:
        GSW_ON = on
    return st


_gsw_parent_mm = _mm


def _mm(st, x, name, side=False):
    alt = st.get("gsw", {}).get((x.shape[0], name)) if GSW_ON and not side else None
    if alt is None:
        return _gsw_parent_mm(st, x, name, side)
    ch, key = st["lt_choice"], (x.shape[0], name)
    prev = ch.get(key)
    ch[key] = alt
    try:
        return _gsw_parent_mm(st, x, name, side)
    finally:
        if prev is None:
            del ch[key]
        else:
            ch[key] = prev


# ---- claude-pfepi-h PW (okc/muse_prefill_layer/claude_tailb/mk_pw.py): publisher-warp gate/up epilogue. moe_wgt_prc2 / moe_wgt_bundle
# mode 1 consumers hand their BF16 gate / up to warps 1-3 through 64 KB of shared memory and go straight to the next item; warps 1-3
# do EPI 20's math, the stores and the done publish. Patched here, after every import-time derivation (fold / PRC / wgs keep the base). ----
PW_ON = 513  # claude-pfepi-h PW, read per call: 0 = the base's EPI 20 kernels, 1 = gate/up epilogue on warps 1-3, N > 1 = + nanosleep N ns per chunk
PW_DN = 0  # claude-pfepi-h PWD, read per call: the same for the down kernel (moe_wgt_prc2 mode 2: Y stores + sumsq on warps 1-3)
PW_BUNDLE = 512  # 1 = moe_wgt_bundle (T >= 8192) too; its N128 K loop grows by 4 instructions (E2B claude_pfepi_cc1), so 0 = the base's bundle kernel

_PW_EPI_FN = r"""
// claude-pfepi-h PW: warps 1-3 finish each gate/up item from the consumers' hand-over hb ([token][gate 128 | up 128] bf16, 16-B chunk
// j of token t at slot j ^ (t & 7)): inter = bf16(silu(gate) x up) (EPI 20's math), 16-B row stores, then the unit's done publish
// (+8 per item = the 8 consumer warps' 1 each). mbarriers at hb + 65536: full (8 consumer warps), empty (these 3 warps).
template <int EPI, int NRT, int PW>
__device__ __forceinline__ void wg_pwepi(const int* __restrict__ units, const int total, u16* __restrict__ inter,
                                         int* __restrict__ done, const u32 hb) {
  constexpr bool TANH = EPI == 12 || EPI >= 14, LAST = PW > 1 && (PW & 1);  // PW odd > 1: the CTA's last item over all 11 warps
  constexpr int SLP = PW > 15 ? (PW & ~1) : 0;  // nanosleep per chunk
  const int et = threadIdx.x - 32, lane = threadIdx.x & 31;  // warps 1-3: 96 threads
  const u32 hbar = hb + 65536;
  int k = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x, ++k) {
    const int u = item / NRT, rt = item % NRT;
    const int start = units[3 * u + 1], len = units[3 * u + 2];
    mbar_wait(hbar, k & 1);
    const bool lastk = LAST && item + gridDim.x >= total;  // the consumers join (threads 96..351 of the 352)
    for (int ch = et; ch < 16 * len; ch += lastk ? 352 : 96) {  // token t = ch / 16, features 8 j .. 8 j + 7 of the item's 128
      const int t = ch >> 4, j = ch & 15;
      const u32 a = hb + t * 512 + ((j ^ (t & 7)) << 4);
      uint4 G, U, H;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(G.x), "=r"(G.y), "=r"(G.z), "=r"(G.w) : "r"(a) : "memory");
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(U.x), "=r"(U.y), "=r"(U.z), "=r"(U.w) : "r"(a + 256) : "memory");
      H.x = bf2pack(wg_act<TANH>(bflo(G.x)) * bflo(U.x), wg_act<TANH>(bfhi(G.x)) * bfhi(U.x));
      H.y = bf2pack(wg_act<TANH>(bflo(G.y)) * bflo(U.y), wg_act<TANH>(bfhi(G.y)) * bfhi(U.y));
      H.z = bf2pack(wg_act<TANH>(bflo(G.z)) * bflo(U.z), wg_act<TANH>(bfhi(G.z)) * bfhi(U.z));
      H.w = bf2pack(wg_act<TANH>(bflo(G.w)) * bflo(U.w), wg_act<TANH>(bfhi(G.w)) * bfhi(U.w));
      *(uint4*)(inter + (size_t)(start + t) * M_KD + 128 * rt + 8 * j) = H;
      if constexpr (SLP > 0) {  // spread over the next item's K loop (the CTA's last item runs flat out: its exit waits for it)
        if (item + gridDim.x < total) __nanosleep(SLP);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(hbar + 8);  // this warp's reads of item k are done
    if (lastk) bar(4, 352);  // with the consumers' chunks
    else bar(3, 96);  // every epilogue thread's stores precede the release below (cumulative)
    if (done && et == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 8;" ::"l"(done + u) : "memory");
  }
}
// claude-pfepi-h PW odd > 1: the consumers' chunks (threads 96..351 of 352) of the CTA's last gate/up item, after its hand-over
template <int EPI>
__device__ __forceinline__ void wg_pwlast(const int start, const int len, const int rt, u16* __restrict__ inter, const u32 hb) {
  constexpr bool TANH = EPI == 12 || EPI >= 14;
  for (int ch = threadIdx.x - 32; ch < 16 * len; ch += 352) {
    const int t = ch >> 4, j = ch & 15;
    const u32 a = hb + t * 512 + ((j ^ (t & 7)) << 4);
    uint4 G, U, H;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(G.x), "=r"(G.y), "=r"(G.z), "=r"(G.w) : "r"(a) : "memory");
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(U.x), "=r"(U.y), "=r"(U.z), "=r"(U.w) : "r"(a + 256) : "memory");
    H.x = bf2pack(wg_act<TANH>(bflo(G.x)) * bflo(U.x), wg_act<TANH>(bfhi(G.x)) * bfhi(U.x));
    H.y = bf2pack(wg_act<TANH>(bflo(G.y)) * bflo(U.y), wg_act<TANH>(bfhi(G.y)) * bfhi(U.y));
    H.z = bf2pack(wg_act<TANH>(bflo(G.z)) * bflo(U.z), wg_act<TANH>(bfhi(G.z)) * bfhi(U.z));
    H.w = bf2pack(wg_act<TANH>(bflo(G.w)) * bflo(U.w), wg_act<TANH>(bfhi(G.w)) * bfhi(U.w));
    *(uint4*)(inter + (size_t)(start + t) * M_KD + 128 * rt + 8 * j) = H;
  }
}
// claude-pfepi-h PWD: warps 1-3 finish each down item from the hand-over ([token][256 rows] bf16 y, 16-B chunk j of token t at slot
// j ^ (t & 7)): one token per warp-iteration, lane j = rows 256 rt + 8 j .. + 7: the 16-B Y store, then sumsq[pos] += the token's
// sum over the item's 256 rows of (y (1 + w))^2 (warp butterfly, one atomic per token per item).
template <int NRT, int PW>
__device__ __forceinline__ void wg_pwepi_dn(const int* __restrict__ units, const int total, u16* __restrict__ Y,
                                            float* __restrict__ sumsq, const u16* __restrict__ nw1, const u32 hb) {
  const int w3 = (threadIdx.x >> 5) - 1, lane = threadIdx.x & 31;
  const u32 hbar = hb + 65536;
  int k = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x, ++k) {
    const int u = item / NRT, rt = item % NRT;
    const int start = units[3 * u + 1], len = units[3 * u + 2];
    uint4 W;  // BF16(1 + w) of rows 256 rt + 8 lane .. + 7
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(W.x), "=r"(W.y), "=r"(W.z), "=r"(W.w) : "l"(nw1 + 256 * rt + 8 * lane));
    mbar_wait(hbar, k & 1);
    for (int t = w3; t < len; t += 3) {
      uint4 V;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(V.x), "=r"(V.y), "=r"(V.z), "=r"(V.w)
                   : "r"(hb + t * 512 + ((lane ^ (t & 7)) << 4)) : "memory");
      *(uint4*)(Y + (size_t)(start + t) * M_KD + 256 * rt + 8 * lane) = V;
      float z = bflo(V.x) * bflo(W.x), s = z * z;
      z = bfhi(V.x) * bfhi(W.x); s += z * z;
      z = bflo(V.y) * bflo(W.y); s += z * z;
      z = bfhi(V.y) * bfhi(W.y); s += z * z;
      z = bflo(V.z) * bflo(W.z); s += z * z;
      z = bfhi(V.z) * bfhi(W.z); s += z * z;
      z = bflo(V.w) * bflo(W.w); s += z * z;
      z = bfhi(V.w) * bfhi(W.w); s += z * z;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) atomicAdd(sumsq + start + t, s);
      if constexpr (PW > 1) {
        if (item + gridDim.x < total) __nanosleep(PW);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(hbar + 8);  // this warp's reads of item k are done
  }
}
"""

_PW_CONSUMER = r"""  if constexpr (MODE == 1 && PW) {  // claude-pfepi-h PW: hand the BF16 gate / up to warps 1-3, then on to the next item
    static_assert(EPI == 20, "PW keeps EPI 20's feature order (W13P) and math");
    const u32 hb = sbase + ST * WG_SB + 16 * ST, hbar = hb + 65536;  // over the reduce + staging areas (gate/up uses neither)
    const int k = g0 / NSTEP;  // this CTA's item number
    if (k > 0) mbar_wait(hbar + 8, (k - 1) & 1);  // warps 1-3 have read item k - 1
    const int m = lane >> 3, x = lane & 7;  // stmatrix .trans: lanes 8 m .. 8 m + 7 address matrix m's rows = tokens 8 i + x
    const u32 ha = hb + x * 512 + (((((m >> 1) << 4) | (2 * lw + (m & 1))) ^ x) << 4);  // m 0 / 1 gate rows f0 / f1, 2 / 3 up
#pragma unroll
    for (int i = 0; i < 4 * Q; ++i) {
      const u32 ga = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), gb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);
      const u32 ua = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), ub = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(ha + i * 4096), "r"(ga), "r"(gb), "r"(ua), "r"(ub) : "memory");
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(hbar);
  } else if constexpr (MODE == 2 && PW) {  // claude-pfepi-h PWD: hand the BF16 y to warps 1-3, then on to the next item
    static_assert(EPI == 20, "PWD keeps EPI 20's down rows");
    const u32 hb = sbase + ST * WG_SB + 16 * ST, hbar = hb + 65536;
    const int k = g0 / NSTEP;
    if (k > 0) mbar_wait(hbar + 8, (k - 1) & 1);  // warps 1-3 have read item k - 1
    const int m = lane >> 3, x = lane & 7;  // matrix m = rows 32 lw + 8 m .. + 7 (ya / yb / yc / yd), its row x = token 8 i + x
    const u32 ha = hb + x * 512 + (((4 * lw + m) ^ x) << 4);
#pragma unroll
    for (int i = 0; i < 4 * Q; ++i) {
      const u32 ya = bf2pack(acc[0][4 * i] * gs, acc[0][4 * i + 1] * gs), yb = bf2pack(acc[0][4 * i + 2] * gs, acc[0][4 * i + 3] * gs);
      const u32 yc = bf2pack(acc[1][4 * i] * gs, acc[1][4 * i + 1] * gs), yd = bf2pack(acc[1][4 * i + 2] * gs, acc[1][4 * i + 3] * gs);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(ha + i * 4096), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(hbar);
  } else if (MODE == 1 && STG1) {"""


_PW_TAIL = r"""  if constexpr (MODE == 1 && PW > 1 && (PW & 1)) {  // claude-pfepi-h: join warps 1-3 on the CTA's last gate/up item
    if (blockIdx.x < total) {
      const int il = blockIdx.x + (total - 1 - blockIdx.x) / gridDim.x * gridDim.x, ul = il / NRT;
      const u32 hb = sbase + ST * WG_SB + 16 * ST;
      mbar_wait(hb + 65536, ((il - blockIdx.x) / gridDim.x) & 1);  // all 8 consumer warps' hand-over of it is in
      wg_pwlast<EPI>(units[3 * ul + 1], units[3 * ul + 2], il % NRT, inter, hb);
      bar(4, 352);  // with warps 1-3: their publish follows every store
    }
  }
"""


def _pw_patch(src, item_fn, kern):
    def fn_span(t, head):  # [start, end) of the template + function whose declaration line holds head
        i = t.index(head)
        a = t.rindex("template <", 0, i)
        return a, t.index("\n}\n", i) + 3

    def r(t, old, new, n=1):
        assert t.count(old) == n, ("PW anchor", old[:80], t.count(old), n)
        return t.replace(old, new)

    a, b = fn_span(src, f"__device__ __forceinline__ void {item_fn}(")
    f = src[a:b]
    f = r(f, "bool D8 = false>  // moescale N48: NW = wgmma N\n", "bool D8 = false, int PW = 0>  // moescale N48: NW = wgmma N\n")
    f = r(f, "  const float gs = gsr * 128.0f;\n  if (MODE == 1 && STG1) {", "  const float gs = gsr * 128.0f;\n" + _PW_CONSUMER)
    src = src[:a] + f + src[b:]
    a, b = fn_span(src, f"__global__ void __launch_bounds__(384, 1) {kern}(")
    k = src[a:b]
    k = r(k, "bool D8 = false>  // moescale N48; box3 DEC8\n", "bool D8 = false, int PW = 0>  // moescale N48; box3 DEC8\n")
    k = r(k, "mbar_init(bars + 8 * (ST + b), 8); }\n",
          "mbar_init(bars + 8 * (ST + b), 8); }\n"
          "    if constexpr (PW) { mbar_init(sbase + ST * WG_SB + 16 * ST + 65536, 8); mbar_init(sbase + ST * WG_SB + 16 * ST + 65536 + 8, 3); }\n")
    k = r(k, "    return;\n  }\n  asm volatile(\"setmaxnreg.inc.sync.aligned.u32 232;",
          "    if constexpr (PW) {  // claude-pfepi-h PW / PWD: warps 1-3 finish the items\n"
          "      if (warp > 0) {\n"
          "        if constexpr (MODE == 1) wg_pwepi<EPI, NRT, PW>(units, total, inter, done, sbase + ST * WG_SB + 16 * ST);\n"
          "        else wg_pwepi_dn<NRT, PW>(units, total, Y, sumsq, nw1, sbase + ST * WG_SB + 16 * ST);\n      }\n    }\n"
          "    return;\n  }\n  asm volatile(\"setmaxnreg.inc.sync.aligned.u32 232;")
    k = r(k, f"{item_fn}<MODE, 4, ST, FASTS, EPI, NH, 128, D8>(", f"{item_fn}<MODE, 4, ST, FASTS, EPI, NH, 128, D8, PW>(")
    k = r(k, f"{item_fn}<MODE, 3, ST, FASTS, EPI, NH, 96, D8>(", f"{item_fn}<MODE, 3, ST, FASTS, EPI, NH, 96, D8, PW>(")
    k = r(k, f"{item_fn}<MODE, 2, ST, FASTS, EPI, NH, 64, D8>(", f"{item_fn}<MODE, 2, ST, FASTS, EPI, NH, 64, D8, PW>(", 2)
    k = r(k, f"{item_fn}<MODE, 2, ST, FASTS, EPI, NH, 48, D8>(", f"{item_fn}<MODE, 2, ST, FASTS, EPI, NH, 48, D8, PW>(")
    k = r(k, f"{item_fn}<MODE, 1, ST, FASTS, EPI, NH, 32, D8>(", f"{item_fn}<MODE, 1, ST, FASTS, EPI, NH, 32, D8, PW>(")
    k = r(k, "#endif\n  }\n}\n", "#endif\n  }\n" + _PW_TAIL + "}\n")
    return src[:a] + _PW_EPI_FN + k + src[b:]


M__SRC_WG = _pw_patch(M__SRC_WG, "wg_titem", "moe_wgt_prc2")
_BUNDLE_WG_SOURCE = _pw_patch(_BUNDLE_WG_SOURCE, "wg_titem_drain", "moe_wgt_bundle")


def M__pw_smem() -> int:  # align slack, ring, mbarriers, the 64 KB hand-over and its 2 mbarriers (<= 232,448 B)
    return 1024 + M_WG_ST * (16384 + 8 * 1152) + 16 * M_WG_ST + 65536 + 16


def _pw_name(name: str) -> bool:
    return name.startswith(("moe_wgt_prc2<", "moe_wgt_bundle<")) and name.count(",") == 7


_PW_BASE_WG_NAME = M__wg_name
def M__wg_name(mode, st, n48=None):
    name = _PW_BASE_WG_NAME(mode, st, n48)
    v = PW_ON if mode == 1 else PW_DN
    if v and name.startswith("moe_wgt_prc2<"):
        assert name.endswith(">") and name.count(",") == 6, name
        name = name[:-1] + f", {v}>"
    return name


_PW_BASE_KERNEL = M__kernel
def M__kernel(name, smem=0):
    return _PW_BASE_KERNEL(name, M__pw_smem() if _pw_name(name) else smem)


_PW_BASE_LAUNCH = M__launch
def M__launch(name, grid, block, args, smem=0, pdl=False):
    if _pw_name(name) and name.startswith("moe_wgt_bundle<"):  # PW_BUNDLE 0: base bundle, 1: PW_ON's value, > 1: its own value
        b = PW_BUNDLE if PW_BUNDLE > 1 else int(name[name.rindex(",") + 1:-1]) if PW_BUNDLE else 0
        name = name[:name.rindex(",")] + (f", {b}>" if b else ">")
    return _PW_BASE_LAUNCH(name, grid, block, args, M__pw_smem() if _pw_name(name) else smem, pdl)


assert M__pw_smem() <= 232448 and M_EPI == 20


# ---- claude-pfdense2-h GSP753 (mk_gsp.py)
GSP_MODE = 2  # read per call: 0 = the row's pick; else a GSP_CFGS key
GSP_T = 753
GSP_CFGS = {1: [66, 32, 1, 0, 1, 5, 35, 0, 2], 2: [66, 32, 1, 0, 1, 5, 35, 0, 3], 3: [66, 32, 1, 0, 0, 5, 35, 0, 2]}  # GS753 #5436 top 3 (hot-input)


def _gsp_plans(st):
    """("lt2", handle) per GSP_CFGS key, each at the pooler's reserved SM count and bitwise == the row's pick on a random input"""
    key = (GSP_T, "pooler")
    if not st.get("lt_choice") or st["lt_choice"].get(key) is None or POOL_SM_RESERVE.get(GSP_T, 0) <= 0:
        print("GSP753 off: no T753 pooler pick", flush=True)
        return {}
    lt, w = st["lt"], st["pooler"]
    g = torch.Generator(device="cuda").manual_seed(11)
    x = (torch.randn((GSP_T, w.shape[1]), generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    ref = _mm(st, x, "pooler")
    out = {}
    lt.lt2_set_sm(st["nsm"] - POOL_SM_RESERVE[GSP_T])
    try:
        for m, cfg in GSP_CFGS.items():
            h = lt.lt2_add(GSP_T, w.shape[0], w.shape[1], False, 0, cfg, st["lt_ws"].numel())
            if h < 0:
                print(f"GSP753 mode {m} cfg {cfg}: not offered", flush=True)
                continue
            o = torch.empty_like(ref)
            lt.lt2_run(h, x, w, w, o, st["lt_ws"])
            torch.cuda.synchronize()
            ok = bool(torch.equal(o, ref))
            print(f"GSP753 mode {m} cfg {cfg}: bitwise {ok}", flush=True)
            if ok:
                out[m] = ("lt2", h)
    finally:
        lt.lt2_set_sm(0)
    return out


_gsp_parent_mm = _mm


def _mm(st, x, name, side=False):
    alt = st.get("gsp", {}).get(GSP_MODE) if GSP_MODE and name == "pooler" and x.shape[0] == GSP_T and not side else None
    if alt is None:
        return _gsp_parent_mm(st, x, name, side)
    ch, key = st["lt_choice"], (GSP_T, "pooler")
    prev = ch.get(key)
    ch[key] = alt
    try:
        return _gsp_parent_mm(st, x, name, side)
    finally:
        ch[key] = prev


_gsp_prepare_parent = prepare


def prepare(weights):
    global GSP_MODE
    st = _gsp_prepare_parent(weights)
    on, GSP_MODE = GSP_MODE, 0  # the bitwise reference is the row's own pick
    try:
        st["gsp"] = _gsp_plans(st)
    finally:
        GSP_MODE = on
    return st


# ---- claude-pfdense2-h GPIN (mk_gpin.py)
GPIN_IDX = 0  # read per call: -1 = the row's picks, else the index of each cell's config
GPIN_CELLS = {(3012, 'router'): [([66, 33, 1, 0, 0, 7, 35, 0, 2], 0)]}  # (T, gemm) -> [(cuBLASLt cfg, SM target or 0), ...], from the GS sweeps


def _gpin_plans(st):
    out = {}
    if not st.get("lt_choice"):
        return out
    lt = st["lt"]
    for (T, name), lst in GPIN_CELLS.items():
      for i, (cfg, sm) in enumerate(lst):
        wn, f32 = LT_GEMMS[name]
        w = st[wn]
        g = torch.Generator(device="cuda").manual_seed(13)
        x = (torch.randn((T, w.shape[1]), generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        ref = _mm(st, x, name)
        lt.lt2_set_sm(sm)
        try:
            h = lt.lt2_add(T, w.shape[0], w.shape[1], f32, 0, list(cfg), st["lt_ws"].numel())
        finally:
            lt.lt2_set_sm(0)
        if h < 0:
            print(f"GPIN T={T} {name} cfg {cfg} sm {sm}: not offered", flush=True)
            continue
        o = torch.empty_like(ref)
        lt.lt2_run(h, x, w, w, o, st["lt_ws"])
        torch.cuda.synchronize()
        d = float((o.float() - ref.float()).abs().max() / ref.float().abs().max())
        ok = d <= 1e-4 if f32 else bool(torch.equal(o, ref))
        print(f"GPIN T={T} {name} cfg {cfg} sm {sm}: rel max diff {d:.2e} -> {'kept' if ok else 'dropped'}", flush=True)
        if ok:
            out[(T, name, i)] = ("lt2", h)
        del x, ref, o
    return out


_gpin_parent_mm = _mm


def _mm(st, x, name, side=False):
    alt = st.get("gpin", {}).get((x.shape[0], name, GPIN_IDX)) if GPIN_IDX >= 0 else None
    if alt is None:
        return _gpin_parent_mm(st, x, name, side)
    ch, key = st["lt_choice"], (x.shape[0], name)
    prev = ch.get(key)
    ch[key] = alt
    try:
        return _gpin_parent_mm(st, x, name, side)
    finally:
        if prev is None:
            del ch[key]
        else:
            ch[key] = prev


_gpin_prepare_parent = prepare


def prepare(weights):
    global GPIN_IDX
    st = _gpin_prepare_parent(weights)
    on, GPIN_IDX = GPIN_IDX, -1  # the reference is the row's own pick
    try:
        st["gpin"] = _gpin_plans(st)
    finally:
        GPIN_IDX = on
    return st


# ---- claude-pfdense2-h F0010 (mk_f0010.py, farm #13314): moe_final_c<2, 3, 6> at --maxrregcount=96, a schedule pick, no arithmetic change
_f10_parent_kernel = M__kernel


def M__kernel(name: str, smem: int = 0):
    if name != "moe_final_c<2, 3, 6>":
        return _f10_parent_kernel(name, smem)
    k = M__KERNELS.get(name)
    if k is None:
        k = M__KERNELS[name] = torch.cuda._compile_kernel(M__SRC, name, nvcc_options=["--maxrregcount=96", "--ptxas-options=--register-usage-level=0",
                                                                                     "--ptxas-options=-dlcm=cs"])  # claude-pfclaim-h BND1 F0012 + F0004
    return k


# ---- claude-pfdense2-h Q16 (mk_gpin.py)
Q16_IDX = 0  # read per call: -1 = the row's picks, else the index of each cell's config
Q16_CELLS = {(16384, 'qkv'): [([66, 500, 1, 0, 0, 15, 35, 0, 5], 0)]}  # (T, gemm) -> [(cuBLASLt cfg, SM target or 0), ...], from the GS sweeps


def _q16_plans(st):
    out = {}
    if not st.get("lt_choice"):
        return out
    lt = st["lt"]
    for (T, name), lst in Q16_CELLS.items():
      for i, (cfg, sm) in enumerate(lst):
        wn, f32 = LT_GEMMS[name]
        w = st[wn]
        g = torch.Generator(device="cuda").manual_seed(13)
        x = (torch.randn((T, w.shape[1]), generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        ref = _mm(st, x, name)
        lt.lt2_set_sm(sm)
        try:
            h = lt.lt2_add(T, w.shape[0], w.shape[1], f32, 0, list(cfg), st["lt_ws"].numel())
        finally:
            lt.lt2_set_sm(0)
        if h < 0:
            print(f"Q16 T={T} {name} cfg {cfg} sm {sm}: not offered", flush=True)
            continue
        o = torch.empty_like(ref)
        lt.lt2_run(h, x, w, w, o, st["lt_ws"])
        torch.cuda.synchronize()
        d = float((o.float() - ref.float()).abs().max() / ref.float().abs().max())
        ok = d <= 1e-4 if f32 else bool(torch.equal(o, ref))
        print(f"Q16 T={T} {name} cfg {cfg} sm {sm}: rel max diff {d:.2e} -> {'kept' if ok else 'dropped'}", flush=True)
        if ok:
            out[(T, name, i)] = ("lt2", h)
        del x, ref, o
    return out


_q16_parent_mm = _mm


def _mm(st, x, name, side=False):
    alt = st.get("q16", {}).get((x.shape[0], name, Q16_IDX)) if Q16_IDX >= 0 else None
    if alt is None:
        return _q16_parent_mm(st, x, name, side)
    ch, key = st["lt_choice"], (x.shape[0], name)
    prev = ch.get(key)
    ch[key] = alt
    try:
        return _q16_parent_mm(st, x, name, side)
    finally:
        if prev is None:
            del ch[key]
        else:
            ch[key] = prev


_q16_prepare_parent = prepare


def prepare(weights):
    global Q16_IDX
    st = _q16_prepare_parent(weights)
    on, Q16_IDX = Q16_IDX, -1  # the reference is the row's own pick
    try:
        st["q16"] = _q16_plans(st)
    finally:
        Q16_IDX = on
    return st


# ---- claude-openleads-h RRF2 (okc/muse_prefill_layer/claude_openleads/mk_rrf2.py on cqh1 d4d5e39a; reopen of RRF #11755): at T753 the
# router GEMM runs as RRF_S K-slice partials in one strided-batch cuBLASLt GEMM (lt3h_plan: heuristic on the batched layout, split-K 1,
# fastest exact pick timed in prepare), so no split-K reduce kernel runs on the main stream before the pooler; moe_route_lite_s sums the
# slices (hi and lo apart, in slice order) on the side stream. Only when moe_route_lite is the consumer (HYB_ON, RLITE_ON). ----
RRF_ON = 1  # read per call: 0 = the row's router path
RRF_S = 4  # read per call: K slices (a plan for each of RRF_SLICES is built in prepare)
RRF_T = 753
RRF_SLICES = (2, 4, 8)
_RLITE_S_SRC = _RLITE_SRC.replace("moe_route_lite(", "moe_route_lite_s(").replace(
    "    const float x = (lg[e] + lg[256 + e]) * 0.1767766952966369f;\n",
    "    float hs = lg[e], ls = lg[256 + e];\n"
    "#pragma unroll\n"
    "    for (int s = 1; s < RS; ++s) { hs += lg[(unsigned long long)s * T * 512 + e]; ls += lg[(unsigned long long)s * T * 512 + 256 + e]; }\n"
    "    const float x = (hs + ls) * 0.1767766952966369f;\n")
assert _RLITE_S_SRC.count("moe_route_lite_s(") == 1 and _RLITE_S_SRC.count("s < RS") == 1, "RRF2: moe_route_lite source anchors"
_RLITE_S_K = {}


def _route_lite_s(p, bias, ids, topw, T):
    """moe_route_lite over p [S, T, 512] K-slice partials (row-major, slice stride T * 512): the row's launch, one more sum per value."""
    S = p.shape[0]
    k = _RLITE_S_K.get(S)
    if k is None:
        k = _RLITE_S_K[S] = torch.cuda._compile_kernel(f"#define RS {S}\n" + _RLITE_S_SRC, "moe_route_lite_s", compute_capability="90a",
                                                         nvcc_options=["--use_fast_math"])
    keep = [ctypes.c_void_p(p.data_ptr()), ctypes.c_void_p(bias.data_ptr()), ctypes.c_void_p(ids.data_ptr()),
            ctypes.c_void_p(topw.data_ptr()), ctypes.c_int(T)]
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    attr = M__LaunchAttr(id=6)
    attr.value = (1).to_bytes(4, "little") + bytes(60)
    cfg = M__LaunchConfig((ctypes.c_uint * 3)((T + 15) // 16, 1, 1), (ctypes.c_uint * 3)(512, 1, 1), 0,
                          ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ctypes.pointer(attr), 1)
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg), k.func, params, None)
    assert rc == 0, f"cuLaunchKernelEx(moe_route_lite_s) failed: {rc}"


_rrf2_row_route_lite = _route_lite


def _route_lite(logits, bias, ids, topw, T):
    if logits.dim() == 3:
        return _route_lite_s(logits, bias, ids, topw, T)
    return _rrf2_row_route_lite(logits, bias, ids, topw, T)


_rrf2_row_mm = _mm


def _mm(st, x, name, side=False):
    """The row's _mm; with RRF_ON at T753 the router returns its [RRF_S, T, 512] K-slice partials for moe_route_lite_s."""
    if RRF_ON and name == "router" and x.shape[0] == RRF_T and HYB_ON and x.shape[0] >= HYB_MIN_T and RLITE_ON:
        pl = st.get("rrf2", {}).get(RRF_S)
        if pl is not None:
            w = st["router_hilo"]
            p = torch.empty((RRF_S, x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
            st["lt"].lt_run(pl[0], pl[1], x, w, p, st["lt_ws_side"] if side else st["lt_ws"])
            return p
    return _rrf2_row_mm(st, x, name, side)


def _rrf2_plans(st):
    """Per slice count: the fastest split-K-1 heuristic algo whose slice sum matches the row's router output (rel 1e-5), timed cold."""
    out = {}
    lt = st.get("lt")
    if lt is None or not (st.get("lt_choice") or {}).get((RRF_T, "router")):
        print(f"RRF2 no LT router plan at T={RRF_T}: off", flush=True)
        return out
    w = st["router_hilo"]
    n, k = w.shape
    gen = torch.Generator(device="cuda").manual_seed(RRF_T)
    x = (torch.randn((RRF_T, k), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    base = _rrf2_row_mm(st, x, "router")
    torch.cuda.synchronize()
    t_base = _time(lambda: _rrf2_row_mm(st, x, "router"), reps=20)
    print(f"RRF2 row router T={RRF_T}: {t_base:.2f} us alone (split-K GEMM + reduce kernel)", flush=True)
    for nb in RRF_SLICES:
        pid = lt.lt3h_plan(RRF_T, n, k, nb, st["lt_ws"].numel(), 32)
        na = lt.lt_nalgo(pid) if pid >= 0 else 0
        p = torch.empty((nb, RRF_T, n), dtype=torch.float32, device="cuda")
        best = None
        for a in range(na):
            try:
                lt.lt_run(pid, a, x, w, p, st["lt_ws"])
                torch.cuda.synchronize()
            except Exception as exc:  # noqa: BLE001
                print(f"RRF2 S={nb} algo {a}: run failed {repr(exc)[:120]}", flush=True)
                continue
            s = p.sum(0)
            err = float((s - base).abs().max() / base.abs().max().clamp_min(1e-6))
            if not (bool(torch.isfinite(s).all()) and err < 1e-5):
                continue
            t = _time(lambda: lt.lt_run(pid, a, x, w, p, st["lt_ws"]), reps=20)
            if best is None or t < best[0]:
                best = (t, a, err)
        if best is None:
            print(f"RRF2 S={nb}: {na} split-K-1 heuristic results, none exact: off", flush=True)
            continue
        info = list(lt.lt_info(pid, best[1]))
        print(f"RRF2 S={nb}: algo {best[1]} of {na} [tile {info[0]}, split {info[1]}, stages {info[2]}, cluster {info[3]}, ws {info[4]}, "
              f"id {info[5]}, red {info[6]}, swizzle {info[7]}, custom {info[8]}, inner {info[9]}] partials alone {best[0]:.2f} us "
              f"(row {t_base:.2f}), max rel diff {best[2]:.2e}", flush=True)
        out[nb] = (pid, best[1])
        ids0 = torch.empty((RRF_T, 8), dtype=torch.int32, device="cuda")
        tw0 = torch.empty((RRF_T, 8), dtype=torch.float32, device="cuda")
        ids1, tw1 = torch.empty_like(ids0), torch.empty_like(tw0)
        lt.lt_run(pid, best[1], x, w, p, st["lt_ws"])
        _rrf2_row_route_lite(base, st["router_bias"], ids0, tw0, RRF_T)
        _route_lite_s(p, st["router_bias"], ids1, tw1, RRF_T)  # compiles moe_route_lite_s<S> here, never under capture
        torch.cuda.synchronize()
        print(f"RRF2 S={nb}: top-8 ids equal {bool(torch.equal(ids0, ids1))} ({int((ids0 != ids1).sum())} differ), "
              f"weights max diff {float((tw0 - tw1).abs().max()):.2e}", flush=True)
    return out


_rrf2_prepare_prev = prepare


def prepare(weights):
    st = _rrf2_prepare_prev(weights)
    st["rrf2"] = _rrf2_plans(st)
    torch.cuda.synchronize()
    return st
