# okc: problem=muse_moe_w4a16
"""Routed MoE experts on NVFP4 weights for one H200: H = I = 4096, 256 experts, top 8, the config's local expert range.

For each token t and each route (e, w) of t with e local (local_start <= e < local_start + local_count):
    h = x[t] @ dequant(W13[e]).T;  gate, up = h[:I], h[I:];  y = (silu(gate) * up) @ dequant(W2[e]).T
    out[t] = sum over the local routes of w * rmsnorm(y * (1 + post_norm_w))
rmsnorm(v) = v / sqrt(mean(v^2) + POST_NORM_EPS); dequant(W) = E2M1 code * E4M3 scale (per 16) * fp32 global scale.

prepare() repacks the weights losslessly: E2M1 codes GF(2)-scrambled so a few bit ops and one bf16x2 multiply by the
scale give each MMA A register; block scales re-encoded as E5M3 fields (8-bit, 6-bit or 4-bit windows) that a shift
and an add turn into bf16 (code * scale exact in bf16). Synthetic blocks check the 8-bit-scale mma and wgmma layouts;
then every packed bank of experts [0, nbank) (expert_gemm codes with 8 / 6 / 4-bit scales, wgmma and K-pair codes, the
shipped pair blobs) must decode through the dump kernels torch.equal to nvfp4.dequantize. A synthetic or code-bank
failure: one state["fallbacks"] entry, Marlin for every shape; a 6-bit,
4-bit, 6-bit wgmma or K-pair failure: one entry, the options that need it cleared; a failure on the all-expert bank
repeats prepare with fast layouts for experts [0, BANK_EXPERTS) only. route_for() takes the EXACT_ROUTES / BAND_ROUTES
entry of bs, swaps in expert_gemm_kernel if a `needs` flag is off and clears each option whose flag is off; a local
range outside the bank or an empty call takes MARLIN_ROUTE.

Pipeline (file order: entry points, route table, one section per stage (launcher, then its CUDA source), the
Marlin path, prepare steps, weight packing and round-trip checks, the shared CUDA and the build; kernel headers:
warps, sync):
  1. bs 1-8: expert_gemm_small_kernel (expert_gemm_kernel when the 6-bit layout is off); bs 9-47: expert_gemm_kernel
     (BATCH32 instances at bs 32, nloc 32, grid 264). Two launches (w13 -> inter, w2 -> y), passes of <= 8 rows,
     cp.async weight ring, mma.sync m16n8k16.
  2. bs 48-512: route_gather_kernel (bs 128 / 256: route_fanout_kernel): route table rt (passes of <= 64 rows per
     expert, <= 104 on the 104-row cut routes) and x gathered in pass order.
  3. bs 48-512: expert_gemm_persistent_kernel / expert_gemm_persistent_wide_kernel: w13 then w2 in one persistent
     grid, weights and B rows staged in a shared-memory ring, wgmma; e's w2 items wait on e's w13 counter.
  4. bs <= 47: combine_cluster_kernel (bs 2-4: combine_token_kernel), else combine_split_kernel: post-expert
     RMSNorm and the weighted sum over each token's local routes.
  bs 513-max_call_bs() inside the bank (779 at 32 local experts, <= 1024): stages 2-4 as one call on the BIG_PAIRS
     instances; above it run_chunks(), balanced chunks of <= max_call_bs() tokens on their own routes into one output.
     MARLIN_ROUTE: SGLang's Marlin GEMMs, silu_and_mul and its Triton post-expert norm kernel.

Storage and accumulation:
  Weights: E2M1 codes, E5M3 scale fields, fp32 global scales; x, inter, y, out bf16; rt int32; K-quarter side rows bf16.
  Every MMA (mma.sync, wgmma) takes bf16 operands and accumulates in fp32; cross-warp partial sums: fp32, fixed order.
  SiLU in fp32: (g / 2) (1 + tanh.approx(g / 2)) in every w13 epilogue (mma.sync GEMMs: times up first).
  K-quarter split partials (bs 48-256) are rounded to bf16 side rows, summed in fp32 in fixed order by
  combine_split_kernel; every other GEMM partial stays fp32.
  RMSNorm stats fp32; weighted sum fp32 in combine_split, bf16x2 fma in combine_token / combine_cluster.
"""
import dataclasses
import hashlib
import types
from typing import TypedDict

import torch
import triton
from sgl_kernel.scalar_type import scalar_types
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    _post_expert_norm_weighted_sum_kernel,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin


# ==================== Interface and call shapes ====================

class Weights(TypedDict):
    w13: torch.Tensor  # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor  # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor  # float32 [256]
    w2: torch.Tensor  # uint8 [256, H, I/2]
    w2_sf: torch.Tensor  # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor  # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int  # tokens, M
    d_hidden: int  # H = 4096
    d_expert: int  # I = 4096
    n_experts: int  # 256
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32
    top_k: int  # 8
    sharding: str  # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor  # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor  # float32 [M, 8]
    config: Config


N_EXPERTS = 256
TOP_K = 8  # ids per token every custom kernel reads (ids + token * 8)
D_HIDDEN = 4096  # H: HIDDEN_DIM of the CUDA sources
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
POST_NORM_EPS = 1e-8
BANK_EXPERTS = 32  # most local experts our kernels take (EP8: 32); larger local ranges take the Marlin path
MAX_PAIRS = 4096  # route table capacity in pairs (bs * TOP_K) of every instance but the BIG_PAIRS ones
# pair capacity of the untiled K-pair route's BIG_PAIRS instances; larger calls run in chunks (run_chunks)
BIG_PAIRS = 8192


# ==================== Entry points: prepare, kernel_fn and the stage orchestration ====================

def prepare(weights):
    """The launch state. The module is built and _build_state packs and self-checks the fast layouts of all N_EXPERTS
    experts; if a layout check fails there, prepare repeats on experts [0, BANK_EXPERTS). Each failed check clears its
    layout flag and adds a state["fallbacks"] entry."""
    ext = build_main_module()
    ext.setup()  # launch limits and cached driver state, once before the first launch
    state = _build_state(weights, ext, N_EXPERTS)  # every expert
    failed = [k for k in ("scale6_fits", "scale4_fits", "wgmma_scale6_fits", "transposed_bank_ok") if not state[k]]
    if failed:  # a layout check failed on the all-expert bank: the fast layouts for experts [0, BANK_EXPERTS) only
        first = state["fallbacks"] + (("all-expert bank",
                                       f"{', '.join(failed)} off on the {N_EXPERTS}-expert bank; fast layouts for "
                                       f"experts [0, {BANK_EXPERTS}) only"),)
        del state
        state = _build_state(weights, ext, BANK_EXPERTS)
        state = {**state, "fallbacks": first + state["fallbacks"]}
    return state


def kernel_fn(data, state):
    """Route lookup, then that route's stages (Python runs only while the CUDA graph is captured)."""
    cfg = data["config"]
    lo, nloc = cfg["local_start"], cfg["local_count"]
    M = data["hidden_states"].shape[0]
    chunks = route = None
    if M > max_call_bs(nloc, state) and nloc <= BANK_EXPERTS and 0 <= lo and lo + nloc <= state["nbank"]:
        chunks = chunk_routes(M, lo, nloc, state)
    else:
        route = route_for(M, nloc, lo, state)
        if route.gemm == "marlin":
            return run_marlin(data, state)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    wts = data["topk_weights"].to(torch.float32).contiguous()
    if chunks:
        return run_chunks(x, ids, wts, lo, nloc, chunks, state)
    return run_experts(x, ids, wts, lo, nloc, route, state)


def run_experts(x, ids, wts, lo, nloc, route, state, out=None):
    """The custom-kernel stages of a resolved route in pipeline order. x bf16 [M, H], ids int32 [M, 8], wts fp32 [M, 8];
    out: the output rows to write (default: a new [M, H] tensor)."""
    if route.gemm == "persistent":
        route_table, x_gathered = run_route_gather(x, ids, lo, nloc, route, state)
        y, kq_partials = run_persistent_gemm(x_gathered, route_table, ids, lo, nloc, route, state)
        return run_combine(y, ids, wts, lo, nloc, route, state, route_table, kq_partials, out)
    inter = torch.empty((ids.numel(), 4096), dtype=torch.bfloat16, device=x.device)
    gemm = run_small_gemm if route.gemm == "small" else run_expert_gemm
    return run_combine(gemm(x, ids, lo, nloc, route, state, inter), ids, wts, lo, nloc, route, state, out=out)


def run_chunks(x, ids, wts, lo, nloc, chunks, state):
    """Each chunk's stages on its route, written into its rows of one [bs, H] output (a token's output depends only on
    its own routes, so the result equals one call's)."""
    out = torch.empty((x.shape[0], x.shape[1]), dtype=torch.bfloat16, device=x.device)
    for rows, route in chunks:
        run_experts(x[rows], ids[rows], wts[rows], lo, nloc, route, state, out=out[rows])
    return out


# ==================== Route table: bs -> Route (stage forms and options) ====================

@dataclasses.dataclass(frozen=True)
class Route:
    """The launches of one call: GEMM form, combine form and their options; each option names a template form or launch
    flag of an entry, which launches exactly that instance (and TORCH_CHECKs the shape it needs). route_for() takes the
    route from the tables below and clears every option whose prepare flag (FIELD_NEEDS) is off."""
    gemm: str  # "small" expert_gemm_small_kernel, "gemm" expert_gemm_kernel x2, "persistent" route_gather_kernel +
               # expert_gemm_persistent_kernel, "marlin"
    combine: str = ""  # "cluster" combine_cluster_kernel, "token" combine_token_kernel, "split" combine_split_kernel
    needs: tuple = ()  # prepare flags the small kernel needs; else expert_gemm_kernel with the same combine
    pairs64: bool = False  # expert_gemm_small_kernel PAIRS_64 (P 33-64: two 32-route words, tile counts constant)
    fixed_shape: bool = False  # expert_gemm_small_kernel: exact-shape form (P 8 / 64, nloc 32, grid 264)
    # expert_gemm_small_kernel (PAIRS_64): w2 items whose weights are prefetched before the grid wait
    w2_prefetch_items: int = 0
    max_routes: int = 256  # expert_gemm_kernel route capacity MAX_ROUTES (256 or 512)
    # expert_gemm_kernel BATCH32 instances (256 routes, 32 local experts and grid 264 compiled in)
    batch32: bool = False
    ballot_routing: bool = False  # expert_gemm_kernel with warp-ballot routing (P <= 128)
    scale6: bool = False  # expert_gemm_kernel reads the 6-bit scale bank
    scale4: bool = False  # expert_gemm_kernel reads the 4-bit scale bank
    # ballot-routing 4-bit scale expert_gemm_kernel: CTA pair order (P 128, nloc 32, grid 264 compiled in)
    cta_pair_order: bool = False
    tiled: bool = False  # persistent: tiled x image, split map, fast route_gather_kernel; 8-row pass widths, w2 copies
                         # before the wait, fixed shape, lane-0 ticket
    exact_pairs: bool = False  # route_gather_kernel with exact P = 2048, run by expert_gemm_persistent_wide_kernel
    wide_rows: bool = False  # passes of <= 104 rows on a runtime-P route, run by expert_gemm_persistent_wide_kernel
    # route_fanout_kernel instead of route_gather_kernel (K-pair, bs 128 on the 104-row cut / bs 256 exact P)
    fanout_gather: bool = False
    kpair: bool = False  # K-pair transposed bank and xg
    # the BIG_PAIRS route_gather_kernel / expert_gemm_persistent_kernel instances (bs > MAX_PAIRS / TOP_K)
    big_pairs: bool = False
    wgmma_scale6: bool = False  # persistent: 6-bit wgmma scales
    split_passes: int = 2  # persistent, tiled: the last w2 passes split into four K-quarter tickets each
    fixed_bs1: bool = False  # combine_cluster_kernel: bs-1 form
    split_init_barrier: bool = False  # combine_cluster_kernel: split init barrier

    @property
    def wide_kernel(self):
        """expert_gemm_persistent_wide_kernel instead of expert_gemm_persistent_kernel."""
        return self.exact_pairs or self.wide_rows


FIELD_NEEDS = {  # option -> prepare flags (state keys) or call-shape flags (_flag_on) it needs
    "fixed_shape": ("grid264_nloc32", "two_word_codes"),
    "scale6": ("scale6_fits",),
    "ballot_routing": ("scale6_fits",),
    "scale4": ("scale4_fits", "scale6_fits"),
    "cta_pair_order": ("cta_pair_order_ok", "scale4_fits", "scale6_fits", "grid264_nloc32"),
    "batch32": ("batch32_shape", "two_word_codes"),
    "kpair": ("transposed_bank_ok",),
    "big_pairs": ("transposed_bank_ok",),
    "wgmma_scale6": ("wgmma_scale6_fits",),
    "wide_rows": ("transposed_bank_ok",),
    "fanout_gather": ("transposed_bank_ok",),
}
# Exact-size routes take compiled shapes; a call whose shape or prepare flags miss one takes a general form:
# expert_gemm_kernel when a flag in the route's `needs` is off, and _general_form() (every option whose FIELD_NEEDS flag
# is off cleared).
# Every other bs takes BAND_ROUTES.
EXACT_ROUTES = {  # bs -> route at that exact bs
    1: Route("small",
             "cluster",
             needs=("scale6_fits",),
             fixed_shape=True,
             fixed_bs1=True,
             split_init_barrier=True),  # P = 8: expert_gemm_small_kernel's exact-shape instance (tile counts as
                                            # constants) + combine_cluster_kernel's bs-1 form
    8: Route("small",
             "cluster",
             needs=("scale5_fits", "scale6_fits"),
             pairs64=True,
             fixed_shape=True,
             split_init_barrier=True),  # P = 64: the PAIRS_64 exact-shape expert_gemm_small_kernel instance
    16: Route("gemm",
              "cluster",
              ballot_routing=True,
              scale6=True,
              scale4=True,
              cta_pair_order=True),  # P <= 128 warp-ballot routing, 4-bit scales, CTA pair order at grid 264
    # expert_gemm_kernel's BATCH32 instances (P = 256, nloc 32, grid 264 compiled in); else its general instances
    32: Route("gemm", "cluster", batch32=True, scale6=True),
    # the 48-255 band route with route_fanout_kernel<128> (P = 1024) as its gather
    # three K-quarter split passes: the w2 tail of bs 128 ends on finer tickets
    128: Route("persistent", "split", tiled=True, wide_rows=True, fanout_gather=True, kpair=True, wgmma_scale6=True,
               split_passes=3),
    # P == 2048: route_fanout_kernel<256> + the exact-P wide kernel; K-pair off: the exact-P route_gather_kernel
    # K-quarter split passes: the w2 tail of bs 256 ends on finer tickets
    256: Route("persistent", "split", tiled=True, exact_pairs=True, fanout_gather=True, kpair=True, wgmma_scale6=True,
               split_passes=4),
}
BAND_ROUTES = (  # (first bs, last bs, route) for every other bs
    # combine_token_kernel (ids / wts / nw loaded before the grid wait)
    (2, 4, Route("small", "token", needs=("scale6_fits",))),
    (5, 7,
     Route("small",
           "cluster",
           needs=("scale5_fits", "scale6_fits"),
           pairs64=True,
           w2_prefetch_items=1,
           split_init_barrier=True)),  # bs 8's combine form
    (9, 15,
     Route("gemm",
           "cluster",
           ballot_routing=True,
           scale6=True,
           scale4=True,
           split_init_barrier=True)),  # bs 8's combine form
    (17, 31, Route("gemm", "cluster", scale6=True, scale4=True)),
    (33, 47, Route("gemm", "cluster", max_routes=512, scale6=True, scale4=True)),
    # 104-row pass cut on the runtime-P route (PASS_CUT = 104 instance); K-pair off: the 64-row cut
    (48, 255, Route("persistent", "split", tiled=True, wide_rows=True, kpair=True, wgmma_scale6=True)),
    (257, MAX_PAIRS // TOP_K, Route("persistent", "split", kpair=True, wgmma_scale6=True)),
    # the BIG_PAIRS instances (max_call_bs)
    (MAX_PAIRS // TOP_K + 1, BIG_PAIRS // TOP_K,
     Route("persistent", "split", kpair=True, big_pairs=True, wgmma_scale6=True)),
)
MARLIN_ROUTE = Route("marlin")


def route_for(bs, nloc, local_start, state):
    """The Route of a call (ids [bs, TOP_K]): MARLIN_ROUTE outside the bank or above max_call_bs() (kernel_fn chunks
    those inside the bank first, see run_chunks); else the table route of bs (EXACT_ROUTES, then BAND_ROUTES), with
    expert_gemm_kernel for its GEMM when a flag in its `needs` is off, then its _general_form()."""
    if (nloc > BANK_EXPERTS or local_start < 0 or local_start + nloc > state["nbank"] or bs > max_call_bs(nloc, state)
        or bs < 1):
        return MARLIN_ROUTE
    route = EXACT_ROUTES.get(bs) or next(r for first, last, r in BAND_ROUTES if first <= bs <= last)
    if not all(_flag_on(f, bs, nloc, state) for f in route.needs):  # no 6-bit bank for the small kernel
        route = dataclasses.replace(route, gemm="gemm", needs=(), pairs64=False, fixed_shape=False,
                                    w2_prefetch_items=0)
    return _general_form(route, bs, nloc, state)


def _flag_on(flag, bs, nloc, state):
    """Prepare flag `flag` for this call, or a call-shape flag: "grid264_nloc32" (32 local experts, grid 264: the
    exact-shape instances), "batch32_shape" (that and P 256: the BATCH32 instances)."""
    if flag == "grid264_nloc32":
        return nloc == BANK_EXPERTS and 2 * state["num_sms"] == BATCH32_GRID
    if flag == "batch32_shape":
        return bs * TOP_K == BATCH32_PAIRS and _flag_on("grid264_nloc32", bs, nloc, state)
    return bool(state[flag])


def _general_form(route, bs, nloc, state):
    """route with every option whose FIELD_NEEDS flag is off cleared: each option's kernel has a form without it."""
    off = {o: False for o, flags in FIELD_NEEDS.items()
           if getattr(route, o) and not all(_flag_on(f, bs, nloc, state) for f in flags)}
    return dataclasses.replace(route, **off)


def max_call_bs(nloc, state):
    """Most tokens one call takes: MAX_PAIRS / TOP_K; with the K-pair bank, the untiled route's BIG_PAIRS instances take
    up to BIG_PAIRS / TOP_K while the pass table holds the worst case: P pairs on nloc experts in passes of <= 64 rows
    make sum(ceil(t_e / 64)) <= (P + 63 nloc) // 64 passes, at most ROUTE_MAX_PASSES (32 local experts: bs 779)."""
    pairs = MAX_PAIRS
    if state.get("transposed_bank_ok"):
        pairs = max(pairs, min(BIG_PAIRS, 64 * ROUTE_MAX_PASSES + 63 - 63 * nloc))
    return pairs // TOP_K


def chunk_routes(M, lo, nloc, state):
    """bs above max_call_bs() inside the bank: balanced token chunks of <= max_call_bs() tokens, each with its own
    route: [(rows, route)]."""
    n = -(-M // max_call_bs(nloc, state))
    c = -(-M // n)
    return [(slice(a, a + c), route_for(min(c, M - a), nloc, lo, state)) for a in range(0, M, c)]


# ==================== Stage 1a: expert_gemm_small_kernel (bs 1-8) ====================
# w13 then w2 as two PDL launches, passes of <= 8 rows of one expert, cp.async weight ring, mma.sync m16n8k16 (header in
# CUDA_GEMM_SMALL). Needs the 6-bit layout (PAIRS_64, bs 5-8: the 5-bit bank too); else route_for runs stage 1b.

def run_small_gemm(x, ids, lo, nloc, route, state, inter):
    """expert_gemm_small_kernel, two launches (w13 into inter, then w2): y bf16 [P, H]."""
    y = torch.empty((ids.numel(), x.shape[1]), dtype=torch.bfloat16, device=x.device)
    # P = 8 exact shape: two-word bank
    codes = "_mma_codes_two_word" if route.fixed_shape and not route.pairs64 else "_mma_codes"
    s13, s2 = ((state["w13_scale5"], state["w2_scale5"]) if route.pairs64
              else (state["w13_mma_scales"], state["w2_mma_scales"]))  # PAIRS_64: the 5-bit banks
    state["ext"].expert_gemm_small(x, ids, lo, nloc, state["w13" + codes], s13,
                                   state["w13_gs_host"], inter, state["w2" + codes], s2,
                                   state["w2_gs_host"], y, state["num_sms"] * 2, route.pairs64, route.fixed_shape,
                                   route.w2_prefetch_items, state["w13_mma_scales"], state["w2_mma_scales"])
    return y


# stage 1a: expert_gemm_small_kernel, its routing helpers and entries
CUDA_GEMM_SMALL = r"""// ==== expert_gemm_small_kernel and its helpers: routes with P <= 64 pairs ====
__device__ __forceinline__ int nth_bit(uint32_t m, int n) {  // position of the n-th (0-based) set bit
  for (int i = 0; i < n; ++i) m &= m - 1;
  return __ffs(m) - 1;
}

// ballot rank: position of the p-th set bit of m for warp-uniform p < popc(m), all lanes converged.
__device__ __forceinline__ int nth_bit_ballot(uint32_t m, int p, int lane) {
  return __popc(__ballot_sync(~0u, __popc(m & ((2u << lane) - 1u)) <= p));
}
struct BallotRank { uint32_t s, r0, r1, r2; };  // ballot rank: set lanes with exclusive rank < 8, and its bits 0..2
__device__ __forceinline__ BallotRank ballot_rank(uint32_t m, int lane) {
  const int j = __popc(m & ((1u << lane) - 1u));
  const bool b = (m >> lane) & 1u;
  return {__ballot_sync(~0u, b && j < 8), __ballot_sync(~0u, b && (j & 1)), __ballot_sync(~0u, b && (j & 2)),
          __ballot_sync(~0u, b && (j & 4))};
}
// n in [0, 8): = nth_bit(m, n), -1 past the last bit
__device__ __forceinline__ int nth_ballot_rank(const BallotRank& q, int n) {
  return __ffs(q.s & (n & 1 ? q.r0 : ~q.r0) & (n & 2 ? q.r1 : ~q.r1) & (n & 4 ? q.r2 : ~q.r2)) - 1;
}

constexpr int SMALL_GEMM_STAGES = 3;  // expert_gemm_small_kernel: ring stages per warp

// ==== expert_gemm_small_kernel ====
// Inputs:  x bf16 [M, H]; ids int32 [P], P <= 64; c13 / s13 and c2 / s2: w13 and w2 in the 6-bit-scale mma layout; gs13
//          / gs2: the local experts' fp32 global scales, by value; the w2 launch reads inter; w2_prefetch_items: w2
//          items whose weights the w2 launch L2-prefetches before its wait (>= 7 local experts).
// Outputs: GEMM_INDEX 0 (w13 launch): inter bf16 [P, I] = silu(gate) * up; GEMM_INDEX 1 (w2 launch): y bf16 [P, H];
//          rows of local pairs only.
// Grid:    `grid` CTAs x 256 threads, 2 CTAs per SM (FIXED_SHAPE: 264). Routing is warp-local with no count table: the
//          routes fit one 32-route word (two with PAIRS_64), the present local experts form a mask, and each expert is
//          one pass of <= 8 rows found by a ballot. The launch's (expert, tile) items are split evenly over the CTAs;
//          with 2 local experts and more than 256 CTAs, over the first 256 (except on the P = 8 exact form).
// Forms:   PAIRS_64: tile counts constant; FIXED_SHAPE (P = 8 or 64, nloc 32, grid 264, checked by
//          the entry): every shape value constant; on P = 8 the w13 launch loads the one x row right after the wait;
//          on P = 8 codes from the two-word code bank, one decode_word_pair() per word pair.
// Warps:   as expert_gemm_kernel: warp w owns a 512-wide K slice, cp.async ring of SMALL_GEMM_STAGES stages,
//          decode_word(), mma.sync m16n8k16, cross-warp reduce in shared memory by threads 0-63.
// Sync:    PDL: w13 waits, then launch_dependents, before routing; w2 triggers at entry, routes, issues its first
//          weight copies and the L2 prefetch, then waits for w13. __syncthreads once per item for the reduce;
//          cp.async.wait_group for the ring.
// Precision: bf16 operands, fp32 accumulation and reduce in fixed warp order; SiLU silu_mul (tanh.approx form), fp32;
//          outputs bf16.
// fp32 global scales of local experts 0..nloc-1 as a __grid_constant__ kernel parameter (read from the constant bank,
// no global load)
struct ExpertScales { float v[BANK_EXPERTS]; };

template <int GEMM_INDEX, bool PAIRS_64, bool FIXED_SHAPE = false>
__global__ void __launch_bounds__(256, 2)
expert_gemm_small_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, int P, int lo, int nloc,
       const uint4* __restrict__ c13, const uint4* __restrict__ s13, const __grid_constant__ ExpertScales gs13,
       __nv_bfloat16* __restrict__ inter, const uint4* __restrict__ c2, const uint4* __restrict__ s2,
       const __grid_constant__ ExpertScales gs2, __nv_bfloat16* __restrict__ y, int w13_tiles, int w2_tiles,
       int w2_prefetch_items, const uint4* __restrict__ s13_6, const uint4* __restrict__ s2_6) {
// s13 / s2: the 5-bit scale banks (prepare: _pack_scale5); s13_6 / s2_6: the 6-bit banks, read only by a flagged
// tile-warp (a scale outside the 5-bit window).
// W13: the w13 launch (inter = silu(gate) * up), else the w2 launch (y); every item of a launch is of its GEMM.
// nt: the GEMM's tiles per expert; on the PAIRS_64 path compile-time (512 / 256, checked in expert_gemm_small):
// divisions become shifts. FIXED_SHAPE = exact shape, checked on the host (expert_gemm_small): P 8 / 64, grid 264,
// nloc 32, 512 / 256 tiles.
  constexpr bool W13 = GEMM_INDEX == 0;
  if constexpr (FIXED_SHAPE) { P = PAIRS_64 ? 64 : 8; nloc = 32; }
  const int nt = (PAIRS_64 || FIXED_SHAPE) ? (W13 ? 512 : 256) : (W13 ? w13_tiles : w2_tiles);
  constexpr bool PAIRED_REDUCE = FIXED_SHAPE;  // paired-slot epilogue: both exact-shape forms (P = 8 and P = 64)
  constexpr bool SCALE5 = PAIRS_64;  // the 5-bit scale bank (bs 5-8); bs 1-4 read the 6-bit bank
  extern __shared__ __align__(16) uint4 ring_smem[];
  __shared__ __align__(16) float red[2][8][32][4];
  constexpr int Q = 4, S = SMALL_GEMM_STAGES, NQ = 2, STAGE_U4 = (Q + 1) * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint64_t pol = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  if constexpr (W13) asm volatile("griddepcontrol.wait;" ::: "memory");  // ids / x from the previous kernel
  // w13 after its wait: w2 and the combine read ids before theirs
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr bool ONE_TOKEN = FIXED_SHAPE && !PAIRS_64;  // P = 8: one token
  constexpr bool X_EARLY = ONE_TOKEN && W13;  // w13: the only x row, before routing
  uint4 xv[16];
  if constexpr (X_EARLY) {
    if (g == 0) load_x_slice(xv, x, warp, t);
    else zero_x_slice(xv);
  }

// Step 1: one-line routing, warp-local.
  int id = lane < P ? ids[lane] - lo : -1;
  if (id >= nloc) id = -1;
  int id1 = -1;  // the second word of routes; every expert still has <= 8 tokens (one pass)
  if constexpr (PAIRS_64) { id1 = 32 + lane < P ? ids[32 + lane] - lo : -1; if (id1 >= nloc) id1 = -1; }
  const uint32_t present = __reduce_or_sync(~0u, (id >= 0 ? (1u << id) : 0u) | (id1 >= 0 ? (1u << id1) : 0u));
  const int npass = __popc(present);
  const int G = FIXED_SHAPE ? 264 : (int)gridDim.x, bx = blockIdx.x;
  const int T = npass * nt;  // the launch's (expert, tile) items
// 32-bit unsigned split arithmetic (bx * T <= 264 * 32 * 512 fits): no 64-bit divisions on the start chain.
// at exactly 2 experts, except on the P = 8 exact form, the split runs over 256 CTAs (T = 1024 / 512 divides
// evenly); CTAs >= 256 get no items and run straight to the end (launch_dependents already issued at entry).
  const unsigned uG = (npass == 2 && G > 256 && !ONE_TOKEN) ? 256u : (unsigned)G, ub = (unsigned)bx;
  const bool idle = ub >= uG;
  int ia, ntot;  // this CTA's items [ia, ia + ntot)
  // exact shape: uG is 256 (2 experts, P = 64) or 264: a shift or a constant-divisor multiply, no runtime division
  if constexpr (FIXED_SHAPE) {
    if (!ONE_TOKEN && npass == 2) {
      ia = idle ? 0 : (int)((ub * (unsigned)T) >> 8); ntot = idle ? 0 : (int)(((ub + 1u) * (unsigned)T) >> 8) - ia;
    } else if constexpr (W13 && PAIRS_64) {
      // q items per CTA, one more on r = T mod 264 CTAs counted from CTA 8: the block scheduler pairs CTAs 0-7 on an SM
      // with another of the first 132 CTAs, so they come last; every SM then holds at most ceil(T / 132) items
      const unsigned rb = ub >= 8u ? ub - 8u : ub + 256u, q = (unsigned)T / 264u, r = (unsigned)T - q * 264u;
      ia = (int)(rb * q + min(rb, r)); ntot = (int)(q + (rb < r ? 1u : 0u));
    } else {
      ia = (int)(ub * (unsigned)T / 264u); ntot = (int)((ub + 1u) * (unsigned)T / 264u) - ia;
    }
  } else {
    ia = idle ? 0 : (int)(ub * (unsigned)T / uG); ntot = idle ? 0 : (int)((ub + 1u) * (unsigned)T / uG) - ia;
  }

  const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(ring_smem);
// ---- u32 ring address ----
// What: this lane's stage-0 slot as one u32 shared address, pinned by an empty asm so ptxas keeps it in a register;
//   copies and reads take it plus a stage offset (cp_async16_u32, cp_async_small_u32, ld_shared_v4), so the generic
//   smem base and the warp id are not rebuilt per trip.
  uint32_t ring_a = ((raw_s + 1023u) & ~1023u) + 16u * (uint32_t)(warp * S * STAGE_U4 + lane);
  asm volatile("" : "+r"(ring_a));
// Issue cursor over this CTA's items, NQ quarters per item; pointers bumped per tile and rebuilt only at a pass change.
  int ij = 0, iqq = 0, istage = 0, ipass = ia / nt, itile = ia - ipass * nt;
  const uint4* cs = nullptr;
  const char* sc = nullptr;
  auto rebase = [&]() {
    const int e = nth_bit_ballot(present, ipass, lane);  // ballot rank (warp converged, ipass < popc(present))
    const size_t tb = (size_t)(lo + e) * nt + itile;
    cs = (W13 ? c13 : c2) + (tb * K64_BLOCKS_PER_ROW + warp * 8) * 32 + lane;
    // 5-bit / 6-bit: 320 / 384 B per tile-warp, + this lane's 8 B
    sc = reinterpret_cast<const char*>(W13 ? s13 : s2) + (tb * 8 + warp) * (SCALE5 ? 320 : 384)
        + lane * 8;
  };
  // the lane's 4-B scale word, from its 8-B slot: 256 + (5-bit: its lane pair's word, 6-bit: its own) - 8 lane
  uint32_t d4 = 256u + (SCALE5 ? 4u * (lane >> 1) : 4u * lane) - 8u * lane;
  asm volatile("" : "+r"(d4));  // kept in a register (not rebuilt per item)
  if (ntot > 0) rebase();
  auto issue = [&]() {
    if (ij < ntot) {
      const uint32_t d = ring_a + (uint32_t)istage * (STAGE_U4 * 16);
#pragma unroll
      for (int u = 0; u < Q; ++u) cp_async16_u32<true>(d + u * 512, cs + u * 32, pol);
      if (iqq == 0) {  // 5-bit scale: the lane's 8 B of nibbles + its lane pair's high-bit word, once per item
        cp_async_small_u32<8, true>(d + Q * 512, sc, pol);
        cp_async_small_u32<4, true>(d + Q * 512 + 8, sc + d4, pol);
      }
      cs += Q * 32;
      if (++iqq == NQ) {
        iqq = 0;
        if (++ij < ntot) {
          if (++itile == nt) { itile = 0; ++ipass; rebase(); }
          else { cs += (K64_BLOCKS_PER_ROW - 8) * 32; sc += 8 * (SCALE5 ? 320 : 384); }
        }
      }
      if (++istage == S) istage = 0;
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
// ---- Fixed-quarter issue (FIXED_SHAPE) ----
// What: as expert_gemm_kernel's SCALE6 ring: the prologue runs exactly one item ahead, so the in-loop issue at quarter
//   qq issues quarter qq of the next item. One running u32 ring offset (icur), immediate code offsets, the scale copy
//   in quarter 0, one cs / sc bump and one count per item. Same copies as issue() (w13 and w2: same copy set per item).
  static_assert(S == 3 && NQ == 2, "fixed-quarter issue: (S 3, NQ 2) ring");
  constexpr uint32_t SB = STAGE_U4 * 16;  // bytes per stage (per warp)
  int ileft = ntot;
  uint32_t icur = ring_a;  // this lane's slot in the stage the next issue writes
  auto issue_q = [&](auto QQ) {
    constexpr int qq = decltype(QQ)::value;
    if (ileft > 0) {
      if constexpr (qq == NQ - 1) {  // the next tile first (after the last item the pointers are not read again)
        cs += K64_BLOCKS_PER_ROW * 32;
        sc += 8 * (SCALE5 ? 320 : 384);
      }
      // this quarter's codes (quarter NQ - 1: from the bumped pointer)
      constexpr int QOFF = qq * Q * 32 - (qq == NQ - 1 ? K64_BLOCKS_PER_ROW * 32 : 0);
#pragma unroll
      for (int u = 0; u < Q; ++u) cp_async16_u32<true>(icur + u * 512, cs + QOFF + u * 32, pol);
      if constexpr (qq == 0) {
        cp_async_small_u32<8, true>(icur + Q * 512, sc, pol);
        cp_async_small_u32<4, true>(icur + Q * 512 + 8, sc + d4, pol);
      }
      if constexpr (qq == NQ - 1) {
        if (--ileft > 0 && ++itile == nt) { itile = 0; ++ipass; rebase(); }
      }
    }
    icur = icur == ring_a + 2 * SB ? ring_a : icur + SB;
    asm volatile("cp.async.commit_group;\n" ::);
  };
  if constexpr (FIXED_SHAPE) {
    issue_q(std::integral_constant<int, 0>{});
    issue_q(std::integral_constant<int, 1>{});
  } else {
#pragma unroll
    for (int s = 0; s < S - 1; ++s) issue();
  }
// before the wait, lane 0 of warp 0 L2-prefetches this CTA's w2 items S/2 .. S/2 + w2_prefetch_items - 1 (the items
// after the ones already in the ring), 2 x 16 KB of codes + 2.5 KB of scales each, while w13 is still running.
  if (!W13 && w2_prefetch_items > 0 && npass >= 7 && tid == 0) {  // weights prefetch only at >= 7 experts
    for (int r = (S - 1 + NQ - 1) / NQ; r < (S - 1 + NQ - 1) / NQ + w2_prefetch_items && r < ntot; ++r) {
      const int li = ia + r, ps_ = li / nt, tl = li - ps_ * nt, ee = nth_bit(present, ps_);
      const size_t tb = (size_t)(lo + ee) * nt + tl;
      const char* cb = reinterpret_cast<const char*>(c2 + tb * K64_BLOCKS_PER_ROW * 32);
      const char* sb = reinterpret_cast<const char*>(s2) + tb * 8 * (SCALE5 ? 320 : 384);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 16384;" ::"l"(cb) : "memory");
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 16384;" ::"l"(cb + 16384) : "memory");
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(sb), "n"(SCALE5 ? 2560 : 3072) : "memory");
    }
  }
  int stage = S - 1, pass = ia / nt, tile = ia - pass * nt;  // the current item's pass and tile
  int e = 0, pn = 0, pcol = -1;  // per pass: expert, pairs, this thread's epilogue pair
  const uint32_t hi_shift = (lane & 1) * 4;  // SCALE5: odd lanes' high bits sit at bits 0..3 of each byte
  float gsv = 0.f;  // paired-slot epilogue: per-pass global scale of expert e times 128
  // paired-slot epilogue: per-pass output row offset p * HIDDEN_DIM + g2 into inter / y; -1 = no epilogue pair
  int oo = -1;
  uint32_t mq = 0;
  // the pass's routing and epilogue values, from ids and gs only; returns this lane's B row (-1 = zero)
  auto route_pass = [&]() {
      e = nth_bit_ballot(present, pass, lane);  // ballot rank (warp converged, pass < popc(present))
      mq = __ballot_sync(~0u, id == e);
      // routes 32..63 (ascending after the first word)
      const uint32_t mq1 = PAIRS_64 ? __ballot_sync(~0u, id1 == e) : 0u;
      const int n0 = __popc(mq);
      pn = n0 + __popc(mq1);
      const BallotRank q0 = ballot_rank(mq, lane), q1 = PAIRS_64 ? ballot_rank(mq1, lane) : BallotRank{0u, 0u, 0u, 0u};
      if constexpr (ONE_TOKEN) {  // one token: one pair per pass, epilogue threads tid 0..7 (rows tid, tid + 8)
        pcol = tid < 8 ? nth_ballot_rank(q0, 0) : -1;
      } else {
        const int col = 2 * ((tid >> 1) & 3) + (tid & 1);
        pcol = tid < 64 && col < pn
            ? (col < n0 ? nth_ballot_rank(q0, col) : 32 + nth_ballot_rank(q1, col - n0))
            : -1;
      }
      if constexpr (PAIRED_REDUCE) {  // paired-slot epilogue: the epilogue's scale and output row, once per pass
        if (tid < 64) gsv = (W13 ? gs13 : gs2).v[e] * 128.f;
        oo = pcol >= 0 ? pcol * HIDDEN_DIM + (ONE_TOKEN ? tid : tid >> 3) : -1;  // < 64 * 4096: int
      }
      return g < pn ? (g < n0 ? nth_ballot_rank(q0, g) : 32 + nth_ballot_rank(q1, g - n0)) : -1;
  };
// w2 (every form): the first pass is routed before the wait (ids and gs only), so its inter loads issue right after it.
  int c0 = -1;  // the first pass's B row
// FIXED_SHAPE: the red write / read bases as u32 shared addresses pinned in registers across the item loop (as
// expert_gemm_kernel); buffer j & 1 is + 4096 B. The read base is used by tid < 64 only.
  uint32_t redws = 0, redrs = 0;
  if constexpr (ONE_TOKEN) {  // one token: writer row g's 8 warp pairs at 80 g + 8 w (80-B rows: no bank conflicts)
    const uint32_t rb = (uint32_t)__cvta_generic_to_shared(&red[0][0][0][0]);
    redws = rb + (uint32_t)(g * 80 + warp * 8);
    redrs = rb + (uint32_t)((tid & 7) * 80);
    asm volatile("" : "+r"(redws));
    asm volatile("" : "+r"(redrs));
  } else if constexpr (FIXED_SHAPE) {
    redws = (uint32_t)__cvta_generic_to_shared(&red[0][warp][lane][0]);
    redrs = (uint32_t)__cvta_generic_to_shared(&red[0][0][(tid >> 1) & 31][2 * (tid & 1)]);
    asm volatile("" : "+r"(redws));
    asm volatile("" : "+r"(redrs));
  }
  // the pass's B rows into xv: c = this lane's B row (-1 = zero)
  auto load_rows = [&](int c) {
    if (!(X_EARLY && g == 0)) {  // X_EARLY: row 0 is already in xv (a local pass always has pn >= 1)
      if (c >= 0) {
        const __nv_bfloat16* srow = W13 ? x + (size_t)(c >> 3) * HIDDEN_DIM : inter + (size_t)c * HIDDEN_DIM;
        // x / inter rows via L1 evict_last (every CTA reads the same rows; co-resident pair shares L1)
        load_x_slice(xv, srow, warp, t);
      } else {
        zero_x_slice(xv);
      }
    }
  };
  if (!W13 && ntot > 0) c0 = route_pass();
  // w2 alone: weights in flight, now wait for w13
  if constexpr (!W13) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (ntot > 0) load_rows(W13 ? route_pass() : c0);  // the first pass

  for (int j = 0; j < ntot; ++j) {
    if (tile == nt) { tile = 0; ++pass; load_rows(route_pass()); }  // pass change
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t w0 = 0, w1 = 0, w2 = 0;  // 6-bit scale fields
    uint32_t sb0 = 0, sb1 = 0, sb2 = 0, sb3 = 0, sbias = 0;  // SCALE5: the lane's 16 scale bytes, their bf16 bias
#pragma unroll
    for (int qq = 0; qq < NQ; ++qq) {
      if constexpr (FIXED_SHAPE) {
        if (qq == 0) issue_q(std::integral_constant<int, 0>{});
        else issue_q(std::integral_constant<int, 1>{});
      } else {
        issue();
        if (++stage == S) stage = 0;
      }
      asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 1) : "memory");
      const uint32_t st = FIXED_SHAPE ? icur : ring_a + (uint32_t)stage * (STAGE_U4 * 16);
      if (!SCALE5 && qq == 0) { const uint4 sv = ld_shared_v4(st + Q * 512); w0 = sv.x; w1 = sv.y; w2 = sv.z; }
      if (SCALE5 && qq == 0) {  // 5-bit scale bank: expand the lane's 16 fields (bytes f = E5M3 - 120, bias in sbias)
        const uint4 sv = ld_shared_v4(st + Q * 512);
        if (__any_sync(~0u, lane == 0 && (sv.x & sv.z) == 0xFFFFFFFFu)) {  // flagged tile-warp: its 6-bit copy (rare)
          const char* s6 = reinterpret_cast<const char*>(W13 ? s13_6 : s2_6)
              + (((size_t)(lo + e) * nt + tile) * 8 + warp) * 384;
          const uint2 a6 = __ldg(reinterpret_cast<const uint2*>(s6 + lane * 8));
          const uint32_t c6 = __ldg(reinterpret_cast<const uint32_t*>(s6 + 256 + lane * 4));
          sb0 = scale4_word(0, a6.x, a6.y, c6); sb1 = scale4_word(1, a6.x, a6.y, c6);
          sb2 = scale4_word(2, a6.x, a6.y, c6); sb3 = scale4_word(3, a6.x, a6.y, c6);
          sbias = 0x76007600u;  // E5M3 bytes: e5m3_pair's bias
        } else {
          const uint32_t hw = sv.z << hi_shift;  // this lane's high bits at bits 4..7 of each byte
          sb0 = (sv.x & 0x0F0F0F0Fu) | (hw & 0x10101010u);
          sb1 = ((sv.x >> 4) & 0x0F0F0F0Fu) | ((hw >> 1) & 0x10101010u);
          sb2 = (sv.y & 0x0F0F0F0Fu) | ((hw >> 2) & 0x10101010u);
          sb3 = ((sv.y >> 4) & 0x0F0F0F0Fu) | ((hw >> 3) & 0x10101010u);
          sbias = 0x7D807D80u;  // (f + 120) * 16 + 0x7600 = f * 16 + 0x7D80 per half
        }
      }
#pragma unroll
      for (int uu = 0; uu < Q; ++uu) {
        const int u = qq * Q + uu;
        uint32_t sg, sg8;
        if constexpr (SCALE5) broadcast_halves(scale5_pair(u, sb0, sb1, sb2, sb3, sbias), sg, sg8);
        else broadcast_halves(scale6_pair(u, w0, w1, w2), sg, sg8);
        // two-word code bank (prepare: _mma_two_word_bank): one decode_word_pair per pair
        if constexpr (FIXED_SHAPE && !PAIRS_64) {
          const uint4 cw = ld_shared_v4(st + uu * 512);
#pragma unroll
          for (int jp = 0; jp < 2; ++jp) {
            uint32_t a[4], b[4];
            decode_word_pair(pick(cw, 2 * jp), pick(cw, 2 * jp + 1), sg, sg8, sg, sg8, a, b);
            const uint4& xw = xv[2 * u + jp];
            mma_m16n8k16(acc, a, xw.x, xw.y);  // acc and acc2 get the same MMAs in the same order as mma_code_words()
            mma_m16n8k16(acc2, b, xw.z, xw.w);
          }
        } else {
          mma_code_words(ld_shared_v4(st + uu * 512), sg, sg8, xv, u, acc, acc2);
        }
      }
    }
    if constexpr (PAIRED_REDUCE) {  // paired-slot epilogue: (v0, v2, v1, v3) so the reader's (cc, cc + 2) pair is one
                                    // LDS.64; same values, same sum order
      if constexpr (ONE_TOKEN) {  // column 0 only: rows g, g + 8 of the t == 0 lanes
        if (t == 0)
          asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(redws + (j & 1) * 4096), "f"(acc[0] + acc2[0]),
                       "f"(acc[2] + acc2[2]) : "memory");
      } else {
        const float4 pv = make_float4(acc[0] + acc2[0], acc[2] + acc2[2], acc[1] + acc2[1], acc[3] + acc2[3]);
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(redws + (j & 1) * 4096), "f"(pv.x), "f"(pv.y),
                     "f"(pv.z), "f"(pv.w) : "memory");
      }
      __syncthreads();
      if (oo >= 0) {  // tid < 64 with an epilogue pair (one token: tid < 8)
        const uint32_t ra = redrs + (j & 1) * 4096;  // warp w's pair at ra + 512 w (one token: ra + 8 w)
        float s0, s1;  // seeded with warp 0 (no 0.f + : partials are never -0), then warps 1..7 in order
        if constexpr (ONE_TOKEN) {
#pragma unroll
          for (int w = 0; w < 8; w += 2) {
            const uint4 v = ld_shared_v4(ra + w * 8);
            if (w == 0) { s0 = __uint_as_float(v.x); s1 = __uint_as_float(v.y); }
            else { s0 += __uint_as_float(v.x); s1 += __uint_as_float(v.y); }
            s0 += __uint_as_float(v.z); s1 += __uint_as_float(v.w);
          }
        } else {
          const float2 v0 = ld_shared_f32x2(ra);
          s0 = v0.x; s1 = v0.y;
#pragma unroll
          for (int w = 1; w < 8; ++w) {
            const float2 v = ld_shared_f32x2(ra + w * 512);
            s0 += v.x; s1 += v.y;
          }
        }
        const float scv = gsv;
        if constexpr (W13) st_bf16(inter + (oo + tile * 8), silu_mul(0.5f * (s0 * scv), s1 * scv));
        else { st_bf16(y + (oo + tile * 16), s0 * scv); st_bf16(y + (oo + tile * 16 + 8), s1 * scv); }
      }
    } else {
    *reinterpret_cast<float4*>(&red[j & 1][warp][lane][0]) =
        make_float4(acc[0] + acc2[0], acc[1] + acc2[1], acc[2] + acc2[2], acc[3] + acc2[3]);
    __syncthreads();
    if (tid < 64) {
      const int l2 = tid >> 1, cc = tid & 1, g2 = l2 >> 2, col = 2 * (l2 & 3) + cc;
      if (pcol >= 0) {
        const int p = pcol;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s0 += red[j & 1][w][l2][cc]; s1 += red[j & 1][w][l2][cc + 2]; }
        if constexpr (W13) {
          const float scv = gs13.v[e] * 128.f;
          store_gemm_pair<true>(inter, p, tile, g2, s0, s1, scv);
        } else {
          const float scv = gs2.v[e] * 128.f;
          store_gemm_pair<false>(y, p, tile, g2, s0, s1, scv);
        }
      }
    }
    }  // paired-slot epilogue
    ++tile;
  }
}

constexpr int SMALL_GEMM_SMEM_BYTES = 8 * SMALL_GEMM_STAGES * 5 * 32 * 16 + 1024;

template <int GEMM_INDEX, bool PAIRS_64, bool FIXED_SHAPE = false>
static void configure_small_gemm() {  // setup(): this instance's dynamic shared memory limit
  check_cuda(cudaFuncSetAttribute(expert_gemm_small_kernel<GEMM_INDEX, PAIRS_64, FIXED_SHAPE>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, SMALL_GEMM_SMEM_BYTES),
             __PRETTY_FUNCTION__);
}

template <int GEMM_INDEX, bool PAIRS_64, bool FIXED_SHAPE = false>
static void launch_small_gemm(torch::Tensor& x, torch::Tensor& ids, int lo, int nloc, torch::Tensor& c13,
                   torch::Tensor& s13, const ExpertScales& gs13, torch::Tensor& inter, torch::Tensor& c2,
                   torch::Tensor& s2, const ExpertScales& gs2, torch::Tensor& y, int grid, int w2_prefetch_items,
                   torch::Tensor& s13_6, torch::Tensor& s2_6) {
  PdlLaunch launch(grid, 256, SMALL_GEMM_SMEM_BYTES);
  launch.run(__PRETTY_FUNCTION__, expert_gemm_small_kernel<GEMM_INDEX, PAIRS_64, FIXED_SHAPE>,
                     (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(), (int)ids.numel(), lo, nloc,
                     (const uint4*)c13.data_ptr(), (const uint4*)s13.data_ptr(), gs13, (__nv_bfloat16*)inter.data_ptr(),
                     (const uint4*)c2.data_ptr(), (const uint4*)s2.data_ptr(), gs2, (__nv_bfloat16*)y.data_ptr(),
                     (int)c13.size(1), (int)c2.size(1), w2_prefetch_items, (const uint4*)s13_6.data_ptr(),
                     (const uint4*)s2_6.data_ptr());
}

template <bool PAIRS_64, bool FIXED_SHAPE>
static void launch_small_gemm_pair(torch::Tensor& x, torch::Tensor& ids, int64_t lo, int64_t nloc, torch::Tensor& c13,
                                   torch::Tensor& s13, const ExpertScales& gs13, torch::Tensor& inter,
                                   torch::Tensor& c2, torch::Tensor& s2, const ExpertScales& gs2, torch::Tensor& y,
                 int64_t grid, int64_t w2_prefetch_items, torch::Tensor& s13_6, torch::Tensor& s2_6) {  // w13, then w2
  launch_small_gemm<0, PAIRS_64, FIXED_SHAPE>(x, ids, lo, nloc, c13, s13, gs13, inter, c2, s2, gs2, y, grid, 0, s13_6,
                                              s2_6);
  launch_small_gemm<1, PAIRS_64, FIXED_SHAPE>(x, ids, lo, nloc, c13, s13, gs13, inter, c2, s2, gs2, y, grid,
                                              (int)w2_prefetch_items, s13_6, s2_6);
}

// pairs64 / fixed_shape / w2_prefetch_items: Route.pairs64 / fixed_shape / w2_prefetch_items
// (route_for decides; checked here).
void expert_gemm_small(torch::Tensor x, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor c13,
          torch::Tensor s13, torch::Tensor gs13, torch::Tensor inter, torch::Tensor c2, torch::Tensor s2,
          torch::Tensor gs2, torch::Tensor y, int64_t grid, bool pairs64, bool fixed_shape, int64_t w2_prefetch_items,
          torch::Tensor s13_6, torch::Tensor s2_6) {
  TORCH_CHECK(ids.numel() <= (pairs64 ? 64 : 32) && nloc <= BANK_EXPERTS && x.size(-1) == HIDDEN_DIM
              && inter.size(-1) == HIDDEN_DIM && y.size(-1) == HIDDEN_DIM,
              "expert_gemm_small_kernel: P <= 32, or <= 64 with PAIRS_64");
  TORCH_CHECK(!w2_prefetch_items || pairs64, "w2 prefetch: PAIRS_64 instances only");
  TORCH_CHECK(!fixed_shape
              || (grid == 264 && nloc == 32 && c13.size(1) == 512 && c2.size(1) == 256
                  && ids.numel() == (pairs64 ? 64 : 8)),
              "exact-shape expert_gemm_small_kernel: P 8 / 64, nloc 32, grid 264, 512 / 256 tiles");
  TORCH_CHECK(x.is_contiguous() && ids.is_contiguous() && inter.is_contiguous() && y.is_contiguous());
// gs13 / gs2: prepare's host fp32 copies (_launch_state); route_for() keeps [lo, lo + nloc) inside the bank (and both
// tables)
  TORCH_CHECK(gs13.is_cpu() && gs2.is_cpu() && lo >= 0 && lo + nloc <= gs13.numel() && lo + nloc <= gs2.numel());
  ExpertScales g13{}, g2{};
  for (int i = 0; i < nloc; ++i) { g13.v[i] = gs13.data_ptr<float>()[lo + i]; g2.v[i] = gs2.data_ptr<float>()[lo + i]; }
// two launches (w13, then w2), L2 evict_first on the weight copies
  if (fixed_shape && pairs64)
    launch_small_gemm_pair<true, true>(x, ids, lo, nloc, c13, s13, g13, inter, c2, s2, g2, y, grid, w2_prefetch_items,
                                       s13_6, s2_6);
  else if (fixed_shape)
    launch_small_gemm_pair<false, true>(x, ids, lo, nloc, c13, s13, g13, inter, c2, s2, g2, y, grid, w2_prefetch_items,
                                        s13_6, s2_6);
  else if (pairs64)
    launch_small_gemm_pair<true, false>(x, ids, lo, nloc, c13, s13, g13, inter, c2, s2, g2, y, grid, w2_prefetch_items,
                                        s13_6, s2_6);
  else launch_small_gemm_pair<false, false>(x, ids, lo, nloc, c13, s13, g13, inter, c2, s2, g2, y, grid,
                                             w2_prefetch_items, s13_6, s2_6);
}

"""


# ==================== Stage 1b: expert_gemm_kernel (bs 9-47) ====================
# w13 -> inter, then w2 -> y, passes of <= 8 rows, mma.sync m16n8k16; the BATCH32 instances at bs 32 (P 256, nloc 32,
# grid 264 compiled in). Header in CUDA_GEMM.

BATCH32_GRID = 264  # the expert_gemm_kernel BATCH32 instances' compile-time grid (2 CTAs on each of 132 SMs)
BATCH32_PAIRS = 256  # ... and route count (bs 32)


def run_expert_gemm(x, ids, lo, nloc, route, state, inter):
    """expert_gemm_kernel for w13 (into inter), then w2 (the BATCH32 instances on the bs-32 route): y bf16 [P, H]."""
    mod = state["ext"]
    grid = state["num_sms"] * 2

    def gemm(src, w, out, gated):
        # the ballot-routing 4-bit scale instances and the BATCH32 instances read the two-word code bank
        two_word = route.ballot_routing and route.scale4 or route.batch32
        codes = state[w + ("_mma_codes_two_word" if two_word else "_mma_codes")]
        args = (src, ids, lo, nloc, codes, state[w + "_mma_scales"], state[w + "_gs"], out, gated, grid)
        if route.ballot_routing:  # the 6-bit layout always (ballot_routing needs scale6_fits)
            mod.expert_gemm_ballot(*args, state[w + "_scale4"], route.scale4, route.cta_pair_order)
        else:
            mod.expert_gemm(*args, route.scale6, state[w + "_scale4"], route.scale4, route.batch32, route.max_routes)

    gemm(x, "w13", inter, 1)
    y = torch.empty((ids.numel(), x.shape[1]), dtype=torch.bfloat16, device=x.device)
    gemm(inter, "w2", y, 0)
    return y


# stage 1b: expert_gemm_kernel and its item split
CUDA_GEMM = r"""// ---- Long-first range (LONG_FIRST item splits) ----
// CTA i of a section of `parts` CTAs splitting `items` items (q = items / parts) from item `base`: the r = items -
// q parts ranges of q + 1 items first.
__device__ __forceinline__ void long_first_range(int base, int i, int items, int parts, int q, int& i0, int& n) {
  const int r = items - q * parts;
  i0 = base + i * q + min(i, r);
  n = q + (i < r);
}
// ---- Item split with compile-time shape ----
// What: the item split of expert_gemm_kernel's CTA-aligned pass split with compile-time ntiles (NT) and, for grid 264,
//   grid size (GC), in 32-bit math (every product < 2^26) with multiply-shift divisions by constants. Same integers as
//   the general 64-bit form. Every operand is >= 0 and every divisor >= 1 where used, so the divisions are u32 (dv):
//   no sign fixups on the BATCH32 multi-pass chain.
// LONG_FIRST (the BATCH32 w2 instance): in each section (the plain split, a multi-pass pass, the single-pass passes)
//   the ranges of q + 1 items come first (long_first_range), so the section's high CTAs take q. Same range sizes.
template <int NT, int GC, bool LONG_FIRST = false>
__device__ __forceinline__ void item_split_const(int Grt, int npass, int multi_passes, int b, int& i0, int& n) {
  const int G = GC ? GC : Grt, psc = npass - multi_passes, total = npass * NT;
  auto dv = [](int a, int d) { return (int)((uint32_t)a / (uint32_t)d); };
  if (multi_passes == 0) {
    if constexpr (LONG_FIRST) {
      long_first_range(0, b, total, G, dv(total, G), i0, n);
    } else {
      i0 = dv(b * total, G);
      n = dv((b + 1) * total, G) - i0;
    }
    return;
  }
// ---- Reciprocal split (multi_passes > 0: the BATCH32 instances with a multi-pass expert) ----
// What: the same integers without serial integer divisions. fdv(a, d, rd) = floor(a / d) from a float quotient with
//   rd = rcp.approx(d) (within 1 ulp): for 0 <= a < 2^24 and a / d < 2^16 the float quotient is within 1 of the true
//   one, and one remainder step makes it exact. Both candidates' costs (c0 = G / npass and c0 + 1) are computed
//   branch-free, so their four divisions issue together; then the CTA's range from the chosen c: b < multi_passes c
//   gives q NT + floor(i NT / c) with b = q c + i, which is floor(b NT / c) (and (b + 1) likewise), so no b / c step.
//   Three reciprocal levels instead of seven dependent divisions. Exhaustively checked against the integer form
//   (NT 256 / 512, npass 1-64, multi_passes 1-npass, b 0-263, reciprocal +-4 ulp).
  auto rcp = [](int d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"((float)d));
    return r;
  };
  auto fdv = [](int a, int d, float rd) {
    const int q = __float2int_rz((float)a * rd), r = a - q * d;
    return q + (r >= d) - (r < 0);
  };
  const int t2 = psc * NT, c0 = fdv(G, npass, rcp(npass)), c1 = c0 + 1;
  const int g20 = G - multi_passes * c0, g21 = G - multi_passes * c1;
  const float rc0 = rcp(c0), rc1 = rcp(c1), rg0 = rcp(max(g20, 1)), rg1 = rcp(max(g21, 1));
  auto cost = [&](int c, int g2, float rc, float rg) {
    const int v = max(fdv(NT + c - 1, c, rc), psc > 0 ? fdv(t2 + max(g2, 1) - 1, max(g2, 1), rg) : 0);
    return c < 1 || (psc > 0 && g2 <= 0) || g2 < 0 ? 1 << 30 : v;
  };
  const bool up = cost(c1, g21, rc1, rg1) < cost(c0, g20, rc0, rg0);
  const int c = up ? c1 : c0, g2 = up ? g21 : g20;
  const float rc = up ? rc1 : rc0, rg = up ? rg1 : rg0;
  if (b < multi_passes * c) {
    if constexpr (LONG_FIRST) {
      const int pass = fdv(b, c, rc);
      long_first_range(pass * NT, b - pass * c, NT, c, fdv(NT, c, rc), i0, n);
    } else {
      i0 = fdv(b * NT, c, rc);
      n = fdv((b + 1) * NT, c, rc) - i0;
    }
  } else if constexpr (LONG_FIRST) {  // g2 > b - multi_passes c >= 0
    long_first_range(multi_passes * NT, b - multi_passes * c, t2, g2, fdv(t2, g2, rg), i0, n);
  } else {
    const int bb = b - multi_passes * c, e0 = fdv(bb * t2, g2, rg);
    i0 = multi_passes * NT + e0;
    n = fdv((bb + 1) * t2, g2, rg) - e0;
  }
}
// lane e (< nloc): the mask of the warp's lanes whose local expert id is e (id -1: none); lanes >= nloc: 0
__device__ __forceinline__ uint32_t chunk_mask(int id, int lane, int nloc) {
  uint32_t m = __ballot_sync(~0u, id >= 0);
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const uint32_t bb = __ballot_sync(~0u, id >= 0 && ((id >> b) & 1));
    m &= ((lane >> b) & 1) ? bb : ~bb;
  }
  return lane < nloc ? m : 0u;
}
constexpr int GEMM_RING_Q = 4;       // expert_gemm_kernel: k64-blocks per ring stage (per warp)
constexpr int GEMM_RING_STAGES = 3;  // expert_gemm_kernel: ring stages per warp

// ==== expert_gemm_kernel ====
// Inputs:  src bf16: x [M, H] (GATED, w13) or inter [P, I] (w2); ids int32 [P], pair p = token * 8 + slot, local when
//          lo <= id < lo + nloc; codes / scales: repacked E2M1 codes and E5M3 scale fields (8-bit layout; 6-bit with
//          SCALE6; scale4_bank: 4-bit window + escape list with SCALE4, a flagged tile-warp reads its 6-bit copy); gs
//          fp32 per-expert scale.
// Outputs: out bf16 [P, 4096], row p written for each local pair p: GATED inter = silu(gate) * up, else y = inter @
//          W2^T.
// Grid:    `grid` CTAs x 256 threads, 2 CTAs per SM. Every CTA routes all P pairs itself into passes of <= 8 rows of
//          one expert (match_any counts in shared memory; BALLOT_ROUTING: warp ballots, P <= 128), then runs a
//          contiguous range of (pass, tile) items; a tile is 16 weight rows (8 gate + 8 up -> 8 inter columns, or 16 y
//          columns). BATCH32: multi-pass experts' passes come first, each split over the same number of CTAs with the
//          same tile ranges; w2: each section's long ranges first (LONG_FIRST).
// Warps:   warp w owns the K slice [512 w, 512 w + 512): a cp.async ring of GEMM_RING_STAGES stages streams its codes
//          and scales, decode_word() makes the bf16 A fragments, mma.sync m16n8k16 multiplies them with the pass's rows
//          held in registers; the 8 warps' partials meet in shared memory (red) and threads 0-63 reduce, scale and
//          store.
// Forms:   SCALE6: the ring is one running offset, each item quarter's copies have compile-time offsets and the item's
//          scale fields come in one copy; paired-slot instances (ballot-routing SCALE4, BATCH32) store red slots
//          adjacently and seed the reduce with warp 0's partial. CTA_PAIR_ORDER
//          (ballot-routing SCALE4; P 128, nloc 32, grid 264 compiled in): CTA b runs work slot 2 (b % 132) +
//          b / 132. Ballot-routing
//          SCALE4 and BATCH32: codes from the two-word code bank, one decode_word_pair() per word pair.
// Sync:    PDL: w13 waits, then launch_dependents, before routing; w2 triggers at entry, routes and issues its first
//          weight copies, then waits for w13. __syncthreads between the routing steps (EARLY: one, after the first
//          item's quarter-0 copies) and once per item for red; cp.async.wait_group for the ring.
// Precision: bf16 operands (code * scale exact in bf16), fp32 MMA accumulation and cross-warp sum in fixed warp order;
//          SiLU silu_mul (tanh.approx form, see its note), fp32; outputs rounded once to bf16.
template <bool GATED, int MAX_ROUTES, bool SCALE6, bool BALLOT_ROUTING = false, bool SCALE4 = false,
          bool BATCH32 = false, bool CTA_PAIR_ORDER = false>
__global__ void __launch_bounds__(256, 2)  // 2 CTAs per SM
expert_gemm_kernel(const __nv_bfloat16* __restrict__ src, const int* __restrict__ ids, int P, int lo, int nloc,
       const uint4* __restrict__ codes, const uint4* __restrict__ scales, const float* __restrict__ gs,
       // 4-bit scale bank: 4-bit + escape bank
       __nv_bfloat16* __restrict__ out, const uint4* __restrict__ scale4_bank = nullptr) {
  constexpr int Q = GEMM_RING_Q, S = GEMM_RING_STAGES;
  // w13 / w2 tile counts (4096 / 8, 4096 / 16); expert_gemm() checks the argument
  constexpr int NTC = GATED ? 512 : 256;
  extern __shared__ __align__(16) uint4 ring_smem[];
  __shared__ short plist[MAX_ROUTES];
  constexpr int NCH = MAX_ROUTES / 32, KCH = (NCH + 7) / 8;  // 32-route chunks; chunks per warp
  __shared__ int cc_s[NCH][BANK_EXPERTS];
  constexpr int MAXPASS = MAX_ROUTES / 4;
  __shared__ int pe_s[MAXPASS], po_s[MAXPASS], pn_s[MAXPASS];
  __shared__ int npass_s, pm_s;
  __shared__ __align__(16) float red[2][8][32][4];
  if constexpr (BATCH32) { P = BATCH32_PAIRS; nloc = BATCH32_LOCAL_EXPERTS; }
  if constexpr (CTA_PAIR_ORDER) { P = PAIR_ORDER_PAIRS; nloc = BANK_EXPERTS; }
// ---- First copies before any routing barrier (EARLY: the ballot-routing SCALE4 CTA-pair-order form) ----
// What: every warp ballots all 4 route chunks itself and keeps the routing scan in registers (npr passes; lane e: its
//   expert's first pass pbr and pass count npl), splits from them and finds its first pass's expert by ballot, so its
//   first item's quarter-0 copies need neither a barrier nor the shared pass tables. Same integers: bitwise.
  constexpr bool EARLY = CTA_PAIR_ORDER;  // only on the SCALE6 ballot-routing SCALE4 instances
  int npr = 0, pbr = 0, npl = 0;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint64_t pol = 0;
  if constexpr (SCALE6) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
// PDL: let the next kernel's CTAs launch (they wait for our completion before reading our output). The first kernel of
// a call (GATED, w13) waits first: the w2 GEMM and the combine read ids / weights before their own waits, which cover
// only their direct predecessor, so they may launch only once every writer of those inputs is complete.
  if (GATED) asm volatile("griddepcontrol.wait;" ::: "memory");  // inputs may come from the previous kernel
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

// Routing (every CTA, from topk_ids): per local expert its pairs in ascending order, cut in passes of <= 8.
// warp w takes the 32-route chunks w and w + 8.
// Pass 1: per chunk, match_any leaders write each expert's count to cc_s[chunk][expert]. Barrier. Pass 2: every warp
// prefix-sums cc_s per expert (lane = expert) up to its chunks, scans the experts, and writes its own plist slice at
// off[e] + prefix[chunk][e] + rank in chunk: the same ascending per-expert order as the general routing path.
// Warp 0 writes the pass tables (EARLY: warp s % 8 writes pass s). Two barriers, no serial chain. Ballot routing:
// warps 0-3 ballot chunk w's masks into msk_s (lane e: expert e's mask), a barrier, every routing warp reads all 4
// (EARLY: every warp ballots all 4 chunks in registers, no barrier before the scan).
  if constexpr (BALLOT_ROUTING) {
    int id = -1, c = 0, pre = 0;
    uint32_t mw = 0;  // EARLY warps 4-7: unused (id -1)
    if constexpr (EARLY) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int ik = 32 * k + lane < P ? ids[32 * k + lane] - lo : -1;
        if (ik >= nloc) ik = -1;
        const uint32_t m = chunk_mask(ik, lane, nloc);
        const int n = __popc(m);
        c += n;
        if (k < warp) pre += n;
        if (k == warp) { id = ik; mw = m; }
      }
    } else {
      __shared__ uint32_t msk_s[4][32];
      if (warp < 4) {
        id = 32 * warp + lane < P ? ids[32 * warp + lane] - lo : -1;
        if (id >= nloc) id = -1;
        msk_s[warp][lane] = chunk_mask(id, lane, nloc);
      }

      __syncthreads();
      if (warp < 4) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int n = __popc(msk_s[k][lane]);
          c += n;
          if (k < warp) pre += n;
        }
        mw = msk_s[warp][lane];
      }
    }
    if (EARLY || warp < 4) {
      const int np = (c + 7) >> 3;
      int ic = c, inp = np;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int x = __shfl_up_sync(~0u, ic, d), y = __shfl_up_sync(~0u, inp, d);
        if (lane >= d) { ic += x; inp += y; }
      }
      const int o = ic - c, pb = inp - np;
      if (EARLY || warp == 0) {
        for (int sp = EARLY ? warp : 0; sp < np; sp += EARLY ? 8 : 1) {
          pe_s[pb + sp] = lane; po_s[pb + sp] = o + 8 * sp; pn_s[pb + sp] = min(8, c - 8 * sp);
        }
        if (!EARLY && lane == 31) npass_s = inp;
      }
      if constexpr (EARLY) { npr = __shfl_sync(~0u, inp, 31); pbr = pb; npl = np; }
      const int src = id & 31;
      const uint32_t mk2 = __shfl_sync(~0u, mw, src);
      const int base = __shfl_sync(~0u, o + pre, src);
      if (id >= 0) plist[base + __popc(mk2 & ((1u << lane) - 1))] = 32 * warp + lane;
    }
  } else {
    const int nch = (P + 31) >> 5;
    int idk[KCH];
    uint32_t mk[KCH];
#pragma unroll
    for (int k = 0; k < KCH; ++k) {
      const int ch = warp + 8 * k;
      idk[k] = -1; mk[k] = 0;
      if (ch < nch) {  // warp-uniform
        int id = ch * 32 + lane < P ? ids[ch * 32 + lane] - lo : -1;
        if (id >= nloc) id = -1;
        const uint32_t m = __match_any_sync(~0u, id);
        cc_s[ch][lane] = 0;
        __syncwarp();
        if (id >= 0 && lane == __ffs(m) - 1) cc_s[ch][id] = __popc(m);
        idk[k] = id; mk[k] = m;
      }
    }
    __syncthreads();
    {
      int c = 0, prek[KCH];
#pragma unroll
      for (int k = 0; k < KCH; ++k) prek[k] = 0;
      for (int ch = 0; ch < nch; ++ch) {
#pragma unroll
        for (int k = 0; k < KCH; ++k) if (ch == warp + 8 * k) prek[k] = c;
        c += cc_s[ch][lane];
      }
      const int np = (c + 7) >> 3;
      int ic = c, inp = np, o, pb, pm = 0;
      if constexpr (BATCH32) {  // passes of multi-pass experts (> 8 tokens) first, then the single-pass experts' passes
        int imp = np > 1 ? np : 0;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int x = __shfl_up_sync(~0u, ic, d), y = __shfl_up_sync(~0u, inp, d), z = __shfl_up_sync(~0u, imp, d);
          if (lane >= d) { ic += x; inp += y; imp += z; }
        }
        pm = __shfl_sync(~0u, imp, 31);
        const uint32_t one = __ballot_sync(~0u, np == 1);  // all lanes (inside a ternary it deadlocks on multi-pass)
        o = ic - c;
        pb = np > 1 ? imp - np : pm + __popc(one & ((1u << lane) - 1));
      } else {
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int x = __shfl_up_sync(~0u, ic, d), y = __shfl_up_sync(~0u, inp, d);
          if (lane >= d) { ic += x; inp += y; }
        }
        o = ic - c;
        pb = inp - np;
      }
      if (warp == 0) {
        for (int s = 0; s < np; ++s) {
          pe_s[pb + s] = lane; po_s[pb + s] = o + 8 * s; pn_s[pb + s] = min(8, c - 8 * s);
        }
        if (lane == 31) {
          npass_s = inp;
          if constexpr (BATCH32) pm_s = pm;
        }
      }
#pragma unroll
      for (int k = 0; k < KCH; ++k) {
        const int ch = warp + 8 * k;
        if (ch < nch) {  // warp-uniform
          const int id = idk[k];
          const int base = __shfl_sync(~0u, o + prek[k], id & 31);
          if (id >= 0) plist[base + __popc(mk[k] & ((1u << lane) - 1))] = ch * 32 + lane;
        }
      }
    }
  }
  if constexpr (!EARLY) __syncthreads();

// ---- CTA-aligned pass split (BATCH32 instances) ----
// What: each multi-pass pass gets exactly c CTAs with the same tile split [i T / c, (i + 1) T / c), so CTA i of every
//   pass of an expert streams the same weight tiles at the same slots: one DRAM read, the other passes' reads hit L2
//   (no CTA crosses a pass: one B load each). The single-pass passes (after them) share the other CTAs. c in {G /
//   npass, + 1}, whichever gives the shorter longest range. No multi-pass expert: the plain split. Items are
//   order-free. w2 (LONG_FIRST): each section's long ranges go to its low CTAs, which enter first.
  int i0, n;
// ---- CTA pair order ----
// What: with CTA_PAIR_ORDER (grid 264), CTA b takes work slot 2 (b % 132) + b / 132, so b and b + 132 (the pair one SM
//   receives under round-robin dispatch) run adjacent item ranges. A permutation of whole item ranges: every item runs
//   once, same math.
  const int npv = EARLY ? npr : npass_s;
  if (GATED && CTA_PAIR_ORDER) {
    // the even split [k T / 264, (k + 1) T / 264) has r = T mod 264 ranges of q + 1 items, spread through [0, T); the
    // CTAs of rank (b - 8) mod 264 below r take those long ranges in order and the others the short ones, so each SM's
    // older CTA holds its long range (the block scheduler puts CTAs 0-7 on SMs that later take another of the first 132
    // CTAs; the younger co-resident CTA runs each item slower) and the ranges keep their spread positions
    const unsigned tt = (unsigned)(npv * NTC), q = tt / 264u, r = tt - q * 264u,
        rb = blockIdx.x >= 8u ? blockIdx.x - 8u : blockIdx.x + 256u, lng = rb < r ? 1u : 0u,
        k = (lng ? (rb + 1u) * 264u - 1u : (rb - r) * 264u) / (lng ? r : 264u - r);
    i0 = (int)(k * q + k * r / 264u);
    n = (int)(q + lng);
  } else if (CTA_PAIR_ORDER) {
    // the pair's first CTA (b < 132, the older one on its SM) takes the longer of the pair's two adjacent ranges: the
    // younger co-resident CTA runs each item slower, so it gets the shorter one (same ranges, permuted)
    const unsigned s2 = 2u * (blockIdx.x % 132u), tt = (unsigned)(npv * NTC), a = s2 * tt / 264u,
        b = (s2 + 1u) * tt / 264u, c = (s2 + 2u) * tt / 264u;
    const bool older = blockIdx.x < 132u, longer2 = c - b > b - a;
    item_split_const<NTC, 264>(264, npv, 0, (int)(s2 + (older == longer2 ? 1u : 0u)), i0, n);
  } else if (BATCH32) item_split_const<NTC, BATCH32_GRID, !GATED>(BATCH32_GRID, npv, pm_s, blockIdx.x, i0, n);
  else if (gridDim.x == 264) item_split_const<NTC, 264>(264, npv, 0, blockIdx.x, i0, n);
  else item_split_const<NTC, 0>(gridDim.x, npv, 0, blockIdx.x, i0, n);
  constexpr int STAGE_U4 = (Q + 1) * 32, NQ = 8 / Q;
// ring base rounded up to 1 KB, so each warp-wide 512 B copy group covers whole 128 B lines.
  const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(ring_smem);
  uint4* ring = ring_smem + (((raw_s + 1023u) & ~1023u) - raw_s) / 16 + warp * S * STAGE_U4 + lane;
  if constexpr (SCALE6) {
// fixed-quarter issue (6-bit scale / (Q 4, S 3) only): the in-loop issue at quarter qq always issues quarter qq of the
// next item (the prologue runs exactly one item ahead), so the quarter is a compile-time constant: one LDGSTS group
// per quarter with immediate offsets, the scale copy in quarter 0, one cs / sa bump and one count per item. The ring
// is addressed by one running u32 byte offset; the consume stage is the issue stage after its increment.
    static_assert(Q == 4 && S == 3 && NQ == 2, "single-offset ring loop: (Q 4, S 3) ring");
    constexpr uint32_t SB = STAGE_U4 * 16;  // 2560 B per stage (per warp)
    const uint32_t rb = (uint32_t)__cvta_generic_to_shared(ring);  // this lane's slot in stage 0
    int ips = i0 / NTC, itile = i0 - ips * NTC, ileft = n;
    const uint4* cs = nullptr;
    const char* sa = nullptr;
    const char* sa2 = nullptr;  // 4-bit scale bank: running sa + sbo
    // the 4-byte escape word, rel. to sa
    const int sbo = 256 + 4 * (lane >> 1) - 8 * lane;
    auto rebase = [&](int e) {  // e: the local expert of pass ips
      const size_t tb = (size_t)(lo + e) * NTC + itile;
      cs = codes + (tb * K64_BLOCKS_PER_ROW + warp * 8) * 32 + lane;
      // 4-bit scale bank: 288 B
      if constexpr (SCALE4) sa = reinterpret_cast<const char*>(scale4_bank) + (tb * 8 + warp) * 288 + lane * 8;
      // 6-bit scale: 384 B per tile-warp, copied in 16 B pieces (lanes 0-23)
      else sa = reinterpret_cast<const char*>(scales) + (tb * 8 + warp) * 384 + lane * 16;
      if constexpr (SCALE4) sa2 = sa + sbo;
    };
    // EARLY: lane e owns passes [pbr, pbr + npl), so the lane holding ips is pe_s[ips]
    if (ileft > 0) rebase(EARLY ? __ffs(__ballot_sync(~0u, pbr <= ips && ips < pbr + npl)) - 1 : pe_s[ips]);
    uint32_t icur = rb;  // per-lane address of the stage the next issue writes (no uniform offset for ptxas to fold)
    uint32_t ring_base = rb;  // the ring-wrap target (CTA_PAIR_ORDER: pinned in a register for the item loop, below)
    auto issue = [&](auto QQ) {
      constexpr int qq = decltype(QQ)::value;
      if (ileft > 0) {
        const uint32_t d = icur;
#pragma unroll
        // code copies evict_first
        for (int u = 0; u < Q; ++u) cp_async16_u32<true>(d + u * 512, cs + qq * Q * 32 + u * 32, pol);
        if constexpr (qq == 0) {  // 6-bit scale: the item's 12 B of scale fields, once per item
          // packed record (stage base = d - 16 lane), the global record's layout: 8 B fields at lane * 8, 4 B fields at
          // 256 + lane * 4; one 16 B copy per lane, lanes 24-31 zero-fill the unused slot tail (src-size 0, no read);
          // BATCH32: evict_first as the code copies
          if constexpr (!SCALE4) {
            if constexpr (BATCH32)
              asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                           ::"r"(d + Q * 512), "l"(sa), "r"(lane < 24 ? 16 : 0), "l"(pol) : "memory");
            else
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                           ::"r"(d + Q * 512), "l"(sa), "r"(lane < 24 ? 16 : 0) : "memory");
          } else {
            cp_async_small_u32<8, false>(d + Q * 512, sa, pol);
            if constexpr (BALLOT_ROUTING)
              asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                           ::"r"(d + Q * 512 + 8), "l"(sa2), "r"(lane < 16 ? 4 : 0) : "memory");
            else if (lane < 16) cp_async_small_u32<4, false>(d + Q * 512 + 8, sa2, pol);
          }
        }
        if constexpr (qq == NQ - 1) {
          if constexpr (BATCH32) {  // step every item; a pass change rebases over the step
            cs += K64_BLOCKS_PER_ROW * 32; sa += 8 * 384;
            if (++itile == NTC) { itile = 0; ++ips; if (ileft > 1) rebase(pe_s[ips]); }
          } else if (++itile == NTC) {
            itile = 0; ++ips; if (ileft > 1) rebase(pe_s[ips]);
          } else {
            cs += K64_BLOCKS_PER_ROW * 32; sa += 8 * (SCALE4 ? 288 : 384); if constexpr (SCALE4) sa2 += 8 * 288;
          }
        }
      }
      if constexpr (qq == NQ - 1) --ileft;  // <= 0: nothing left to issue
      icur = icur == ring_base + 2 * SB ? ring_base : icur + SB;
      asm volatile("cp.async.commit_group;\n" ::);
    };
    issue(std::integral_constant<int, 0>{});
    if constexpr (EARLY) __syncthreads();  // routing tables and plist complete (quarter 1's pass change, the item loop)
    issue(std::integral_constant<int, 1>{});
// B reads A's output: weights are already in flight, now wait for A (no-op without PDL).
    if (!GATED) asm volatile("griddepcontrol.wait;" ::: "memory");

    int ps = i0 / NTC, tile = i0 - ps * NTC - 1;
    uint4 xv[16];
    // the ballot-routing 4-bit scale instances; the others take the unpaired arms
    constexpr bool BALLOT_SCALE4 = SCALE4 && BALLOT_ROUTING;
    // paired-slot epilogue: the BALLOT_SCALE4 instances and the BATCH32 instances
    constexpr bool PAIRED_REDUCE = BALLOT_SCALE4 || BATCH32;
  // codes from the two-word code bank: the BALLOT_SCALE4 instances and the BATCH32 instances
  constexpr bool TWO_WORD = BALLOT_SCALE4 || BATCH32;
    // in a register so the expand is one LOP3 (a & m) | c
    const uint32_t expand_bias = BALLOT_SCALE4 ? opaque_u32(0x80808080u) : 0x80808080u;
    const uint32_t esh = (lane & 1) * 16;  // this lane's half of the escape word
    int red_offset = 8 * 32 * 4;  // red buffer offset, toggled per item
// per-pass epilogue values hoisted to the pass change; red addressed from a per-thread base.
    int pn = 0, pob = 0;
    // CTA_PAIR_ORDER epilogue: this thread's output pair p for the pass (-1: none), read at the pass change
    int epi_pair = -1;
    float sclp = 0.f;
    const int l2e = tid >> 1, cce = tid & 1;
// ---- Pinned red bases ----
// What: the red write / read bases are u32 shared addresses pinned in registers by an empty asm across the item loop
//   (every instance, BATCH32 included), so no item rebuilds the red window (S2UR SR_CgaCtaId / ULEA / UIADD3). Same
//   addresses.
    uint32_t redws = (uint32_t)__cvta_generic_to_shared(&red[0][warp][lane][0]);
    // paired-slot epilogue: (cc, cc + 2) adjacent
    uint32_t redrs = (uint32_t)__cvta_generic_to_shared(&red[0][0][l2e & 31][PAIRED_REDUCE ? 2 * cce : cce]);
    asm volatile("" : "+r"(redws));
    asm volatile("" : "+r"(redrs));
    // ring base held in a register: no per-item rebuild
    if constexpr (CTA_PAIR_ORDER) asm volatile("" : "+r"(ring_base));
    auto pass_setup = [&]() {  // B operand: this warp's K slice of the pass's (<= 8) token rows, column g
      pn = pn_s[ps]; pob = po_s[ps];
      if (tid < 64) sclp = gs[lo + pe_s[ps]] * 128.f;
      if constexpr (CTA_PAIR_ORDER || BATCH32) epi_pair = tid < 64 && (tid & 7) < pn ? plist[pob + (tid & 7)] : -1;
      const int c = g < pn ? plist[pob + g] : -1;
      if (c >= 0) load_x_slice(xv, src + (size_t)(GATED ? c >> 3 : c) * HIDDEN_DIM, warp, t);
      else zero_x_slice(xv);
    };
    if (n > 0) pass_setup();  // the first item's pass
    for (int it = 0; it < n; ++it) {
      if (++tile == NTC) { tile = 0; ++ps; pass_setup(); }
      float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
      uint32_t w0 = 0, w1 = 0, w2 = 0;
      uint32_t sb0 = 0, sb1 = 0, sb2 = 0, sb3 = 0;  // 4-bit scale bank: the lane's 16 E5M3 scale bytes
      auto quarter = [&](auto QQ) {
        constexpr int qq = decltype(QQ)::value;
        issue(QQ);
        asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 1) : "memory");
        const uint32_t st = icur;
        if constexpr (qq == 0) {
          uint4 sv;
          if constexpr (!SCALE4) {  // read the packed record back
            __syncwarp();  // the record's bytes come from other lanes' cp.async
            asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(sv.x), "=r"(sv.y) : "r"(st + Q * 512 - 8 * lane)
                         : "memory");
            asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sv.z) : "r"(st + Q * 512 + 256 - 12 * lane) : "memory");
            sv.w = 0;
          } else {
            sv = ld_shared_v4(st + Q * 512);
          }
          if constexpr (SCALE4) {  // 4-bit scale bank: expand, patch the escapes in smem, read back
            const uint32_t ent = BALLOT_SCALE4 ? (sv.z >> esh) & 0xFFFFu : (lane & 1) ? (sv.z >> 16) : (sv.z & 0xFFFFu);
            auto flagged_copy = [&]() {  // flagged tile-warp: its 6-bit scale copy (rare)
              const char* s6 = reinterpret_cast<const char*>(scales)
                  + (((size_t)(lo + pe_s[ps]) * NTC + tile) * 8 + warp) * 384;
              const uint2 a6 = __ldg(reinterpret_cast<const uint2*>(s6 + lane * 8));
              const uint32_t c6 = __ldg(reinterpret_cast<const uint32_t*>(s6 + 256 + lane * 4));
              sb0 = scale4_word(0, a6.x, a6.y, c6); sb1 = scale4_word(1, a6.x, a6.y, c6);
              sb2 = scale4_word(2, a6.x, a6.y, c6); sb3 = scale4_word(3, a6.x, a6.y, c6);
            };
            auto window_patch = [&]() {
              const uint32_t sl = st + Q * 512;
              if constexpr (BALLOT_SCALE4) {
                uint32_t e0, e1, e2, e3;  // (a & 0x0F0F0F0F) | expand_bias = lop3 0xEA
                asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(e0) : "r"(sv.x), "r"(expand_bias));
                asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(e1) : "r"(sv.x >> 4), "r"(expand_bias));
                asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(e2) : "r"(sv.y), "r"(expand_bias));
                asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(e3) : "r"(sv.y >> 4), "r"(expand_bias));
                asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(sl), "r"(e0), "r"(e1), "r"(e2), "r"(e3)
                             : "memory");
              } else {
                asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                             ::"r"(sl), "r"((sv.x & 0x0F0F0F0Fu) | 0x80808080u),
                             "r"(((sv.x >> 4) & 0x0F0F0F0Fu) | 0x80808080u), "r"((sv.y & 0x0F0F0F0Fu) | 0x80808080u),
                             "r"(((sv.y >> 4) & 0x0F0F0F0Fu) | 0x80808080u) : "memory");
              }
              __syncwarp();
              // patch positions: ent < 0xFFFE (0xFFFF: none; 0xFFFE: flagged tile-warp, CTA_PAIR_ORDER patches before
              // its test)
              if (lane < 16 && (CTA_PAIR_ORDER ? ent < 0xFFFEu : ent != 0xFFFFu))
                asm volatile("st.shared.u8 [%0], %1;" ::"r"(sl - 16 * lane + (ent >> 7)), "r"((ent & 127u) + 64u)
                             : "memory");
              __syncwarp();
              const uint4 pv = ld_shared_v4(sl);
              sb0 = pv.x; sb1 = pv.y; sb2 = pv.z; sb3 = pv.w;
            };
            // CTA_PAIR_ORDER: window, patch and read-back first, the flagged test after them (off the window's smem
            // chain)
            if constexpr (CTA_PAIR_ORDER) {
              window_patch();
              if (__any_sync(~0u, lane < 16 && ent == 0xFFFEu)) flagged_copy();
            } else if (__any_sync(~0u, lane < 16 && ent == 0xFFFEu)) {
              flagged_copy();
            } else {
              window_patch();
            }
          } else {
            w0 = sv.x; w1 = sv.y; w2 = sv.z;
          }
        }
#pragma unroll
        for (int uu = 0; uu < Q; ++uu) {
          const int u = qq * Q + uu;
          uint32_t sg, sg8;
          if constexpr (SCALE4) {
            const uint32_t bw = (u >> 1) == 0 ? sb0 : (u >> 1) == 1 ? sb1 : (u >> 1) == 2 ? sb2 : sb3;
            if (u & 1) scale_pair_e5m3<1>(bw, sg, sg8); else scale_pair_e5m3<0>(bw, sg, sg8);
          } else {
            broadcast_halves(scale6_pair(u, w0, w1, w2), sg, sg8);
          }
          // two-word code bank (prepare: _mma_two_word_bank): one decode_word_pair per word pair
          if constexpr (TWO_WORD) {
            const uint4 cw = ld_shared_v4(st + uu * 512);
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
              uint32_t a[4], b[4];
              decode_word_pair(pick(cw, 2 * jp), pick(cw, 2 * jp + 1), sg, sg8, sg, sg8, a, b);
              const uint4& xw = xv[2 * u + jp];
              mma_m16n8k16(acc, a, xw.x, xw.y);  // acc and acc2 get the same MMAs in the same order as mma_code_words()
              mma_m16n8k16(acc2, b, xw.z, xw.w);
            }
          } else {
            mma_code_words(ld_shared_v4(st + uu * 512), sg, sg8, xv, u, acc, acc2);
          }
        }
      };
      quarter(std::integral_constant<int, 0>{});
      quarter(std::integral_constant<int, 1>{});
      const int rofs = BALLOT_SCALE4 ? (red_offset ^= 8 * 32 * 4) : (it & 1) * (8 * 32 * 4);
      if constexpr (PAIRED_REDUCE)  // paired-slot epilogue: (v0, v2, v1, v3)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                     ::"r"(redws + rofs * 4), "f"(acc[0] + acc2[0]), "f"(acc[2] + acc2[2]),
                     "f"(acc[1] + acc2[1]), "f"(acc[3] + acc2[3]) : "memory");
      else
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                     ::"r"(redws + rofs * 4), "f"(acc[0] + acc2[0]), "f"(acc[1] + acc2[1]),
                     "f"(acc[2] + acc2[2]), "f"(acc[3] + acc2[3]) : "memory");
      __syncthreads();
      // paired-slot epilogue: LDS.64 pairs, reduce seeded with warp 0 (no 0.f + : partials are never -0)
      if constexpr (PAIRED_REDUCE) {
        if (CTA_PAIR_ORDER || BATCH32 ? epi_pair >= 0 : tid < 64 && (tid & 7) < pn) {
          // same addressing as the general form
          const int p = CTA_PAIR_ORDER || BATCH32 ? epi_pair : plist[pob + (tid & 7)], g2 = l2e >> 2;
          const float2 v0 = ld_shared_f32x2(redrs + rofs * 4);
          float s0 = v0.x, s1 = v0.y;
#pragma unroll
          for (int w = 1; w < 8; ++w) {
            const float2 v = ld_shared_f32x2(redrs + rofs * 4 + w * 512); s0 += v.x; s1 += v.y;
          }
          const float sc = sclp;
          store_gemm_pair<GATED>(out, p, tile, g2, s0, s1, sc);
        }
      } else if (tid < 64) {
        const int g2 = l2e >> 2, col = tid & 7;  // tid < 64: 2 ((tid >> 1) & 3) + (tid & 1) == tid & 7
        if (col < pn) {
          const int p = plist[pob + col];
          const uint32_t ra = redrs + rofs * 4;  // unpaired instances: pinned red base, sum from 0.f in warp order
          float s0 = 0.f, s1 = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) { s0 += ld_shared_f32(ra + w * 512); s1 += ld_shared_f32(ra + w * 512 + 8); }
          const float sc = sclp;
          store_gemm_pair<GATED>(out, p, tile, g2, s0, s1, sc);
        }
      }
    }
  } else {
// Issue side: (pass, tile, quarter, ring stage) advanced incrementally.
// pointer bump. Tiles of a pass are contiguous (codes +K64_BLOCKS_PER_ROW*32 uint4, scales +8*32 uint4 per tile), so
// the base is rebuilt from pe_s only when the pass changes.
    int ips = i0 / NTC, itile = i0 - ips * NTC, iq = 0, istage = 0, left = n * NQ;
    const uint4* cs = nullptr;
    const char* sc = nullptr;
    auto rebase = [&]() {
      const size_t tb = (size_t)(lo + pe_s[ips]) * NTC + itile;
      cs = codes + (tb * K64_BLOCKS_PER_ROW + warp * 8) * 32 + lane;
      sc = reinterpret_cast<const char*>(scales + (tb * 8 + warp) * 32 + lane);
    };
    if (left > 0) rebase();
    auto issue = [&]() {
      if (left > 0) {
        uint4* d = ring + istage * STAGE_U4;
#pragma unroll
        for (int u = 0; u < Q; ++u)
          cp_async16_u32<false>((uint32_t)__cvta_generic_to_shared(d + u * 32), cs + u * 32, pol);
        cp_async_small_u32<2 * Q, false>((uint32_t)__cvta_generic_to_shared(d + Q * 32), sc, pol);
        sc += 2 * Q;
        --left;
        cs += Q * 32;
        if (++iq == NQ) {
          iq = 0;
          if (++itile == NTC) { itile = 0; ++ips; if (left > 0) rebase(); }
          else { cs += (K64_BLOCKS_PER_ROW - 8) * 32; sc += 8 * 32 * 16 - 16; }
        }
        if (++istage == S) istage = 0;
      }
      asm volatile("cp.async.commit_group;\n" ::);
    };
#pragma unroll
    for (int s = 0; s < S - 1; ++s) issue();
// B reads A's output: weights are already in flight, now wait for A (no-op without PDL).
    if (!GATED) asm volatile("griddepcontrol.wait;" ::: "memory");

    int cur = -1, ps = i0 / NTC, tile = i0 - ps * NTC - 1, stage = S - 1;
    uint4 xv[16];
    for (int it = 0; it < n; ++it) {
      if (++tile == NTC) { tile = 0; ++ps; }
      if (ps != cur) {  // B operand: this warp's K slice of the pass's (<= 8) token rows, column g
        cur = ps;
        const int c = g < pn_s[ps] ? plist[po_s[ps] + g] : -1;
        if (c >= 0) load_x_slice(xv, src + (size_t)(GATED ? c >> 3 : c) * HIDDEN_DIM, warp, t);
        else zero_x_slice(xv);
      }
      float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int qq = 0; qq < NQ; ++qq) {
        issue();
        if (++stage == S) stage = 0;
        asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 1) : "memory");
        const uint4* st = ring + stage * STAGE_U4;
        const uint4 sv8 = st[Q * 32];
#pragma unroll
        for (int uu = 0; uu < Q; ++uu) {
          const int u = qq * Q + uu;
          uint32_t sg, sg8;
          if (uu & 1) scale_pair_e5m3<1>(pick(sv8, uu >> 1), sg, sg8);
          else scale_pair_e5m3<0>(pick(sv8, uu >> 1), sg, sg8);
          mma_code_words(st[uu * 32], sg, sg8, xv, u, acc, acc2);
        }
      }
      *reinterpret_cast<float4*>(&red[it & 1][warp][lane][0]) =
          make_float4(acc[0] + acc2[0], acc[1] + acc2[1], acc[2] + acc2[2], acc[3] + acc2[3]);
      __syncthreads();
      if (tid < 64) {
        const int l2 = tid >> 1, cc = tid & 1, g2 = l2 >> 2, col = 2 * (l2 & 3) + cc;
        if (col < pn_s[ps]) {
          const int p = plist[po_s[ps] + col];
          float s0 = 0.f, s1 = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) { s0 += red[it & 1][w][l2][cc]; s1 += red[it & 1][w][l2][cc + 2]; }
          const float sc = gs[lo + pe_s[ps]] * 128.f;
          store_gemm_pair<GATED>(out, p, tile, g2, s0, s1, sc);
        }
      }
    }
  }
}

"""


# stage 1b: expert_gemm_kernel host entries (configure, launch, expert_gemm, expert_gemm_ballot)
CUDA_GEMM_HOST = r"""constexpr int GEMM_SMEM_BYTES = 8 * GEMM_RING_STAGES * (GEMM_RING_Q + 1) * 32 * 16 + 1024;

template <bool GATED, int MAX_ROUTES, bool SCALE6, bool BALLOT_ROUTING = false, bool SCALE4 = false,
          bool BATCH32 = false, bool CTA_PAIR_ORDER = false>
static void configure_expert_gemm() {  // setup(): this instance's dynamic shared memory limit
  check_cuda(cudaFuncSetAttribute(expert_gemm_kernel<GATED, MAX_ROUTES, SCALE6, BALLOT_ROUTING, SCALE4, BATCH32,
                       CTA_PAIR_ORDER>, cudaFuncAttributeMaxDynamicSharedMemorySize, GEMM_SMEM_BYTES),
                       __PRETTY_FUNCTION__);
}

// One PDL launch configuration: grid x block threads, dynamic smem bytes, programmatic stream serialization and, with
// cluster > 0, a 1-D thread-block cluster of that size. cfg.attrs points into the object, so it is neither copied nor
// moved.
struct PdlLaunch {
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[2];
  PdlLaunch(unsigned grid, unsigned block, int smem = 0, unsigned cluster = 0) {
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 1;
    if (cluster) {
      attr[1].id = cudaLaunchAttributeClusterDimension;
      attr[1].val.clusterDim.x = cluster;
      attr[1].val.clusterDim.y = 1;
      attr[1].val.clusterDim.z = 1;
      cfg.numAttrs = 2;
    }
    cfg.attrs = attr;
  }
  PdlLaunch(const PdlLaunch&) = delete;
  PdlLaunch& operator=(const PdlLaunch&) = delete;
  // the launch, checked (what: the kernel or launcher instance)
  template <typename... Params, typename... Args>
  void run(const char* what, void (*kernel)(Params...), Args&&... args) {
    check_cuda(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...), what);
  }
};

template <bool GATED, int MAX_ROUTES, bool SCALE6, bool BALLOT_ROUTING = false, bool SCALE4 = false,
          bool BATCH32 = false, bool CTA_PAIR_ORDER = false>
static void launch_expert_gemm(torch::Tensor& src, torch::Tensor& ids, int lo, int nloc, torch::Tensor& codes,
                torch::Tensor& scales, torch::Tensor& gs, torch::Tensor& out, int grid,
                const uint4* scale4_bank = nullptr) {
  // BATCH32: 2-CTA clusters (cluster unused in the kernel) so CTA b shares its SM with CTA b + 132
  PdlLaunch launch(grid, 256, GEMM_SMEM_BYTES, BATCH32 ? 2 : 0);
  launch.run(__PRETTY_FUNCTION__,
                     expert_gemm_kernel<GATED, MAX_ROUTES, SCALE6, BALLOT_ROUTING, SCALE4, BATCH32, CTA_PAIR_ORDER>,
                     (const __nv_bfloat16*)src.data_ptr(), (const int*)ids.data_ptr<int>(), (int)ids.numel(), lo, nloc,
                     (const uint4*)codes.data_ptr(), (const uint4*)scales.data_ptr(),
                     (const float*)gs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), scale4_bank);
}

// scale6 / scale4 / batch32 / max_routes (expert_gemm) and cta_pair_order (expert_gemm_ballot): the Route fields of the
// same names.
void expert_gemm(torch::Tensor src, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor codes,
        torch::Tensor scales, torch::Tensor gs, torch::Tensor out, int64_t gated, int64_t grid, bool scale6,
        torch::Tensor scale4_bank, bool scale4, bool batch32, int64_t max_routes) {
  const uint4* s4 = scale4 ? (const uint4*)scale4_bank.data_ptr() : nullptr;
  TORCH_CHECK(!batch32
              || (ids.numel() == BATCH32_PAIRS && nloc == BATCH32_LOCAL_EXPERTS && grid == BATCH32_GRID && !scale4
                  && max_routes == 256),
              "expert_gemm_kernel BATCH32 instances: 256 routes, 32 local experts, grid 264, no 4-bit scales");
  TORCH_CHECK(!scale4 || scale6, "4-bit scale bank: 6-bit layout instances only");
  TORCH_CHECK((max_routes == 256 || max_routes == 512) && ids.numel() <= max_routes,
              "expert_gemm_kernel route capacity: 256 or 512");
  TORCH_CHECK(nloc <= BANK_EXPERTS && src.size(-1) == HIDDEN_DIM && out.size(-1) == HIDDEN_DIM);
  TORCH_CHECK(src.is_contiguous() && ids.is_contiguous() && codes.is_contiguous() && scales.is_contiguous()
              && out.is_contiguous());
  TORCH_CHECK(((uintptr_t)src.data_ptr() | (uintptr_t)codes.data_ptr() | (uintptr_t)scales.data_ptr()) % 16 == 0);
  const int ntiles = codes.size(1);
// (Q 4, S 3) ring, 2 CTAs/SM.
#define LAUNCH_GEMM_FORMS(G, R) \
  if (R == 256 && batch32) \
    launch_expert_gemm<G, 256, true, false, false, true>(src, ids, lo, nloc, codes, scales, gs, out, grid); \
  else if (scale4) launch_expert_gemm<G, R, true, false, true>(src, ids, lo, nloc, codes, scales, gs, out, grid, s4); \
  else if (scale6) launch_expert_gemm<G, R, true>(src, ids, lo, nloc, codes, scales, gs, out, grid); \
  else launch_expert_gemm<G, R, false>(src, ids, lo, nloc, codes, scales, gs, out, grid);
  if (max_routes == 512) { if (gated) { LAUNCH_GEMM_FORMS(true, 512) } else { LAUNCH_GEMM_FORMS(false, 512) } }
  else if (gated) { LAUNCH_GEMM_FORMS(true, 256) } else { LAUNCH_GEMM_FORMS(false, 256) }
#undef LAUNCH_GEMM_FORMS
}

// the P <= 128 ballot-routing instantiations (6-bit scales, no evict_first on scales).
void expert_gemm_ballot(torch::Tensor src, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor codes,
          torch::Tensor scales, torch::Tensor gs, torch::Tensor out, int64_t gated, int64_t grid,
          torch::Tensor scale4_bank, bool scale4, bool cta_pair_order) {
  const uint4* s4 = scale4 ? (const uint4*)scale4_bank.data_ptr() : nullptr;
  TORCH_CHECK(ids.numel() <= 128 && nloc <= 32 && src.size(-1) == HIDDEN_DIM && out.size(-1) == HIDDEN_DIM);
  TORCH_CHECK(!cta_pair_order
              || (scale4 && ids.numel() == PAIR_ORDER_PAIRS && nloc == BANK_EXPERTS && grid == 264),
              "CTA pair order: 4-bit scale bank instances, 128 routes, 32 local experts, grid 264");
  TORCH_CHECK(src.is_contiguous() && ids.is_contiguous() && codes.is_contiguous() && scales.is_contiguous()
              && out.is_contiguous());
  TORCH_CHECK(((uintptr_t)src.data_ptr() | (uintptr_t)codes.data_ptr() | (uintptr_t)scales.data_ptr()) % 16 == 0);
  if (cta_pair_order && gated)
    launch_expert_gemm<true, 256, true, true, true, false, true>(src, ids, lo, nloc, codes, scales, gs, out, grid, s4);
  else if (cta_pair_order)
    launch_expert_gemm<false, 256, true, true, true, false, true>(src, ids, lo, nloc, codes, scales, gs, out, grid, s4);
  else if (scale4 && gated)
    launch_expert_gemm<true, 256, true, true, true>(src, ids, lo, nloc, codes, scales, gs, out, grid, s4);
  else if (scale4)
    launch_expert_gemm<false, 256, true, true, true>(src, ids, lo, nloc, codes, scales, gs, out, grid, s4);
  else if (gated) launch_expert_gemm<true, 256, true, true>(src, ids, lo, nloc, codes, scales, gs, out, grid);
  else launch_expert_gemm<false, 256, true, true>(src, ids, lo, nloc, codes, scales, gs, out, grid);
}

"""


# ==================== Stage 2: route_gather_kernel (bs 48-512) ====================
# The route table rt (passes of <= 64 rows per expert, <= 104 on the 104-row cut routes) and x gathered in pass order
# (header in CUDA_ROUTE).

ROUTE_HEADER_INTS = 322  # route table (int32, ROUTE_* in the CUDA source): pass header ints + 1 pad (ROUTE_PAIR_LIST)
ROUTE_MAX_PASSES = 128  # CUDA MAX_PASSES
ROUTE_TABLE_INTS = (ROUTE_HEADER_INTS + MAX_PAIRS  # pass header, pair list
                    + 2 + BANK_EXPERTS  # the two GEMMs' work counters, per-expert w13 completion counters
                    + 2  # xg pointer
                    + MAX_PAIRS  # pair -> side row map
                    + 2 + 4 * 5 + 1)  # 16 B pad, the wide kernel's 5 self-start records, its pass / hot-pass counts


def run_route_gather(x, ids, lo, nloc, route, state):
    """route_gather_kernel: (route_table int32 [ROUTE_TABLE_INTS], x_gathered: x in pass order, bf16 [rows, H])."""
    P = ids.numel()
    route_table = torch.empty((ROUTE_TABLE_INTS + (BIG_PAIRS - MAX_PAIRS if route.big_pairs else 0),),
                              dtype=torch.int32, device=x.device)  # BIG_PAIRS: pair list + ROUTE_BIG_SHIFT
    rows = P + 16 * (33 + P // 64) if route.tiled else P  # tiled image: <= P + 15 rows per pass
    x_gathered = torch.empty((rows, x.shape[1]), dtype=torch.bfloat16, device=x.device)
    state["ext"].route_gather(ids, lo, nloc, route_table, x, x_gathered, state["num_sms"], route.tiled,
                              route.exact_pairs, route.kpair, route.wide_rows, route.fanout_gather, route.big_pairs)
    return route_table, x_gathered


# stage 2: wg path constants, K-pair transpose, route_gather_kernel
CUDA_ROUTE = r"""// lint: ok W11 the one dynamic shared array here (big_pairs_s: the BIG_PAIRS route_gather_kernel's loc
// / pl_s shorts) takes plain 2 B loads and stores, no cp.async / TMA
// ---- wg path: RS-wgmma, bs >= 48 ----
// Passes of <= 64 rows. Items with N <= 32 use k256 stages (2 repack blocks: 16 KB codes + 2 KB scales -> 4 KB bf16x2
// in place; B 4 x 4 KB regions), so each mbarrier wait / descriptor base / address step covers two k128 blocks; items
// with N 48 / 64 use k128 stages (B 2 x 8 KB regions). Both fit the 36 KB slot.
constexpr int PASS_MAX_ROWS = 64, K128_CHUNKS = 32, K256_CHUNKS = 16, STAGE_BYTES = 36864, RING_STAGES = 3, BREG = 4096;
constexpr int B_OFF = 0, C_OFF = 16384, S_OFF = 32768, P_OFF = 32768, PAIR_BLOB_BYTES = 18432;  // pair blob bytes
// raw scales (E5M3 bytes or 6-bit fields) land in P, converted in place
static_assert(S_OFF == C_OFF + 16384, "a big stage's codes + scales are contiguous in smem");
// 6-bit wg scales: 6-bit scale bytes per k128 block; 6-bit pair blob (17920)
// K-pair: + both k128 records (19456)
constexpr int SCALE6_STAGE_BYTES = 768, PAIR_BLOB6_BYTES = 16384 + 2 * SCALE6_STAGE_BYTES,
    PAIR_BLOB_KPAIR_BYTES = PAIR_BLOB6_BYTES + 2 * SCALE6_STAGE_BYTES;
static_assert(PAIR_BLOB6_BYTES == 17920 && SCALE6_STAGE_BYTES % 16 == 0 && PAIR_BLOB6_BYTES % 16 == 0,
              "6-bit scales: bulk-copy sizes / offsets 16-B aligned");

// 104-row cut hot k128 stage (expert_gemm_persistent_wide_kernel only): B halves at 0 / WIDE_B_OFF (104 rows x 128 B
// each), codes at WIDE_CODES_OFF, raw scales at WIDE_SCALES_OFF converted in place to one 2 KB prep block. Item flag in
// meta: WIDE_STAGE_BIT (sentinel stays negative).
constexpr int WIDE_PASS_ROWS = 104, WIDE_B_OFF = 13312, WIDE_CODES_OFF = 26624, WIDE_SCALES_OFF = 34816,
    WIDE_STAGE_BIT = 1 << 30;
static_assert(WIDE_B_OFF == WIDE_PASS_ROWS * 128 && WIDE_CODES_OFF == 2 * WIDE_B_OFF
              && WIDE_SCALES_OFF == WIDE_CODES_OFF + 8192 && WIDE_SCALES_OFF + 2048 == STAGE_BYTES
              && WIDE_B_OFF % 1024 == 0 && WIDE_CODES_OFF % 1024 == 0 && WIDE_SCALES_OFF % 1024 == 0,
              "104-row cut: exact-fit slot, 1 KB-aligned regions");

// ---- K-pair: per-thread scale ownership ----
// What: the wg bank is K-pair transposed, so every consumer thread owns the scale fields of its own k positions and
//   decodes them from a per-thread record, so these instances run no converter warp. route_gather_kernel transposes x
//   to match (this helper). KPAIR_TRANSPOSED in names below means this form.
// K-pair: the 4x8 word transpose of one 128 B chunk across its 8 lanes. Lane c holds physical uint4 c and returns
// logical uint4 c of the k64 block = chunk words 8m + c (m = 0..3: word c & 3 of physical uint4s 2m + (c >> 2)). ts =
// the group's 40-word row (stride 40: STS.128 phases and LDS.32 rounds bank-conflict-free); whole warps only (callers'
// loops are warp-uniform).
__device__ __forceinline__ uint4 kpair_transpose_chunk(uint32_t* ts, uint4 v, int c) {
  *reinterpret_cast<uint4*>(ts + 4 * c) = v;
  __syncwarp();
  const uint4 o = make_uint4(ts[c], ts[8 + c], ts[16 + c], ts[24 + c]);
  __syncwarp();  // WAR: the next chunk's STS.128
  return o;
}

// 104-row cut queue bucket of a pass of nb 16-row blocks: min(nb, 5) (5 = hot, 65..104 rows); hot_first_order<true>
// runs buckets 5 .. 1, each in pass order
__device__ __forceinline__ int wide_queue_bucket(int nb) { return min(nb, 5); }

// the record of pass p: e = its expert, npe = e's pass count, po / pn = its pair offset / rows, bb = 16-row blocks of
// the passes before p
__device__ __forceinline__ int4 ordinal_record(int e, int npe, int po, int pn, int bb) {
  return make_int4(e | (npe << 8), po, pn, 64 * bb);
}

// The wide kernel's self-start records (one warp, lane = local expert with cnt pairs): the ordinal records
// pack_ordinal_records builds for queue ordinals 0 .. WIDE_FIRST_ORDS - 1, then npass | hot << 8.
template <int CUT>
__device__ __forceinline__ void write_first_ordinals(int* __restrict__ rt, int lane, int cnt) {
  constexpr int CB = (CUT + 15) >> 4;
  const int f = cnt / CUT, r = cnt - f * CUT, br = r ? wide_queue_bucket((r + 15) >> 4) : 0;
  // per-bucket pass counts, bucket b in 6 bits at 6 (5 - b); pairs (bits 0-11) and row blocks (bits 12-) of the expert
  const int own = f + (r ? 1 << 6 * (5 - br) : 0), pk = cnt | (CB * f + ((r + 15) >> 4)) << 12;
  int sc = own, sp = pk;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(~0u, sc, o), v = __shfl_up_sync(~0u, sp, o);
    if (lane >= o) { sc += u; sp += v; }
  }
  const int tot = __shfl_sync(~0u, sc, 31), ex = sc - own, base = (sp - pk) & 0xfff, tb0 = (sp - pk) >> 12;
  const int h = own & 63, oh = ex & 63;  // the expert's hot passes (its first CUT-row ones) and the first one's ordinal
  int orm = -1;  // ordinal of a last pass in bucket br < 5: the buckets above it, then its rank in br
  if (br > 0 && br < 5) {
    orm = (ex >> 6 * (5 - br)) & 63;
    for (int b = 5; b > br; --b) orm += (tot >> 6 * (5 - b)) & 63;
  }
#pragma unroll
  for (int j = 0; j < WIDE_FIRST_ORDS; ++j) {
    const int q = j >= oh && j < oh + h ? j - oh : j == orm ? f : -1;
    if (q >= 0)
      reinterpret_cast<int4*>(rt + ROUTE_FIRST_ORDS)[j] =
          ordinal_record(lane, f + (r > 0), base + q * CUT, min(CUT, cnt - q * CUT), tb0 + CB * q);
  }
  if (lane == 0) {
    int n = 0;
#pragma unroll
    for (int b = 0; b < 5; ++b) n += (tot >> 6 * b) & 63;
    rt[ROUTE_FIRST_ORDS + 4 * WIDE_FIRST_ORDS] = n | (tot & 63) << 8;
  }
}

// Route table header words of local expert `lane` (one warp, lane = local expert): its first pass and pass count; lane
// 31 also the pass total.
__device__ __forceinline__ void write_expert_passes(int* __restrict__ rt, int lane, int pf, int np, int npass) {
  rt[ROUTE_PASS_FIRST + lane] = pf; rt[ROUTE_EXPERT_PASSES + lane] = np;
  if (lane == 31) rt[ROUTE_NUM_PASSES] = npass;
}

// route_fanout_kernel header (CTA 0, warp 0): write_expert_passes, then each of the expert's np
// passes of <= CUT rows (pair-list offset, rows), the zeroed work and w13 counters and the xg pointer.
// The pass total comes in the scan word npass (passes in bits 12-19).
template <int CUT>
__device__ __forceinline__ void write_fanout_header(int* __restrict__ rt, const uint4* xg, int lane, int pf, int np,
                                                    int base, int cnt, int npass) {
  write_expert_passes(rt, lane, pf, np, (npass >> 12) & 0xff);
  for (int i = 0; i < np; ++i) {
    rt[ROUTE_PASS_OFFSET + pf + i] = base + i * CUT; rt[ROUTE_PASS_ROWS + pf + i] = min(CUT, cnt - i * CUT);
  }
  if (lane < 2) rt[ROUTE_WORK_COUNTERS + lane] = 0;
  rt[ROUTE_W13_DONE + lane] = 0;
  if (lane == 0) *reinterpret_cast<unsigned long long*>(rt + ROUTE_XG_POINTER) = (unsigned long long)xg;
}

// route_gather_kernel's fast gather: the CTA's rows in batches of 4 (half-CTA q0 = 2 blockIdx + tid / 512, step 8
// gridDim), all 4 loads first, then the stores (one dependent HBM round trip per batch, not per row). Row q -> pair
// pl_s[q], expert e, pass q - base[e] cut at CUT rows, xg element of the tiled image; TRANSPOSE_X: each uint4 through
// kpair_transpose_chunk (stage ts) before its store (an idle k computes but never stores).
template <int CUT, bool TRANSPOSE_X>
__device__ __forceinline__ void gather_rows_batched(const uint4* __restrict__ x, uint4* __restrict__ xg,
                                                    const short* pl_s, const short* loc, const int* base,
                                                    const int* tot, const int* tbr, const int* pf, int nl, int tid,
                                                    uint32_t* ts) {
  const int u = tid & 511, j = u >> 3, c = u & 7;
  for (int q0 = 2 * blockIdx.x + (tid >> 9); q0 < nl; q0 += 8 * gridDim.x) {
    uint4 v[4];
    size_t d[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int q = q0 + 2 * k * gridDim.x;
      d[k] = ~(size_t)0;
      if (q < nl) {
        const int rp = pl_s[q], e = loc[rp], r = q - base[e], qq = CUT == PASS_MAX_ROWS ? r >> 6 : r / CUT,
            ri = CUT == PASS_MAX_ROWS ? r & 63 : r - qq * CUT;
        const int pn = min(CUT, tot[e] - qq * CUT), nbp = (pn + 15) >> 4, tb = tbr[pf[e] + qq];
        d[k] = ((size_t)4 * tb + (size_t)j * nbp + (ri >> 4)) * 128 + (ri & 15) * 8 + (c ^ (ri & 7));
        v[k] = x[(size_t)(rp >> 3) * (HIDDEN_DIM / 8) + u];
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if constexpr (TRANSPOSE_X) {
        const uint4 o = kpair_transpose_chunk(ts, v[k], c);
        if (d[k] != ~(size_t)0) xg[d[k]] = o;
      } else {
        if (d[k] != ~(size_t)0) xg[d[k]] = v[k];
      }
    }
  }
}

// ==== route_gather_kernel ====
// Inputs:  ids int32 [P]; lo, nloc; x bf16 [M, H].
// Outputs: rt int32, written by CTA 0: npass, per expert its first pass and pass count, per pass its pair-list offset
//          and rows, the pair list (pairs token * 8 + slot per expert in ascending order, cut in passes of <=
//          PASS_MAX_ROWS; PASS_CUT or EXACT_PAIRS 2048: <= 104), the work counters and per-expert w13 completion
//          counters zeroed; TILED: the xg pointer and the pair -> side row map set to -1.
//          xg bf16: xg[q] = x[plist[q] / 8] (TILED: as the tiled B image, 16-row blocks with the 128 B swizzle;
//          TRANSPOSE_X: each 128 B chunk K-pair transposed).
// Grid:    `grid` CTAs x 1024 threads; every CTA builds the same table in shared memory (match_any counts, warp scans),
//          then gathers its share of the rows.
// Forms:   TILED also scans fast: pass 1's expert ids and match masks kept for the scatter, one barrier fewer, rows
//          gathered 4 per batch with the loads first; EXACT_PAIRS: P a compile-time constant.
// Sync:    launch_dependents at entry (the persistent kernel's griddepcontrol.wait waits for this grid's completion);
//          this kernel is launched without PDL. __syncthreads between count, scan and scatter.
// Precision: data movement only.
// TRANSPOSE_X (K-pair): xg rows K-pair transposed per 128 B chunk; PASS_CUT: pass cut of a runtime-P route; RT_SHIFT:
// the BIG_PAIRS instance
template <bool TILED = false, int EXACT_PAIRS = 0, bool TRANSPOSE_X = false, int PASS_CUT = 0, int RT_SHIFT = 0>
__global__ void __launch_bounds__(1024) route_gather_kernel(const int* __restrict__ ids, int P, int lo, int nloc,
                                                int* __restrict__ rt, const uint4* __restrict__ x,
                                                uint4* __restrict__ xg) {
  static_assert(!RT_SHIFT || (!TILED && !EXACT_PAIRS && TRANSPOSE_X), "BIG_PAIRS: the untiled K-pair form only");
  __shared__ short loc_a[RT_SHIFT ? 1 : MAX_PAIRS], pl_a[RT_SHIFT ? 1 : MAX_PAIRS];
  extern __shared__ __align__(16) short big_pairs_s[];  // BIG_PAIRS: loc then pl_s, 2 x BIG_PAIRS shorts of dynamic
                                                        // smem (static would pass 48 KB); 16 B = the module's extern
                                                        // alignment (128 would round every kernel's static smem up)
  short* const loc = RT_SHIFT ? big_pairs_s : loc_a;
  short* const pl_s = RT_SHIFT ? big_pairs_s + MAX_PAIRS + RT_SHIFT : pl_a;
  const bool w0 = blockIdx.x == 0;
  // 104-row cut: the exact-P (P = 2048) instance and PASS_CUT = 104 cut passes at 104 rows; every other instance at
  // PASS_MAX_ROWS
  constexpr int CUT = PASS_CUT ? PASS_CUT : EXACT_PAIRS == 2048 ? WIDE_PASS_ROWS : PASS_MAX_ROWS;
  __shared__ int cnt[32][33], run[32][33], tot[32], base[32], pf[32], npe[32], nl_s;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // exact-shape route_gather_kernel: host-checked exact P; 1024-thread launch: trip counts fold
  if constexpr (EXACT_PAIRS != 0) { P = EXACT_PAIRS; __builtin_assume(tid < 1024); }
  // expert_gemm_persistent_kernel may launch now (it waits for our completion)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // exact-shape route_gather_kernel: EXACT_PAIRS / 1024 straight loads, all issued before the first use
  if constexpr (EXACT_PAIRS != 0) {
    int id[EXACT_PAIRS / 1024];
#pragma unroll
    for (int i = 0; i < EXACT_PAIRS / 1024; ++i) id[i] = ids[tid + 1024 * i];
#pragma unroll
    for (int i = 0; i < EXACT_PAIRS / 1024; ++i) {
      const int v = id[i] - lo; loc[tid + 1024 * i] = (v >= 0 && v < nloc) ? v : -1;
    }
  } else {
    for (int p = tid; p < P; p += 1024) {
      const int id = ids[p] - lo;
      loc[p] = (id >= 0 && id < nloc) ? id : -1;
    }
  }
  cnt[warp][lane] = 0;
  __syncthreads();
  const int nb = (P + 1023) / 1024, p0 = warp * nb * 32;
  // TILED form: pass-1 expert ids and match masks kept for the scatter pass (nb <= 4: P <= MAX_PAIRS)
  int e0 = -1, e1 = -1, e2 = -1, e3 = -1;
  unsigned m0 = 0, m1 = 0, m2 = 0, m3 = 0;  // scalars, not arrays, so they stay in registers (no local-memory frame)
  for (int b = 0; b < nb; ++b) {
    const int p = p0 + b * 32 + lane;
    const int e = p < P ? loc[p] : -1;
    const unsigned m = __match_any_sync(~0u, e);
    if constexpr (TILED) {
      if (b == 0) { e0 = e; m0 = m; } else if (b == 1) { e1 = e; m1 = m; } else if (b == 2) { e2 = e; m2 = m; }
      else { e3 = e; m3 = m; }
    }
    if (e >= 0 && lane == __ffs(m) - 1) cnt[e][warp] += __popc(m);
    __syncwarp();
  }
  __syncthreads();
  {
    const int v = cnt[warp][lane];
    int s = v;
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(~0u, s, o); if (lane >= o) s += u; }
    run[warp][lane] = s - v;
    if (!TILED && lane == 31) tot[warp] = s;
  }
  // TILED form: one scan step, no barrier between the per-expert and the over-expert prefix:
  if constexpr (TILED) {
    // warp 0 sums its lane's cnt row itself (padded rows: conflict-free) while every warp scans its row
    if (warp == 0) {
      int v = 0;
#pragma unroll
      for (int k = 0; k < 32; ++k) v += cnt[lane][k];
      tot[lane] = v;
    }
  } else __syncthreads();
  if (warp == 0) {
    const int v = tot[lane], np = (v + CUT - 1) / CUT;
    int s = v, s2 = np;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(~0u, s, o), u2 = __shfl_up_sync(~0u, s2, o);
      if (lane >= o) { s += u; s2 += u2; }
    }
    base[lane] = s - v; pf[lane] = s2 - np; npe[lane] = np;
    if (w0) write_expert_passes(rt, lane, s2 - np, np, s2);
    if (lane == 31) nl_s = s;
  }
  __syncthreads();
  for (int b = 0; b < nb; ++b) {
    const int p = p0 + b * 32 + lane;
    int e;
    unsigned m;
    if constexpr (TILED) {
      e = b == 0 ? e0 : b == 1 ? e1 : b == 2 ? e2 : e3; m = b == 0 ? m0 : b == 1 ? m1 : b == 2 ? m2 : m3;
    }  // TILED form: no second loc read / match_any
    else { e = p < P ? loc[p] : -1; m = __match_any_sync(~0u, e); }
    const int r0 = e >= 0 ? run[e][warp] : 0;
    if (e >= 0) {
      const int q = base[e] + r0 + __popc(m & ((1u << lane) - 1));
      pl_s[q] = p;
      if (w0) rt[ROUTE_PAIR_LIST + q] = p;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(m) - 1) run[e][warp] += __popc(m);
    __syncwarp();
  }
  if (w0 && tid < 2) rt[ROUTE_WORK_COUNTERS + RT_SHIFT + tid] = 0;  // work counters of the two GEMMs
  // K-quarter split: no pair has a side row unless a split item maps it
  if (w0 && TILED) for (int q = tid; q < P; q += blockDim.x) rt[ROUTE_SIDE_ROW_MAP + q] = -1;
  if (w0 && tid < 32) rt[ROUTE_W13_DONE + RT_SHIFT + tid] = 0;  // per-expert w13 completion counters
  if (w0 && tid < 32) {
    for (int q = 0; q < npe[tid]; ++q) {
      rt[ROUTE_PASS_OFFSET + pf[tid] + q] = base[tid] + q * CUT;
      rt[ROUTE_PASS_ROWS + pf[tid] + q] = min(CUT, tot[tid] - q * CUT);
    }
  }
  if constexpr (TILED) {
    // per pass (plist order, p = pf[e] + q) tiled row base 16 * sum(nb of earlier passes)
    __shared__ int tbr[MAX_PASSES];
    if (warp == 0) {
      int sb = 0;
      for (int q = 0; q < npe[lane]; ++q) sb += (min(CUT, tot[lane] - q * CUT) + 15) >> 4;
      int sc = sb;
      for (int o = 1; o < 32; o <<= 1) { const int u2 = __shfl_up_sync(~0u, sc, o); if (lane >= o) sc += u2; }
      int b = sc - sb;
      for (int q = 0; q < npe[lane]; ++q) {
        const int p = pf[lane] + q;
        tbr[p] = 16 * b;
        b += (min(CUT, tot[lane] - q * CUT) + 15) >> 4;
      }
      if (w0 && lane == 0) *reinterpret_cast<unsigned long long*>(rt + ROUTE_XG_POINTER) = (unsigned long long)xg;
    } else if (CUT == WIDE_PASS_ROWS && w0 && warp == 1) write_first_ordinals<CUT>(rt, lane, tot[lane]);
    __syncthreads();
// real rows only, row -> pass by formula; padding rows only feed MMA columns that are never stored
    const int nl = nl_s;
    if constexpr (TRANSPOSE_X) {  // K-pair: the untransposed fast-scan gather (4 rows per half-CTA batch, loads first,
                                  // q0 warp-uniform) + kpair_transpose_chunk per uint4
      // K-pair: per-warp transpose stage (20 KB; 16 B aligned for the STS.128)
      __shared__ __align__(16) uint32_t trs[32][4][40];
      uint32_t* const ts = trs[warp][lane >> 3];
      gather_rows_batched<CUT, true>(x, xg, pl_s, loc, base, tot, tbr, pf, nl, tid, ts);
      return;
    }
// TILED form: the CTA's rows in batches of 4, all loads first, then the stores (one dependent HBM round
// trip per batch, not per row).
    gather_rows_batched<CUT, false>(x, xg, pl_s, loc, base, tot, tbr, pf, nl, tid, nullptr);
  } else {
    __syncthreads();
    if constexpr (TRANSPOSE_X) {  // K-pair: the untransposed plain gather (row q per half-CTA, warp-uniform) +
                                  // kpair_transpose_chunk; lane c stores logical uint4 c at u
      // K-pair: per-warp transpose stage (20 KB; 16 B aligned for the STS.128)
      __shared__ __align__(16) uint32_t trs[32][4][40];
      uint32_t* const ts = trs[warp][lane >> 3];
      const int u = tid & 511, c = u & 7;
      for (int q = 2 * blockIdx.x + (tid >> 9); q < nl_s; q += 2 * gridDim.x)
        xg[(size_t)q * (HIDDEN_DIM / 8) + u] = kpair_transpose_chunk(
            ts, x[(size_t)(pl_s[q] >> 3) * (HIDDEN_DIM / 8) + u], c);
      return;
    }
    const int nl = nl_s, u = tid & 511;
    for (int q = 2 * blockIdx.x + (tid >> 9); q < nl; q += 2 * gridDim.x)
      xg[(size_t)q * (HIDDEN_DIM / 8) + u] = x[(size_t)(pl_s[q] >> 3) * (HIDDEN_DIM / 8) + u];
  }
}

// ---- route_fanout_kernel: source-owned route table + gather at bs 128 / 256 (K-pair, split map, 104-row cut) ----
// What: 128 CTAs x 512, CTA c owns tokens c + 128 k. Every CTA builds the 32 x T local-expert bit matrix; every warp
//   (lane = local expert) ranks the owned tokens by prefix popc into the packed tiled destinations (warp 0 also writes
//   their plist words); the owned row, loaded once and K-pair transposed once, is stored to each destination. Same rt
//   words and xg bytes as route_gather_kernel<1, 0, 1, WIDE_PASS_ROWS> (the 104-row cut). CTA 1 warp 1
//   writes the self-start records.
constexpr int FANOUT_CTAS = 128;  // route_fanout_kernel grid: CTA c owns tokens c + FANOUT_CTAS k

template <int T>
__global__ void __launch_bounds__(512, 2) route_fanout_kernel(const int* __restrict__ ids, int lo, int nloc,
                                                              int* __restrict__ rt, const uint4* __restrict__ x,
                                                              uint4* __restrict__ xg) {
  static_assert(T == 128 || T == 256, "route_fanout_kernel: bs 128 / 256 on 128 CTAs");
  constexpr int G = FANOUT_CTAS, K = T / G, NW = T / 32, CUT = WIDE_PASS_ROWS, CB = (CUT + 15) >> 4;
  __shared__ unsigned colw[NW][32];  // colw[w][e]: bit i = token 32 w + i routes to local expert e
  __shared__ unsigned char sl[K][32];  // owned token k: slot of local expert e
  __shared__ __align__(16) uint32_t trs[16][4][40];  // K-pair: per-warp transpose stage
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x;
  // expert_gemm_persistent_wide_kernel may launch now (it waits for our completion)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  int4 ia = make_int4(0, 0, 0, 0), ib = ia;
  if (tid < T) {
    ia = reinterpret_cast<const int4*>(ids)[2 * tid];
    ib = reinterpret_cast<const int4*>(ids)[2 * tid + 1];
  }
  uint4 xv[K];  // the owned rows: in flight while the table is built
#pragma unroll
  for (int k = 0; k < K; ++k) xv[k] = x[(size_t)(c + G * k) * (HIDDEN_DIM / 8) + tid];
  if (tid < T) {  // warp-uniform
    const int v[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
    unsigned msk = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const unsigned e = (unsigned)(v[s] - lo);
      if (e < (unsigned)nloc) msk |= 1u << e;
    }
#pragma unroll
    for (int k = 0; k < K; ++k)
      if (tid == c + G * k) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const unsigned e = (unsigned)(v[s] - lo); if (e < (unsigned)nloc) sl[k][e] = (unsigned char)s;
        }
      }
    // 32 x 32 bit transpose, 5 butterfly stages: lane i's token mask (bit e) -> lane e's token word (bit i)
    unsigned col = msk;
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      const unsigned lm = s == 16 ? 0x0000FFFFu : s == 8 ? 0x00FF00FFu : s == 4 ? 0x0F0F0F0Fu : s == 2 ? 0x33333333u
          : 0x55555555u;
      const unsigned o = __shfl_xor_sync(~0u, col, s);
      col = (lane & s) ? ((col & ~lm) | ((o >> s) & lm)) : ((col & lm) | ((o & lm) << s));
    }
    colw[warp][lane] = col;
  }
  uint32_t* const ts = trs[warp][lane >> 3];
  // warps without ids transpose their chunks while the id warps build the bit matrix
  if (tid >= T) {
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = kpair_transpose_chunk(ts, xv[k], tid & 7);
  }
  __syncthreads();
  // every warp ranks the owned tokens itself (lane = local expert), so no second barrier: lane e keeps the packed
  // destination of owned token k in dk[k] and the stores take it by shuffle
  int cnt = 0, pre[K], dk[K];
  unsigned own[K], hm[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { pre[k] = 0; own[k] = colw[(c + G * k) >> 5][lane]; }
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    const int n = __popc(colw[w][lane]);
#pragma unroll
    for (int k = 0; k < K; ++k) pre[k] += w < ((c + G * k) >> 5) ? n : 0;
    cnt += n;
  }
  const int np = (cnt + CUT - 1) / CUT;
  const int sb = CB * (cnt / CUT) + ((cnt % CUT + 15) >> 4);
  // sums: rows <= 2048 (12 b), passes <= 96 (8 b), row blocks <= 544 (12 b)
  const int pk = cnt | (np << 12) | (sb << 20);
  int s = pk;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(~0u, s, o); if (lane >= o) s += u; }
  const int ex = s - pk, base = ex & 0xfff, pf = (ex >> 12) & 0xff, tb0 = ex >> 20;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int t = c + G * k, b = t & 31;
    const bool hit = (own[k] >> b) & 1;
    hm[k] = __ballot_sync(~0u, hit);
    const int r = pre[k] + __popc(own[k] & ((1u << b) - 1)), qq = r / CUT, ri = r - qq * CUT;
    const int pn = min(CUT, cnt - qq * CUT), nbp = (pn + 15) >> 4;
    dk[k] = ((64 * (tb0 + CB * qq) + (ri >> 4)) << 11) | (nbp << 7) | ri;
    if (warp == 0 && hit) rt[ROUTE_PAIR_LIST + base + r] = 8 * t + sl[k][lane];
  }
  if (tid < T) {
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = kpair_transpose_chunk(ts, xv[k], tid & 7);
  }
  const int j = tid >> 3, cc = tid & 7;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    for (unsigned m = hm[k]; m; m &= m - 1) {  // hit lanes in ascending order (warp-uniform)
      const int d = __shfl_sync(~0u, dk[k], __ffs(m) - 1), A = d >> 11, nbp = (d >> 7) & 15, ri = d & 127;
      xg[((size_t)A + (size_t)j * nbp) * 128 + (ri & 15) * 8 + (cc ^ (ri & 7))] = xv[k];
    }
  }
  if (c == 0) {  // header words, after the gather stores: off their path
    if (warp == 0) write_fanout_header<CUT>(rt, xg, lane, pf, np, base, cnt, s);
    for (int q = tid; q < 8 * T; q += 512) rt[ROUTE_SIDE_ROW_MAP + q] = -1;
  } else if (c == 1 && warp == 1) write_first_ordinals<CUT>(rt, lane, cnt);  // the wide kernel's self-start records
}
"""


# stage 2: route_gather entry
CUDA_ROUTE_HOST = r"""// tiled / exact_pairs / kpair / wide_rows / fanout / big_pairs: the Route fields (fanout:
// fanout_gather); one instance each.
void route_gather(torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor route_table, torch::Tensor x,
                  torch::Tensor x_gathered, int64_t grid, bool tiled, bool exact_pairs, bool kpair, bool wide_rows,
                  bool fanout, bool big_pairs) {
  const int P = (int)ids.numel();
  TORCH_CHECK(P <= (big_pairs ? BIG_PAIRS : MAX_PAIRS) && nloc <= 32 && ids.is_contiguous()
              && route_table.numel() >= ROUTE_XG_POINTER + (big_pairs ? ROUTE_BIG_SHIFT : 0));
  TORCH_CHECK(!big_pairs || (kpair && !tiled && !exact_pairs && !wide_rows),
              "BIG_PAIRS: only the untiled K-pair route_gather_kernel instance");
  TORCH_CHECK(x.size(-1) == HIDDEN_DIM && x_gathered.size(-1) == HIDDEN_DIM && x.is_contiguous()
              && x_gathered.is_contiguous());
  TORCH_CHECK(!tiled || route_table.numel() >= ROUTE_SIDE_ROW_MAP, "tiled image: route_table too small");
  TORCH_CHECK(!exact_pairs || (tiled && P == 2048), "exact route_gather_kernel instance: tiled, P = 2048");
  TORCH_CHECK(!wide_rows || (kpair && tiled && !exact_pairs), "104-row cut: the tiled K-pair runtime-P instance");
  TORCH_CHECK(!(kpair && tiled) || wide_rows || fanout, "K-pair tiled routes: the 104-row cut or route_fanout_kernel");
  TORCH_CHECK(!fanout || (kpair && (exact_pairs || (wide_rows && P == 1024))),
              "route_fanout_kernel: K-pair bs 256 (exact P) or bs 128 (104-row cut)");
  TORCH_CHECK(!fanout || ((uintptr_t)ids.data_ptr() & 15) == 0,
              "route_fanout_kernel: topk_ids must start 16 B-aligned (its int4 loads); a router's topk output is");
  auto st = at::cuda::getCurrentCUDAStream();
  const int* ip = ids.data_ptr<int>(); int* rp = route_table.data_ptr<int>();
  const uint4* xp = (const uint4*)x.data_ptr();
  uint4* gp = (uint4*)x_gathered.data_ptr();
  if (fanout) {
    if (exact_pairs) route_fanout_kernel<256><<<FANOUT_CTAS, 512, 0, st>>>(ip, (int)lo, (int)nloc, rp, xp, gp);
    else route_fanout_kernel<128><<<FANOUT_CTAS, 512, 0, st>>>(ip, (int)lo, (int)nloc, rp, xp, gp);
    check_cuda(cudaGetLastError(), "route_fanout_kernel");
    return;
  }
  if (kpair) {  // K-pair: transposed x_gathered
    if (wide_rows)
      route_gather_kernel<true, 0, true, WIDE_PASS_ROWS><<<grid, 1024, 0, st>>>(ip, P, (int)lo, (int)nloc, rp, xp, gp);
    else if (big_pairs)
      route_gather_kernel<false, 0, true, 0, ROUTE_BIG_SHIFT><<<grid, 1024, 2 * BIG_PAIRS * sizeof(short),
                                                                st>>>(ip, P, (int)lo, (int)nloc, rp, xp, gp);
    else route_gather_kernel<false, 0, true><<<grid, 1024, 0, st>>>(ip, P, (int)lo, (int)nloc, rp, xp, gp);
    check_cuda(cudaGetLastError(), "route_gather_kernel (K-pair)");
    return;
  }
  if (exact_pairs) route_gather_kernel<true, 2048><<<grid, 1024, 0, st>>>(ip, P, (int)lo, (int)nloc, rp, xp, gp);
  else if (tiled) route_gather_kernel<true><<<grid, 1024, 0, st>>>(ip, P, (int)lo, (int)nloc, rp, xp, gp);
  else route_gather_kernel<false><<<grid, 1024, 0, st>>>(ip, P, (int)lo, (int)nloc, rp, xp, gp);
  check_cuda(cudaGetLastError(), "route_gather_kernel");
}

"""


# ==================== Stage 3: expert_gemm_persistent_kernel / expert_gemm_persistent_wide_kernel (bs 48-512) =========
# w13 then w2 in one persistent grid, weights and B rows in a shared-memory ring, wgmma; e's w2 items wait on e's w13
# counter (headers in CUDA_PERSISTENT).

def run_persistent_gemm(x_gathered, route_table, ids, lo, nloc, route, state):
    """expert_gemm_persistent_kernel / expert_gemm_persistent_wide_kernel, w13 then w2 in one persistent grid:
    (y bf16 [P, H], kq_partials: the K-quarter split pairs' partials, bf16 [4][split_passes][64][HIDDEN_DIM] in
    fp32-typed words, or 1 element without the split)."""
    H, device = x_gathered.shape[1], x_gathered.device
    inter = torch.empty((x_gathered.shape[0], 4096), dtype=torch.bfloat16, device=device)
    y = torch.empty((ids.numel(), H), dtype=torch.bfloat16, device=device)
    kq_partials = torch.empty((2 * route.split_passes * 64 * H if route.tiled else 1,), dtype=torch.float32,
                              device=device)
    state["ext"].expert_gemm_persistent(x_gathered, inter, y, route_table, lo, state["w13_wgmma_blob"], state["w13_gs"],
                                        state["w2_wgmma_blob"], state["w2_gs"], 2 * state["num_sms"], route.tiled,
                                        route.wgmma_scale6, route.kpair, route.wide_kernel, route.exact_pairs,
                                        route.big_pairs, ids, kq_partials, route.split_passes)
    return y, kq_partials


# stage 3: wgmma, mbarrier, ring helpers and the two persistent kernels
CUDA_PERSISTENT = r"""template <int N> __device__ __forceinline__ void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int NB> __device__ __forceinline__ void wgmma_m64n16x(float* d, const uint32_t* a, uint64_t desc);
// N = 24 / 40 / 56
template <int N_WIDTH> __device__ __forceinline__ void wgmma_m64n(float* d, const uint32_t* a, uint64_t desc);
// lo word of the K-major 128B-swizzle B descriptor; hi word = SBO 1024 B | swizzle 128B = 0x40000040.
// NO_MASK: (addr >> 4) + (1 << 16), the same bits for a shared address below 256 KB.
template <bool NO_MASK = false>
__device__ __forceinline__ uint32_t smem_desc_lo(uint32_t addr) {
  return NO_MASK ? (addr >> 4) + (1u << 16) : ((addr & 0x3FFFF) >> 4) | (1u << 16);
}
template <> __device__ __forceinline__ void wgmma_m64n16x<1>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %8, %8;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, "
    "0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_m64n16x<2>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %16, %16;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]),
    "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
    "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_m64n16x<3>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %24, %24;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
    "%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]),
    "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
    "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
    "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_m64n16x<4>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %32, %32;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
    "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]),
    "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
    "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
    "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
    "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_m64n<24>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %12, %12;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15},"
    " %16, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]),
    "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
    "+f"(d[10]), "+f"(d[11])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_m64n<40>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %20, %20;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
    "%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]),
    "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
    "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
    "+f"(d[19])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_m64n<56>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %28, %28;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
    "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]),
    "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
    "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
    "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_m64n<80>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %40, %40;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, "
    "%22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34,"
    " %35, %36, %37, %38, %39}, {%40,%41,%42,%43}, %44, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
      "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
      "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
      "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_m64n<104>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %52, %52;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,"
    "%44,%45,%46,%47,%48,%49,%50,%51}, {%52,%53,%54,%55}, %56, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]),
    "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
    "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
    "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
    "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
    "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]),
    "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}

// nhot: passes of > PASS_MAX_ROWS rows, which lead the pass order (wide kernel only)
struct RouteTables {
  int pf[32], np[32], po[MAX_PASSES], pn[MAX_PASSES], npass, ord[MAX_PASSES], pe[MAX_PASSES], nhot;
};
// ---- K-quarter split ----
// What: each item of the last w2 passes in queue order becomes four tickets, which shortens the last wave. The pass cut
//   decides which rows those passes hold, and with them which rows take the K-quarter sum order. All 4 quarters go
//   to bf16 side rows, summed in fp32 by combine_split_kernel in fixed order. combine_split_kernel reads the pair ->
//   side row map after its wait, as ld.global.nc because the pointer is const __restrict__.
// item order: passes largest-first (by N/16 = 4, 3, 2, 1; stable), each pass's row blocks in order, so the last
// wave of the dynamic queue is made of the cheapest items. Item it -> pass ord[it / ntb], row block it % ntb.
// w2 ticket r -> (w2 item, quarter qq: -1 = whole item); the split_passes * ntb2 split items are 4 adjacent tickets
// each. All quarters gate on the same rdy[e].
__device__ __forceinline__ int split_ticket_item(int r, int t2s, int& qq) {
  if (r < t2s) { qq = -1; return r; }
  qq = (r - t2s) & 3;
  return t2s + ((r - t2s) >> 2);
}
__device__ __forceinline__ void decode_item(const RouteTables& T, int it, int ntb, int& e, int& pass, int& tb) {
  pass = T.ord[it / ntb];
  tb = it - (it / ntb) * ntb;
  e = T.pe[pass];
}

// Ready-counter polls (rdy[e]: released by other CTAs' red.release / atomicAdd, so gpu-scope acquire loads).
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void spin_bound(uint32_t& n) {  // one not-ready poll; trap at SPIN_MAX
  if (__builtin_expect(++n == SPIN_MAX, 0)) __trap();
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
// Orders this thread's generic-proxy accesses of a ring slot (ld.shared / ldmatrix reads, the converter's in-place
// stores) before the async-proxy cp.async.bulk refill that its following release arrive lets the producer issue.
__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);  // plain try_wait loop (no counter in the hot wait)
}

// Warps 0-7: two consumer warpgroups (warpgroup wg owns rows 64wg.. of the 128-row block, tile j = warp).
// Warp 8: producer (warp 9, absent on the 288-thread K-pair instances: stage scale converter). Ring of RING_STAGES
//         slots; full[s] (count 1: lane 0's expect_tx arrive; every bulk copy completes by bytes) and empty[s] (count
//         256: every consumer thread after its own reads of the slot and its warp's wgmmas on it completed). The
//         reads are generic-proxy loads (ld.shared, ldmatrix) and the refill is an async-proxy cp.async.bulk, so a bare
//         arrive does not order them: each thread runs fence.proxy.async.shared::cta after its last read of the slot
//         (before its last wgmma group drains), then arrives; no warp barrier is needed.
constexpr int CONSUMER_WARPS = 8;  // consumer warps

// Producer warp. Lane 0, per stage: the 9 KB weight blob (two 1D bulk copies) and the pass's B rows [po, po + 16 nb)
// of the plist-ordered B matrix as 2 x nb 2D TMA boxes (16 rows x 64 k, 128B swizzle; rows past the end read as zero).
// All lanes: wait for the stage to land, convert its 512 scale pairs (E5M3 or 6-bit) to bf16x2
// (scale * 2^119, row g low / row g+8 high) into P_OFF, and release it to the consumers (ready[s], count 32: every
// lane after its own stores).
// ---- 6-bit stage scales in expert_gemm_persistent_kernel ----
// What: 6-bit scale fields at base 96 (a 17920 B pair blob instead of 18432 B) -> bf16x2 (s_g, s_g8) * 2^119; bias bits
//   10-14 are disjoint from the fields. scale6_bias = 0x7C007C00 sits in a register ptxas cannot constant-fold
//   (derived from wgmma_scale6 before the stage loop), so mask + OR fuse into one LOP3.
__device__ __forceinline__ uint32_t scale6_pair_wgmma(int u, uint32_t w0, uint32_t w1, uint32_t w2,
                                                      uint32_t scale6_bias) {
  constexpr uint32_t M = 0x03F003F0u;
  uint32_t v;
  if (u < 6) {
    const uint32_t w = u < 2 ? w0 : u < 4 ? w1 : w2;
    v = ((u & 1) ? ((w >> 6) & M) : (w & M)) | scale6_bias;
  } else if (u == 6) {
    v = ((w0 << 4) & 0x00F000F0u) | (((w2 << 8) & 0x03000300u) | scale6_bias);
  } else {
    v = ((w1 << 4) & 0x00F000F0u) | (((w2 << 6) & 0x03000300u) | scale6_bias);
  }
  return v;
}
// One raw scale row of convert_stage_scales -> two prep uint4 at ph[i] and ph[i + 32]: 6-bit fields (w0, w1, w2)
// through scale6_pair_wgmma.
__device__ __forceinline__ void convert_scale_row6(uint4* ph, int i, uint32_t w0, uint32_t w1, uint32_t w2,
                                                   uint32_t scale6_bias) {
  uint32_t o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = scale6_pair_wgmma(k, w0, w1, w2, scale6_bias);
  ph[i] = make_uint4(o[0], o[1], o[2], o[3]);
  ph[i + 32] = make_uint4(o[4], o[5], o[6], o[7]);
}
// One raw scale row of convert_stage_scales -> two prep uint4 at ph[i] and ph[i + 32]: 16 E5M3 bytes (v) through
// e5m3_pair.
__device__ __forceinline__ void convert_scale_row8(uint4* ph, int i, uint4 v) {
  uint32_t o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = e5m3_pair(pick(v, k >> 1), k & 1);  // E5M3
  ph[i] = make_uint4(o[0], o[1], o[2], o[3]);
  ph[i + 32] = make_uint4(o[4], o[5], o[6], o[7]);
}
// 6-bit stage: block b (raw uint4 h = 2 b + hh of the 8-bit stage) sits at byte SCALE6_STAGE_BYTES * b:
// lane L's uint4 (w0, w1 of hh 0, w0, w1 of hh 1) at 16 L, its uint2 (w2 of hh 0, hh 1) at 512 + 8 L. Same stores.
// SCALE6: the 6-bit stage (scale6_bias as scale6_pair_wgmma); else the 8-bit stage (scale6_bias unused).
// WIDE_ROWS: hot-stage aware (expert_gemm_persistent_wide_kernel only).
template <bool SCALE6, bool WIDE_ROWS = false>
__device__ __forceinline__ bool convert_stage_scales(uint8_t* ring, uint32_t bars, int k, const volatile int* meta,
                                                     uint32_t scale6_bias = 0) {
  const int lane = threadIdx.x & 31, s = k % RING_STAGES;
  mbar_wait(bars + 8 * s, (k / RING_STAGES) & 1);
  // 104-row cut (WIDE_ROWS): sentinel (< 0) or hot stage, one test
  if (WIDE_ROWS ? (uint32_t)meta[s] >= (uint32_t)WIDE_STAGE_BIT : meta[s] < 0) {
    if constexpr (WIDE_ROWS) {
      const int mh = meta[s];
      if (mh >= 0) {  // hot stage: raw at WIDE_SCALES_OFF -> one 2 KB prep block in place (the slot's last 2 KB)
        if constexpr (SCALE6) {
          uint4* ph = reinterpret_cast<uint4*>(ring + s * STAGE_BYTES + WIDE_SCALES_OFF);
          const uint8_t* rh = ring + s * STAGE_BYTES + WIDE_SCALES_OFF;
          const uint4 av = reinterpret_cast<const uint4*>(rh)[lane];
          const uint2 bv = reinterpret_cast<const uint2*>(rh + 512)[lane];
          __syncwarp();
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            convert_scale_row6(ph, lane + 32 * (2 * h), h ? av.z : av.x, h ? av.w : av.y, h ? bv.y : bv.x, scale6_bias);
          }
        } else {
          uint4* ph = reinterpret_cast<uint4*>(ring + s * STAGE_BYTES + WIDE_SCALES_OFF);
          const uint4* rh = reinterpret_cast<const uint4*>(ring + s * STAGE_BYTES + WIDE_SCALES_OFF);
          uint4 rv[2];
#pragma unroll
          for (int h = 0; h < 2; ++h) rv[h] = rh[lane + 32 * h];
          __syncwarp();
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            convert_scale_row8(ph, lane + 32 * (2 * h), rv[h]);
          }
        }
        // the item id without WIDE_STAGE_BIT for the consumers (they read meta after ready[s]; the producer rewrites it
        // only after empty[s], i.e. after they did)
        if (lane == 0) const_cast<volatile int*>(meta)[s] = mh & ~WIDE_STAGE_BIT;
        fence_proxy_async_shared();  // this lane's raw reads and prep stores of the slot
        mbar_arrive(bars + 8 * (2 * RING_STAGES + s));
        return true;
      }
    }
    mbar_arrive(bars + 8 * (2 * RING_STAGES + s));
    return false;
  }
  if constexpr (SCALE6) {
    const uint8_t* raw = ring + s * STAGE_BYTES + S_OFF;
    uint4* prep = reinterpret_cast<uint4*>(ring + s * STAGE_BYTES + P_OFF);
    uint4 a[2];
    uint2 b[2];
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      a[hb] = reinterpret_cast<const uint4*>(raw + hb * SCALE6_STAGE_BYTES)[lane];
      b[hb] = reinterpret_cast<const uint2*>(raw + hb * SCALE6_STAGE_BYTES + 512)[lane];
    }
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 av = a[h >> 1];
      convert_scale_row6(prep, lane + 32 * (2 * h), (h & 1) ? av.z : av.x, (h & 1) ? av.w : av.y,
                         (h & 1) ? b[h >> 1].y : b[h >> 1].x, scale6_bias);
    }
  } else {
    const uint4* raw = reinterpret_cast<const uint4*>(ring + s * STAGE_BYTES + S_OFF);
    uint4* prep = reinterpret_cast<uint4*>(ring + s * STAGE_BYTES + P_OFF);
    uint4 rv[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) rv[h] = raw[lane + 32 * h];  // raw uint4 r = 64 b + u (block b of the stage)
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      convert_scale_row8(prep, lane + 32 * (2 * h), rv[h]);
    }
  }
  fence_proxy_async_shared();  // this lane's raw reads and prep stores of the slot
  mbar_arrive(bars + 8 * (2 * RING_STAGES + s));
  return true;
}

// consumer ring position: slot / phase as running counters.
struct RingPos {
  int k, s_;
  uint32_t ph_;
  __device__ __forceinline__ int s() const { return s_; }
  __device__ __forceinline__ uint32_t ph() const { return ph_; }
  __device__ __forceinline__ void adv() {
    ++k;
    if (++s_ == RING_STAGES) { s_ = 0; ph_ ^= 1u; }
  }
};
// ---- Consumer stage loop ----
// What: mma.sync for passes of <= 8 rows so dequant overlaps the MMA; one ldmatrix.x4 per two k16 steps; a single
//   64-bit B descriptor per stage in the uniform datapath; registers pinned by empty asm; KPAIR_TRANSPOSED whole items
//   on expert_gemm_persistent_wide_kernel run two stages per loop trip.
// EXACT_PAIRS: the bs 256 (P = 2048) instance; WIDE_ROWS: expert_gemm_persistent_wide_kernel's instance;
// SPLIT_TICKETS (K-quarter split): quarter tickets only; TILED: pass widths in 8-row steps (N = N_WIDTH), stage
// operands by shared address
template <bool GATED, int NB, bool N8 = false, int N_WIDTH = 0, bool SPLIT_TICKETS = false, bool TILED = false,
          bool KPAIR_TRANSPOSED = false, bool WIDE_ROWS = false, bool DESC_NO_MASK = false,
          bool EXACT_PAIRS = false>
__device__ __forceinline__ void consume_item(RingPos& k, uint8_t* ring, uint32_t ring_s, uint32_t bars, const int* rt,
                                             const float* gs, __nv_bfloat16* out, int lo, int e, int tb, int po, int pn,
                                             int ptb = 0, int qq = -1, int sslot = 0, float* side_rows = nullptr,
                                             int* smap = nullptr) {
  constexpr bool BIG = NB <= 2;  // one- / two-row-block passes
  constexpr bool TILED_INTER = GATED && TILED;  // w13 stores inter as the tiled B image
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int j = warp;
  // K-pair: lo >= 0 (term 0) makes scale6_bias a runtime value, one LOP3 operand
  uint32_t scale6_bias = 0x7C007C00u | ((uint32_t)lo >> 31), scale_owner_tid = tid;
  if constexpr (KPAIR_TRANSPOSED) opaque_u32_pair(scale6_bias, scale_owner_tid);
  // accumulator floats per thread (N / 2); TILED: N = N_WIDTH
  constexpr int NA = N8 ? 4 : N_WIDTH ? N_WIDTH / 2 : 8 * NB;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  const float gsv = gs[lo + e];  // gs and the w2 plist issued before the stage loop
  int pl0 = 0, pl1 = 0;
  if (!GATED) {
    if (lane < pn) pl0 = rt[ROUTE_PAIR_LIST + po + lane];
    if (lane + 32 < pn) pl1 = rt[ROUTE_PAIR_LIST + po + 32 + lane];
  }
  if constexpr (!SPLIT_TICKETS) qq = -1;
  const int kc0_ = qq < 0 ? 0 : qq * ((BIG ? K256_CHUNKS : K128_CHUNKS) / 4),
      kc1_ = qq < 0 ? (BIG ? K256_CHUNKS : K128_CHUNKS) : kc0_ + (BIG ? K256_CHUNKS : K128_CHUNKS) / 4;
  // two-stage trip (expert_gemm_persistent_wide_kernel only): two stages per trip on KPAIR_TRANSPOSED whole items
  // (stage counts are even)
  constexpr int SU = (KPAIR_TRANSPOSED && WIDE_ROWS && !SPLIT_TICKETS) ? 2 : 1;
  static_assert(K256_CHUNKS % 8 == 0 && K128_CHUNKS % 8 == 0,
                "two-stage trip: even stage counts (K-quarter tickets included)");
// ---- Deferred stage drain (bs 256 instance: EXACT_PAIRS) ----
// What: on NB 3 k128 two-stage trips the trip's first stage does not end with wait_group 0: its last group stays in
//   flight while the second stage refills A (wait_group 1 before each refill); the wait before the second refill
//   retires it, then the first slot's empty arrive. The second stage ends with wait_group 0. Same HGMMAs on the same
//   accumulators in the same order.
  constexpr bool DEFER_DRAIN = EXACT_PAIRS && SU == 2 && NB == 3 && N_WIDTH == 0;
  for (int kc_ = kc0_; kc_ < kc1_; kc_ += SU)
#pragma unroll
  for (int u_ = 0; u_ < SU; ++u_, k.adv()) {  // K-quarter split: a quarter ticket runs its k-chunks only
    const int kc = kc_ + u_;
    const int s = k.s();
    mbar_wait(bars + 8 * ((KPAIR_TRANSPOSED ? 0 : 2 * RING_STAGES) + s), k.ph());  // K-pair: full[s]
    const uint8_t* st = ring + s * STAGE_BYTES;
    const uint4* cs = reinterpret_cast<const uint4*>(st + C_OFF);
    const uint4* ps = reinterpret_cast<const uint4*>(st + P_OFF);
    // K-pair: the thread's 6-bit scale record of this stage (no converter)
    uint32_t scale_rec_word = 0u, scale_rec_half = 0u;
    if constexpr (KPAIR_TRANSPOSED) {
      if constexpr (BIG) {
        scale_rec_word = ld_shared_u32((ring_s + s * STAGE_BYTES) + S_OFF + 4 * scale_owner_tid);
        scale_rec_half = __byte_perm(ld_shared_u16((ring_s + s * STAGE_BYTES) + S_OFF + 1024 + 2 * scale_owner_tid),
                                     scale_rec_word, 0x6140);
      } else {
        scale_rec_half = ld_shared_u16((ring_s + s * STAGE_BYTES) + S_OFF + 2 * scale_owner_tid);
        scale_rec_word = __byte_perm(scale_rec_half,
                                     ld_shared_u8((ring_s + s * STAGE_BYTES) + S_OFF + 512 + scale_owner_tid), 0x2410);
      }
    }
    const uint32_t stage_addr = ring_s + s * STAGE_BYTES;  // operand loads by shared address (one slot base)
// code word i / scale pair i of this stage: by shared address on TILED instances, else through the generic pointers
#define STAGE_CODE_WORD(i) (TILED ? ld_shared_v4(stage_addr + C_OFF + 16 * (i)) : cs[i])
#define STAGE_SCALE_PAIR(i) (TILED ? ld_shared_v4(stage_addr + P_OFF + 16 * (i)) : ps[i])
    if constexpr (N8) {
      static_assert(NA == 4, "mma.sync path: N8 passes only");
// warp-level mma.sync m16n8k16 on the same fragments: decode_word_pair() output is the A fragment of this warp's
// 16 rows; B (k16 x n8 tiles) by ldmatrix from the 128B-swizzled K-major slot (row n, 16 B chunk c: (n >> 4) 2048 +
// (n & 15) 128 + ((c ^ (n & 7)) << 4)); the accumulator layout equals wgmma's, so one epilogue serves both. No async
// groups: no fence / commit / drain, and the dequant of k + 1 overlaps the MMA of k by plain scheduling.
      const int ln = lane & 7, lm = lane >> 3;
      const uint32_t bs_ = ring_s + s * STAGE_BYTES + B_OFF;
      // K-pair: the stage's code words, loaded before its first ldmatrix (whose memory clobber would hold each load
      // behind it)
      uint4 cwh[BIG ? 4 : 2];
#pragma unroll
      for (int kb = 0; kb < (BIG ? 4 : 2); ++kb)
        if constexpr (KPAIR_TRANSPOSED) cwh[kb] = STAGE_CODE_WORD((kb >> 1) * 512 + (j * 2 + (kb & 1)) * 32 + lane);
#pragma unroll
      for (int kb = 0; kb < (BIG ? 4 : 2); ++kb) {
        const uint4 cw = KPAIR_TRANSPOSED ? cwh[kb] : STAGE_CODE_WORD((kb >> 1) * 512 + (j * 2 + (kb & 1)) * 32 + lane);
        const uint4 pv = KPAIR_TRANSPOSED ? make_uint4(0u, 0u, 0u, 0u)
            : STAGE_SCALE_PAIR((kb >> 1) * 128 + 64 * (j >> 2) + 8 * (j & 3) + g + 32 * (kb & 1));
        // one ldmatrix.x4 = B of k16 steps q and q + 1 (same tiles, same MMA order: bitwise)
#pragma unroll
        for (int q = 0; q < 4; q += 2) {
          uint32_t b[4];
          const int c = (q + (lm >> 1)) * 2 + (lm & 1);
          const uint32_t ad = bs_ + kb * (BIG ? BREG : 2 * BREG) + ln * 128 + ((c ^ ln) << 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ad) : "memory");
          uint32_t a2[2][4];  // two-word code: (q, q + 1) decoded as one pair
          uint32_t s0, s08, s1, s18;
          broadcast_halves(KPAIR_TRANSPOSED ? kpair_scale_pair<BIG>(kb, scale_rec_word, scale_rec_half, scale6_bias)
                           : pick(pv, q), s0, s08);
          broadcast_halves(KPAIR_TRANSPOSED ? kpair_scale_pair<BIG>(kb, scale_rec_word, scale_rec_half, scale6_bias)
                           : pick(pv, q + 1), s1, s18);
          decode_word_pair(pick(cw, q), pick(cw, q + 1), s0, s08, s1, s18, a2[0], a2[1]);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint32_t am[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) am[i] = a2[h][i];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                         "{%0,%1,%2,%3};"
                         : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                         : "r"(am[0]), "r"(am[1]), "r"(am[2]), "r"(am[3]), "r"(b[2 * h]), "r"(b[2 * h + 1]));
          }
        }
      }
      fence_proxy_async_shared();  // this thread's generic reads of the slot (code words, scales, ldmatrix B)
    } else {
      uint32_t a[8][4];
      // REDUX -> uniform register, so the per-HGMMA descriptor adds can run in the uniform datapath
      // descriptor steps: + (byte offset >> 4) per k16 step (no carry: < 256 KB)
      uint64_t dsc = 0;  // one 64-bit B descriptor per stage, set after the stage's first wgmma.fence
      // K-pair: the stage's code words, loaded before its first wait_group (whose memory clobber would hold each load
      // behind it)
      uint4 cwh[BIG ? 4 : 2];
#pragma unroll
      for (int kb = 0; kb < (BIG ? 4 : 2); ++kb)
        if constexpr (KPAIR_TRANSPOSED) cwh[kb] = STAGE_CODE_WORD((kb >> 1) * 512 + (j * 2 + (kb & 1)) * 32 + lane);
#pragma unroll
      for (int kb = 0; kb < (BIG ? 4 : 2); ++kb) {  // k64 blocks: repack block kb >> 1, half kb & 1
// blocks 2 and 3 reuse block 0 / 1's A registers. Retire the older group first (block kb - 2's wgmmas),
// so ptxas sees the A registers free and does not serialize every HGMMA (ARRIVE + HGMMA + DEPBAR 0 each).
        if ((BIG && kb >= 2) || (DEFER_DRAIN && u_ > 0))
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (DEFER_DRAIN && u_ > 0 && kb == 1)  // the trip's first stage retired: its empty arrive
          mbar_arrive(bars + 8 * (RING_STAGES + (s == 0 ? RING_STAGES - 1 : s - 1)));
        const uint4 cw = KPAIR_TRANSPOSED ? cwh[kb] : STAGE_CODE_WORD((kb >> 1) * 512 + (j * 2 + (kb & 1)) * 32 + lane);
        const uint4 pv = KPAIR_TRANSPOSED ? make_uint4(0u, 0u, 0u, 0u)
            : STAGE_SCALE_PAIR((kb >> 1) * 128 + 64 * (j >> 2) + 8 * (j & 3) + g + 32 * (kb & 1));
#pragma unroll
        // two-word code: k16 steps (2p, 2p + 1) as one pair; same A registers, same HGMMA order
        for (int p = 0; p < 2; ++p) {
          uint32_t s0, s08, s1, s18;
          broadcast_halves(KPAIR_TRANSPOSED ? kpair_scale_pair<BIG>(kb, scale_rec_word, scale_rec_half, scale6_bias)
                           : pick(pv, 2 * p), s0, s08);
          broadcast_halves(KPAIR_TRANSPOSED ? kpair_scale_pair<BIG>(kb, scale_rec_word, scale_rec_half, scale6_bias)
                           : pick(pv, 2 * p + 1), s1, s18);
          decode_word_pair(pick(cw, 2 * p), pick(cw, 2 * p + 1), s0, s08, s1, s18, a[(kb & 1) * 4 + 2 * p],
                           a[(kb & 1) * 4 + 2 * p + 1]);
        }
        fence_regs<NA>(acc);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        // after an aligned wgmma.fence the warp is converged: the REDUX lowers without a divergent fallback and
        // its result stays in a uniform register
        if (kb == 0)
          dsc = ((uint64_t)0x40000040u << 32)
              | __reduce_min_sync(~0u, smem_desc_lo<DESC_NO_MASK>(ring_s + s * STAGE_BYTES + B_OFF));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          if constexpr (N_WIDTH != 0) wgmma_m64n<N_WIDTH>(acc, a[(kb & 1) * 4 + q], dsc);
          else wgmma_m64n16x<NB>(acc, a[(kb & 1) * 4 + q], dsc);
          dsc += q < 3 ? 2ull : (uint64_t)(((BIG ? BREG : 2 * BREG) - 96) >> 4);  // plain add.s64 imm (no split / join)
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      }
      // the slot's code words / scales are all in A registers: fence while the last group runs (deferred drain: the
      // next stage reads only the next slot before this slot's empty arrive)
      fence_proxy_async_shared();
      if (DEFER_DRAIN && u_ < SU - 1) continue;  // the trip's first stage: its last group stays in flight
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fence_regs<NA>(acc);
    }
    mbar_arrive(bars + 8 * (RING_STAGES + s));
  }
  const float sc = gsv * 128.f;
  const int tg = tb * 8 + j;
#pragma unroll
  for (int i = 0; i < NA / 4; ++i) {
    float th[2] = {0.f, 0.f};  // silu_tanh split: tanh(g / 2) of the two columns, issued before the column test
    if constexpr (GATED) {
      th[0] = tanh_approx(acc[4 * i] * sc * 0.5f);
      th[1] = tanh_approx(acc[4 * i + 1] * sc * 0.5f);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = 8 * i + 2 * t + h;
      int pq = 0;
      if constexpr (!GATED) pq = __shfl_sync(~0u, 8 * i < 32 ? pl0 : pl1, col & 31);
      if constexpr (SPLIT_TICKETS && !GATED) {
        // lane ^ 4 holds rows g ^ 1, g ^ 1 + 8 of the same column: one shuffle, then even g stores rows (g, g + 1) and
        // odd g rows (g + 7, g + 8) as one bf16x2 word; quarters 0-3 -> bf16 side rows
        // [4][split_passes][64 cols][HIDDEN_DIM] (sslot: block qq * split_passes + slot)
        const float v0 = acc[4 * i + h] * sc, v1 = acc[4 * i + 2 + h] * sc;
        const bool od = g & 1;
        const float x = __shfl_xor_sync(~0u, od ? v0 : v1, 4);
        if (col < pn) {
          const __nv_bfloat162 b = __floats2bfloat162_rn(od ? x : v0, od ? v1 : x);
          reinterpret_cast<uint32_t*>(side_rows)[(((size_t)sslot * 64 + col) * HIDDEN_DIM + tg * 16 + (g & ~1)
                                          + (od ? 8 : 0)) / 2] = *reinterpret_cast<const uint32_t*>(&b);
          if (qq == 0 && tb == 0 && j == 0 && g == 0) smap[pq] = sslot * 64 + col;  // pair pq's side row
        }
      } else if (col < pn) {
        const size_t p = GATED ? po + col : pq;
        const float v0 = acc[4 * i + h] * sc, v1 = acc[4 * i + 2 + h] * sc;
        if (GATED) {
          const float half_g = v0 * 0.5f;
          out[TILED_INTER
              ? ((size_t)ptb + (size_t)tb * NB + (col >> 4)) * 1024 + (col & 15) * 64 + ((j ^ (col & 7)) << 3) + g
                  : p * HIDDEN_DIM + tg * 8 + g] = __float2bfloat16(silu_tanh_from(half_g, th[h]) * v1);
        } else {
          out[p * HIDDEN_DIM + tg * 16 + g] = __float2bfloat16(v0);
          out[p * HIDDEN_DIM + tg * 16 + g + 8] = __float2bfloat16(v1);
        }
      }
    }
  }
}

// one persistent kernel for w13 then w2 (global work order: all w13 items, then all w2 items). A w2 item of
// expert e may start once all of e's w13 items stored inter: one gpu-scope release add per w13 item (after a consumer-
// only named barrier), one acquire poll by the producer lane per w2 item, then a proxy fence before its TMA reads.
// codes: the code + scale pair blob
struct GemmOperands { const uint4* codes; const float* gs; __nv_bfloat16* out; int ntb; };

// ---- Producer item, specialised at compile time ----
// What: the stage loop is specialised per item on (BIG, NB, H8, TILED), so expect_tx, copy sizes, the B issue (TILED:
//   the tiled-image bulk copies; else the 2D boxes) and offsets are compile-time; ring slot / phase are running
//   counters; per-item bases are hoisted. TILED and wr != nullptr (a w2 item): the first stage's expect_tx (full TX:
//   weights + B) and weight copies go out before the acquire poll of rdy (wr >= need) and the proxy fence, its B copies
//   after (the weights are not w13's output).
// WIDE_ROWS: the hot k128 item (expert_gemm_persistent_wide_kernel); SCALE6: 6-bit stage scales
template <bool BIG, int NB, bool H8, bool TILED, bool SCALE6 = false, bool KPAIR_TRANSPOSED = false,
          bool WIDE_ROWS = false>
__device__ __forceinline__ void produce_item(int it, int& k, int& s, uint32_t& ph, const uint8_t* pb, int po,
                                             const CUtensorMap* tmap, const char* xbi, uint32_t bars, uint32_t ring0,
                                             uint32_t meta_sa,  // meta's shared address
                                             uint64_t pol, int qq = -1, const int* wr = nullptr, int need = 0,
                                             int hnb = 0, int nbr = 0,
                                             bool h8r = false) {  // hnb (WIDE_ROWS): the hot pass's nb
  constexpr int NST = BIG ? K256_CHUNKS : K128_CHUNKS, H = BIG ? 4 : 2, HB = BIG ? BREG : 2 * BREG,
      KW = BIG ? 256 : 128;
  // K-quarter split: quarter's k-chunks
  const int kc0 = qq < 0 ? 0 : qq * (NST / 4), kc1 = qq < 0 ? NST : kc0 + NST / 4;
  // NB == 0 (tiled items): the pass's nb and 8-row case at run time (nbr / h8r), one stage loop per BIG class
  const int nbv = NB ? NB : nbr;
  const bool h8v = NB ? H8 : h8r;
  const uint32_t TX = (BIG ? 18432 + nbv * 8192 : 9216 + nbv * 4096) - (h8v ? (BIG ? 4096 : 2048) : 0)
                          // 6-bit wg scales: 512 / 256 fewer scale bytes
                          - (SCALE6 ? (BIG ? 2048 - 2 * SCALE6_STAGE_BYTES : 1024 - SCALE6_STAGE_BYTES) : 0);
  // 6-bit wg scales: pair blob stride BL / k128 scale bytes SW; K-pair: blob stride BS
  constexpr int BL = SCALE6 ? PAIR_BLOB6_BYTES : PAIR_BLOB_BYTES, SW = SCALE6 ? SCALE6_STAGE_BYTES : 1024,
      BS = KPAIR_TRANSPOSED ? PAIR_BLOB_KPAIR_BYTES : BL;
  static_assert(!WIDE_ROWS || (NB == 4 && !BIG && !H8 && TILED),
                "104-row cut: the hot item is a tiled k128 whole item");
  static_assert(2 * WIDE_B_OFF + 8192 + SW <= STAGE_BYTES, "104-row cut: hot stage copies inside the slot");
  static_assert(!(WIDE_ROWS && KPAIR_TRANSPOSED) || (SCALE6 && PAIR_BLOB6_BYTES + 2 * SW == PAIR_BLOB_KPAIR_BYTES),
                "per-thread scale ownership: hot k128 record = the blob's r128 (768 B, stride 19456)");
  // B half = min(16 nb, 104) rows of its chunk (never past it)
  const uint32_t hot_b_bytes = WIDE_ROWS ? (uint32_t)min(hnb * 2048, WIDE_B_OFF) : 0u;
  // phase 0: the item's first stage (trip count 1: its id, a w2 item's rdy poll, no empty wait here); phase 1: the
  // other stages, where `first` is a compile-time false (no first-stage tests on the producer lane per stage)
#pragma unroll
  for (int phase = 0; phase < 2; ++phase) {
    const bool first = phase == 0;
#pragma unroll 1
    for (int kc = first ? kc0 : kc0 + 1; kc < (first ? kc0 + 1 : kc1); ++kc) {
      if (!first && k >= RING_STAGES) mbar_wait(bars + 8 * (RING_STAGES + s), ph ^ 1u);
      // the converter takes the hot form (and clears WIDE_STAGE_BIT); KPAIR_TRANSPOSED: no converter, plain id, at the
      // item's first stage only (the consumers read meta there only)
      if (!KPAIR_TRANSPOSED || first)
        asm volatile("st.volatile.shared.b32 [%0], %1;" ::"r"(meta_sa + 4 * s),
                     "r"((WIDE_ROWS && !KPAIR_TRANSPOSED) ? (it | WIDE_STAGE_BIT) : it) : "memory");
      const uint32_t full = bars + 8 * s;
      const uint32_t st = ring0 + s * STAGE_BYTES;
      if constexpr (WIDE_ROWS)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                     ::"r"(full), "r"(2 * hot_b_bytes + 8192 + SW) : "memory");
      else asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(full), "r"(TX) : "memory");
      if constexpr (BIG) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, "
                     "[%3], %4;\n"
                     ::"r"(st + C_OFF), "l"(pb + (size_t)kc * BS), "n"(BL), "r"(full), "l"(pol) : "memory");
      } else {
        const uint8_t* q = pb + (size_t)(kc >> 1) * BS;
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, "
            "[%3], %4;\n"
            ::"r"(st + (WIDE_ROWS ? WIDE_CODES_OFF : C_OFF)), "l"(q + (kc & 1) * 8192), "n"(8192), "r"(full), "l"(pol)
            : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, "
                     "[%3], %4;\n"
                     ::"r"(st + (WIDE_ROWS ? WIDE_SCALES_OFF : S_OFF)),
                     "l"(q + (KPAIR_TRANSPOSED ? PAIR_BLOB6_BYTES : 16384) + (kc & 1) * SW), "n"(SW), "r"(full),
                     "l"(pol)
                     : "memory");
      }
      if constexpr (TILED) {  // B from the tiled image; inter rows of expert e (w13 items' stores) gate them
        if (first && wr) {
          for (uint32_t n = 0; ld_acquire_gpu(wr) < need;) spin_bound(n);
          asm volatile("fence.proxy.async.global;" ::: "memory");
          wr = nullptr;
        }
        // chunks of the pass's tiled image, full boxes
        const char* xb = xbi + (size_t)kc * H * nbv * 2048;
        // B half h = the first min(16 nb, 104) rows of image chunk 2 kc + h (stride nb 2048) at h * WIDE_B_OFF
        if constexpr (WIDE_ROWS) {
  #pragma unroll
          for (int h = 0; h < 2; ++h)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         ::"r"(st + B_OFF + h * WIDE_B_OFF), "l"(xbi + (size_t)(2 * kc + h) * hnb * 2048),
                         "r"(hot_b_bytes), "r"(full) : "memory");
        } else if (!h8v && nbv * 2048 == HB) {
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(st + B_OFF), "l"(xb), "r"(H * nbv * 2048), "r"(full) : "memory");
        } else {
  #pragma unroll
          for (int h = 0; h < H; ++h)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         ::"r"(st + B_OFF + h * HB), "l"(xb + (size_t)h * nbv * 2048), "r"(h8v ? 1024 : nbv * 2048),
                         "r"(full) : "memory");
        }
      } else {
        const int kx = kc * KW;
  #pragma unroll
        for (int i = 0; i < NB; ++i)
  #pragma unroll
          for (int h = 0; h < H; ++h)
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, "
                         "%3}], [%4];\n"
                         ::"r"(st + B_OFF + h * HB + i * 2048), "l"(tmap), "r"(kx + h * 64),
                           "r"(po + 16 * i), "r"(full)
                         : "memory");
      }
      ++k;
      if (++s == RING_STAGES) { s = 0; ph ^= 1u; }
    }
  }
}

// 104-row cut: the hot producer item in a function of its own (noinline: its own register allocation, so
// produce_items's normal stage loops keep theirs).
template <bool SCALE6, bool KPAIR_TRANSPOSED>  // KPAIR_TRANSPOSED: K-pair blob stride / k128 record
__device__ __noinline__ uint3 produce_wide_item(int it, int k, int s, uint32_t ph, const uint8_t* pb, int po,
                                                const char* xbi, uint32_t bars, uint32_t ring0, uint32_t meta_sa,
                                                uint64_t pol, const int* wr, int need, int nb) {
  // tiled image, weights first
  produce_item<false, 4, false, true, SCALE6, KPAIR_TRANSPOSED, true>(it, k, s, ph, pb, po, nullptr, xbi, bars, ring0,
                                                                      meta_sa, pol, -1, wr, need, nb);
  return make_uint3((uint32_t)k, (uint32_t)s, ph);
}
// TILED: the tiled form (Route.tiled) (B from the tiled image by bulk copies, K-quarter split tickets, weights first,
// ordinal records); WIDE_ROWS: 104-row cut (expert_gemm_persistent_wide_kernel); SCALE6: 6-bit scales
template <bool TILED = false, bool SCALE6 = false, bool KPAIR_TRANSPOSED = false, bool WIDE_ROWS = false>
__device__ __forceinline__ void produce_items(const RouteTables& T, const GemmOperands op13, const GemmOperands op2,
                                             int lo, int t13, int total, int* ctr, int* rdy, uint8_t* ring,
                                             uint32_t bars, volatile int* meta, const CUtensorMap* tm13,
                                             const CUtensorMap* tm2, const CUtensorMap* tm13_8row,
                                             const CUtensorMap* tm2_8row, int t2s, const int4* orp,
                                             const char* xgt) {  // TILED: the xg pointer
  int k = 0, s = 0;
  uint32_t ph = 0;
  uint32_t ring0 = (uint32_t)__cvta_generic_to_shared(ring),
           meta_sa = (uint32_t)__cvta_generic_to_shared(const_cast<int*>(meta));
  // bars / ring0 / meta_sa as registers: the stage loop adds slot offsets instead of re-deriving the addresses
  asm volatile("" : "+r"(bars), "+r"(ring0), "+r"(meta_sa));
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  while (true) {
    // What: the wide producer takes the ticket and decodes the item before its slot wait (just before stage 0)
    if (!WIDE_ROWS && k >= RING_STAGES) mbar_wait(bars + 8 * (RING_STAGES + s), ph ^ 1u);
    // wide kernel: the first item (k == 0) is blockIdx.x, so the tickets start at gridDim.x
    // one-lane ticket: the %laneid guard (persistent_gemm_body) keeps ptxas from aggregating it (VOTEU / FLO / POPC)
    const int it = !WIDE_ROWS ? atomicAdd(ctr, 1) : k == 0 ? (int)blockIdx.x : atomicAdd(ctr, 1) + (int)gridDim.x;
    if (it >= total) {
      if (WIDE_ROWS && k >= RING_STAGES) mbar_wait(bars + 8 * (RING_STAGES + s), ph ^ 1u);
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the combine may launch
      meta[s] = -1;
      mbar_arrive(bars + 8 * s);
      return;
    }
    const bool gated = it < t13;
    const uint4* pc = gated ? op13.codes : op2.codes;
    const int pntb = gated ? op13.ntb : op2.ntb;
    int e, pass, tb, qq = -1;
    int4 pass_record = make_int4(0, 0, 0, 0);
    if constexpr (TILED) {  // ordinal record: the item's packed ordinal record (one LDS.128)
      int itm = it, sh = 6;
      if (!gated) { itm = split_ticket_item(it - t13, t2s, qq); sh = 5; }
      if (WIDE_ROWS && k == 0 && gated) {  // self-start: the producer's own record (bar_s word after tbar)
        asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(pass_record.x), "=r"(pass_record.y), "=r"(pass_record.z), "=r"(pass_record.w)
                     : "r"(bars + 8 * (3 * RING_STAGES + 1)));
      } else {
        if constexpr (WIDE_ROWS) mbar_wait(bars + 8 * 3 * RING_STAGES, 0);  // tbar: warp 0 packed the records
        pass_record = orp[itm >> sh];
      }
      tb = itm & ((1 << sh) - 1); e = pass_record.x & 0xff; pass = 0;
    } else {
      decode_item(T, gated ? it : it - t13, pntb, e, pass, tb);  // qq stays -1: whole items only
    }
    const int po = (TILED) ? pass_record.y : T.po[pass], pn = (TILED) ? pass_record.z : T.pn[pass], nb = (pn + 15) >> 4;
    const bool h8 = pn <= 8;
    const CUtensorMap* tmap = gated ? (h8 ? tm13_8row : tm13) : (h8 ? tm2_8row : tm2);
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(pc)
        + (((size_t)(lo + e) * pntb + tb) * K128_CHUNKS >> 1) * (size_t)(KPAIR_TRANSPOSED ? PAIR_BLOB_KPAIR_BYTES
                                                                         : SCALE6 ? PAIR_BLOB6_BYTES : PAIR_BLOB_BYTES);
    // TILED: the ordinal record's box base
    const char* xbi = TILED ? (gated ? xgt : reinterpret_cast<const char*>(op13.out)) + (size_t)pass_record.w * 2048
                            : nullptr;
    const int* wr = nullptr;  // TILED w2 item: produce_item polls rdy after the stage-0 weight copies
    const int need = TILED ? op13.ntb * (pass_record.x >> 8) : 0;
    if (TILED && !gated) wr = rdy + e;
    if (!TILED && !gated) {  // inter rows of expert e: wait for all its w13 items (op13.ntb row blocks per pass)
      const int need = op13.ntb * T.np[e];
      for (uint32_t n = 0; ld_acquire_gpu(rdy + e) < need;) spin_bound(n);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
// one instance per class: whole items pass qq = -1, so a K-quarter ticket runs the code its SM already ran
#define PRODUCE_ITEM(BIG_, NB_, H8_) produce_item<BIG_, NB_, H8_, TILED, SCALE6, KPAIR_TRANSPOSED>( \
                                       it, k, s, ph, pb, po, tmap, xbi, bars, ring0, meta_sa, pol, qq, wr, need)
    if (WIDE_ROWS && k >= RING_STAGES) mbar_wait(bars + 8 * (RING_STAGES + s), ph ^ 1u);
    if constexpr (TILED) {
      // 104-row cut: nb 5-7 = a hot pass (whole item: the K-quarter split tail holds none)
      if (WIDE_ROWS && nb > 4) {
        const uint3 r = produce_wide_item<SCALE6, KPAIR_TRANSPOSED>(it, k, s, ph, pb, po, xbi, bars, ring0, meta_sa,
                                                                    pol, wr, need, nb);
        k = (int)r.x; s = (int)r.y; ph = r.z;
      } else if (nb <= 2) {
        produce_item<true, 0, false, TILED, SCALE6, KPAIR_TRANSPOSED>(it, k, s, ph, pb, po, tmap, xbi, bars, ring0,
                                                                      meta_sa, pol, qq, wr, need, 0, nb, h8);
      } else {
        produce_item<false, 0, false, TILED, SCALE6, KPAIR_TRANSPOSED>(it, k, s, ph, pb, po, tmap, xbi, bars, ring0,
                                                                       meta_sa, pol, qq, wr, need, 0, nb);
      }
    } else {
      switch (nb) {
        case 1: if (h8) PRODUCE_ITEM(true, 1, true); else PRODUCE_ITEM(true, 1, false); break;
        case 2: PRODUCE_ITEM(true, 2, false); break;
        case 3: PRODUCE_ITEM(false, 3, false); break;
        default: PRODUCE_ITEM(false, 4, false); break;
      }
    }
#undef PRODUCE_ITEM
  }
}

// ---- 104-row cut: expert_gemm_persistent_wide_kernel ----
// What: on the 104-row cut routes, passes of 65..104 rows run one HGMMA.64x104x16 k128 item instead of two passes of <=
//   64. expert_gemm_persistent_kernel has no wide-row forms; this kernel carries them.
// 104-row cut: hot item of expert_gemm_persistent_wide_kernel (pass of 65..104 rows): one HGMMA.64x104x16 k128 item; B
// halves at 0 / WIDE_B_OFF, codes WIDE_CODES_OFF, prep WIDE_SCALES_OFF, A double-buffered per k16. Output column n
// depends only on B row n, so B rows >= pn (rows past the copied 16 nb, stale slot bytes) reach no stored value:
// columns >= pn are never stored. Epilogue: CW columns per trip, then the accumulators shift down CW columns.
// KPAIR_TRANSPOSED (K-pair): per-thread k128 record at WIDE_SCALES_OFF, full[s]
// HGMMA_N: the pass's HGMMA width, >= pn
template <bool GATED, bool KPAIR_TRANSPOSED = false, bool DESC_NO_MASK = false, int HGMMA_N = WIDE_PASS_ROWS>
__device__ __forceinline__ void consume_wide_item(RingPos& k, uint32_t ring_s, uint32_t bars, const int* rt,
                                            const float* gs, __nv_bfloat16* out, int lo, int e, int tb, int po, int pn,
                                            int ptb) {
  constexpr int NA = HGMMA_N / 2, HG = 2, CW = 8 * HG;
  static_assert(32 % CW == 0, "104-row cut: epilogue trip width (the plist window moves every 32 columns)");
  const int tid = threadIdx.x, lane = tid & 31, j = tid >> 5, g = lane >> 2, t = lane & 3;
  uint32_t scale6_bias = 0x7C007C00u | ((uint32_t)lo >> 31), scale_owner_tid = tid;  // as consume_item
  if constexpr (KPAIR_TRANSPOSED) opaque_u32_pair(scale6_bias, scale_owner_tid);
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
// w2 plist rows 0-31 | 32-63 << 16 and 64-95 | 96-103 << 16, issued before the stage loop. Two 16-bit-packed registers
// per lane hold the pass's pair ids (MAX_PAIRS <= 65536), so the 104-row window takes two registers per lane, not four.
  static_assert(MAX_PAIRS <= 65536, "104-row cut: plist pair ids fit 16 bits");
  uint32_t plA = 0, plB = 0;
  if constexpr (!GATED) {
    if (lane < pn) plA = rt[ROUTE_PAIR_LIST + po + lane];
    if (lane + 32 < pn) plA |= (uint32_t)rt[ROUTE_PAIR_LIST + po + 32 + lane] << 16;
    if (lane + 64 < pn) plB = rt[ROUTE_PAIR_LIST + po + 64 + lane];
    if (lane + 96 < pn) plB |= (uint32_t)rt[ROUTE_PAIR_LIST + po + 96 + lane] << 16;
  }
  const float scp = (KPAIR_TRANSPOSED && !GATED) ? gs[lo + e] * 128.f : 0.f;  // gs before the stage loop
  for (int kc = 0; kc < K128_CHUNKS; ++kc, k.adv()) {
    const int s = k.s();
    mbar_wait(bars + 8 * ((KPAIR_TRANSPOSED ? 0 : 2 * RING_STAGES) + s), k.ph());  // K-pair: full[s] (no converter)
    const uint32_t stage_addr = ring_s + s * STAGE_BYTES;
    // K-pair: the thread's k128 6-bit scale record (the hot producer puts it at WIDE_SCALES_OFF)
    uint32_t scale_rec_word = 0u, scale_rec_half = 0u;
    if constexpr (KPAIR_TRANSPOSED) {
      scale_rec_half = ld_shared_u16(stage_addr + WIDE_SCALES_OFF + 2 * scale_owner_tid);
      scale_rec_word = __byte_perm(scale_rec_half, ld_shared_u8(stage_addr + WIDE_SCALES_OFF + 512 + scale_owner_tid),
                                   0x2410);
    }
    uint32_t ah[2][4];
    uint64_t dsc = 0;  // set after the stage's first wgmma.fence (see consume_item)
    // K-pair: the stage's code words, loaded before its first wait_group (whose memory clobber would hold each load
    // behind it)
    uint4 cwh[2];
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
      if constexpr (KPAIR_TRANSPOSED)
        cwh[kb] = ld_shared_v4(stage_addr + WIDE_CODES_OFF + 16 * ((j * 2 + kb) * 32 + lane));
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const uint4 cw = KPAIR_TRANSPOSED ? cwh[kb]
          : ld_shared_v4(stage_addr + WIDE_CODES_OFF + 16 * ((j * 2 + kb) * 32 + lane));
      const uint4 pv = KPAIR_TRANSPOSED ? make_uint4(0u, 0u, 0u, 0u)
          : ld_shared_v4(stage_addr + WIDE_SCALES_OFF + 16 * (64 * (j >> 2) + 8 * (j & 3) + g + 32 * kb));
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint32_t s0, s08, s1, s18;
        broadcast_halves(KPAIR_TRANSPOSED ? kpair_scale_pair<false>(kb, scale_rec_word, scale_rec_half, scale6_bias)
                         : pick(pv, 2 * p), s0, s08);
        broadcast_halves(KPAIR_TRANSPOSED ? kpair_scale_pair<false>(kb, scale_rec_word, scale_rec_half, scale6_bias)
                         : pick(pv, 2 * p + 1), s1, s18);
        const uint32_t w0 = pick(cw, 2 * p), w1 = pick(cw, 2 * p + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int stp = kb * 4 + 2 * p + h;  // k16 step of the stage; ah[stp & 1] was last read by step stp - 2
          if (stp >= 2) asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (h == 0) decode_word_pair_lo(w0, w1, s0, s08, ah[stp & 1]);
          else decode_word_pair_hi_r(w0, w1, __funnelshift_l(w0, w0, 14), s1, s18, ah[stp & 1]);
          fence_regs<NA>(acc);
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          if (stp == 0)
            dsc = ((uint64_t)0x40000040u << 32)
                | __reduce_min_sync(~0u, smem_desc_lo<DESC_NO_MASK>(stage_addr + B_OFF));
          wgmma_m64n<HGMMA_N>(acc, ah[stp & 1], dsc);
          dsc += (stp & 3) < 3 ? 2ull : (uint64_t)((WIDE_B_OFF - 96) >> 4);  // + 32 B per k16; k64 block 1 = B half 1
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        }
      }
    }
    fence_proxy_async_shared();  // the slot's code words / scales are in A registers: fence while the last group runs
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fence_regs<NA>(acc);
    mbar_arrive(bars + 8 * (RING_STAGES + s));
  }
  // gs after the stage loop (see the plist note; KPAIR_TRANSPOSED w2: before)
  const float sc = (KPAIR_TRANSPOSED && !GATED) ? scp : gs[lo + e] * 128.f;
  if constexpr (GATED) {
// tiled inter (TILED_INTER): element ((ptb + tb nb + (col >> 4)) 1024 + (col & 15) 64 + ((j ^ (col & 7)) << 3) + g) =
// this base + 64 (8 i + h) + ((j ^ (2 t + h)) << 3) with col = c0 + 8 i + 2 t + h (16 x 64 = 1024; col & 7 = 2 t + h)
    __nv_bfloat16* ob = out + ((size_t)ptb + (size_t)tb * ((pn + 15) >> 4)) * 1024 + g + 128 * t;
    const int x0 = (j ^ (2 * t)) << 3, x1 = (j ^ (2 * t + 1)) << 3;
#pragma unroll 1
    for (int c0 = 0; c0 < pn; c0 += CW, ob += 64 * CW) {
#pragma unroll
      for (int i = 0; i < HG; ++i) {
        // silu_tanh split: tanh(g / 2) of the two columns, issued before the column test
        const float th[2] = {tanh_approx(acc[4 * i] * sc * 0.5f), tanh_approx(acc[4 * i + 1] * sc * 0.5f)};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (c0 + 8 * i + 2 * t + h < pn) {
            const float half_g = acc[4 * i + h] * sc * 0.5f, v1 = acc[4 * i + 2 + h] * sc;
            ob[64 * (8 * i + h) + (h ? x1 : x0)] = __float2bfloat16(silu_tanh_from(half_g, th[h]) * v1);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < NA - 4 * HG; ++i) acc[i] = acc[i + 4 * HG];
    }
  } else {
    __nv_bfloat16* ow = out + (tb * 8 + j) * 16 + g;
#pragma unroll 1
    for (int c0 = 0; c0 < pn; c0 += CW) {
#pragma unroll
      for (int i = 0; i < HG; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int cl = 8 * i + 2 * t + h;
          const int pq = __shfl_sync(~0u, plA, (c0 & 31) + cl) & 0xffff;
          if (c0 + cl < pn) {
            ow[(size_t)pq * HIDDEN_DIM] = __float2bfloat16(acc[4 * i + h] * sc);
            ow[(size_t)pq * HIDDEN_DIM + 8] = __float2bfloat16(acc[4 * i + 2 + h] * sc);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < NA - 4 * HG; ++i) acc[i] = acc[i + 4 * HG];
      if (((c0 + CW) & 31) == 0) { plA = (plA >> 16) | (plB << 16); plB >>= 16; }  // next 32-column plist window
    }
  }
}

// EXACT_PAIRS: bs 256 instance; WIDE_ROWS: 104-row cut (expert_gemm_persistent_wide_kernel)
template <bool GATED, bool TILED = false, bool SPLIT_TICKETS = false, bool KPAIR_TRANSPOSED = false,
          bool WIDE_ROWS = false, bool DESC_NO_MASK = false, bool EXACT_PAIRS = false>
__device__ __forceinline__ void consume_dispatch(RingPos& k, uint8_t* ring, uint32_t ring_s, uint32_t bars,
                                                 const int* rt, const GemmOperands P, int lo, int e, int tb, int po,
                                                 int pn, int ptb = 0, int qq = -1, int sslot = 0,
                                                 float* side_rows = nullptr, int* smap = nullptr) {
  if constexpr (!TILED) asm volatile("" : "+r"(bars));  // no per-stage S2UR / UMOV / UIADD3 / ULEA re-materialisation
  if constexpr (TILED) asm volatile("" : "+r"(ring_s));  // ring base pinned on TILED instances
// consume_item's instance for (NB_, N8_, N_WIDTH = NW_), the other template arguments and every argument passed through
#define CONSUME(NB_, N8_, NW_) \
  consume_item<GATED, NB_, N8_, NW_, SPLIT_TICKETS, TILED, KPAIR_TRANSPOSED, WIDE_ROWS, DESC_NO_MASK, EXACT_PAIRS>( \
      k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, side_rows, smap)
  switch ((pn + 15) >> 4) {
    case 1:
      if (pn <= 8) CONSUME(1, true, 0);
      else CONSUME(1, false, 0);
      break;
    case 2:  // 8-granular N24 / N40 / N56 classes (the last 8-row group of the pass is padding-free)
      if (TILED && pn <= 24) CONSUME(2, false, 24);
      else CONSUME(2, false, 0);
      break;
    case 3:
      if (TILED && pn <= 40) CONSUME(3, false, 40);
      else CONSUME(3, false, 0);
      break;
    default:
      if (TILED && pn <= 56) CONSUME(4, false, 56);
      else if constexpr (WIDE_ROWS && !SPLIT_TICKETS) {  // 104-row cut: pn 65..104 = a hot item
        if (pn > PASS_MAX_ROWS) {
          if constexpr (EXACT_PAIRS) {  // bs 256: passes of <= 80 rows on m64n80
            if (pn <= 80)
              consume_wide_item<GATED, KPAIR_TRANSPOSED, DESC_NO_MASK, 80>(k, ring_s, bars, rt, P.gs, P.out, lo, e, tb,
                                                                           po, pn, ptb);
            else
              consume_wide_item<GATED, KPAIR_TRANSPOSED, DESC_NO_MASK>(k, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po,
                                                                       pn, ptb);
          } else
            consume_wide_item<GATED, KPAIR_TRANSPOSED, DESC_NO_MASK>(k, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po,
                                                                     pn, ptb);
        } else CONSUME(4, false, 0);
      } else CONSUME(4, false, 0);
      break;
  }
#undef CONSUME
}

// ---- Ordinal record ----
// What: per-ordinal pass data sits in one 16 B record, so a consumer reads one LDS.128 per item.
// Warp 0 packs 64 records (expert | passes of the expert << 8, pass offset, pass rows, TILED box base) over T.po / T.pn
// (neither is read again on the TILED instances). The box base 64 * sum(nb of passes before p) comes from a warp
// scan of T.pn (route_gather_kernel's tbr formula).
// SELF_NT > 0 (wide kernel): the producer and converter warps have left; warp 0's 32 lanes release the records
// on tbar (count 32) for the self-started producer, and the SELF_NT consumer threads sync on named barrier 2.
template <int SELF_NT = 0>
__device__ __forceinline__ void table_sync() {
  if constexpr (SELF_NT > 0) asm volatile("bar.sync 2, %0;" ::"n"(SELF_NT) : "memory");
  else __syncthreads();
}
template <int SELF_NT = 0>
__device__ __forceinline__ void pack_ordinal_records(RouteTables& T, int4* const orp, int tid, int warp,
                                                     uint32_t tbar = 0) {
  if (warp == 0) {
    const int lane = tid & 31, np_ = T.npass;
    const int nb0 = lane < np_ ? (T.pn[lane] + 15) >> 4 : 0, nb1 = lane + 32 < np_ ? (T.pn[lane + 32] + 15) >> 4 : 0;
    int s0 = nb0, s1 = nb1;
    for (int o = 1; o < 32; o <<= 1) {
      const int u0 = __shfl_up_sync(~0u, s0, o), u1 = __shfl_up_sync(~0u, s1, o);
      if (lane >= o) { s0 += u0; s1 += u1; }
    }
    const int b0 = s0 - nb0, b1 = __shfl_sync(~0u, s0, 31) + s1 - nb1;  // sum nb of passes before lane / lane + 32
    int4 r0 = make_int4(0, 0, 0, 0), r1 = r0;
    const int p0 = lane < np_ ? T.ord[lane] : 0, p1 = lane + 32 < np_ ? T.ord[lane + 32] : 0;
    const int t00 = __shfl_sync(~0u, b0, p0 & 31), t01 = __shfl_sync(~0u, b1, p0 & 31);
    const int t10 = __shfl_sync(~0u, b0, p1 & 31), t11 = __shfl_sync(~0u, b1, p1 & 31);
    if (lane < np_) {
      const int e = T.pe[p0]; r0 = ordinal_record(e, T.np[e], T.po[p0], T.pn[p0], p0 < 32 ? t00 : t01);
    }
    if (lane + 32 < np_) {
      const int e = T.pe[p1]; r1 = ordinal_record(e, T.np[e], T.po[p1], T.pn[p1], p1 < 32 ? t10 : t11);
    }
    __syncwarp();  // all reads of T.po / T.pn done before the overlay is written
    if (lane < np_) orp[lane] = r0;
    if (lane + 32 < np_) orp[lane + 32] = r1;
    if constexpr (SELF_NT > 0) mbar_arrive(tbar);
  }
  table_sync<SELF_NT>();
}

// Warp 9 (not with KPAIR_TRANSPOSED): converts every stage's scales until the queue's end.
// wgmma_scale6: 6-bit wg scales.
template <bool WIDE_ROWS>
__device__ __forceinline__ void convert_all_stages(uint8_t* ring, uint32_t bars, const volatile int* meta_s,
                                                   int wgmma_scale6) {
  if (wgmma_scale6) {
    // 6-bit wg scales: the base-96 bias in a register ptxas cannot fold (wgmma_scale6 is 0 / 1)
    const uint32_t scale6_bias = 0x7C007C00u | ((uint32_t)wgmma_scale6 >> 31);
    for (int q = 0; convert_stage_scales<true, WIDE_ROWS>(ring, bars, q, meta_s, scale6_bias); ++q) {}
    return;
  }
  for (int q = 0; convert_stage_scales<false, WIDE_ROWS>(ring, bars, q, meta_s); ++q) {}
}

// The weight ring's 1 KB-aligned base in dynamic smem: its shared address (ring_s) and generic pointer (returned).
__device__ __forceinline__ uint8_t* ring_base(uint8_t* dyn_raw, uint32_t& ring_s) {
  const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(dyn_raw);
  ring_s = (raw_s + 1023u) & ~1023u;
  return dyn_raw + (ring_s - raw_s);
}

// ---- Queue helpers: shared by the consumers' table build, the wide kernel's self-started producer and (its queue
// order) write_first_ordinals ----
// hot_first_order: the item queue's pass order, one warp. Passes largest first by 16-row blocks nb (4, 3, 2, 1;
// stable); HOT5 (104-row cut): passes of > 64 rows (nb 5-7) lead as one bucket (wide_queue_bucket), one ballot round
// more. nb_of(p0) = nb of pass p0 + lane (read only for passes < T.npass); at(p, j) runs on pass p's lane with its
// ordinal j. Returns the hot count (HOT5; else 0). Functors, not lambdas: nvcc 13.0's front end aborts (il.c
// i_copy_expr_tree) on lambdas passed here in a host + device build.
struct PassBlocksTable {  // the consumers' table build: nb from T.pn
  const RouteTables& T; int lane;
  __device__ __forceinline__ int operator()(int p0) const { return (T.pn[p0 + lane] + 15) >> 4; }
};
struct StoreOrdinal {  // T.ord[j] = p
  RouteTables& T;
  __device__ __forceinline__ void operator()(int p, int j) const { T.ord[j] = p; }
};
template <bool HOT5, class NbOf, class At>
__device__ __forceinline__ int hot_first_order(const RouteTables& T, int lane, NbOf nb_of, At at) {
  int c = 0, hot = 0;
  for (int b = HOT5 ? 5 : 4; b >= 1; --b) {
    for (int p0 = 0; p0 < T.npass; p0 += 32) {
      const int p = p0 + lane;
      const bool hit = p < T.npass && (HOT5 ? wide_queue_bucket(nb_of(p0)) : nb_of(p0)) == b;
      const unsigned m = __ballot_sync(~0u, hit);
      if (hit) at(p, c + __popc(m & ((1u << lane) - 1)));
      c += __popc(m);
    }
    if (HOT5 && b == 5) hot = c;
  }
  return hot;
}
// queue_counts: t13 w13 items, then the w2 items; TILED: the last spe w2 passes in queue order
// (at most split_passes; HOT5: never one of the hot passes that lead the order) are four K-quarter tickets per item.
struct QueueCounts { int t13, t2s, total; };
// npass by reference: the consumers' T.npass stays a shared-memory operand (by value moves the non-wide TILED SASS)
template <bool TILED, bool HOT5>
__device__ __forceinline__ QueueCounts queue_counts(const int& npass, int hot, int split_passes, int ntb13, int ntb2) {
  int spe = TILED ? min(split_passes, npass) : 0;
  if constexpr (HOT5) spe = min(spe, npass - hot);
  const int t2s = (npass - spe) * ntb2;
  const int t13 = npass * ntb13, total = t13 + npass * ntb2 + 3 * spe * ntb2;
  return {t13, t2s, total};
}
// produce_queue: the producer lane's produce_items (callers hold the %laneid guard); 6-bit or K-pair scales take the
// SCALE6 form. xg0: the wide kernel's xg pointer (loaded before the table barriers); the other tiled forms read it
// here; untiled forms take no xg pointer.
template <bool TILED, bool KPAIR_TRANSPOSED, bool WIDE_ROWS, int RT_SHIFT>
__device__ __forceinline__ void produce_queue(const RouteTables& T, const GemmOperands Q13, const GemmOperands Q2,
        int lo, const QueueCounts q, const int* rt, uint8_t* ring, uint32_t bars, volatile int* meta_s,
        const CUtensorMap* tm13, const CUtensorMap* tm2, const CUtensorMap* tm13_8row, const CUtensorMap* tm2_8row,
        const int4* orp, const char* xg0, int wgmma_scale6) {
  int* ctr = const_cast<int*>(rt) + ROUTE_WORK_COUNTERS + RT_SHIFT;
  int* rdy = const_cast<int*>(rt) + ROUTE_W13_DONE + RT_SHIFT;
  const char* xg = WIDE_ROWS ? xg0 : TILED
      ? reinterpret_cast<const char*>(*reinterpret_cast<const unsigned long long*>(rt + ROUTE_XG_POINTER + RT_SHIFT))
      : nullptr;
  if (KPAIR_TRANSPOSED || wgmma_scale6)
    produce_items<TILED, true, KPAIR_TRANSPOSED, WIDE_ROWS>(T, Q13, Q2, lo, q.t13, q.total, ctr, rdy, ring, bars,
                                                           meta_s, tm13, tm2, tm13_8row, tm2_8row, q.t2s, orp, xg);
  else
    produce_items<TILED, false, false, WIDE_ROWS>(T, Q13, Q2, lo, q.t13, q.total, ctr, rdy, ring, bars, meta_s, tm13,
                                                 tm2, tm13_8row, tm2_8row, q.t2s, orp, xg);
}
// self_start_producer: the wide kernel's producer warp, without the table barriers. Its first item is blockIdx.x (a
// w13 item when < t13): r, the record of ordinal blockIdx.x >> 6, and fh = npass | hot passes << 8 come from the route
// kernel (write_first_ordinals); r is stored after tbar for produce_items (read back at k == 0). Later items read the
// records after tbar.
template <bool KPAIR_TRANSPOSED>
__device__ __forceinline__ void self_start_producer(const RouteTables& T, const int* rt, int lo,
        const GemmOperands Q13, const GemmOperands Q2, const CUtensorMap* tm13, const CUtensorMap* tm2,
        const CUtensorMap* tm13_8row, const CUtensorMap* tm2_8row, int split_passes, int wgmma_scale6, int4 r, int fh,
        uint8_t* dyn_raw, uint32_t bars, volatile int* meta_s, const char* xg0) {
  fh = __reduce_or_sync(~0u, fh);  // warp-uniform: the item counts stay on the uniform datapath
  const QueueCounts q = queue_counts<true, true>(fh & 0xff, fh >> 8, split_passes, Q13.ntb, Q2.ntb);
  uint32_t ln;
  asm("mov.u32 %0, %%laneid;" : "=r"(ln));
  if (ln == 0) {  // a %laneid guard: ptxas issues the producer's bulk copies from uniform registers, no ELECT loop
    asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" ::"r"(bars + 8 * (3 * RING_STAGES + 1)), "r"(r.x),
                 "r"(r.y), "r"(r.z), "r"(r.w) : "memory");
    uint32_t ring_s;
    produce_queue<true, KPAIR_TRANSPOSED, true, 0>(T, Q13, Q2, lo, q, rt, ring_base(dyn_raw, ring_s), bars, meta_s,
                                                   tm13, tm2, tm13_8row, tm2_8row, reinterpret_cast<const int4*>(T.po),
                                                   xg0, wgmma_scale6);
  }
}

// ==== expert_gemm_persistent_kernel ====
// Inputs:  tm13 / tm13_8row: 16- / 8-row TMA maps of xg, tm2 / tm2_8row: of inter
//          (8-row boxes for passes of <= 8 rows); rt: the route table (RT_SHIFT: its BIG_PAIRS layout); lo; op13 / op2:
//          per GEMM the wgmma pair blob (codes + scales per k128 / k256 stage), gs, output and row-block count;
//          side_rows, split_passes: K-quarter side rows and the requested split pass count; wgmma_scale6: 6-bit stage
//          scales.
// Outputs: inter bf16 = silu(gate) * up (TILED: the tiled B image); y bf16 [P, H], rows of local pairs; TILED: the
//          K-quarter split passes' four partials as bf16 side rows in side_rows, with their entries in rt's pair ->
//          side row map, instead of y rows.
// Grid:    min(grid, co-resident CTAs) x 320 threads (288 with KPAIR_TRANSPOSED), 2 CTAs per SM; persistent: tickets
//          from one counter in rt hand out all w13 items, then all w2 items; in each GEMM passes go largest first (by
//          16-row blocks,
//          stable), each pass's 128-row weight blocks in order; TILED: each item of the last split_passes w2 passes is
//          four K-quarter tickets.
// Warps:   warps 0-7 consumers (two warpgroups, warp j = 16-row tile j of the 128-row block): decode codes into A
//          registers, wgmma against B in the slot (mma.sync m16n8k16 for passes of <= 8 rows), epilogue. Warp 8
//          producer (lane 0): ticket, weight blob by bulk copies and B rows by TMA (TILED: bulk copies of the tiled
//          image) into a RING_STAGES-slot ring. Warp 9 (not with KPAIR_TRANSPOSED, whose consumers decode per-thread
//          scale records): converts each stage's scales to bf16x2 in place.
// Forms:   TILED (Route.tiled): B from the tiled image, pass widths in 8-row steps (N 24 / 40 / 56 too), K-quarter
//          split tickets, a w2 item's first weight copies before its rdy poll, tile counts constant with per-pass data
//          in one 16 B record, the ticket atom under a %laneid guard. KPAIR_TRANSPOSED (Route.kpair): the K-pair blob,
//          per-thread scale records, no converter warp. RT_SHIFT: the BIG_PAIRS instance (untiled K-pair; rt fields
//          after the pair list ROUTE_BIG_SHIFT ints up).
// Sync:    per slot mbarriers full (bytes) / empty (consumer threads) / ready (converter; KPAIR_TRANSPOSED consumers
//          wait on full), try_wait loops unbounded; a w2 item of expert e waits (producer, acquire poll of rdy[e],
//          bounded: trap at SPIN_MAX) for all of e's w13 items, each released by red.release.gpu after a consumer-only
//          bar.sync 1, then fence.proxy.async before its TMA reads of inter. griddepcontrol.wait for
//          route_gather_kernel; the producer issues launch_dependents once the queue is drained.
// Precision: bf16 operands, fp32 wgmma accumulation; SiLU g/2 (1 + tanh.approx(g/2)), fp32; inter / y bf16; K-quarter
//          partials rounded to bf16.
// ---- persistent_gemm_body: expert_gemm_persistent_kernel and expert_gemm_persistent_wide_kernel ----
// What: the one body of both kernels; WIDE_ROWS_KERNEL selects the wide kernel's 104-row cut (hot-pass bucket first, no
//   hot pass in the K-quarter tail, wide produce / convert / consume forms), EXACT_PAIRS its bs 256 instance. Each
//   __global__ entry below only calls it, so names, parameters and instances stay those of the two kernels.
template <bool TILED, bool KPAIR_TRANSPOSED, int RT_SHIFT, bool WIDE_ROWS_KERNEL, bool EXACT_PAIRS>
__device__ __forceinline__ void persistent_gemm_body(const CUtensorMap& tm13, const CUtensorMap& tm2,
        const int* __restrict__ rt, int lo, const GemmOperands op13, const GemmOperands op2,
        const CUtensorMap& tm13_8row, const CUtensorMap& tm2_8row, float* __restrict__ side_rows, int split_passes,
        int wgmma_scale6) {  // 6-bit stage scales
  extern __shared__ uint8_t dyn_raw[];
  // ordinal record: T.po is the 16 B-aligned record base (TILED instances only)
  __shared__ alignas(TILED ? 16 : alignof(RouteTables)) RouteTables T;
  // wide kernel: + tbar and the self-started first item's 16 B record
  __shared__ alignas(WIDE_ROWS_KERNEL ? 16 : 8) uint64_t bar_s[3 * RING_STAGES + (WIDE_ROWS_KERNEL ? 3 : 0)];
  __shared__ volatile int meta_s[RING_STAGES];
  const int tid = threadIdx.x, warp = tid >> 5;
  // wide kernel, K-pair: descriptors without the mask
  constexpr bool DESC_NO_MASK = WIDE_ROWS_KERNEL && KPAIR_TRANSPOSED;
  const uint32_t bars = (uint32_t)__cvta_generic_to_shared(bar_s);  // barrier init before the wait
  if (tid < RING_STAGES) {
    mbar_init(bars + 8 * tid, 1);
    mbar_init(bars + 8 * (RING_STAGES + tid), CONSUMER_WARPS * 32);
    mbar_init(bars + 8 * (2 * RING_STAGES + tid), KPAIR_TRANSPOSED ? 1 : 32);
  }
  // wide kernel: the producer warp self-starts (first item blockIdx.x, its record written by the route kernel) and the
  // converter warp leaves before the tables too; both take warp 0's barrier inits on named barrier 3 before the wait;
  // tbar releases the ordinal records to the producer, and the SELF_NT consumer threads keep the table barriers (named
  // barriers 4 and 2)
  constexpr int SELF_NT = WIDE_ROWS_KERNEL ? CONSUMER_WARPS * 32 : 0;
  const bool self_start = WIDE_ROWS_KERNEL && warp == CONSUMER_WARPS;
  const uint32_t tbar = bars + 8 * 3 * RING_STAGES;
  if (WIDE_ROWS_KERNEL && tid == 0) mbar_init(tbar, 32);
  static_assert((3 * RING_STAGES + 1) % 2 == 0, "self-start record: 16 B aligned after tbar");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  if constexpr (WIDE_ROWS_KERNEL) {  // warp 0's barrier inits to the warps that skip the table barrier
    constexpr int INIT_NT = KPAIR_TRANSPOSED ? 64 : 96;
    if (warp == 0) asm volatile("bar.arrive 3, %0;" ::"n"(INIT_NT) : "memory");
    else if (warp >= CONSUMER_WARPS) asm volatile("bar.sync 3, %0;" ::"n"(INIT_NT) : "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");  // route_gather_kernel's table and xg
  if (tid < 32) { T.pf[tid] = rt[ROUTE_PASS_FIRST + tid]; T.np[tid] = rt[ROUTE_EXPERT_PASSES + tid]; }
  if (tid == 0) T.npass = rt[ROUTE_NUM_PASSES];
  if (tid < MAX_PASSES) { T.po[tid] = rt[ROUTE_PASS_OFFSET + tid]; T.pn[tid] = rt[ROUTE_PASS_ROWS + tid]; }
  // self-start: the first item's record and npass | hot << 8, from the route kernel (write_first_ordinals)
  int4 fr = make_int4(0, 0, 0, 0);
  int fh = 0;
  if (self_start) {
    fr = reinterpret_cast<const int4*>(rt + ROUTE_FIRST_ORDS)[blockIdx.x >> 6];
    fh = rt[ROUTE_FIRST_ORDS + 4 * WIDE_FIRST_ORDS];
  }
  const char* xg0 = nullptr;  // wide kernel: the producer's xg pointer, loaded before the table barriers
  if (WIDE_ROWS_KERNEL && warp == CONSUMER_WARPS)
    xg0 = reinterpret_cast<const char*>(*reinterpret_cast<const unsigned long long*>(rt + ROUTE_XG_POINTER));
  // tiled forms: the model's tile counts as constants (H = I = 4096: 64 / 32 row blocks), so every
  // item -> (pass, row block) decode is a shift instead of a runtime division.
  GemmOperands Q13 = op13, Q2 = op2;
  if constexpr (TILED) { Q13.ntb = 64; Q2.ntb = 32; }
  if constexpr (WIDE_ROWS_KERNEL) {
    if (warp < CONSUMER_WARPS) asm volatile("bar.sync 4, %0;" ::"n"(SELF_NT) : "memory");
  } else __syncthreads();
  if (tid < 32) {
    for (int q = 0; q < T.np[tid]; ++q) T.pe[T.pf[tid] + q] = tid;
  } else if (tid < 64) {
    const int lane = tid & 31;
    const int hot = hot_first_order<WIDE_ROWS_KERNEL>(T, lane, PassBlocksTable{T, lane}, StoreOrdinal{T});
    if (WIDE_ROWS_KERNEL && tid == 32) T.nhot = hot;
  } else if (self_start) {
    self_start_producer<KPAIR_TRANSPOSED>(T, rt, lo, Q13, Q2, &tm13, &tm2, &tm13_8row, &tm2_8row, split_passes,
                                          wgmma_scale6, fr, fh, dyn_raw, bars, meta_s, xg0);
    return;
  } else if (WIDE_ROWS_KERNEL && !KPAIR_TRANSPOSED && warp == CONSUMER_WARPS + 1) {
    uint32_t ring_s;
    convert_all_stages<true>(ring_base(dyn_raw, ring_s), bars, meta_s, wgmma_scale6);  // needs no table
    return;
  }
  table_sync<SELF_NT>();  // wide kernel: consumer warps only
  uint32_t ring_s;
  uint8_t* ring = ring_base(dyn_raw, ring_s);
  int4* const orp = reinterpret_cast<int4*>(T.po);  // ordinal record
  if constexpr (TILED) pack_ordinal_records<SELF_NT>(T, orp, tid, warp, tbar);
  const QueueCounts q = queue_counts<TILED, WIDE_ROWS_KERNEL>(T.npass, WIDE_ROWS_KERNEL ? T.nhot : 0, split_passes,
                                                                Q13.ntb, Q2.ntb);
  const int t13 = q.t13, t2s = q.t2s;
  int* rdy = const_cast<int*>(rt) + ROUTE_W13_DONE + RT_SHIFT;
  if (!WIDE_ROWS_KERNEL && warp == CONSUMER_WARPS) {  // wide kernel: self_start_producer
    uint32_t ln;
    asm("mov.u32 %0, %%laneid;" : "=r"(ln));
    if (ln == 0)  // a %laneid guard: ptxas issues the producer's bulk copies from uniform registers, no ELECT loop
      produce_queue<TILED, KPAIR_TRANSPOSED, false, RT_SHIFT>(T, Q13, Q2, lo, q, rt, ring, bars, meta_s, &tm13, &tm2,
                                                              &tm13_8row, &tm2_8row, orp, xg0, wgmma_scale6);
    return;
  }
  if (!WIDE_ROWS_KERNEL && !KPAIR_TRANSPOSED && warp == CONSUMER_WARPS + 1) {  // wide kernel: left above
    convert_all_stages<false>(ring, bars, meta_s, wgmma_scale6);
    return;
  }
  RingPos k{0, 0, 0u};
  while (true) {
    const int s = k.s();
    mbar_wait(bars + 8 * ((KPAIR_TRANSPOSED ? 0 : 2 * RING_STAGES) + s), k.ph());  // K-pair: full[s]
    const int it = meta_s[s];
    if (it < 0) return;
    int e, pass, tb;
    if (it < t13) {
      int cpo, cpn, cptb;
      if constexpr (TILED) {  // ordinal record
        const int4 r = orp[it >> 6]; e = r.x & 0xff; tb = it & 63; cpo = r.y; cpn = r.z; cptb = r.w;
      } else {
        decode_item(T, it, Q13.ntb, e, pass, tb); cpo = T.po[pass]; cpn = T.pn[pass]; cptb = 0;
      }
      consume_dispatch<true, TILED, false, KPAIR_TRANSPOSED, WIDE_ROWS_KERNEL, DESC_NO_MASK,
                       EXACT_PAIRS>(k, ring, ring_s, bars, rt, Q13, lo, e, tb, cpo, cpn, cptb);
// all 8 consumer warps stored their rows of this item: one release for the item
      asm volatile("bar.sync 1, %0;" ::"n"(CONSUMER_WARPS * 32) : "memory");
      // bar.sync 1 orders the consumers' stores
      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(rdy + e) : "memory");
    } else {
      int qq = -1, item;
      if constexpr (TILED) item = split_ticket_item(it - t13, t2s, qq);
      else item = it - t13;
      int cpo, cpn;
      // ordinal record
      if constexpr (TILED) { const int4 r = orp[item >> 5]; e = r.x & 0xff; tb = item & 31; cpo = r.y; cpn = r.z; }
      else { decode_item(T, item, Q2.ntb, e, pass, tb); cpo = T.po[pass]; cpn = T.pn[pass]; }
      if (qq < 0)
        consume_dispatch<false, TILED, false, KPAIR_TRANSPOSED, WIDE_ROWS_KERNEL, DESC_NO_MASK,
                         EXACT_PAIRS>(k, ring, ring_s, bars, rt, Q2, lo, e, tb, cpo, cpn);
      else
        consume_dispatch<false, TILED, true, KPAIR_TRANSPOSED, WIDE_ROWS_KERNEL, DESC_NO_MASK>(
            k, ring, ring_s, bars, rt, Q2, lo, e, tb, cpo, cpn, 0, qq, qq * split_passes + (item - t2s) / Q2.ntb,
            side_rows, const_cast<int*>(rt) + ROUTE_SIDE_ROW_MAP + RT_SHIFT);
    }
  }
}

// TILED: the tiled form (Route.tiled); KPAIR_TRANSPOSED (K-pair): per-thread records, no converter warp; RT_SHIFT: the
// BIG_PAIRS instance
template <bool TILED = false, bool KPAIR_TRANSPOSED = false, int RT_SHIFT = 0>
__global__ void __launch_bounds__(KPAIR_TRANSPOSED ? 288 : 320, 2)
expert_gemm_persistent_kernel(const __grid_constant__ CUtensorMap tm13, const __grid_constant__ CUtensorMap tm2,
        const int* __restrict__ rt, int lo, const GemmOperands op13, const GemmOperands op2,
        const __grid_constant__ CUtensorMap tm13_8row, const __grid_constant__ CUtensorMap tm2_8row,
        float* __restrict__ side_rows, int split_passes, int wgmma_scale6) {  // wgmma_scale6: 6-bit stage scales
  persistent_gemm_body<TILED, KPAIR_TRANSPOSED, RT_SHIFT, false, false>(tm13, tm2, rt, lo, op13, op2, tm13_8row,
                                                                        tm2_8row, side_rows, split_passes,
                                                                        wgmma_scale6);
}

// ==== expert_gemm_persistent_wide_kernel ====
// Inputs / outputs: as expert_gemm_persistent_kernel's tiled form (TILED); launched on the Route.wide_kernel
//          routes.
// Grid / warps / sync: as that form, plus hot items: a pass of 65..104 rows is one k128 item of m64n104 wgmma
//          (produce_wide_item, consume_wide_item); hot passes go first in the queue and never join the K-quarter tail.
// EXACT_PAIRS: the exact-P route's instance (bs 256, P = 2048): deferred stage drain in consume_item.
// Precision: bf16 operands, fp32 wgmma accumulation; SiLU g/2 (1 + tanh.approx(g/2)), fp32; inter / y bf16; K-quarter
//          partials rounded to bf16.
// KPAIR_TRANSPOSED (K-pair): per-thread records
template <bool KPAIR_TRANSPOSED = false, bool EXACT_PAIRS = false>
__global__ void __launch_bounds__(KPAIR_TRANSPOSED ? 288 : 320, 2)
expert_gemm_persistent_wide_kernel(const __grid_constant__ CUtensorMap tm13, const __grid_constant__ CUtensorMap tm2,
        const int* __restrict__ rt, int lo, const GemmOperands op13, const GemmOperands op2,
        const __grid_constant__ CUtensorMap tm13_8row, const __grid_constant__ CUtensorMap tm2_8row,
        float* __restrict__ side_rows, int split_passes, int wgmma_scale6) {  // wgmma_scale6: 6-bit stage scales
  // the tiled forms of expert_gemm_persistent_kernel (ordinal records) + the 104-row cut
  persistent_gemm_body<true, KPAIR_TRANSPOSED, 0, true, EXACT_PAIRS>(tm13, tm2, rt, lo, op13, op2, tm13_8row, tm2_8row,
                                                                     side_rows, split_passes, wgmma_scale6);
}

"""


# stage 3: tensor maps, configure_persistent_kernels, expert_gemm_persistent entry
CUDA_PERSISTENT_HOST = r"""// B: plist-ordered bf16 [rows, 4096] -> 2D tensor map, box 16 rows x 64 k, 128B swizzle,
//    zero fill past the end.
static int persistent_max_grid = 0;  // set by setup()
static PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encode = nullptr;  // set by setup()
static CUtensorMap make_tmap(torch::Tensor& src, cuuint32_t rows = 16) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)HIDDEN_DIM, (cuuint64_t)src.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)HIDDEN_DIM * 2};
  cuuint32_t box[2] = {64, rows}, es[2] = {1, 1};
  check_cu(tensor_map_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, src.data_ptr(), dims, strides, box, es,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
           "cuTensorMapEncodeTiled");
  return m;
}

// the persistent kernels' one signature (every instance of both kernels)
using PersistentKernel = decltype(&expert_gemm_persistent_kernel<>);

// setup(): dynamic shared memory limit of the persistent instances, the grid cap and the tensor-map encoder
static void configure_persistent_kernels() {
  // every expert_gemm_persistent_kernel / expert_gemm_persistent_wide_kernel instance: plain, TILED (one-lane
  // ticket); wide: 104-row cut, K-pair, K-pair exact P (bs 256); K-pair, K-pair BIG_PAIRS (this order is the order
  // the instances are emitted in the module)
  const int smem = RING_STAGES * STAGE_BYTES + 1024;
  for (PersistentKernel kernel : {expert_gemm_persistent_kernel<>, expert_gemm_persistent_kernel<true>,
                                  expert_gemm_persistent_wide_kernel<>, expert_gemm_persistent_wide_kernel<true>,
                                  expert_gemm_persistent_wide_kernel<true, true>,
                                  expert_gemm_persistent_kernel<false, true>,
                                  expert_gemm_persistent_kernel<false, true, ROUTE_BIG_SHIFT>})
    check_cuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem),
               "cudaFuncSetAttribute expert_gemm_persistent instance");
  check_cuda(cudaFuncSetAttribute(route_gather_kernel<false, 0, true, 0, ROUTE_BIG_SHIFT>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * BIG_PAIRS * (int)sizeof(short)),
             "cudaFuncSetAttribute route_gather_kernel<false, 0, true, 0, ROUTE_BIG_SHIFT>");  // BIG_PAIRS loc / pl_s
// Persistent grid never above what is co-resident (actual SM count x occupancy, MPS / partial-SM safe).
  int dev = 0, sms = 0, occ = 0;
  check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
  check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "cudaDeviceGetAttribute");
  check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, expert_gemm_persistent_kernel<>, 320, smem),
             "cudaOccupancyMaxActiveBlocksPerMultiprocessor expert_gemm_persistent_kernel<>");
  TORCH_CHECK(occ >= 1, "expert_gemm_persistent_kernel does not fit on an SM");
  persistent_max_grid = occ * sms;
  cudaDriverEntryPointQueryResult q;
  check_cuda(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&tensor_map_encode, 12000,
                                              cudaEnableDefault, &q),
             "cudaGetDriverEntryPointByVersion(cuTensorMapEncodeTiled)");
  TORCH_CHECK(q == cudaDriverEntryPointSuccess && tensor_map_encode, "cuTensorMapEncodeTiled: no driver entry point");
}

void expert_gemm_persistent(torch::Tensor x_gathered, torch::Tensor inter, torch::Tensor y, torch::Tensor route_table,
         int64_t lo, torch::Tensor c13, torch::Tensor g13, torch::Tensor c2, torch::Tensor g2, int64_t grid, bool tiled,
         bool wgmma_scale6, bool kpair, bool wide_kernel, bool exact_pairs, bool big_pairs, torch::Tensor ids,
         torch::Tensor kq_partials, int64_t split_passes) {
  const int smem = RING_STAGES * STAGE_BYTES + 1024;
  TORCH_CHECK(persistent_max_grid > 0, "setup() runs before expert_gemm_persistent");
  if (grid > persistent_max_grid) grid = persistent_max_grid;
  // tiled: K-quarter split of the last split_passes w2 passes (kq_partials holds 4 x split_passes x 64 rows)
  if (!tiled) split_passes = 0;
  TORCH_CHECK(ids.numel() <= (big_pairs ? BIG_PAIRS : MAX_PAIRS) && (!big_pairs || (kpair && !tiled)),
              "BIG_PAIRS: only the untiled K-pair expert_gemm_persistent_kernel instance");
  TORCH_CHECK(!wide_kernel || tiled, "expert_gemm_persistent_wide_kernel: tiled routes only");
  TORCH_CHECK(!(kpair && tiled) || wide_kernel, "K-pair tiled routes: expert_gemm_persistent_wide_kernel only");
  const CUtensorMap tm13 = make_tmap(x_gathered), tm2 = make_tmap(inter), tm13_8row = make_tmap(x_gathered, 8),
      tm2_8row = make_tmap(inter, 8);
  const GemmOperands op13 = {(const uint4*)c13.data_ptr(), g13.data_ptr<float>(), (__nv_bfloat16*)inter.data_ptr(),
                            (int)c13.size(1)};
  const GemmOperands op2 = {(const uint4*)c2.data_ptr(), g2.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(),
                           (int)c2.size(1)};
  PdlLaunch launch(grid, 320, smem);
  const int* rtp = (const int*)route_table.data_ptr<int>();
  float* sbp = split_passes ? kq_partials.data_ptr<float>() : nullptr;  // K-quarter split side rows
  // the instance; K-pair: transposed bank + per-thread records, 288 threads (the KPAIR_TRANSPOSED instances)
  PersistentKernel kernel = expert_gemm_persistent_kernel<>;
  const char* what = "expert_gemm_persistent_kernel<>";
#define PERSISTENT_INSTANCE(...) { kernel = __VA_ARGS__; what = #__VA_ARGS__; }
  if (kpair && wide_kernel && exact_pairs) PERSISTENT_INSTANCE(expert_gemm_persistent_wide_kernel<true, true>)
  else if (kpair && wide_kernel) PERSISTENT_INSTANCE(expert_gemm_persistent_wide_kernel<true>)  // 104-row cut
  else if (kpair && big_pairs) PERSISTENT_INSTANCE(expert_gemm_persistent_kernel<false, true, ROUTE_BIG_SHIFT>)
  else if (kpair) PERSISTENT_INSTANCE(expert_gemm_persistent_kernel<false, true>)
  else if (wide_kernel) PERSISTENT_INSTANCE(expert_gemm_persistent_wide_kernel<>)  // 104-row cut / exact P
  else if (tiled) PERSISTENT_INSTANCE(expert_gemm_persistent_kernel<true>)
#undef PERSISTENT_INSTANCE
  if (kpair) launch.cfg.blockDim = dim3(288);
  launch.run(what, kernel, tm13, tm2, rtp, (int)lo, op13, op2, tm13_8row, tm2_8row, sbp, split_passes, wgmma_scale6);
}

"""


# ==================== Stage 4: combine_cluster_kernel / combine_token_kernel / combine_split_kernel ===================
# Post-expert RMSNorm and the weighted sum over each token's local routes, one rounding to bf16; the cluster / token
# forms sum the slots in bf16x2 (headers in CUDA_COMBINE).

def run_combine(y, ids, wts, lo, nloc, route, state, route_table=None, kq_partials=None, out=None):
    """Post-expert RMSNorm and weighted sum of each token's local routes: out bf16 [M, H] (allocated here unless
    given)."""
    if out is None:
        out = torch.empty((ids.shape[0], y.shape[1]), dtype=torch.bfloat16, device=y.device)
    ext, args = state["ext"], (y, ids, lo, nloc, wts, state["post_norm_w"], out)
    if route.combine == "cluster":
        ext.combine_cluster(*args, route.fixed_bs1, route.split_init_barrier)
    elif route.combine == "token":
        ext.combine_token(*args)
    else:
        ext.combine_split(*args, route_table, kq_partials, route.tiled, route.split_passes)
    return out


# stage 4: pre-wait loads and the three combine kernels with their entries
CUDA_COMBINE = r"""// ---- Loads hoisted ahead of the PDL wait ----
// What: ids, weights and the norm weight are read before griddepcontrol.wait, so their latency overlaps the previous
//   kernel's tail. Volatile plain ld.global (LDG.E) keeps combine_cluster_kernel's ids / wts / nw / lo loads in
//   source order, ahead of the wait (a volatile asm is not moved across the wait's asm). Before the wait these kernels
//   read only tensors no earlier kernel of this call writes (ids, weights, norm weight); outputs of earlier kernels of
//   this call are read after it.
// grid_wait_after_mask: griddepcontrol.wait, ordered after the computation of `mask` (an 8-bit slot mask, so mask < 256
// and the wait always runs). The wait is predicated on mask < 256 because a predicate is a PTX use of the mask: ptxas
// then finishes the slot compares before the wait. An unpredicated wait leaves no PTX use and ptxas moves them after
// it.
__device__ __forceinline__ void grid_wait_after_mask(uint32_t mask) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.lt.u32 p, %0, 256;\n\t@p griddepcontrol.wait;\n\t}" ::"r"(mask) : "memory");
}
// ld_global_after_wait: volatile load with a memory clobber, so it stays after griddepcontrol.wait (a plain load of a
// const __restrict__ pointer may be hoisted above the wait, before the producer kernel wrote the value).
__device__ __forceinline__ int ld_global_after_wait(const int* p) {
  int v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_global_before_wait(const void* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ld_global_v4_before_wait(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// ---- Combine steps ----
// (1 + nw) of the thread's 16 elements [e0, e0 + 16) from two volatile 16 B loads, ahead of griddepcontrol.wait.
__device__ __forceinline__ void load_norm_weight(const __nv_bfloat16* __restrict__ nw, int e0, float* wv) {
  const uint4* nwp = reinterpret_cast<const uint4*>(nw + e0);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 v = ld_global_v4_before_wait(nwp + h);
    const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wv[8 * h + 2 * i] = 1.f + __uint_as_float(ww[i] << 16);
      wv[8 * h + 2 * i + 1] = 1.f + __uint_as_float(ww[i] & 0xFFFF0000u);
    }
  }
}
// Butterfly sum over the warp (every lane gets the total).
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}

// Same-CTA slot barrier (combine_split_kernel): every thread arrives (release, CTA scope) and waits on phase 0
// (acquire). A same-CTA wait: all 256 arrivals come from this CTA's own threads, so it is not bounded.
__device__ __forceinline__ void slot_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void slot_wait(uint32_t bar) {
  uint32_t done;
  do {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar) : "memory");
  } while (!done);
}

// rsqrt_ftz: rsqrt.approx.ftz.f32 (rsqrtf without fast-math is the non-ftz form, which adds a denormal fixup).
__device__ __forceinline__ float rsqrt_ftz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// bf16x2_splat: r rounded to bf16 in both halves.
__device__ __forceinline__ uint32_t bf16x2_splat(float r) {
  const __nv_bfloat162 b = __float2bfloat162_rn(r);
  return *reinterpret_cast<const uint32_t*>(&b);
}
// fma_bf16x2: acc + y * r2 per bf16 half, one rounding (fma.rn.bf16x2).
__device__ __forceinline__ uint32_t fma_bf16x2(uint32_t y, uint32_t r2, uint32_t acc) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(y), "r"(r2), "r"(acc));
  return d;
}
// slot_scale_by_lane: lane q < 8 forms slot q's scale ws[q] * rsqrt(mean of squares + eps) from rs8[q][0..7] (summed
// in order) and every lane takes slot s's from lane s, so the slots' scale chains run side by side instead of one after
// another.
__device__ __forceinline__ void slot_scale_by_lane(const float (*rs8)[8], const float* ws, float eps, float* r) {
  const int q = threadIdx.x & 7;
  float wq = ws[0];
#pragma unroll
  for (int s = 1; s < 8; ++s) wq = q == s ? ws[s] : wq;
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) tot += rs8[q][w];
  const float rq = rsqrt_ftz(tot / HIDDEN_DIM + eps) * wq;
#pragma unroll
  for (int s = 0; s < 8; ++s) r[s] = __shfl_sync(~0u, rq, s);
}

// ==== combine_split_kernel ====
// Inputs:  y bf16 [M * 8, H] (row 8 t + s = pair (t, s)); ids int32 [M, 8]; lo, nloc; wts fp32 [M, 8]; nw bf16
//          [H] (post-norm weight, used as 1 + nw); SPLIT_LAST_WAVE_K: smap (rt's pair -> side row map) and side_rows
//          bf16 side rows [4][split_passes][64][H] (fp32-typed words) holding the four K-quarter partials of the split
//          pairs.
// Outputs: out bf16 [M, H]: out[t] = sum over local slots s (ascending) of wts[t, s] * rmsnorm((1 + nw) * y[8 t + s]),
//          rmsnorm(v) = v * rsqrt(mean(v^2) + eps); a split pair's row is q0 + q1 + q2 + q3 (fp32, in that order)
//          instead of y.
// Grid:    M CTAs (one token each) x 256 threads; thread i owns elements [16 i, 16 i + 16).
// Sync:    ids, wts and nw are read before griddepcontrol.wait (volatile loads, the slot mask
//          feeding the wait's predicate), y, smap and side_rows after it (smap for every local slot at once, before the
//          slot loop); slot s's sums of squares meet on its own mbarrier, awaited after slot s + 1's row is requested.
// Precision: fp32; output rounded once to bf16.
template <bool SPLIT_LAST_WAVE_K = false>  // SPLIT_LAST_WAVE_K (K-quarter split): add the split pairs' bf16 side rows
__global__ void __launch_bounds__(256) combine_split_kernel(const __nv_bfloat16* __restrict__ y,
                                                 const int* __restrict__ ids, int lo, int nloc,
                                                 const float* __restrict__ wts, const __nv_bfloat16* __restrict__ nw,
                                                 __nv_bfloat16* __restrict__ out, float eps,
                                                 const int* __restrict__ smap, const float* __restrict__ side_rows,
                                                 int split_passes) {
  __shared__ float rsum[8][8];  // [slot][warp] sums of squares
  // slot s's sums complete: 256 arrivals (one per thread), phase 0, once per launch
  __shared__ __align__(8) uint64_t slot_bars[8];
  const int tk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t slot_bar = (uint32_t)__cvta_generic_to_shared(slot_bars);
  if (tid < 8) asm volatile("mbarrier.init.shared::cta.b64 [%0], 256;" ::"r"(slot_bar + 8 * tid) : "memory");
// Before the wait: only tensors no earlier kernel of this call writes.
// pre-wait loads (every persistent route, this kernel's only caller): ids / wts / nw by volatile asm (the hoisted form)
// and loc[] pinned, all before the wait
  int loc[8];
  float ws[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    loc[s] = (unsigned)((int)ld_global_before_wait(ids + tk * 8 + s) - lo) < (unsigned)nloc;
    ws[s] = __uint_as_float(ld_global_before_wait(wts + tk * 8 + s));
  }
  float wv[16];
  load_norm_weight(nw, tid * 16, wv);  // pre-wait loads
  __syncthreads();  // slot mbarriers initialised before any arrive (smem only: ahead of the grid wait)
  {  // pre-wait loads: the wait consumes the slot mask, so the compares sit before it (the wait always runs)
    uint32_t m = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) m |= (uint32_t)loc[s] << s;
    grid_wait_after_mask(m);
#pragma unroll
    for (int s = 0; s < 8; ++s) loc[s] = (m >> s) & 1u;
  }
  // K-quarter split: the local slots' side-row map entries, all loaded here so no slot waits on its own map load
  int smv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) smv[s] = (SPLIT_LAST_WAVE_K && loc[s]) ? ld_global_after_wait(smap + tk * 8 + s) : -1;
  // Slot pipeline: slot s's row is requested, THEN the previous local slot's sum of squares is awaited (its mbarrier)
  // and that slot is added; slot s's sum goes out (lane 0 stores, every thread arrives) without waiting for the other
  // warps. Adds stay in ascending slot order with the same per-slot arithmetic.
  float acc[16], zp[16], wp = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = zp[i] = 0.f;
  int sp = -1;  // previous local slot (its z in zp, its weight in wp)
  auto add_prev = [&]() {
    if (sp < 0) return;
    slot_wait(slot_bar + 8 * sp);
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += rsum[sp][w];
    const float r = rsqrtf(tot / HIDDEN_DIM + eps) * wp;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += zp[i] * r;
  };
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (!loc[s]) continue;  // uniform over the CTA
    float z[16], ss = 0.f;
    uint4 yv[2];
    const int side_row = smv[s];  // K-quarter split: bf16 p0 + p1 + p2 + p3 in fixed order, fp32 sums (split pairs)
    if (side_row >= 0) {
#pragma unroll
      for (int i = 0; i < 16; ++i) z[i] = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4* sq = reinterpret_cast<const uint4*>(side_rows)
            + (((size_t)(q * split_passes + (side_row >> 6)) * 64 + (side_row & 63)) * HIDDEN_DIM + tid * 16) / 8;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 v = __ldcg(sq + h);
          const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            z[8 * h + 2 * i] += __uint_as_float(w[i] << 16);
            z[8 * h + 2 * i + 1] += __uint_as_float(w[i] & 0xFFFF0000u);
          }
        }
      }
    } else {
      const uint4* yp = reinterpret_cast<const uint4*>(y + (size_t)(tk * 8 + s) * HIDDEN_DIM + tid * 16);
      yv[0] = __ldcs(yp);  // last read of y: streaming (evict-first)
      yv[1] = __ldcs(yp + 1);
    }
    add_prev();  // overlaps slot s's load
    if (side_row < 0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t yy[4] = {yv[h].x, yv[h].y, yv[h].z, yv[h].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          z[8 * h + 2 * i] = __uint_as_float(yy[i] << 16);
          z[8 * h + 2 * i + 1] = __uint_as_float(yy[i] & 0xFFFF0000u);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) z[i] *= wv[i];
#pragma unroll
    for (int i = 0; i < 16; ++i) ss += z[i] * z[i];
    ss = warp_sum(ss);
    if (lane == 0) rsum[s][warp] = ss;
    slot_arrive(slot_bar + 8 * s);
#pragma unroll
    for (int i = 0; i < 16; ++i) zp[i] = z[i];
    wp = ws[s];
    sp = s;
  }
  add_prev();
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    o[i] = *reinterpret_cast<const uint32_t*>(&b2);
  }
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)tk * HIDDEN_DIM + tid * 16);
  op[0] = make_uint4(o[0], o[1], o[2], o[3]);
  op[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

void combine_split(torch::Tensor y, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor wts,
             torch::Tensor nw, torch::Tensor out, torch::Tensor route_table, torch::Tensor kq_partials, bool split,
             int64_t split_passes) {
  TORCH_CHECK(y.is_contiguous() && ids.is_contiguous() && wts.is_contiguous() && nw.is_contiguous()
              && out.is_contiguous());
  PdlLaunch launch(out.size(0), 256);
  // every persistent route loads before the wait, so only the pre-wait forms exist
  launch.run("cudaLaunchKernelEx split ? combine_split_kernel<true> : combine_split_kernel<false>",
                     split ? combine_split_kernel<true> : combine_split_kernel<false>,
                     (const __nv_bfloat16*)y.data_ptr(), (const int*)ids.data_ptr<int>(), (int)lo, (int)nloc,
                     (const float*)wts.data_ptr<float>(), (const __nv_bfloat16*)nw.data_ptr(),
                     (__nv_bfloat16*)out.data_ptr(), POST_NORM_EPS,
                     split ? (const int*)route_table.data_ptr<int>() + ROUTE_SIDE_ROW_MAP : nullptr,
                     split ? (const float*)kq_partials.data_ptr<float>() : nullptr, (int)split_passes);
}

// ==== combine_token_kernel ====
// Inputs:  as combine_split_kernel without smap / side_rows.
// Outputs: out bf16 [M, H]: out[t] = sum over local slots s (ascending) of wts[t, s] * rmsnorm((1 + nw) * y[8 t + s]).
// Grid:    M CTAs (one token each) x 256 threads; thread i owns elements [16 i, 16 i + 16).
// Sync:    ids, wts and nw before griddepcontrol.wait (as combine_split_kernel), launch_dependents right after it;
//          every local slot's y row is loaded up front and the slots' sums of squares meet at one __syncthreads.
// Precision: sums of squares and slot scales r fp32; the slot sum is bf16x2 (CMB16): r rounded to bf16, then per word
//          acc = fma.rn.bf16x2(y, r, acc); (1 + nw) applied once in fp32 to the bf16 sum, rounded once to bf16.
__global__ void __launch_bounds__(256) combine_token_kernel(const __nv_bfloat16* __restrict__ y,
                                                 const int* __restrict__ ids, int lo, int nloc,
                                                 const float* __restrict__ wts, const __nv_bfloat16* __restrict__ nw,
                                                 __nv_bfloat16* __restrict__ out, float eps) {
  const int tk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
// Before the wait: only tensors no earlier kernel of this call writes.
// pre-wait loads: ids / wts / nw by volatile asm (the hoisted form) and loc[] pinned, all before the wait
  int loc[8];
  float ws[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    loc[s] = (unsigned)((int)ld_global_before_wait(ids + tk * 8 + s) - lo) < (unsigned)nloc;
    ws[s] = __uint_as_float(ld_global_before_wait(wts + tk * 8 + s));
  }
  float wv[16];
  load_norm_weight(nw, tid * 16, wv);  // pre-wait loads
  {  // pre-wait loads: the wait consumes the slot mask, so the compares sit before it (the wait always runs)
    uint32_t m = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) m |= (uint32_t)loc[s] << s;
    grid_wait_after_mask(m);
#pragma unroll
    for (int s = 0; s < 8; ++s) loc[s] = (m >> s) & 1u;
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the next kernel's prologue may start
  // (1 + nw) stays in registers: the opaque asm keeps ptxas from re-forming it from the raw nw words per slot, on
  // the chain from the y load to the sum of squares
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+f"(wv[i]));
// every local slot's row is loaded up front (one L2 trip instead of one per slot) and the 8 slots'
// sums of squares meet at ONE barrier; per slot the same arithmetic in the same order as combine_split_kernel
// (bit-exact).
  __shared__ float rs8[8][8];
  uint4 yr[8][2];
  const uint4* yb = reinterpret_cast<const uint4*>(y + (size_t)tk * 8 * HIDDEN_DIM + tid * 16);
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (loc[s]) { yr[s][0] = __ldcg(yb + s * (HIDDEN_DIM / 8)); yr[s][1] = __ldcg(yb + s * (HIDDEN_DIM / 8) + 1); }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    float ss = 0.f;
    if (loc[s]) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t yy[4] = {yr[s][h].x, yr[s][h].y, yr[s][h].z, yr[s][h].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float z0 = __uint_as_float(yy[i] << 16) * wv[8 * h + 2 * i];
          const float z1 = __uint_as_float(yy[i] & 0xFFFF0000u) * wv[8 * h + 2 * i + 1];
          ss += z0 * z0;
          ss += z1 * z1;
        }
      }
      ss = warp_sum(ss);
    }
    if (lane == 0) rs8[s][warp] = ss;
  }
  __syncthreads();
  uint32_t acc[8];  // bf16x2: sum over slots of r * y, (1 + nw) applied at the end
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0u;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (!loc[s]) continue;  // uniform over the CTA
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += rs8[s][w];
    const uint32_t r2 = bf16x2_splat(rsqrt_ftz(tot / HIDDEN_DIM + eps) * ws[s]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t yy[4] = {yr[s][h].x, yr[s][h].y, yr[s][h].z, yr[s][h].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[4 * h + i] = fma_bf16x2(yy[i], r2, acc[4 * h + i]);
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(__uint_as_float(acc[i] << 16) * wv[2 * i],
                                                    __uint_as_float(acc[i] & 0xFFFF0000u) * wv[2 * i + 1]);
    o[i] = *reinterpret_cast<const uint32_t*>(&b2);
  }
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)tk * HIDDEN_DIM + tid * 16);
  op[0] = make_uint4(o[0], o[1], o[2], o[3]);
  op[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// Cross-CTA waits are bounded: a signal that never arrives (a faulted or never-scheduled peer) traps (sticky launch
// error) instead of hanging the process.
constexpr uint32_t SPIN_MAX = 1u << 28;

// ==== combine_cluster_kernel ====
// Inputs:  as combine_token_kernel.
// Outputs: out bf16 [M, H], bit-identical to combine_token_kernel's (same per-thread chains, shuffle tree and slot
//          order).
// Grid:    8 M CTAs x 256 threads in clusters of 8, one cluster per token (BATCH1: grid 8, token 0); CTA c owns
//          elements [512 c, 512 c + 512), combine_token_kernel's warp-c region.
// Warps:   warp s loads slot s's row of the CTA's region (16 elements per lane) and forms its sum of squares, which
//          goes to rs8[s][c] of all 8 CTAs over DSMEM; thread (warp, lane) then sums the local slots for output word
//          warp * 32 + lane of the CTA's 256 words, so each warp stores one contiguous 128 B line.
// Loads:   ids / wts / nw once at entry by volatile loads; the slot mask, the DSMEM targets and the smem / y addresses
//          are formed before the wait. SPLIT_INIT_BARRIER: the mbarrier-init cluster barrier split into arrive (entry)
//          and wait (before the first st.async).
// Sync:    mbarrier init + cluster barrier at entry (every peer's mbarrier expects 256 B before anyone pushes);
//          griddepcontrol.wait before reading y, launch_dependents right after it; the sums go by st.async onto each
//          peer's mbarrier, then __syncthreads and the mbarrier try_wait loop (bounded: trap at SPIN_MAX).
// Precision: combine_token_kernel's (fp32 sums of squares and slot scales, bf16x2 slot sum, (1 + nw) in fp32 at the
//          end, one rounding to bf16), in its operation order.
template <bool BATCH1, bool SPLIT_INIT_BARRIER>
__global__ void __launch_bounds__(256) combine_cluster_kernel(const __nv_bfloat16* __restrict__ y,
                                                 const int* __restrict__ ids, int lo, int nloc,
                                                 const float* __restrict__ wts, const __nv_bfloat16* __restrict__ nw,
                                                 __nv_bfloat16* __restrict__ out, float eps) {
// exact shape: BATCH1 = exactly one token (grid 8, checked by the entry): token 0
  const int tk = BATCH1 ? 0 : (int)(blockIdx.x >> 3), c = BATCH1 ? (int)blockIdx.x : (int)(blockIdx.x & 7),
      tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float rs8[8][8];
  __shared__ __align__(16) uint4 ys[8][32][2];
  __shared__ __align__(8) uint64_t xbar;  // receives the 8 peers' 8 x 4 B slot sums (256 B)
  const uint32_t xb = (uint32_t)__cvta_generic_to_shared(&xbar);
  int idq[8];
  float wq[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) idq[q] = (int)ld_global_before_wait(ids + tk * 8 + q);
#pragma unroll
  for (int q = 0; q < 8; ++q) wq[q] = __uint_as_float(ld_global_before_wait(wts + tk * 8 + q));
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(xb) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 256;" ::"r"(xb) : "memory");
  }
// every peer's mbarrier is initialised (and expects 256 B) before anyone pushes; pre-wait
  if constexpr (SPLIT_INIT_BARRIER)  // split init barrier: arrive only (fence.mbarrier_init above is the release);
                                     // the wait sits before the first st.async
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  else
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  const int s = warp;
  uint32_t lm = 0;  // bit q = slot q is local
#pragma unroll
  for (int q = 0; q < 8; ++q) lm |= (uint32_t)((unsigned)(idq[q] - lo) < (unsigned)nloc) << q;
  const int e0 = (c * 32 + lane) * 16;  // combine_token_kernel thread c*32+lane's 16 elements
  float wv[16];
  load_norm_weight(nw, e0, wv);
  const int out_word = warp * 32 + lane;
  const uint32_t out_nw = ld_global_before_wait(nw + c * 512 + 2 * out_word);
// pre-wait addresses: the mapa targets (lane & 7 = lane for the lanes < 8 that use them), the ys smem address and the
// y row pointer are computed before the wait and pinned there; post-wait only the y loads remain.
  uint32_t peer_rs8_addr, peer_bar_addr;
  // slot s local: formed here, after the entry loads (forming it before them moves ptxas's schedule)
  const uint32_t prewait_slot_is_local = (lm >> s) & 1u;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_rs8_addr)
               : "r"((uint32_t)__cvta_generic_to_shared(&rs8[s][c])), "r"(lane & 7));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_bar_addr) : "r"(xb), "r"(lane & 7));
  uint32_t ys_addr = (uint32_t)__cvta_generic_to_shared(&ys[s][lane][0]);
  const uint4* y_row_ptr = reinterpret_cast<const uint4*>(y + ((size_t)tk * 8 + s) * HIDDEN_DIM + e0);
  asm volatile("" : "+r"(peer_rs8_addr), "+r"(peer_bar_addr), "+r"(ys_addr), "+l"(y_row_ptr));
  grid_wait_after_mask(lm);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr (BATCH1) {  // (1 + nw) stays in registers past the wait (opaque asm)
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+f"(wv[i]));
  }
  uint4 yr[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
  float ss = 0.f;
  if (prewait_slot_is_local != 0) {
    yr[0] = __ldcg(y_row_ptr);
    yr[1] = __ldcg(y_row_ptr + 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t yy[4] = {yr[h].x, yr[h].y, yr[h].z, yr[h].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float z0 = __uint_as_float(yy[i] << 16) * wv[8 * h + 2 * i];
        const float z1 = __uint_as_float(yy[i] & 0xFFFF0000u) * wv[8 * h + 2 * i + 1];
        ss += z0 * z0;
        ss += z1 * z1;
      }
    }
    ss = warp_sum(ss);
  }
  // the two 16 B smem stores at the pinned address
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
               ::"r"(ys_addr), "r"(yr[0].x), "r"(yr[0].y), "r"(yr[0].z), "r"(yr[0].w) : "memory");
  asm volatile("st.shared.v4.b32 [%0 + 16], {%1, %2, %3, %4};"
               ::"r"(ys_addr), "r"(yr[1].x), "r"(yr[1].y), "r"(yr[1].z), "r"(yr[1].w) : "memory");
  // split init barrier: peers' mbarriers initialised
  if constexpr (SPLIT_INIT_BARRIER) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (lane < 8)  // rs8[s][c] into CTA `lane` of the cluster, completing 4 B of its mbarrier's 256
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                 ::"r"(peer_rs8_addr), "r"(__float_as_uint(ss)), "r"(peer_bar_addr) : "memory");
  __syncthreads();  // ys (this CTA's slot rows) written by every warp before any warp reads them
  // Multi-token forms: warp 0 alone polls the exchange mbarrier and __syncthreads below releases the other warps (one
  // polling warp instead of eight on the barrier word).
  uint32_t done = 1, n = 0;
  if (SPLIT_INIT_BARRIER || warp == 0) do {  // the 256 B of peer slot sums (phase 0)
    // split init barrier: default .acquire.cta (complete_tx makes the st.async bytes visible to the waiting CTA)
    if constexpr (SPLIT_INIT_BARRIER)
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, "
                   "0, p;\n\t}"
                   : "=r"(done) : "r"(xb) : "memory");
    else
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], "
                   "0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(xb) : "memory");
  } while (!done && ++n != SPIN_MAX);  // count in the loop test, trap after the loop
  if (__builtin_expect(!done, 0)) __trap();
  if constexpr (!SPLIT_INIT_BARRIER) __syncthreads();  // warp 0 saw the phase complete (acquire.cluster)
  uint32_t acc = 0u;  // bf16x2: sum over slots of r * y, (1 + nw) applied at the end
  const float w0 = 1.f + __uint_as_float(out_nw << 16), w1 = 1.f + __uint_as_float(out_nw & 0xFFFF0000u);
  // bs-1 form: the slots' scales by lane. Not in the multi-token forms: there it takes the kernel under 42 registers
  // and a third CTA then fits beside a running expert GEMM CTA, packing the clusters onto fewer SMs.
  float rsc[8];
  if constexpr (BATCH1) slot_scale_by_lane(rs8, wq, eps, rsc);
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    if (!((lm >> q) & 1u)) continue;  // uniform over the CTA, from registers
    float r;
    if constexpr (BATCH1) {
      r = rsc[q];
    } else {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += rs8[q][w];
      r = rsqrt_ftz(tot / HIDDEN_DIM + eps) * wq[q];
    }
    const uint32_t r2 = bf16x2_splat(r);
    acc = fma_bf16x2(reinterpret_cast<const uint32_t*>(&ys[q][0][0])[out_word], r2, acc);
  }
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(__uint_as_float(acc << 16) * w0,
                                                  __uint_as_float(acc & 0xFFFF0000u) * w1);
  const int out_elem = c * 512 + 2 * out_word;
  *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tk * HIDDEN_DIM + out_elem) = b2;
}

// combine_cluster: Route.fixed_bs1 / split_init_barrier name one combine_cluster_kernel instance.
void combine_cluster(torch::Tensor y, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor wts,
              torch::Tensor nw, torch::Tensor out, bool fixed_bs1, bool split_init_barrier) {
  TORCH_CHECK(!fixed_bs1 || (out.size(0) == 1 && split_init_barrier),
              "combine_cluster_kernel bs-1 form: one token, split init barrier");
  PdlLaunch launch(out.size(0) * 8, 256, 0, 8);  // 8-CTA cluster per token
  const __nv_bfloat16* yp = (const __nv_bfloat16*)y.data_ptr();
  const int* ip = ids.data_ptr<int>();
  const float* wp = wts.data_ptr<float>();
  const __nv_bfloat16* np = (const __nv_bfloat16*)nw.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  if (fixed_bs1)
    launch.run("cudaLaunchKernelEx combine_cluster_kernel<true, true>", combine_cluster_kernel<true, true>, yp, ip,
               (int)lo, (int)nloc, wp, np, op, POST_NORM_EPS);
  else if (split_init_barrier)
    launch.run("cudaLaunchKernelEx combine_cluster_kernel<false, true>", combine_cluster_kernel<false, true>, yp, ip,
               (int)lo, (int)nloc, wp, np, op, POST_NORM_EPS);
  else
    launch.run("cudaLaunchKernelEx combine_cluster_kernel<false, false>", combine_cluster_kernel<false, false>, yp, ip,
               (int)lo, (int)nloc, wp, np, op, POST_NORM_EPS);
}

void combine_token(torch::Tensor y, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor wts,
             torch::Tensor nw, torch::Tensor out) {
  TORCH_CHECK(y.is_contiguous() && ids.is_contiguous() && wts.is_contiguous() && nw.is_contiguous()
              && out.is_contiguous());
  PdlLaunch launch(out.size(0), 256);
  launch.run("cudaLaunchKernelEx combine_token_kernel", combine_token_kernel,
                     (const __nv_bfloat16*)y.data_ptr(), (const int*)ids.data_ptr<int>(), (int)lo, (int)nloc,
                     (const float*)wts.data_ptr<float>(), (const __nv_bfloat16*)nw.data_ptr(),
                     (__nv_bfloat16*)out.data_ptr(), POST_NORM_EPS);
}

"""


# ==================== MARLIN_ROUTE: SGLang's Marlin path (the calls route_for does not take) ====================

def run_marlin(data, state):
    """Marlin GEMMs and the Triton post-expert norm kernel, for shapes the kernels above do not take, on the config's
    local range: the all-expert bank sliced to [local_start, local_start + local_count) and global ids mapped to local
    ids (-1 outside), as SGLang's Marlin path."""
    bank = state["marlin"]
    cfg = data["config"]
    lo, nloc = cfg["local_start"], cfg["local_count"]
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = _marlin_local_ids(data["topk_ids"].to(torch.int32), lo, nloc, bank["lmap"])
    w = {k: bank[k][lo: lo + nloc] for k in ("w13", "w13_s", "w13_gs", "w2", "w2_s", "w2_gs")}
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    block_size_m = _marlin_block_size(num_tokens, nloc)
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = state["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, w["w13"], None, w["w13_s"], w["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, w["w2"], None, w["w2_s"], w["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    out = torch.empty((num_tokens, size_k), dtype=y.dtype, device=y.device)
    _post_expert_norm_weighted_sum_kernel[(num_tokens,)](
        y, state["norm_w"], topk_weights, out, local_ids, TOPK=TOP_K, H=size_k, eps=POST_NORM_EPS, APPLY_NORM=True,
        HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True, BLOCK_H=triton.next_power_of_2(size_k),
        num_warps=8, num_stages=2)
    return out


def _marlin_local_ids(ids, lo, nloc, lmap):
    """Global expert ids -> indices in the local range [lo, lo + nloc), -1 outside."""
    lmap = lmap[nloc, 256 - lo: 512 - lo]  # one gather: global id -> local index or -1
    return torch.index_select(lmap, 0, ids.view(-1)).view(ids.shape)


def _marlin_block_size(num_tokens, nloc):
    """Marlin's moe block size: the first candidate under 0.9 blocks of pairs per local expert, else the largest."""
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / nloc / block_size_m < 0.9:
            break
    return block_size_m


def _local_map(device):
    """[257, 512] int32: row n, column k = k - 256 when 0 <= k - 256 < n, else -1 (see run_marlin)."""
    k = torch.arange(512, dtype=torch.int32, device=device)[None, :] - 256
    n = torch.arange(257, dtype=torch.int32, device=device)[:, None]
    return torch.where((k >= 0) & (k < n), k, -1)


def _marlin_layer(weights):
    """Every expert in SGLang's Marlin NVFP4 layout: the SimpleNamespace holds the attributes
    prepare_moe_nvfp4_layer_for_marlin reads and rewrites in place."""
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
    return layer


def _marlin_state(layer, weights, device):
    """State of the Marlin path: the all-expert Marlin bank (bank index = global id), the global -> local id table, the
    workspace and the norm weight."""
    return {
        "marlin": {"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data,
                   "w13_gs": layer.w13_weight_scale_2.data, "w2": layer.w2_weight.data,
                   "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
                   "size_n": layer.intermediate_size_per_partition, "lmap": _local_map(device)},
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        # Marlin path's norm weight: 1 + w, rounded once to bf16
        "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16),
    }


# ==================== Shared: prepare steps ====================
# prepare()'s steps: the CTA pair-order check, the fast layouts of experts [0, nb) with their checks, the launch state.

PAIR_ORDER_CHECK_SEED = 4073  # _check_cta_pair_order's inputs (the K-pair checks use 4070-4072)


def _check_cta_pair_order(st, on):
    """CTA pair order at bs 16 on the real bank (st: prepare's state, pair order off), local skew x1 / x8 / x32 (three
    draws each): output with it on equals off bitwise, a repeat equals the first, and graph replay equals off eager.
    on: the bs 16 route with pair order. None if every compare matches, else the failed check. Errors (CUDA errors
    included) are not caught: they fail prepare."""
    off = dataclasses.replace(on, cta_pair_order=False)
    dev = st["w13_mma_codes"].device
    g = torch.Generator(device=dev).manual_seed(PAIR_ORDER_CHECK_SEED)
    H = st["post_norm_w"].numel()
    for f in (1.0, 8.0, 32.0) * 3:
        pr = torch.ones(N_EXPERTS, device=dev)
        pr[:BANK_EXPERTS] = f
        ids = torch.multinomial(pr.expand(16, -1), TOP_K, replacement=False, generator=g).to(torch.int32).contiguous()
        wts = torch.rand((16, TOP_K), generator=g, device=dev).float()
        x = (torch.randn((16, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        ref = run_experts(x, ids, wts, 0, BANK_EXPERTS, off, st)
        a = run_experts(x, ids, wts, 0, BANK_EXPERTS, on, st)
        if not (a.isfinite().all() and torch.equal(a, ref)):
            return f"skew {f}: output differs from the plain CTA order"
        if not torch.equal(a, run_experts(x, ids, wts, 0, BANK_EXPERTS, on, st)):
            return f"skew {f}: repeat differs"
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        o = run_experts(x, ids, wts, 0, BANK_EXPERTS, on, st)
    for _ in range(3):
        x.copy_((torch.randn(x.shape, generator=g, device=dev) * 0.5).to(torch.bfloat16))
        gr.replay()
        if not torch.equal(o, run_experts(x, ids, wts, 0, BANK_EXPERTS, off, st)):
            return "graph replay differs from the plain CTA order"
    del gr, o
    torch.cuda.synchronize()
    return None


def _build_state(weights, ext, nb):  # ext: the built module; nb: experts [0, nb) repacked into the fast layouts
    """Packs and self-checks the fast layouts of experts [0, nb) (a failed check adds one (stage, reason) entry to the
    state's "fallbacks" and turns its layout off), builds the Marlin bank, returns the state."""
    device = weights["w13"].device
    fallbacks = []

    def report(stage, reason):
        fallbacks.append((stage, reason))
    why_dec, scale6_why = _check_layout_decoders(ext, weights, device)  # a decode mismatch: Marlin for every shape
    # 6-bit scale on the real bank (every scale of every expert), 4-bit scale banks, then the wgmma banks.
    w13_codes, w13_scales8, w13_scales6 = _repack_mma_bank(weights["w13"], weights["w13_sf"], True, nb)
    w2_codes, w2_scales8, w2_scales6 = _repack_mma_bank(weights["w2"], weights["w2_sf"], False, nb)

    def bank_matches(dump, scales13, scales2):  # whole-bank round trip of both expert_gemm banks
        return (_mma_bank_matches(dump, w13_codes, scales13, weights["w13"], weights["w13_sf"], True, nb)
                and _mma_bank_matches(dump, w2_codes, scales2, weights["w2"], weights["w2_sf"], False, nb))
    # then the whole-bank round trip of every code bank; on a failure every shape takes the Marlin path
    exact_why = why_dec
    if exact_why is None and not bank_matches(ext.dump_mma_codes, w13_scales8, w2_scales8):
        exact_why = "the expert_gemm bank differs from nvfp4.dequantize"
    if scale6_why is None and (w13_scales6 is None or w2_scales6 is None):  # every scale of every expert fits
        scale6_why = "a w13 / w2 scale lies outside the 6-bit window"
    if scale6_why is None and exact_why is None and not bank_matches(ext.dump_mma_codes_scale6, w13_scales6,
                                                                     w2_scales6):
        scale6_why = "whole-bank round trip: the 6-bit scale bank differs from nvfp4.dequantize"
    scale6_ok = scale6_why is None
    if not scale6_ok:
        report("scale6", scale6_why + "; 8-bit scales")
    # 5-bit scale banks (expert_gemm_small_kernel)
    w13_scale5, w2_scale5 = _scale5_bank(w13_scales8, scale6_ok), _scale5_bank(w2_scales8, scale6_ok)
    scale5_ok = w13_scale5 is not None and w2_scale5 is not None
    if scale6_ok and not scale5_ok:
        report("scale5", "a 5-bit tile-warp does not round-trip or flagged tile-warps exceed SCALE5_MAX_FLAG; "
               "bs 5-8 on expert_gemm_kernel")
    # 4-bit window + escape list banks (the SCALE4 expert_gemm_kernel routes)
    w13_scale4, w13_scale4_flagged = _scale4_bank(w13_scales8, scale6_ok)
    w2_scale4, w2_scale4_flagged = _scale4_bank(w2_scales8, scale6_ok)
    scale4_ok = w13_scale4 is not None and w2_scale4 is not None
    if not scale4_ok:
        n4 = w13_scale4_flagged if w13_scale4 is None else w2_scale4_flagged
        report("scale4", ("the 6-bit layout is off" if not scale6_ok else "a tile-warp does not round-trip" if n4 < 0
                          else f"{n4} flagged tile-warps exceed SCALE4_MAX_FLAG") + "; 6-bit scales at bs 9-47")
    elif exact_why is None and not (
            _scale4_bank_matches(ext, w13_codes, w13_scale4, w13_scales6, weights["w13"], weights["w13_sf"], True, nb)
            and _scale4_bank_matches(ext, w2_codes, w2_scale4, w2_scales6, weights["w2"], weights["w2_sf"], False,
                                     nb)):
        scale4_ok = False
        report("scale4",
               "whole-bank round trip: the 4-bit scale bank differs from nvfp4.dequantize; 6-bit scales at bs 9-47")
    w13_scales, w2_scales = (w13_scales6, w2_scales6) if scale6_ok else (w13_scales8, w2_scales8)
    del w13_scales8, w2_scales8, w13_scales6, w2_scales6
    # untransposed: the K-pair check's plain-order side, and the fallback
    plain, why_plain = _plain_wgmma_bank(ext, weights, nb) if exact_why is None else (None, None)
    if exact_why is None and plain is None:
        exact_why = why_plain
    kpair_blobs = None
    if exact_why is not None:  # no fast bank: nbank 0 routes every shape to the Marlin path
        report("whole-bank round trip", exact_why + "; Marlin path for every shape")
        w13_blob = w2_blob = torch.empty((0, 0, 0, 0), dtype=torch.uint8, device=device)
        wgmma_scale6_ok, nb = False, 0
    else:
        kpair_blobs, why_kpair = _kpair_bank(ext, weights, device, plain, nb)  # K-pair: (g13, g2) blobs or None
        if kpair_blobs is None:  # the untransposed bank (a K-pair self-check failed)
            report("K-pair transposed bank", why_kpair + "; untransposed bank")
            w13_blob, w2_blob, wgmma_scale6_ok = plain
            if not wgmma_scale6_ok:
                report("wgmma scale6",
                       "a w13 / w2 scale lies outside the 6-bit window or the 6-bit pair blob failed its whole-bank "
                       "round trip; 8-bit wgmma scales")
        else:
            w13_blob, w2_blob = kpair_blobs
            wgmma_scale6_ok = True
    del plain
    # codes of the ballot-routing 4-bit scale instances, the BATCH32 instances and the P = 8 exact-shape
    # expert_gemm_small_kernel instances
    two_word = _mma_two_word_bank(w13_codes, w2_codes) if scale4_ok and exact_why is None else None
    if scale4_ok and exact_why is None and two_word is None:
        report("two-word expert_gemm codes", "decode_word_pair differs from decode_word; 6-bit scales at bs 9-47")
        scale4_ok = False
    layer = _marlin_layer(weights)  # every expert: bank index = global id, any local range
    empty = torch.empty(0, dtype=torch.int32, device=device)
    state = {  # state entries
        "w13_mma_codes": w13_codes, "w13_mma_scales": w13_scales, "w2_mma_codes": w2_codes,
        "w2_mma_scales": w2_scales, "scale6_fits": scale6_ok,
        "scale5_fits": scale5_ok, "w13_scale5": w13_scale5 if scale5_ok else empty,
        "w2_scale5": w2_scale5 if scale5_ok else empty,
        "scale4_fits": scale4_ok, "w13_scale4": w13_scale4 if scale4_ok else empty,
        "w2_scale4": w2_scale4 if scale4_ok else empty,
        "w13_mma_codes_two_word": two_word[0] if two_word else empty,
        "w2_mma_codes_two_word": two_word[1] if two_word else empty,
        "two_word_codes": two_word is not None,
        "w13_wgmma_blob": w13_blob, "w2_wgmma_blob": w2_blob, "wgmma_scale6_fits": wgmma_scale6_ok,
        "transposed_bank_ok": kpair_blobs is not None, "nbank": nb, **_launch_state(ext, weights, device),
        **_marlin_state(layer, weights, device),
    }
    torch.cuda.synchronize()
    on = route_for(16, BANK_EXPERTS, 0, {**state, "cta_pair_order_ok": True})  # a copy: state keeps the flag off
    pair_form = on.cta_pair_order and on.ballot_routing and on.scale4  # off: 4-bit scales off or nbank 0
    why_pair = _check_cta_pair_order({**state, "cta_pair_order_ok": False}, on) if pair_form else None
    if why_pair:
        report("CTA pair order", why_pair + "; plain CTA order")
    return {**state, "cta_pair_order_ok": pair_form and why_pair is None, "fallbacks": tuple(fallbacks)}


def _launch_state(ext, weights, device):
    """State every launch reads: the module, the SM count (grids are multiples of it), the fp32 global scales (device
    copies for expert_gemm / persistent, host copies for expert_gemm_small's by-value ExpertScales) and the post-expert
    norm weight."""
    return {"ext": ext, "num_sms": torch.cuda.get_device_properties(device).multi_processor_count,
            "w13_gs": weights["w13_gs"], "w2_gs": weights["w2_gs"], "w13_gs_host": weights["w13_gs"].cpu(),
            "w2_gs_host": weights["w2_gs"].cpu(), "post_norm_w": weights["post_norm_w"]}


def _plain_wgmma_bank(ext, weights, n):
    """The untransposed wgmma bank: ((g13 blob, g2 blob, 6-bit scales), None), 8-bit scales unless every scale of both
    banks fits and the 6-bit blobs round-trip; (None, why) if a whole-bank round trip or its two-word code fails."""
    b13, b2 = (_repack_wgmma_bank(weights["w13"], weights["w13_sf"], True, n),
               _repack_wgmma_bank(weights["w2"], weights["w2_sf"], False, n))
    for b, k, gated in ((b13, "w13", True), (b2, "w2", False)):
        if not _bank_round_trip(ext.dump_wgmma_codes, lambda e: (b[0][e], b[1][e]), weights[k], weights[k + "_sf"],
                                _tile_rows, gated, n):
            return None, f"the untransposed {k} bank differs from nvfp4.dequantize"
    s13_6 = _wgmma_scale6(b13[1])  # 6-bit wg scales: else the 8-bit blob
    s2_6 = _wgmma_scale6(b2[1]) if s13_6 is not None else None
    wgmma_scale6_ok = s2_6 is not None
    # two-word code: codes re-laid in place (no second blob); exact on every word pair of both real banks
    if _relayout_two_word_inplace(b13[0]) or _relayout_two_word_inplace(b2[0]):
        return None, "two-word decode differs from decode_word() on the untransposed wgmma bank"
    # the pair blobs as shipped: 6-bit wg scales, else (or if they fail) 8-bit
    for six in (True, False) if wgmma_scale6_ok else (False,):
        g13, g2 = _wgmma_pair_blob(b13[0], s13_6 if six else b13[1]), _wgmma_pair_blob(b2[0], s2_6 if six else b2[1])
        if _wgmma_blob_bank_matches(ext, g13, six, weights, "w13", True, n) \
                and _wgmma_blob_bank_matches(ext, g2, six, weights, "w2", False, n):
            return (g13, g2, six), None
        del g13, g2
    return None, "the untransposed pair blob (two-word codes, stage scales) differs from nvfp4.dequantize"


# ==================== Shared: weight packing ====================
# Lossless repacks into the kernels' layouts: GF(2)-scrambled E2M1 codes, E5M3 scale windows, pair blobs.

K64_BLOCKS_PER_ROW = 64  # k64 blocks per 4096-wide row
DECODED_P_BITS = [6, 7, 8, 15, 22, 23, 24, 31]  # decode_word()'s P bits: (m0, e0, e1, sign) of half 0, then half 1
E4M3_TO_E5M3 = [0, 8, 16, 20, 24, 26, 28, 30] + [b + 24 for b in range(8, 128)]  # |E4M3| byte -> E5M3 byte


def _gf2_eliminate(aug):
    """In place: Gauss-Jordan over GF(2) on rows (a, b) of the augmented matrix [A | B] (A rows as int bit masks, n
    columns = n rows), so A becomes I and b the matching rows of A^-1 B. Raises StopIteration if A is singular."""
    n = len(aug)
    for col in range(n):
        piv = next(k for k in range(col, n) if (aug[k][0] >> col) & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for k in range(n):
            if k != col and (aug[k][0] >> col) & 1:
                aug[k] = (aug[k][0] ^ aug[col][0], aug[k][1] ^ aug[col][1])


def _stored_bits_of(r, p):
    """Stored bits XORed into output bit p of A register r (= decode_word())."""
    return [[p], [p - 6], [(p - 10) % 32], [q for q in (p - 4, p + 4) if 0 <= q < 32]][r]


def _layout_inverse():
    """GF2_STORE_MASKS: stored bit i = parity(decoded & GF2_STORE_MASKS[i]); decoded bit = 8r +
    DECODED_P_BITS.index(p)."""
    aug = [(sum(1 << q for q in _stored_bits_of(r, p)), 1 << (8 * r + j))
           for r in range(4) for j, p in enumerate(DECODED_P_BITS)]
    _gf2_eliminate(aug)
    return [aug[i][1] for i in range(32)]


GF2_STORE_MASKS = _layout_inverse()


def _two_word_dec(w0, w1):
    """decode_word_pair()'s bit ops (python ints or int64 tensors) -> the 8 pre-scale A registers (a[0..3],
    b[0..3])."""
    M, P = 0xFFFFFFFF, 0x81C081C0
    rotl = lambda x, k: ((x << k) | (x >> (32 - k))) & M
    by = [(w0 >> 8 * i) & 255 for i in range(4)] + [(w1 >> 8 * i) & 255 for i in range(4)]
    pm = sum(by[(0x2705 >> 4 * j) & 7] << 8 * j for j in range(4))
    r = rotl(w0, 14)
    return [w0 & P, w1 & P, (w0 << 4) & P, rotl(w0, 10) & P, (w1 << 6) & P, rotl(w1, 12) & P, (((w1 << 2) & M) ^ r) & P,
            (pm ^ r) & P]


def _one_word_dec(w):
    """decode_word()'s bit ops (python ints or int64 tensors) -> its 4 pre-scale A registers."""
    M, P = 0xFFFFFFFF, 0x81C081C0
    return [w & P, (w << 6) & P, ((w << 10) | (w >> 22)) & P, (((w << 4) & M) ^ (w >> 4)) & P]


def _pack_regs(regs):
    """A registers (list of ints) -> decoded bits: bit DECODED_P_BITS[j] of register r -> bit 8 r + j."""
    return sum(((x >> p) & 1) << (8 * r + j) for r, x in enumerate(regs) for j, p in enumerate(DECODED_P_BITS))


def _parity_bits(v, masks):
    """Bit i = parity(v & masks[i])."""
    return sum((bin(v & m).count("1") & 1) << i for i, m in enumerate(masks))


def _to_int64(x):
    """Unsigned 64-bit int -> the int64 with the same bits."""
    return x - (1 << 64) if x >= 1 << 63 else x


def _two_word_matrix():
    """64 masks m_i over v = one-word pair (w0 | w1 << 32): two-word code stored bit i = parity(v & m_i), so the
    two-word code decode of the pair yields the one-word form's 8 A registers (word 0 -> a, word 1 -> b). Raises if the
    decode map is singular."""
    unit = lambda c: (1 << c if c < 32 else 0, 1 << (c - 32) if c >= 32 else 0)
    fcol = [_pack_regs(_two_word_dec(*unit(c))) for c in range(64)]
    gcol = [_pack_regs(_one_word_dec(unit(c)[0]) + _one_word_dec(unit(c)[1])) for c in range(64)]
    grow = [sum(((gcol[c] >> t) & 1) << c for c in range(64)) for t in range(64)]
    aug = [(sum(((fcol[c] >> t) & 1) << c for c in range(64)), 1 << t) for t in range(64)]  # rows of [F | I]
    _gf2_eliminate(aug)
    out = []
    for i in range(64):  # s_i = parity(T & finv_i), T_t = parity(v & grow_t)
        m = 0
        for t in range(64):
            if (aug[i][1] >> t) & 1:
                m ^= grow[t]
        out.append(m)
    return out


def _two_word_tables():
    """GF(2)-linear map as 8 byte tables: tab[k][b] = two-word code pair (64 bits, as int64) of the one-word pair with
    byte k = b, rest 0."""
    masks = _two_word_matrix()
    return [[_to_int64(_parity_bits(b << 8 * k, masks)) for b in range(256)] for k in range(8)]


def _relayout_two_word_inplace(c):
    """In place, expert by expert: one-word wg codes int32 [E, ..., 2048] (uint4 = words s 0..3) -> two-word code codes
    (pairs (s 0, 1) and (s 2, 3)). Returns the number of word pairs whose decode_word_pair() decode != decode_word() of
    the one-word pair (each expert checked before it is overwritten). Transient: one expert."""
    tab = torch.tensor(_two_word_tables(), dtype=torch.int64, device=c.device)
    bad = 0
    for e in range(c.shape[0]):
        cf = _xor_byte_tables(c[e], tab)  # little endian: word 2p low, word 2p + 1 high
        bad += _two_word_bad(c[e], cf)
        c[e].copy_(cf)
    return bad


def _two_word_bad(c, cf):
    """Word pairs of one expert whose decode_word_pair() decode of the two-word codes cf != decode_word()'s decode of
    the one-word codes c (pre-scale A registers)."""
    M = 0xFFFFFFFF
    a = c.to(torch.int64).view(-1, 2) & M
    b = cf.to(torch.int64).view(-1, 2) & M
    got, want = _two_word_dec(b[:, 0], b[:, 1]), _one_word_dec(a[:, 0]) + _one_word_dec(a[:, 1])
    ne = torch.zeros_like(a[:, 0], dtype=torch.bool)
    for g, wv in zip(got, want):
        ne |= g != wv
    return int(ne.sum())


def _signed_nibbles(w, s8):
    """codes uint8 [R, K/2] + scale bytes uint8 [R, K/16] -> e2m1 nibbles [R, K/16, 16]; a negative scale flips the code
    signs, a zero scale keeps only the (code ^ scale) sign bit (exact +-0)."""
    nib = torch.stack((w & 15, w >> 4), -1).view(w.shape[0], -1, 16)
    nib = nib ^ ((s8 >> 7).to(torch.uint8) << 3)[..., None]
    return torch.where(((s8 & 0x7F) == 0)[..., None], nib & 8, nib)


def _e5m3(s8):
    """|E4M3| scale bytes -> E5M3 bytes (sign dropped: it is in the codes)."""
    return torch.tensor(E4M3_TO_E5M3, dtype=torch.uint8, device=s8.device)[(s8 & 0x7F).long()]


def _as_int32(x):
    """int64 holding 32-bit patterns -> int32 with the same bits."""
    return torch.where(x >= 2 ** 31, x - 2 ** 32, x).to(torch.int32)


def _gf2_words(D):
    """Decoded bit patterns int64 -> stored words int64: stored bit i = parity(decoded & GF2_STORE_MASKS[i])
    (decode_word()'s GF(2) layout)."""
    word = torch.zeros_like(D)
    for i, m in enumerate(GF2_STORE_MASKS):
        x = D & m
        for s in (16, 8, 4, 2, 1):
            x = x ^ (x >> s)
        word |= (x & 1) << i
    return word


def _mma_two_word_bank(w13c, w2c):
    """Two-word code copies of the expert_gemm code banks for the ballot-routing 4-bit scale instances (the one-word
    banks stay for every other route), or None if any word pair's decode_word_pair() decode differs from decode_word()
    (_relayout_two_word_inplace checks each)."""
    b13, b2 = w13c.clone(), w2c.clone()
    if _relayout_two_word_inplace(b13) or _relayout_two_word_inplace(b2):
        return None
    return b13, b2


def _repack_mma(w, sf, gated):
    """expert_gemm_kernel layout. codes uint8 [R, K/2], scales fp8 [R, K/16] -> (int32 [T, 64, 32, 4], uint8 [T, 8, 32,
    16]). Tiles of 16 rows (_tile_rows), one 4-word code record per lane and k64 block; inside a word the 8 codes are
    GF(2)-scrambled for decode_word().
    Negative scales flip code signs; zero scales keep only the (code ^ scale) sign bit (bit-exact ±0)."""
    T = w.shape[0] // 16
    w, sf = _tile_rows(w, sf, gated)
    nib = _signed_nibbles(w, sf.view(torch.uint8))
    sf = _e5m3(sf.view(torch.uint8))
    n = nib.view(T, 2, 8, K64_BLOCKS_PER_ROW, 4, 4, 2, 2).to(torch.int64)  # [T, q, g, kb, t, j, p, h]
    D = torch.zeros((T, K64_BLOCKS_PER_ROW, 8, 4, 4), dtype=torch.int64, device=w.device)
    for r in range(4):  # register r = q + 2p: decoded bits 8r + 4h + (m0, e0, e1, s)
        for h in range(2):
            D |= n[:, r & 1, :, :, :, :, r >> 1, h].permute(0, 2, 1, 3, 4) << (8 * r + 4 * h)
    word = _as_int32(_gf2_words(D)).reshape(T, K64_BLOCKS_PER_ROW, 32, 4)
    sfv = sf.view(T, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(T, 8, 32, 16)
    return word.contiguous(), sfv.contiguous()


# expert_gemm_kernel 6-bit window: E5M3 byte 104 = 8.0; fields hold b - 104 in 6 bits (8.0 .. 2^10 * 1.875)
SCALE6_BASE = 104


def _pack_scale6(sfv, base=SCALE6_BASE):
    """8-bit scale layout uint8 [T, 8, 32, 16] -> 6-bit planar int32 [T, 8, 96], or None if a scale does not fit."""
    # _wgmma_scale6 calls this with base WGMMA_SCALE6_BASE (96)
    f = sfv.to(torch.int64) - base
    if bool(((f < 0) | (f > 63)).any()):
        return None
    F = lambda u, r: f[..., 4 * (u >> 1) + 2 * (u & 1) + r]  # block u, row g (r 0) / g+8 (r 1)
    P = lambda u: (F(u, 0) << 4) | (F(u, 1) << 20)
    Q = lambda u: (F(u, 0) << 10) | (F(u, 1) << 26)
    w0 = P(0) | Q(1) | (F(6, 0) & 15) | ((F(6, 1) & 15) << 16)
    w1 = P(2) | Q(3) | (F(7, 0) & 15) | ((F(7, 1) & 15) << 16)
    w2 = P(4) | Q(5) | (F(6, 0) >> 4) | ((F(7, 0) >> 4) << 2) | ((F(6, 1) >> 4) << 16) | ((F(7, 1) >> 4) << 18)
    T = sfv.shape[0]
    out = torch.empty((T, 8, 96), dtype=torch.int64, device=sfv.device)
    out[..., 0:64:2], out[..., 1:64:2], out[..., 64:] = w0, w1, w2
    return _as_int32(out)


def _unpack_scale6(s6, base=SCALE6_BASE):
    """Inverse of _pack_scale6: int32 [T, 8, 96] -> uint8 [T, 8, 32, 16] (the 8-bit layout)."""
    s = s6.to(torch.int64) & 0xFFFFFFFF
    w0, w1, w2 = s[..., 0:64:2], s[..., 1:64:2], s[..., 64:]
    f = [None] * 16  # index 2 * u + r
    for u, w in ((0, w0), (2, w1), (4, w2)):
        f[2 * u], f[2 * u + 1] = (w >> 4) & 63, (w >> 20) & 63
        f[2 * u + 2], f[2 * u + 3] = (w >> 10) & 63, (w >> 26) & 63
    f[12], f[13] = (w0 & 15) | ((w2 & 3) << 4), ((w0 >> 16) & 15) | (((w2 >> 16) & 3) << 4)
    f[14], f[15] = (w1 & 15) | (((w2 >> 2) & 3) << 4), ((w1 >> 16) & 15) | (((w2 >> 18) & 3) << 4)
    out = torch.empty((*s.shape[:-1], 32, 16), dtype=torch.int64, device=s.device)
    for u in range(8):
        for r in range(2):
            out[..., 4 * (u >> 1) + 2 * (u & 1) + r] = f[2 * u + r] + base
    return out.to(torch.uint8)


SCALE4_BASE = 128  # E5M3 window [128, 144) = scales [64, 256)
SCALE4_MAX_FLAG = 1e-3  # whole-tensor fallback to 6-bit scale above this flagged tile-warp share


def _pack_scale4(s8):
    """8-bit layout uint8 [T, 8, 32, 16] (E5M3) -> (int32 [T, 8, 72] 4-bit nibbles + 16-entry escape list per tile-warp,
    flagged tile-warp count). Zero scales are wildcards. Round-trips through _unpack_scale4 on every unflagged
    tile-warp."""
    T = s8.shape[0]
    v = s8.to(torch.int64).reshape(T * 8, 512)  # tile-warp, lane * 16 + byte
    win = ((v >= SCALE4_BASE) & (v < SCALE4_BASE + 16)) | (v == 0)
    nib = torch.where(win & (v != 0), v - SCALE4_BASE, torch.zeros_like(v)).view(T * 8, 32, 16)
    esc = ~win
    bad = esc & ((v < 64) | (v >= 191))
    cnt = esc.sum(1)
    flag = (cnt > 16) | bad.any(1)
    idx = torch.arange(512, device=v.device).expand(T * 8, 512)
    key = torch.where(esc, idx, torch.full_like(idx, 1024))
    ks, order = key.sort(1)
    ks, order = ks[:, :16], order[:, :16]
    val = torch.gather(v, 1, order) - 64
    ent = torch.where(ks < 512, (ks << 7) | val, torch.full_like(ks, 0xFFFF))
    ent = torch.where(flag[:, None], torch.full_like(ent, 0xFFFE), ent)
    n0 = sum((nib[..., i] | (nib[..., 4 + i] << 4)) << (8 * i) for i in range(4))
    n1 = sum((nib[..., 8 + i] | (nib[..., 12 + i] << 4)) << (8 * i) for i in range(4))
    out = torch.empty((T * 8, 72), dtype=torch.int64, device=v.device)
    out[:, 0:64:2], out[:, 1:64:2] = n0, n1
    out[:, 64:] = ent[:, 0::2] | (ent[:, 1::2] << 16)
    return _as_int32(out).view(T, 8, 72), int(flag.sum())


def _unpack_scale4(f4):
    """inverse of _pack_scale4 for unflagged tile-warps -> uint8 [T, 8, 32, 16] (zero-scale positions come back as 128 +
    0)."""
    T = f4.shape[0]
    w = f4.to(torch.int64).view(T * 8, 72) & 0xFFFFFFFF
    n0, n1 = w[:, 0:64:2], w[:, 1:64:2]
    by = torch.empty((T * 8, 32, 16), dtype=torch.int64, device=f4.device)
    for i in range(4):
        by[..., i], by[..., 4 + i] = (n0 >> (8 * i)) & 15, (n0 >> (8 * i + 4)) & 15
        by[..., 8 + i], by[..., 12 + i] = (n1 >> (8 * i)) & 15, (n1 >> (8 * i + 4)) & 15
    by = (by + SCALE4_BASE).view(T * 8, 512)
    ent = torch.stack((w[:, 64:] & 0xFFFF, w[:, 64:] >> 16), -1).view(T * 8, 16)
    ok = ent < 0xFFFE
    rows = torch.arange(T * 8, device=f4.device)[:, None].expand(T * 8, 16)
    by[rows[ok], (ent >> 7)[ok]] = (ent & 127)[ok] + 64
    return by.view(T, 8, 32, 16).to(torch.uint8)


def _scale4_bank(s8, enabled):
    """per expert 4-bit banks from the 8-bit layout (enabled: the 6-bit layout is on, else (None, 0)); None when the
    flagged share exceeds SCALE4_MAX_FLAG or an unflagged tile-warp does not round-trip (then this tensor keeps 6-bit
    scale)."""
    if not enabled:
        return None, 0
    outs, flagged, tw = [], 0, 0
    for e in range(s8.shape[0]):
        f4, nf = _pack_scale4(s8[e])
        back = _unpack_scale4(f4).view(-1, 512)
        ref = s8[e].reshape(-1, 512)
        fl = (f4.view(-1, 72)[:, 64] & 0xFFFF) == 0xFFFE
        same = (back == ref) | (ref == 0)
        if not bool(same[~fl].all()):
            return None, -1
        outs.append(f4); flagged += nf; tw += ref.shape[0]
    if flagged > SCALE4_MAX_FLAG * tw:
        return None, flagged
    return torch.stack(outs), flagged


SCALE5_BASE = 120  # E5M3 window [120, 151) = scales [32, 448]; field 31 (E5M3 151) is never a scale
SCALE5_MAX_FLAG = 1e-3  # whole-tensor fallback (small kernel off) above this flagged tile-warp share


def _pack_scale5(s8):
    """8-bit layout uint8 [T, 8, 32, 16] (E5M3) -> (int32 [T, 8, 80], flagged tile-warp count): per tile-warp 64
    words of nibbles (lane L: words 2 L, 2 L + 1 = bytes 0-7 / 8-15, low then high nibble per byte, as _pack_scale4)
    + 16 words of high bits (word j: lane 2 j at bits 8 i + 4 + k, lane 2 j + 1 at bits 8 i + k, for byte 4 k + i),
    field f = E5M3 - 120.
    A tile-warp with a byte outside [120, 151) (zero scales included) is flagged: all 80 words 0xFFFFFFFF (lane 0 then
    reads nibbles and high bits all ones, i.e. fields 31, which no scale has) and it reads its 6-bit copy."""
    T = s8.shape[0]
    v = s8.to(torch.int64).reshape(T * 8, 32, 16)
    f = v - SCALE5_BASE
    ok = (f >= 0) & (f < 31)
    flag = ~ok.view(T * 8, 512).all(1)
    f = torch.where(ok, f, torch.zeros_like(f))
    nib, hi = f & 15, f >> 4
    n0 = sum((nib[..., i] | (nib[..., 4 + i] << 4)) << (8 * i) for i in range(4))
    n1 = sum((nib[..., 8 + i] | (nib[..., 12 + i] << 4)) << (8 * i) for i in range(4))
    hw = sum((hi[:, 0::2, 4 * k + i] << (8 * i + 4 + k)) | (hi[:, 1::2, 4 * k + i] << (8 * i + k))
             for k in range(4) for i in range(4))
    out = torch.empty((T * 8, 80), dtype=torch.int64, device=v.device)
    out[:, 0:64:2], out[:, 1:64:2], out[:, 64:] = n0, n1, hw
    out[flag] = 0xFFFFFFFF
    return _as_int32(out).view(T, 8, 80), int(flag.sum())


def _unpack_scale5(f5):
    """inverse of _pack_scale5 for unflagged tile-warps, by expert_gemm_small_kernel's own bit operations -> uint8
    [T, 8, 32, 16] E5M3."""
    T = f5.shape[0]
    w = f5.to(torch.int64).view(T * 8, 80) & 0xFFFFFFFF
    n0, n1 = w[:, 0:64:2], w[:, 1:64:2]
    hw = w[:, 64:].repeat_interleave(2, 1)
    hw = torch.where(torch.arange(32, device=f5.device) % 2 == 1, (hw << 4) & 0xFFFFFFFF, hw)
    sb = [(n0 & 0x0F0F0F0F) | (hw & 0x10101010), ((n0 >> 4) & 0x0F0F0F0F) | ((hw >> 1) & 0x10101010),
          (n1 & 0x0F0F0F0F) | ((hw >> 2) & 0x10101010), ((n1 >> 4) & 0x0F0F0F0F) | ((hw >> 3) & 0x10101010)]
    by = torch.stack([(sb[k] >> (8 * i)) & 255 for k in range(4) for i in range(4)], -1)
    return (by + SCALE5_BASE).view(T, 8, 32, 16).to(torch.uint8)


def _scale5_bank(s8, enabled):
    """per expert 5-bit banks from the 8-bit layout (enabled: the 6-bit layout is on, else None); None when the flagged
    share exceeds SCALE5_MAX_FLAG or an unflagged tile-warp does not round-trip bitwise (whole bank, every expert)."""
    if not enabled:
        return None
    outs, flagged, tw = [], 0, 0
    for e in range(s8.shape[0]):
        f5, nf = _pack_scale5(s8[e])
        fl = (f5.view(-1, 80)[:, 64] == -1) & (f5.view(-1, 80)[:, 0] == -1)
        same = (_unpack_scale5(f5).view(-1, 512) == s8[e].reshape(-1, 512)).all(1)
        if not bool(same[~fl].all()) or int(fl.sum()) != nf:
            return None
        outs.append(f5); flagged += nf; tw += fl.numel()
    return torch.stack(outs) if flagged <= SCALE5_MAX_FLAG * tw else None


def _repack_mma_bank(w, sf, gated, n):
    """Codes + BOTH scale layouts for experts [0, n); the 6-bit one is None unless EVERY scale of EVERY expert fits
    and round-trips bitwise to the 8-bit layout."""
    cs, s8s, s6s = [], [], []
    for e in range(n):
        c, s8 = _repack_mma(w[e], sf[e], gated)
        cs.append(c); s8s.append(s8)
        if s6s is not None:
            s6 = _pack_scale6(s8)
            s6s = s6s + [s6] if s6 is not None and torch.equal(_unpack_scale6(s6), s8) else None
    return torch.stack(cs), torch.stack(s8s), (torch.stack(s6s) if s6s is not None else None)


def _repack_wgmma(w, sf, gated):
    """wgmma layout of one expert: codes uint8 [R, K/2], scales fp8 [R, K/16] ->
    (int32 [R/128, 32, 2048], uint8 [R/128, 32, 1024]). Row block tb (128 rows = 8 tiles of 16, gated tiles
    as in _repack_mma) x k chunk kc (128) is one contiguous 8 KB + 1 KB pipeline stage. Tile j, k64 block kb,
    lane (g, t), word s (k16 step 4kb+s) holds the wgmma/mma A fragment in the standard k order: register
    r = q + 2p is row g + 8q, elements 16(4kb+s) + 8p + 2t + h, same nibble bit layout as _repack_mma (decode_word()).
    Scales per (tile j, row g): 8 k16 steps x (row g byte, row g+8 byte)."""
    R, KH = w.shape
    K = KH * 2
    RB, KC = R // 128, K // 128
    w, sf = _tile_rows(w, sf, gated)
    nib = _signed_nibbles(w, sf.view(torch.uint8))
    sf = _e5m3(sf.view(torch.uint8))
    n = nib.view(RB, 8, 2, 8, KC, 2, 4, 2, 4, 2)  # [RB, j, q, g, KC, kb, s, p, t, h]
    word = torch.zeros((RB, KC, 8, 2, 8, 4, 4), dtype=torch.int64, device=w.device)  # [RB, KC, j, kb, g, t, s]
    for q in range(2):
        for p in range(2):
            for h in range(2):
                c = n[:, :, q, :, :, :, :, p, :, h].permute(0, 3, 1, 4, 2, 6, 5).to(torch.int64)
                word |= c << (8 * (q + 2 * p) + 4 * h)  # decoded bits 8r + 4h + (m0, e0, e1, s)
    word = _as_int32(_gf2_words(word)).reshape(RB, KC, 2048)
    sfv = sf.view(RB, 8, 2, 8, KC, 8).permute(0, 4, 1, 3, 5, 2).reshape(RB, KC, 1024)
    return word.contiguous(), sfv.contiguous()


def _repack_wgmma_bank(w, sf, gated, n):
    """wgmma-layout codes and 8-bit stage scales of experts [0, n), stacked."""
    cs, ss = zip(*(_repack_wgmma(w[e], sf[e], gated) for e in range(n)))
    return torch.stack(cs), torch.stack(ss)


WGMMA_SCALE6_BASE = 96  # expert_gemm_persistent_kernel 6-bit window (E5M3 96 = 4.0 .. 159), OR decode


def _wgmma_scale6(s):
    """6-bit wg scales: expert_gemm_persistent_kernel 8-bit stage scales uint8 [B, RB, KC, 1024] -> 6-bit blocks int32
    [B, RB, KC, 192] (768 B: lane L's uint4 (w0, w1 of h 0, w0, w1 of h 1) at 16 L, its uint2 (w2 of h 0, h 1) at 512 +
    8 L), or None unless every field fits [0, 63] and round-trips bitwise (_unpack_scale6) for every expert."""
    out = []
    for e in range(s.shape[0]):
        RB, KC = s.shape[1], s.shape[2]
        v = s[e].reshape(-1, 8, 32, 16)  # raw uint4 (block, h, lane): 16 E5M3 bytes each, any grouping of 8 (block, h)
        p = _pack_scale6(v, WGMMA_SCALE6_BASE)
        if p is None or not torch.equal(_unpack_scale6(p, WGMMA_SCALE6_BASE), v):
            return None
        p = p.view(RB, KC, 2, 96)  # [.., h, (w0 w1) x 32 lanes | w2 x 32 lanes]
        a = p[..., :64].reshape(RB, KC, 2, 32, 2).permute(0, 1, 3, 2, 4).reshape(RB, KC, 128)
        b = p[..., 64:].permute(0, 1, 3, 2).reshape(RB, KC, 64)
        out.append(torch.cat((a, b), -1))
    return torch.stack(out)


def _wgmma_pair_blob(c, s):
    """codes int32 [B, RB, KC, 2048] + scales uint8 [B, RB, KC, 1024] -> one uint8 tensor of 18 KB pair blobs
    [B, RB, KC / 2, 18432] = [codes(2i) | codes(2i+1) | scales(2i) | scales(2i+1)] (the same bytes, no copy kept)."""
    B, RB, KC, _ = c.shape
    cb = c.view(torch.uint8).view(B, RB, KC // 2, 2 * 8192)
    # 6-bit wg scales: 2 x 1024 (8-bit) or 2 x 768 (6-bit) scale bytes
    sb = s.contiguous().view(torch.uint8).view(B, RB, KC // 2, -1)
    return torch.cat((cb, sb), -1)


# ==================== Shared: round trips (dump kernels against nvfp4.dequantize) ====================
# Synthetic blocks, then every expert of each packed bank, decoded by the dump kernels: torch.equal to nvfp4.dequantize.

def _fitting_scale_bytes(base, shape, gen, device):
    """Random E4M3 scale bytes of `shape`, uniform over every byte (both signs) whose E5M3 byte b fits a 6-bit field (0
    <= b - base < 64)."""
    fit = torch.tensor([b for b in range(127) if 0 <= E4M3_TO_E5M3[b] - base < 64], dtype=torch.uint8, device=device)
    fit = torch.cat((fit, fit | 0x80))
    return fit[torch.randint(0, fit.numel(), shape, generator=gen, device=device)]


def _check_layout_decoders(ext, weights, device):
    """Decode checks of the dump kernels against nvfp4.dequantize on synthetic blocks, then the 6-bit scale layout on
    synthetic scales: (why a decode check fails, why the 6-bit check fails), each None if it passes."""
    # Exactness on synthetic blocks covering every scale byte (zero, negative, subnormal; NaN excluded); real weights:
    # whole-bank round trips.
    gen = torch.Generator(device=device).manual_seed(0)
    sb = torch.arange(256, device=device, dtype=torch.uint8)
    sb = sb[(sb & 0x7F) != 0x7F]
    syn_sf = sb[torch.randint(0, sb.numel(), (32, 256), generator=gen, device=device)].view(torch.float8_e4m3fn)
    syn_w = torch.randint(0, 256, (32, 2048), generator=gen, device=device, dtype=torch.uint8)
    why = (_check_exact_mma(ext, syn_w, syn_sf, True, "synthetic gated")
           or _check_exact_mma(ext, syn_w, syn_sf, False, "synthetic plain"))
    syn_w2 = torch.randint(0, 256, (128, 2048), generator=gen, device=device, dtype=torch.uint8)
    syn_sf2 = sb[torch.randint(0, sb.numel(), (128, 256), generator=gen, device=device)].view(torch.float8_e4m3fn)
    why = (why or _check_exact_wgmma(ext, syn_w2, syn_sf2, True, "synthetic gated")
           or _check_exact_wgmma(ext, syn_w2, syn_sf2, False, "synthetic plain"))

    # 6-bit scale: synthetic scales covering every fitting E5M3 byte (both signs).
    syn_sf6 = _fitting_scale_bytes(SCALE6_BASE, (32, 256), gen, device).view(torch.float8_e4m3fn)
    return why, (_check_exact_mma6(ext, syn_w, syn_sf6, True, "synthetic scales")
                 or _check_exact_mma6(ext, syn_w, syn_sf6, False, "synthetic scales"))


def _check_exact_mma(ext, w, sf, gated, what):
    """Kernel dequant (times 2^7) == nvfp4.dequantize(codes, sf, 1) in value (float compare): None, else why not."""
    ok = _synthetic_round_trip(ext.dump_mma_codes, _repack_mma(w, sf, gated), w, sf, _tile_rows, gated)
    return None if ok else f"expert_gemm layout dequant differs from nvfp4.dequantize: {what}"


def _check_exact_mma6(ext, w, sf, gated, what):
    """6-bit scale: kernel dequant through the 6-bit layout == nvfp4.dequantize in value: None, else why not."""
    c, s8 = _repack_mma(w, sf, gated)
    s6 = _pack_scale6(s8)
    ok = s6 is not None and _synthetic_round_trip(ext.dump_mma_codes_scale6, (c, s6), w, sf, _tile_rows, gated)
    return None if ok else f"dequant differs from nvfp4.dequantize on {what}"


def _check_exact_wgmma(ext, w, sf, gated, what):
    """The same check for the wgmma layout: kernel dequant (times 2^7) == nvfp4.dequantize in value (float compare):
    None, else why not."""
    ok = _synthetic_round_trip(ext.dump_wgmma_codes, _repack_wgmma(w, sf, gated), w, sf, _tile_rows, gated)
    return None if ok else f"wgmma layout dequant differs from nvfp4.dequantize: {what}"


def _tile_rows(w, sf, gated):
    """Row order of the expert_gemm / wgmma banks: gated w13 rows in tiles of 8 gate + 8 up rows."""
    if not gated:
        return w, sf
    R = w.shape[0]
    idx = torch.arange(R, device=w.device).view(2, R // 16, 8).permute(1, 0, 2).reshape(-1)
    return w[idx], sf[idx]


def _dumped(dump, rows, *bank, planes=1):
    """A dump kernel's decode of one expert's bank entries: float [planes, rows, 4096] (stored values times 2^7, as e2m1
    * scale)."""
    out = torch.empty((planes, rows, 4096), dtype=torch.int16, device=bank[0].device)
    dump(*bank, *out)
    return out.view(torch.bfloat16).float() * 128.0


def _synthetic_round_trip(dump, bank, w, sf, rows, gated, planes=1):
    """A dump kernel's decode of one synthetic bank (times 2^7, every plane) == nvfp4.dequantize of its codes and
    scales in the bank's row order rows(w, sf, gated), in value (float compare)."""
    import nvfp4
    got = _dumped(dump, w.shape[0], *bank, planes=planes)
    return bool((got == nvfp4.dequantize(*rows(w, sf, gated), 1.0)).all())


def _bank_round_trip(dump, entries, w, sf, rows, gated, n, planes=1):
    """Whole-bank round trip: for every expert e < n, the dump kernel's decode of entries(e) (the expert's bank entries
    as the kernels read them) is torch.equal to nvfp4.dequantize of the expert's codes and scales in the bank's row
    order rows(w[e], sf[e], gated). Codes under a zero scale are stored as +-0, so the comparison is in value."""
    import nvfp4
    for e in range(n):
        got = _dumped(dump, w.shape[1], *entries(e), planes=planes)
        if not torch.equal(got, nvfp4.dequantize(*rows(w[e], sf[e], gated), 1.0).expand_as(got)):
            return False
    return True


def _one_word_tables():
    """decode_word_pair()'s GF(2)-linear map back to one-word codes as 8 byte tables: tab[k][b] = the one-word pair (64
    bits, as int64) whose decode_word() registers equal decode_word_pair()'s (_two_word_dec) on the two-word pair with
    byte k = b, rest 0 (registers -> decoded bits via DECODED_P_BITS -> stored bits via GF2_STORE_MASKS). Shifts,
    rotates, byte permutes, XOR and masks are linear, so the XOR over the 8 bytes decodes any pair."""
    tabs = []
    for k in range(8):
        regs = [_two_word_dec((b << 8 * k) & 0xFFFFFFFF, (b << 8 * k) >> 32) for b in range(256)]
        tabs.append([_to_int64(_parity_bits(_pack_regs(r[:4]), GF2_STORE_MASKS)
                               | _parity_bits(_pack_regs(r[4:]), GF2_STORE_MASKS) << 32) for r in regs])
    return tabs


def _xor_byte_tables(cf, tab):
    """Code words int32 [..., 2048] (one expert) as word pairs -> the GF(2)-linear image of each pair: XOR over its 8
    bytes of tab[k][byte k] (tab: int64 [8, 256], _one_word_tables or _two_word_tables)."""
    v = cf.contiguous().view(torch.int64)
    o = torch.zeros_like(v)
    for k in range(8):
        o ^= tab[k][(v >> 8 * k) & 255]
    return o.view(torch.int32).view(cf.shape)


def _mma_bank_matches(dump, codes, scales, w, sf, gated, n):
    """_bank_round_trip of an expert_gemm bank: one-word codes with 8-bit scales (dump: ext.dump_mma_codes) or 6-bit
    scales (ext.dump_mma_codes_scale6)."""
    return _bank_round_trip(dump, lambda e: (codes[e], scales[e]), w, sf, _tile_rows, gated, n)


def _scale4_bank_matches(ext, codes, f4, s6, w, sf, gated, n):
    """_bank_round_trip of the 4-bit scale bank: per expert, the 8-bit layout as expert_gemm_kernel's SCALE4 expand
    reads it (nibble + 128, escape entries patched: _unpack_scale4; a tile-warp with an 0xFFFE entry reads its 6-bit
    copy, scale4_field = _unpack_scale6) with the expert's codes through dump_mma_codes."""
    def entries(e):
        ent = f4[e].view(-1, 72)[:, 64:].to(torch.int64) & 0xFFFFFFFF
        flag = ((ent & 0xFFFF) == 0xFFFE) | ((ent >> 16) == 0xFFFE)
        s8 = torch.where(flag.any(1).view(-1, 8)[..., None, None], _unpack_scale6(s6[e]),
                         _unpack_scale4(f4[e])).contiguous()
        return codes[e], s8
    return _bank_round_trip(ext.dump_mma_codes, entries, w, sf, _tile_rows, gated, n)


def _one_word_blob_codes(b, tab):
    """One expert's pair blob uint8 [RB, KC / 2, bytes] -> (RB, KC, its two-word codes mapped back to one-word int32
    [RB, KC, 2048])."""
    RB, KC = b.shape[0], 2 * b.shape[1]
    return RB, KC, _xor_byte_tables(b[..., :16384].contiguous().view(torch.int32).view(RB, KC, 2048), tab)


def _wgmma_blob_bank_matches(ext, blob, six, weights, k, gated, n):
    """_bank_round_trip of an untransposed pair blob (_wgmma_pair_blob): two-word codes back to one-word
    (_xor_byte_tables), stage scales 8-bit as stored or 6-bit through scale6_pair_wgmma's field map (_unpack_scale6 at
    base 96), then dump_wgmma_codes."""
    tab = torch.tensor(_one_word_tables(), dtype=torch.int64, device=blob.device)

    def entries(e):
        b = blob[e]
        RB, KC, c = _one_word_blob_codes(b, tab)
        s = b[..., 16384:].contiguous().view(RB, KC, -1)
        # [RB, KC, 192] int32: lane-major (w0, w1) x 2 halves, then w2 x 2 halves -> _wgmma_scale6's [.., h, 96]
        if six:
            p = s.view(torch.int32)
            a = p[..., :128].reshape(RB, KC, 32, 2, 2).permute(0, 1, 3, 2, 4).reshape(RB, KC, 2, 64)
            p = torch.cat((a, p[..., 128:].reshape(RB, KC, 32, 2).permute(0, 1, 3, 2)), -1)
            s = _unpack_scale6(p.reshape(-1, 8, 96), WGMMA_SCALE6_BASE).reshape(RB, KC, 1024)
        return c, s
    return _bank_round_trip(ext.dump_wgmma_codes, entries, weights[k], weights[k + "_sf"], _tile_rows, gated, n)


# prepare check: dump_mma_codes_kernel (8-bit and 6-bit scale expert_gemm layouts) and its two entries
CUDA_DUMP_MMA = r"""// ==== dump_mma_codes_kernel ====
// Prepare-only layout check of the mma layout. ScaleT uint4: 8-bit scale fields; uint32_t: 6-bit scale fields. Inputs:
// codes / scales of ntiles tiles. Outputs: out uint16 = bf16 bits of the dequantised tiles [ntiles * 16, H] (e2m1 *
// scale * 2^-7) in tile-row order. Grid: ntiles * 8 CTAs x 32 threads (one warp per (tile, 512-wide K slice)). No
// synchronisation. Precision: exact bf16 products.
template <typename ScaleT>
__global__ void dump_mma_codes_kernel(const uint4* __restrict__ codes, const ScaleT* __restrict__ scales,
                                      uint16_t* out) {
  constexpr bool SCALE6 = std::is_same_v<ScaleT, uint32_t>;
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3, tile = blockIdx.x >> 3, w = blockIdx.x & 7;
  uint4 sv;
  uint32_t w0, w1, w2;
  if constexpr (SCALE6) {
    const uint32_t* b = scales + ((size_t)tile * 8 + w) * 96;
    w0 = b[2 * lane]; w1 = b[2 * lane + 1]; w2 = b[64 + lane];
  } else {
    sv = scales[((size_t)tile * 8 + w) * 32 + lane];
  }
  for (int u = 0; u < 8; ++u) {
    const int kb = 8 * w + u;
    uint32_t sg, sg8;
    if constexpr (SCALE6) broadcast_halves(scale6_pair(u, w0, w1, w2), sg, sg8);
    else if (u & 1) scale_pair_e5m3<1>(pick(sv, u >> 1), sg, sg8); else scale_pair_e5m3<0>(pick(sv, u >> 1), sg, sg8);
    const uint4 cw = codes[((size_t)tile * K64_BLOCKS_PER_ROW + kb) * 32 + lane];
    for (int j = 0; j < 4; ++j) {
      uint32_t a[4];
      decode_word(pick(cw, j), sg, sg8, a);
      for (int r = 0; r < 4; ++r)
        for (int h = 0; h < 2; ++h) {
          const int row = tile * 16 + g + 8 * (r & 1), k = kb * 64 + 16 * t + 4 * j + 2 * (r >> 1) + h;
          out[(size_t)row * HIDDEN_DIM + k] = h ? (a[r] >> 16) : (a[r] & 0xFFFFu);
        }
    }
  }
}

template <typename ScaleT>
static void launch_dump_mma(torch::Tensor& codes, torch::Tensor& scales, torch::Tensor& out) {
  dump_mma_codes_kernel<ScaleT><<<codes.size(0) * 8, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)codes.data_ptr(), (const ScaleT*)scales.data_ptr(), (uint16_t*)out.data_ptr());
  check_cuda(cudaGetLastError(), __PRETTY_FUNCTION__);
}

void dump_mma_codes_scale6(torch::Tensor codes, torch::Tensor scales, torch::Tensor out) {
  launch_dump_mma<uint32_t>(codes, scales, out);
}

void dump_mma_codes(torch::Tensor codes, torch::Tensor scales, torch::Tensor out) {
  launch_dump_mma<uint4>(codes, scales, out);
}

"""


# prepare check: dump_wgmma_codes_kernel (wgmma layout)
CUDA_DUMP_WGMMA_KERNEL = r"""// ==== dump_wgmma_codes_kernel ====
// Prepare-only layout check of the wgmma repack. Inputs: codes / scales per (128-row block tb, k128 chunk kc). Outputs:
// out uint16 = bf16 bits of rows tb * 128.., k kc * 128.. (e2m1 * scale * 2^-7). Grid: blocks * K128_CHUNKS CTAs x 128
// threads. No synchronisation. Precision: exact bf16 products.
__global__ void dump_wgmma_codes_kernel(const uint4* __restrict__ codes, const uint4* __restrict__ scales,
                                        uint16_t* out) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int tb = blockIdx.x / K128_CHUNKS, kc = blockIdx.x % K128_CHUNKS;
  const uint4* cs = codes + (size_t)blockIdx.x * 512;
  const uint4* ss = scales + (size_t)blockIdx.x * 64;
  for (int sub = 0; sub < 2; ++sub) {
    const int j = 4 * sub + warp;
    const uint4 sv = ss[j * 8 + g];
    for (int kb = 0; kb < 2; ++kb) {
      const uint4 cw = cs[(j * 2 + kb) * 32 + lane];
      for (int s = 0; s < 4; ++s) {
        const int k16 = kb * 4 + s;
        uint32_t sg, sg8, a[4];
        if (k16 & 1) scale_pair_e5m3<1>(pick(sv, k16 >> 1), sg, sg8);
        else scale_pair_e5m3<0>(pick(sv, k16 >> 1), sg, sg8);
        decode_word(pick(cw, s), sg, sg8, a);
        for (int r = 0; r < 4; ++r)
          for (int h = 0; h < 2; ++h) {
            const int row = tb * 128 + j * 16 + g + 8 * (r & 1);
            const int k = kc * 128 + k16 * 16 + 2 * t + 8 * (r >> 1) + h;
            out[(size_t)row * HIDDEN_DIM + k] = h ? (a[r] >> 16) : (a[r] & 0xFFFFu);
          }
      }
    }
  }
}

"""


# prepare check: dump_wgmma_codes entry, dump_wgmma_kpair_codes_kernel and its entry
CUDA_DUMP_WGMMA_ENTRIES = r"""void dump_wgmma_codes(torch::Tensor codes, torch::Tensor scales, torch::Tensor out) {
  dump_wgmma_codes_kernel<<<codes.size(0) * K128_CHUNKS, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)codes.data_ptr(), (const uint4*)scales.data_ptr(), (uint16_t*)out.data_ptr());
  check_cuda(cudaGetLastError(), "dump_wgmma_codes_kernel");
}

// ==== dump_wgmma_kpair_codes_kernel ====
// Prepare-only layout check of the K-pair bank. Inputs: codes, k256 (r256) and k128 (r128) per-thread scale records.
// Outputs: CTA (tb, i) decodes stage pair i of row block tb with kpair_scale_pair from the k256 record into out and
// from the k128 records into out2: uint16 bf16 bits (e2m1 * scale * 2^-7) of rows tb * 128.., each logical k of a k64
// block written at its physical k. Grid: blocks * K128_CHUNKS / 2 CTAs x 256 threads. No synchronisation. Precision:
// exact bf16 products.
__global__ void __launch_bounds__(256) dump_wgmma_kpair_codes_kernel(const uint4* __restrict__ codes,
                                                  const uint8_t* __restrict__ r256, const uint8_t* __restrict__ r128,
                                                  uint16_t* out, uint16_t* out2) {
  const int tid = threadIdx.x, lane = tid & 31, j = tid >> 5, g = lane >> 2, t = lane & 3;
  const int tb = blockIdx.x / (K128_CHUNKS / 2), i = blockIdx.x % (K128_CHUNKS / 2);
  const uint8_t* q = r256 + (size_t)blockIdx.x * 1536;
  const uint32_t w = *reinterpret_cast<const uint32_t*>(q + 4 * tid);
  const uint32_t y = __byte_perm((uint32_t)*reinterpret_cast<const uint16_t*>(q + 1024 + 2 * tid), w, 0x6140);
  for (int kb = 0; kb < 4; ++kb) {
    const int kc = 2 * i + (kb >> 1);
    const uint8_t* q8 = r128 + ((size_t)tb * K128_CHUNKS + kc) * 768;
    const uint32_t ya = *reinterpret_cast<const uint16_t*>(q8 + 2 * tid);
    const uint32_t wa = __byte_perm(ya, (uint32_t)q8[512 + tid], 0x2410);
    const uint4 cw = codes[((size_t)tb * K128_CHUNKS + kc) * 512 + (j * 2 + (kb & 1)) * 32 + lane];
    for (int v = 0; v < 2; ++v) {
      uint32_t sg, sg8;
      broadcast_halves(v ? kpair_scale_pair<false>(kb & 1, wa, ya, 0x7C007C00u)
                       : kpair_scale_pair<true>(kb, w, y, 0x7C007C00u),
                       sg, sg8);
      for (int s = 0; s < 4; ++s) {
        uint32_t a[4];
        decode_word(pick(cw, s), sg, sg8, a);
        for (int r = 0; r < 4; ++r)
          for (int h = 0; h < 2; ++h) {
            const int row = tb * 128 + j * 16 + g + 8 * (r & 1);
            const int n = 16 * s + 8 * (r >> 1) + 2 * t + h;  // logical k inside the k64 block
            const int k = kc * 128 + (kb & 1) * 64 + 16 * ((n >> 1) & 3) + 2 * (n >> 3) + (n & 1);
            (v ? out2 : out)[(size_t)row * HIDDEN_DIM + k] = h ? (a[r] >> 16) : (a[r] & 0xFFFFu);
          }
      }
    }
  }
}
void dump_wgmma_kpair_codes(torch::Tensor codes, torch::Tensor r256, torch::Tensor r128, torch::Tensor out,
                            torch::Tensor out2) {
  TORCH_CHECK(codes.size(-1) == 2048 && r256.size(-1) == 1536 && r128.size(-1) == 768 && out.size(-1) == HIDDEN_DIM
              && out2.size(-1) == HIDDEN_DIM);
  dump_wgmma_kpair_codes_kernel<<<codes.size(0) * (K128_CHUNKS / 2), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)codes.data_ptr(), (const uint8_t*)r256.data_ptr(), (const uint8_t*)r128.data_ptr(),
      (uint16_t*)out.data_ptr(), (uint16_t*)out2.data_ptr());
  check_cuda(cudaGetLastError(), "dump_wgmma_kpair_codes_kernel");
}

"""


# ==================== Shared: K-pair transposed bank, packing and self-checks ====================

# ---- Prepare-time checks of K-pair ----
# What: the transposed bank is built and checked three ways: dump against nvfp4.dequantize in value, the permuted route
#   against a bank whose order matches (bitwise), and output on real weights against the plain-order kernels on the
#   untransposed bank (TRANSPOSED_CHECK_RTOL). A failed check selects the untransposed bank
#   (prepare records the failed check in state["fallbacks"]).
def _kpair_perm(device):
    """K-pair: logical element n of a k64 block holds physical element P(n) (pair L <- 8 (L & 3) + (L >> 2))."""
    n = torch.arange(64, device=device)
    return 16 * ((n >> 1) & 3) + 2 * (n >> 3) + (n & 1)


def _kpair_rows(w, sf, gated):
    """K-pair bank row order: w13 rows -> P(8j + g) inside each 64-feature tile (both halves), then _repack_wgmma's gate
    / up tiles."""
    if not gated:
        return w, sf
    R = w.shape[0]
    rp = (torch.arange(R // 64, device=w.device)[:, None] * 64 + _kpair_perm(w.device)).reshape(-1)
    idx = torch.arange(R, device=w.device).view(2, R // 16, 8).permute(1, 0, 2).reshape(-1)
    return w[rp][idx], sf[rp][idx]


def _repack_wgmma_kpair(w, sf, gated):
    """K-pair layout of one expert: (codes int32 [R/128, K/128, 2048] in _repack_wgmma's decode_word() layout on the
    K-pair transposed bank, E5M3 scales uint8 [R/128, K/128, 8 (j), 8 (g), 8 (physical group of the k128 chunk), 2 (row
    g / g+8)]). The scale re-encode runs on the physical groups; then each k64 block is transposed (logical n <- P(n))
    and packed by _repack_wgmma with a scale of 1.0 (identity re-encode)."""
    R, KH = w.shape
    w, sf = _kpair_rows(w, sf, gated)
    s8 = sf.view(torch.uint8)
    nib = _signed_nibbles(w, s8).view(R, KH // 32, 64)[:, :, _kpair_perm(w.device)].reshape(R, KH, 2)
    one = torch.full_like(s8, 0x38).view(torch.float8_e4m3fn)  # 1.0: _repack_wgmma's scale re-encode is the identity
    c, _ = _repack_wgmma(nib[..., 0] | (nib[..., 1] << 4), one, False)  # rows already in bank order
    e5 = _e5m3(s8)
    return c, e5.view(R // 128, 8, 2, 8, KH // 64, 8).permute(0, 4, 1, 3, 5, 2).contiguous()


def _kpair_scale_records(s):
    """K-pair per-thread 6-bit scale records from _repack_wgmma_kpair's scales: (r256 uint8 [RB, KC/2, 1536] = u32 at 4
    tid + u16 at 1024 + 2 tid, r128 uint8 [RB, KC, 768] = u16 at 2 tid + u8 at 512 + tid), or None if a field leaves [0,
    63]. Thread tid = 32 j + 4 g + t owns group t of every k64 block, rows g / g + 8 (fields = E5M3 - 96, decoded by
    kpair_scale_pair)."""
    f = s.to(torch.int64) - WGMMA_SCALE6_BASE
    if bool(((f < 0) | (f > 63)).any()):
        return None
    RB, KC = f.shape[:2]
    f = f.view(RB, KC, 8, 8, 2, 4, 2).permute(0, 1, 4, 6, 2, 3, 5).reshape(RB, KC, 2, 2, 256)  # [.., kb2, row, tid]
    le = lambda v, nb: torch.stack([(v >> (8 * b)) & 255 for b in range(nb)], -1).flatten(-2)  # little-endian bytes
    a = f[:, :, 0, 0] | (f[:, :, 1, 0] << 6) | ((f[:, :, 1, 1] >> 2) << 12)
    b = f[:, :, 0, 1] | ((f[:, :, 1, 1] & 3) << 6)
    r128 = torch.cat((le(a, 2), b), -1).to(torch.uint8)
    A, B = f[:, 0::2], f[:, 1::2]
    a0, b0, a1, b1 = A[:, :, 0, 0], A[:, :, 0, 1], A[:, :, 1, 0], A[:, :, 1, 1]
    a2, b2, a3, b3 = B[:, :, 0, 0], B[:, :, 0, 1], B[:, :, 1, 0], B[:, :, 1, 1]
    w = (a0 << 4) | (b0 << 20) | (a1 << 10) | (b1 << 26) | (a3 >> 2) | ((b3 >> 2) << 16)
    h = a2 | ((a3 & 3) << 6) | (b2 << 8) | ((b3 & 3) << 14)
    return torch.cat((le(w, 4), le(h, 2)), -1).to(torch.uint8), r128


def _repack_wgmma_kpair_bank(w, sf, gated, n):
    """K-pair bank of n experts, or None if a scale field does not fit."""
    cs, r2, r1 = [], [], []
    for e in range(n):
        c, s = _repack_wgmma_kpair(w[e], sf[e], gated)
        r = _kpair_scale_records(s)
        if r is None:
            return None
        cs.append(c); r2.append(r[0]); r1.append(r[1])
    return torch.stack(cs), torch.stack(r2), torch.stack(r1)


def _wgmma_kpair_pair_blob(c, r256, r128):
    """K-pair pair blob [B, RB, KC/2, 19456] = [codes 2i | codes 2i+1 | r256 | r128(2i) | r128(2i+1)]: a k256 stage
    copies the first 17,920 B, a k128 stage its 8 KB codes and its 768 B record."""
    B, RB, KC, _ = c.shape
    return torch.cat((c.view(torch.uint8).view(B, RB, KC // 2, 16384), r256, r128.reshape(B, RB, KC // 2, 1536)), -1)


def _check_dump_kpair(ext, w, sf, gated):
    """K-pair dump check: dump_wgmma_kpair_codes_kernel (kpair_scale_pair on the k256 and on the k128 records) ==
    nvfp4.dequantize at the physical k, in value (float compare): None, else why not."""
    c, s = _repack_wgmma_kpair(w, sf, gated)
    r = _kpair_scale_records(s)
    ok = r is not None and _synthetic_round_trip(ext.dump_wgmma_kpair_codes, (c, *r), w, sf, _kpair_rows, gated,
                                                 planes=2)
    return None if ok else "K-pair dequant differs from nvfp4.dequantize"


def _kpair_blob_bank_matches(ext, blob, weights, k, gated, n):
    """_bank_round_trip of a K-pair pair blob (_wgmma_kpair_pair_blob): two-word codes back to one-word, the r256 / r128
    records sliced back, then dump_wgmma_kpair_codes (both record planes)."""
    tab = torch.tensor(_one_word_tables(), dtype=torch.int64, device=blob.device)

    def entries(e):
        b = blob[e]
        RB, KC, c = _one_word_blob_codes(b, tab)
        return c, b[..., 16384:17920].contiguous(), b[..., 17920:].contiguous().view(RB, KC, 768)
    return _bank_round_trip(ext.dump_wgmma_kpair_codes, entries, weights[k], weights[k + "_sf"], _kpair_rows, gated, n,
                            planes=2)


# K-pair vs plain-order output (the fp32 sum order differs): relative L2 over the whole output
TRANSPOSED_CHECK_RTOL = 5e-3
TRANSPOSED_CHECK_ROW_RTOL = 2e-2  # ... and over the worst row (row L2 of the difference / row L2)
TRANSPOSED_CHECK_ROW_FLOOR = 0.1  # ... with each row norm floored at this x the mean row norm (near-zero rows)
# K-pair check shapes: one bs per K-pair route of the "persistent" GEMM. The range routes are checked at a bs no exact
# route takes; the exact-P route (route_fanout_kernel<256> + the exact-P wide kernel) exists only at bs 256, so that
# check runs at that one bs.
KPAIR_CHECK_TILED_BS = 200  # tiled runtime-P route (band 48-255, 104-row cut)
KPAIR_CHECK_UNTILED_BS = 300  # untiled route (bs past the tiled routes: band 48-255 and bs 256)


def _kpair_check_state(ext, weights, device, transposed, g13, g2):
    """State of one side of a K-pair prepare check: the given wgmma blobs on BANK_EXPERTS experts."""
    return {**_launch_state(ext, weights, device), "w13_wgmma_blob": g13, "w2_wgmma_blob": g2,
            "wgmma_scale6_fits": True, "transposed_bank_ok": transposed, "nbank": BANK_EXPERTS}


def _kpair_path_ids(M, v, device):
    """topk_ids of one _kpair_path_check route: experts 0-3 local, 100+ not. v 0: experts of 5, 20, 45 and 180-280 rows
    (bs 256 / 300); v 1: hot passes of 70 / 90 / 100 rows and 104 + 22 rows."""
    t = torch.arange(M, device=device)
    ids = (torch.arange(8, device=device, dtype=torch.int32) + 100).repeat(M, 1)
    if v:
        ids[:, 0] = torch.where(t < 70, 0, torch.where(t < 160, 1, torch.where(t < 230, 2, 3))).to(torch.int32)
        ids[:, 1] = torch.where(t < 30, 2, torch.where(t < 130, 3, 101)).to(torch.int32)
    else:
        ids[:, 0] = torch.where(t < 5, 0, torch.where(t < 25, 1, torch.where(t < 70, 2, 3))).to(torch.int32)
        ids[:, 1] = torch.where(t < 50, 3, 101).to(torch.int32)
    return ids


def _kpair_path_check(ext, weights, device):
    """K-pair vs a reference-GPU emulation of the PERMUTED order, bit for bit: 4 synthetic experts with per-k64-uniform
    scales (every 6-bit scale-fitting byte, both signs), so x[:, P] / W13[rows P][:, P] / W2[:, P] is exact in the
    untransposed layout and its kernels sum the same products in the same order. The shipped K-pair routes whose pass
    cut the plain-order kernels share: bs 256 (route_fanout_kernel<256> + the exact-P wide kernel; plain side:
    route_gather_kernel<1, 2048>) and KPAIR_CHECK_UNTILED_BS (untiled route_gather_kernel /
    expert_gemm_persistent_kernel); experts of 5 (N8 mma.sync), 20 (N24), 45 (k128) and 180-280 (3-5 passes) rows. The
    104-row cut runtime-P routes (bs 48-255) have no plain-order twin with that cut; _kpair_vs_plain_error runs them on
    the real bank. Returns whether both orders matched."""
    gen = torch.Generator(device=device).manual_seed(4071)
    E = 4
    syn = lambda R: (torch.randint(0, 256, (E, R, 2048), generator=gen, device=device, dtype=torch.uint8),
                     _fitting_scale_bytes(WGMMA_SCALE6_BASE, (E, R, 64), gen,
                                          device).repeat_interleave(4, -1).view(torch.float8_e4m3fn))
    w13, s13 = syn(8192)
    w2, s2 = syn(4096)
    pe = (torch.arange(64, device=device)[:, None] * 64 + _kpair_perm(device)).reshape(-1)  # element map (4096)
    pb = pe[0::2] // 2  # byte map (2048)
    rp = (torch.arange(128, device=device)[:, None] * 64 + _kpair_perm(device)).reshape(-1)  # w13 rows (8192)

    # the untransposed bank of the permuted problem, or None if its 6-bit scales or two-word code fail
    def bank_plain(w, sf, gated):
        c, s8 = (torch.stack(v) for v in zip(*(_repack_wgmma(w[e], sf[e], gated) for e in range(E))))
        s6 = _wgmma_scale6(s8)
        return None if s6 is None or _relayout_two_word_inplace(c) else _wgmma_pair_blob(c, s6)

    def bank_so(w, sf, gated):  # the transposed bank, or None if a scale record or the two-word code fails
        b = _repack_wgmma_kpair_bank(w, sf, gated, E)
        return None if b is None or _relayout_two_word_inplace(b[0]) else _wgmma_kpair_pair_blob(*b)

    banks = (bank_plain(w13[:, rp][:, :, pb], s13[:, rp], True), bank_plain(w2[:, :, pb], s2, False),
             bank_so(w13, s13, True), bank_so(w2, s2, False))
    if any(b is None for b in banks):
        return False
    sa = _kpair_check_state(ext, weights, device, False, *banks[:2])
    sb = _kpair_check_state(ext, weights, device, True, *banks[2:])
    # wide: the bs 256 exact-P route (expert_gemm_persistent_wide_kernel)
    for M, v, wide in ((256, 0, True), (KPAIR_CHECK_UNTILED_BS, 0, False), (256, 1, True)):
        ra, rb = route_for(M, E, 0, sa), route_for(M, E, 0, sb)
        if wide and not (ra.wide_kernel and rb.wide_kernel and rb.kpair and not ra.kpair):
            return False
        ids = _kpair_path_ids(M, v, device)
        x = torch.randn((M, 4096), generator=gen, device=device).to(torch.bfloat16)
        wts = torch.rand((M, 8), generator=gen, device=device)
        a = run_experts(x[:, pe].contiguous(), ids, wts, 0, E, ra, sa)
        b = run_experts(x, ids, wts, 0, E, rb, sb)
        if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            return False
    return True


def _kpair_output_error(a, b):
    """(relative L2 over the whole output, worst row's relative L2) of a against b (fp32 [rows, H]); a row's norm is
    floored at TRANSPOSED_CHECK_ROW_FLOOR x the mean row norm. A non-finite value gives NaN, which fails every bound."""
    d, rn = (a - b).norm(dim=-1), b.norm(dim=-1)
    return (float((a - b).norm() / b.norm()),
            float((d / torch.maximum(rn, TRANSPOSED_CHECK_ROW_FLOOR * rn.mean())).max()))


def _kpair_vs_plain_error(st_kpair, st_plain, device):
    """[(bs, rel L2, worst row)] of the K-pair routes against the plain-order kernels on the untransposed bank, same
    real weights and inputs, one bs per K-pair route: KPAIR_CHECK_TILED_BS (tiled), KPAIR_CHECK_UNTILED_BS (untiled),
    128 (route_fanout_kernel) and 256 (exact P); 8 distinct ids per token in [0, 64) (half the pairs local)."""
    gen = torch.Generator(device=device).manual_seed(4072)
    errs = []
    for M in (KPAIR_CHECK_TILED_BS, KPAIR_CHECK_UNTILED_BS, 128, 256):
        x = torch.randn((M, 4096), generator=gen, device=device).to(torch.bfloat16)
        ids = torch.rand((M, 64), generator=gen, device=device).argsort(-1)[:, :8].to(torch.int32).contiguous()
        wts = torch.rand((M, 8), generator=gen, device=device)
        wts = wts / wts.sum(-1, keepdim=True)
        a = run_experts(x, ids, wts, 0, BANK_EXPERTS, route_for(M, BANK_EXPERTS, 0, st_kpair), st_kpair).float()
        b = run_experts(x, ids, wts, 0, BANK_EXPERTS, route_for(M, BANK_EXPERTS, 0, st_plain), st_plain).float()
        errs.append((M, *_kpair_output_error(a, b)))
    return errs


def _kpair_bank(ext, weights, device, plain, n):
    """K-pair prepare: the K-pair transposed wg bank + records, self-checked (dump in value, permuted-order path
    bitwise, real bank against the plain-order kernels on `plain` = _plain_wgmma_bank's (g13 blob, g2 blob, 6-bit
    scales)). ((g13 blob, g2 blob), None), or (None, the failed check), which selects the untransposed bank and path."""
    gen = torch.Generator(device=device).manual_seed(4070)
    sw = torch.randint(0, 256, (128, 2048), generator=gen, device=device, dtype=torch.uint8)
    ss = _fitting_scale_bytes(WGMMA_SCALE6_BASE, (128, 256), gen, device).view(torch.float8_e4m3fn)
    if _check_dump_kpair(ext, sw, ss, True) or _check_dump_kpair(ext, sw, ss, False):
        return None, "dequant differs from nvfp4.dequantize (synthetic blocks)"
    b13 = _repack_wgmma_kpair_bank(weights["w13"], weights["w13_sf"], True, n)
    b2 = _repack_wgmma_kpair_bank(weights["w2"], weights["w2_sf"], False, n) if b13 is not None else None
    if b13 is None or b2 is None:
        return None, "a w13 / w2 scale lies outside the 6-bit record window"
    # whole-bank round trip, both scale records (dump planes 0 / 1)
    for b, k, gated in ((b13, "w13", True), (b2, "w2", False)):
        if not _bank_round_trip(ext.dump_wgmma_kpair_codes, lambda e: (b[0][e], b[1][e], b[2][e]), weights[k],
                                weights[k + "_sf"], _kpair_rows, gated, n, planes=2):
            return None, f"whole-bank round trip: the {k} bank differs from nvfp4.dequantize"
    if _relayout_two_word_inplace(b13[0]) or _relayout_two_word_inplace(b2[0]):
        return None, "two-word decode differs from decode_word()"
    g13, g2 = _wgmma_kpair_pair_blob(*b13), _wgmma_kpair_pair_blob(*b2)
    del b13, b2
    if not (_kpair_blob_bank_matches(ext, g13, weights, "w13", True, n)
            and _kpair_blob_bank_matches(ext, g2, weights, "w2", False, n)):
        return (None,
                "whole-bank round trip: the K-pair pair blob (two-word codes, scale records) differs from "
                "nvfp4.dequantize")
    if not _kpair_path_check(ext, weights, device):
        return None, "permuted-order path check differs from the untransposed kernels"
    st_plain = dict(_kpair_check_state(ext, weights, device, False, plain[0], plain[1]), wgmma_scale6_fits=plain[2])
    for M, rel, row in _kpair_vs_plain_error(_kpair_check_state(ext, weights, device, True, g13, g2), st_plain, device):
        if not (rel <= TRANSPOSED_CHECK_RTOL and row <= TRANSPOSED_CHECK_ROW_RTOL):
            return None, f"bs {M}: output differs from the plain-order kernels (rel L2 {rel:.2e}, worst row {row:.2e})"
    torch.cuda.synchronize()
    return (g13, g2), None


# ==================== Shared: build ====================
# The main module: the stage sources above, the shared device helpers and setup(), joined in definition order.

# shared device helpers: includes, shape / route-table constants, cp.async, cache policies, SiLU, scale decode, mma
CUDA_COMMON = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#include <cuda.h>
#include <cudaTypedefs.h>

// Host: every CUDA runtime / driver call is checked where it is made (what: the kernel or call), so a failed launch or
// attribute raises at its own call instead of at a later torch op.
static inline void check_cuda(cudaError_t e, const char* what) {
  TORCH_CHECK(e == cudaSuccess, what, ": ", cudaGetErrorString(e));
}
static inline void check_cu(CUresult r, const char* what) {
  TORCH_CHECK(r == CUDA_SUCCESS, what, ": CUresult ", (int)r);
}

// The constants shared with Python come from CUDA_SHARED_CONSTANTS, the first block of the source.
// expert_gemm_kernel BATCH32 instances (bs 32): route count, local experts and grid as compile-time constants
// (host-checked).
constexpr int BATCH32_LOCAL_EXPERTS = 32;
// expert_gemm_kernel CTA_PAIR_ORDER instances (bs 16): route count as a compile-time constant (host-checked)
constexpr int PAIR_ORDER_PAIRS = 128;
// Route table rt (int32, one per call, written by route_gather_kernel before its readers run): pass header
// (ROUTE_NUM_PASSES .. ROUTE_PASS_ROWS), pair list, the two GEMMs' work counters and the per-expert w13 completion
// counters (both zeroed by route_gather_kernel), the xg pointer (2 ints), the pair -> side row map.
constexpr int ROUTE_NUM_PASSES = 0, ROUTE_PASS_FIRST = 1, ROUTE_EXPERT_PASSES = 33, ROUTE_PASS_OFFSET = 65,
    ROUTE_PASS_ROWS = 193;
// the pair list starts at the even int after the 321 header ints, so the 8 B xg pointer below is 8 B aligned
static_assert(ROUTE_PAIR_LIST == ROUTE_PASS_ROWS + MAX_PASSES + 1, "route table: the pair list after the pass header");
constexpr int ROUTE_WORK_COUNTERS = ROUTE_PAIR_LIST + MAX_PAIRS, ROUTE_W13_DONE = ROUTE_WORK_COUNTERS + 2,
    ROUTE_XG_POINTER = ROUTE_W13_DONE + BANK_EXPERTS, ROUTE_SIDE_ROW_MAP = ROUTE_XG_POINTER + 2;
// the wide kernel's self-start records: ordinals 0 .. WIDE_FIRST_ORDS - 1 (its grid <= 2 x 132 CTAs), int4 each, then
// npass | hot passes << 8 (write_first_ordinals)
constexpr int WIDE_FIRST_ORDS = 5, ROUTE_FIRST_ORDS = ROUTE_SIDE_ROW_MAP + MAX_PAIRS + 2;
static_assert(ROUTE_FIRST_ORDS % 4 == 0, "self-start records: 16 B aligned");
// BIG_PAIRS instances (untiled K-pair route, P <= BIG_PAIRS): every field after the pair list sits ROUTE_BIG_SHIFT ints
// further up.
constexpr int ROUTE_BIG_SHIFT = BIG_PAIRS - MAX_PAIRS;
static_assert(ROUTE_XG_POINTER % 2 == 0 && ROUTE_BIG_SHIFT % 2 == 0, "route table: the xg pointer is 8 B aligned");

// ---- L2 evict_first on weight streams ----
// What: cache policy: weight copies carry L2 evict_first, which makes their lines the first candidates for replacement.
//   Activations keep the normal policy. On at bs <= 8, on expert_gemm_kernel's code copies (BATCH32 instances: scale
//   copies too) and on all expert_gemm_persistent_kernel / expert_gemm_persistent_wide_kernel weight copies.
// u32 shared address (ring offsets stay 32-bit; no cvta per copy).
template <bool EVICT_FIRST> __device__ __forceinline__ void cp_async16_u32(uint32_t d, const void* s, uint64_t pol) {
  if constexpr (EVICT_FIRST)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "l"(pol)
                 : "memory");
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
}
template <int B, bool EVICT_FIRST> __device__ __forceinline__ void cp_async_small_u32(
    uint32_t d, const void* s, uint64_t pol) {
  if constexpr (EVICT_FIRST)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], %2, %3;\n" ::"r"(d), "l"(s), "n"(B), "l"(pol)
                 : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(d), "l"(s), "n"(B) : "memory");
}
// opaque_u32: v through an empty asm, so the compiler keeps it as one register operand (no constant folding or
// splitting of a LOP3 / LEA operand into several instructions).
__device__ __forceinline__ uint32_t opaque_u32(uint32_t v) {
  asm volatile("" : "+r"(v));
  return v;
}
__device__ __forceinline__ void opaque_u32_pair(uint32_t& a, uint32_t& b) {  // both in one asm: one scheduling point
  asm volatile("" : "+r"(a), "+r"(b));
}
// ---- L1 evict_last on input rows ----
// What: cache policy: x and inter rows load with L1 evict_last, as a partner CTA on the SM may read the same rows.
__device__ __forceinline__ uint4 ld_global_evict_last_l1(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p) : "memory");
  return v;
}
// SiLU through one MUFU.TANH (silu_mul: the mma.sync GEMMs; the persistent w13 epilogues issue tanh_approx early and
// call silu_tanh_from). silu(g) = half_g (1 + tanh half_g), half_g = g / 2; MUFU.TANH
// saturates at +-1, so finite g never gives NaN.
// Precision: fp32 throughout; tanh.approx.f32 computes tanh(g / 2), one fma forms half_g (1 + tanh half_g).
__device__ __forceinline__ float tanh_approx(float half_g) {
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(half_g));
  return th;
}
__device__ __forceinline__ float silu_tanh_from(float half_g, float th) { return fmaf(half_g, th, half_g); }
// silu(g) * up = hu (1 + tanh half_g), hu = half_g up (issued beside the MUFU)
__device__ __forceinline__ float silu_mul(float half_g, float up) {
  const float hu = half_g * up;
  return fmaf(hu, tanh_approx(half_g), hu);
}
__device__ __forceinline__ uint4 ld_shared_v4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)
               : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t a) {  // K-pair
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_shared_u16(uint32_t a) {  // K-pair
  uint32_t v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_shared_u8(uint32_t a) {  // K-pair
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
// K-pair: k64 block kb's bf16x2 scale pair (s_g, s_g8) * 2^119 from the thread's record (scale6_pair_wgmma's form:
// 6-bit fields at bits 4-9 / 20-25, OR scale6_bias). k256: w = u32 record, y = byte_perm(u16 record, w, 0x6140) =
// [h0, w0, h1, w2] (kb 0-3) k128: w = byte_perm(u16 a, u8 b, 0x2410) = [a0, a1, b0, 0], y = a (kb 0-1; a bits 12-15 =
// g8 of kb 1, bits 2-5).
template <bool BIG>
__device__ __forceinline__ uint32_t kpair_scale_pair(int kb, uint32_t w, uint32_t y, uint32_t scale6_bias) {
  constexpr uint32_t M = 0x03F003F0u;
  if constexpr (BIG) {
    if (kb == 0) return (w & M) | scale6_bias;
    if (kb == 1) return ((w >> 6) & M) | scale6_bias;
    if (kb == 2) return ((y << 4) & M) | scale6_bias;
    return ((y >> 2) & M) | scale6_bias;
  } else {
    if (kb == 0) return ((w << 4) & M) | scale6_bias;
    return ((w >> 2) & M) | scale6_bias | ((y << 10) & 0x03C00000u);
  }
}
// paired-slot epilogue (on pinned red base): ld.shared.v2.f32
__device__ __forceinline__ float2 ld_shared_f32x2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ float ld_shared_f32(uint32_t a) {  // pinned red base
  float v;
  asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// ---- Scale and code decode in a few bit operations ----
// What: scales are stored as E5M3 so that a shift and an add give bf16x2 scale * 2^119; repacked codes are a GF(2)
//   scramble of the E2M1 nibbles, which decode_word() turns into four bf16x2 registers with bit operations. The product
//   with the scale is exact in bf16.
// Two E5M3 bytes (row g low, row g+8 high) -> bf16x2 (s, s) pairs of scale * 2^119 (exact, positive scales).
// ==== scale decode and dequant: scale_pair_e5m3<ODD>, broadcast_halves, decode_word ====
// Scale decode. sw = E5M3 bytes [g(u), g+8(u), g(u+1), g+8(u+1)] (see _repack_mma); ODD picks block u+1.
// e5m3_pair: bytes 2 odd, 2 odd + 1 of sw -> bf16x2(|s_g|*2^119, |s_g8|*2^119) = (b << 4) + (236 << 7) per half, exact.
__device__ __forceinline__ uint32_t e5m3_pair(uint32_t sw, int odd) {
  return __byte_perm(sw, 0, odd ? 0x4342 : 0x4140) * 16u + 0x76007600u;
}
// bf16x2 (s_g, s_g8) -> (s_g, s_g) and (s_g8, s_g8); ptxas folds this into the HMUL2 operand swizzle.
__device__ __forceinline__ void broadcast_halves(uint32_t ss, uint32_t& sg, uint32_t& sg8) {
  asm("{.reg .b16 l, h; mov.b32 {l, h}, %2; mov.b32 %0, {l, l}; mov.b32 %1, {h, h};}" : "=r"(sg), "=r"(sg8) : "r"(ss));
}
// scale_pair_e5m3: sg / sg8 = lo / hi broadcast of e5m3_pair; ptxas folds them into the HMUL2 operand swizzle .H0_H0 /
// .H1_H1 (no PRMT).
template <int ODD> __device__ __forceinline__ void scale_pair_e5m3(uint32_t sw, uint32_t& sg, uint32_t& sg8) {
  broadcast_halves(e5m3_pair(sw, ODD), sg, sg8);
}
// Dequant: one repacked word (8 codes, GF(2)-scrambled by _repack_mma) -> the 4 mma A registers,
// each a bf16x2 of e2m1 * |scale| * 2^-7. P = E2M1 field of a bf16x2 (sign 15, exp 8:7, mant 6; +16).
__device__ __forceinline__ void decode_word(uint32_t w, uint32_t sg, uint32_t sg8, uint32_t a[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  a[0] = mul_bf16x2(w & P, sg);
  a[1] = mul_bf16x2((w << 6) & P, sg8);
  a[2] = mul_bf16x2(__funnelshift_l(w, w, 10) & P, sg);
  a[3] = mul_bf16x2(((w << 4) ^ (w >> 4)) & P, sg8);
}
// ---- Two-word code ----
// What: the codes of two k16 steps are re-encoded so they decode together in fewer bit operations than two
//   decode_word() calls.
// one two-word code word pair (prepare: _relayout_two_word_inplace) -> a[4] = decode_word(word 0), b[4] =
// decode_word(word 1) of the one-word pair (7 moves + 8 LOP3 per pair), same HMUL2 operands.
// the two halves (a = lo, b = hi); the 104-row cut calls them per k16, so the k16 A double buffer decodes one half at a
// time.
__device__ __forceinline__ void decode_word_pair_lo(uint32_t w0, uint32_t w1, uint32_t sa, uint32_t sa8,
                                                    uint32_t a[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  a[0] = mul_bf16x2(w0 & P, sa);
  a[1] = mul_bf16x2(w1 & P, sa8);
  a[2] = mul_bf16x2((w0 << 4) & P, sa);
  a[3] = mul_bf16x2(__funnelshift_l(w0, w0, 10) & P, sa8);
}
// hi half on r = rotl(w0, 14), which decode_word_pair computes before the lo half.
__device__ __forceinline__ void decode_word_pair_hi_r(uint32_t w0, uint32_t w1, uint32_t r, uint32_t sb, uint32_t sb8,
                                                      uint32_t b[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  b[0] = mul_bf16x2((w1 << 6) & P, sb);
  b[1] = mul_bf16x2(__funnelshift_l(w1, w1, 12) & P, sb8);
  b[2] = mul_bf16x2(((w1 << 2) ^ r) & P, sb);
  b[3] = mul_bf16x2((__byte_perm(w0, w1, 0x2705) ^ r) & P, sb8);
}
__device__ __forceinline__ void decode_word_pair(uint32_t w0, uint32_t w1, uint32_t sa, uint32_t sa8, uint32_t sb,
                                     uint32_t sb8, uint32_t a[4], uint32_t b[4]) {
  const uint32_t r = __funnelshift_l(w0, w0, 14);
  decode_word_pair_lo(w0, w1, sa, sa8, a);
  decode_word_pair_hi_r(w0, w1, r, sb, sb8, b);
}
// ---- 6-bit block scales ----
// What: scale fields stored in 6 bits at a fixed base, in a stored layout that needs one load per item -> bf16x2 (s_g,
//   s_g8) * 2^119, identical to scale_pair_e5m3<>() on the 8-bit layout (exact against nvfp4.dequantize).
__device__ __forceinline__ uint32_t scale6_pair(int u, uint32_t w0, uint32_t w1, uint32_t w2) {
  constexpr uint32_t M = 0x03F003F0u;
  uint32_t v;
  if (u < 6) {
    const uint32_t w = u < 2 ? w0 : u < 4 ? w1 : w2;
    v = (u & 1) ? ((w >> 6) & M) : (w & M);
  } else if (u == 6) {
    v = ((w0 << 4) & 0x00F000F0u) | ((w2 << 8) & 0x03000300u);
  } else {
    v = ((w1 << 4) & 0x00F000F0u) | ((w2 << 6) & 0x03000300u);
  }
  return v + 0x7C807C80u;
}
// 5-bit scale bank (expert_gemm_small_kernel): b0..b3 = the lane's 16 bytes in the 8-bit layout's order, as E5M3 - 120
// (bias 0x7D807D80) or as E5M3 (flagged tile-warp, bias 0x76007600); -> bf16x2 (s_g, s_g8) * 2^119 as e5m3_pair.
__device__ __forceinline__ uint32_t scale5_pair(int u, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                                uint32_t bias) {
  const uint32_t w = (u >> 1) == 0 ? b0 : (u >> 1) == 1 ? b1 : (u >> 1) == 2 ? b2 : b3;
  return __byte_perm(w, 0, (u & 1) ? 0x4342 : 0x4140) * 16u + bias;
}
// ==== end scale decode and dequant ====
__device__ __forceinline__ void mma_m16n8k16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pick(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// ---- 4-bit scale window with an escape list ----
// What: the SCALE4 expert_gemm_kernel instances read 4-bit scale fields plus a 16-entry escape list per tile-warp; a
//   tile-warp that overflows it reads its 6-bit copy.
// 6-bit scale fields (w0, w1, w2 of a lane) -> its 16 E5M3 bytes in the 8-bit layout's order (flagged tile-warps only).
__device__ __forceinline__ uint32_t scale4_field(int u, int r, uint32_t w0, uint32_t w1, uint32_t w2) {
  uint32_t v;
  if (u < 6) { const uint32_t w = u < 2 ? w0 : u < 4 ? w1 : w2; v = (w >> (((u & 1) ? 10 : 4) + (r ? 16 : 0))) & 63u; }
  else if (u == 6) v = r ? (((w0 >> 16) & 15u) | (((w2 >> 16) & 3u) << 4)) : ((w0 & 15u) | ((w2 & 3u) << 4));
  else v = r ? (((w1 >> 16) & 15u) | (((w2 >> 18) & 3u) << 4)) : ((w1 & 15u) | (((w2 >> 2) & 3u) << 4));
  return v + 104u;
}
__device__ __forceinline__ uint32_t scale4_word(int k, uint32_t w0, uint32_t w1, uint32_t w2) {
  return scale4_field(2 * k, 0, w0, w1, w2) | (scale4_field(2 * k, 1, w0, w1, w2) << 8)
      | (scale4_field(2 * k + 1, 0, w0, w1, w2) << 16) |
         (scale4_field(2 * k + 1, 1, w0, w1, w2) << 24);
}

// ---- expert_gemm_kernel output store ----
// Plain bf16 store.
__device__ __forceinline__ void st_bf16(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
// B operand of one token row: this warp's 512-element K slice (lane t: 16-element groups) into xv by L1 evict_last
// loads.
__device__ __forceinline__ void load_x_slice(uint4 (&xv)[16], const __nv_bfloat16* row, int warp, int t) {
  const uint4* xp = reinterpret_cast<const uint4*>(row + warp * 512 + 16 * t);
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    xv[2 * u] = ld_global_evict_last_l1(xp + u * 8); xv[2 * u + 1] = ld_global_evict_last_l1(xp + u * 8 + 1);
  }
}
// A padding column of the MMA: zeros.
__device__ __forceinline__ void zero_x_slice(uint4 (&xv)[16]) {
#pragma unroll
  for (int u = 0; u < 16; ++u) xv[u] = make_uint4(0, 0, 0, 0);
}
// One code word quad of k64 block u: per word j decode_word to A registers and mma.sync against B columns xv[2 u + j /
// 2] (even j -> acc, odd j -> acc2).
__device__ __forceinline__ void mma_code_words(uint4 cw, uint32_t sg, uint32_t sg8, const uint4 (&xv)[16], int u,
                                               float (&acc)[4], float (&acc2)[4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    decode_word(pick(cw, j), sg, sg8, a);
    const uint4& xw = xv[2 * u + (j >> 1)];
    mma_m16n8k16((j & 1) ? acc2 : acc, a, (j & 1) ? xw.z : xw.x, (j & 1) ? xw.w : xw.y);
  }
}
// mma.sync epilogue of one (row, column pair): GATED w13 -> silu(gate) * up (silu_mul) at column tile * 8 + g2;
// w2 -> the two columns tile * 16 + g2 and + 8. sc: the expert's global scale times 2^7.
template <bool GATED>
__device__ __forceinline__ void store_gemm_pair(__nv_bfloat16* out, int p, int tile, int g2, float s0, float s1,
                                                float sc) {
  if (GATED) {
    st_bf16(&out[(size_t)p * HIDDEN_DIM + tile * 8 + g2], silu_mul(0.5f * (s0 * sc), s1 * sc));
  } else {
    st_bf16(&out[(size_t)p * HIDDEN_DIM + tile * 16 + g2], s0 * sc);
    st_bf16(&out[(size_t)p * HIDDEN_DIM + tile * 16 + g2 + 8], s1 * sc);
  }
}

"""


# setup(): every launched instance's shared memory limit, the persistent grid cap
CUDA_SETUP = r"""// ---- setup(): called once from prepare, before any launch ----
// Sets the dynamic shared memory limit of every instance the entries launch, the persistent grid cap (co-resident CTAs
// on this device) and the tensor-map encoder, so no launcher keeps first-call state.
void setup() {
  configure_expert_gemm<true, 256, false>();
  configure_expert_gemm<false, 256, false>();
  configure_expert_gemm<true, 512, false>();
  configure_expert_gemm<false, 512, false>();
  configure_expert_gemm<true, 256, true>();
  configure_expert_gemm<false, 256, true>();
  configure_expert_gemm<true, 512, true>();
  configure_expert_gemm<false, 512, true>();
  configure_expert_gemm<false, 256, true, false, true>();
  configure_expert_gemm<false, 512, true, false, true>();
  configure_expert_gemm<true, 256, true, false, true>();
  configure_expert_gemm<true, 512, true, false, true>();
  configure_expert_gemm<true, 256, true, false, false, true>();
  configure_expert_gemm<false, 256, true, false, false, true>();
  configure_expert_gemm<true, 256, true, true, true>();
  configure_expert_gemm<false, 256, true, true, true>();
  configure_expert_gemm<true, 256, true, true, true, false, true>();
  configure_expert_gemm<false, 256, true, true, true, false, true>();
  configure_expert_gemm<true, 256, true, true>();
  configure_expert_gemm<false, 256, true, true>();
  configure_small_gemm<0, true, true>();
  configure_small_gemm<0, true, false>();
  configure_small_gemm<0, false, true>();
  configure_small_gemm<0, false, false>();
  configure_small_gemm<1, true, true>();
  configure_small_gemm<1, true, false>();
  configure_small_gemm<1, false, true>();
  configure_small_gemm<1, false, false>();
  configure_persistent_kernels();
}
"""


# The constants the CUDA sources share with this file (layout sizes, POST_NORM_EPS), defined once (above) and emitted
# as plain constexpr definitions: the first block of CUDA_SOURCE_MAIN.
CUDA_SHARED_CONSTANTS = "".join(f"constexpr int {name} = {value};\n" for name, value in (
    ("HIDDEN_DIM", D_HIDDEN), ("K64_BLOCKS_PER_ROW", K64_BLOCKS_PER_ROW), ("BANK_EXPERTS", BANK_EXPERTS),
    ("BATCH32_PAIRS", BATCH32_PAIRS), ("BATCH32_GRID", BATCH32_GRID), ("MAX_PAIRS", MAX_PAIRS),
    ("BIG_PAIRS", BIG_PAIRS), ("MAX_PASSES", ROUTE_MAX_PASSES), ("ROUTE_PAIR_LIST", ROUTE_HEADER_INTS))
) + f"constexpr float POST_NORM_EPS = {POST_NORM_EPS!r}f;\n"

# CUDA_SOURCE_MAIN: the per-stage strings; the join order (not the file order) is the compiled order, definitions
# before uses.
# Main module (build_main_module()): the bs < 48 kernels (decoders, expert_gemm_kernel, the combines), the wg path
# (route_gather_kernel, expert_gemm_persistent_kernel, expert_gemm_persistent_wide_kernel) and expert_gemm_small_kernel,
# with their C++ entries. The paired-slot epilogue (red slots stored adjacently so the reader takes (cc, cc + 2) in one
# LDS.64; the sum is seeded with its first partial) runs on both FIXED_SHAPE expert_gemm_small_kernel forms (P = 8 and P
# = 64) and on expert_gemm_kernel's ballot-routing 4-bit scale and BATCH32 instances. The eight wgmma_m64n16x /
# wgmma_m64n specialisations are written out: PTX operand lists cannot be templated on N.
CUDA_SOURCE_MAIN = "".join((CUDA_SHARED_CONSTANTS, CUDA_COMMON, CUDA_GEMM, CUDA_GEMM_HOST, CUDA_COMBINE, CUDA_DUMP_MMA,
                            CUDA_ROUTE, CUDA_PERSISTENT, CUDA_DUMP_WGMMA_KERNEL, CUDA_ROUTE_HOST, CUDA_PERSISTENT_HOST,
                            CUDA_DUMP_WGMMA_ENTRIES, CUDA_GEMM_SMALL, CUDA_SETUP))

CPP_SOURCE_MAIN = r"""
void expert_gemm(torch::Tensor src, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor codes,
        torch::Tensor scales, torch::Tensor gs, torch::Tensor out, int64_t gated, int64_t grid, bool scale6,
        torch::Tensor scale4_bank, bool scale4, bool batch32, int64_t max_routes);
void dump_mma_codes(torch::Tensor codes, torch::Tensor scales, torch::Tensor out);
void dump_mma_codes_scale6(torch::Tensor codes, torch::Tensor scales, torch::Tensor out);
void combine_split(torch::Tensor y, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor wts,
             torch::Tensor nw, torch::Tensor out, torch::Tensor route_table, torch::Tensor kq_partials, bool split,
             int64_t split_passes);
void combine_token(torch::Tensor y, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor wts,
             torch::Tensor nw, torch::Tensor out);
void combine_cluster(torch::Tensor y, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor wts,
              torch::Tensor nw, torch::Tensor out, bool fixed_bs1, bool split_init_barrier);

void route_gather(torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor route_table, torch::Tensor x,
                  torch::Tensor x_gathered, int64_t grid, bool tiled, bool exact_pairs, bool kpair, bool wide_rows,
                  bool fanout, bool big_pairs);
void expert_gemm_persistent(torch::Tensor x_gathered, torch::Tensor inter, torch::Tensor y, torch::Tensor route_table,
         int64_t lo, torch::Tensor c13, torch::Tensor g13, torch::Tensor c2, torch::Tensor g2, int64_t grid, bool tiled,
         bool wgmma_scale6, bool kpair, bool wide_kernel, bool exact_pairs, bool big_pairs, torch::Tensor ids,
         torch::Tensor kq_partials, int64_t split_passes);
void dump_wgmma_codes(torch::Tensor codes, torch::Tensor scales, torch::Tensor out);
void dump_wgmma_kpair_codes(torch::Tensor codes, torch::Tensor r256, torch::Tensor r128, torch::Tensor out,
                            torch::Tensor out2);
void expert_gemm_small(torch::Tensor x, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor c13,
                       torch::Tensor s13, torch::Tensor gs13, torch::Tensor inter, torch::Tensor c2, torch::Tensor s2,
                       torch::Tensor gs2, torch::Tensor y, int64_t grid, bool pairs64, bool fixed_shape,
                       int64_t w2_prefetch_items, torch::Tensor s13_6, torch::Tensor s2_6);
void expert_gemm_ballot(torch::Tensor src, torch::Tensor ids, int64_t lo, int64_t nloc, torch::Tensor codes,
                        torch::Tensor scales, torch::Tensor gs, torch::Tensor out, int64_t gated, int64_t grid,
                        torch::Tensor scale4_bank, bool scale4, bool cta_pair_order);
void setup();
"""


def build_main_module():
    """Compiles CUDA_SOURCE_MAIN with load_inline; the module name is a hash of the sources and flags, so a changed
    source or flag set builds a new extension."""
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
    name = "moe_main_" + hashlib.sha1((CPP_SOURCE_MAIN + CUDA_SOURCE_MAIN + repr(flags)).encode()).hexdigest()[:12]
    return load_inline(name, cpp_sources=CPP_SOURCE_MAIN, cuda_sources=CUDA_SOURCE_MAIN,
                       functions=["expert_gemm", "dump_mma_codes", "dump_mma_codes_scale6", "combine_split",
                                  "combine_token", "combine_cluster", "route_gather", "dump_wgmma_codes",
                                  "expert_gemm_persistent", "dump_wgmma_kpair_codes", "expert_gemm_small",
                                  "expert_gemm_ballot", "setup"],
                       extra_cuda_cflags=flags, verbose=False)
