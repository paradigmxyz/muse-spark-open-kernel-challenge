# okc: problem=muse_prefill_layer
# ===== module common.py =====

import threading

import torch
import torch.nn.functional as F
from torch import nn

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


# ------------------------------------------------------------------------------------------------ SGLang's layer
# OKC baseline.py (SGLang's MuseSpark1xDecoderLayer.forward): its constants and module builders, unchanged.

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


def _router_logits(ffn_input, router_input, data, state):
    """FP32 router logits [T, 256]: FP32 F.linear up to 8 tokens; above, the BF16 hi/lo pair with FP32 accumulation,
    as two GEMMs + add on sliding layers (as SGLang) and as one [8192, 512] GEMM + add on full layers."""
    if ffn_input.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(router_input, state["router"])
    if data["config"]["window"]:
        logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
        logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
        return logits
    both = torch.mm(ffn_input, state["router_cat_t"], out_dtype=torch.float32)
    return both[:, :N_EXPERTS] + both[:, N_EXPERTS:]


# T >= 8192: gl_route16's per-expert counters, one 128-B line apart (ints).
_GL_CNT_STRIDE = 32


def build_start(box, target, name):
    """Start a family's load_inline build (target) on a daemon thread, once. box: the family's
    {"ext", "err", "thread", "s"} dict. prepare() starts every family's build first thing, so they overlap the rest of
    prepare (the single-file seed started them at import)."""
    if box["thread"] is None:
        th = threading.Thread(target=target, name=name, daemon=True)
        box["thread"] = th
        th.start()


def common_prepare(weights):
    """prepare(), first part: SGLang's modules (OKC baseline.prepare without the Marlin bank, plus the [hi | lo]
    router operand), the RoPE table and the side stream. Every family's prepare adds its own keys to this state."""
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
        "router_lo_t": lo.t().contiguous(),
        # hi and lo in one [8192, 512] operand: one GEMM instead of two
        "router_cat_t": torch.cat([hi, lo], 0).t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    return state

# ===== module k_attn.py =====

import time

import torch
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache

from sglang.kernels.ops.kvcache.kvcache import store_cache

pass


# ------------------------------------------------------------------------------------------------ attention
# The attention stage (qkv -> o, bf16 [T, 1024], plus the step's K/V rows written into the FP8 cache):
#   - _attn_front (Triton): QK-norm (+RoPE) + E4M3 q + the step's K/V rows into the FP8 cache (rows
#     bit-identical to SGLang's FusedQKNorm + casts + store_cache).
#   - every layer with 1-token pages: pfc (CUDA, load_inline, built in a thread started at import), an
#     FA3-class FP8 forward for head_dim 64 -- QK^T and P V on FP8 wgmma into FP32 accumulators, P rounded to E4M3 as
#     FA3's FP8 path, FA3's scaling (per tile the running row max, rounded to F16, maps to P = 2^8; P stays below
#     E4M3's 448 while the log2-scaled scores are below 2048 in magnitude), the row sums l as FP32 CUDA-core sums of
#     the FP32 P before its E4M3 rounding (FA3's form), the three consumer warpgroups' exponentials taking turns
#     (named-barrier ring); the output RMSNorm x
#     sigmoid(gate) in its epilogue, or in a merge kernel when a (q block, KV head) unit is split over CTAs. Its
#     persistent form pfp (<= 132 CTAs walking the work items) runs the sliding layers with many units (16K sliding).
#   - key splits (shape-only): equal pieces where the units alone do not fill the SMs (_fa8_nsplit); on full layers
#     big pieces plus one small tail piece for the first K units, the grid split-major so the tails fill the SMs the
#     last big wave leaves idle (_asp_split, an in-order dispatch model); on pfp, the units of its last round as two
#     key halves (_asp_pfp_tail). The merges (pfc_combine2 / 2k / 3 / pfc_combine) read FP32 partials.
#   - tile order: on full layers with >= 32K keys of capacity and >= 2 waves of units each CTA walks its key tiles last
#     to first (FA3's order; it keeps the long rows' error at FA3's level); on sliding layers each tile's P V wgmmas
#     are issued at the end of its exponential turn.
#   - 64-token pages: SGLang's FA3 + norm-gate on the front's E4M3 q.
#   - PDL: the front triggers its dependents only when pfc / pfp follows (it executes griddepcontrol.wait in every
#     thread before reading the front's outputs); pfc / pfp trigger only their own merge kernel, which reads the gate
#     (final before the front started) before its griddepcontrol.wait and the partials after it.
# Fallback: _attn_stage (SGLang's FA3 path) for other head counts or cache scales != 1.


# SGLang's attention stage (route attn_sglang: other head counts or a KV scale != 1).
def _attn_stage(data, state, qkv):
    """MuseSpark1xAttention.forward after the qkv projection -> o, bf16 [T, 1024] (RMSNorm x sigmoid(gate))."""
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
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
    extra = {}
    if scaled:
        extra = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                     v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    if not window:
        # two KV splits on full layers whose cache capacity is >= 2x the block (paired FA3-only A/B,
        # cold L2: turn4-full 2130 -> 2077 us, first-turn full ctx32k 5451 -> 5338, ctx64k 9793 -> 9576; same output)
        extra["num_splits"] = 2 if data["page_table"].shape[1] * cfg["page_size"] >= 2 * length else 0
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
        **extra,
    )
    if isinstance(out, tuple):
        out = out[0]
    return state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)


@triton.jit
def _attn_front_kernel(QKV, POS, COS_SIN, LOC, KC, VC, Q8, T, eps, QS,
                        HAS_ROPE: tl.constexpr, BT: tl.constexpr, PDL: tl.constexpr = False):
    """Per token: RMSNorm of q (16 heads) and k (2 heads) rounded to BF16, on sliding layers the interleaved RoPE of
    the BF16 row rounded to BF16 again (as SGLang's _qk_rms_norm_fwd_kernel), then E4M3 (RNE) of q -> Q8 and of k
    and the raw v -> the cache rows at LOC."""
    pid = tl.program_id(0)
    toks = pid * BT + tl.arange(0, BT)
    if PDL:   # [pdl] let the attention grid be scheduled while this grid's last CTAs run (no data is implied)
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents;\nmov.b32 $0, $1;", "=r,r", [toks],
                                  dtype=tl.int32, is_pure=False, pack=1)
    tmask = toks < T
    toks64 = toks.to(tl.int64)
    d = tl.arange(0, 64)
    m3 = tmask[:, None, None]
    hq = tl.arange(0, 16)
    q = tl.load(QKV + toks64[:, None, None] * 2304 + hq[None, :, None] * 64 + d[None, None, :], mask=m3,
                other=0.0).to(tl.float32)
    qr = tl.rsqrt(tl.sum(q * q, axis=2) / 64 + eps)
    q = (q * qr[:, :, None]).to(tl.bfloat16).to(tl.float32)
    hk = tl.arange(0, 2)
    k = tl.load(QKV + toks64[:, None, None] * 2304 + 1024 + hk[None, :, None] * 64 + d[None, None, :], mask=m3,
                other=0.0).to(tl.float32)
    kr = tl.rsqrt(tl.sum(k * k, axis=2) / 64 + eps)
    k = (k * kr[:, :, None]).to(tl.bfloat16).to(tl.float32)
    if HAS_ROPE:
        pos = tl.load(POS + toks, mask=tmask, other=0).to(tl.int64)
        i32 = tl.arange(0, 32)
        cs = pos[:, None, None] * 64 + i32[None, None, :]
        cos = tl.load(COS_SIN + cs, mask=m3, other=1.0)
        sin = tl.load(COS_SIN + cs + 32, mask=m3, other=0.0)
        qe, qo = tl.split(tl.reshape(q, [BT, 16, 32, 2]))
        q = tl.reshape(tl.join(qe * cos - qo * sin, qe * sin + qo * cos), [BT, 16, 64])
        q = q.to(tl.bfloat16).to(tl.float32)
        ke, ko = tl.split(tl.reshape(k, [BT, 2, 32, 2]))
        k = tl.reshape(tl.join(ke * cos - ko * sin, ke * sin + ko * cos), [BT, 2, 64])
        k = k.to(tl.bfloat16).to(tl.float32)
    tl.store(Q8 + toks64[:, None, None] * 1024 + hq[None, :, None] * 64 + d[None, None, :], (q * QS).to(tl.float8e4nv),
             mask=m3)
    loc = tl.load(LOC + toks, mask=tmask, other=0).to(tl.int64)
    coff = loc[:, None, None] * 128 + hk[None, :, None] * 64 + d[None, None, :]
    tl.store(KC + coff, k.to(tl.float8e4nv), mask=m3)
    v = tl.load(QKV + toks64[:, None, None] * 2304 + 1152 + hk[None, :, None] * 64 + d[None, None, :], mask=m3,
                other=0.0).to(tl.float32)
    tl.store(VC + coff, v.to(tl.float8e4nv), mask=m3)


def _attn_front(data, state, qkv, pdl=False, qs=1.0):
    """q8 [T, 16, 64] E4M3 and the step's K/V rows in the FP8 cache; one launch. pdl: trigger the dependent
    launch at entry (only when the next launch is our pfc kernel, which waits with griddepcontrol.wait)."""
    cfg = data["config"]
    T = cfg["tokens"]
    q8 = torch.empty((T, 16, 64), dtype=FP8, device=qkv.device)
    bt = 4 if T < 4096 else 8
    _attn_front_kernel[(triton.cdiv(T, bt),)](
        qkv, data["positions"], state["cos_sin"], data["cache_loc"], data["k_cache"], data["v_cache"], q8, T,
        RMS_EPS, float(qs), HAS_ROPE=bool(cfg["rope_theta"]), BT=bt, PDL=bool(pdl), num_warps=4)
    return q8


def _attn_ok(data):
    """The shapes the attention kernels below cover (config only): Muse's heads, unit cache scales."""
    cfg = data["config"]
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and cfg["kv_scale"] == 1.0 and data["k_cache"].dtype == FP8 and cfg["page_size"] >= 1)


def _attn_fa3(data, state, qkv, q8):
    """FA3 over the cache on the E4M3 queries q8, as _attn_stage calls it, then the output RMSNorm x sigmoid(gate)."""
    cfg = data["config"]
    length, tokens = cfg["q_len"], cfg["tokens"]
    window = cfg["window"]
    extra = {}
    if not window:
        extra["num_splits"] = 2 if data["page_table"].shape[1] * cfg["page_size"] >= 2 * length else 0
    out = flash_attn_with_kvcache(
        q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"], **extra)
    if isinstance(out, tuple):
        out = out[0]
    return state["o_norm_gate"](out.reshape(tokens, 1024).to(torch.bfloat16), qkv[:, 1280:])



_FA8_PFC_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>

// pfc: an FA3-class FP8 forward for head_dim 64 over the paged FP8 cache.
// One CTA = 24 queries x the 8 query heads of one KV head (3 consumer warpgroups of 64 rows) x a
// range of 128-key tiles; warpgroup 0 is the producer (cp.async gather of the K / V rows through the page table, V^T
// in E4M3 by ldmatrix.trans + prmt in the P V A-fragment key order, ring of ST stages).
// Softmax as FA3's FP8 path: per tile the exact row maxima first (the running max m over the tiles so far, the current
// one included; the quad reduction of both rows on f16x2, so m is the row max rounded to F16: within 2^-6 log2 units
// while |s c| < 64), then P = 2^(s c - m + 8) (the row max maps to P = 2^8 as FA3's Max_offset 8; P <= 2^8.02 while
// |s c| < 64, below E4M3's 448 while |s c| < 2048), P rounded to E4M3 (cvt.rn.satfinite) for the FP8 P V wgmma
// (m64n72k32, FP32 accumulators; V^T rows 64..71 = E4M3 1.0 fill the shape's 8 extra columns, which are not read).
// The row sums l are FP32 sums on the CUDA cores of the FP32 P before its E4M3 rounding, the P FA3 sums (here per
// thread and tile four independent add chains per row, added to a running FP32 sum); O and l rescaled when a running
// max moves; the epilogue sums l over the row's four threads.
// The three consumer warpgroups take turns to START their exponentials + E4M3 packing (bar.sync on the own named
// barrier, bar.arrive on the next one's; the bias is re-read from smem after the bar.sync so the compiler keeps the ex2s
// behind it): this staggers the warpgroups' row-max / tensor phases under each other's exponentials (-7..-8% vs the
// same kernel without the ring). The epilogue's gate words are fetched into smem by cp.async at entry.
// The producer gathers a tile whose 128 keys are all valid (1-token pages) by a lean path: per lane one 64-bit
// multiply-add per cache row and a plain 16-B cp.async (the general path zero-fills keys beyond kv_len); mbarrier
// waits are try_wait without a suspend-time hint; pfc's per-tile mask test compares the tile index with two
// precomputed thresholds.
// pfp (below) is the persistent form (<= one CTA per SM walking the work items), used for sliding layers with many
// (q block, KV head) units.

namespace pfc {

constexpr int TN = 128;        // keys per tile
#ifndef PFC_NCW
#define PFC_NCW 3
#endif
constexpr int NCW = PFC_NCW;   // consumer warpgroups (64 rows = 8 queries x 8 heads each)
constexpr int QB = 8 * NCW;    // queries per CTA
#if PFC_NCW == 4   // 4 consumer WGs at 128-key steps (LL's 32-register f16 S), one-thread bulk-copy producer
#define PFC_PREGS 24
#define PFC_CREGS 112   // 4 x 128 x 112 + 128 x 24 = 60416 <= 640 x 96 (the launch allocation): setmaxnreg.inc must fit the pool
#else
#define PFC_PREGS 56
#define PFC_CREGS 152
#endif
#ifndef PFC_ST
#define PFC_ST 6
#endif
#define PFC_D 3
constexpr int ST = PFC_ST;
constexpr int NTHR = 128 * (NCW + 1);
constexpr int OFF_Q = 0;                          // [192 rows][64 B] E4M3, SW64 (WG w: rows 64w..64w+63)
constexpr int OFF_K = ((NCW * 4096 + 1023) / 1024) * 1024;   // ST x [128 keys][64 B] E4M3, SW64
constexpr int OFF_V8 = OFF_K + ST * 8192;         // ST x [128 keys][64 B] E4M3 staging (SW64 pattern)
constexpr int VT_ST = 9216;                       // V^T stage: 64 dim rows + 8 rows of ones
constexpr int ON = 72;                            // P V accumulator columns (64 dims + 8 ones, not read)
constexpr int NO = ON / 2;                        // accumulator registers per thread
#if defined(PFC_RL) && PFC_RL
constexpr int OFF_VT = OFF_V8;                    // PFC_RL: no V staging (the V^T images come laid out)
#else
constexpr int OFF_VT = OFF_V8 + ST * 8192;
#endif        // ST x [64 (+8) rows][128 keys] E4M3 V^T, SW128 (K-major B of P V);
                                                  // keys permuted in each 32-key group to match P's A fragment
constexpr int OFF_BAR = OFF_VT + ST * VT_ST;      // full[ST], empty[ST]
constexpr int OFF_ZERO = OFF_BAR + 2 * ST * 8;    // one zero word: re-read after each turn's bar.sync (bias pin)
constexpr int OFF_PIX = OFF_BAR + 2 * ST * 8 + 64;   // [PFC_D + 1][128] int page indices
constexpr int OFF_GATE = ((OFF_PIX + (PFC_D + 1) * 512 + 1023) / 1024) * 1024;   // [3 WGs][16 words][128 threads]
                                                                                 // the epilogue's gate (bf16 x2)
constexpr int OFF_Q2 = OFF_GATE + NCW * 128 * 64;      // pfp: the second Q buffer ([192 rows][64 B], as OFF_Q)
static_assert(OFF_Q2 % 1024 == 0, "Q buffers are 1024-B aligned (SW64 atoms)");
constexpr int SMEM_PFC = OFF_Q2 + 1024;                 // pfc: no second Q buffer
constexpr int OFF_SEQ = OFF_Q2 + NCW * 4096;            // pfp: seq_lens[0 .. 63] (decode of the items)
constexpr int SMEM_PFP = OFF_SEQ + 256 + 1024;          // pfp
constexpr int TOK = 1 + NCW;                      // named barriers TOK + w: warpgroup w's turn for its exponentials
static_assert(PFC_D < PFC_ST, "producer lookahead must be below the ring depth");


struct Params {
  const uint8_t* q8;        // [T][16][64] E4M3
  const uint8_t* kc;        // cache rows of 128 B (2 KV heads x 64)
  const uint8_t* vc;
  const int* page_table;    // [B][maxp]
  const int* seq_lens;      // [B]
  const __nv_bfloat16* qkv; // [T][2304]; gate at column 1280
  __nv_bfloat16* out;       // [T][1024]
  float* ws_o;              // [S][T * 16][64]
  float* ws_ml;             // [S][T * 16][2]
  int B, L, window, page, maxp, nsplit, nqb, T, pdl, pdl2;
  int sfr;                  // pfc: the small tail split's share of a unit's tiles (1/65536; 0: equal splits)
  int ksplit;               // pfc small tail split: the first ksplit units (dispatch order) are split
  float c;                  // softmax scale * log2(e)
  const uint8_t* rl;        // PFC_RL: [B][2][rl_tiles][16 KB] K tile (SW64 smem image) + V^T tile (P V B image)
  int rl_tiles;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t desc_sw64(uint32_t a) {    // K-major, 64-B rows, 8-row groups 512 B apart
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {   // K-major, 128-B rows, 8-row groups 1024 B apart
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" ::"r"(a) : "memory");
}
// try_wait without a suspend-time hint (the 10 ms hint's NANOSLEEP rounds cost the consumers ~0.8%)
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint32_t ld_shared4(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void cp_async16z(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {   // full 16 B, no src-size
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void st_shared16(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void st_shared4(uint32_t a, uint32_t v) {
  asm volatile("st.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// ---- variant switches: each attention build of k_attn._FA8_VARIANTS sets some of them;
// with none set this source is the seed kernel.
//   PFC_ONES      the row sums l are the P V wgmma's ones columns (accumulator columns 64..71, O[32] / O[34]: the
//                 sums of the E4M3 P the P V used, rescaled with O) instead of FP32 adds of P;
//                 pfc and pfp
//   PFC_FULL_PVT  pfc_run can launch full layers in the PVT order (P V of tile j issued at the end of its exp turn),
//                 when the caller sets pp bit 17
//   PFC_PRESCALE  the 64 softmax-scale fmas ahead of the turn's bar.sync, pinned by a register fence; the ex2s stay
//                 behind it through a dependency on the re-read zero word; pfc and pfp. Needed by:
//   PFC_LAZY      lazy row max: after the first tile where every row's max is
//                 >= LAZY_MIN_M, pfc (non-PVT: full layers at B = 1) keeps the bias and tests the packed E4M3 P for
//                 bytes >= 0x7E instead of the exact per-tile row max; PFC_HEAD log2 units of headroom (the row max
//                 maps to P = 2^(8 - PFC_HEAD), FA3: 2^8). Requires PFC_PRESCALE.
#ifndef PFC_ONES
#define PFC_ONES 0
#endif
#ifndef PFC_FULL_PVT
#define PFC_FULL_PVT 0
#endif
#ifndef PFC_PRESCALE
#define PFC_PRESCALE 0
#endif
#if PFC_PRESCALE
#ifndef PFC_LAZY
#define PFC_LAZY 0
#endif
#ifndef PFC_HEAD
#define PFC_HEAD 4   // lazy row max: the bias leaves this many log2 units of headroom (row max -> P = 2^(8 - PFC_HEAD))
#endif
constexpr float POFF = PFC_LAZY ? 8.f - PFC_HEAD : 8.f;
// lazy mode needs no FP32 overflow guard: q and k are RMS-normed (|q|, |k| = 8) and E4M3-rounded (<= 2^-4 relative
// each), so |s c| <= 8.5^2 x 0.125 x 5.473 x log2(e) = 71.3 < 80; with every running max m >= 80 + POFF - 126 the
// exponent s c - (m - POFF) stays below 126 for any later key. Warps whose maxima are lower stay exact.
constexpr float LAZY_MIN_M = 80.f + POFF - 126.f;
// a register fence on all 64 S values (volatile: keeps the fmas feeding it above the next bar.sync)
#define PFC_PIN64(S_) asm volatile("" : "+f"(S_[0]), "+f"(S_[1]), "+f"(S_[2]), "+f"(S_[3]), "+f"(S_[4]), "+f"(S_[5]), "+f"(S_[6]), "+f"(S_[7]), "+f"(S_[8]), "+f"(S_[9]), "+f"(S_[10]), "+f"(S_[11]), "+f"(S_[12]), "+f"(S_[13]), "+f"(S_[14]), "+f"(S_[15]), "+f"(S_[16]), "+f"(S_[17]), "+f"(S_[18]), "+f"(S_[19]), "+f"(S_[20]), "+f"(S_[21]), "+f"(S_[22]), "+f"(S_[23]), "+f"(S_[24]), "+f"(S_[25]), "+f"(S_[26]), "+f"(S_[27]), "+f"(S_[28]), "+f"(S_[29]), "+f"(S_[30]), "+f"(S_[31]), "+f"(S_[32]), "+f"(S_[33]), "+f"(S_[34]), "+f"(S_[35]), "+f"(S_[36]), "+f"(S_[37]), "+f"(S_[38]), "+f"(S_[39]), "+f"(S_[40]), "+f"(S_[41]), "+f"(S_[42]), "+f"(S_[43]), "+f"(S_[44]), "+f"(S_[45]), "+f"(S_[46]), "+f"(S_[47]), "+f"(S_[48]), "+f"(S_[49]), "+f"(S_[50]), "+f"(S_[51]), "+f"(S_[52]), "+f"(S_[53]), "+f"(S_[54]), "+f"(S_[55]), "+f"(S_[56]), "+f"(S_[57]), "+f"(S_[58]), "+f"(S_[59]), "+f"(S_[60]), "+f"(S_[61]), "+f"(S_[62]), "+f"(S_[63]))
// ex2 with a dependency on z (the zero word re-read after the turn's bar.sync; unused): keeps each ex2 behind it
__device__ __forceinline__ float ex2_dep(float x, uint32_t z) {
  float y;
  asm("{\n.reg .b32 t;\nmov.b32 t, %2;\nex2.approx.ftz.f32 %0, %1;\n}\n" : "=f"(y) : "f"(x), "r"(z));
  return y;
}
#endif
__device__ __forceinline__ uint32_t pk8(float x0, float x1, float x2, float x3) {   // bytes x0 (low) .. x3 (high)
  uint32_t r;   // cvt ...e4m3x2 d, a, b: a -> upper byte, b -> lower byte
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
// adds this thread's row sums of a tile's FP32 P (S[4 j + e]: e < 2 row 0, else row 1), taken before the E4M3
// rounding as FA3 sums its P, to l0 / l1 in FP32: per row four independent add chains (chain j & 3), then
// (c0 + c1) + (c2 + c3)
__device__ __forceinline__ void rowsum_p(const float (&S)[64], float& l0, float& l1) {
  float a[4], bq[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a[j] = S[4 * j] + S[4 * j + 1];
    bq[j] = S[4 * j + 2] + S[4 * j + 3];
  }
#pragma unroll
  for (int j = 4; j < 16; ++j) {
    a[j & 3] = (a[j & 3] + S[4 * j]) + S[4 * j + 1];
    bq[j & 3] = (bq[j & 3] + S[4 * j + 2]) + S[4 * j + 3];
  }
  l0 += (a[0] + a[1]) + (a[2] + a[3]);
  l1 += (bq[0] + bq[1]) + (bq[2] + bq[3]);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}

#define WG_D32 \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28," \
  "%29,%30,%31}"
#define WG_OUT32(d)                                                                                           \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),  \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define WG_D64 \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28," \
  "%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55," \
  "%56,%57,%58,%59,%60,%61,%62,%63}"
#define WG_OUT64(d) WG_OUT32(d), WG_OUT32((d + 32))

// S[64x128] (+)= Q[64x32 e4m3] K[128x32 e4m3]^T, both K-major (SW64) in smem
__device__ __forceinline__ void wgmma_qk(float* d, uint64_t da, uint64_t db, int accum) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " WG_D64 ", %64, %65, p, 1, 1;\n}\n"
               : WG_OUT64(d)
               : "l"(da), "l"(db), "r"(accum));
}
// O[64xON] += P[64x32 e4m3, registers] V^T[ON rows x 32 keys e4m3, smem K-major SW128]
#define WG_D36 \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28," \
  "%29,%30,%31,%32,%33,%34,%35}"
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " WG_D36 ", {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
               : WG_OUT32(d), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}

// ---- PFC_LL: QK^T accumulated in FP16 (f16x2 S, 32 registers), row max on max.f16x2, and P straight to its
// E4M3 code by the log-linear exp2 (OKC rules 2026-11-03: FP16 accumulation of QK^T and an exp2 approximated by bit
// manipulation to the E4M3 code are allowed): y = fma.f16x2(s, 8c, 1144 - 8m) is 1024 + code with
// code = round(8 (s c - (m - 8)) + 56), the E4M3 code of 2^(s c - (m - 8)) with a linear mantissa; clamped below at
// 1024 (P = 0), its low byte is the E4M3 P (one prmt packs four). No ex2.approx, FP32 fma or cvt in the softmax. m is kept
// so that 1144 - 8m is exact in F16 (a per-row constant offset; P at the row max <= 2^8.07). Needs PFC_ONES (l is the
// sum of the very E4M3 P the P V used).
#ifndef PFC_LL
#define PFC_LL 0
#endif
#ifndef PFC_LLZ
#define PFC_LLZ 0
#endif
#ifndef PFC_LLO16   // f16x2 P V accumulators (18 registers instead of 36; OKC rules
#define PFC_LLO16 0 // 2026-11-03 allow FP16 P.V accumulation). P at the row max is 2^4 (code 88) for f16 headroom, and
#endif              // a row-sum guard keeps l <= 2^12 + one tile (see l_guard), so O and l stay far below 65504
#ifndef PFC_QKF   // QK(j) committed before PV(j-1), mask + row max under the P V (measured within 1%: off)
#define PFC_QKF 0
#endif
#ifndef PFC_LL_RING
#define PFC_LL_RING 1
#endif
#if PFC_LL
static_assert(PFC_ONES, "PFC_LL needs the ones-column row sums");
#define WG_OUT32R(d)                                                                                          \
  "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), \
      "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]),  \
      "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), \
      "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
// O16[64x72] f16x2 (+)= P V^T
__device__ __forceinline__ void wgmma_pv8h(uint32_t* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %23, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, {%18,%19,%20,%21}, %22, p, 1, 1;\n}\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
                 "+r"(d[16]), "+r"(d[17])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
// S[64x128] f16 (+)= Q K^T: register 2j = row g, columns 8j + 2tq, +1; register 2j+1 = row g + 8
__device__ __forceinline__ void wgmma_qk16(uint32_t* d, uint64_t da, uint64_t db, int accum) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 " WG_D32 ", %32, %33, p, 1, 1;\n}\n"
               : WG_OUT32R(d)
               : "l"(da), "l"(db), "r"(accum));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t h2pack(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float h_lo(uint32_t x) {
  float y;
  asm("{\n.reg .f16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.f32.f16 %0, lo;\n}\n" : "=f"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ float h_hi(uint32_t x) {
  float y;
  asm("{\n.reg .f16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.f32.f16 %0, hi;\n}\n" : "=f"(y) : "r"(x));
  return y;
}
// a running max candidate y (log2 units) -> the nearest m with 1144 - 8m exact in F16
// pfp log-linear helpers
__device__ __forceinline__ uint32_t h2splat(float x) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
  return r;
}
#define WG_OUT32U(d)                                                                                          \
  "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), \
      "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]),  \
      "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), \
      "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
// the row maxima (raw s, F16 -> float) of this thread's two rows over the quad
__device__ __forceinline__ void ll_rowmax(const uint32_t (&H)[32], float& y0, float& y1) {
  uint32_t a[4], bq[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a[j] = H[2 * j];
    bq[j] = H[2 * j + 1];
  }
#pragma unroll
  for (int j = 4; j < 16; ++j) {
    a[j & 3] = hmax2(a[j & 3], H[2 * j]);
    bq[j & 3] = hmax2(bq[j & 3], H[2 * j + 1]);
  }
  const uint32_t r0 = hmax2(hmax2(a[0], a[1]), hmax2(a[2], a[3])), r1 = hmax2(hmax2(bq[0], bq[1]), hmax2(bq[2], bq[3]));
  uint32_t hm = hmax2(__byte_perm(r0, r1, 0x5410), __byte_perm(r0, r1, 0x7632));   // (row 0, row 1)
  hm = hmax2(hm, __shfl_xor_sync(0xffffffffu, hm, 1));
  hm = hmax2(hm, __shfl_xor_sync(0xffffffffu, hm, 2));
  asm("{\n.reg .f16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.f32.f16 %0, lo;\ncvt.f32.f16 %1, hi;\n}\n" : "=f"(y0), "=f"(y1) : "r"(hm));
}
// masked scores -> -inf (both rows of the thread's column pair half e)
__device__ __forceinline__ void ll_mask(uint32_t (&H)[32], int kb, int qpos, int qlo) {
#pragma unroll
  for (int j = 0; j < 16; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int key = kb + 8 * j + e;
      if (key > qpos || key < qlo) {
        const uint32_t keep = e ? 0x0000FFFFu : 0xFFFF0000u, ninf = e ? 0xFC000000u : 0x0000FC00u;
        H[2 * j] = (H[2 * j] & keep) | ninf;
        H[2 * j + 1] = (H[2 * j + 1] & keep) | ninf;
      }
    }
  }
}
// P's E4M3 codes -> the P V A fragments (Pr[4kk + r] as pk8 of the FP32 path)
__device__ __forceinline__ void ll_exp_pack(uint32_t (&H)[32], uint32_t (&Pr)[16], uint32_t C8, float m0, float m1) {
  const uint32_t B0 = h2splat(m0 == -INFINITY ? 0.f : 1144.f - 8.f * m0);
  const uint32_t B1 = h2splat(m1 == -INFINITY ? 0.f : 1144.f - 8.f * m1);
  const uint32_t K1024 = 0x64006400u;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    H[2 * j] = hmax2(hfma2(H[2 * j], C8, B0), K1024);
    H[2 * j + 1] = hmax2(hfma2(H[2 * j + 1], C8, B1), K1024);
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    Pr[4 * kk + 0] = __byte_perm(H[8 * kk + 0], H[8 * kk + 2], 0x6420);
    Pr[4 * kk + 1] = __byte_perm(H[8 * kk + 1], H[8 * kk + 3], 0x6420);
    Pr[4 * kk + 2] = __byte_perm(H[8 * kk + 4], H[8 * kk + 6], 0x6420);
    Pr[4 * kk + 3] = __byte_perm(H[8 * kk + 5], H[8 * kk + 7], 0x6420);
  }
}
__device__ __forceinline__ float ll_quant(float y) {
  if (y == -INFINITY) return -INFINITY;
  return (1144.f - __half2float(__float2half_rn(1144.f - 8.f * y))) * 0.125f;
}
#endif
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// the output gate's sigmoid 1 / (1 + e^-x): ex2.approx + rcp.approx
__device__ __forceinline__ float gate_sig(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }

// ---- PFC_RL: full layers read each (request, KV head, 128-key tile) as one contiguous 16 KB image built per
// call by pfc_relayout (after the front kernel wrote the step's rows): the K tile in pfc's SW64 smem layout and the V^T
// tile already transposed / key-permuted as the P V B operand (the bytes the producer's convert() writes). The pfc
// producer is then one thread issuing two cp.async.bulk per tile (mbarrier complete_tx): no page gather, no
// ldmatrix.trans + prmt + st.shared transpose competing with the consumers for issue slots.
#ifndef PFC_RL
#define PFC_RL 0
#endif
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
constexpr int RL_TILE = 16384;
constexpr int SMEM_RL = 3 * 8192 + 1024;
// one CTA (4 warps) per (tile, KV head, request): the producer's gather (zero-filled beyond kv_len) and convert(),
// then the K and V^T smem images out to rl
// mode (p.pdl): 2 = every tile; 0 = the tiles wholly inside the cached prefix (they read only input cache rows: run
// beside the qkv GEMM); 1 = the tiles holding new rows (after the front kernel wrote them; grid.x = ceil(L/128) + 1)
__global__ void __launch_bounds__(128) pfc_relayout(Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int kvh = blockIdx.y, b = blockIdx.z;
  const int seq = p.seq_lens[b];
  const int kv_len = seq + p.L;
  const int tile = p.pdl == 1 ? seq / TN + (int)blockIdx.x : (int)blockIdx.x;
  if (tile * TN >= kv_len || tile >= p.rl_tiles) return;
  if (p.pdl == 0 && tile * TN + TN > seq) return;
  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const int cc = lane & 3, kr = lane >> 2;
  const int* pt = p.page_table + (size_t)b * p.maxp;
  const uint8_t* kcb = p.kc + kvh * 64;
  const uint8_t* vcb = p.vc + kvh * 64;
  const uint32_t sK = sbase, v8 = sbase + 8192, vt = sbase + 16384;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int kk = wp * 32 + i * 8 + kr;
    const int key = tile * TN + kk;
    const bool valid = key < kv_len;
    const int pg = valid ? __ldg(pt + key) : 0;
    const size_t row = (size_t)(uint32_t)pg;
    const uint32_t off = kk * 64 + ((cc ^ ((kk >> 1) & 3)) << 4);
    cp_async16z(sK + off, valid ? kcb + row * 128 + cc * 16 : p.kc, valid ? 16 : 0);
    cp_async16z(v8 + off, valid ? vcb + row * 128 + cc * 16 : p.vc, valid ? 16 : 0);
  }
  cp_commit();
  cp_wait<0>();
  __syncwarp();
  const int lq = lane & 3, ldd = 2 * (lane >> 2);
  const int lkey = (lane & 7) + 8 * ((lane >> 3) & 1), lch = lane >> 4;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int k0 = 32 * wp + 16 * h;
    const int key = k0 + lkey;
    const int pc = 2 * wp + h;
#pragma unroll
    for (int cp = 0; cp < 2; ++cp) {
      const int ch = 2 * cp + lch;
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(v8 + key * 64 + ((ch ^ ((key >> 1) & 3)) << 4), r0, r1, r2, r3);
      const int d0 = 32 * cp + ldd, d1 = d0 + 16;
      st_shared4(vt + d0 * 128 + ((pc ^ (d0 & 7)) << 4) + 4 * lq, __byte_perm(r0, r1, 0x6420));
      st_shared4(vt + (d0 + 1) * 128 + ((pc ^ ((d0 + 1) & 7)) << 4) + 4 * lq, __byte_perm(r0, r1, 0x7531));
      st_shared4(vt + d1 * 128 + ((pc ^ (d1 & 7)) << 4) + 4 * lq, __byte_perm(r2, r3, 0x6420));
      st_shared4(vt + (d1 + 1) * 128 + ((pc ^ ((d1 + 1) & 7)) << 4) + 4 * lq, __byte_perm(r2, r3, 0x7531));
    }
  }
  __syncthreads();
  uint4* dst = (uint4*)(p.rl + ((((size_t)b * 2 + kvh) * p.rl_tiles + tile) * RL_TILE));
#pragma unroll
  for (int i = tid; i < 1024; i += 128) {
    const uint32_t a = i < 512 ? sK + i * 16 : vt + (i - 512) * 16;
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
    dst[i] = v;
  }
}

#if PFC_NCW == 4 && !(defined(PFC_RL) && PFC_RL && PFC_LL && !PFC_LL_RING)
#error "PFC_NCW=4 needs PFC_RL (one-thread producer), PFC_LL and no exp ring"
#endif
// SFR: the small tail split (p.sfr > 0; pfc_kernel<true, false, ...> runs equal splits or whole units)
template <bool P1, bool SFR, bool REV, bool PVT>   // REV: tiles last to first (FA3's order); PVT: each tile's P V issued at the end of its turn (sliding layers)
__global__ void __launch_bounds__(NTHR, 1) pfc_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const int tid = threadIdx.x;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  if (p.pdl2 && (p.nsplit == 2 || p.nsplit == 3)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // [pdl2] only our combine follows
  const int wg = warp >> 2;
  // ---- work item: (q block, request, KV head, split); longest q blocks first
  // (SFR: split-major order, every unit's big pieces before the small tails)
  int idx = blockIdx.x;
  const int units = p.nqb * p.B * 2;
  // SFR grid: nbig x units big pieces (split-major), then the small tails of units 0 .. ksplit-1
  const int split = SFR ? min(idx / units, p.nsplit - 1) : idx % p.nsplit;
  idx = SFR ? (idx < (p.nsplit - 1) * units ? idx % units : idx - (p.nsplit - 1) * units) : idx / p.nsplit;
  const int uidx = idx;
  const int kvh = idx & 1;
  idx >>= 1;
  const int b = idx % p.B;
  idx /= p.B;
  const int qb = p.nqb - 1 - idx;
  const int L = p.L;
  const int seq = p.seq_lens[b];
  const int qs = qb * QB;
  const int qe = min(qs + QB, L);
  const int kv_len = seq + L;
  const int hi = seq + qe;
  const int lo = p.window ? max(0, seq + qs - p.window + 1) : 0;
  const int tf = lo / TN, tl_ = (hi - 1) / TN + 1;
  const int ntot = tl_ - tf;
  int my_t0, n;
  if (SFR) {   // splits 0 .. nsplit-2 share the first ntot - ns tiles equally, split nsplit-1 = the last ns tiles
    const int ns = uidx < p.ksplit ? (int)(((long long)ntot * p.sfr) >> 16) : 0, nbig = p.nsplit - 1;
    const int nb = (ntot - ns) / nbig, nr = (ntot - ns) % nbig;
    my_t0 = split < nbig ? tf + split * nb + min(split, nr) : tf + ntot - ns;
    n = split < nbig ? nb + (split < nr ? 1 : 0) : ns;
  } else {
    const int nb = ntot / p.nsplit, nr = ntot % p.nsplit;
    my_t0 = tf + split * nb + min(split, nr);
    n = nb + (split < nr ? 1 : 0);
  }
  auto tile_of = [&](int j) -> int { return REV ? my_t0 + n - 1 - j : my_t0 + j; };   // tile of step j
  const uint32_t bar_full = sbase + OFF_BAR, bar_empty = bar_full + ST * 8;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(bar_full + 8 * s, PFC_RL ? 1 : 4);
      mbar_init(bar_empty + 8 * s, 4 * NCW);
    }
    st_shared4(sbase + OFF_ZERO, 0u);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if PFC_RL
  for (int i = tid; i < ST * 64; i += NTHR)   // V^T rows 64..71 of every stage = E4M3 1.0 (the ones columns)
    st_shared16(sbase + OFF_VT + (i >> 6) * VT_ST + 8192 + (i & 63) * 16,
                make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  fence_proxy_async();
#endif
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PFC_PREGS));
#if PFC_RL
    if (tid == 0) {   // one thread: two bulk copies (K image, V^T image) per tile
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const uint8_t* img = p.rl + ((size_t)b * 2 + kvh) * p.rl_tiles * (size_t)RL_TILE;
      for (int j = 0; j < n; ++j) {
        const int s = j % ST;
        if (j >= ST) mbar_wait(bar_empty + 8 * s, ((j / ST) - 1) & 1);
        const uint8_t* src = img + (size_t)tile_of(j) * RL_TILE;
        mbar_expect_tx(bar_full + 8 * s, 16384);
        bulk_g2s(sbase + OFF_K + s * 8192, src, 8192, bar_full + 8 * s);
        bulk_g2s(sbase + OFF_VT + s * VT_ST, src + 8192, 8192, bar_full + 8 * s);
      }
    }
    return;
#endif
    // ================================================================ producer
    // warp wp gathers keys wp*32 .. wp*32+31 of each tile; lane l -> (key i*8 + l/4, 16-B chunk l%4), i = 0..3:
    // one cp.async warp instruction = 8 whole 64-B rows. Page indices D tiles ahead (lane l: key wp*32 + l, cp.async
    // into a per-warp smem ring, read after cp.async.wait_group + __syncwarp).
    const int P = P1 ? 1 : p.page;
    const int lane = tid & 31, wp = warp;
    const int* pt = p.page_table + (size_t)b * p.maxp;
    const uint8_t* kcb = p.kc + kvh * 64;
    const uint8_t* vcb = p.vc + kvh * 64;
    const uint8_t* kcl = kcb + (lane & 3) * 16;   // this lane's 16-B chunk of a cache row
    const uint8_t* vcl = vcb + (lane & 3) * 16;
    const int cc = lane & 3, kr = lane >> 2;
    const uint32_t pix = sbase + OFF_PIX;      // [D+1][128] int
    // V^T for the FP8 P V: warp wp owns keys 32 wp .. 32 wp + 31 (one k32 step). ldmatrix.x4.trans of
    // (keys k0..k0+7 | k0+8..k0+15) x (dim chunks 2cp | 2cp+1): lane gets R0..R3 = [V[k0+2q][d], V[k0+2q][d+1],
    // V[k0+2q+1][d], V[k0+2q+1][d+1]] (d = 16 chunk + 2 (lane >> 2), q = lane & 3); prmt 0x6420 / 0x7531 of
    // (R0, R1) -> the V^T words of dims d / d+1 at positions k0 + 4q .. +3 (keys k0+2q, k0+2q+1, k0+8+2q, k0+9+2q:
    // the e4m3 A-fragment order)
    const int lq = lane & 3, ldd = 2 * (lane >> 2);
    const int lkey = (lane & 7) + 8 * ((lane >> 3) & 1), lch = lane >> 4;   // this lane's ldmatrix row
    auto convert = [&](int jj) {
      const int s = jj % ST;
      const uint32_t v8 = sbase + OFF_V8 + s * 8192;
      const uint32_t vt = sbase + OFF_VT + s * VT_ST;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int k0 = 32 * wp + 16 * h;
        const int key = k0 + lkey;
        const int pc = 2 * wp + h;               // 16-B position chunk in the V^T row
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          const int ch = 2 * cp + lch;
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(v8 + key * 64 + ((ch ^ ((key >> 1) & 3)) << 4), r0, r1, r2, r3);
          const int d0 = 32 * cp + ldd, d1 = d0 + 16;
          st_shared4(vt + d0 * 128 + ((pc ^ (d0 & 7)) << 4) + 4 * lq, __byte_perm(r0, r1, 0x6420));
          st_shared4(vt + (d0 + 1) * 128 + ((pc ^ ((d0 + 1) & 7)) << 4) + 4 * lq, __byte_perm(r0, r1, 0x7531));
          st_shared4(vt + d1 * 128 + ((pc ^ (d1 & 7)) << 4) + 4 * lq, __byte_perm(r2, r3, 0x6420));
          st_shared4(vt + (d1 + 1) * 128 + ((pc ^ ((d1 + 1) & 7)) << 4) + 4 * lq, __byte_perm(r2, r3, 0x7531));
        }
      }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_full + 8 * s);
    };
    for (int i = tid; i < ST * 64; i += 128)   // V^T rows 64..71 of every stage = E4M3 1.0 (O's columns 64..71, not read); written once
      st_shared16(sbase + OFF_VT + (i >> 6) * VT_ST + 8192 + (i & 63) * 16,
                  make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
#pragma unroll
    for (int i = 0; i < PFC_D; ++i) {
      const int key = tile_of(i) * TN + wp * 32 + lane;
      const int v = (i < n && key < kv_len) ? __ldg(pt + (P1 ? key : key / P)) : 0;
      asm volatile("st.shared.b32 [%0], %1;" ::"r"(pix + i * 512 + (wp * 32 + lane) * 4), "r"(v) : "memory");
    }
    __syncwarp();
    asm volatile("griddepcontrol.wait;" ::: "memory");   // [pdl] the front's K / V rows are gathered only after this
    for (int j = 0; j < n + PFC_D; ++j) {
      if (j >= PFC_D) {
        cp_wait<PFC_D - 1>();
        __syncwarp();
        convert(j - PFC_D);
      }
      if (j < n) {
        const int s = j % ST;
        if (j >= ST) mbar_wait(bar_empty + 8 * s, ((j / ST) - 1) & 1);
        const int tbase = tile_of(j) * TN;
        const uint32_t prow = pix + (j % (PFC_D + 1)) * 512;
        if (P1 && tbase + TN <= kv_len) {   // lean path: 1-token pages, every key of the tile valid
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int kk = wp * 32 + i * 8 + kr;
            int pg;
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg) : "r"(prow + kk * 4) : "memory");
            const uint32_t off = kk * 64 + ((cc ^ ((kk >> 1) & 3)) << 4);
            cp_async16(sbase + OFF_K + s * 8192 + off, kcl + (size_t)(uint32_t)pg * 128);
            cp_async16(sbase + OFF_V8 + s * 8192 + off, vcl + (size_t)(uint32_t)pg * 128);
          }
        } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int kk = wp * 32 + i * 8 + kr;
          const int key = tbase + kk;
          int pg;
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg) : "r"(prow + kk * 4) : "memory");
          const bool valid = key < kv_len;
          const size_t row = P1 ? (size_t)pg : (size_t)pg * P + (key % P);
          const int sz = valid ? 16 : 0;
          const uint32_t off = kk * 64 + ((cc ^ ((kk >> 1) & 3)) << 4);
          cp_async16z(sbase + OFF_K + s * 8192 + off, valid ? kcb + row * 128 + cc * 16 : p.kc, sz);
          cp_async16z(sbase + OFF_V8 + s * 8192 + off, valid ? vcb + row * 128 + cc * 16 : p.vc, sz);
        }
        }
        const int key2 = tbase + (REV ? -PFC_D * TN : PFC_D * TN) + wp * 32 + lane;
        const bool v2 = (j + PFC_D < n) && key2 < kv_len;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                     ::"r"(pix + ((j + PFC_D) % (PFC_D + 1)) * 512 + (wp * 32 + lane) * 4),
                     "l"(v2 ? pt + (P1 ? key2 : key2 / P) : pt), "r"(v2 ? 4 : 0) : "memory");
      }
      __syncwarp();
      cp_commit();
    }
    return;
  }

  // ================================================================ consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(PFC_CREGS));
  const int w = wg - 1;
  const int ct = tid - 128 * wg;
  const int kw = warp & 3;               // warp within the warpgroup (uniform)
  const int lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3;
  const int qq = qs + 8 * w + g;         // this thread's query (both of its rows: heads 2kw, 2kw+1 of the group)
  const int qpos = seq + qq;
  const int h0 = kvh * 8 + 2 * kw;       // global q head of row 0 (row 1: h0 + 1)
  const uint32_t gbuf = sbase + OFF_GATE + w * 8192 + ct * 4;   // this thread's 16 gate words, 512 B apart
  const bool fin = p.nsplit == 1 || (SFR && uidx >= p.ksplit);   // a whole unit: the final epilogue here
  if (fin && qq < L) {   // the epilogue's gate: qkv is final before the front kernel started, so this
                                   // runs before griddepcontrol.wait (cp.async, L2-coherent); waited for in the epilogue
    const __nv_bfloat16* gp = p.qkv + ((size_t)b * L + qq) * 2304 + 1280;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      cp_async4(gbuf + 1024 * jj, gp + h0 * 64 + 8 * jj + 2 * tq);
      cp_async4(gbuf + 1024 * jj + 512, gp + (h0 + 1) * 64 + 8 * jj + 2 * tq);
    }
  }
  cp_commit();
  asm volatile("griddepcontrol.wait;" ::: "memory");   // [pdl] q8 (the front's output) is read only after this
  const uint32_t qtile = sbase + OFF_Q + w * 4096;
  // Q: WG rows r = h * 8 + qi (h = head in group, qi = query in the WG's 8)
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int id2 = ct + 128 * i;
    const int r = id2 >> 2, c = id2 & 3;
    const int hh = r >> 3, qi = r & 7;
    const int q2 = qs + 8 * w + qi;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (q2 < L) v = __ldcg(reinterpret_cast<const uint4*>(p.q8 + ((size_t)(b * L + q2) * 16 + kvh * 8 + hh) * 64 + c * 16));
    st_shared16(qtile + r * 64 + ((c ^ ((r >> 1) & 3)) << 4), v);
  }
  fence_proxy_async();
  named_bar(1 + w, 128);

  float m0 = -INFINITY, m1 = -INFINITY;   // running row maxima of s c (log2 units): P = 2^(s c - m + 8)
  float l0f = 0.f, l1f = 0.f;   // this thread's FP32 row sums of P (its 32 columns of each row)
#if PFC_LL
  uint32_t S[32];
#else
  float S[64];
#endif
  float O[NO];
  uint32_t Pr[16];
#if PFC_LL && PFC_LLO16
  uint32_t O16[NO / 2];   // f16x2: O16[2jj + r] = rows (g, g + 8)[r], columns 8jj + 2tq, +1; O[] is written after the loop
#pragma unroll
  for (int i = 0; i < NO / 2; ++i) O16[i] = 0u;
#else
#pragma unroll
  for (int i = 0; i < NO; ++i) O[i] = 0.f;
#endif
  const float c = p.c;
  const int qlo = p.window ? qpos - p.window + 1 : -2147483647;
  const uint64_t dq = desc_sw64(qtile);
  const uint64_t dk0 = desc_sw64(sbase + OFF_K), dv0 = desc_sw128(sbase + OFF_VT);   // + stage offsets (no carry)

  // tile t needs the element masks iff t >= tc (t * TN + TN - 1 > seq + qs) or t < tw (t * TN < seq + qe - window)
  const int tca = seq + qs - (TN - 1);
  const int tc = tca >= 0 ? tca / TN + 1 : 0;
  const int twa = seq + qe - p.window;
  const int tw = (p.window && twa > 0) ? (twa + TN - 1) / TN : 0;
  auto needs_mask = [&](int tile) -> bool { return tile >= tc || tile < tw; };
#if PFC_LL
  auto mask = [&](int tile) {
    const int kb = tile * TN + 2 * tq;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int key = kb + 8 * j;
      const uint32_t mk = ((key > qpos || key < qlo) ? 0x0000FFFFu : 0u) |
                          ((key + 1 > qpos || key + 1 < qlo) ? 0xFFFF0000u : 0u);
      S[2 * j] = (S[2 * j] & ~mk) | (0xFC00FC00u & mk);
      S[2 * j + 1] = (S[2 * j + 1] & ~mk) | (0xFC00FC00u & mk);
    }
  };
  auto issue_qk = [&](int s) {
    const uint64_t dk = dk0 + (uint64_t)(s * (8192 >> 4));
    wgmma_qk16(S, dq, dk, 0);
    wgmma_qk16(S, dq + 2, dk + 2, 1);
  };
  auto issue_pv = [&](int s) {
    const uint64_t dv = dv0 + (uint64_t)(s * (VT_ST >> 4));
#pragma unroll
#if PFC_LLO16
    for (int kk = 0; kk < 4; ++kk) wgmma_pv8h(O16, &Pr[4 * kk], dv + (uint64_t)(2 * kk));
#else
    for (int kk = 0; kk < 4; ++kk) wgmma_pv8(O, &Pr[4 * kk], dv + (uint64_t)(2 * kk));
#endif
  };
  float nm0 = -INFINITY, nm1 = -INFINITY;
  auto find_max = [&]() {   // f16x2: 4 chains per row, then both rows' maxima in one register for the quad shuffles
    uint32_t a[4], bq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[j] = S[2 * j];
      bq[j] = S[2 * j + 1];
    }
#pragma unroll
    for (int j = 4; j < 16; ++j) {
      a[j & 3] = hmax2(a[j & 3], S[2 * j]);
      bq[j & 3] = hmax2(bq[j & 3], S[2 * j + 1]);
    }
    const uint32_t x0 = hmax2(hmax2(a[0], a[1]), hmax2(a[2], a[3])), x1 = hmax2(hmax2(bq[0], bq[1]), hmax2(bq[2], bq[3]));
    uint32_t hm = hmax2(__byte_perm(x0, x1, 0x5410), __byte_perm(x0, x1, 0x7632));   // lo: row 0, hi: row 1
    hm = hmax2(hm, __shfl_xor_sync(0xffffffffu, hm, 1));
    hm = hmax2(hm, __shfl_xor_sync(0xffffffffu, hm, 2));
#if PFC_LLZ
    const float n0 = fmaxf(m0, ll_quant(h_lo(hm))), n1 = fmaxf(m1, ll_quant(h_hi(hm)));   // S carries c
#else
    const float n0 = fmaxf(m0, ll_quant(h_lo(hm) * c)), n1 = fmaxf(m1, ll_quant(h_hi(hm) * c));
#endif
    nm0 = n0;
    nm1 = n1;
  };
  auto apply_max = [&]() {   // O rescaled (P V of the previous tile retired) and m <- the new maxima
    const float n0 = nm0, n1 = nm1;
    if (__any_sync(0xffffffffu, n0 != m0 || n1 != m1)) {   // warp-uniform: the ex2 only when a maximum moved
      const float sc0 = n0 == m0 ? 1.f : ex2(m0 - n0), sc1 = n1 == m1 ? 1.f : ex2(m1 - n1);
#if PFC_LLO16
      const uint32_t u0 = h2pack(sc0, sc0), u1 = h2pack(sc1, sc1);
#pragma unroll
      for (int jj = 0; jj < NO / 4; ++jj) {
        asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(O16[2 * jj]) : "r"(u0));
        asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(O16[2 * jj + 1]) : "r"(u1));
      }
#else
#pragma unroll
      for (int jj = 0; jj < NO / 4; ++jj) {
        O[4 * jj] *= sc0;
        O[4 * jj + 1] *= sc0;
        O[4 * jj + 2] *= sc1;
        O[4 * jj + 3] *= sc1;
      }
#endif
    }
    m0 = n0;
    m1 = n1;
  };
#if PFC_LLO16
  // f16 headroom: P <= 2^4.1 per key, so a tile adds <= 2^11.1 to a row sum l (the ones columns O16[16], O16[17]) and
  // |O| <= l max|v|. Once some l of the warp passes 2^12 (P V of the last tile retired), every row of the warp is
  // scaled by 2^-4 and its m raised by 4 (exact powers of two; m stays on its 1/8 grid). Real rows never get there
  // (l / P_max is the effective key count / 16); it bounds adversarial flat rows: l < 2^12 + 2^11.1, |O| < 2^16 / 11.
  auto l_guard = [&]() {
    const bool big = (O16[16] & 0x7FFFu) > 0x6C00u || (O16[17] & 0x7FFFu) > 0x6C00u;   // f16 l > 4096
    if (__any_sync(0xffffffffu, big)) {
#pragma unroll
      for (int i = 0; i < NO / 2; ++i) asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(O16[i]) : "r"(0x2C002C00u));   // x 2^-4
      m0 += 4.f;
      m1 += 4.f;
    }
  };
#endif
  auto new_max = [&]() {
#if PFC_LLO16
    find_max();
    l_guard();
    nm0 = fmaxf(nm0, m0);
    nm1 = fmaxf(nm1, m1);
    apply_max();
#else
    find_max(); apply_max();
#endif
  };
  const uint32_t ll_a = h2pack(8.f * c, 8.f * c);
#else
  auto mask = [&](int tile) {
    const int kb = tile * TN + 2 * tq;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = kb + 8 * j + e;
        if (key > qpos || key < qlo) {
          S[4 * j + e] = -INFINITY;
          S[4 * j + 2 + e] = -INFINITY;
        }
      }
    }
  };
  auto issue_qk = [&](int s) {
    const uint64_t dk = dk0 + (uint64_t)(s * (8192 >> 4));
    wgmma_qk(S, dq, dk, 0);
    wgmma_qk(S, dq + 2, dk + 2, 1);
  };
  auto issue_pv = [&](int s) {
    const uint64_t dv = dv0 + (uint64_t)(s * (VT_ST >> 4));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_pv8(O, &Pr[4 * kk], dv + (uint64_t)(2 * kk));
  };
  // exact tile maxima -> running maxima; O and the row sums l0f / l1f rescaled when a running maximum moved
  auto new_max = [&]() {   // 4 independent chains per row (depth 7) + a 2-level combine
    float a[4], bq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[j] = fmaxf(S[4 * j], S[4 * j + 1]);
      bq[j] = fmaxf(S[4 * j + 2], S[4 * j + 3]);
    }
#pragma unroll
    for (int j = 4; j < 16; ++j) {
      a[j & 3] = fmaxf(a[j & 3], fmaxf(S[4 * j], S[4 * j + 1]));
      bq[j & 3] = fmaxf(bq[j & 3], fmaxf(S[4 * j + 2], S[4 * j + 3]));
    }
    float x0 = fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])), x1 = fmaxf(fmaxf(bq[0], bq[1]), fmaxf(bq[2], bq[3]));
    // both rows' quad maxima in one f16x2 shuffle per round (2 shfl instead of 4): the scaled maxima x c are
    // rounded to F16 (cvt.rn: within 2^-6 log2 units of the row max at |x c| < 32, so the row max maps to
    // P in [2^7.98, 2^8.02], never near E4M3's 448)
    uint32_t hm;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(hm) : "f"(x1 * c), "f"(x0 * c));
    {
      uint32_t o = __shfl_xor_sync(0xffffffffu, hm, 1);
      asm("max.f16x2 %0, %0, %1;" : "+r"(hm) : "r"(o));
      o = __shfl_xor_sync(0xffffffffu, hm, 2);
      asm("max.f16x2 %0, %0, %1;" : "+r"(hm) : "r"(o));
    }
    float y0, y1;
    asm("{\n.reg .f16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.f32.f16 %0, lo;\ncvt.f32.f16 %1, hi;\n}\n" : "=f"(y0), "=f"(y1) : "r"(hm));
    const float n0 = fmaxf(m0, y0), n1 = fmaxf(m1, y1);
    if (__any_sync(0xffffffffu, n0 != m0 || n1 != m1)) {   // warp-uniform: the ex2 only when a maximum moved
      const float sc0 = n0 == m0 ? 1.f : ex2(m0 - n0), sc1 = n1 == m1 ? 1.f : ex2(m1 - n1);
      l0f *= sc0;
      l1f *= sc1;
#pragma unroll
      for (int jj = 0; jj < NO / 4; ++jj) {
        O[4 * jj] *= sc0;
        O[4 * jj + 1] *= sc0;
        O[4 * jj + 2] *= sc1;
        O[4 * jj + 3] *= sc1;
      }
    }
    m0 = n0;
    m1 = n1;
  };
#endif
  // the exponentials: S <- 2^(S c - (m - 8)) (ex2.approx), in place
#if PFC_LL
  // log-linear exp2 to the E4M3 code, packed into the P V A fragments (see PFC_LL above)
  auto pack = [&]() {
#if PFC_LLZ
    // clamp-free: y = relu(S 8*2^-24 + (120 - 8m)*2^-24) in the F16 subnormal range, where the bits are the integer
    // value (ulp 2^-24): one rounding of the exact product-sum gives round(8(S - m) + 120) = the E4M3 code in the low
    // byte; every negative code (and S = -inf) is clamped to +0 by the relu, i.e. P = 0. S carries c (q8 = E4M3(q c));
    // 120 - 8m is an integer with |.| < 2048 (m from ll_quant, |m| < 72), so the bias is exact.
    constexpr float CMAX = PFC_LLO16 ? 88.f : 120.f;   // the code at the row max: P = 2^4 (f16 P V) or 2^8
    const float bf0 = m0 == -INFINITY ? 0.f : (CMAX - 8.f * m0) * 5.9604644775390625e-8f,
                bf1 = m1 == -INFINITY ? 0.f : (CMAX - 8.f * m1) * 5.9604644775390625e-8f;
    const uint32_t b0 = h2pack(bf0, bf0), b1 = h2pack(bf1, bf1);
    uint32_t y[32];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(y[2 * j]) : "r"(S[2 * j]), "r"(0x00080008u), "r"(b0));
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(y[2 * j + 1]) : "r"(S[2 * j + 1]), "r"(0x00080008u), "r"(b1));
    }
#else
    const float bf0 = m0 == -INFINITY ? 0.f : 1144.f - 8.f * m0, bf1 = m1 == -INFINITY ? 0.f : 1144.f - 8.f * m1;
    const uint32_t b0 = h2pack(bf0, bf0), b1 = h2pack(bf1, bf1);
    uint32_t y[32];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      y[2 * j] = hmax2(hfma2(S[2 * j], ll_a, b0), 0x64006400u);
      y[2 * j + 1] = hmax2(hfma2(S[2 * j + 1], ll_a, b1), 0x64006400u);
    }
#endif
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      Pr[4 * kk + 0] = __byte_perm(y[8 * kk + 0], y[8 * kk + 2], 0x6420);
      Pr[4 * kk + 1] = __byte_perm(y[8 * kk + 1], y[8 * kk + 3], 0x6420);
      Pr[4 * kk + 2] = __byte_perm(y[8 * kk + 4], y[8 * kk + 6], 0x6420);
      Pr[4 * kk + 3] = __byte_perm(y[8 * kk + 5], y[8 * kk + 7], 0x6420);
    }
  };
#elif PFC_PRESCALE
  // x = S c - (m - 8) BEFORE the turn's bar.sync, pinned there by a register fence (the 64 fmas leave the
  // serialized turn); the ex2s stay behind the barrier through a dependency on the re-read zero word
  auto prescale = [&]() {
    const float b0 = m0 == -INFINITY ? 0.f : m0 - POFF, b1 = m1 == -INFINITY ? 0.f : m1 - POFF;
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = fmaf(S[i], c, (i & 2) ? -b1 : -b0);
    PFC_PIN64(S);
  };
  auto exps = [&]() {
    uint32_t z;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(z) : "r"(sbase + OFF_ZERO) : "memory");
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = ex2_dep(S[i], z);
  };
#else
  auto exps = [&]() {
    float b0 = m0 == -INFINITY ? 0.f : m0 - 8.f, b1 = m1 == -INFINITY ? 0.f : m1 - 8.f;
    float z;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(z) : "r"(sbase + OFF_ZERO) : "memory");
    b0 += z;
    b1 += z;
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = ex2(fmaf(S[i], c, (i & 2) ? -b1 : -b0));
  };
#endif
#if !PFC_LL
  // E4M3 A fragments of P
  auto pack = [&]() {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const float* x = &S[16 * kk];
      Pr[4 * kk + 0] = pk8(x[0], x[1], x[4], x[5]);
      Pr[4 * kk + 1] = pk8(x[2], x[3], x[6], x[7]);
      Pr[4 * kk + 2] = pk8(x[8], x[9], x[12], x[13]);
      Pr[4 * kk + 3] = pk8(x[10], x[11], x[14], x[15]);
    }
  };
#endif
  auto release = [&](int s) {
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_empty + 8 * s);
  };
#if PFC_LL
  auto turn = [&](bool last, int sv) {   // P for this tile (no ex2); PVT: + this tile's P V
#if PFC_LL_RING
    named_bar(TOK + w, 256);
#endif
    pack();
#if PFC_LL_RING
    if (!(last && w == NCW - 1)) named_arrive(TOK + (w + 1) % NCW, 256);
#endif
    if (PVT) {
      wg_fence();
      issue_pv(sv);
      wg_commit();
    }
  };
#elif PFC_PRESCALE
  // lazy row max: after the first tile in which every row of the warp has a finite maximum, the per-tile
  // exact row max (62 max + 2 shfl + 2 max.f16x2 + cvts + a vote per thread) is skipped and the bias m stays. The
  // packed E4M3 P is tested instead (16 add + 8 lop3): if a byte is >= 0x7C (P >= 384, s c > m + 0.58; E4M3
  // saturates only above 448) the warp (warp-uniform, rare; registers and quad shuffles only) takes each row's FP32
  // max P r, k = max(floor(log2 r) - POFF, 0), and scales P, O (its ones columns are l) and l by 2^-k, m += k, repacks.
  // Full layers without PVT only (t1f); PVT kernels keep the exact max. P = 2^(s c - (m - 8)) holds throughout, so the epilogue
  // and the merge kernels are unchanged.
  auto lazy_fix = [&]() {
    uint32_t acc = 0u;
#pragma unroll
    for (int i = 0; i < 16; i += 2) acc |= (Pr[i] + 0x02020202u) | (Pr[i + 1] + 0x02020202u);   // bytes <= 0x7E: 0x7E (P >= 432) sets bit 7
    if (__any_sync(0xffffffffu, (acc & 0x80808080u) != 0u)) {
      float r0 = 0.f, r1 = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        r0 = fmaxf(r0, fmaxf(S[4 * j], S[4 * j + 1]));
        r1 = fmaxf(r1, fmaxf(S[4 * j + 2], S[4 * j + 3]));
      }
      r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
      r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));
      r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
      r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
      // r in [2^e, 2^(e+1)): shift by k = max(e - POFF, 0) log2 units (exact powers of two; no ex2)
      const int k0 = max(((__float_as_int(r0) >> 23) & 0xFF) - 127 - (int)POFF, 0);
      const int k1 = max(((__float_as_int(r1) >> 23) & 0xFF) - 127 - (int)POFF, 0);
      const float s0 = __int_as_float((127 - k0) << 23), s1 = __int_as_float((127 - k1) << 23);
      m0 += (float)k0;
      m1 += (float)k1;
      l0f *= s0;
      l1f *= s1;
#pragma unroll
      for (int i = 0; i < 64; ++i) S[i] *= (i & 2) ? s1 : s0;
#pragma unroll
      for (int jj = 0; jj < NO / 4; ++jj) {
        O[4 * jj] *= s0;
        O[4 * jj + 1] *= s0;
        O[4 * jj + 2] *= s1;
        O[4 * jj + 3] *= s1;
      }
      pack();
    }
  };
  auto turn = [&](bool last, int sv, bool lz, int tile) {   // this warpgroup's exponentials, in its turn (PVT: + this tile's P V)
    prescale();
    named_bar(TOK + w, 256);
    exps();
    pack();
    if (!(last && w == NCW - 1)) named_arrive(TOK + (w + 1) % NCW, 256);
    if (PFC_LAZY && !PVT && lz) lazy_fix();   // PVT kernels (sliding, full B >= 2) keep the exact max
    if (PVT) {
      wg_fence();
      issue_pv(sv);
      wg_commit();
    }
  };
#else
  auto turn = [&](bool last, int sv) {   // this warpgroup's exponentials, in its turn (PVT: + this tile's P V)
    named_bar(TOK + w, 256);
    exps();
    pack();
    if (!(last && w == NCW - 1)) named_arrive(TOK + (w + 1) % NCW, 256);
#if !PFC_ONES
    rowsum_p(S, l0f, l1f);   // this tile's row sums
#endif
    if (PVT) {
      wg_fence();
      issue_pv(sv);
      wg_commit();
    }
  };
#endif

  if (n > 0) {
    if ((!PFC_LL || PFC_LL_RING) && w == NCW - 1) named_arrive(TOK, 256);   // warpgroup 0 takes the first turn
    // ---- tile 0
    mbar_wait(bar_full, 0);
    wg_fence();
    issue_qk(0);
    wg_commit();
    wg_wait<0>();
    if (needs_mask(tile_of(0))) mask(tile_of(0));
    new_max();
#if PFC_PRESCALE
    bool exact = !PFC_LAZY || PVT || __any_sync(0xffffffffu, !(m0 >= LAZY_MIN_M) || !(m1 >= LAZY_MIN_M));   // warp-uniform
    turn(n == 1, 0, false, 0);
#else
    turn(n == 1, 0);
#endif
    int s = 1 % ST, ph = (1 / ST) & 1, sp = 0;
    for (int j = 1; j < n; ++j) {
#if PFC_LL && PFC_QKF
      if (!PVT) {   // QK(j) committed before PV(j-1): the mask and the row max run while P V is on the tensor pipe
        mbar_wait(bar_full + 8 * s, ph);
        wg_fence();
        issue_qk(s);
        wg_commit();
        issue_pv(sp);
        wg_commit();
        wg_wait<1>();
        if (needs_mask(tile_of(j))) mask(tile_of(j));
        find_max();
        wg_wait<0>();
        release(sp);
        apply_max();
        turn(j == n - 1, s);
        sp = s;
        if (++s == ST) {
          s = 0;
          ph ^= 1;
        }
        continue;
      }
#endif
      if (!PVT) {
        wg_fence();
        issue_pv(sp);                // O += P_{j-1} V_{j-1}
        wg_commit();
      }
      mbar_wait(bar_full + 8 * s, ph);
      if (PVT) wg_fence();
      issue_qk(s);                 // S = Q K_j^T
      wg_commit();
      wg_wait<0>();                // both done: S ready, Pr and O free
      release(sp);
      if (needs_mask(tile_of(j))) mask(tile_of(j));
#if PFC_PRESCALE
      const bool lz = !exact;
      if (exact) {
        new_max();
        exact = !PFC_LAZY || PVT || __any_sync(0xffffffffu, !(m0 >= LAZY_MIN_M) || !(m1 >= LAZY_MIN_M));
      }
      turn(j == n - 1, s, lz, tile_of(j));
#else
      new_max();
      turn(j == n - 1, s);
#endif
      sp = s;
      if (++s == ST) {
        s = 0;
        ph ^= 1;
      }
    }
    if (!PVT) {
      wg_fence();
      issue_pv(sp);
      wg_commit();
    }
    wg_wait<0>();
    release(sp);
  }
#if PFC_LL && PFC_LLO16
#pragma unroll
  for (int i = 0; i < NO / 2; ++i) {
    const int jj = i >> 1, r = i & 1;
    O[4 * jj + 2 * r] = h_lo(O16[i]);
    O[4 * jj + 2 * r + 1] = h_hi(O16[i]);
  }
#endif
  // ---- epilogue
#if PFC_ONES
  // the row sums of the E4M3 P the P V wgmma used: accumulator columns 64..71 (V^T rows of ones), rescaled with O
  const float l0 = O[32], l1 = O[34];
  (void)l0f; (void)l1f;
#else
  float l0 = l0f, l1 = l1f;   // the FP32 row sums: the four threads of the row (32 columns each)
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#endif
  const bool valid = qq < L;
  const size_t token = (size_t)b * L + qq;
  if (fin) {
    const float i0 = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1 = l1 > 0.f ? __frcp_rn(l1) : 0.f;
    float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        O[4 * jj + e] = bf16r(O[4 * jj + e] * i0);
        O[4 * jj + 2 + e] = bf16r(O[4 * jj + 2 + e] * i1);
        ss0 += O[4 * jj + e] * O[4 * jj + e];
        ss1 += O[4 * jj + 2 + e] * O[4 * jj + 2 + e];
      }
    }
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
    const float r0 = rsqrtf(ss0 * (1.f / 64.f) + 1e-5f), r1 = rsqrtf(ss1 * (1.f / 64.f) + 1e-5f);
    cp_wait<0>();                  // this thread's gate words (issued at entry)
    if (valid) {
      __nv_bfloat16* op = p.out + token * 1024;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int d = 8 * jj + 2 * tq;
        const uint32_t gw0 = ld_shared4(gbuf + 1024 * jj), gw1 = ld_shared4(gbuf + 1024 * jj + 512);
        const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw0);
        const __nv_bfloat162 g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw1);
        const float2 f0 = __bfloat1622float2(g0), f1 = __bfloat1622float2(g1);
        const float y00 = O[4 * jj] * r0 * gate_sig(f0.x);
        const float y01 = O[4 * jj + 1] * r0 * gate_sig(f0.y);
        const float y10 = O[4 * jj + 2] * r1 * gate_sig(f1.x);
        const float y11 = O[4 * jj + 3] * r1 * gate_sig(f1.y);
        *reinterpret_cast<__nv_bfloat162*>(op + h0 * 64 + d) = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(op + (h0 + 1) * 64 + d) = __floats2bfloat162_rn(y10, y11);
      }
    }
  } else if (valid) {
    const size_t R = (size_t)p.T * 16;
    float* o0 = p.ws_o + ((size_t)split * R + token * 16 + h0) * 64;
    float* o1 = o0 + 64;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int d = 8 * jj + 2 * tq;
      *reinterpret_cast<float2*>(o0 + d) = make_float2(O[4 * jj], O[4 * jj + 1]);
      *reinterpret_cast<float2*>(o1 + d) = make_float2(O[4 * jj + 2], O[4 * jj + 3]);
    }
    if (tq == 0) {
      float* ml = p.ws_ml + ((size_t)split * R + token * 16 + h0) * 2;
#if PFC_PRESCALE
      ml[0] = m0 == -INFINITY ? -INFINITY : m0 - POFF;   // the bias P was taken against
      ml[1] = l0;
      ml[2] = m1 == -INFINITY ? -INFINITY : m1 - POFF;
#else
      constexpr float PO = (PFC_LL && PFC_LLO16) ? 4.f : 8.f;   // P at the row max: 2^4 with f16 P V (code 88)
      ml[0] = m0 == -INFINITY ? -INFINITY : m0 - PO;   // the bias P was taken against
      ml[1] = l0;
      ml[2] = m1 == -INFINITY ? -INFINITY : m1 - PO;
#endif
      ml[3] = l1;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// pfp: the persistent form of pfc. gridDim.x CTAs (<= one per SM) walk the work items (q block, request, KV head,
// split) it = blockIdx.x, + gridDim.x, ... in pfc's order. The producer streams the K / V tiles of its items as one
// sequence (stages / phases continue across items; the page-index lookahead walks ahead across item boundaries); each
// consumer warpgroup prefetches the next item's Q tile (cp.async into the second Q buffer) and the epilogue's gate
// words, so an item change costs its epilogue and one Q-buffer swap instead of a CTA's prologue + epilogue.
struct Item {
  int b, kvh, split, qs, qe, seq, kv_len, t0, n;
  bool whole;   // PTS: the final epilogue here (else the partials of a key half)
};
// PTS: pfp's tail split (items 0 .. 2R-1 = the two key halves of units 0 .. R-1 (R = p.ksplit), then whole units)
template <bool PTS>
__device__ __forceinline__ void decode_item(const Params& p, int it, Item& x, uint32_t seqs) {
  int idx = it;
  if (PTS) {
    x.split = it < 2 * p.ksplit ? it & 1 : 0;
    idx = it < 2 * p.ksplit ? it >> 1 : it - p.ksplit;
    x.whole = it >= 2 * p.ksplit;
  } else {
    x.split = idx % p.nsplit;
    idx /= p.nsplit;
  }
  x.kvh = idx & 1;
  idx >>= 1;
  x.b = idx % p.B;
  idx /= p.B;
  const int qb = p.nqb - 1 - idx;
  if (p.B <= 64) {   // from the CTA's smem copy (a shared-memory read instead of an L2 round trip per item)
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(x.seq) : "r"(seqs + 4 * x.b) : "memory");
  } else {
    x.seq = __ldg(p.seq_lens + x.b);
  }
  x.qs = qb * QB;
  x.qe = min(x.qs + QB, p.L);
  x.kv_len = x.seq + p.L;
  const int hi = x.seq + x.qe;
  const int lo = p.window ? max(0, x.seq + x.qs - p.window + 1) : 0;
  const int tf = lo / TN, tl_ = (hi - 1) / TN + 1;
  const int ntot = tl_ - tf;
  const int ns = PTS ? (x.whole ? 1 : 2) : p.nsplit;
  const int nb = ntot / ns, nr = ntot % ns;
  x.t0 = tf + x.split * nb + min(x.split, nr);
  x.n = nb + (x.split < nr ? 1 : 0);
}
// the next item of this CTA with at least one tile, from it (inclusive); nitems when none is left
template <bool PTS>
__device__ __forceinline__ int next_item(const Params& p, int it, int nitems, Item& x, uint32_t seqs) {
  for (; it < nitems; it += gridDim.x) {
    decode_item<PTS>(p, it, x, seqs);
    if (x.n > 0) return it;
  }
  return nitems;
}

template <bool P1, bool PTS>
// pfp_kernel (with the PFC_LL block: log-linear softmax in pfp)
__global__ void __launch_bounds__(NTHR, 1) pfp_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const int tid = threadIdx.x;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  if (p.pdl2 && (p.nsplit == 2 || p.nsplit == 3)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // [pdl2] only our combine follows
  const int wg = warp >> 2;
  const int nitems = PTS ? p.nqb * p.B * 2 + p.ksplit : p.nqb * p.B * 2 * p.nsplit;
  const int L = p.L;
  const uint32_t bar_full = sbase + OFF_BAR, bar_empty = bar_full + ST * 8;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(bar_full + 8 * s, 4);
      mbar_init(bar_empty + 8 * s, 4 * NCW);
    }
    st_shared4(sbase + OFF_ZERO, 0u);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const uint32_t seqs = sbase + OFF_SEQ;
  for (int i = tid; i < min(p.B, 64); i += NTHR) st_shared4(seqs + 4 * i, (uint32_t)p.seq_lens[i]);   // graph input
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PFC_PREGS));
    // ================================================================ producer (as pfc's, over the item sequence)
    const int P = P1 ? 1 : p.page;
    const int lane = tid & 31, wp = warp;
    const int cc = lane & 3, kr = lane >> 2;
    const uint32_t pix = sbase + OFF_PIX;      // [D+1][128] int
    const int lq = lane & 3, ldd = 2 * (lane >> 2);
    const int lkey = (lane & 7) + 8 * ((lane >> 3) & 1), lch = lane >> 4;   // this lane's ldmatrix row
    auto convert = [&](int jj) {
      const int s = jj % ST;
      const uint32_t v8 = sbase + OFF_V8 + s * 8192;
      const uint32_t vt = sbase + OFF_VT + s * VT_ST;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int k0 = 32 * wp + 16 * h;
        const int key = k0 + lkey;
        const int pc = 2 * wp + h;               // 16-B position chunk in the V^T row
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          const int ch = 2 * cp + lch;
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(v8 + key * 64 + ((ch ^ ((key >> 1) & 3)) << 4), r0, r1, r2, r3);
          const int d0 = 32 * cp + ldd, d1 = d0 + 16;
          st_shared4(vt + d0 * 128 + ((pc ^ (d0 & 7)) << 4) + 4 * lq, __byte_perm(r0, r1, 0x6420));
          st_shared4(vt + (d0 + 1) * 128 + ((pc ^ ((d0 + 1) & 7)) << 4) + 4 * lq, __byte_perm(r0, r1, 0x7531));
          st_shared4(vt + d1 * 128 + ((pc ^ (d1 & 7)) << 4) + 4 * lq, __byte_perm(r2, r3, 0x6420));
          st_shared4(vt + (d1 + 1) * 128 + ((pc ^ ((d1 + 1) & 7)) << 4) + 4 * lq, __byte_perm(r2, r3, 0x7531));
        }
      }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_full + 8 * s);
    };
    for (int i = tid; i < ST * 64; i += 128)   // V^T rows 64..71 of every stage = E4M3 1.0 (O's columns 64..71, not read); written once
      st_shared16(sbase + OFF_VT + (i >> 6) * VT_ST + 8192 + (i & 63) * 16,
                  make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
    // two cursors over (item, tile): ld = the tile whose K / V rows are gathered now, pf = PFC_D tiles ahead (its
    // page indices are fetched now)
    Item ld, pf;
    int ld_it = next_item<PTS>(p, blockIdx.x, nitems, ld, seqs), ld_j = 0;
    int pf_it = ld_it, pf_j = 0;
    pf = ld;
    auto pf_advance = [&]() {
      if (pf_it < nitems && ++pf_j == pf.n) {
        pf_it = next_item<PTS>(p, pf_it + gridDim.x, nitems, pf, seqs);
        pf_j = 0;
      }
    };
#pragma unroll
    for (int i = 0; i < PFC_D; ++i) {
      int v = 0;
      if (pf_it < nitems) {
        const int key = (pf.t0 + pf_j) * TN + wp * 32 + lane;
        if (key < pf.kv_len) v = __ldg(p.page_table + (size_t)pf.b * p.maxp + (P1 ? key : key / P));
      }
      asm volatile("st.shared.b32 [%0], %1;" ::"r"(pix + i * 512 + (wp * 32 + lane) * 4), "r"(v) : "memory");
      pf_advance();
    }
    __syncwarp();
    asm volatile("griddepcontrol.wait;" ::: "memory");   // [pdl] the front's K / V rows are gathered only after this
    int nload = 0;
    for (int J = 0; ld_it < nitems || J < nload + PFC_D; ++J) {
      if (J >= PFC_D) {
        cp_wait<PFC_D - 1>();
        __syncwarp();
        convert(J - PFC_D);
      }
      if (ld_it < nitems) {
        const int s = J % ST;
        if (J >= ST) mbar_wait(bar_empty + 8 * s, ((J / ST) - 1) & 1);
        const int tbase = (ld.t0 + ld_j) * TN;
        const uint32_t prow = pix + (J % (PFC_D + 1)) * 512;
        const uint8_t* kcb = p.kc + ld.kvh * 64;
        const uint8_t* vcb = p.vc + ld.kvh * 64;
        if (P1 && tbase + TN <= ld.kv_len) {   // lean path: 1-token pages, every key of the tile valid
          const uint8_t* kcl = kcb + cc * 16;
          const uint8_t* vcl = vcb + cc * 16;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int kk = wp * 32 + i * 8 + kr;
            int pg;
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg) : "r"(prow + kk * 4) : "memory");
            const uint32_t off = kk * 64 + ((cc ^ ((kk >> 1) & 3)) << 4);
            cp_async16(sbase + OFF_K + s * 8192 + off, kcl + (size_t)(uint32_t)pg * 128);
            cp_async16(sbase + OFF_V8 + s * 8192 + off, vcl + (size_t)(uint32_t)pg * 128);
          }
        } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int kk = wp * 32 + i * 8 + kr;
          const int key = tbase + kk;
          int pg;
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg) : "r"(prow + kk * 4) : "memory");
          const bool valid = key < ld.kv_len;
          const size_t row = P1 ? (size_t)pg : (size_t)pg * P + (key % P);
          const int sz = valid ? 16 : 0;
          const uint32_t off = kk * 64 + ((cc ^ ((kk >> 1) & 3)) << 4);
          cp_async16z(sbase + OFF_K + s * 8192 + off, valid ? kcb + row * 128 + cc * 16 : p.kc, sz);
          cp_async16z(sbase + OFF_V8 + s * 8192 + off, valid ? vcb + row * 128 + cc * 16 : p.vc, sz);
        }
        }
        // page indices of the tile PFC_D ahead (pf cursor)
        int key2 = 0;
        bool v2 = false;
        if (pf_it < nitems) {
          key2 = (pf.t0 + pf_j) * TN + wp * 32 + lane;
          v2 = key2 < pf.kv_len;
        }
        const int* pt2 = p.page_table + (size_t)(pf_it < nitems ? pf.b : 0) * p.maxp;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                     ::"r"(pix + ((J + PFC_D) % (PFC_D + 1)) * 512 + (wp * 32 + lane) * 4),
                     "l"(v2 ? pt2 + (P1 ? key2 : key2 / P) : p.page_table), "r"(v2 ? 4 : 0) : "memory");
        pf_advance();
        ++nload;
        if (++ld_j == ld.n) {
          ld_it = next_item<PTS>(p, ld_it + gridDim.x, nitems, ld, seqs);
          ld_j = 0;
        }
      }
      __syncwarp();
      cp_commit();
    }
    return;
  }

  // ================================================================ consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(PFC_CREGS));
  const int w = wg - 1;
  const int ct = tid - 128 * wg;
  const int kw = warp & 3;               // warp within the warpgroup (uniform)
  const int lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t gbuf = sbase + OFF_GATE + w * 8192 + ct * 4;   // this thread's 16 gate words, 512 B apart
  Item cur;
  int it = next_item<PTS>(p, blockIdx.x, nitems, cur, seqs);
  // this thread's gate words of item x (cp.async; qkv is final before the front kernel started)
  auto fetch_gate = [&](const Item& x) {
    const int qq = x.qs + 8 * w + g;
    if ((PTS ? x.whole : p.nsplit == 1) && qq < L) {
      const __nv_bfloat16* gp = p.qkv + ((size_t)x.b * L + qq) * 2304 + 1280 + (x.kvh * 8 + 2 * kw) * 64 + 2 * tq;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        cp_async4(gbuf + 1024 * jj, gp + 8 * jj);
        cp_async4(gbuf + 1024 * jj + 512, gp + 64 + 8 * jj);
      }
    }
    cp_commit();
  };
  // the WG's 64 Q rows (r = h * 8 + qi) of item x into Q buffer qt (cp.async 16 B, L2)
  auto fetch_q = [&](const Item& x, uint32_t qt) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int id2 = ct + 128 * i;
      const int r = id2 >> 2, cq = id2 & 3;
      const int hh = r >> 3, qi = r & 7;
      const int q2 = x.qs + 8 * w + qi;
      cp_async16z(qt + r * 64 + ((cq ^ ((r >> 1) & 3)) << 4),
                  q2 < L ? p.q8 + ((size_t)(x.b * L + q2) * 16 + x.kvh * 8 + hh) * 64 + cq * 16 : p.q8, q2 < L ? 16 : 0);
    }
    cp_commit();
  };
  if (it < nitems) fetch_gate(cur);
  asm volatile("griddepcontrol.wait;" ::: "memory");   // [pdl] q8 (the front's output) is read only after this
  int qsel = 0;
  const uint32_t qbuf0 = sbase + OFF_Q + w * 4096, qbuf1 = sbase + OFF_Q2 + w * 4096;
  if (it < nitems) {
    fetch_q(cur, qbuf0);
    cp_wait<0>();
    fence_proxy_async();
    named_bar(1 + w, 128);
  }

  float m0, m1;
  float l0f, l1f;   // this thread's FP32 row sums of P (its 32 columns of each row)
#if PFC_LL
  uint32_t H[32];
#else
  float S[64];
#endif
  float O[NO];
  uint32_t Pr[16];
  const float c = p.c;
  const uint64_t dk0 = desc_sw64(sbase + OFF_K), dv0 = desc_sw128(sbase + OFF_VT);   // + stage offsets (no carry)
  int J = 0;   // global tile index: stage J % ST, phase (J / ST) & 1
  if ((!PFC_LL || PFC_LL_RING) && it < nitems && w == NCW - 1) named_arrive(TOK, 256);   // warpgroup 0 takes the first turn
  while (it < nitems) {
    Item nxt;
    const int nit = next_item<PTS>(p, it + gridDim.x, nitems, nxt, seqs);
    if (nit < nitems) fetch_q(nxt, qsel ? qbuf0 : qbuf1);   // the next item's Q, during this item
    const int qq = cur.qs + 8 * w + g;   // this thread's query (both rows: heads 2kw, 2kw+1 of the group)
    const int seq = cur.seq, qs = cur.qs, qe = cur.qe, n = cur.n, my_t0 = cur.t0;
    const int qpos = seq + qq;
    const int h0 = cur.kvh * 8 + 2 * kw;
    const int qlo = p.window ? qpos - p.window + 1 : -2147483647;
    const uint64_t dq = desc_sw64(qsel ? qbuf1 : qbuf0);
    m0 = -INFINITY;
    m1 = -INFINITY;
    l0f = 0.f;
    l1f = 0.f;
#pragma unroll
    for (int i = 0; i < NO; ++i) O[i] = 0.f;
    const bool last_item = nit >= nitems;

    auto needs_mask = [&](int tile) -> bool {
      const int k0 = tile * TN;
      return (k0 + TN - 1 > seq + qs) || (p.window && k0 < seq + qe - p.window);
    };
#if PFC_LL
    const float ll_c8 = __half2float(__float2half_rn(8.f * p.c));   // the F16 scale the HFMA2 uses; c' = c8 / 8
    const float ll_c = 0.125f * ll_c8;
    const uint32_t ll_C8 = h2splat(ll_c8);
    auto mask = [&](int tile) { ll_mask(H, tile * TN + 2 * tq, qpos, qlo); };
    auto issue_qk = [&](int s) {
      const uint64_t dk = dk0 + (uint64_t)(s * (8192 >> 4));
      wgmma_qk16(H, dq, dk, 0);
      wgmma_qk16(H, dq + 2, dk + 2, 1);
    };
    auto issue_pv = [&](int s) {
      const uint64_t dv = dv0 + (uint64_t)(s * (VT_ST >> 4));
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_pv8(O, &Pr[4 * kk], dv + (uint64_t)(2 * kk));
    };
    // integer running bias m = max over tiles of ceil(c' rowmax - 0.625): O and the ones-column sums rescale by exact 2^-k
    auto new_max = [&]() {
      float y0, y1;
      ll_rowmax(H, y0, y1);
      const float n0 = fmaxf(m0, ceilf(fmaf(y0, ll_c, -0.625f))), n1 = fmaxf(m1, ceilf(fmaf(y1, ll_c, -0.625f)));
      if (__any_sync(0xffffffffu, n0 != m0 || n1 != m1)) {
        const int d0 = (m0 == -INFINITY || n0 == m0) ? 0 : max((int)(m0 - n0), -126);
        const int d1 = (m1 == -INFINITY || n1 == m1) ? 0 : max((int)(m1 - n1), -126);
        const float sc0 = __int_as_float((127 + d0) << 23), sc1 = __int_as_float((127 + d1) << 23);
#pragma unroll
        for (int jj = 0; jj < NO / 4; ++jj) {
          O[4 * jj] *= sc0;
          O[4 * jj + 1] *= sc0;
          O[4 * jj + 2] *= sc1;
          O[4 * jj + 3] *= sc1;
        }
      }
      m0 = n0;
      m1 = n1;
    };
    auto release = [&](int s) {
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_empty + 8 * s);
    };
    auto turn = [&](bool last, int sv) {   // P's E4M3 codes (PVT: + this tile's P V)
      if (PFC_LL_RING) named_bar(TOK + w, 256);
      ll_exp_pack(H, Pr, ll_C8, m0, m1);
      if (PFC_LL_RING && !(last && w == NCW - 1)) named_arrive(TOK + (w + 1) % NCW, 256);
      if (true) {
        wg_fence();
        issue_pv(sv);
        wg_commit();
      }
    };
#else
    auto mask = [&](int tile) {
      const int kb = tile * TN + 2 * tq;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = kb + 8 * j + e;
          if (key > qpos || key < qlo) {
            S[4 * j + e] = -INFINITY;
            S[4 * j + 2 + e] = -INFINITY;
          }
        }
      }
    };
    auto issue_qk = [&](int s) {
      const uint64_t dk = dk0 + (uint64_t)(s * (8192 >> 4));
      wgmma_qk(S, dq, dk, 0);
      wgmma_qk(S, dq + 2, dk + 2, 1);
    };
    auto issue_pv = [&](int s) {
      const uint64_t dv = dv0 + (uint64_t)(s * (VT_ST >> 4));
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_pv8(O, &Pr[4 * kk], dv + (uint64_t)(2 * kk));
    };
    auto new_max = [&]() {
      float a[4], bq[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        a[j] = fmaxf(S[4 * j], S[4 * j + 1]);
        bq[j] = fmaxf(S[4 * j + 2], S[4 * j + 3]);
      }
#pragma unroll
      for (int j = 4; j < 16; ++j) {
        a[j & 3] = fmaxf(a[j & 3], fmaxf(S[4 * j], S[4 * j + 1]));
        bq[j & 3] = fmaxf(bq[j & 3], fmaxf(S[4 * j + 2], S[4 * j + 3]));
      }
      float x0 = fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])), x1 = fmaxf(fmaxf(bq[0], bq[1]), fmaxf(bq[2], bq[3]));
      // both rows' quad maxima in one f16x2 shuffle per round (2 shfl instead of 4): the scaled maxima x c are
      // rounded to F16 (cvt.rn: within 2^-6 log2 units of the row max at |x c| < 32, so the row max maps to
      // P in [2^7.98, 2^8.02], never near E4M3's 448)
      uint32_t hm;
      asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(hm) : "f"(x1 * c), "f"(x0 * c));
      {
        uint32_t o = __shfl_xor_sync(0xffffffffu, hm, 1);
        asm("max.f16x2 %0, %0, %1;" : "+r"(hm) : "r"(o));
        o = __shfl_xor_sync(0xffffffffu, hm, 2);
        asm("max.f16x2 %0, %0, %1;" : "+r"(hm) : "r"(o));
      }
      float y0, y1;
      asm("{\n.reg .f16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.f32.f16 %0, lo;\ncvt.f32.f16 %1, hi;\n}\n" : "=f"(y0), "=f"(y1) : "r"(hm));
      const float n0 = fmaxf(m0, y0), n1 = fmaxf(m1, y1);
      if (__any_sync(0xffffffffu, n0 != m0 || n1 != m1)) {
        const float sc0 = n0 == m0 ? 1.f : ex2(m0 - n0), sc1 = n1 == m1 ? 1.f : ex2(m1 - n1);
        l0f *= sc0;
        l1f *= sc1;
#pragma unroll
        for (int jj = 0; jj < NO / 4; ++jj) {
          O[4 * jj] *= sc0;
          O[4 * jj + 1] *= sc0;
          O[4 * jj + 2] *= sc1;
          O[4 * jj + 3] *= sc1;
        }
      }
      m0 = n0;
      m1 = n1;
    };
    auto turn = [&](bool last, int sv) {   // this warpgroup's exponentials + packing + P V, in its turn
#if PFC_PRESCALE
      {
        const float b0 = m0 == -INFINITY ? 0.f : m0 - 8.f, b1 = m1 == -INFINITY ? 0.f : m1 - 8.f;
#pragma unroll
        for (int i = 0; i < 64; ++i) S[i] = fmaf(S[i], c, (i & 2) ? -b1 : -b0);
        PFC_PIN64(S);
      }
      named_bar(TOK + w, 256);
      {
        uint32_t z;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(z) : "r"(sbase + OFF_ZERO) : "memory");
#pragma unroll
        for (int i = 0; i < 64; ++i) S[i] = ex2_dep(S[i], z);
      }
#else
      named_bar(TOK + w, 256);
      float b0 = m0 == -INFINITY ? 0.f : m0 - 8.f, b1 = m1 == -INFINITY ? 0.f : m1 - 8.f;
      float z;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(z) : "r"(sbase + OFF_ZERO) : "memory");
      b0 += z;
      b1 += z;
#pragma unroll
      for (int i = 0; i < 64; ++i) S[i] = ex2(fmaf(S[i], c, (i & 2) ? -b1 : -b0));
#endif
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const float* x = &S[16 * kk];
        Pr[4 * kk + 0] = pk8(x[0], x[1], x[4], x[5]);
        Pr[4 * kk + 1] = pk8(x[2], x[3], x[6], x[7]);
        Pr[4 * kk + 2] = pk8(x[8], x[9], x[12], x[13]);
        Pr[4 * kk + 3] = pk8(x[10], x[11], x[14], x[15]);
      }
      if (!(last && w == NCW - 1)) named_arrive(TOK + (w + 1) % NCW, 256);
#if !PFC_ONES
      rowsum_p(S, l0f, l1f);   // this tile's row sums
#endif
      wg_fence();
      issue_pv(sv);                // O += P_j V_j (PVT: issued at the end of the turn)
      wg_commit();
    };
    auto release = [&](int s) {
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_empty + 8 * s);
    };

#endif  // PFC_LL

    // ---- tile 0 of the item
    {
      const int s = J % ST;
      mbar_wait(bar_full + 8 * s, (J / ST) & 1);
      wg_fence();
      issue_qk(s);
      wg_commit();
      wg_wait<0>();
      if (needs_mask(my_t0)) mask(my_t0);
      new_max();
      turn(last_item && n == 1, s);
    }
    int sp = J % ST;
    ++J;
    for (int j = 1; j < n; ++j, ++J) {
      const int s = J % ST;
      mbar_wait(bar_full + 8 * s, (J / ST) & 1);
      wg_fence();
      issue_qk(s);                 // S = Q K_j^T
      wg_commit();
      wg_wait<0>();                // both done: S ready, Pr and O free
      release(sp);
      if (needs_mask(my_t0 + j)) mask(my_t0 + j);
      new_max();
      turn(last_item && j == n - 1, s);
      sp = s;
    }
    wg_wait<0>();
    release(sp);
    // ---- epilogue of the item
#if PFC_ONES
    // the row sums of the E4M3 P the P V wgmma used: accumulator columns 64..71 (V^T rows of ones)
    const float l0 = O[32], l1 = O[34];
    (void)l0f; (void)l1f;
#else
    float l0 = l0f, l1 = l1f;   // the FP32 row sums: the four threads of the row (32 columns each)
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#endif
    const bool valid = qq < L;
    const size_t token = (size_t)cur.b * L + qq;
    if (PTS ? cur.whole : p.nsplit == 1) {
      const float i0 = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1 = l1 > 0.f ? __frcp_rn(l1) : 0.f;
      float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          O[4 * jj + e] = bf16r(O[4 * jj + e] * i0);
          O[4 * jj + 2 + e] = bf16r(O[4 * jj + 2 + e] * i1);
          ss0 += O[4 * jj + e] * O[4 * jj + e];
          ss1 += O[4 * jj + 2 + e] * O[4 * jj + 2 + e];
        }
      }
      ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
      ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
      ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
      ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
      const float r0 = rsqrtf(ss0 * (1.f / 64.f) + 1e-5f), r1 = rsqrtf(ss1 * (1.f / 64.f) + 1e-5f);
      if (nit < nitems) cp_wait<1>(); else cp_wait<0>();   // the gate words (the next Q may still be in flight)
      if (valid) {
        __nv_bfloat16* op = p.out + token * 1024;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const int d = 8 * jj + 2 * tq;
          const uint32_t gw0 = ld_shared4(gbuf + 1024 * jj), gw1 = ld_shared4(gbuf + 1024 * jj + 512);
          const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw0);
          const __nv_bfloat162 g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw1);
          const float2 f0 = __bfloat1622float2(g0), f1 = __bfloat1622float2(g1);
          const float y00 = O[4 * jj] * r0 * gate_sig(f0.x);
          const float y01 = O[4 * jj + 1] * r0 * gate_sig(f0.y);
          const float y10 = O[4 * jj + 2] * r1 * gate_sig(f1.x);
          const float y11 = O[4 * jj + 3] * r1 * gate_sig(f1.y);
          *reinterpret_cast<__nv_bfloat162*>(op + h0 * 64 + d) = __floats2bfloat162_rn(y00, y01);
          *reinterpret_cast<__nv_bfloat162*>(op + (h0 + 1) * 64 + d) = __floats2bfloat162_rn(y10, y11);
        }
      }
    } else if (valid) {
      const size_t R = (size_t)p.T * 16;
      float* o0 = p.ws_o + ((size_t)cur.split * R + token * 16 + h0) * 64;
      float* o1 = o0 + 64;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int d = 8 * jj + 2 * tq;
        *reinterpret_cast<float2*>(o0 + d) = make_float2(O[4 * jj], O[4 * jj + 1]);
        *reinterpret_cast<float2*>(o1 + d) = make_float2(O[4 * jj + 2], O[4 * jj + 3]);
      }
      if (tq == 0) {
        float* ml = p.ws_ml + ((size_t)cur.split * R + token * 16 + h0) * 2;
        ml[0] = m0 == -INFINITY ? -INFINITY : m0 - 8.f;   // the bias P was taken against
        ml[1] = l0;
        ml[2] = m1 == -INFINITY ? -INFINITY : m1 - 8.f;
        ml[3] = l1;
      }
    }
    if (nit >= nitems) break;
    // ---- next item: its gate words now (this item's were read above), then its Q buffer (prefetched)
    __syncwarp();
    fetch_gate(nxt);
    cp_wait<1>();                  // the next item's Q tile (its gate may still be in flight)
    fence_proxy_async();
    named_bar(1 + w, 128);
    qsel ^= 1;
    it = nit;
    cur = nxt;
  }
}

// merge of exactly 2 key splits + RMSNorm x sigmoid(gate): every load issued up front (one L2 round trip per row)
__global__ void __launch_bounds__(256) pfc_combine2(Params p) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int R = p.T * 16;
  const int token = row >> 4, h = row & 15;
  // [pdl2] the gate (qkv, final before the front kernel started) before the wait, coherent; partials after it
  unsigned int graw = 0u;
  if (row < R) graw = __ldcg(reinterpret_cast<const unsigned int*>(p.qkv + (size_t)token * 2304 + 1280 + h * 64 + 2 * lane));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (row >= R) return;
  const float2 ml0 = __ldcg(reinterpret_cast<const float2*>(p.ws_ml) + row);
  const float2 ml1 = __ldcg(reinterpret_cast<const float2*>(p.ws_ml) + R + row);
  const float2 o0 = __ldcg(reinterpret_cast<const float2*>(p.ws_o + (size_t)row * 64) + lane);
  const float2 o1 = __ldcg(reinterpret_cast<const float2*>(p.ws_o + ((size_t)R + row) * 64) + lane);
  __nv_bfloat162 g2;
  *reinterpret_cast<unsigned int*>(&g2) = graw;
  const float M = fmaxf(fmaxf(-INFINITY, ml0.x), ml1.x);
  const float w0 = ml0.x == -INFINITY ? 0.f : ex2(ml0.x - M), w1 = ml1.x == -INFINITY ? 0.f : ex2(ml1.x - M);
  float lsum = 0.f, a = 0.f, bq = 0.f;
  lsum += w0 * ml0.y;
  a += w0 * o0.x;
  bq += w0 * o0.y;
  lsum += w1 * ml1.y;
  a += w1 * o1.x;
  bq += w1 * o1.y;
  const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
  const float y0 = bf16r(a * inv), y1 = bf16r(bq * inv);
  float ss = y0 * y0 + y1 * y1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float2 gg = __bfloat1622float2(g2);
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)token * 1024 + h * 64 + 2 * lane) =
      __floats2bfloat162_rn(y0 * r * gate_sig(gg.x), y1 * r * gate_sig(gg.y));
}

// merge of the 2 pieces of the split units 0 .. ksplit-1 (small tail split, nbig = 1) + RMSNorm x sigmoid(gate):
// as pfc_combine2, over those units' QB x 8 rows each (blockIdx = unit x QB + 8-row group)
__global__ void __launch_bounds__(256) pfc_combine2k(Params p) {
  const int u = blockIdx.x / QB, r = (blockIdx.x % QB) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int R = p.T * 16;
  int idx = u;
  const int kvh = idx & 1;
  idx >>= 1;
  const int b = idx % p.B;
  idx /= p.B;
  const int q = (p.nqb - 1 - idx) * QB + (r >> 3);
  const int h = kvh * 8 + (r & 7);
  const bool valid = q < p.L;
  const int token = b * p.L + q;
  const int row = token * 16 + h;
  unsigned int graw = 0u;   // [pdl2] the gate (final before the front kernel started) before the wait
  if (valid) graw = __ldcg(reinterpret_cast<const unsigned int*>(p.qkv + (size_t)token * 2304 + 1280 + h * 64 + 2 * lane));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!valid) return;
  const float2 ml0 = __ldcg(reinterpret_cast<const float2*>(p.ws_ml) + row);
  const float2 ml1 = __ldcg(reinterpret_cast<const float2*>(p.ws_ml) + R + row);
  const float2 o0 = __ldcg(reinterpret_cast<const float2*>(p.ws_o + (size_t)row * 64) + lane);
  const float2 o1 = __ldcg(reinterpret_cast<const float2*>(p.ws_o + ((size_t)R + row) * 64) + lane);
  __nv_bfloat162 g2;
  *reinterpret_cast<unsigned int*>(&g2) = graw;
  const float M = fmaxf(fmaxf(-INFINITY, ml0.x), ml1.x);
  const float w0 = ml0.x == -INFINITY ? 0.f : ex2(ml0.x - M), w1 = ml1.x == -INFINITY ? 0.f : ex2(ml1.x - M);
  float lsum = 0.f, a = 0.f, bq = 0.f;
  lsum += w0 * ml0.y;
  a += w0 * o0.x;
  bq += w0 * o0.y;
  lsum += w1 * ml1.y;
  a += w1 * o1.x;
  bq += w1 * o1.y;
  const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
  const float y0 = bf16r(a * inv), y1 = bf16r(bq * inv);
  float ss = y0 * y0 + y1 * y1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float2 gg = __bfloat1622float2(g2);
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)token * 1024 + h * 64 + 2 * lane) =
      __floats2bfloat162_rn(y0 * rr * gate_sig(gg.x), y1 * rr * gate_sig(gg.y));
}

// merge of exactly 3 key splits + RMSNorm x sigmoid(gate): as pfc_combine2 (every load issued up front)
__global__ void __launch_bounds__(256) pfc_combine3(Params p) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int R = p.T * 16;
  const int token = row >> 4, h = row & 15;
  // [pdl2] the gate (qkv, final before the front kernel started) before the wait, coherent; partials after it
  unsigned int graw = 0u;
  if (row < R) graw = __ldcg(reinterpret_cast<const unsigned int*>(p.qkv + (size_t)token * 2304 + 1280 + h * 64 + 2 * lane));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (row >= R) return;
  float2 ml[3], o[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    ml[k] = __ldcg(reinterpret_cast<const float2*>(p.ws_ml) + (size_t)k * R + row);
    o[k] = __ldcg(reinterpret_cast<const float2*>(p.ws_o + ((size_t)k * R + row) * 64) + lane);
  }
  __nv_bfloat162 g2;
  *reinterpret_cast<unsigned int*>(&g2) = graw;
  float M = -INFINITY;
#pragma unroll
  for (int k = 0; k < 3; ++k) M = fmaxf(M, ml[k].x);
  float lsum = 0.f, a = 0.f, bq = 0.f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const float wk = ml[k].x == -INFINITY ? 0.f : ex2(ml[k].x - M);
    lsum += wk * ml[k].y;
    a += wk * o[k].x;
    bq += wk * o[k].y;
  }
  const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
  const float y0 = bf16r(a * inv), y1 = bf16r(bq * inv);
  float ss = y0 * y0 + y1 * y1;
#pragma unroll
  for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float2 gg = __bfloat1622float2(g2);
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)token * 1024 + h * 64 + 2 * lane) =
      __floats2bfloat162_rn(y0 * r * gate_sig(gg.x), y1 * r * gate_sig(gg.y));
}

// merge of the key splits + RMSNorm x sigmoid(gate): one warp per (token, head) row, 2 dims per lane
__global__ void __launch_bounds__(256) pfc_combine(Params p) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int R = p.T * 16;
  if (row >= R) return;
  float M = -INFINITY;
  for (int s = 0; s < p.nsplit; ++s) M = fmaxf(M, p.ws_ml[((size_t)s * R + row) * 2]);
  float lsum = 0.f, a = 0.f, bq = 0.f;
  for (int s = 0; s < p.nsplit; ++s) {
    const float ms = p.ws_ml[((size_t)s * R + row) * 2];
    const float ls = p.ws_ml[((size_t)s * R + row) * 2 + 1];
    const float wgt = ms == -INFINITY ? 0.f : ex2(ms - M);
    lsum += wgt * ls;
    const float2 o = *reinterpret_cast<const float2*>(p.ws_o + ((size_t)s * R + row) * 64 + 2 * lane);
    a += wgt * o.x;
    bq += wgt * o.y;
  }
  const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
  const float y0 = bf16r(a * inv), y1 = bf16r(bq * inv);
  float ss = y0 * y0 + y1 * y1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const int token = row >> 4, h = row & 15;
  const float2 gg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)token * 2304 + 1280 + h * 64 + 2 * lane));
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)token * 1024 + h * 64 + 2 * lane) =
      __floats2bfloat162_rn(y0 * r * gate_sig(gg.x), y1 * r * gate_sig(gg.y));
}

}  // namespace pfc

void pfc_relayout_run(torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens,
                      torch::Tensor rl, int64_t B, int64_t L) {   // mode 0: the cached prefix's whole tiles
  pfc::Params p = {};
  p.kc = reinterpret_cast<const uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<const uint8_t*>(vc.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.rl = reinterpret_cast<const uint8_t*>(rl.data_ptr());
  p.B = (int)B;
  p.L = (int)L;
  p.maxp = (int)page_table.size(1);
  p.rl_tiles = (int)((page_table.size(1) + pfc::TN - 1) / pfc::TN);
  p.pdl = 0;
  TORCH_CHECK(rl.numel() >= (int64_t)p.B * 2 * p.rl_tiles * pfc::RL_TILE, "PFC_RL: relayout buffer too small");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(pfc::pfc_relayout, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_RL);
    attr = true;
  }
  pfc::pfc_relayout<<<dim3(p.rl_tiles, 2, p.B), 128, pfc::SMEM_RL, at::cuda::getCurrentCUDAStream()>>>(p);
}

void pfc_run(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens,
             torch::Tensor qkv, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_ml, int64_t B, int64_t L,
             int64_t window, int64_t page, int64_t nsplit, double c, int64_t pp, torch::Tensor rl) {
  pfc::Params p;
  p.rl = reinterpret_cast<const uint8_t*>(rl.data_ptr());
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.kc = reinterpret_cast<const uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<const uint8_t*>(vc.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_o = ws_o.data_ptr<float>();
  p.ws_ml = ws_ml.data_ptr<float>();
  p.B = (int)B;
  p.L = (int)L;
  p.window = (int)window;
  p.page = (int)page;
  p.maxp = (int)page_table.size(1);
  p.nsplit = (int)nsplit;
  p.nqb = (int)((L + pfc::QB - 1) / pfc::QB);
  p.T = (int)(B * L);
  p.c = (float)c;
  p.pdl = (pp >> 9) & 1;   // [pdl] programmatic launch after the front kernel
  p.pdl2 = (pp >> 11) & 1;   // [pdl2] combine launched programmatically after the attention kernel
  p.sfr = (int)((pp >> 32) & 0xFFFF);   // pfc's small tail split (pfp: always 0)
  p.ksplit = (int)((pp >> 48) & 0xFFF);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(pfc::pfc_kernel<true, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFC);
    cudaFuncSetAttribute(pfc::pfc_kernel<true, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFC);
    cudaFuncSetAttribute(pfc::pfc_kernel<true, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFC);
    cudaFuncSetAttribute(pfc::pfc_kernel<true, true, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFC);
    cudaFuncSetAttribute(pfc::pfc_kernel<true, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFC);
#if PFC_FULL_PVT
    cudaFuncSetAttribute(pfc::pfc_kernel<true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFC);
    cudaFuncSetAttribute(pfc::pfc_kernel<true, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFC);
    cudaFuncSetAttribute(pfc::pfc_kernel<true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFC);
#endif
    cudaFuncSetAttribute(pfc::pfp_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFP);
    cudaFuncSetAttribute(pfc::pfp_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pfc::SMEM_PFP);
    attr = true;
  }
  const int persist = (int)((pp >> 13) & 1);   // pfp: min(items, 132) CTAs walking the items
  const bool rev = (pp >> 15) & 1;   // pfc: tiles last to first
#if PFC_FULL_PVT
  const bool fpvt = !p.window && ((pp >> 17) & 1);   // pfc on full layers: each tile's P V issued at the end of its turn
#endif
  TORCH_CHECK(p.sfr == 0 || (!persist && p.nsplit >= 2), "a small tail split needs pfc and >= 2 splits");
  TORCH_CHECK(p.page == 1, "pfc / pfp: 1-token pages only (64-token pages take FA3)");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  p.rl_tiles = (int)((page_table.size(1) * p.page + pfc::TN - 1) / pfc::TN);
#if PFC_RL
  TORCH_CHECK(!p.window && !((pp >> 13) & 1), "PFC_RL: full layers, pfc only");
  TORCH_CHECK(rl.numel() >= (int64_t)p.B * 2 * p.rl_tiles * pfc::RL_TILE, "PFC_RL: relayout buffer too small");
  {   // pp bit 19: the prefix tiles were laid out beside the qkv GEMM (pfc_relayout_run mode 0): only the new rows' here
    pfc::Params q = p;
    q.pdl = ((pp >> 19) & 1) ? 1 : 2;
    const int gx = q.pdl == 1 ? (int)((p.L + pfc::TN - 1) / pfc::TN) + 1 : p.rl_tiles;
    pfc::pfc_relayout<<<dim3(gx, 2, p.B), 128, pfc::SMEM_RL, st>>>(q);
  }
#endif
  const int nitems = (persist && p.ksplit) ? p.nqb * p.B * 2 + p.ksplit : p.nqb * p.B * 2 * p.nsplit;
  TORCH_CHECK(!persist || p.ksplit == 0 || (p.nsplit == 2 && 2 * p.ksplit <= 132), "pfp tail split: halves only");
  if (p.sfr && p.ksplit == 0) p.ksplit = nitems / p.nsplit;   // 0: every unit has a small tail
  TORCH_CHECK(p.sfr == 0 || p.nsplit == 2 || p.ksplit == nitems / p.nsplit, "partial tails: one big piece only");
  const int grid = persist ? std::min(nitems, 132) : p.sfr ? (nitems / p.nsplit) * (p.nsplit - 1) + p.ksplit : nitems;
  {   // [pdl] programmatic dependent launch after the front kernel (griddepcontrol.wait in every thread)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(pfc::NTHR);
    cfg.dynamicSmemBytes = persist ? pfc::SMEM_PFP : pfc::SMEM_PFC;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = p.pdl ? 1 : 0;
    cudaError_t e = persist ? (p.ksplit ? cudaLaunchKernelEx(&cfg, pfc::pfp_kernel<true, true>, p)
                                        : cudaLaunchKernelEx(&cfg, pfc::pfp_kernel<true, false>, p))
#if PFC_FULL_PVT
                            : fpvt ? (p.sfr ? (rev ? cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, true, true, true>, p)
                                                   : cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, true, false, true>, p))
                                            : rev ? cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, false, true, true>, p)
                                                  : cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, false, false, true>, p))
#endif
                            : (p.sfr ? (rev ? cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, true, true, false>, p)
                                            : cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, true, false, false>, p))
                                     : rev ? cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, false, true, false>, p)
                                     : p.window ? cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, false, false, true>, p)
                                                : cudaLaunchKernelEx(&cfg, pfc::pfc_kernel<true, false, false, false>, p));
    TORCH_CHECK(e == cudaSuccess, "pfc launch: ", cudaGetErrorString(e));
  }
  if (p.nsplit == 2 || p.nsplit == 3) {   // [pdl2] programmatic launch after the attention kernel (waits before reading partials)
    cudaLaunchConfig_t cfg = {};
    const bool k2 = (p.sfr || (persist && p.ksplit)) && p.nsplit == 2;   // the split units' rows only
    cfg.gridDim = dim3(k2 ? p.ksplit * pfc::QB : (p.T * 16 + 7) / 8);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = p.pdl2 ? 1 : 0;
    cudaError_t e = k2 ? cudaLaunchKernelEx(&cfg, pfc::pfc_combine2k, p)
                  : p.nsplit == 2 ? cudaLaunchKernelEx(&cfg, pfc::pfc_combine2, p)
                                  : cudaLaunchKernelEx(&cfg, pfc::pfc_combine3, p);
    TORCH_CHECK(e == cudaSuccess, "pfc combine launch: ", cudaGetErrorString(e));
  }
  else if (p.nsplit > 1) pfc::pfc_combine<<<(p.T * 16 + 7) / 8, 256, 0, st>>>(p);
}
'''
_FA8_FLAGS = ["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr"]
_FA8_PFC_DECL = ("void pfc_run(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, "
                   "torch::Tensor seq_lens, torch::Tensor qkv, torch::Tensor out, torch::Tensor ws_o, "
                   "torch::Tensor ws_ml, int64_t B, int64_t L, int64_t window, int64_t page, int64_t nsplit, double c, "
                   "int64_t pp, torch::Tensor rl);\n"
                 "void pfc_relayout_run(torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, "
                 "torch::Tensor rl, int64_t B, int64_t L);")
_FA8_PERSIST_MIN_UNITS = 300   # sliding layers with more (q block of 24, KV head) units run pfp (16K sliding: 1366)
# Variants: _FA8_PFC_SRC is compiled once per variant, with that variant's macro switches (their comment is at
# the top of _FA8_PFC_SRC; no switch = the seed's kernel). routes.attn_route picks the variant per cell; a variant
# whose build failed falls back to the seed's. Each variant is the code of the earlier version that measured fastest
# on its cells:
_FA8_VARIANTS = {
    # the seed kernel: t1s, t4s, f0 (the other variants measured within noise of it there) and the tests
    "seed": [],
    # ones-column row sums: f32s, f32f, f64f; plus the full-layer
    # PVT launch (pp bit 17), set only for t4f (B >= 2 full layers)
    "ones": ["-DPFC_ONES=1", "-DPFC_FULL_PVT=1"],
    # the prescale stack (without its lazy row max): t1f and the other B = 1 full layers below 8192
    # tokens. Its earlier version had PFC_LAZY=1 (a lazy row max, P = 2^(8 - PFC_HEAD) = 16 at the row max): it
    # measured a loss (t1f 1.007x vs 1.026x without it, two paired runs each here; 0.993x in an earlier run) and may read as
    # lower precision, so it is off; -DPFC_LAZY=1 brings it back.
    "t1f": ["-DPFC_ONES=1", "-DPFC_FULL_PVT=1", "-DPFC_PRESCALE=1", "-DPFC_LAZY=0", "-DPFC_HEAD=4"],
    # FP16 QK^T + log-linear exp2 to the E4M3 code (PFC_LL), with the ones-column row sums
    "ll": ["-DPFC_ONES=1", "-DPFC_FULL_PVT=1", "-DPFC_LL=1", "-DPFC_LL_RING=0"],
    # the same with the warpgroups' turn ring kept: the PVT order (full layers at batch >= 2, sliding pfc)
    # ll + PFC_RL (per-call K / V^T tile images, one-thread bulk-copy producer)
    "llrl": ["-DPFC_ONES=1", "-DPFC_FULL_PVT=1", "-DPFC_LL=1", "-DPFC_LL_RING=0", "-DPFC_RL=1", "-DPFC_LLZ=1", "-DPFC_LLO16=1", "-DPFC_QKF=1"],
    "llrl4": ["-DPFC_ONES=1", "-DPFC_FULL_PVT=1", "-DPFC_LL=1", "-DPFC_LL_RING=0", "-DPFC_RL=1", "-DPFC_NCW=4", "-DPFC_LLZ=1", "-DPFC_LLO16=1", "-DPFC_QKF=1"],
    "llr": ["-DPFC_ONES=1", "-DPFC_FULL_PVT=1", "-DPFC_LL=1", "-DPFC_LL_RING=1"],
}
_FA8_RL_VARIANTS = ("llrl", "llrl4")
_FA8_LLZ = ("llrl", "llrl4")   # PFC_LLZ variants (q8 carries the softmax scale)
_FA8_QB = {"llrl4": 32}   # queries per CTA of a variant (default 24)
_FA8_BUILDS = {v: {"ext": None, "err": None, "thread": None, "s": None} for v in _FA8_VARIANTS}


def _fa8_build_pfc(var):
    """Compile variant var of the pfc extension (load_inline, ~40 s each); runs on a thread _fa8_start_build starts."""
    box = _FA8_BUILDS[var]
    try:
        from torch.utils.cpp_extension import load_inline
        import hashlib
        t0 = time.perf_counter()
        flags = _FA8_VARIANTS[var]
        name = f"prefill_attn_pfc_{var}_" + hashlib.sha1((_FA8_PFC_SRC + " ".join(flags)).encode()).hexdigest()[:10]
        box["ext"] = load_inline(name=name, cpp_sources=_FA8_PFC_DECL, cuda_sources=_FA8_PFC_SRC,
                                 functions=["pfc_run", "pfc_relayout_run"], extra_cuda_cflags=_FA8_FLAGS + flags,
                                 extra_cflags=["-O3", "-std=c++20"], verbose=False)
        box["s"] = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        box["err"] = e


def _fa8_start_build():
    for var in _FA8_VARIANTS:
        build_start(_FA8_BUILDS[var], lambda v=var: _fa8_build_pfc(v), f"prefill_attn_build_{var}")


def _fa8_nsplit(cfg, cap, qb=24):
    """Key splits per (q block of 24 queries, KV head) from the shapes: fill the 132 SMs in whole waves; 1 when there
    are enough blocks (cap = the page table's capacity in tokens, an upper bound of every request's keys)."""
    nqb = (cfg["q_len"] + qb - 1) // qb
    units = cfg["batch"] * nqb * 2
    if units >= 2 * 132:
        return 1
    keys = min(cap, cfg["window"] + 16) if cfg["window"] else cap
    tiles = max(1, keys // 128)
    best, bs = None, 1
    for s in range(1, 9):
        if s > tiles:
            break
        waves = -(-(units * s) // 132)
        t = waves * (-(-tiles // s)) + (s if s > 1 else 0)
        if best is None or t < best:
            best, bs = t, s
    return bs


_ASP_SPLIT = {}            # (batch, q_len, cap) -> (nsplit, frac in 1/65536): shape-only, computed once per shape
_ASP_OVH = 3.0             # a CTA's prologue + epilogue in 128-key tile times (3-WG pfc tile ~1.15 us)


def _asp_sim(lens, sms=132):
    """Makespan (tile times) of CTAs dispatched in order to the earliest free SM, as the hardware does."""
    import heapq
    h = [0.0] * sms
    for x in lens:
        heapq.heappush(h, heapq.heappop(h) + x + _ASP_OVH)
    return max(h)


def _asp_split(cfg, cap, qb=24, tile_s=1.15e-6):
    """(nsplit, frac, K) for a full layer with 1-token pages, from the shapes only (cap = the page table's capacity in
    tokens, an upper bound of every request's keys; the model assumes every request at cap - q_len cached keys):
    equal splits (frac 0) or nbig equal big pieces + one small tail of floor(ntot * frac) tiles per unit,
    whichever the in-order dispatch model finishes first (a combine costs its partials' bytes at ~3.5 TB/s + 2 us)."""
    key = (cfg["batch"], cfg["q_len"], cap, qb, tile_s)
    if key in _ASP_SPLIT:
        return _ASP_SPLIT[key]
    B, L = cfg["batch"], cfg["q_len"]
    nqb = (L + qb - 1) // qb
    units = []
    for i in range(B * nqb * 2):
        q = nqb - 1 - (i >> 1) // B
        units.append(max(1, -(-(cap - L + min(q * qb + qb, L)) // 128)))
    cmb = (B * L * 16 * 784 / 3.5e12 + 2e-6) / tile_s
    s0 = _fa8_nsplit(cfg, cap, qb)
    lens = []
    for u in units:
        lens += [u // s0 + (1 if k < u % s0 else 0) for k in range(s0)]
    best = (_asp_sim(lens) + (0.0 if s0 == 1 else cmb * (1.0 if s0 == 2 else 1.4)), s0, 0)
    tbest, cand = best[0], None
    U = len(units)
    if U <= 2048:
        for nbig in (1, 2):
            for kq in ((1, 2, 3, 4, 5, 6, 8) if nbig == 1 else (8,)):   # K = U * kq / 8 split units
                K = (U * kq + 7) // 8
                for f in range(1, 16 if kq == 8 else 41):
                    fr = f * (0.01 if kq == 8 else 0.0125)
                    big, small = [], []
                    for i, u in enumerate(units):
                        ns = int(u * fr) if i < K else 0
                        nb, nr = (u - ns) // nbig, (u - ns) % nbig
                        big += [nb + (1 if k < nr else 0) for k in range(nbig)]
                        if i < K:
                            small.append(ns)
                    t = _asp_sim(big + small) + cmb * (K / U if nbig == 1 else 1.4)
                    if t < tbest:
                        tbest, cand = t, (t, nbig + 1, int(round(fr * 65536)), K)
    if cand is not None and tbest < best[0] * 0.995:   # only for a clear modelled gain
        best = cand
    else:
        best = best + (0,)
    _ASP_SPLIT[key] = best[1:]
    return best[1:]


def _asp_long_full(cfg, cap, qb=24):
    """Full layers with >= 32768 keys of capacity whose (q block, KV head) units fill >= 2 waves (the 16K chunks):
    pfc walks the tiles last to first there (FA3's order)."""
    return (not cfg["window"] and cap >= 32768
            and cfg["batch"] * ((cfg["q_len"] + qb - 1) // qb) * 2 >= 2 * 132)


def _fa8_use_pfc(cfg):
    """pfc on every layer with 1-token pages (all scored shapes and the 1-token-page tests); 64-token pages -> FA3."""
    return cfg["page_size"] == 1


def _fa8_persist(cfg):
    """pfp (the persistent form) on sliding layers with more than _FA8_PERSIST_MIN_UNITS (q block, KV head) units
    (16384 queries: 1366 units of ~17 tiles each); slower than pfc on full layers and no faster on sliding layers of
    753 or 3012 tokens."""
    return bool(cfg["window"]) and cfg["batch"] * ((cfg["q_len"] + 23) // 24) * 2 > _FA8_PERSIST_MIN_UNITS


def _asp_pfp_tail(cfg):
    """pfp's tail split (nsplit, R): R = U mod 132 units left for pfp's last round (U = (q block, KV head) units); when
    0 < R <= 66 the first R units (the latest q blocks) run as two key halves, so no CTA's last round holds more than
    half a unit. Shape-only. Both halves of each split unit hold tiles: its q block ends at >= 256 queries and the
    window spans >= 2 tiles (so every key range of such a unit covers >= 2 tiles)."""
    B, L, W = cfg["batch"], cfg["q_len"], cfg["window"]
    nqb = (L + 23) // 24
    U = B * nqb * 2
    R = U % 132
    if U <= 132 or not 0 < R <= 66 or W < 256:
        return 1, 0
    qb_min = nqb - 1 - (R - 1) // (2 * B)   # the earliest q block among the split units
    if min(qb_min * 24 + 24, L) < 256:
        return 1, 0
    return 2, R


def _fa8_fa3_stage(data, state, qkv):
    """Route attn_fa3 (64-token pages, or the pfc build failed): the fused front, then FA3 + the norm x gate on its
    E4M3 q."""
    return _attn_fa3(data, state, qkv, _attn_front(data, state, qkv))


def _fa8_pfc_stage(data, state, qkv, var="seed", fpvt=False):
    """Routes attn_pfc / attn_pfp (qkv -> o, bf16 [T, 1024]): the fused front, then pfc / pfp (+ combine) of the
    extension variant var (_FA8_VARIANTS); fpvt: full layer in the PVT order (pp bit 17, needs PFC_FULL_PVT). The
    route choice (routes.attn_route) checked _attn_ok, 1-token pages and the extension."""
    cfg = data["config"]
    c = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    qs = 1.0
    if var in _FA8_LLZ:   # PFC_LLZ: the softmax scale c folded into q8 = E4M3(q c), pfc runs with c = 1
        qs, c = c, 1.0
    q8 = _attn_front(data, state, qkv, pdl=True, qs=qs)   # [pdl] pfc / pfp follows and waits for it
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    cap = data["page_table"].shape[1] * cfg["page_size"]
    persist = _fa8_persist(cfg)
    qb = _FA8_QB.get(var, 24)
    if not cfg["window"] and not persist:
        nsplit, sfr, ksplit = _asp_split(cfg, cap, qb, 1.15e-6 * qb / 24)
    else:
        nsplit, sfr, ksplit = _fa8_nsplit(cfg, cap), 0, 0
        if persist:
            nsplit, ksplit = _asp_pfp_tail(cfg)
    # pfp skips items without tiles: one split, or the tail split's halves (never empty, _asp_pfp_tail)
    assert not persist or nsplit == 1 or (nsplit == 2 and 0 < ksplit <= 66)
    out = torch.empty((T, 1024), dtype=torch.bfloat16, device=qkv.device)
    pre = 0
    if var in _FA8_RL_VARIANTS:   # PFC_RL: the per-call K / V^T tile images (k_attn pfc_relayout)
        if data.get("_fa8_rl") is not None:   # the prefix tiles, laid out on the side stream beside the qkv GEMM
            rl, ev = data.pop("_fa8_rl")
            torch.cuda.current_stream().wait_event(ev)
            pre = 1
        else:
            rl = torch.empty((B * 2 * (-(-cap // 128)) * 16384,), dtype=torch.uint8, device=qkv.device)
    else:
        rl = state["fa8_dummy"]
    if nsplit > 1:
        ws_o = torch.empty((nsplit, T * 16, 64), dtype=torch.float32, device=qkv.device)
        ws_ml = torch.empty((nsplit, T * 16, 2), dtype=torch.float32, device=qkv.device)
    else:
        ws_o = ws_ml = state["fa8_dummy"]
    # pp: bit 9 = PDL after the front, bit 11 = PDL into pfc's own merge, bit 13 = persistent form (pfp), bit 15 =
    # tiles last to first, bit 17 = full layer in the PVT order, bits 32..47 = the small tail's fraction (1/65536),
    # bits 48..59 = split units (K / R)
    state["fa8_var"][var].pfc_run(q8, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], qkv,
                                  out, ws_o, ws_ml, B, L, cfg["window"], cfg["page_size"], nsplit,
                                  c,
                                  (1 << 9) | (1 << 11) | (int(persist) << 13) | (sfr << 32) | (ksplit << 48)
                                  | (int(_asp_long_full(cfg, cap, _FA8_QB.get(var, 24))) << 15) | (int(fpvt) << 17) | (pre << 19), rl)
    return out


def _fa8_ones_stage(data, state, qkv):
    """Routes attn_pfc_ones / attn_pfp_ones (f32s, f32f, f64f): pfc / pfp with the ones-column row sums."""
    return _fa8_pfc_stage(data, state, qkv, "ones")


# full layers with batch >= 2 run pfc's PVT schedule (P V of tile j
# issued at the end of its exp turn, as sliding layers do): paired t4f 1.016x / 1.019x
_PFC_FULL_PVT = 1


def _fa8_t4f_stage(data, state, qkv):
    """Route attn_pfc_t4f (full layers, B >= 2): the ones variant in the PVT order."""
    cfg = data["config"]
    return _fa8_pfc_stage(data, state, qkv, "ones", bool(_PFC_FULL_PVT) and not cfg["window"] and cfg["batch"] >= 2)


def _fa8_t1f_stage(data, state, qkv):
    """Route attn_pfc_t1f (full layers, B = 1, T < 8192): ones + fma prescale (+ lazy row max if built with
    PFC_LAZY=1; off by default); the PVT rule, batch >= 2, never fires on this route."""
    cfg = data["config"]
    return _fa8_pfc_stage(data, state, qkv, "t1f", bool(_PFC_FULL_PVT) and not cfg["window"] and cfg["batch"] >= 2)


_FA8_LL_RL = 1   # full layers on the PFC_RL build
_FA8_NCW4 = 1    # ... with 4 consumer warpgroups (32-query CTAs) at batch >= 2 or >= 8192 tokens
_FA8_RL_EARLY = 0   # the cached prefix's tile images on the side stream beside the qkv GEMM (paired 0.988x: off)


def _fa8_rl_early(data, state):
    """Before the qkv GEMM (routes.layer_forward, route attn_pfc_ll on the PFC_RL build): lay out the cached prefix's
    whole tiles on the side stream (they read only input cache rows); _fa8_pfc_stage joins it before pfc."""
    cfg = data["config"]
    ext = state["fa8_var"].get("llrl")
    if not (_FA8_RL_EARLY and _FA8_LL_RL and ext is not None and not cfg["window"] and cfg["page_size"] == 1):
        return
    cap = data["page_table"].shape[1]
    if cap <= cfg["q_len"]:   # no cached context possible
        return
    main, side = torch.cuda.current_stream(), state["side_stream"]
    rl = torch.empty((cfg["batch"] * 2 * (-(-cap // 128)) * 16384,), dtype=torch.uint8, device=data["k_cache"].device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        ext.pfc_relayout_run(data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], rl,
                             cfg["batch"], cfg["q_len"])
        ev = torch.cuda.Event()
        ev.record(side)
    if not torch.cuda.is_current_stream_capturing():
        rl.record_stream(side)
    data["_fa8_rl"] = (rl, ev)


def _fa8_ll_stage(data, state, qkv):
    """Route attn_pfc_ll (full layers): FP16 QK^T + log-linear exp2 to the E4M3 code + ones-column row sums; PVT order
    at batch >= 2 as attn_pfc_t4f."""
    cfg = data["config"]
    fpvt = bool(_PFC_FULL_PVT) and not cfg["window"] and cfg["batch"] >= 2
    ring = fpvt or bool(cfg["window"])   # PVT kernels (B >= 2 full, sliding) keep the turn ring
    var = "llr" if ring and state["fa8_var"].get("llr") is not None else "ll"
    if not cfg["window"] and _FA8_LL_RL and state["fa8_var"].get("llrl") is not None:
        fpvt = False   # with f16 P V + QKF the non-PVT order wins t4f (pfc 667 -> 625 us; paired 1.0225x)
        var = "llrl"
        if _FA8_NCW4 and state["fa8_var"].get("llrl4") is not None and (cfg["batch"] >= 2 or cfg["tokens"] >= 8192):
            var = "llrl4"
    return _fa8_pfc_stage(data, state, qkv, var, fpvt)


def _fa8_ll0_stage(data, state, qkv):
    """Route attn_pfc_ll0 (sliding layers): pfc / pfp on the log-linear softmax
    build without the turn ring (the "ll" variant's flags)."""
    return _fa8_pfc_stage(data, state, qkv, "ll")


def _fa8_prepare(state):
    """Join the pfc extension builds (started first thing in prepare); FA3 covers the pfc shapes if the seed variant's
    build failed, and the seed variant covers a variant whose build failed (routes.attn_route)."""
    _fa8_start_build()
    for var, box in _FA8_BUILDS.items():
        box["thread"].join()
        if box["err"] is not None:
            print(f"[prefill] attention extension build {var} failed ({box['err']})", flush=True)
        else:
            print(f"[prefill] attention extension build {var} {box['s']:.1f} s (joined in prepare)", flush=True)
    state["fa8_var"] = {var: box["ext"] for var, box in _FA8_BUILDS.items()}
    state["fa8_pfc"] = state["fa8_var"]["seed"]
    state["fa8_dummy"] = torch.zeros(2, dtype=torch.float32, device="cuda")

# ===== module k_fallback.py =====

import json

import torch
import triton
import triton.language as tl
from humming.config import GemmType
from humming.layer import HummingMethod
from humming.schema import HummingInputSchema
from humming.schema.modelopt import ModeloptNvfp4WeightSchema

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

pass


# ------------------------------------------------------------------------------------------------ humming MoE (fallback)
# _hm_*: local experts through humming's NVFP4 x BF16 wgmma GEMMs (the installed `humming` package, as SGLang's
# humming MoE runner calls it: srt/layers/moe/moe_runner/humming.py) instead of Marlin; indexed below 1500 tokens,
# grouped-contiguous above. SwiGLU and the post-expert norm + weighted sum are SGLang's (Triton forms for the grouped
# path). Used by the fallback MoE objects.

E = 32
D = 4096


def _hm_build_bank(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs):
    layer = torch.nn.Module()
    src = {"w13": (w13, w13_sf, w13_gs, 2 * D, D), "w2": (w2, w2_sf, w2_gs, D, D)}
    for sub, (w, sf, gs, n, k) in src.items():
        tensors = {"weight": w.contiguous(), "weight_scale": sf.contiguous(), "weight_scale_2": gs.contiguous()}
        ns = [n // 2] * 2 if sub == "w13" else [n]
        sch, t2 = ModeloptNvfp4WeightSchema().convert_humming(
            tensors=tensors, shape_n_stacks=ns, shape_k_stacks=[k], param_dtype=torch.bfloat16, num_experts=E)
        for name, t in t2.items():
            layer.register_parameter(f"{sub}_{name}", torch.nn.Parameter(t, requires_grad=False))
        HummingMethod.prepare_layer_meta(layer=layer, shape_n=n, shape_k=k, pad_n_to_multiple=256,
                                         pad_k_to_multiple=128, input_schema=HummingInputSchema(),
                                         weight_schema=sch, has_bias=False, num_experts=E,
                                         torch_dtype=torch.bfloat16, sublayer_name=sub)
        HummingMethod.transform_humming_layer(layer, sublayer_name=sub)
    layer.locks = torch.zeros(4096, dtype=torch.int32, device=w13.device)
    return layer


def _hm_pick_config(layer, sub, valid_m):
    cfgs = HummingMethod.get_default_tuning_configs(layer=layer, gemm_type=GemmType.INDEXED, sublayer_name=sub)
    for lo, hi, c in cfgs:
        if lo < valid_m <= hi:
            return c
    return cfgs[-1][2]


class _HmPlan:
    """Per token count: tuning configs (fixed from T, never from the routing) and static buffers."""

    def __init__(self, layer, T, device):
        self.T = T
        # humming's block_m comes from this hint (picked on a skewed routing): T=753 -> block_m 96, T>=3012 -> 160
        vm = 2048 if T < 1500 else 8192
        c13 = _hm_pick_config(layer, "w13", vm)
        c2 = dict(_hm_pick_config(layer, "w2", vm))
        self.block_m = c13["block_shape"][0]
        if c2["block_shape"][0] != self.block_m:   # both GEMMs read the same sorted ids
            c2 = dict(c13)
        self.vm = vm
        self.cfg13 = json.dumps([[0, 1 << 30, c13]])
        self.cfg2 = json.dumps([[0, 1 << 30, c2]])
        self.comp = json.dumps({"use_f16_accum": False, "gemm_type": "indexed"})
        S = T * 8
        self.h = torch.empty((S, 2 * D), device=device, dtype=torch.bfloat16)
        self.act = torch.empty((S, D), device=device, dtype=torch.bfloat16)
        self.y = torch.empty((S, D), device=device, dtype=torch.bfloat16)


def _hm_experts(layer, plan, x, local_ids, topk_weights, post_w, align, silu_and_mul, finalize):
    """x bf16 [T, 4096] (pre-expert-normed); local_ids int32 [T, 8], -1 off this GPU."""
    sorted_ids, expert_ids, ntp = align(local_ids, plan.block_m, E, ignore_invalid_expert=True)
    HummingMethod.forward_layer(layer=layer, inputs=x, outputs=plan.h, sublayer_name="w13", sorted_ids=sorted_ids,
                                expert_ids=expert_ids, num_tokens_padded=ntp, top_k=8, valid_shape_m=plan.vm,
                                compute_config=plan.comp, tuning_config=plan.cfg13)
    silu_and_mul(plan.h, plan.act, expert_ids=local_ids.view(-1), expert_step=1)
    HummingMethod.forward_layer(layer=layer, inputs=plan.act, outputs=plan.y, sublayer_name="w2",
                                sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=ntp, top_k=1,
                                valid_shape_m=plan.vm, compute_config=plan.comp, tuning_config=plan.cfg2)
    return finalize(plan.y.view(plan.T, 8, D), topk_weights, norm_weight=post_w, eps=1e-8, weight_first=True,
                    slot_expert_ids=local_ids)


# ---------------------------------------------------------------- grouped-contiguous path (TMA, warp-specialized)
@triton.jit
def _hm_gather_rows_kernel(x_ptr, out_ptr, order_ptr, first_ptr, S, TOPK: tl.constexpr, H: tl.constexpr):
    # out[i] = x[order[i] // TOPK] for the routed rows i >= first (rows before it are other GPUs' slots)
    i = tl.load(first_ptr) + tl.program_id(0)
    if i < S:
        src = (tl.load(order_ptr + i) // TOPK).to(tl.int64)
        offs = tl.arange(0, H)
        tl.store(out_ptr + i.to(tl.int64) * H + offs, tl.load(x_ptr + src * H + offs))


@triton.jit
def _hm_swiglu_rows_kernel(h_ptr, out_ptr, first_ptr, S, H: tl.constexpr):
    i = tl.load(first_ptr) + tl.program_id(0)
    if i < S:
        row = i.to(tl.int64)
        offs = tl.arange(0, H)
        g = tl.load(h_ptr + row * (2 * H) + offs).to(tl.float32)
        u = tl.load(h_ptr + row * (2 * H) + H + offs).to(tl.float32)
        tl.store(out_ptr + row * H + offs, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16))


@triton.jit
def _hm_finalize_kernel(y_ptr, src2dst_ptr, ids_ptr, s_ptr, w_ptr, out_ptr, eps, TOPK: tl.constexpr,
                           H: tl.constexpr):
    # SGLang's _post_expert_norm_weighted_sum_kernel (weight_first), reading each slot's row through src2dst
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    w = tl.load(w_ptr + offs).to(tl.float32)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        if tl.load(ids_ptr + tok * TOPK + k) >= 0:
            row = tl.load(src2dst_ptr + tok * TOPK + k).to(tl.int64)
            y = tl.load(y_ptr + row * H + offs).to(tl.float32) * w
            y = y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
            acc += y * tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty))


class _HmGroupedPlan:
    """Grouped-contiguous humming: routed rows permuted by expert, other GPUs' slots sorted first (key -1) so
    that the last local expert ends at shape_m = 8T, as humming's scheduler assumes."""

    def __init__(self, layer, T, device):
        self.T = T
        S = self.S = T * 8
        # block_m from humming's own heuristic at this hint (picked on a skewed routing): T=753 -> 96, T>=3012 -> 168
        vm = 2048 if T < 1500 else 4096
        self.vm = vm
        cfgs = {sub: HummingMethod.get_default_tuning_configs(layer=layer, gemm_type=GemmType.GROUPED_CONTIGUOUS,
                                                              sublayer_name=sub) for sub in ("w13", "w2")}
        pick = lambda sub: next(c for lo, hi, c in cfgs[sub] if lo < vm <= hi)  # noqa: E731
        self.cfg13 = json.dumps([[0, 1 << 30, pick("w13")]])
        self.cfg2 = json.dumps([[0, 1 << 30, pick("w2")]])
        self.comp = json.dumps({"use_f16_accum": False, "gemm_type": "grouped_contiguous"})
        self.xs = torch.empty((S, D), device=device, dtype=torch.bfloat16)
        self.h = torch.empty((S, 2 * D), device=device, dtype=torch.bfloat16)
        self.act = torch.empty((S, D), device=device, dtype=torch.bfloat16)
        self.y = torch.empty((S, D), device=device, dtype=torch.bfloat16)
        self.out = torch.empty((T, D), device=device, dtype=torch.bfloat16)
        self.ar_S = torch.arange(S, device=device, dtype=torch.int32)
        self.bounds = torch.arange(E + 1, device=device, dtype=torch.int32) - 1   # -1, 0, ..., 31
        self.src2dst = torch.empty(S, device=device, dtype=torch.int32)


def _hm_experts_grouped(layer, plan, x, local_ids, topk_weights, post_w):
    """x bf16 [T, 4096]; local_ids int32 [T, 8] (-1 off this GPU); topk_weights f32 [T, 8]."""
    S, T = plan.S, plan.T
    sorted_ids, order = torch.sort(local_ids.view(-1), stable=True)
    order = order.to(torch.int32)
    # offsets[e] = first permuted row of expert e (e = 0..31), offsets[32] = S
    lay = torch.searchsorted(sorted_ids, plan.bounds, right=True).to(torch.int32)   # rows with key <= e-1
    plan.src2dst.scatter_(0, order.long(), plan.ar_S)
    first = lay[:1]
    _hm_gather_rows_kernel[(S,)](x, plan.xs, order, first, S, TOPK=8, H=D, num_warps=4)
    HummingMethod.forward_layer(layer=layer, inputs=plan.xs, outputs=plan.h, sublayer_name="w13", expert_layout=lay,
                                valid_shape_m=plan.vm, compute_config=plan.comp, tuning_config=plan.cfg13)
    _hm_swiglu_rows_kernel[(S,)](plan.h, plan.act, first, S, H=D, num_warps=4)
    HummingMethod.forward_layer(layer=layer, inputs=plan.act, outputs=plan.y, sublayer_name="w2", expert_layout=lay,
                                valid_shape_m=plan.vm, compute_config=plan.comp, tuning_config=plan.cfg2)
    _hm_finalize_kernel[(T,)](plan.y, plan.src2dst, local_ids, topk_weights, post_w, plan.out, 1e-8, TOPK=8, H=D,
                                 num_warps=8)
    return plan.out


# Below this many tokens humming's indexed GEMM (gathers rows itself) beats grouped-contiguous + a gather pass:
# T=753 1.02 vs 1.04 ms per layer; above it grouped wins (T=3012 2.62 vs 2.81 ms, T=16384 11.6 vs 11.7 ms).
_HM_GROUPED_MIN_TOKENS = 1500


def _hm_layer_experts(x, topk_weights, topk_ids, state):
    """The local experts on humming's wgmma NVFP4 GEMMs."""
    tokens = x.shape[0]
    grouped = tokens >= _HM_GROUPED_MIN_TOKENS
    plan = state["plans"].get(tokens)
    if plan is None:
        cls = _HmGroupedPlan if grouped else _HmPlan
        plan = state["plans"][tokens] = cls(state["hbank"], tokens, x.device)
    local_ids = torch.where(topk_ids < LOCAL_EXPERTS, topk_ids, torch.full_like(topk_ids, -1)).to(torch.int32)
    topk_weights = topk_weights.to(torch.float32).contiguous()
    if grouped:
        return _hm_experts_grouped(state["hbank"], plan, x, local_ids, topk_weights, state["post_expert_w"])
    return _hm_experts(state["hbank"], plan, x, local_ids, topk_weights, state["post_expert_w"],
                          moe_align_block_size, silu_and_mul, fused_post_expert_norm_weighted_sum)


# ------------------------------------------------------------------------------------------------ humming / grouped MoE (fallback)
# _hg_*: full layers' fallback experts: humming's indexed NVFP4 x BF16 wgmma GEMM below 8192 tokens, with Triton
# SwiGLU and post-expert-norm weighted-sum kernels.

E_LOCAL = 32


@triton.jit
def _hg_local_ids_kernel(Ids, LocalStart, Out, n, NE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < n
    ids = tl.load(Ids + r, mask=m, other=0)
    e = (ids - tl.load(LocalStart) + 256) % 256
    tl.store(Out + r, tl.where(e < NE, e, -1), mask=m)


@triton.jit
def _hg_swiglu_rows_kernel(H, LocalIds, Out, NI: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    if tl.load(LocalIds + r) < 0:
        return
    for k0 in tl.static_range(0, NI, BK):
        c = k0 + tl.arange(0, BK)
        g = tl.load(H + r.to(tl.int64) * (2 * NI) + c).to(tl.float32)
        u = tl.load(H + r.to(tl.int64) * (2 * NI) + NI + c).to(tl.float32)
        tl.store(Out + r.to(tl.int64) * NI + c, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16))


@triton.jit
def _hg_wsum_rows_kernel(Y, LocalIds, TopkW, NormW, Out, TOPK: tl.constexpr, D: tl.constexpr,
                             EPS: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, D)
    nw = tl.load(NormW + c).to(tl.float32)
    acc = tl.zeros((D,), tl.float32)
    for s in tl.static_range(TOPK):
        r = t * TOPK + s
        if tl.load(LocalIds + r) >= 0:
            y = tl.load(Y + r.to(tl.int64) * D + c).to(tl.float32) * nw
            rstd = tl.rsqrt(tl.sum(y * y, 0) / D + EPS)
            acc += y * rstd * tl.load(TopkW + r)
    tl.store(Out + t.to(tl.int64) * D + c, acc.to(tl.bfloat16))


class _HgHummingExperts:
    def __init__(self, weights):
        layer = torch.nn.Module()
        for sub, (n, k) in {"w13": (8192, 4096), "w2": (4096, 4096)}.items():
            tensors = {"weight": weights[sub].contiguous(), "weight_scale": weights[sub + "_sf"].contiguous(),
                       "weight_scale_2": weights[sub + "_gs"].contiguous()}
            ns = [n // 2] * 2 if sub == "w13" else [n]
            sch, t2 = ModeloptNvfp4WeightSchema().convert_humming(
                tensors=tensors, shape_n_stacks=ns, shape_k_stacks=[k], param_dtype=torch.bfloat16,
                num_experts=E_LOCAL)
            for name, t in t2.items():
                layer.register_parameter(f"{sub}_{name}", torch.nn.Parameter(t, requires_grad=False))
            HummingMethod.prepare_layer_meta(layer=layer, shape_n=n, shape_k=k, pad_n_to_multiple=256,
                                             pad_k_to_multiple=128, input_schema=HummingInputSchema(),
                                             weight_schema=sch, has_bias=False, num_experts=E_LOCAL,
                                             torch_dtype=torch.bfloat16, sublayer_name=sub)
            HummingMethod.transform_humming_layer(layer, sublayer_name=sub)
        layer.locks = torch.zeros(1024, dtype=torch.int32, device=weights["w13"].device)
        self.layer = layer
        self.cfg13 = HummingMethod.get_default_tuning_configs(layer=layer, gemm_type=GemmType.INDEXED,
                                                              sublayer_name="w13")
        self.cfg2 = HummingMethod.get_default_tuning_configs(layer=layer, gemm_type=GemmType.INDEXED,
                                                             sublayer_name="w2")
        self.cfg13_s, self.cfg2_s = json.dumps(self.cfg13), json.dumps(self.cfg2)
        self.comp = json.dumps({"use_f16_accum": False, "gemm_type": "indexed"})
        self.buffers = {}

    def _block_m(self, valid_m):
        for lo, hi, c in self.cfg13:
            if lo < valid_m <= hi:
                return c["block_shape"][0]
        return self.cfg13[-1][2]["block_shape"][0]

    def _bufs(self, ntok, device):
        b = self.buffers.get(ntok)
        if b is None:
            r = ntok * 8
            b = self.buffers[ntok] = {
                "local": torch.empty(r, dtype=torch.int32, device=device),
                "h": torch.empty(r, 8192, dtype=torch.bfloat16, device=device),
                "act": torch.empty(r, 4096, dtype=torch.bfloat16, device=device),
                "y": torch.empty(r, 4096, dtype=torch.bfloat16, device=device),
                "out": torch.empty(ntok, 4096, dtype=torch.bfloat16, device=device),
            }
        return b

    def _tuned(self, ntok):
        """Tiles picked by a sweep on a skewed routing: T=753: block (96, 256, 64) with stream-K; T=3012: block
        (128, 256, 64) without (both about half the time of humming's default 64-row tiles)."""
        if ntok <= 1536:
            bm, sk = 96, True
        else:
            bm, sk = 128, False
        cfg = {"block_shape": (bm, 256, 64), "warp_shape": (bm, 32, 64), "use_stream_k": sk, "use_f16_accum": False,
               "num_stages": 4}
        s = json.dumps([[0, 1 << 30, cfg]])
        return bm, s, s

    def __call__(self, x, topk_weights, topk_ids, local_start, post_w, valid_mult=0.5):
        ntok = x.shape[0]
        r = ntok * 8
        b = self._bufs(ntok, x.device)
        _hg_local_ids_kernel[(triton.cdiv(r, 1024),)](topk_ids, local_start, b["local"], r, E_LOCAL, 1024,
                                                          num_warps=4)
        valid_m = max(1, int(ntok * valid_mult))   # a tuning hint from the shape only
        bm, cfg13_s, cfg2_s = self._tuned(ntok)
        sorted_ids, expert_ids, ntp = moe_align_block_size(b["local"].view(ntok, 8), bm, E_LOCAL,
                                                          ignore_invalid_expert=True)
        HummingMethod.forward_layer(layer=self.layer, inputs=x, outputs=b["h"], sublayer_name="w13",
                                    sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=ntp, top_k=8,
                                    valid_shape_m=valid_m, compute_config=self.comp, tuning_config=cfg13_s)
        _hg_swiglu_rows_kernel[(r,)](b["h"], b["local"], b["act"], 4096, 1024, num_warps=4)
        HummingMethod.forward_layer(layer=self.layer, inputs=b["act"], outputs=b["y"], sublayer_name="w2",
                                    sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=ntp, top_k=1,
                                    valid_shape_m=valid_m, compute_config=self.comp, tuning_config=cfg2_s)
        _hg_wsum_rows_kernel[(ntok,)](b["y"], b["local"], topk_weights, post_w, b["out"], 8, 4096, 1e-8,
                                          num_warps=8)
        return b["out"]


# The fallback path for large token counts on full layers: the touched local NVFP4 experts dequantized exactly to
# BF16 in a scratch buffer (e2m1 x e4m3 block scale is exact in bf16; the fp32 per-expert global scale is applied to
# the fp32-accumulated output), then two grouped BF16 GEMMs (torch._grouped_mm) over the routes sorted by expert,
# SwiGLU and the post-expert norm + weighted sum in Triton.

@triton.jit
def _hg_dequant_kernel(W, S, Counts, Out, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
                           BKB: tl.constexpr):
    # W [E, N, K/2] u8 (element 2i low nibble), S [E, N, K/16] e4m3 -> Out [E, N, K] bf16 = e2m1 * sf (exact).
    e = tl.program_id(0)
    pn = tl.program_id(1)
    pk = tl.program_id(2)
    if tl.load(Counts + e) == 0:
        return
    rows = pn * BN + tl.arange(0, BN)
    cb = pk * BKB + tl.arange(0, BKB)
    base = e.to(tl.int64) * N * (K // 2) + rows.to(tl.int64)[:, None] * (K // 2) + cb[None, :]
    b = tl.load(W + base).to(tl.int32)
    sf = tl.load(S + e.to(tl.int64) * N * (K // 16) + rows.to(tl.int64)[:, None] * (K // 16) + (cb // 8)[None, :]).to(tl.float32)
    lo = b & 15
    hi = b >> 4
    mlo = lo & 7
    mhi = hi & 7
    flo = tl.where(mlo == 0, 0, tl.where(mlo == 1, 0x3F000000, (((mlo >> 1) + 126) << 23) | ((mlo & 1) << 22))) | ((lo & 8) << 28)
    fhi = tl.where(mhi == 0, 0, tl.where(mhi == 1, 0x3F000000, (((mhi >> 1) + 126) << 23) | ((mhi & 1) << 22))) | ((hi & 8) << 28)
    vlo = flo.to(tl.float32, bitcast=True) * sf
    vhi = fhi.to(tl.float32, bitcast=True) * sf
    blo = vlo.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    bhi = vhi.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    tl.store(Out.to(tl.pointer_type(tl.int32)) + base, blo | (bhi << 16))


def _hg_dequant(w, sf, counts, out):
    E, N, KH = w.shape
    _hg_dequant_kernel[(E, N // 8, KH // 1024)](w, sf, counts, out, N, KH * 2, 8, 1024, num_warps=4)


@triton.jit
def _hg_route_kernel(Ids, LocalStart, Counts, Pos, NTOK8, NE: tl.constexpr, BLOCK: tl.constexpr):
    # per route r: local expert e = (id - local_start) % 256 if < NE; its rank within e (atomic) -> Pos[r] = e * cap + rank
    pid = tl.program_id(0)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    m = r < NTOK8
    ids = tl.load(Ids + r, mask=m, other=0)
    ls = tl.load(LocalStart)
    e = (ids - ls + 256) % 256
    loc = m & (e < NE)
    rank = tl.atomic_add(Counts + e, 1, mask=loc)
    tl.store(Pos + r, tl.where(loc, e * NTOK8 + rank, -1), mask=m)


@triton.jit
def _hg_offsets_kernel(Counts, Offs, NE: tl.constexpr):
    c = tl.load(Counts + tl.arange(0, NE))
    tl.store(Offs + tl.arange(0, NE), tl.cumsum(c, 0))


@triton.jit
def _hg_scatter_rows_kernel(X, Pos, Offs, Counts, A, Slot, NTOK8, TOPK: tl.constexpr, K: tl.constexpr,
                                NE: tl.constexpr, BK: tl.constexpr):
    # route r with Pos = e*cap + rank -> sorted row p = offs[e] - counts[e] + rank; A[p] = X[r // TOPK]; Slot[r] = p
    r = tl.program_id(0)
    pos = tl.load(Pos + r)
    if pos < 0:
        tl.store(Slot + r, -1)
        return
    e = pos // NTOK8
    rank = pos - e * NTOK8
    p = tl.load(Offs + e) - tl.load(Counts + e) + rank
    tl.store(Slot + r, p)
    tok = r // TOPK
    for k0 in tl.static_range(0, K, BK):
        v = tl.load(X + tok.to(tl.int64) * K + k0 + tl.arange(0, BK))
        tl.store(A + p.to(tl.int64) * K + k0 + tl.arange(0, BK), v)


@triton.jit
def _hg_swiglu_kernel(H, Offs, GS, Out, NI: tl.constexpr, NE: tl.constexpr, BK: tl.constexpr):
    # Out[p] = silu(gs*H[p, :NI]) * gs*H[p, NI:] for p < offs[-1]; gs of the row's expert
    p = tl.program_id(0)
    offs = tl.load(Offs + tl.arange(0, NE))
    total = tl.max(offs, 0)
    if p >= total:
        return
    e = tl.sum((offs <= p).to(tl.int32), 0)
    gs = tl.load(GS + e)
    for k0 in tl.static_range(0, NI, BK):
        c = k0 + tl.arange(0, BK)
        g = tl.load(H + p.to(tl.int64) * (2 * NI) + c).to(tl.float32) * gs
        u = tl.load(H + p.to(tl.int64) * (2 * NI) + NI + c).to(tl.float32) * gs
        tl.store(Out + p.to(tl.int64) * NI + c, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16))


@triton.jit
def _hg_wsum_kernel(Y, Slot, Offs, GS, TopkW, NormW, Out, TOPK: tl.constexpr, D: tl.constexpr, NE: tl.constexpr,
                        EPS: tl.constexpr):
    # Out[t] = sum over local slots of rmsnorm(gs*Y[p] * (1+w)) * topk_w[t, s]
    t = tl.program_id(0)
    c = tl.arange(0, D)
    nw = tl.load(NormW + c).to(tl.float32)
    offs = tl.load(Offs + tl.arange(0, NE))
    acc = tl.zeros((D,), tl.float32)
    for s in tl.static_range(TOPK):
        p = tl.load(Slot + t * TOPK + s)
        if p >= 0:
            e = tl.sum((offs <= p).to(tl.int32), 0)
            gs = tl.load(GS + e)
            y = tl.load(Y + p.to(tl.int64) * D + c).to(tl.float32) * gs * nw
            rstd = tl.rsqrt(tl.sum(y * y, 0) / D + EPS)
            acc += y * rstd * tl.load(TopkW + t * TOPK + s)
    tl.store(Out + t.to(tl.int64) * D + c, acc.to(tl.bfloat16))


class _HgGroupedMoE:
    """Scratch and launches for one token count."""

    def __init__(self, bank_raw, ntok, device):
        self.raw = bank_raw
        E, N13, KH = bank_raw["w13"].shape
        self.E, self.NI, self.K = E, N13 // 2, KH * 2
        r = ntok * 8
        self.ntok = ntok
        self.counts = torch.zeros(E, dtype=torch.int32, device=device)
        self.offs = torch.zeros(E, dtype=torch.int32, device=device)
        self.pos = torch.empty(r, dtype=torch.int32, device=device)
        self.slot = torch.empty(r, dtype=torch.int32, device=device)
        self.a = torch.empty(r, self.K, dtype=torch.bfloat16, device=device)
        self.inter = torch.empty(r, self.NI, dtype=torch.bfloat16, device=device)
        self.out = torch.empty(ntok, self.K, dtype=torch.bfloat16, device=device)

    def prologue(self, topk_ids, local_start, wb13, wb2):
        """Route counts, positions and the dequant of the touched experts (needs only the routing)."""
        E = self.E
        r = topk_ids.numel()
        raw = self.raw
        self.counts.zero_()
        _hg_route_kernel[(triton.cdiv(r, 1024),)](topk_ids, local_start, self.counts, self.pos, r, E, 1024,
                                                      num_warps=4)
        _hg_offsets_kernel[(1,)](self.counts, self.offs, E, num_warps=1)
        _hg_dequant(raw["w13"], raw["w13_sf"], self.counts, wb13)
        _hg_dequant(raw["w2"], raw["w2_sf"], self.counts, wb2)

    def __call__(self, x, topk_weights, topk_ids, local_start, wb13, wb2, post_w, prologue_done=False):
        E, NI, K = self.E, self.NI, self.K
        ntok = x.shape[0]
        r = ntok * 8
        raw = self.raw
        if not prologue_done:
            self.prologue(topk_ids, local_start, wb13, wb2)
        _hg_scatter_rows_kernel[(r,)](x, self.pos, self.offs, self.counts, self.a, self.slot, r, 8, K, E, 1024,
                                          num_warps=4)
        h = torch._grouped_mm(self.a, wb13.transpose(-2, -1), offs=self.offs)
        _hg_swiglu_kernel[(r,)](h, self.offs, raw["w13_gs"], self.inter, NI, E, 1024, num_warps=4)
        del h
        y = torch._grouped_mm(self.inter, wb2.transpose(-2, -1), offs=self.offs)
        _hg_wsum_kernel[(ntok,)](y, self.slot, self.offs, raw["w2_gs"], topk_weights, post_w, self.out, 8, K, E,
                                     1e-8, num_warps=8)
        return self.out


# Token counts at or above this use the grouped dequant + BF16 grouped GEMM path; below, humming's NVFP4 wgmma.
_HG_GROUPED_MIN_TOKENS = 8192


def _hg_grouped_experts(scratch, weights, tokens, device):
    key = ("grouped", tokens)
    g = scratch.get(key)
    if g is None:
        raw = {n: weights[n].contiguous() for n in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        if "wb" not in scratch:
            E, N13, KH = raw["w13"].shape
            scratch["wb"] = (torch.empty(E, N13, KH * 2, dtype=torch.bfloat16, device=device),
                             torch.empty(E, raw["w2"].shape[1], raw["w2"].shape[2] * 2, dtype=torch.bfloat16,
                                         device=device))
        g = scratch[key] = _HgGroupedMoE(raw, tokens, device)
    return g


# ------------------------------------------------------------------------------------------------ SGLang's stages
def _pooler_router_stage(ffn_input, router_input, data, state, moe):
    """-> (expert_input bf16 [T, 4096], topk_weights, topk_ids). The pooler runs on the main stream; the router, the
    routing and the MoE object's side_work (if any) on the side stream, overlapping it (as SGLang). An MoE object with
    a pooler_router method replaces this whole stage for its shapes."""
    custom = getattr(moe, "pooler_router", None)
    if custom is not None:
        return custom(ffn_input, router_input, data, state)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    expert_input = _gemm(ffn_input, state["dense"]["pooler"])
    with torch.cuda.stream(side_stream):
        logits = _router_logits(ffn_input, router_input, data, state)
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        side = getattr(moe, "side_work", None)
        if side is not None:
            side(topk_ids, data)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    return expert_input, topk_weights, topk_ids


class _MidMoE:
    """Fallback local experts at T < BIG_MOE_MIN_TOKENS: humming GEMMs on sliding layers (indexed below 1500
    tokens, grouped-contiguous above), humming indexed GEMMs on full layers. expert_input is the raw pooler
    output; returns the post-expert-normed, routing-weighted sum, bf16 [T, 4096]."""

    def __init__(self, data, state):
        self.sliding = bool(data["config"]["window"])

    def __call__(self, expert_input, topk_weights, topk_ids, data, state):
        if self.sliding:
            # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
            local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
            return _hm_layer_experts(state["pre_expert_norm"](expert_input), topk_weights, local_ids, state)
        vm = 1.45 if expert_input.shape[0] <= 1024 else 1.0   # humming's tile-choice hint, from the shape only
        return state["hg_humming"](state["pre_expert_norm"](expert_input), topk_weights, topk_ids,
                                       data["local_start"], state["post_expert_w"], vm)


class _BigMoE:
    """Fallback local experts at T >= BIG_MOE_MIN_TOKENS: humming grouped-contiguous GEMMs on sliding layers; on
    full layers route counts + exact BF16 dequant of the touched experts (side_work: on the router's side
    stream right after routing), then torch._grouped_mm x2 with Triton scatter / SwiGLU / weighted sum."""

    def __init__(self, data, state):
        self.sliding = bool(data["config"]["window"])
        if not self.sliding:
            scratch = state["hg_scratch"]
            self.g = _hg_grouped_experts(scratch, state["hg_raw"], data["config"]["tokens"],
                                             data["stream"].device)
            self.wb13, self.wb2 = scratch["wb"]

    def side_work(self, topk_ids, data):
        if not self.sliding:   # routing counts + dequant of the touched experts
            self.g.prologue(topk_ids, data["local_start"], self.wb13, self.wb2)

    def __call__(self, expert_input, topk_weights, topk_ids, data, state):
        if self.sliding:
            local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
            return _hm_layer_experts(state["pre_expert_norm"](expert_input), topk_weights, local_ids, state)
        return self.g(state["pre_expert_norm"](expert_input), topk_weights, topk_ids, data["local_start"], self.wb13,
                      self.wb2, state["post_expert_w"], prologue_done=True)


def _fb_prepare_bank(state, weights):
    """prepare: the humming bank (sliding layers' fallback) and its per-token-count plans."""
    state["hbank"] = _hm_build_bank(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"],
                                    weights["w2_sf"], weights["w2_gs"])
    state["plans"] = {}


def _fb_prepare(state, weights):
    # fallback (full layers): the humming bank, the NVFP4 tensors the grouped path dequantizes on every call (as
    # given: humming's conversion does not modify them), and its per-token-count scratch.
    state["hg_humming"] = _HgHummingExperts(weights)
    state["hg_raw"] = {n: weights[n] for n in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    state["hg_scratch"] = {}

# ===== module k_glue.py =====

import time

import torch

pass


# ------------------------------------------------------------------------------------------------ boundaries + dense GEMMs
# The two FP32 layer boundaries as persistent TMA-pipelined row kernels (one load_inline extension with the
# cuBLASLt wrapper and the T >= 8192 routing kernel, built in a thread started at import). Same math as SGLang's
# FusedPostNormResidualPreNorm JIT kernel (the bf16 round trips included), FP32 throughout, constants taken from the
# SGLang boundary modules themselves. At T >= _GLUE_RECOMPUTE_MIN_T the attention boundary writes rstd(a) per
# row instead of s1 and the FFN boundary rebuilds s1 = alpha1 * s + beta1 * bf16(a * rstd(a)) with the same FP32
# operations (bit-identical s1): the s1 round trip (8 B per element) becomes one more read of a (2 B per element).
_GLUE_CU = r'''// The two FP32 layer boundaries of muse_prefill_layer as persistent TMA-pipelined row kernels.
//
// attention boundary (SGLang FusedPostNormResidualPreNorm(post_attn, attn gate, pre_ffn), JIT kernel semantics):
//   v = float(a); rstd_a = rsqrt(sum(v^2)/H + post_eps); nb = bf16(v * rstd_a)
//   s1 = alpha1 * s + beta1 * nb (fp32); rstd1 = rsqrt(sum(s1^2)/H + pre_eps); h = bf16(s1 * rstd1 * w_pre)
// FFN boundary (post_ffn is an input-scale norm with weight):
//   v = bf16(float(f) * w_post); rstd_f = rsqrt(sum(v^2)/H + post_eps); nb = bf16(v * rstd_f)
//   s2 = alpha2 * s1 + beta2 * nb; rstd2 = rsqrt(sum(s2^2)/H + pre_eps); x = bf16(s2 * rstd2 * w_next)
// Recompute mode: the attention boundary writes rstd_a per row instead of s1; the FFN boundary rebuilds s1 from
// s, a and rstd_a with the same FP32 operations (bit-identical s1).
//
// One CTA per SM, 512 threads; thread t owns 4-element chunks c = j * 512 + t (j < 4) of every row. Thread 0 issues
// TMA 1-D bulk copies of whole rows into an (LA + 1)-stage smem ring (mbarrier complete_tx), LA rows ahead of the row
// being processed: issuing every stage at once makes all CTAs' first rows land together (first row after ~7 us
// at T=753), a short lookahead keeps ~LA x 132 rows in flight, enough for HBM.
// The branch row (a for the attention boundary, f for the FFN boundary) is either
// in the TMA stage (BR_TMA) or read straight from L2 by the threads, one row ahead (small T, where it is L2-hot).
// Per-channel constants live in registers, except in the FFN-recompute kernel, where alpha1, beta1, w_post and w_next
// are TMA-copied into smem at kernel start (registers would spill).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace xdg {

constexpr int H = 8192;
constexpr int NT = 512;  // 512 threads (256 were issue-bound at ~48 GB/s per SM)
constexpr int NCH = H / 4 / NT;  // 4 chunks of 4 elements per thread
constexpr uint32_t F32_ROW = H * 4;
constexpr uint32_t B16_ROW = H * 2;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "XDG_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra XDG_DONE;\n"
      "bra XDG_WAIT;\n"
      "XDG_DONE:\n"
      "}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_row(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
// PDL: wait until the preceding kernel (a cuBLAS GEMM here) has completed and its writes are visible.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}

// Sum over the CTA's NT (512) threads; every thread returns the same value (same order everywhere).
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = red[0];
#pragma unroll
  for (int i = 1; i < NT / 32; ++i) r += red[i];
  return r;
}

// ---------------------------------------------------------------------------------------------- attention boundary
template <bool WRITE_S1, bool BR_TMA, int LA>
__global__ void __launch_bounds__(NT, 1)
    attn_bnd_kernel(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a, const float* __restrict__ alpha,
                    const float* __restrict__ beta, const __nv_bfloat16* __restrict__ w, float* __restrict__ s1_out,
                    float* __restrict__ rstd_out, __nv_bfloat16* __restrict__ h_out, int T, float post_eps,
                    float pre_eps) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int NS = LA + 1;
  constexpr uint32_t STAGE = F32_ROW + (BR_TMA ? B16_ROW : 0);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + NS * STAGE);
  float* red1 = reinterpret_cast<float*>(bars + NS);
  float* red2 = red1 + NT / 32;
  const int t = threadIdx.x;
  const int G = gridDim.x;
  const int first = blockIdx.x;

  auto issue = [&](int st, int row) {
    mbar_expect_tx(&bars[st], STAGE);
    tma_row(smem + st * STAGE, s + (size_t)row * H, F32_ROW, &bars[st]);
    if (BR_TMA) tma_row(smem + st * STAGE + F32_ROW, a + (size_t)row * H, B16_ROW, &bars[st]);
  };
  if (t == 0) {
#pragma unroll
    for (int i = 0; i < NS; ++i) mbar_init(&bars[i], 1);
    fence_barrier_init();
#pragma unroll
    for (int i = 0; i < LA; ++i) {  // the first rows of s (a graph input) before the PDL wait
      const int row = first + i * G;
      if (row < T) {
        mbar_expect_tx(&bars[i], STAGE);
        tma_row(smem + i * STAGE, s + (size_t)row * H, F32_ROW, &bars[i]);
      }
    }
  }
  float4 al[NCH], be[NCH];
  uint2 wv[NCH];
#pragma unroll
  for (int j = 0; j < NCH; ++j) {
    const int c = j * NT + t;
    al[j] = __ldg(reinterpret_cast<const float4*>(alpha) + c);
    be[j] = __ldg(reinterpret_cast<const float4*>(beta) + c);
    wv[j] = __ldg(reinterpret_cast<const uint2*>(w) + c);
  }
  pdl_wait();  // a = the o GEMM's output: read only from here on
  if (BR_TMA && t == 0) {
#pragma unroll
    for (int i = 0; i < LA; ++i) {
      const int row = first + i * G;
      if (row < T) tma_row(smem + i * STAGE + F32_ROW, a + (size_t)row * H, B16_ROW, &bars[i]);
    }
  }
  uint2 an[NCH];  // the next row's branch (BR_TMA == false)
  if (!BR_TMA && first < T) {
#pragma unroll
    for (int j = 0; j < NCH; ++j) an[j] = __ldcg(reinterpret_cast<const uint2*>(a + (size_t)first * H) + j * NT + t);
  }
  __syncthreads();  // barrier inits visible

  for (int i = 0;; ++i) {
    const int row = first + i * G;
    if (row >= T) break;
    const int st = i % NS;
    if (t == 0) {  // the stage of row i - 1: every thread is past its last read of it (row i - 1's barriers)
      const int arow = first + (i + LA) * G;
      if (arow < T) {
        fence_proxy_async();
        issue((i + LA) % NS, arow);
      }
    }
    uint2 ac[NCH];
    if (!BR_TMA) {
#pragma unroll
      for (int j = 0; j < NCH; ++j) ac[j] = an[j];
      const int nrow = row + G;
      if (nrow < T) {
#pragma unroll
        for (int j = 0; j < NCH; ++j) an[j] = __ldcg(reinterpret_cast<const uint2*>(a + (size_t)nrow * H) + j * NT + t);
      }
    }
    mbar_wait(&bars[st], (i / NS) & 1);
    const float4* ss = reinterpret_cast<const float4*>(smem + st * STAGE);
    if (BR_TMA) {
      const uint2* as = reinterpret_cast<const uint2*>(smem + st * STAGE + F32_ROW);
#pragma unroll
      for (int j = 0; j < NCH; ++j) ac[j] = as[j * NT + t];
    }
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < NCH; ++j) {
      const float v0 = bf_lo(ac[j].x), v1 = bf_hi(ac[j].x), v2 = bf_lo(ac[j].y), v3 = bf_hi(ac[j].y);
      acc = fmaf(v0, v0, acc);
      acc = fmaf(v1, v1, acc);
      acc = fmaf(v2, v2, acc);
      acc = fmaf(v3, v3, acc);
    }
    const float rstd_a = rsqrtf(block_sum(acc, red1) * (1.0f / H) + post_eps);
    float s1v[NCH][4];
    float acc2 = 0.f;
    float4* s1row = reinterpret_cast<float4*>(s1_out + (size_t)row * H);
#pragma unroll
    for (int j = 0; j < NCH; ++j) {
      const float4 sv = ss[j * NT + t];
      float4 r;
      r.x = fmaf(be[j].x, bf16r(bf_lo(ac[j].x) * rstd_a), al[j].x * sv.x);
      r.y = fmaf(be[j].y, bf16r(bf_hi(ac[j].x) * rstd_a), al[j].y * sv.y);
      r.z = fmaf(be[j].z, bf16r(bf_lo(ac[j].y) * rstd_a), al[j].z * sv.z);
      r.w = fmaf(be[j].w, bf16r(bf_hi(ac[j].y) * rstd_a), al[j].w * sv.w);
      s1v[j][0] = r.x;
      s1v[j][1] = r.y;
      s1v[j][2] = r.z;
      s1v[j][3] = r.w;
      acc2 = fmaf(r.x, r.x, acc2);
      acc2 = fmaf(r.y, r.y, acc2);
      acc2 = fmaf(r.z, r.z, acc2);
      acc2 = fmaf(r.w, r.w, acc2);
      if (WRITE_S1) s1row[j * NT + t] = r;
    }
    const float rstd1 = rsqrtf(block_sum(acc2, red2) * (1.0f / H) + pre_eps);
    if (!WRITE_S1 && t == 0) rstd_out[row] = rstd_a;
    uint2* hrow = reinterpret_cast<uint2*>(h_out + (size_t)row * H);
#pragma unroll
    for (int j = 0; j < NCH; ++j) {
      uint2 o;
      o.x = pack_bf16((s1v[j][0] * rstd1) * bf_lo(wv[j].x), (s1v[j][1] * rstd1) * bf_hi(wv[j].x));
      o.y = pack_bf16((s1v[j][2] * rstd1) * bf_lo(wv[j].y), (s1v[j][3] * rstd1) * bf_hi(wv[j].y));
      hrow[j * NT + t] = o;
    }
  }
}

// ---------------------------------------------------------------------------------------------------- FFN boundary
template <bool RECOMP, bool BR_TMA, int LA, bool WSM>
__global__ void __launch_bounds__(NT, 1)
    ffn_bnd_kernel(const float* __restrict__ s_in, const __nv_bfloat16* __restrict__ a,
                   const __nv_bfloat16* __restrict__ f, const float* __restrict__ rstd_a_in,
                   const float* __restrict__ alpha1, const float* __restrict__ beta1, const float* __restrict__ alpha2,
                   const float* __restrict__ beta2, const __nv_bfloat16* __restrict__ w_post,
                   const __nv_bfloat16* __restrict__ w_next, float* __restrict__ s2_out,
                   __nv_bfloat16* __restrict__ x_out, int T, float post_eps, float pre_eps) {
  extern __shared__ __align__(128) uint8_t smem[];
  // stage: [s or s1 fp32][a bf16 (RECOMP)][f bf16 (BR_TMA)]
  constexpr uint32_t A_OFF = F32_ROW;
  constexpr uint32_t F_OFF = F32_ROW + (RECOMP ? B16_ROW : 0);
  constexpr uint32_t STAGE = F_OFF + (BR_TMA ? B16_ROW : 0);
  constexpr int NS = LA + 1;
  // RECOMP: alpha1, beta1 (fp32) in smem after the ring (registers would spill); w_post, w_next (bf16) too if WSM
  constexpr bool WS = RECOMP && WSM;
  constexpr uint32_t CONST_BYTES = RECOMP ? (2 * F32_ROW + (WS ? 2 * B16_ROW : 0)) : 0;
  float4* c_al1 = reinterpret_cast<float4*>(smem + NS * STAGE);
  float4* c_be1 = c_al1 + H / 4;
  uint2* c_wp = reinterpret_cast<uint2*>(c_be1 + H / 4);
  uint2* c_wn = c_wp + H / 4;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + NS * STAGE + CONST_BYTES);
  uint64_t* cbar = bars + NS;  // the smem constants' TMA (RECOMP)
  float* red1 = reinterpret_cast<float*>(bars + NS + 1);
  float* red2 = red1 + NT / 32;
  const int t = threadIdx.x;
  const int G = gridDim.x;
  const int first = blockIdx.x;

  auto issue = [&](int st, int row) {
    mbar_expect_tx(&bars[st], STAGE);
    tma_row(smem + st * STAGE, s_in + (size_t)row * H, F32_ROW, &bars[st]);
    if (RECOMP) tma_row(smem + st * STAGE + A_OFF, a + (size_t)row * H, B16_ROW, &bars[st]);
    if (BR_TMA) tma_row(smem + st * STAGE + F_OFF, f + (size_t)row * H, B16_ROW, &bars[st]);
  };
  if (t == 0) {
#pragma unroll
    for (int i = 0; i < NS; ++i) mbar_init(&bars[i], 1);
    mbar_init(cbar, 1);
    fence_barrier_init();
#pragma unroll
    for (int i = 0; i < LA; ++i) {  // s and a rows (finished before the unpooler started) before the PDL wait
      const int row = first + i * G;
      if (row < T) {
        mbar_expect_tx(&bars[i], STAGE);
        tma_row(smem + i * STAGE, s_in + (size_t)row * H, F32_ROW, &bars[i]);
        if (RECOMP) tma_row(smem + i * STAGE + A_OFF, a + (size_t)row * H, B16_ROW, &bars[i]);
      }
    }
    if (RECOMP) {
      mbar_expect_tx(cbar, CONST_BYTES);
      tma_row(c_al1, alpha1, F32_ROW, cbar);
      tma_row(c_be1, beta1, F32_ROW, cbar);
      if (WS) {
        tma_row(c_wp, w_post, B16_ROW, cbar);
        tma_row(c_wn, w_next, B16_ROW, cbar);
      }
    }
  }
  float4 al2[NCH], be2[NCH];
  uint2 wp[WS ? 1 : NCH], wn[WS ? 1 : NCH];
#pragma unroll
  for (int j = 0; j < NCH; ++j) {
    const int c = j * NT + t;
    if (!WS) {
      wp[j] = __ldg(reinterpret_cast<const uint2*>(w_post) + c);
      wn[j] = __ldg(reinterpret_cast<const uint2*>(w_next) + c);
    }
    al2[j] = __ldg(reinterpret_cast<const float4*>(alpha2) + c);
    be2[j] = __ldg(reinterpret_cast<const float4*>(beta2) + c);
  }
  pdl_wait();  // f = the unpooler's output: read only from here on
  if (BR_TMA && t == 0) {
#pragma unroll
    for (int i = 0; i < LA; ++i) {
      const int row = first + i * G;
      if (row < T) tma_row(smem + i * STAGE + F_OFF, f + (size_t)row * H, B16_ROW, &bars[i]);
    }
  }
  uint2 fn[NCH];
  if (!BR_TMA && first < T) {
#pragma unroll
    for (int j = 0; j < NCH; ++j) fn[j] = __ldcg(reinterpret_cast<const uint2*>(f + (size_t)first * H) + j * NT + t);
  }
  __syncthreads();
  if (RECOMP) mbar_wait(cbar, 0);

  for (int i = 0;; ++i) {
    const int row = first + i * G;
    if (row >= T) break;
    const int st = i % NS;
    if (t == 0) {  // the stage of row i - 1: every thread is past its last read of it (row i - 1's barriers)
      const int arow = first + (i + LA) * G;
      if (arow < T) {
        fence_proxy_async();
        issue((i + LA) % NS, arow);
      }
    }
    float ra = 0.f;
    if (RECOMP) ra = __ldcg(rstd_a_in + row);
    uint2 fc[NCH];
    if (!BR_TMA) {
#pragma unroll
      for (int j = 0; j < NCH; ++j) fc[j] = fn[j];
      const int nrow = row + G;
      if (nrow < T) {
#pragma unroll
        for (int j = 0; j < NCH; ++j) fn[j] = __ldcg(reinterpret_cast<const uint2*>(f + (size_t)nrow * H) + j * NT + t);
      }
    }
    mbar_wait(&bars[st], (i / NS) & 1);
    const float4* ss = reinterpret_cast<const float4*>(smem + st * STAGE);
    const uint2* as = reinterpret_cast<const uint2*>(smem + st * STAGE + A_OFF);
    if (BR_TMA) {
      const uint2* fs = reinterpret_cast<const uint2*>(smem + st * STAGE + F_OFF);
#pragma unroll
      for (int j = 0; j < NCH; ++j) fc[j] = fs[j * NT + t];
    }
    uint32_t vp[NCH][2];  // v = bf16(f * w_post), packed (exact in bf16)
    float s1[NCH][4];
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < NCH; ++j) {
      const uint2 wpj = WS ? c_wp[j * NT + t] : wp[WS ? 0 : j];
      vp[j][0] = pack_bf16(bf_lo(fc[j].x) * bf_lo(wpj.x), bf_hi(fc[j].x) * bf_hi(wpj.x));
      vp[j][1] = pack_bf16(bf_lo(fc[j].y) * bf_lo(wpj.y), bf_hi(fc[j].y) * bf_hi(wpj.y));
      const float v0 = bf_lo(vp[j][0]), v1 = bf_hi(vp[j][0]), v2 = bf_lo(vp[j][1]), v3 = bf_hi(vp[j][1]);
      acc = fmaf(v0, v0, acc);
      acc = fmaf(v1, v1, acc);
      acc = fmaf(v2, v2, acc);
      acc = fmaf(v3, v3, acc);
      const float4 sv = ss[j * NT + t];
      if (RECOMP) {
        const uint2 ua = as[j * NT + t];
        const float4 a1 = c_al1[j * NT + t], b1 = c_be1[j * NT + t];
        s1[j][0] = fmaf(b1.x, bf16r(bf_lo(ua.x) * ra), a1.x * sv.x);
        s1[j][1] = fmaf(b1.y, bf16r(bf_hi(ua.x) * ra), a1.y * sv.y);
        s1[j][2] = fmaf(b1.z, bf16r(bf_lo(ua.y) * ra), a1.z * sv.z);
        s1[j][3] = fmaf(b1.w, bf16r(bf_hi(ua.y) * ra), a1.w * sv.w);
      } else {
        s1[j][0] = sv.x;
        s1[j][1] = sv.y;
        s1[j][2] = sv.z;
        s1[j][3] = sv.w;
      }
    }
    const float rstd_f = rsqrtf(block_sum(acc, red1) * (1.0f / H) + post_eps);
    float acc2 = 0.f;
    float4* s2row = reinterpret_cast<float4*>(s2_out + (size_t)row * H);
#pragma unroll
    for (int j = 0; j < NCH; ++j) {
      float4 r;
      r.x = fmaf(be2[j].x, bf16r(bf_lo(vp[j][0]) * rstd_f), al2[j].x * s1[j][0]);
      r.y = fmaf(be2[j].y, bf16r(bf_hi(vp[j][0]) * rstd_f), al2[j].y * s1[j][1]);
      r.z = fmaf(be2[j].z, bf16r(bf_lo(vp[j][1]) * rstd_f), al2[j].z * s1[j][2]);
      r.w = fmaf(be2[j].w, bf16r(bf_hi(vp[j][1]) * rstd_f), al2[j].w * s1[j][3]);
      s1[j][0] = r.x;
      s1[j][1] = r.y;
      s1[j][2] = r.z;
      s1[j][3] = r.w;
      acc2 = fmaf(r.x, r.x, acc2);
      acc2 = fmaf(r.y, r.y, acc2);
      acc2 = fmaf(r.z, r.z, acc2);
      acc2 = fmaf(r.w, r.w, acc2);
      s2row[j * NT + t] = r;
    }
    const float rstd2 = rsqrtf(block_sum(acc2, red2) * (1.0f / H) + pre_eps);
    uint2* xrow = reinterpret_cast<uint2*>(x_out + (size_t)row * H);
#pragma unroll
    for (int j = 0; j < NCH; ++j) {
      uint2 o;
      const uint2 wnj = WS ? c_wn[j * NT + t] : wn[WS ? 0 : j];
      o.x = pack_bf16((s1[j][0] * rstd2) * bf_lo(wnj.x), (s1[j][1] * rstd2) * bf_hi(wnj.x));
      o.y = pack_bf16((s1[j][2] * rstd2) * bf_lo(wnj.y), (s1[j][3] * rstd2) * bf_hi(wnj.y));
      xrow[j * NT + t] = o;
    }
  }
}

template <typename K>
static void set_smem(K kernel, size_t bytes) {
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
}

// Launch with programmatic stream serialization (the kernel calls pdl_wait() before it reads the
// preceding kernel's output; it never triggers early).
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), int grid, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

constexpr size_t SMEM_EXTRA = 17 * 8 + 2 * (NT / 32) * 4;

}  // namespace xdg

static void check_rows(const torch::Tensor& x, torch::ScalarType dt, int64_t T) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == dt && x.dim() == 2 && x.size(1) == xdg::H &&
                  x.size(0) == T,
              "boundary: bad row tensor");
}

// mode: 0 = ring holds s and a, lookahead 2; 1 = ring holds s only (lookahead 2), a read from L2 one row
// ahead; 2 = s and a, lookahead 3; 3 = s only, lookahead 1.
void attn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor alpha, torch::Tensor beta, torch::Tensor w,
                   torch::Tensor s1_out, torch::Tensor rstd_out, torch::Tensor h_out, bool write_s1, double post_eps,
                   double pre_eps, int64_t grid, int64_t mode) {
  using namespace xdg;
  const int64_t T = s.size(0);
  check_rows(s, torch::kFloat32, T);
  check_rows(a, torch::kBFloat16, T);
  check_rows(h_out, torch::kBFloat16, T);
  if (write_s1) {
    check_rows(s1_out, torch::kFloat32, T);
  } else {
    TORCH_CHECK(rstd_out.numel() >= T && rstd_out.scalar_type() == torch::kFloat32);
  }
  if (T == 0) return;
  const int g = (int)std::min<int64_t>(grid, T);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float* sp = s.data_ptr<float>();
  const __nv_bfloat16* ap = (const __nv_bfloat16*)a.data_ptr();
  const float* alp = alpha.data_ptr<float>();
  const float* bep = beta.data_ptr<float>();
  const __nv_bfloat16* wp = (const __nv_bfloat16*)w.data_ptr();
  float* s1p = write_s1 ? s1_out.data_ptr<float>() : nullptr;
  float* rp = write_s1 ? nullptr : rstd_out.data_ptr<float>();
  __nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
#define XDG_LAUNCH_ATTN(WS, BT, LAV)                                                                   \
  {                                                                                                     \
    auto k = attn_bnd_kernel<WS, BT, LAV>;                                                              \
    const size_t smem = (size_t)(LAV + 1) * (F32_ROW + (BT ? B16_ROW : 0)) + SMEM_EXTRA;                 \
    static bool once = (set_smem(k, smem), true);                                                       \
    (void)once;                                                                                         \
    launch_pdl(k, g, smem, stream, sp, ap, alp, bep, wp, s1p, rp, hp, (int)T, (float)post_eps, (float)pre_eps); \
  }
  if (mode == 0) {
    if (write_s1) XDG_LAUNCH_ATTN(true, true, 2) else XDG_LAUNCH_ATTN(false, true, 2)
  } else if (mode == 1) {
    if (write_s1) XDG_LAUNCH_ATTN(true, false, 2) else XDG_LAUNCH_ATTN(false, false, 2)
  } else if (mode == 2) {
    if (write_s1) XDG_LAUNCH_ATTN(true, true, 3) else XDG_LAUNCH_ATTN(false, true, 3)
  } else {
    if (write_s1) XDG_LAUNCH_ATTN(true, false, 1) else XDG_LAUNCH_ATTN(false, false, 1)
  }
#undef XDG_LAUNCH_ATTN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// mode: 0 = the ring holds every row tensor (recompute: s, a, f, lookahead 1; plain: s1, f, lookahead 2); 1 = f read
// from L2 one row ahead (recompute: s, a, lookahead 1; plain: s1, lookahead 2); 2 = recompute: s, a, lookahead 2,
// f one row ahead, w_post / w_next in registers; plain: s1, f, lookahead 3.
void ffn_boundary(torch::Tensor s_in, torch::Tensor a, torch::Tensor f, torch::Tensor rstd_a, torch::Tensor alpha1,
                  torch::Tensor beta1, torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor w_post,
                  torch::Tensor w_next, torch::Tensor s2_out, torch::Tensor x_out, bool recompute, double post_eps,
                  double pre_eps, int64_t grid, int64_t mode) {
  using namespace xdg;
  const int64_t T = s_in.size(0);
  check_rows(s_in, torch::kFloat32, T);
  check_rows(f, torch::kBFloat16, T);
  check_rows(s2_out, torch::kFloat32, T);
  check_rows(x_out, torch::kBFloat16, T);
  if (recompute) {
    check_rows(a, torch::kBFloat16, T);
    TORCH_CHECK(rstd_a.numel() >= T && rstd_a.scalar_type() == torch::kFloat32);
  }
  if (T == 0) return;
  const int g = (int)std::min<int64_t>(grid, T);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float* sp = s_in.data_ptr<float>();
  const __nv_bfloat16* ap = recompute ? (const __nv_bfloat16*)a.data_ptr() : nullptr;
  const __nv_bfloat16* fp = (const __nv_bfloat16*)f.data_ptr();
  const float* rp = recompute ? rstd_a.data_ptr<float>() : nullptr;
#define XDG_LAUNCH_FFN(RC, BT, LAV, WSV)                                                                \
  {                                                                                                      \
    auto k = ffn_bnd_kernel<RC, BT, LAV, WSV>;                                                           \
    const size_t smem = (size_t)(LAV + 1) * (F32_ROW + (RC ? B16_ROW : 0) + (BT ? B16_ROW : 0)) +        \
                        (RC ? 2 * F32_ROW + (WSV ? 2 * B16_ROW : 0) : 0) + SMEM_EXTRA;                   \
    static bool once = (set_smem(k, smem), true);                                                        \
    (void)once;                                                                                          \
    launch_pdl(k, g, smem, stream, sp, ap, fp, rp, alpha1.data_ptr<float>(), beta1.data_ptr<float>(),   \
               alpha2.data_ptr<float>(), beta2.data_ptr<float>(),                                       \
               (const __nv_bfloat16*)w_post.data_ptr(), (const __nv_bfloat16*)w_next.data_ptr(),        \
               s2_out.data_ptr<float>(), (__nv_bfloat16*)x_out.data_ptr(), (int)T,                      \
               (float)post_eps, (float)pre_eps);                                                        \
  }
  if (mode == 0) {
    if (recompute) XDG_LAUNCH_FFN(true, true, 1, true) else XDG_LAUNCH_FFN(false, true, 2, false)
  } else if (mode == 1) {
    if (recompute) XDG_LAUNCH_FFN(true, false, 1, true) else XDG_LAUNCH_FFN(false, false, 2, false)
  } else {  // recompute: s+a ring with lookahead 2, f one row ahead, w_post / w_next in registers
    if (recompute) XDG_LAUNCH_FFN(true, false, 2, false) else XDG_LAUNCH_FFN(false, true, 3, false)
  }
#undef XDG_LAUNCH_FFN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// MuseSpark routing for the hi|lo router GEMM's [T, 512] FP32 output, one warp per token: logits = hi + lo (FP32),
// scores = sigmoid(mult * logits), the top 8 by scores + bias (ties: lower expert id), weights = scores / (sum + eps)
// * route_scale. Lane l holds experts l + 32 j. Same math as SGLang's FusedMuseSparkRouting (a Triton form
// took 125 us at T = 16384).
__global__ void __launch_bounds__(256) xdg_route_kernel(const float* __restrict__ both, const float* __restrict__ bias,
                                                         float* __restrict__ w_out, int* __restrict__ id_out, int T,
                                                         float mult, float eps, float route_scale) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= T) return;
  const float* r = both + (size_t)row * 512;
  float sc[8], bs[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = lane + 32 * j;
    const float logit = __ldg(r + e) + __ldg(r + 256 + e);
    sc[j] = 1.0f / (1.0f + __expf(-(logit * mult)));
    bs[j] = sc[j] + __ldg(bias + e);
  }
  float pick_w[8];
  int pick_id[8];
  float total = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    float bsc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (bs[j] > bv) {  // j ascending: the first (lowest id) wins ties within the lane
        bv = bs[j];
        bi = lane + 32 * j;
        bsc = sc[j];
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const float os = __shfl_xor_sync(0xffffffffu, bsc, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bsc = os;
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {  // (a static index keeps bs in registers)
      if (lane + 32 * j == bi) bs[j] = -INFINITY;
    }
    pick_w[k] = bsc;
    pick_id[k] = bi;
    total += bsc;
  }
  const float inv = route_scale / (total + eps);
  if (lane < 8) {
    float wv = pick_w[0];
    int iv = pick_id[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) {
      if (lane == k) {
        wv = pick_w[k];
        iv = pick_id[k];
      }
    }
    w_out[(size_t)row * 8 + lane] = wv * inv;
    id_out[(size_t)row * 8 + lane] = iv;
  }
}

void route_topk(torch::Tensor both, torch::Tensor bias, torch::Tensor w_out, torch::Tensor id_out, double mult,
                double eps, double route_scale) {
  TORCH_CHECK(both.is_cuda() && both.is_contiguous() && both.scalar_type() == torch::kFloat32 && both.dim() == 2 &&
              both.size(1) == 512);
  const int T = (int)both.size(0);
  TORCH_CHECK(w_out.numel() == (int64_t)T * 8 && id_out.numel() == (int64_t)T * 8 && bias.numel() == 256);
  if (T == 0) return;
  xdg_route_kernel<<<(T + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      both.data_ptr<float>(), bias.data_ptr<float>(), w_out.data_ptr<float>(), id_out.data_ptr<int>(), T,
      (float)mult, (float)eps, (float)route_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Router split-K partials [S, T, 512] (FP32; columns hi | lo) -> logits [T, 256] = (sum_s hi[s]) + (sum_s lo[s]),
// s ascending (a fixed order: deterministic). One float4 of 4 experts per thread.
template <int S>
__global__ void __launch_bounds__(256) gl_rsum_kernel(const float4* __restrict__ parts, float4* __restrict__ out,
                                                       int T) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= T * 64) return;
  const size_t plane = (size_t)T * 128;
  const float4* p = parts + (size_t)(i >> 6) * 128 + (i & 63);
  float4 h[S], l[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    h[s] = p[s * plane];
    l[s] = p[s * plane + 64];
  }
  float4 a = h[0], b = l[0];
#pragma unroll
  for (int s = 1; s < S; ++s) {
    a.x += h[s].x; a.y += h[s].y; a.z += h[s].z; a.w += h[s].w;
    b.x += l[s].x; b.y += l[s].y; b.z += l[s].z; b.w += l[s].w;
  }
  out[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

void gl_rsum(torch::Tensor parts, torch::Tensor out) {
  TORCH_CHECK(parts.is_cuda() && parts.is_contiguous() && parts.scalar_type() == torch::kFloat32 &&
              parts.dim() == 3 && parts.size(2) == 512);
  const int S = (int)parts.size(0), T = (int)parts.size(1);
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kFloat32 && out.numel() == (int64_t)T * 256);
  if (T == 0) return;
  const int grid = (T * 64 + 255) / 256;
  const auto st = at::cuda::getCurrentCUDAStream();
  const float4* pp = reinterpret_cast<const float4*>(parts.data_ptr<float>());
  float4* po = reinterpret_cast<float4*>(out.data_ptr<float>());
  switch (S) {
    case 2: gl_rsum_kernel<2><<<grid, 256, 0, st>>>(pp, po, T); break;
    case 4: gl_rsum_kernel<4><<<grid, 256, 0, st>>>(pp, po, T); break;
    case 8: gl_rsum_kernel<8><<<grid, 256, 0, st>>>(pp, po, T); break;
    default: TORCH_CHECK(false, "gl_rsum: S in {2, 4, 8}");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// T >= 8192 routing in ONE kernel (in place of the halves' add, SGLang's routing kernel and _big_route_kernel), one
// warp per token: logits = hi + lo (FP32) of the router GEMM's [T, 512] output, then SGLang's MuseSpark routing as its
// kernel computes it (the Triton lowering: score = div.full(1, ex2.approx((0 - mult * logit) * log2(e)) + 1); key =
// bias + score; the 8 largest keys, the lowest expert id first among equal keys; weight = score * div.full(scale,
// (sum of the 8 scores in pick order) + eps)), then each route's local expert and rank (_big_route_kernel's
// contract: pos = e * 8T + rank, counts[e * cs] += routes, -1 for experts outside this rank's NE): ranks from a
// per-CTA shared-memory count plus one global atomic per (CTA, local expert). Per pick round the warp's argmax is two
// redux.sync (max of the order-preserving uint of the key, then min of the expert id among the lanes holding it); the
// counters sit `cs` ints apart (one 128-B line each: the CTAs' atomics do not serialize on one L2 line).
__device__ __forceinline__ float gl_ex2(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float gl_divf(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ unsigned gl_ord(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(256) gl_route16_kernel(const float* __restrict__ both,
                                                          const float* __restrict__ bias,
                                                          const int* __restrict__ local_start,
                                                          float* __restrict__ w_out, int* __restrict__ id_out,
                                                          int* __restrict__ counts, int cs, int* __restrict__ pos,
                                                          int T, int NE, float mult, float eps, float route_scale) {
  __shared__ int s_cnt[32];
  __shared__ int s_base[32];
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  int e_loc = 256, rank = 0;
  if (tok < T) {
    const float* row = both + (size_t)tok * 512;
    float key[8], sc[8];  // lane l, slot 4 v + j: expert 128 v + 4 l + j (ids increase with the slot)
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int c = v * 128 + lane * 4;
      const float4 h = *reinterpret_cast<const float4*>(row + c);
      const float4 l = *reinterpret_cast<const float4*>(row + 256 + c);
      const float4 b = *reinterpret_cast<const float4*>(bias + c);
      const float lg[4] = {h.x + l.x, h.y + l.y, h.z + l.z, h.w + l.w};
      const float bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float x = lg[j] * mult;
        const float s = gl_divf(1.0f, gl_ex2((0.0f - x) * 1.4426950408889634f) + 1.0f);
        sc[v * 4 + j] = s;
        key[v * 4 + j] = bb[j] + s;
      }
    }
    float total = 0.f, my_sc = 0.f;
    int my_id = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bk = key[0], bsc = sc[0];
      int bs = 0;
#pragma unroll
      for (int s = 1; s < 8; ++s) {
        if (key[s] > bk) {  // strict: the lowest slot (id) of equal keys stays
          bk = key[s];
          bsc = sc[s];
          bs = s;
        }
      }
      const unsigned ok = gl_ord(bk);
      const unsigned mx = __reduce_max_sync(0xffffffffu, ok);
      const unsigned bid = (unsigned)((bs >> 2) * 128 + lane * 4 + (bs & 3));
      const int wid = (int)__reduce_min_sync(0xffffffffu, ok == mx ? bid : 0xffffffffu);
      const int owner = (wid & 127) >> 2;
      const float selected = __shfl_sync(0xffffffffu, bsc, owner);
      if (lane == owner) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          if (s == bs) key[s] = -INFINITY;
        }
      }
      total += selected;
      if (lane == k) {
        my_id = wid;
        my_sc = selected;
      }
    }
    const float inv = gl_divf(route_scale, total + eps);
    if (lane < 8) {
      w_out[(size_t)tok * 8 + lane] = my_sc * inv;
      id_out[(size_t)tok * 8 + lane] = my_id;
      const int e = (my_id - local_start[0] + 256) % 256;
      if (e < NE) {
        e_loc = e;
        rank = atomicAdd(&s_cnt[e], 1);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < NE) {
    const int c = s_cnt[threadIdx.x];
    s_base[threadIdx.x] = c ? atomicAdd(counts + threadIdx.x * cs, c) : 0;
  }
  __syncthreads();
  if (tok < T && lane < 8) pos[(size_t)tok * 8 + lane] = e_loc < NE ? e_loc * (T * 8) + s_base[e_loc] + rank : -1;
}

void gl_route16(torch::Tensor both, torch::Tensor bias, torch::Tensor local_start, torch::Tensor w_out,
                 torch::Tensor id_out, torch::Tensor counts, int64_t cs, torch::Tensor pos, double mult, double eps,
                 double route_scale) {
  TORCH_CHECK(both.is_cuda() && both.is_contiguous() && both.scalar_type() == torch::kFloat32 && both.dim() == 2 &&
              both.size(1) == 512);
  const int T = (int)both.size(0);
  const int NE = (int)(counts.numel() / cs);
  TORCH_CHECK(cs >= 1 && NE <= 32 && bias.numel() == 256 && bias.scalar_type() == torch::kFloat32 &&
              bias.is_contiguous());
  TORCH_CHECK(w_out.numel() == (int64_t)T * 8 && id_out.numel() == (int64_t)T * 8 && pos.numel() == (int64_t)T * 8);
  TORCH_CHECK(local_start.scalar_type() == torch::kInt32 && counts.scalar_type() == torch::kInt32 &&
              pos.scalar_type() == torch::kInt32 && id_out.scalar_type() == torch::kInt32 &&
              w_out.scalar_type() == torch::kFloat32);
  if (T == 0) return;
  gl_route16_kernel<<<(T + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      both.data_ptr<float>(), bias.data_ptr<float>(), local_start.data_ptr<int>(), w_out.data_ptr<float>(),
      id_out.data_ptr<int>(), counts.data_ptr<int>(), (int)cs, pos.data_ptr<int>(), T, NE, (float)mult, (float)eps,
      (float)route_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// SGLang's MuseSpark routing on the router GEMM's FP32 output both [T, 512] = hi | lo (logits = hi + lo), one warp per
// token, computed exactly as in gl_route16_kernel but without the route ranks.
__global__ void __launch_bounds__(256) gl_route_kernel(const float* __restrict__ both, const float* __restrict__ bias,
                                                       float* __restrict__ w_out, int* __restrict__ id_out, int T,
                                                       float mult, float eps, float route_scale) {
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (tok >= T) return;
  const float* row = both + (size_t)tok * 512;
  float key[8], sc[8];  // lane l, slot 4 v + j: expert 128 v + 4 l + j (ids increase with the slot)
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const int c = v * 128 + lane * 4;
    const float4 h = *reinterpret_cast<const float4*>(row + c);
    const float4 l = *reinterpret_cast<const float4*>(row + 256 + c);
    const float4 b = *reinterpret_cast<const float4*>(bias + c);
    const float lg[4] = {h.x + l.x, h.y + l.y, h.z + l.z, h.w + l.w};
    const float bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float x = lg[j] * mult;
      const float s = gl_divf(1.0f, gl_ex2((0.0f - x) * 1.4426950408889634f) + 1.0f);
      sc[v * 4 + j] = s;
      key[v * 4 + j] = bb[j] + s;
    }
  }
  float total = 0.f, my_sc = 0.f;
  int my_id = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bk = key[0], bsc = sc[0];
    int bs = 0;
#pragma unroll
    for (int s = 1; s < 8; ++s) {
      if (key[s] > bk) {  // strict: the lowest slot (id) of equal keys stays
        bk = key[s];
        bsc = sc[s];
        bs = s;
      }
    }
    const unsigned ok = gl_ord(bk);
    const unsigned mx = __reduce_max_sync(0xffffffffu, ok);
    const unsigned bid = (unsigned)((bs >> 2) * 128 + lane * 4 + (bs & 3));
    const int wid = (int)__reduce_min_sync(0xffffffffu, ok == mx ? bid : 0xffffffffu);
    const int owner = (wid & 127) >> 2;
    const float selected = __shfl_sync(0xffffffffu, bsc, owner);
    if (lane == owner) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        if (s == bs) key[s] = -INFINITY;
      }
    }
    total += selected;
    if (lane == k) {
      my_id = wid;
      my_sc = selected;
    }
  }
  const float inv = gl_divf(route_scale, total + eps);
  if (lane < 8) {
    w_out[(size_t)tok * 8 + lane] = my_sc * inv;
    id_out[(size_t)tok * 8 + lane] = my_id;
  }
}

void gl_route(torch::Tensor both, torch::Tensor bias, torch::Tensor w_out, torch::Tensor id_out, double mult,
              double eps, double route_scale) {
  TORCH_CHECK(both.is_cuda() && both.is_contiguous() && both.scalar_type() == torch::kFloat32 && both.dim() == 2 &&
              both.size(1) == 512);
  const int T = (int)both.size(0);
  TORCH_CHECK(bias.numel() == 256 && bias.scalar_type() == torch::kFloat32 && bias.is_contiguous());
  TORCH_CHECK(w_out.numel() == (int64_t)T * 8 && id_out.numel() == (int64_t)T * 8 &&
              w_out.scalar_type() == torch::kFloat32 && id_out.scalar_type() == torch::kInt32);
  if (T == 0) return;
  gl_route_kernel<<<(T + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      both.data_ptr<float>(), bias.data_ptr<float>(), w_out.data_ptr<float>(), id_out.data_ptr<int>(), T, (float)mult,
      (float)eps, (float)route_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
_GLUE_DECL = """
void attn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor alpha, torch::Tensor beta, torch::Tensor w,
                   torch::Tensor s1_out, torch::Tensor rstd_out, torch::Tensor h_out, bool write_s1, double post_eps,
                   double pre_eps, int64_t grid, int64_t mode);
void ffn_boundary(torch::Tensor s_in, torch::Tensor a, torch::Tensor f, torch::Tensor rstd_a, torch::Tensor alpha1,
                  torch::Tensor beta1, torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor w_post,
                  torch::Tensor w_next, torch::Tensor s2_out, torch::Tensor x_out, bool recompute, double post_eps,
                  double pre_eps, int64_t grid, int64_t mode);
void route_topk(torch::Tensor both, torch::Tensor bias, torch::Tensor w_out, torch::Tensor id_out, double mult,
                double eps, double route_scale);
int64_t lt_pin(int64_t M, int64_t N, int64_t K, int64_t algo, int64_t tile, int64_t stages, int64_t custom,
               int64_t inner, int64_t cluster, bool out_fp32);
void gl_rsum(torch::Tensor parts, torch::Tensor out);
void gl_route16(torch::Tensor both, torch::Tensor bias, torch::Tensor local_start, torch::Tensor w_out,
                 torch::Tensor id_out, torch::Tensor counts, int64_t cs, torch::Tensor pos, double mult, double eps,
                 double route_scale);
void gl_route(torch::Tensor both, torch::Tensor bias, torch::Tensor w_out, torch::Tensor id_out, double mult,
              double eps, double route_scale);
#include <ATen/cuda/CUDAContext.h>
"""
_GLUE_LT_CPP = r'''// cuBLASLt for the layer's dense BF16 GEMMs (host code; compiled as C++). y [M, N] = x [M, K] w [N, K]^T,
// row-major, FP32 accumulation, BF16 (or FP32) output: column-major y^T = op_T(w^T) x^T (TN, m = N, n = M).
// A plan holds cublasLtMatmulAlgoGetHeuristic's list for one shape and workspace cap; prepare() times the list once
// per (GEMM, M) on synthetic inputs and keeps the fastest (or F.linear).
#include <cublasLt.h>
#include <vector>

namespace gllt {
struct Plan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
};
static cublasLtHandle_t g_handle = nullptr;
static std::vector<Plan> g_plans;
}  // namespace gllt

int64_t lt_plan(int64_t M, int64_t N, int64_t K, int64_t ws_bytes, int64_t max_algos, bool out_fp32) {
  using namespace gllt;
  if (g_handle == nullptr) TORCH_CHECK(cublasLtCreate(&g_handle) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  Plan p;
  TORCH_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&p.lc, out_fp32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t ws = (size_t)ws_bytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  // split-K only with FP32 partials (COMPUTE_TYPE); INPLACE / OUTPUT_TYPE add them in BF16.
  uint32_t red_mask = out_fp32 ? (uint32_t)CUBLASLT_REDUCTION_SCHEME_MASK  // FP32 output: any scheme is FP32
                               : (uint32_t)CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
                                       sizeof(red_mask));
  std::vector<cublasLtMatmulHeuristicResult_t> res((size_t)max_algos);
  int n = 0;
  cublasLtMatmulAlgoGetHeuristic(g_handle, p.desc, p.la, p.lb, p.lc, p.lc, pref, (int)max_algos, res.data(), &n);
  res.resize(n > 0 ? n : 0);
  for (const auto& r : res) {  // keep only FP32-accumulating split-K configs
    uint32_t splitk = 1, scheme = 0;
    size_t got = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &got);
    cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &scheme, sizeof(scheme),
                                         &got);
    if (out_fp32 || splitk <= 1 || scheme == CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE ||
        scheme == CUBLASLT_REDUCTION_SCHEME_NONE)
      p.algos.push_back(r);
  }
  cublasLtMatmulPreferenceDestroy(pref);
  g_plans.push_back(p);
  return (int64_t)g_plans.size() - 1;
}

// Split-K as a strided batch of S GEMMs (FP32 output): batch s = x[:, s K/S : (s+1) K/S] w[:, same]^T -> y[s]
// ([M, N]); the S FP32 partials are summed by gl_rsum on the side stream, off the critical path.
int64_t lt_plan_split(int64_t M, int64_t N, int64_t K, int64_t S, int64_t ws_bytes, int64_t max_algos) {
  using namespace gllt;
  if (g_handle == nullptr) TORCH_CHECK(cublasLtCreate(&g_handle) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  TORCH_CHECK(S >= 1 && K % S == 0, "lt_plan_split: S must divide K");
  Plan p;
  TORCH_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  const int64_t ks = K / S;
  cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, ks, N, K);
  cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, ks, M, K);
  cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_32F, N, M, N);
  const int32_t bc = (int32_t)S;
  const int64_t sab = ks, sc = M * N;
  cublasLtMatrixLayoutSetAttribute(p.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
  cublasLtMatrixLayoutSetAttribute(p.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sab, sizeof(sab));
  cublasLtMatrixLayoutSetAttribute(p.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
  cublasLtMatrixLayoutSetAttribute(p.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sab, sizeof(sab));
  cublasLtMatrixLayoutSetAttribute(p.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
  cublasLtMatrixLayoutSetAttribute(p.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t ws = (size_t)ws_bytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  uint32_t red_mask = (uint32_t)CUBLASLT_REDUCTION_SCHEME_MASK;  // FP32 output: any scheme is FP32
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
                                       sizeof(red_mask));
  std::vector<cublasLtMatmulHeuristicResult_t> res((size_t)max_algos);
  int n = 0;
  cublasLtMatmulAlgoGetHeuristic(g_handle, p.desc, p.la, p.lb, p.lc, p.lc, pref, (int)max_algos, res.data(), &n);
  res.resize(n > 0 ? n : 0);
  for (const auto& r : res) p.algos.push_back(r);
  cublasLtMatmulPreferenceDestroy(pref);
  g_plans.push_back(p);
  return (int64_t)g_plans.size() - 1;
}

int64_t lt_num_algos(int64_t id) { return (int64_t)gllt::g_plans.at(id).algos.size(); }

// A plan holding ONE pinned configuration of algorithm `algo` (cublasLtMatmulAlgoInit + the config
// attributes, checked with cublasLtMatmulAlgoCheck); -1 if the library refuses it. Split-K is not offered here
// (splitK 1, reduction scheme NONE), so a BF16 output never holds partial sums.
int64_t lt_pin(int64_t M, int64_t N, int64_t K, int64_t algo, int64_t tile, int64_t stages, int64_t custom,
               int64_t inner, int64_t cluster, bool out_fp32) {
  using namespace gllt;
  if (g_handle == nullptr) TORCH_CHECK(cublasLtCreate(&g_handle) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  Plan p;
  TORCH_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&p.lc, out_fp32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
  const cudaDataType_t ct = out_fp32 ? CUDA_R_32F : CUDA_R_16BF;
  cublasLtMatmulHeuristicResult_t r{};
  if (cublasLtMatmulAlgoInit(g_handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)algo,
                             &r.algo) != CUBLAS_STATUS_SUCCESS)
    return -1;
  const uint32_t v_tile = (uint32_t)tile, v_stages = (uint32_t)stages, v_split = 1, v_red = 0, v_swz = 0;
  const uint32_t v_custom = (uint32_t)custom;
  const uint16_t v_inner = (uint16_t)inner, v_cluster = (uint16_t)cluster;
  bool ok = cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &v_tile, 4) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &v_stages, 4) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &v_split, 4) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &v_red, 4) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &v_swz, 4) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &v_custom, 4) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &v_inner, 2) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &v_cluster, 2) == CUBLAS_STATUS_SUCCESS;
  if (!ok) return -1;
  cublasLtMatmulHeuristicResult_t chk{};
  if (cublasLtMatmulAlgoCheck(g_handle, p.desc, p.la, p.lb, p.lc, p.lc, &r.algo, &chk) != CUBLAS_STATUS_SUCCESS) return -1;
  r.workspaceSize = chk.workspaceSize;
  r.state = CUBLAS_STATUS_SUCCESS;
  p.algos.push_back(r);
  g_plans.push_back(p);
  return (int64_t)g_plans.size() - 1;
}

// A copy of plan `id` whose algorithms run without a workspace. A pinned configuration that asks for a 4-byte
// workspace (its tile counter) then runs as the configuration's ssched kernel, and cuBLASLt puts no memset node in
// front of it.
int64_t gl_plan_nows(int64_t id) {
  using namespace gllt;
  Plan p = g_plans.at(id);
  for (auto& r : p.algos) r.workspaceSize = 0;
  g_plans.push_back(p);
  return (int64_t)g_plans.size() - 1;
}

int64_t gl_lt_ws(int64_t id, int64_t ai) { return (int64_t)gllt::g_plans.at(id).algos.at(ai).workspaceSize; }

int64_t lt_algo_info(int64_t id, int64_t ai) {  // splitK * 16 + reduction scheme
  const auto& r = gllt::g_plans.at(id).algos.at(ai);
  uint32_t splitk = 1, scheme = 0;
  size_t got = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &got);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &scheme, sizeof(scheme), &got);
  return (int64_t)splitk * 16 + (int64_t)scheme;
}

void lt_run(int64_t id, int64_t ai, torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ws) {
  using namespace gllt;
  const Plan& p = g_plans.at(id);
  const float alpha = 1.f, beta = 0.f;
  const auto& r = p.algos.at(ai);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous(), "lt_run: contiguous only");
  TORCH_CHECK((size_t)ws.numel() >= r.workspaceSize, "lt_run: workspace too small");
  const auto st = cublasLtMatmul(g_handle, p.desc, &alpha, w.data_ptr(), p.la, x.data_ptr(), p.lb, &beta,
                                 y.data_ptr(), p.lc, y.data_ptr(), p.lc, &r.algo, ws.data_ptr(), (size_t)ws.numel(),
                                 at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)st);
}
'''
_GLUE_FUNCS = ["attn_boundary", "ffn_boundary", "route_topk", "lt_plan", "lt_num_algos", "lt_run",
                      "lt_algo_info", "lt_pin", "lt_plan_split", "gl_rsum", "gl_route16", "gl_route",
                      "gl_plan_nows", "gl_lt_ws"]
_GLUE_FLAGS = ["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-lineinfo"]
_GLUE_BUILD = {"ext": None, "err": None, "thread": None, "s": None}
_GLUE_RECOMPUTE_MIN_T = 0
# Kernel modes (see the CUDA launchers) for T <= _GLUE_SMALL_MAX_T (the branch row is L2-hot there) and above.
_GLUE_SMALL_MAX_T = 1024
_GLUE_ATTN_MODES = (0, 3)
_GLUE_FFN_MODES = (0, 2)


def _glue_build():
    try:
        from torch.utils.cpp_extension import load_inline
        import hashlib
        t0 = time.perf_counter()
        src = _GLUE_DECL + _GLUE_LT_CPP + _GLUE_CU + " ".join(_GLUE_FLAGS)
        _GLUE_BUILD["ext"] = load_inline(
            name="prefill_glue_" + hashlib.sha1(src.encode()).hexdigest()[:10],
            cpp_sources=_GLUE_DECL + _GLUE_LT_CPP,
            cuda_sources=_GLUE_CU, functions=_GLUE_FUNCS, extra_cuda_cflags=_GLUE_FLAGS,
            extra_ldflags=["-lcublasLt"], verbose=False)
        _GLUE_BUILD["s"] = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        _GLUE_BUILD["err"] = e


def _glue_start_build():
    build_start(_GLUE_BUILD, _glue_build, "prefill_glue_build")


def _glue_ext():
    if _GLUE_BUILD["ext"] is None:
        _glue_start_build()
        _GLUE_BUILD["thread"].join()
        if _GLUE_BUILD["err"] is not None:
            raise RuntimeError(f"boundary / cuBLASLt extension build failed: {_GLUE_BUILD['err']}")
    return _GLUE_BUILD["ext"]


def _glue_consts(state, device):
    """The boundary constants exactly as SGLang's JIT boundary kernel receives them."""
    ab, fb = state["attn_boundary"], state["ffn_boundary"]
    ab._ensure_cached_weights(torch.bfloat16)
    fb._ensure_cached_weights(torch.bfloat16)
    assert ab._cc_alpha.numel() == HIDDEN and fb._cc_alpha.numel() == HIDDEN
    assert ab._pre_norm.has_weight and not ab._post_norm.has_weight and ab._post_norm_is_input_scale is False
    assert fb._pre_norm.has_weight and fb._post_norm.has_weight and fb._post_norm_is_input_scale is True
    return {"a1": ab._cc_alpha, "b1": ab._cc_beta, "w_pre": ab._cc_pre_weight,
            "post_eps1": float(ab._post_norm.eps), "pre_eps1": float(ab._pre_norm.eps),
            "a2": fb._cc_alpha, "b2": fb._cc_beta, "w_post": fb._cc_post_weight, "w_next": fb._cc_pre_weight,
            "post_eps2": float(fb._post_norm.eps), "pre_eps2": float(fb._pre_norm.eps),
            "grid": torch.cuda.get_device_properties(device).multi_processor_count}


# Dense BF16 GEMMs through cuBLASLt (the heuristic list's best beats F.linear by ~10% on the o GEMM at 16K and
# 1-3% elsewhere, partly because the no-workspace algorithms skip cuBLAS's memset node). The algorithm is chosen in
# prepare(), never in kernel_fn. For each tuned GEMM and each token count in
# _LT_TUNE_M (the five tests' and the scored shapes' T), _lt_tune_all times F.linear and every cuBLASLt heuristic
# algorithm (32 MiB workspace and none) and every pinned configuration (with and without workspace) on synthetic BF16
# inputs (fixed-seed randn; shapes and timing only) as
# CUDA-graph replays after a 512 MiB read, and keeps the fastest whose output is within 2% (of max |ref|) of an FP32
# reference of the same synthetic product. kernel_fn only looks the choice up in state["lt_choice"]; any other
# (GEMM, M) runs F.linear. BF16-output plans keep split-K only with FP32 partials (lt_plan's reduction filter).
_GLUE_LT_TAGS = ("qkv", "o", "unpooler", "router", "pooler")
# Interleaved timing rounds per candidate (median decides).
_GL_TUNE_ROUNDS = 9
# Charged to a candidate that uses a workspace: cuBLASLt puts a memset node in front of its kernel (in the layer the
# node plus its launch gaps took 5-7 us, a kernel-to-kernel gap 0.1-0.6 us; the tuner's own graphs start with it).
# The pooler takes no such candidate: it heads a graph branch beside the side stream's routing, and a memset node in
# front of it let the routing kernel take the GPU first (T = 16384: ~25 us of routing before the pooler).
_GL_WS_PENALTY_MS = 0.005
_LT_TUNE_M = (300, 600, 753, 1506, 3012, 4096, 16384)
# The pooler is tuned only at these M (elsewhere F.linear as SGLang); the router hi|lo GEMM at _GL_ROUTER_TUNE_M.
_GL_TUNE_M_BIG = (753, 3012, 4096, 16384)
_GL_ROUTER_TUNE_M = (753, 3012, 4096, 16384)
# Up to this M the router's candidates include split-K as a strided batch of S GEMMs (FP32 partials [S, T, 512],
# summed with the halves by gl_rsum on the side stream beside the pooler, off the critical path).
_GL_RSPLIT_MAX_M = 1536
_GL_RSPLITS = (2, 4, 8)
# Pinned cuBLASLt configurations [algo, tile, stages, splitK, reduction, swizzle, custom, inner, cluster] (cuBLASLt
# enum values) the tuner also times for these (GEMM, M), each with and without workspace, from grid sweeps (splitK 1
# only; the router's with FP32 output).
_LT_PINS = {
    ('o', 753): [[66, 495, 35, 1, 0, 0, 7, 0, 5], [66, 20, 35, 1, 0, 0, 0, 0, 5], [66, 20, 35, 1, 0, 0, 0, 0, 2]],
    ('o', 3012): [[66, 166, 35, 1, 0, 0, 0, 0, 3], [66, 197, 35, 1, 0, 0, 0, 0, 5], [66, 197, 35, 1, 0, 0, 0, 0, 2], [66, 189, 35, 1, 0, 0, 0, 0, 3]],
    ('qkv', 3012): [[66, 496, 35, 1, 0, 0, 7, 0, 2], [66, 413, 35, 1, 0, 0, 5, 0, 3]],
    ('unpooler', 753): [[66, 32, 35, 1, 0, 0, 4, 0, 3], [66, 495, 35, 1, 0, 0, 7, 0, 5]],
    ('unpooler', 3012): [[66, 166, 35, 1, 0, 0, 0, 0, 3], [66, 501, 35, 1, 0, 0, 7, 0, 5]],
    ('pooler', 753): [[66, 32, 35, 1, 0, 0, 5, 0, 3], [66, 32, 35, 1, 0, 0, 5, 0, 5]],
    ('o', 16384): [[66, 29, 35, 1, 0, 0, 1, 0, 3]],
    ('unpooler', 16384): [[66, 29, 35, 1, 0, 0, 1, 0, 3], [66, 407, 35, 1, 0, 0, 1, 0, 3]],
    ('pooler', 16384): [[66, 500, 35, 1, 0, 0, 7, 0, 5], [66, 503, 35, 1, 0, 0, 7, 0, 5], [66, 426, 35, 1, 0, 0, 5, 0, 3]],
    ('router', 16384): [[66, 408, 35, 1, 0, 0, 3, 0, 2], [66, 408, 35, 1, 0, 0, 3, 0, 5]],
}


def _glue_torch_gemm(x, w, out_fp32):
    return torch.mm(x, w.t(), out_dtype=torch.float32) if out_fp32 else _gemm(x, w)


def _glue_lt_call(x, w, y, state, tag, choice):
    ws = state["glue_ws"][tag] if choice[3] else state["glue_ws0"]
    _glue_ext().lt_run(choice[1], choice[2], x, w, y, ws)
    return y


def _lt_tune(x, w, state, tag, cold, out_fp32=False):
    """prepare only: times F.linear and every cuBLASLt heuristic algorithm for x @ w^T (x synthetic) as CUDA-graph
    replays after a cold-L2 read (512 MiB): every candidate whose output is within 2% of an FP32 reference of the
    same product is captured in its own graph, then all are replayed in _GL_TUNE_ROUNDS interleaved rounds (rotating
    order); the smallest median wins, a candidate that uses a workspace charged _GL_WS_PENALTY_MS (excluded for the
    pooler)."""
    ext = _glue_ext()
    m, k = x.shape
    n = w.shape[0]
    cands = [("torch",)]
    for ws_bytes, uses_ws in ((32 << 20, 1), (0, 0)):
        pid = ext.lt_plan(m, n, k, ws_bytes, 16, out_fp32)
        cands += [("lt", pid, ai, uses_ws) for ai in range(ext.lt_num_algos(pid))]
    for s in _GL_RSPLITS if tag == "router" and m <= _GL_RSPLIT_MAX_M else ():
        for ws_bytes, uses_ws in ((32 << 20, 1), (0, 0)):
            pid = ext.lt_plan_split(m, n, k, s, ws_bytes, 16)
            cands += [("split", pid, ai, uses_ws, s) for ai in range(ext.lt_num_algos(pid))]
    for cfg in _LT_PINS.get((tag, m), ()):
        pid = ext.lt_pin(m, n, k, cfg[0], cfg[1], cfg[2], cfg[6], cfg[7], cfg[8], out_fp32)
        if pid >= 0:
            cands.append(("lt", pid, 0, 1))
            cands.append(("lt", ext.gl_plan_nows(pid), 0, 0))
    ref = torch.mm(x, w.t(), out_dtype=torch.float32)
    scale = float(ref.abs().max()) + 1e-30
    y = torch.empty((m, n), dtype=torch.float32 if out_fp32 else torch.bfloat16, device=x.device)
    ys = {s: torch.empty((s, m, n), dtype=torch.float32, device=x.device) for s in {c[4] for c in cands
                                                                                   if c[0] == "split"}}
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    valid = []
    for c in cands:
        def run(c=c):
            if c[0] == "torch":
                return _gl_router_torch(x, state) if out_fp32 else torch.mm(x, w.t(), out=y)
            return _glue_lt_call(x, w, ys[c[4]] if c[0] == "split" else y, state, tag, c)
        try:
            out = run()
            out = out.sum(0) if c[0] == "split" else out
            if not float((out.float() - ref).abs().max()) / scale < 2e-2:
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            graph.replay()
        except Exception:  # noqa: BLE001 (an algorithm the library refuses at run time is skipped)
            continue
        valid.append((c, graph))
    if not valid:
        return ("torch",), float("nan"), float("nan")
    times = [[] for _ in valid]
    for r in range(_GL_TUNE_ROUNDS):
        for k in range(len(valid)):
            i = (r + k) % len(valid)
            cold.view(torch.int64).sum()
            ev0.record()
            valid[i][1].replay()
            ev1.record()
            ev1.synchronize()
            times[i].append(ev0.elapsed_time(ev1))
    med = [sorted(ts)[len(ts) // 2] for ts in times]
    pen = [0.0 if c[0] == "torch" or ext.gl_lt_ws(c[1], c[2]) == 0 else
           float("inf") if tag == "pooler" else _GL_WS_PENALTY_MS for c, _ in valid]
    best = min(range(len(valid)), key=lambda i: med[i] + pen[i])
    t_torch = next((med[i] for i, (c, _) in enumerate(valid) if c[0] == "torch"), float("nan"))
    choice = valid[best][0]
    del valid
    return choice, med[best], t_torch


def _lt_tune_all(state, device):
    """prepare only: the cuBLASLt choice for every (tuned GEMM, M in _LT_TUNE_M) -> state["lt_choice"]."""
    t0 = time.perf_counter()
    ext = _glue_ext()
    cold = torch.empty(512 << 20, dtype=torch.uint8, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261031)
    choices, lines = {}, []
    for tag, name in (("qkv", "qkv_gate"), ("o", "o"), ("unpooler", "unpooler"), ("pooler", "pooler")):
        w = state["dense"][name]
        for m in _GL_TUNE_M_BIG if tag == "pooler" else _LT_TUNE_M:
            x = torch.randn((m, w.shape[1]), generator=gen, device=device).to(torch.bfloat16)
            choice, t, t_torch = _lt_tune(x, w, state, tag, cold)
            choices[(tag, m)] = choice
            info = ext.lt_algo_info(choice[1], choice[2]) if choice[0] == "lt" else 16
            lines.append(f"{tag}:{m}={choice[0]}{'' if choice[0] == 'torch' else '/ws' + str(choice[3])}"
                         f"/sk{info // 16}r{info % 16} {t * 1e3:.1f}us (F.linear {t_torch * 1e3:.1f})")
            del x
    w = state["glue_router_cat"]
    for m in _GL_ROUTER_TUNE_M:
        x = torch.randn((m, w.shape[1]), generator=gen, device=device).to(torch.bfloat16)
        choice, t, t_torch = _lt_tune(x, w, state, "router", cold, out_fp32=True)
        choices[("router", m)] = choice
        info = ext.lt_algo_info(choice[1], choice[2]) if choice[0] == "lt" else 16
        lines.append(f"router:{m}={choice[0]}{'' if choice[0] == 'torch' else '/ws' + str(choice[3])}"
                     f"{'/S' + str(choice[4]) if choice[0] == 'split' else ''}"
                     f"/sk{info // 16}r{info % 16} {t * 1e3:.1f}us (torch.mm {t_torch * 1e3:.1f})")
        del x
    del cold
    state["lt_choice"] = choices
    print(f"[prefill] cuBLASLt choices tuned in prepare ({time.perf_counter() - t0:.1f} s, synthetic inputs, "
          f"cold-L2 graph replays): " + "; ".join(lines), flush=True)


def _glue_gemm(x, w, state, tag, out_fp32=False):
    """x [M, K] @ w [N, K]^T -> bf16 (or fp32) [M, N]: the cuBLASLt algorithm prepare chose for (tag, M), else
    F.linear (any GEMM or token count prepare did not tune, and FP32 output)."""
    choice = None if out_fp32 else state["lt_choice"].get((tag, x.shape[0]))
    if choice is None or choice[0] == "torch" or not x.is_contiguous() or not w.is_contiguous():
        return _glue_torch_gemm(x, w, out_fp32)
    y = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    return _glue_lt_call(x, w, y, state, tag, choice)


def _gl_router_torch(x, state):
    return torch.mm(x, state["router_cat_t"], out_dtype=torch.float32)


def _gl_router_gemm(x, state):
    """x [T, 8192] @ [hi | lo]^T in FP32 with the algorithm prepare chose for ("router", T), else torch.mm: [T, 512],
    or [S, T, 512] (split-K FP32 partials, a strided batch); _gl_router_logits sums them on the side stream."""
    choice = state["lt_choice"].get(("router", x.shape[0]))
    if choice is None or choice[0] == "torch" or not x.is_contiguous():
        return _gl_router_torch(x, state)
    shape = (choice[4],) if choice[0] == "split" else ()
    y = torch.empty(shape + (x.shape[0], 2 * N_EXPERTS), dtype=torch.float32, device=x.device)
    return _glue_lt_call(x, state["glue_router_cat"], y, state, "router", choice)


def _gl_router_logits(both):
    """The router GEMM's FP32 output -> logits [T, 256] = hi + lo (FP32; split-K partials summed s ascending)."""
    if both.dim() == 3:
        logits = torch.empty((both.shape[1], N_EXPERTS), dtype=torch.float32, device=both.device)
        _glue_ext().gl_rsum(both, logits)
        return logits
    return both[:, :N_EXPERTS] + both[:, N_EXPERTS:]


def _gl_route(both, state):
    """The router GEMM's FP32 output [T, 512] (hi | lo) -> (topk_weights fp32 [T, 8], topk_ids int32 [T, 8]): the
    halves' FP32 sum and SGLang's MuseSpark routing in one kernel."""
    tokens = both.shape[0]
    w = torch.empty((tokens, TOP_K), dtype=torch.float32, device=both.device)
    ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=both.device)
    _glue_ext().gl_route(both, state["glue_router_bias"], w, ids, 0.1767766952966369, 1e-15, 1.0)
    return w, ids


def _glue_attn_boundary(data, state, a):
    """-> (h bf16 [T, 8192], s1 fp32 [T, 8192] or None, rstd(a) fp32 [T] or None)."""
    c = state["glue_c"]
    ext = _glue_ext()
    tokens = a.shape[0]
    h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=a.device)
    if tokens >= _GLUE_RECOMPUTE_MIN_T:
        rstd = torch.empty((tokens,), dtype=torch.float32, device=a.device)
        ext.attn_boundary(data["stream"], a, c["a1"], c["b1"], c["w_pre"], rstd, rstd, h, False, c["post_eps1"],
                          c["pre_eps1"], c["grid"], _GLUE_ATTN_MODES[tokens > _GLUE_SMALL_MAX_T])
        return h, None, rstd
    s1 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=a.device)
    ext.attn_boundary(data["stream"], a, c["a1"], c["b1"], c["w_pre"], s1, s1, h, True, c["post_eps1"], c["pre_eps1"],
                      c["grid"], _GLUE_ATTN_MODES[tokens > _GLUE_SMALL_MAX_T])
    return h, s1, None


def _glue_ffn_boundary(data, state, xdg, a, f):
    """-> (next attention input bf16 [T, 8192], residual stream fp32 [T, 8192])."""
    c = state["glue_c"]
    ext = _glue_ext()
    _, s1, rstd = xdg
    tokens = f.shape[0]
    x = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=f.device)
    s2 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=f.device)
    mode = _GLUE_FFN_MODES[tokens > _GLUE_SMALL_MAX_T]
    if s1 is None:
        ext.ffn_boundary(data["stream"], a, f, rstd, c["a1"], c["b1"], c["a2"], c["b2"], c["w_post"], c["w_next"], s2,
                         x, True, c["post_eps2"], c["pre_eps2"], c["grid"], mode)
    else:
        ext.ffn_boundary(s1, f, f, s2, c["a1"], c["b1"], c["a2"], c["b2"], c["w_post"], c["w_next"], s2, x, False,
                         c["post_eps2"], c["pre_eps2"], c["grid"], mode)
    return x, s2


def _glue_route(both, state):
    """both fp32 [T, 512] = h @ [hi | lo]^T -> (topk_weights fp32 [T, 8], topk_ids int32 [T, 8]): SGLang's MuseSpark
    routing (one warp per token in the boundary extension)."""
    tokens = both.shape[0]
    w = torch.empty((tokens, TOP_K), dtype=torch.float32, device=both.device)
    ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=both.device)
    _glue_ext().route_topk(both, state["glue_router_bias"], w, ids, 0.1767766952966369, 1e-15, 1.0)
    return w, ids


def _glue_prepare(state, weights, device):
    """prepare: the boundary constants, the extension (joined), the cuBLASLt workspaces, the [hi | lo] router
    operand and the cuBLASLt choices."""
    state["glue_c"] = _glue_consts(state, device)  # boundary constants
    _glue_ext()
    state["glue_ws"] = {t: torch.empty(32 << 20, dtype=torch.uint8, device=device)
                                for t in _GLUE_LT_TAGS}  # cuBLASLt workspaces
    state["glue_ws0"] = torch.empty(0, dtype=torch.uint8, device=device)
    state["glue_router_cat"] = state["router_cat_t"].t().contiguous()  # [512, 8192] hi | lo
    state["glue_router_bias"] = weights["router_bias"].float().contiguous()
    _lt_tune_all(state, device)  # cuBLASLt choices for the dense GEMMs, tuned here on synthetic inputs

# ===== module k_moe.py =====

import time

import torch
import triton
import triton.language as tl

pass


# ------------------------------------------------------------------------------------------------ MoE GEMMs, T < 8192
# The local experts at T < BIG_MOE_MIN_TOKENS (both layer kinds) on warp-specialized NVFP4 x BF16 RS-wgmma grouped
# GEMMs (the same extension and bank also serve T >= 8192, see the section above _moe_for), built with
# torch.utils.cpp_extension.load_inline in a thread started at import (it overlaps prepare's other work).
# - Weight repack (prepare, lossless): the same E2M1 codes and the same E4M3 block-scale bytes, regrouped so each
#   (expert, CTA item, 64-wide K chunk) is one contiguous 9216-byte block: the item's 4 row blocks' code words in
#   per-thread wgmma A-fragment order (one int32 word = 8 codes of one k16 step, bits placed so that rotates and
#   masks extract them: _MX_POS), then their
#   scale bytes; K is permuted inside every 64-block (the activation rows the GEMMs read use the
#   same order), and w13's rows of every 64-row block are in that order too (GEMM1's accumulator row r = its output's
#   position r). In the kernel each code becomes a bf16 bit pattern (E2M1 * 2^-126, exact), each scale byte a bf16
#   (E4M3 * 2^117: bits (b << 4) + (237 << 7), exact for the positive normal E4M3 values prepare checks every scale
#   is; otherwise the fallback MoE path runs), and their product (<= 6 significant bits) is exact; the FP32 per-expert
#   global scale (x 2^9) is applied to the FP32 accumulator in the epilogue.
# - Per call: moe_route (1 CTA, on the router's side stream right after routing: local slot of every route, sorted by
#   expert; chunks of <= 128 rows, or 129..136 rows ("wide": an expert's tail of p <= min(8 nf, 56) rows spread over
#   ceil(p / 8) of its nf full chunks), ordered by row count: wide chunks, full chunks, then the partial ones),
#   pre_norm_scatter (pre-expert RMSNorm, FP32
#   math, of the raw pooler output into each routed row; 256 threads per token up to 1536 tokens, 512 above),
#   moe_persist_kernel<true> (one CTA per SM taking work items
#   from a queue: every chunk's GEMM1 row groups with SwiGLU
#   in the epilogue, then GEMM2 row groups that wait on per-chunk counters; tokens are the wgmma N dimension, the
#   chunk's rows rounded up to 16 (8 below 9 rows, 136 for a wide chunk); a chunk of <= 32 rows runs its GEMM1 as
#   "quad" items: two 256-row bank items at once, wgmma N = 8 / 16 / 32; at T <= 4096 the GEMM2 items of the last
#   <= 4 chunks of <= 32 rows run as two K halves combined in FP32; GEMM1's SiLU is g / (1 + exp(-g)); the consumers
#   stage each epilogue tile in the ring by stmatrix (a full 128- or 136-row tile in 128B-swizzled TMA boxes, written
#   out by one storer thread's TMA stores; the others by the storer warps)), then fin_sum_kernel (the post-expert norm,
#   (1 + w) before normalizing, eps 1e-8, then the routing weights, summed per token in route order, FP32; it reads y
#   through the route slots; 128 threads per token, routes two at a time, the rows of the later routes prefetched
#   into L2 first).
# - At T <= _MX_ROUTER_FIRST_MAX the router GEMM runs alone before the pooler (pooler_router, below).
# - Activations stay BF16 (rows, inter, y); accumulation is FP32. Nothing depends on routing values on the host.
_MX_CU = r'''// The fused NVFP4 x BF16 MoE GEMMs. A warp-specialized RS-wgmma kernel (one producer warpgroup feeding
// an 8-stage TMA / bulk-copy ring, two consumer warpgroups that dequantize the NVFP4 weights exactly into wgmma A
// registers; GEMM1 + SwiGLU, then GEMM2 items that wait on per-chunk GEMM1 counters) with a lean weight
// stream (E4M3 scale bytes -> bf16 with one prmt + one mad, exact for positive normal E4M3, which the host checks;
// rotate-friendly code words; one 9216-byte bulk copy per stage; K permuted inside every 64-block
// so a thread's codes of one row and stage share one scale) and
//  - QUAD GEMM1 items for chunks of <= 32 routed rows (two bank items = 512 weight rows at once, 4 m64 tiles per
//    consumer warpgroup, wgmma N = 8 / 16 / 32);
//  - every item's wgmma N = its chunk's row count rounded up to 16 (8 below 9 rows);
//  - a PERSISTENT launch (one CTA per SM; work items from a global queue sorted by item type; one ring for the CTA's
//    life, so no launch gap and no pipeline fill per item, and no empty CTAs of an upper-bound grid);
//  - (moe_gemms_split (every T): the <true> instance) wide chunks of 129..136 rows (wgmma N = 136) and, up to 4096
//    tokens, K-half GEMM2 items at the queue's end (FP32 partials combined by the storers);
//  - an ASYNC epilogue: the consumers stage the bf16 tile in ring slots 5..7 (stmatrix) and start the next item;
//    three storer warps of the producer warpgroup store it (a full 128- or 136-row tile of moe_gemms_split: one
//    thread's TMA stores from 128B-swizzled boxes), publish GEMM1 row groups and return the slots;
//  - the producer hands each item's index, type and expert to the consumers in shared memory.
// Products e2m1 * e4m3 * 2^-9 stay exact in bf16; accumulation is FP32.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__
// ---- variant switches: each MoE build of k_moe._MX_VARIANTS sets some of them; with
// none set this source is the seed kernel.
//   MX_TQ    two-queue schedule: the quad chunks' GEMM1 items are a queue of their own that MX_TQ_MAX
//            CTAs start on, gated to shapes with K-half items; needs nch[8] (queue heads [4], [5])
//   MX_MMA   small-N items (N <= MX_MMA_MAXN) on mma.sync m16n8k16 instead of RS wgmma
#ifndef MX_TQ
#define MX_TQ 0
#endif
#ifndef MX_MMA
#define MX_MMA 0
#endif
#ifndef MX_LEAN
#define MX_LEAN 1
#endif
#ifndef MX_WTAIL
#define MX_WTAIL (7 * MX_WEXT)   // the longest tail spread over an expert's full chunks (seed: 56)
#endif
#ifndef MX_DIAG_L2Q
#define MX_DIAG_L2Q 0
#endif
#ifndef MX_DIAG_QHALF
#define MX_DIAG_QHALF 0
#endif
#if MX_TQ
#define MX_TQ_MAX 32   // CTAs that start on the quad-chunk GEMM1 items
#endif

static constexpr int KDIM = 4096;
static constexpr int KC = 64;
static constexpr int NKC = KDIM / KC;          // 64 K chunks
static constexpr int NCONS = 256;              // two consumer warpgroups
static constexpr int THREADS = NCONS + 128;    // + one producer warpgroup (one thread issues)
static constexpr int SUBN = 32;
static constexpr int CHUNK = 128;              // max tokens per tile
static constexpr int STAGES = 8;
#ifndef MX_WEXT
#define MX_WEXT 8      // a full chunk + a tail of <= MX_WEXT rows (8: the seed's 136; 16: 144)
#endif
static constexpr int WIDE = CHUNK + MX_WEXT;   // max rows of a chunk
static constexpr int TOK_STAGE = WIDE * 128;   // 17 KB: the token box (136 rows at most)
static constexpr int W_STAGE = 4 * 2048;       // 4 row blocks of 64 x 64 nibbles
static constexpr int S_STAGE = 4 * 256;        // 4 row blocks x 32 row pairs x 8 E4M3 bytes
static constexpr int WS_STAGE = W_STAGE + S_STAGE;   // 9216 B: one bulk copy
static constexpr int STAGE_BYTES = TOK_STAGE + WS_STAGE;   // 26 KB (multiple of 1024)
static constexpr int BAR_BYTES = 256;
static constexpr int SMEM_BYTES = 1024 + STAGES * STAGE_BYTES + BAR_BYTES;
static constexpr int QTOK = SUBN * 128;   // quad items (chunks of <= 32 rows): 4-KB token box, then two 9216-B blocks
static_assert(QTOK + 2 * WS_STAGE <= STAGE_BYTES, "quad stage does not fit");

// ---- wgmma helpers
// wgmma m64nNk16 bf16, A from registers, B K-major from shared memory (desc)
__device__ __forceinline__ void wgmma_rs_n8(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3}, "
    "{%4, %5, %6, %7}, "
    "%8, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n16(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, "
    "{%8, %9, %10, %11}, "
    "%12, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n32(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
    "{%16, %17, %18, %19}, "
    "%20, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n64(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, "
    "%36, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n96(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, "
    "{%48, %49, %50, %51}, "
    "%52, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n128(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
    "{%64, %65, %66, %67}, "
    "%68, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n48(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, "
    "{%24, %25, %26, %27}, "
    "%28, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n80(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, "
    "{%40, %41, %42, %43}, "
    "%44, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n112(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, "
    "{%56, %57, %58, %59}, "
    "%60, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n144(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, "
    "{%72, %73, %74, %75}, "
    "%76, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n152(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, "
    "{%76, %77, %78, %79}, "
    "%80, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_rs_n136(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
    "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, "
    "%46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, "
    "{%68, %69, %70, %71}, "
    "%72, 1, 1, 1, 0;\n"
    "}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
      "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
      "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
      "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
      "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
template <> __device__ __forceinline__ void wgmma_rs<136>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n136(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<144>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n144(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<152>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n152(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n8(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n16(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n32(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n64(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n96(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n128(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n48(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<80>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n80(d, a, desc); }
template <> __device__ __forceinline__ void wgmma_rs<112>(float* d, const uint32_t* a, uint64_t desc) { wgmma_rs_n112(d, a, desc); }
// ---- end of the wgmma helpers

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEV void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
DEV void mbar_arrive_cnt(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(cnt) : "memory");
}
// barrier words after the ring's full[8] / empty[8] mbarriers: the item index the producer hands to the consumers [2],
// the two "tile staged" mbarriers (item k: barrier k & 1, 8 consumer-warp arrivals) and the item index the consumers
// hand to the storers [2]
#define MX_BAR_ITEM (2 * STAGES)
#define MX_BAR_STAGED (2 * STAGES + 1)
#define MX_BAR_STGINFO (2 * STAGES + 3)
#define MX_BAR_SHARE (2 * STAGES + 4)   // split items: the storers' flag result (one int)
#define MX_BAR_ITYPE (2 * STAGES + 5)   // [2] x (item type, expert): producer -> consumers, per sequence parity
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE_%=;\n"
      "bra WAIT_%=;\n"
      "DONE_%=:\n"
      "}\n" :: "r"(bar), "r"(parity) : "memory");
}
DEV void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
      :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int R> DEV void fence_regs(uint32_t (&a)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
DEV void cons_sync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }

DEV uint32_t bmul_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV uint32_t bmul_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
// one k16 step of a thread's A fragment (rows g, g+8; k 2t, 2t+1, 2t+8, 2t+9) from its code word (_MX_POS layout:
// 5 lop3 + 3 shf + 1 shl per 8 codes) and its scale pair S = (scale row g, scale row g+8) as bf16x2
// (e4m3 * 2^117); products e2m1 * e4m3 * 2^-9, exact.
DEV void dequant_word(uint32_t q, uint32_t S, uint32_t* a) {
  const uint32_t CM = 0x81C081C0u;   // bits 6..8 and 15 of both bf16 halves
  const uint32_t r0 = __funnelshift_l(q, q, 20) & CM;
  const uint32_t r1 = __funnelshift_l(q, q, 26) & CM;
  const uint32_t r2 = __funnelshift_l(q, q, 30) & CM;
  const uint32_t r3 = (q & 0x80C080C0u) | ((q << 8) & 0x01000100u);
  a[0] = bmul_lo(r0, S);
  a[1] = bmul_hi(r1, S);
  a[2] = bmul_lo(r2, S);
  a[3] = bmul_hi(r3, S);
}
// this warpgroup's two row blocks (slots 2wg, 2wg+1) of one stage -> 32 A registers [block][k16 step][4].
// K-permuted bank: position 16 j + 8 hh + 2 tt + bb of a 64-block holds k = 16 tt + 4 j + 2 hh + bb (the xs / inter
// activation rows use the same order), so a thread's 16 codes per row and stage form ONE 16-wide scale block (its
// lane & 3): one E4M3 pair (rows g, g + 8) per tile; the stage's scale bytes are [wg][thread][tile][row half].
DEV void dequant_stage(const uint8_t* st, int wg, int t, uint32_t (&a)[32]) {
  const uint32_t sc = *(const uint32_t*)(st + TOK_STAGE + W_STAGE + wg * 512 + t * 4);
  const uint32_t S0 = __byte_perm(sc, 0u, 0x4140u) * 16u + 0x76807680u;
  const uint32_t S1 = __byte_perm(sc, 0u, 0x4342u) * 16u + 0x76807680u;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int slot = wg * 2 + i;
    const uint4 q = *(const uint4*)(st + TOK_STAGE + slot * 2048 + t * 16);
    const uint32_t S = i ? S1 : S0;
    dequant_word(q.x, S, &a[i * 16 + 0]);
    dequant_word(q.y, S, &a[i * 16 + 4]);
    dequant_word(q.z, S, &a[i * 16 + 8]);
    dequant_word(q.w, S, &a[i * 16 + 12]);
  }
}

template <int N>
DEV void issue_n(float* acc0, float* acc1, const uint32_t (&a)[32], uint32_t bbase) {
  // wgmma smem descriptor of K-major 128B-swizzled rows (8-row groups 1024 B apart) at bbase + 32 j: shared addresses
  // are < 2^18 and 16-B aligned, so the 14-bit start-address field is (bbase >> 4) + 2 j; bit 16 (LBO = 1), stride
  // 1024 B (>> 4 = 64) at bit 32, 128B swizzle (bit 62).
  const uint32_t lo = (bbase >> 4) | 0x10000u;
  constexpr uint32_t HI = 64u | (1u << 30);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint64_t d = ((uint64_t)HI << 32) | (uint64_t)(lo + 2u * j);
    wgmma_rs<N>(acc0, &a[j * 4], d);
    wgmma_rs<N>(acc1, &a[16 + j * 4], d);
  }
}
// consumer K loop for a fixed wgmma N: wait full stage, dequantize this WG's A fragments, issue wgmma RS; the
// stage is released one step later, once the wgmma that read it retired (wait<1>). Stages 61 and 62 (ring slots 5 and
// 6) are not released here and stage 63 (slot 7) never is: the epilogue stages its tile in slots 5..7 and the storers
// return them after storing it, while the producer already streams the next item's first stages into slots 0..4.
template <int N, int NST = NKC>
DEV void cons_loop(uint8_t* smem, uint32_t full0, uint32_t empty0, int wg, int t, int lane,
                   float (&acc0)[WIDE / 2], float (&acc1)[WIDE / 2]) {
  uint32_t a0[32], a1[32];
  for (int kc = 0; kc < NST; kc += 2) {
    const int s0 = kc % STAGES, s1 = (kc + 1) % STAGES;
    const uint32_t ph0 = (kc / STAGES) & 1, ph1 = ((kc + 1) / STAGES) & 1;
    uint8_t* st0 = smem + s0 * STAGE_BYTES;
    uint8_t* st1 = smem + s1 * STAGE_BYTES;
    const bool rel = kc != NST - 2;
    mbar_wait(full0 + 8 * s0, ph0);
    dequant_stage(st0, wg, t, a0);
    wgmma_fence();
    issue_n<N>(acc0, acc1, a0, smem_u32(st0));
    wgmma_commit();
    wgmma_wait<1>();
    fence_regs(a1);
    if (kc > 0 && lane == 0 && rel) mbar_arrive(empty0 + 8 * ((kc - 1) % STAGES));
    mbar_wait(full0 + 8 * s1, ph1);
    dequant_stage(st1, wg, t, a1);
    wgmma_fence();
    issue_n<N>(acc0, acc1, a1, smem_u32(st1));
    wgmma_commit();
    wgmma_wait<1>();
    fence_regs(a0);
    if (lane == 0 && rel) mbar_arrive(empty0 + 8 * s0);
  }
  wgmma_wait<0>();
  fence_regs(a0); fence_regs(a1);
}

// the K loop for N > 136 (chunks of up to 144 rows): the A fragments double-buffered per ROW BLOCK (16 + 16
// registers) instead of per stage (32 + 32), so 144 accumulators fit without the compiler serializing the wgmmas (C7512).
// Order per stage: dequant block 0 -> wgmma(acc0); wait<1> (the previous stage's block-1 wgmma retired: its registers
// and the previous stage are free) -> release the previous stage; dequant block 1 -> wgmma(acc1). Same release set as
// cons_loop (stages 0..NST-4; the last three slots hold the epilogue tile).
DEV void dequant_blk(const uint8_t* st, int wg, int t, int i, uint32_t (&a)[16]) {
  const uint32_t sc = *(const uint32_t*)(st + TOK_STAGE + W_STAGE + wg * 512 + t * 4);
  const uint32_t S = __byte_perm(sc, 0u, i ? 0x4342u : 0x4140u) * 16u + 0x76807680u;
  const uint4 q = *(const uint4*)(st + TOK_STAGE + (wg * 2 + i) * 2048 + t * 16);
  dequant_word(q.x, S, &a[0]);
  dequant_word(q.y, S, &a[4]);
  dequant_word(q.z, S, &a[8]);
  dequant_word(q.w, S, &a[12]);
}
template <int N>
DEV void issue_blk(float* acc, const uint32_t (&a)[16], uint32_t bbase) {
  const uint32_t lo = (bbase >> 4) | 0x10000u;
  constexpr uint32_t HI = 64u | (1u << 30);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint64_t d = ((uint64_t)HI << 32) | (uint64_t)(lo + 2u * j);
    wgmma_rs<N>(acc, &a[j * 4], d);
  }
}
template <int N, int NST = NKC>
DEV void cons_loop_lean(uint8_t* smem, uint32_t full0, uint32_t empty0, int wg, int t, int lane,
                        float (&acc0)[WIDE / 2], float (&acc1)[WIDE / 2]) {
  uint32_t a0[16], a1[16];
  for (int kc = 0; kc < NST; ++kc) {
    const int s = kc % STAGES;
    uint8_t* st = smem + s * STAGE_BYTES;
    mbar_wait(full0 + 8 * s, (kc / STAGES) & 1);
    dequant_blk(st, wg, t, 0, a0);
    wgmma_fence();
    issue_blk<N>(acc0, a0, smem_u32(st));
    wgmma_commit();
    wgmma_wait<1>();
    fence_regs(a1);
    if (kc > 0 && kc - 1 <= NST - 4 && lane == 0) mbar_arrive(empty0 + 8 * ((kc - 1) % STAGES));
    dequant_blk(st, wg, t, 1, a1);
    wgmma_fence();
    issue_blk<N>(acc1, a1, smem_u32(st));
    wgmma_commit();
    wgmma_wait<1>();
    fence_regs(a0);
  }
  wgmma_wait<0>();
  fence_regs(a0); fence_regs(a1);
}

DEV float silu_f(float g) { return g / (1.f + __expf(-g)); }

// a GEMM2 epilogue block (64 features x N tokens of one warpgroup, this warp's 16 features at sb) staged as y [token][SROW
// 264] by stmatrix.trans: the fragment's 8x8 matrices (8 features x 8 tokens: row half h, n8 block j) are stored
// transposed, 8 token rows of 8 consecutive features (16 B; pitch 528 B: conflict-free); lane l addresses row l & 7 of
// matrix l >> 3. Values as __float2bfloat16(acc * gsc).
template <int N>
DEV void stage_y(const float (&acc)[WIDE / 2], __nv_bfloat16* sb, float gsc, int lane) {
  constexpr int SROW = 264;
  const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
  for (int j = 0; j < N / 8; j += 2) {
    uint32_t p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (j + 1 < N / 8 || k < 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * j + 2 * k] * gsc, acc[4 * j + 2 * k + 1] * gsc);
        p[k] = *reinterpret_cast<uint32_t*>(&v);
      }
    }
    if (j + 1 < N / 8) {   // matrices (h 0, j), (h 1, j), (h 0, j + 1), (h 1, j + 1)
      const uint32_t a = smem_u32(sb + (8 * (j + (mi >> 1)) + mr) * SROW + 8 * (mi & 1));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(a), "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]) : "memory");
    } else {               // the last n8 block of an odd count: matrices (h 0, j), (h 1, j)
      const uint32_t a = smem_u32(sb + (8 * j + mr) * SROW + 8 * (mi & 1));
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n"
                   :: "r"(a), "r"(p[0]), "r"(p[1]) : "memory");
    }
  }
}

// as stage_y, into the 128B-swizzled layout of four TMA boxes {64 features, N tokens} (box b = features 64 b.., N * 128 B
// apart from sw0, 1024-B aligned): token row t at t * 128 B, the 16-B chunk c of its 64 features at (c ^ (t & 7)) * 16.
// blk = this warp's box, c0 = its first chunk (16 features = chunks c0, c0 + 1)
template <int N>
DEV void stage_y_sw(const float (&acc)[WIDE / 2], uint32_t sw0, int blk, int c0, float gsc, int lane) {
  const int mi = lane >> 3, mr = lane & 7;
  const uint32_t box = sw0 + blk * (N * 128);
#pragma unroll
  for (int j = 0; j < N / 8; j += 2) {
    uint32_t p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (j + 1 < N / 8 || k < 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * j + 2 * k] * gsc, acc[4 * j + 2 * k + 1] * gsc);
        p[k] = *reinterpret_cast<uint32_t*>(&v);
      }
    }
    const int t = 8 * (j + (mi >> 1)) + mr;   // matrices (h 0, j), (h 1, j), (h 0, j + 1), (h 1, j + 1)
    const uint32_t a = box + t * 128 + (((c0 + (mi & 1)) ^ (t & 7)) << 4);
    if (j + 1 < N / 8) {
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(a), "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]) : "memory");
    } else {   // the last n8 block of an odd count: matrices (h 0, j), (h 1, j) (lanes 0..15 address them)
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n"
                   :: "r"(a), "r"(p[0]), "r"(p[1]) : "memory");
    }
  }
}

// a GEMM1 epilogue block: silu(gate) x up of 64 features x N tokens of one warpgroup (gate / up accumulators of the same
// rows: w13's rows of every 64-row block are in GEMM2's K-permuted order, so accumulator row r of the block is inter
// position r), staged as [token][SROW] by stmatrix.trans like stage_y (this warp's 16 positions at sb). TH has no
// effect (here and in stage_g1_sw; cons_item / cons_quad only pass it down): every instance computes silu_f.
template <int N, int SROW, bool TH, int AN>
DEV void stage_g1(const float (&ga)[AN], const float (&ua)[AN], __nv_bfloat16* sb, float gsc, int lane) {
  const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
  for (int j = 0; j < N / 8; j += 2) {
    uint32_t p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (j + 1 < N / 8 || k < 2) {
        const int i = 4 * j + 2 * k;
        const float g0 = ga[i] * gsc, u0 = ua[i] * gsc, g1 = ga[i + 1] * gsc, u1 = ua[i + 1] * gsc;
        __nv_bfloat162 v = __floats2bfloat162_rn(silu_f(g0) * u0, silu_f(g1) * u1);
        p[k] = *reinterpret_cast<uint32_t*>(&v);
      }
    }
    if (j + 1 < N / 8) {
      const uint32_t a = smem_u32(sb + (8 * (j + (mi >> 1)) + mr) * SROW + 8 * (mi & 1));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(a), "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]) : "memory");
    } else {
      const uint32_t a = smem_u32(sb + (8 * j + mr) * SROW + 8 * (mi & 1));
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n"
                   :: "r"(a), "r"(p[0]), "r"(p[1]) : "memory");
    }
  }
}
// as stage_g1 for N = 128 / 136, into the 128B-swizzled layout of the TMA box {64, N} of this warpgroup (box at sw0 +
// wg * N * 128 B): token row t at t * 128 B, 16-B chunk c (positions 8c..8c+7) at (c ^ (t & 7)) * 16; c0 = this warp's
// chunk
template <int N, bool TH>
DEV void stage_g1_sw(const float (&ga)[WIDE / 2], const float (&ua)[WIDE / 2], uint32_t box, int c0, float gsc,
                     int lane) {
  const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
  for (int j = 0; j < N / 8; j += 2) {
    uint32_t p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (j + 1 < N / 8 || k < 2) {
        const int i = 4 * j + 2 * k;
        const float g0 = ga[i] * gsc, u0 = ua[i] * gsc, g1 = ga[i + 1] * gsc, u1 = ua[i + 1] * gsc;
        __nv_bfloat162 v = __floats2bfloat162_rn(silu_f(g0) * u0, silu_f(g1) * u1);
        p[k] = *reinterpret_cast<uint32_t*>(&v);
      }
    }
    const int t = 8 * (j + (mi >> 1)) + mr;
    const uint32_t a = box + t * 128 + (((c0 + (mi & 1)) ^ (t & 7)) << 4);
    if (j + 1 < N / 8) {
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(a), "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]) : "memory");
    } else {
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n"
                   :: "r"(a), "r"(p[0]), "r"(p[1]) : "memory");
    }
  }
}

#if MX_MMA
DEV void dequant_stage4(const uint8_t* st, int wg, int t, uint32_t (&a)[64]);
// ---- small-N items on mma.sync: for wgmma N <= MX_MMA_MAXN the RS wgmma's fixed cost (~13 cycles per
// m64nNk16 at N <= 16, measured) and its fence / commit / wait chain dominate a stage; mma.sync m16n8k16 runs at ~1.5
// cycles per op per SM and takes the SAME A fragment (warp w of the warpgroup = rows 16 w .. 16 w + 15 of the m64 tile)
// and gives the SAME accumulator layout (wgmma register 4 j + r = n8 block j's register r), so the dequant and the
// epilogues are unchanged. B (the token rows) comes from the stage's 128B-swizzled K-major token box by ldmatrix.
#ifndef MX_MMA_MAXN
#define MX_MMA_MAXN 16
#endif
DEV void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// B fragments of one stage: token rows 0 .. N-1 (row n at n * 128 B, 16-B chunk c at (c ^ (n & 7)) * 16), k16 step j =
// chunks 2 j (k 0..7) and 2 j + 1 (k 8..15); one ldmatrix.x4 per n8 block and pair of k16 steps
template <int N>
DEV void load_bfrag(uint32_t tok, int lane, uint32_t (&b)[N / 8][4][2]) {
#pragma unroll
  for (int jn = 0; jn < N / 8; ++jn) {
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const int n = 8 * jn + (lane & 7), c = 4 * pp + (lane >> 3);
      uint32_t r0, r1, r2, r3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(tok + n * 128 + ((c ^ (n & 7)) << 4)) : "memory");
      b[jn][2 * pp][0] = r0; b[jn][2 * pp][1] = r1;
      b[jn][2 * pp + 1][0] = r2; b[jn][2 * pp + 1][1] = r3;
    }
  }
}
// as cons_loop (two m64 tiles per warpgroup) on mma.sync; a stage is released as soon as this warp's reads of it are in
// registers (stages NST-3 .. NST-1, ring slots 5..7, are held for the epilogue's staging, as in cons_loop). The k16
// steps accumulate into NJ separate FP32 copies (step j -> copy j % NJ), summed in a fixed order after the K loop, so
// the dependent mma chain is 4 / NJ deep per stage instead of 4.
template <int N, int NST = NKC>
DEV void cons_loop_m(uint8_t* smem, uint32_t full0, uint32_t empty0, int wg, int t, int lane,
                     float (&acc0)[WIDE / 2], float (&acc1)[WIDE / 2]) {
  constexpr int NJ = N <= 8 ? 4 : 4;
  float c0[NJ][N / 2], c1[NJ][N / 2];
#pragma unroll
  for (int q = 0; q < NJ; ++q)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) { c0[q][i] = 0.f; c1[q][i] = 0.f; }
  for (int kc = 0; kc < NST; ++kc) {
    const int s = kc % STAGES;
    uint8_t* st = smem + s * STAGE_BYTES;
    mbar_wait(full0 + 8 * s, (kc / STAGES) & 1);
    uint32_t b[N / 8][4][2];
    load_bfrag<N>(smem_u32(st), lane, b);
    uint32_t a[32];
    dequant_stage(st, wg, t, a);
    __syncwarp();
    if (lane == 0 && kc < NST - 3) mbar_arrive(empty0 + 8 * s);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int jn = 0; jn < N / 8; ++jn) {
        mma_bf16(&c0[j % NJ][4 * jn], &a[j * 4], b[jn][j][0], b[jn][j][1]);
        mma_bf16(&c1[j % NJ][4 * jn], &a[16 + j * 4], b[jn][j][0], b[jn][j][1]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    float x0 = c0[0][i], x1 = c1[0][i];
#pragma unroll
    for (int q = 1; q < NJ; ++q) { x0 += c0[q][i]; x1 += c1[q][i]; }
    acc0[i] = x0; acc1[i] = x1;
  }
}
// as cons_loop4 (quad items: four m64 tiles per warpgroup) on mma.sync, with NJ accumulator copies as cons_loop_m
template <int N>
DEV void cons_loop4_m(uint8_t* smem, uint32_t full0, uint32_t empty0, int wg, int t, int lane, float (&acc)[4][N / 2]) {
  constexpr int NJ = N <= 8 ? 4 : 2;
  float c[NJ][4][N / 2];
#pragma unroll
  for (int q = 0; q < NJ; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int r = 0; r < N / 2; ++r) c[q][i][r] = 0.f;
  for (int kc = 0; kc < NKC; ++kc) {
    const int s = kc % STAGES;
    uint8_t* st = smem + s * STAGE_BYTES;
    mbar_wait(full0 + 8 * s, (kc / STAGES) & 1);
    uint32_t b[N / 8][4][2];
    load_bfrag<N>(smem_u32(st), lane, b);
    uint32_t a[64];
    dequant_stage4(st, wg, t, a);
    __syncwarp();
    if (lane == 0 && kc < NKC - 3) mbar_arrive(empty0 + 8 * s);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int jn = 0; jn < N / 8; ++jn) mma_bf16(&c[j % NJ][i][4 * jn], &a[i * 16 + j * 4], b[jn][j][0], b[jn][j][1]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int r = 0; r < N / 2; ++r) {
      float x = c[0][i][r];
#pragma unroll
      for (int q = 1; q < NJ; ++q) x += c[q][i][r];
      acc[i][r] = x;
    }
}

#endif
// consumers of one item (one row group of one chunk of expert e): K loop, then the bf16 tile staged in ring slots 5..7
// (GEMM1: silu(gate) * up, GEMM2: y; x the expert's global scale). The ring runs on across the CTA's items (64 stages =
// 8 ring turns, so every barrier parity repeats per item), so the next item's first stages land in slots 0..4 meanwhile.
template <int N, bool G1, bool TH = false, bool TS = false>   // TS: GEMM2, N = 128, staged for TMA stores
DEV void cons_item(uint8_t* smem, uint32_t full0, uint32_t empty0, const int tid, const int e,
                   const float* __restrict__ gs) {
  constexpr int TILE_N = G1 ? 128 : 256;       // output features per item (N <= 136 tokens)
  constexpr int SROW = TILE_N + 8;             // staged row (bf16 elements), padded (the storers use the same pitch)
  const int wg = tid >> 7, t = tid & 127;
  const int warp = t >> 5, lane = t & 31;
  const float gsc = __ldg(gs + e) * 512.f;
  __nv_bfloat16* sO = (__nv_bfloat16*)(smem + 5 * STAGE_BYTES);   // [N tokens][SROW]
  float acc0[WIDE / 2], acc1[WIDE / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
#if MX_MMA
  if constexpr (N <= MX_MMA_MAXN) cons_loop_m<N>(smem, full0, empty0, wg, t, lane, acc0, acc1);
  else if constexpr (N > 136) cons_loop_lean<N>(smem, full0, empty0, wg, t, lane, acc0, acc1);
  else cons_loop<N>(smem, full0, empty0, wg, t, lane, acc0, acc1);
#else
  if constexpr (N > 136 && MX_LEAN) cons_loop_lean<N>(smem, full0, empty0, wg, t, lane, acc0, acc1);
  else cons_loop<N>(smem, full0, empty0, wg, t, lane, acc0, acc1);
#endif
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    asm volatile("" : "+f"(acc0[i]) :: "memory");
    asm volatile("" : "+f"(acc1[i]) :: "memory");
  }
  // every stage was waited on (all async writes landed) and every wgmma retired: the staging slots are free.
  cons_sync();
  if constexpr (G1) {   // inter positions wg * 64 + 16 warp + (0..15) (GEMM2's K-permuted order)
    if constexpr (TS) {
      static_assert(N == 128 || N == WIDE, "TMA-staged GEMM1 tiles are 128 or WIDE tokens");
      stage_g1_sw<N, TH>(acc0, acc1, smem_u32(sO) + wg * (N * 128), 2 * warp, gsc, lane);
    } else {
      stage_g1<N, SROW, TH>(acc0, acc1, sO + wg * 64 + warp * 16, gsc, lane);
    }
  } else {
    // y [token][feature] by stmatrix.trans (stage_y): features wg * 128 + 64 b + 16 warp + (0..15) of block b
    if constexpr (TS) {
      static_assert(N == 128 || N == WIDE, "TMA-staged GEMM2 tiles are 128 or WIDE tokens");
      stage_y_sw<N>(acc0, smem_u32(sO), 2 * wg, 2 * warp, gsc, lane);
      stage_y_sw<N>(acc1, smem_u32(sO), 2 * wg + 1, 2 * warp, gsc, lane);
    } else {
      stage_y<N>(acc0, sO + wg * 128 + warp * 16, gsc, lane);
      stage_y<N>(acc1, sO + wg * 128 + 64 + warp * 16, gsc, lane);
    }
  }
  // the caller hands the staged tile to the storer warps (producer warpgroup): they store it, publish GEMM1 row groups
  // and return the staging slots to the producer, while the consumers go on with the next item at once
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // staging writes before the ring's TMA reuse
}

// a K-half GEMM2 item (split items, the queue's last: 32 stages = 4 ring turns, so the ring parities repeat as for a
// whole item): the FP32 partial (unscaled) is staged in ring slots 5..7 as [N tokens][HFP] floats (features wg * 128
// + row, as cons_item's GEMM2 tile); the storers combine the two halves.
#define HFP 260
template <int N>
DEV void cons_half(uint8_t* smem, uint32_t full0, uint32_t empty0, const int tid) {
  const int wg = tid >> 7, t = tid & 127;
  const int warp = t >> 5, lane = t & 31;
  float* sF = (float*)(smem + 5 * STAGE_BYTES);
  const int r0 = warp * 16 + (lane >> 2), c0 = (lane & 3) * 2;
  float acc0[WIDE / 2], acc1[WIDE / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
#if MX_MMA
  if constexpr (N <= MX_MMA_MAXN) cons_loop_m<N, NKC / 2>(smem, full0, empty0, wg, t, lane, acc0, acc1);
  else cons_loop<N, NKC / 2>(smem, full0, empty0, wg, t, lane, acc0, acc1);
#else
  cons_loop<N, NKC / 2>(smem, full0, empty0, wg, t, lane, acc0, acc1);
#endif
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    asm volatile("" : "+f"(acc0[i]) :: "memory");
    asm volatile("" : "+f"(acc1[i]) :: "memory");
  }
  cons_sync();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    const int row = r0 + 8 * ((i >> 1) & 1);
    const int col = 8 * (i >> 2) + c0 + (i & 1);
    sF[col * HFP + wg * 128 + row] = acc0[i];
    sF[col * HFP + wg * 128 + 64 + row] = acc1[i];
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // staging writes before the ring's TMA reuse
}

// ---- quad GEMM1 items: a chunk of <= 32 rows; bank items tb and tb + 1 at once, 4 m64 tiles per warpgroup (tile 2b + i
// = slot 2wg + i of block b), wgmma N = 8 / 16 / 32 (per 256-row 64-K stage ~480 / 520 / 575 cycles vs ~606 for one
// bank item at N = 32 after another: the stage's fixed cost is shared by twice the rows).
DEV void dequant_stage4(const uint8_t* st, int wg, int t, uint32_t (&a)[64]) {
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const uint8_t* blk = st + QTOK + b * WS_STAGE;
    const uint32_t sc = *(const uint32_t*)(blk + W_STAGE + wg * 512 + t * 4);
    const uint32_t S0 = __byte_perm(sc, 0u, 0x4140u) * 16u + 0x76807680u;
    const uint32_t S1 = __byte_perm(sc, 0u, 0x4342u) * 16u + 0x76807680u;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 q = *(const uint4*)(blk + (wg * 2 + i) * 2048 + t * 16);
      const uint32_t S = i ? S1 : S0;
      uint32_t* ap = &a[(2 * b + i) * 16];
      dequant_word(q.x, S, ap + 0);
      dequant_word(q.y, S, ap + 4);
      dequant_word(q.z, S, ap + 8);
      dequant_word(q.w, S, ap + 12);
    }
  }
}
template <int N>
DEV void issue_n4(float (&acc)[4][N / 2], const uint32_t (&a)[64], uint32_t bbase) {
  const uint32_t lo = (bbase >> 4) | 0x10000u;
  constexpr uint32_t HI = 64u | (1u << 30);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint64_t d = ((uint64_t)HI << 32) | (uint64_t)(lo + 2u * j);
#pragma unroll
    for (int i = 0; i < 4; ++i) wgmma_rs<N>(acc[i], &a[i * 16 + j * 4], d);
  }
}
// (as cons_loop: stages 61..63, ring slots 5..7, are held for the epilogue's staging)
template <int N>
DEV void cons_loop4(uint8_t* smem, uint32_t full0, uint32_t empty0, int wg, int t, int lane, float (&acc)[4][N / 2]) {
  uint32_t a0[64], a1[64];
  constexpr int QST = MX_DIAG_QHALF ? NKC / 2 : NKC;   // DIAG (timing only): quad items over half of K
  for (int kc = 0; kc < QST; kc += 2) {
    const int s0 = kc % STAGES, s1 = (kc + 1) % STAGES;
    const uint32_t ph0 = (kc / STAGES) & 1, ph1 = ((kc + 1) / STAGES) & 1;
    uint8_t* st0 = smem + s0 * STAGE_BYTES;
    uint8_t* st1 = smem + s1 * STAGE_BYTES;
    const bool rel = kc != QST - 2;
    mbar_wait(full0 + 8 * s0, ph0);
    dequant_stage4(st0, wg, t, a0);
    wgmma_fence();
    issue_n4<N>(acc, a0, smem_u32(st0));
    wgmma_commit();
    wgmma_wait<1>();
    fence_regs(a1);
    if (kc > 0 && lane == 0 && rel) mbar_arrive(empty0 + 8 * ((kc - 1) % STAGES));
    mbar_wait(full0 + 8 * s1, ph1);
    dequant_stage4(st1, wg, t, a1);
    wgmma_fence();
    issue_n4<N>(acc, a1, smem_u32(st1));
    wgmma_commit();
    wgmma_wait<1>();
    fence_regs(a0);
    if (lane == 0 && rel) mbar_arrive(empty0 + 8 * s0);
  }
  wgmma_wait<0>();
  fence_regs(a0); fence_regs(a1);
}
// one quad GEMM1 item (row groups tb, tb + 1): 256 features at tb * 128 (WG w: feature blocks 2tb + w (block 0) and
// 2tb + 2 + w (block 1), in GEMM2's K-permuted order), staged in ring slots 5..7 like cons_item.
template <int N, bool TH = false>
DEV void cons_quad(uint8_t* smem, uint32_t full0, uint32_t empty0, const int tid, const int e,
                   const float* __restrict__ gs) {
  constexpr int TILE_N = 256;
  constexpr int SROW = TILE_N + 8;
  const int wg = tid >> 7, t = tid & 127;
  const int warp = t >> 5, lane = t & 31;
  const float gsc = __ldg(gs + e) * 512.f;
  __nv_bfloat16* sO = (__nv_bfloat16*)(smem + 5 * STAGE_BYTES);   // [N tokens][SROW]
  float acc[4][N / 2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) acc[i][j] = 0.f;
#if MX_MMA
  if constexpr (N <= MX_MMA_MAXN) cons_loop4_m<N>(smem, full0, empty0, wg, t, lane, acc);
  else cons_loop4<N>(smem, full0, empty0, wg, t, lane, acc);
#else
  cons_loop4<N>(smem, full0, empty0, wg, t, lane, acc);
#endif
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) asm volatile("" : "+f"(acc[i][j]) :: "memory");
  cons_sync();
  stage_g1<N, SROW, TH>(acc[0], acc[1], sO + wg * 64 + warp * 16, gsc, lane);         // block 0: tb
  stage_g1<N, SROW, TH>(acc[2], acc[3], sO + 128 + wg * 64 + warp * 16, gsc, lane);   // block 1: tb + 1
  // the caller hands the staged tile to the storer warps (producer warpgroup): they store it, publish GEMM1 row groups
  // and return the staging slots to the producer, while the consumers go on with the next item at once
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // staging writes before the ring's TMA reuse
}

// Work items of one chunk of <= 128 routed rows of one expert:
// G1: 32 row groups of 128 features (WG w: gate block 2tb+w, up block 64+2tb+w), out = silu(g)*u [rows, 4096]
// G2: 16 row groups of 256 rows (WG w: blocks 4tb+2w, 4tb+2w+1), out = y [rows, 4096]
struct TMaps { CUtensorMap m1[5]; CUtensorMap m2[5]; CUtensorMap m3[2]; };   // token-row maps, box {64, 32 * (i + 1)},
// [4]: {64, 136}; m3: y with boxes {64, 128} and {64, 136} (TMA stores of GEMM2 tiles, moe_gemms_split)

// queue index w -> (GEMM, chunk, row group): [0, 32 nch) GEMM1 chunk-major, then [32 nch, 48 nch) GEMM2 chunk-major
DEV void decode_item(int w, const int nch, const int4* __restrict__ chunks, bool& g1, int& c, int& tb, int4& ch) {
  g1 = w < 32 * nch;
  if (g1) {
    c = w >> 5;
    tb = w & 31;
  } else {
    w -= 32 * nch;
    c = w >> 4;
    tb = w & 15;
  }
  ch = __ldg(chunks + c);
}

// split queue (moe_gemms_split): [0, 32 nch) GEMM1, [32 nch, 48 nch - 16 nsp) GEMM2 of chunks < nch - nsp, then the
// GEMM2 items of the last nsp chunks (all <= 32 rows) as K halves: h = w - (48 nch - 16 nsp), item j = h >> 1 (chunk
// nch - nsp + (j >> 4), row group j & 15), half h & 1. Returns 0 GEMM1, 1 GEMM2, 2 GEMM2 K half.
DEV int decode_item_s(int w, const int nch, const int nsp, const int4* __restrict__ chunks, int& c, int& tb, int& hf,
                      int& j, int4& ch) {
  int kind;
  if (w < 32 * nch) {
    kind = 0;
    c = w >> 5;
    tb = w & 31;
  } else if (w < 48 * nch - 16 * nsp) {
    kind = 1;
    w -= 32 * nch;
    c = w >> 4;
    tb = w & 15;
  } else {
    kind = 2;
    const int h = w - (48 * nch - 16 * nsp);
    j = h >> 1;
    hf = h & 1;
    c = nch - nsp + (j >> 4);
    tb = j & 15;
  }
  ch = __ldg(chunks + c);
  return kind;
}

// item type of queue index w (the queue is sorted by it; wgmma N = the chunk's rows rounded up to 16, 8 below 9 rows):
// GEMM1 0..5: N = 128, 112, 96, 80, 64, 48 (33..128 rows), quad 6, 7, 8: N = 32, 16, 8; GEMM2 9..17: N = 128, 112, 96,
// 80, 64, 48, 32, 16, 8; MX_END: no item (w < 0)
#define MX_END 18
DEV int item_type(int w, const int nch, const int4* __restrict__ chunks, int& c, int& tb, int4& ch) {
  if (w < 0) return MX_END;
  bool g1;
  decode_item(w, nch, chunks, g1, c, tb, ch);
  const int n = ch.z;
  if (g1) return n > 32 ? 8 - (n + 15) / 16 : n > 16 ? 6 : n > 8 ? 7 : 8;
  return n > 16 ? 17 - (n + 15) / 16 : n > 8 ? 16 : 17;
}
// split queue: types 0..17 as above, 18 / 19 / 20 = GEMM2 K halves N = 32 / 16 / 8, 22 / 23 = GEMM1 / GEMM2 of a
// wide chunk (129..136 rows, N = 136; each leads its GEMM's types); MX_END_S: no item
#define MX_END_S 21
DEV int item_type_s(int w, const int nch, const int nsp, const int4* __restrict__ chunks, int& c, int& tb, int4& ch) {
  if (w < 0) return MX_END_S;
  int hf, j;
  const int kind = decode_item_s(w, nch, nsp, chunks, c, tb, hf, j, ch);
  const int n = ch.z;
  if (kind == 0) return n > CHUNK ? 22 : n > 32 ? 8 - (n + 15) / 16 : n > 16 ? 6 : n > 8 ? 7 : 8;
  if (kind == 1) return n > CHUNK ? 23 : n > 16 ? 17 - (n + 15) / 16 : n > 8 ? 16 : 17;
  return n > 16 ? 18 : n > 8 ? 19 : 20;
}
template <bool SPLIT>
DEV int item_type_t(int w, const int nch, const int nsp, const int4* __restrict__ chunks, int& c, int& tb, int4& ch) {
  if constexpr (SPLIT) return item_type_s(w, nch, nsp, chunks, c, tb, ch);
  else return item_type(w, nch, chunks, c, tb, ch);
}

// GEMM1 and GEMM2 in one PERSISTENT launch, one CTA per SM. The producer thread takes work items from the queue
// (atomicAdd on ctl[1]; a chunk of <= 32 rows runs row groups 2j and 2j + 1 as one quad item, so the odd index is
// skipped), streams each item's 64 stages through the CTA's ring and hands the item index to the consumers in shared
// memory, published by the item's first full-barrier arrival (release / acquire). A GEMM2 item waits for its chunk's 32
// GEMM1 row groups: all of them were taken earlier by running CTAs that finish them without waiting, so the wait cannot
// deadlock. Every item is 64 stages (8 ring turns; a K half 32 stages = 4 turns): stage kc of any item uses ring slot
// kc % 8 with the barrier parities of the first item's stage kc. Epilogues stage in slots 5..7 while the next item's
// first stages stream in.
// ctl: [0] chunks (moe_route), [1] queue head, [2] CTAs finished; the last CTA to finish resets [1] and [2].
// SPLIT (moe_gemms_split, every T): ctl[3] = nsp (0 above 4096 tokens), the last nsp chunks' GEMM2 items run as K halves (see decode_item_s, cons_half and
// the storers); part = FP32 partials [16 * nsp items][2 halves][32 x 256], flags[16 * nsp] (zeroed by moe_route,
// reset by the second half).
// Only moe_persist_kernel<true> is launched (by moe_gemms_split); the <false> instance is never instantiated.
template <bool SPLIT>
__global__ void __launch_bounds__(THREADS, 1)
moe_persist_kernel(const __grid_constant__ TMaps tms,
                   const uint8_t* __restrict__ wq1, const float* __restrict__ gs1, __nv_bfloat16* __restrict__ out1,
                   const uint8_t* __restrict__ wq2, const float* __restrict__ gs2, __nv_bfloat16* __restrict__ out2,
                   const int4* __restrict__ chunks, int* __restrict__ ctl, int* __restrict__ done,
                   float* __restrict__ part, int* __restrict__ flags) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // stays .shared
  uint64_t* bars = (uint64_t*)(smem + STAGES * STAGE_BYTES);
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + STAGES);
  volatile int* item_s = (volatile int*)(bars + MX_BAR_ITEM);   // [2]: producer -> consumers, per sequence parity
  volatile int* item_t = (volatile int*)(bars + MX_BAR_ITYPE);   // [2][2]: the item's type and expert, likewise
  volatile int* stg_info = (volatile int*)(bars + MX_BAR_STGINFO);   // [2]: consumers -> storers
  const uint32_t staged = smem_u32(bars + MX_BAR_STAGED);   // [2] mbarriers, 8 bytes apart
  const int tid = threadIdx.x;
  const int nch = *(volatile const int*)ctl;
  const int nsp = SPLIT ? *(volatile const int*)(ctl + 3) : 0;
  const int total = 48 * nch + 16 * nsp;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 8);
    }
    mbar_init(staged, 8);
    mbar_init(staged + 8, 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (tid >= NCONS) {
    // producer warpgroup: give registers to the consumers, one thread issues every copy
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == NCONS) {
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)(tms.m1 + i)) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)(tms.m2 + i)) : "memory");
      }
      int g = 0;   // stages issued by this CTA
#if MX_TQ
      // two-queue schedule: the GEMM1 items of the quad chunks (<= 32 rows) are a queue of their own, which
      // ntq CTAs take first while the others run the big chunks' GEMM1 items; every CTA then goes big GEMM1 -> quad
      // GEMM1 -> GEMM2, so the item types each CTA sees stay in the consumers' order
      int cq = nch;   // first quad chunk (chunks are sorted by row count, largest first)
      for (int i = 0; i < nch; ++i)
        if (__ldg(chunks + i).z <= SUBN) { cq = i; break; }
      const int g1big = 32 * cq, nquad = 16 * (nch - cq);
      // the quad queue's head start only where moe_route made K-half items (T <= 4096): at T = 16384 it
      // measured 3.1% slower on the 16K sliding cell (paired vs one queue), so there every CTA starts on
      // the big GEMM1 items, as in the seed's single type-sorted queue
      const int ntq = nsp > 0 ? min(MX_TQ_MAX, nquad / 4) : 0;
      int ph = (int)blockIdx.x < ntq ? 1 : 0;
#endif
      for (int seq = 0;; ++seq) {
        int w, c = 0, tb = 0, nsub = 1, hf = 0, sj = 0, kind = 0;
        bool g1 = true;
        int4 ch = make_int4(0, 0, 0, 0);
        while (true) {   // take the next item (the odd row group of a quad chunk belongs to the even one)
#if MX_TQ
          if (ph == 0) {
            w = atomicAdd(ctl + 1, 1);
            if (w >= g1big) { ph = 1; continue; }
          } else if (ph == 1) {
            w = g1big + atomicAdd(ctl + 4, 1);
            if (w >= 32 * nch) { ph = 2; continue; }
          } else {
            w = 32 * nch + atomicAdd(ctl + 5, 1);
          }
#else
          w = atomicAdd(ctl + 1, 1);
#endif
          if (w >= total) break;
          if constexpr (SPLIT) {
            kind = decode_item_s(w, nch, nsp, chunks, c, tb, hf, sj, ch);
            g1 = kind == 0;
          } else {
            decode_item(w, nch, chunks, g1, c, tb, ch);
          }
          nsub = (ch.z + SUBN - 1) / SUBN;
          if (!(g1 && nsub == 1 && (tb & 1))) break;
        }
        // (moe_gemms_split is a programmatic dependent launch: the routed rows xs, the predecessor's output, are read
        // only after this; every CTA's producer passes here once, also when it gets no item)
        if (SPLIT && seq == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
        if (w >= total) {   // no work left: an arrival without data on ring slot 0 tells the consumers
          // every item is now held by a resident CTA: the counter-gated fin_sum may launch (PDL)
          asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
          item_s[seq & 1] = -1;
          item_t[2 * (seq & 1)] = SPLIT ? MX_END_S : MX_END;
          if (g >= STAGES) mbar_wait(empty0, ((g / STAGES) & 1) ^ 1);
          mbar_arrive(full0);
          break;
        }
        item_s[seq & 1] = w;
        {
          int c2, tb2;
          int4 ch2;
          item_t[2 * (seq & 1)] = item_type_t<SPLIT>(w, nch, nsp, chunks, c2, tb2, ch2);
          item_t[2 * (seq & 1) + 1] = ch.x;
        }
        const bool quad = g1 && nsub == 1;   // GEMM1 row groups tb, tb + 1 of a chunk of <= 32 rows at once
        const CUtensorMap* tmap_p = (g1 ? tms.m1 : tms.m2) + (nsub - 1);   // nsub 5: a wide chunk (136-row box)
        // a K half (SPLIT) streams stages k0 .. k0 + 31 of its item
        const int k0 = (SPLIT && kind == 2) ? hf * (NKC / 2) : 0;
        const int nst = (SPLIT && kind == 2) ? NKC / 2 : (MX_DIAG_QHALF && g1 && nsub == 1) ? NKC / 2 : NKC;
        const uint8_t* wsrc = (g1 ? wq1 : wq2) + ((size_t)(ch.x * (g1 ? 32 : 16) + tb) * NKC + k0) * WS_STAGE;
        if (!g1) {
          // GEMM2 reads GEMM1's output rows of this chunk: wait until all 32 GEMM1 row groups of the chunk stored them.
          const volatile int* d = done + c;
          while (true) {
            int v;
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(d) : "memory");
            if (v >= 32) break;
            __nanosleep(200);
          }
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
        }
        // per stage: the token box (32 rows for a quad item) + the item's 9216-B weight block(s), in one ring slot
        const uint32_t tx = quad ? QTOK + 2 * WS_STAGE : (nsub > 4 ? WIDE : nsub * SUBN) * 128 + WS_STAGE;
        for (int kc = 0; kc < nst; ++kc, ++g) {
          const int s = g % STAGES;
          if (g >= STAGES) mbar_wait(empty0 + 8 * s, ((g / STAGES) & 1) ^ 1);
          const uint32_t fb = full0 + 8 * s;
          const uint32_t st = smem_u32(smem + s * STAGE_BYTES);
          mbar_expect_tx(fb, tx);
          tma_load_2d(st, tmap_p, (k0 + kc) * KC, ch.y, fb);
          if (quad) {
#if MX_DIAG_L2Q
            const int kq = kc & 3;   // DIAG (timing only, wrong values): quad items re-read 4 L2-resident stages
#else
            const int kq = kc;
#endif
            bulk_g2s(st + QTOK, wsrc + (size_t)kq * WS_STAGE, WS_STAGE, fb);
            bulk_g2s(st + QTOK + WS_STAGE, wsrc + (size_t)(NKC + kq) * WS_STAGE, WS_STAGE, fb);
          } else {
            bulk_g2s(st + TOK_STAGE, wsrc + (size_t)kc * WS_STAGE, WS_STAGE, fb);
          }
        }
      }
    } else if (tid >= NCONS + 32) {
      // storer warps (3): copy each staged epilogue tile (ring slots 5..7) to global memory, publish GEMM1 row groups,
      // return the slots to the producer -- while the consumers already run the next item
      const int s_tid = tid - (NCONS + 32);
      const __nv_bfloat16* sO = (const __nv_bfloat16*)(smem + 5 * STAGE_BYTES);
      for (int seq = 0;; ++seq) {
        mbar_wait(staged + 8 * (seq & 1), (seq >> 1) & 1);
        const int w = stg_info[seq & 1];
        if (w < 0) break;
        bool g1;
        int c, tb;
        int4 ch;
        if constexpr (SPLIT) {
          int hf = 0, sj = 0;
          const int kind = decode_item_s(w, nch, nsp, chunks, c, tb, hf, sj, ch);
          g1 = kind == 0;
          if (kind == 2) {
            // K half: write this half's FP32 partial, publish it; the second half adds the first's, scales, stores y
            const float* sF = (const float*)(smem + 5 * STAGE_BYTES);
            volatile int* share = (volatile int*)(bars + MX_BAR_SHARE);
            const int nv = ch.z << 6;   // float4 vectors: rows x 64
            float* P = part + ((size_t)sj * 2 + hf) * (SUBN * 256);
            for (int idx = s_tid; idx < nv; idx += 96) {
              const int r = idx >> 6, v = idx & 63;
              *(float4*)(P + r * 256 + v * 4) = *(const float4*)(sF + r * HFP + v * 4);
            }
            asm volatile("bar.sync 2, 96;\n" ::: "memory");
            if (s_tid == 0) {
              __threadfence();
              const int old = atomicAdd(flags + sj, 1);
              if (old == 1) {
                __threadfence();
                flags[sj] = 0;   // both halves arrived: reset for the next call
              }
              *share = old;
            }
            asm volatile("bar.sync 2, 96;\n" ::: "memory");
            if (*share == 1) {
              const float* Q = part + ((size_t)sj * 2 + (hf ^ 1)) * (SUBN * 256);
              const float gsc = __ldg(gs2 + ch.x) * 512.f;
              for (int idx = s_tid; idx < nv; idx += 96) {
                const int r = idx >> 6, v = idx & 63;
                const float4 a = *(const float4*)(sF + r * HFP + v * 4);
                const float4 b = __ldcg((const float4*)(Q + r * 256 + v * 4));
                __nv_bfloat162 lo = __floats2bfloat162_rn((a.x + b.x) * gsc, (a.y + b.y) * gsc);
                __nv_bfloat162 hi = __floats2bfloat162_rn((a.z + b.z) * gsc, (a.w + b.w) * gsc);
                uint2 o;
                o.x = *reinterpret_cast<uint32_t*>(&lo);
                o.y = *reinterpret_cast<uint32_t*>(&hi);
                *(uint2*)(out2 + (size_t)(ch.y + r) * 4096 + tb * 256 + v * 4) = o;
              }
            }
            asm volatile("bar.sync 2, 96;\n" ::: "memory");   // every storer read share and the staged partial
            if (s_tid == 0) {
              if (*share == 1) {   // GEMM2 row group of chunk c stored (done[c] counts to 48)
                __threadfence();
                atomicAdd(done + c, 1);
              }
              mbar_arrive_cnt(empty0 + 8 * 5, 8);
              mbar_arrive_cnt(empty0 + 8 * 6, 8);
              mbar_arrive_cnt(empty0 + 8 * 7, 8);
            }
            continue;
          }
        } else {
          decode_item(w, nch, chunks, g1, c, tb, ch);
        }
        if (SPLIT && ch.z > CHUNK) {
          // a wide tile (types 22 / 23), staged in two (GEMM1) or four (GEMM2) swizzled {64, 136} boxes: 136 rows by
          // TMA stores from one thread (GEMM1: it waits for the writes and publishes), 129..135 rows by ld.shared / st.global
          const uint32_t sw0 = smem_u32(sO);
          const int nb = g1 ? 2 : 4;
          if (ch.z == WIDE) {
            if (s_tid == 0) {
              for (int b = 0; b < nb; ++b)
                asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                             :: "l"((uint64_t)(g1 ? tms.m2 + 4 : tms.m3 + 1)), "r"((g1 ? tb * 128 : tb * 256) + 64 * b),
                                "r"(ch.y), "r"(sw0 + b * (WIDE * 128))
                             : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              if (g1) {
                asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
                asm volatile("fence.proxy.async.global;\n" ::: "memory");
                __threadfence();
                atomicAdd(done + c, 1);
              } else {
                asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              }
              mbar_arrive_cnt(empty0 + 8 * 5, 8);
              mbar_arrive_cnt(empty0 + 8 * 6, 8);
              mbar_arrive_cnt(empty0 + 8 * 7, 8);
              if (!g1) {   // publish the GEMM2 row group once its TMA stores completed
                asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
                asm volatile("fence.proxy.async.global;\n" ::: "memory");
                __threadfence();
                atomicAdd(done + c, 1);
              }
            }
            continue;
          }
          const int lv = g1 ? 4 : 5;
          __nv_bfloat16* out = g1 ? out1 : out2;
          const int col0 = g1 ? tb * 128 : tb * 256;
          for (int idx = s_tid; idx < (ch.z << lv); idx += 96) {
            const int r = idx >> lv, v = idx & ((1 << lv) - 1);
            const uint4 val = *(const uint4*)(smem + 5 * STAGE_BYTES + (v >> 3) * (WIDE * 128) + r * 128 +
                                              (((v & 7) ^ (r & 7)) << 4));
            *(uint4*)(out + (size_t)(ch.y + r) * 4096 + col0 + v * 8) = val;
          }
          asm volatile("bar.sync 2, 96;\n" ::: "memory");
          if (s_tid == 0) {
            __threadfence();
            atomicAdd(done + c, 1);   // GEMM1 and GEMM2 row groups both counted
            mbar_arrive_cnt(empty0 + 8 * 5, 8);
            mbar_arrive_cnt(empty0 + 8 * 6, 8);
            mbar_arrive_cnt(empty0 + 8 * 7, 8);
          }
          continue;
        }
        if (SPLIT && g1 && ch.z > 112 && ch.z <= CHUNK) {
          // a type-0 GEMM1 tile, staged in two swizzled {64, 128} boxes: a full chunk by two TMA stores from one
          // thread, which waits for the writes and publishes; 113..127 rows by the storers' ld.shared / st.global
          const uint32_t sw0 = smem_u32(sO);
          if (ch.z == CHUNK) {
            if (s_tid == 0) {
#pragma unroll
              for (int b = 0; b < 2; ++b)
                asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                             :: "l"((uint64_t)(tms.m2 + 3)), "r"(tb * 128 + 64 * b), "r"(ch.y), "r"(sw0 + b * 16384)
                             : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
              asm volatile("fence.proxy.async.global;\n" ::: "memory");
              __threadfence();
              atomicAdd(done + c, 1);
              mbar_arrive_cnt(empty0 + 8 * 5, 8);
              mbar_arrive_cnt(empty0 + 8 * 6, 8);
              mbar_arrive_cnt(empty0 + 8 * 7, 8);
            }
            continue;
          }
          for (int idx = s_tid; idx < (ch.z << 4); idx += 96) {
            const int r = idx >> 4, v = idx & 15;
            const uint4 val = *(const uint4*)(smem + 5 * STAGE_BYTES + (v >> 3) * 16384 + r * 128 +
                                              (((v & 7) ^ (r & 7)) << 4));
            *(uint4*)(out1 + (size_t)(ch.y + r) * 4096 + tb * 128 + v * 8) = val;
          }
          asm volatile("bar.sync 2, 96;\n" ::: "memory");
          if (s_tid == 0) {
            __threadfence();
            atomicAdd(done + c, 1);
            mbar_arrive_cnt(empty0 + 8 * 5, 8);
            mbar_arrive_cnt(empty0 + 8 * 6, 8);
            mbar_arrive_cnt(empty0 + 8 * 7, 8);
          }
          continue;
        }
        if (SPLIT && !g1 && ch.z > 112 && ch.z <= CHUNK) {
          // a type-9 GEMM2 tile, staged in four swizzled {64, 128} boxes: a full chunk by four TMA stores from one
          // thread (the slots go back once the stores have read them), 113..127 rows by the storers' ld.shared / st.global
          const uint32_t sw0 = smem_u32(sO);
          if (ch.z == CHUNK) {
            if (s_tid == 0) {
#pragma unroll
              for (int b = 0; b < 4; ++b)
                asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                             :: "l"((uint64_t)(tms.m3 + 0)), "r"(tb * 256 + 64 * b), "r"(ch.y), "r"(sw0 + b * 16384)
                             : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              mbar_arrive_cnt(empty0 + 8 * 5, 8);
              mbar_arrive_cnt(empty0 + 8 * 6, 8);
              mbar_arrive_cnt(empty0 + 8 * 7, 8);
              asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");   // publish the GEMM2 row group
              asm volatile("fence.proxy.async.global;\n" ::: "memory");
              __threadfence();
              atomicAdd(done + c, 1);
            }
            continue;
          }
          for (int idx = s_tid; idx < (ch.z << 5); idx += 96) {
            const int r = idx >> 5, v = idx & 31;
            const uint4 val = *(const uint4*)(smem + 5 * STAGE_BYTES + (v >> 3) * 16384 + r * 128 +
                                              (((v & 7) ^ (r & 7)) << 4));
            *(uint4*)(out2 + (size_t)(ch.y + r) * 4096 + tb * 256 + v * 8) = val;
          }
          asm volatile("bar.sync 2, 96;\n" ::: "memory");
          if (s_tid == 0) {
            __threadfence();
            atomicAdd(done + c, 1);   // GEMM2 row group stored
            mbar_arrive_cnt(empty0 + 8 * 5, 8);
            mbar_arrive_cnt(empty0 + 8 * 6, 8);
            mbar_arrive_cnt(empty0 + 8 * 7, 8);
          }
          continue;
        }
        const bool wide = !g1 || ch.z <= SUBN;   // GEMM2 and quad items stage 256 features per row, GEMM1 items 128
        const int lv = wide ? 5 : 4;              // log2(16-byte vectors per staged row)
        const int srow = wide ? 264 : 136;        // staged row pitch (bf16 elements), as the consumers' SROW
        __nv_bfloat16* out = g1 ? out1 : out2;
        const int col0 = g1 ? tb * 128 : tb * 256;
        for (int idx = s_tid; idx < (ch.z << lv); idx += 96) {
          const int r = idx >> lv, v = idx & ((1 << lv) - 1);
          const uint4 val = *(const uint4*)(sO + r * srow + v * 8);
          *(uint4*)(out + (size_t)(ch.y + r) * 4096 + col0 + v * 8) = val;
        }
        asm volatile("bar.sync 2, 96;\n" ::: "memory");
        if (s_tid == 0) {
          {   // publish: this GEMM1 row group (two for a quad item) or GEMM2 row group is stored (bar.sync, then gpu fence + add)
            __threadfence();
            atomicAdd(done + c, (g1 && wide) ? 2 : 1);
          }
          mbar_arrive_cnt(empty0 + 8 * 5, 8);   // the staging slots (held stages 61..63) go back to the producer
          mbar_arrive_cnt(empty0 + 8 * 6, 8);
          mbar_arrive_cnt(empty0 + 8 * 7, 8);
        }
      }
      if (SPLIT && s_tid == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");   // TMA stores done
    }
    return;
  }

  // consumers: one loop per item type, in the queue's (= type) order, each holding ONE K-loop instantiation (a loop
  // around several made the compiler serialize every wgmma of the kernel). The wgmma N is fixed per type.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  int seq = 0, c = 0, tb = 0;
  int4 ch = make_int4(0, 0, 0, 0);
  mbar_wait(full0, 0);   // an item's stage 0 landed (parity 0 for every item), or the producer's end mark
  int w = item_s[0];
  int ty = item_t[0];
  ch.x = item_t[1];
  if constexpr (SPLIT) {
    while (ty == 22) {
      if (tid == 0) stg_info[seq & 1] = w;
      cons_item<WIDE, true, SPLIT, true>(smem, full0, empty0, tid, ch.x, gs1);
      __syncwarp();
      if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
      mbar_wait(full0, 0);
      w = item_s[++seq & 1];
      ty = item_t[2 * (seq & 1)];
      ch.x = item_t[2 * (seq & 1) + 1];
    }
  }
  while (ty == 0) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<128, true, SPLIT, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 1) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<112, true, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 2) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<96, true, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 3) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<80, true, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 4) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<64, true, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 5) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<48, true, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 6) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_quad<32, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 7) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_quad<16, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 8) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_quad<8, SPLIT>(smem, full0, empty0, tid, ch.x, gs1);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  if constexpr (SPLIT) {
    while (ty == 23) {
      if (tid == 0) stg_info[seq & 1] = w;
      cons_item<WIDE, false, false, true>(smem, full0, empty0, tid, ch.x, gs2);
      __syncwarp();
      if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
      mbar_wait(full0, 0);
      w = item_s[++seq & 1];
      ty = item_t[2 * (seq & 1)];
      ch.x = item_t[2 * (seq & 1) + 1];
    }
  }
  while (ty == 9) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<128, false, false, SPLIT>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 10) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<112, false>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 11) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<96, false>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 12) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<80, false>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 13) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<64, false>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 14) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<48, false>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 15) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<32, false>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 16) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<16, false>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  while (ty == 17) {
    if (tid == 0) stg_info[seq & 1] = w;
    cons_item<8, false>(smem, full0, empty0, tid, ch.x, gs2);
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
    mbar_wait(full0, 0);
    w = item_s[++seq & 1];
    ty = item_t[2 * (seq & 1)];
    ch.x = item_t[2 * (seq & 1) + 1];
  }
  if constexpr (SPLIT) {
    while (ty == 18) {
      if (tid == 0) stg_info[seq & 1] = w;
      cons_half<32>(smem, full0, empty0, tid);
      __syncwarp();
      if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
      mbar_wait(full0, 0);
      w = item_s[++seq & 1];
      ty = item_t[2 * (seq & 1)];
      ch.x = item_t[2 * (seq & 1) + 1];
    }
    while (ty == 19) {
      if (tid == 0) stg_info[seq & 1] = w;
      cons_half<16>(smem, full0, empty0, tid);
      __syncwarp();
      if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
      mbar_wait(full0, 0);
      w = item_s[++seq & 1];
      ty = item_t[2 * (seq & 1)];
      ch.x = item_t[2 * (seq & 1) + 1];
    }
    while (ty == 20) {
      if (tid == 0) stg_info[seq & 1] = w;
      cons_half<8>(smem, full0, empty0, tid);
      __syncwarp();
      if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));   // tile staged
      mbar_wait(full0, 0);
      w = item_s[++seq & 1];
      ty = item_t[2 * (seq & 1)];
      ch.x = item_t[2 * (seq & 1) + 1];
    }
  }
  if (ty != (SPLIT ? MX_END_S : MX_END)) __trap();   // the queue was not sorted by type
  if (tid == 0) stg_info[seq & 1] = -1;   // end mark for the storers
  __syncwarp();
  if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));
  cons_sync();
  if (tid == 0) {   // every producer of a finished CTA took its last index: the last CTA resets the queue
    __threadfence();
    if (atomicAdd(ctl + 2, 1) == (int)gridDim.x - 1) {
      ctl[1] = 0;
      ctl[2] = 0;
#if MX_TQ
      ctl[4] = 0;
      ctl[5] = 0;
#endif
    }
  }
}

// ------------------------------------------------------------------------------------------------ routing
// slot[i] = sorted position of route i (token i/8, k i%8) if its expert is local, else -1; chunks of <=128 rows.
__global__ void __launch_bounds__(1024)
moe_route_kernel(const int* __restrict__ topk_ids, const int* __restrict__ local_start, int n,
                 int* __restrict__ slot, int4* __restrict__ chunks, int* __restrict__ nchunks_out,
                 int* __restrict__ done, int nsplit, int* __restrict__ flags) {
  __shared__ int cnt[32], off[32];
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  const int ls = __ldg(local_start);
  for (int i0 = 0; i0 < n; i0 += 1024) {
    int i = i0 + tid;
    int l = -1;
    if (i < n) { l = (topk_ids[i] - ls) & 255; l = l < 32 ? l : -1; }
    unsigned peers = __match_any_sync(0xffffffffu, l);
    if (l >= 0 && (__ffs(peers) - 1) == lane) atomicAdd(&cnt[l], __popc(peers));
  }
  __syncthreads();
  if (tid < 32) {
    int v = cnt[tid], incl = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int u = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += u; }
    int base = incl - v;
    off[tid] = base;
    // a tail of p0 <= min(8 nf0, 56) rows is spread over wide = ceil(p0 / 8) of the expert's chunks (129..136 rows)
    const int nf0 = v / CHUNK, p0 = v - nf0 * CHUNK;
    const int wide = (nf0 >= 1 && p0 > 0 && p0 <= (WIDE - CHUNK) * nf0 && p0 <= MX_WTAIL)
                         ? (p0 + WIDE - CHUNK - 1) / (WIDE - CHUNK) : 0;
    const int nfull = nf0 - wide, part = wide ? 0 : p0;
    // chunk order = row count, largest first: every full chunk (experts by token count, largest first, ties by id; an
    // expert's full chunks consecutive), then the partial chunks by row count (ties in expert order). The work queue
    // (GEMM1 items chunk-major, then GEMM2) is then sorted by item type, which the persistent kernel relies on.
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int vj = __shfl_sync(0xffffffffu, v, j);
      rank += (vj > v || (vj == v && j < lane)) ? 1 : 0;
    }
    int cb = 0, nfull_all = 0, pb = 0, npart = 0, nsmall = 0, wb = 0, nwide = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int rj = __shfl_sync(0xffffffffu, rank, j), nfj = __shfl_sync(0xffffffffu, nfull, j);
      const int pj = __shfl_sync(0xffffffffu, part, j), wj = __shfl_sync(0xffffffffu, wide, j);
      wb += (rj < rank) ? wj : 0;
      nwide += wj;
      cb += (rj < rank) ? nfj : 0;
      nfull_all += nfj;
      pb += (pj > 0 && (pj > part || (pj == part && rj < rank))) ? 1 : 0;
      npart += (pj > 0) ? 1 : 0;
      nsmall += (pj > 0 && pj <= SUBN) ? 1 : 0;   // the last chunks: <= 32 rows
    }
    // chunk order: wide chunks (129..136 rows), the full chunks, the partial chunks; an expert's rows: its wide chunks
    // (WIDE rows each, the last one the rest of the tail), then its full chunks
    for (int k = 0; k < wide; ++k) {
      const int rows = k + 1 < wide ? WIDE : CHUNK + p0 - (WIDE - CHUNK) * (wide - 1);
      chunks[wb + k] = make_int4(tid, base + k * WIDE, rows, 0);
      done[wb + k] = 0;
    }
    const int fb0 = base + wide * CHUNK + (wide ? p0 : 0);   // first row of the full chunks
    for (int k = 0; k < nfull; ++k) {
      chunks[nwide + cb + k] = make_int4(tid, fb0 + k * CHUNK, CHUNK, 0);
      done[nwide + cb + k] = 0;
    }
    if (part > 0) {
      chunks[nwide + nfull_all + pb] = make_int4(tid, base + nfull * CHUNK, part, 0);
      done[nwide + nfull_all + pb] = 0;
    }
    if (tid == 31) {
      nchunks_out[0] = nwide + nfull_all + npart;
      nchunks_out[1] = 0;   // queue head
      nchunks_out[2] = 0;   // CTAs finished
      nchunks_out[3] = nsmall < nsplit ? nsmall : nsplit;   // chunks whose GEMM2 items run as K halves
#if MX_TQ
      nchunks_out[4] = 0;   // quad-GEMM1 queue head
      nchunks_out[5] = 0;   // GEMM2 queue head
#endif
    }
  }
  for (int i = tid; i < 16 * nsplit; i += 1024) flags[i] = 0;
  __syncthreads();
  for (int i0 = 0; i0 < n; i0 += 1024) {
    int i = i0 + tid;
    int l = -1;
    if (i < n) { l = (topk_ids[i] - ls) & 255; l = l < 32 ? l : -1; }
    unsigned peers = __match_any_sync(0xffffffffu, l);
    int leader = __ffs(peers) - 1;
    int b = 0;
    if (l >= 0 && leader == lane) b = atomicAdd(&off[l], __popc(peers));
    b = __shfl_sync(0xffffffffu, b, leader);
    if (i < n) slot[i] = l >= 0 ? b + __popc(peers & ((1u << lane) - 1)) : -1;
  }
}

// pre-expert RMSNorm (eps 1e-5, weight 1 + w applied in fp32) of the pooler output, written to each local route's
// sorted row. NT threads per token, 512 / NT units of 8 elements each (unit u = tid + NT h).
template <int NT>
__global__ void __launch_bounds__(NT)
pre_norm_scatter_kernel(const __nv_bfloat16* __restrict__ p, const float* __restrict__ w1p, const int* __restrict__ slot,
                        __nv_bfloat16* __restrict__ xs, float eps) {
  constexpr int NU = 512 / NT;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the MoE kernel's prologue may start (it waits
                                                                     // with griddepcontrol.wait before reading xs)
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[NT / 32];
  __shared__ int sl[8];
  if (tid < 8) sl[tid] = slot[tok * 8 + tid];
  // K-permuted rows: position 8 m + 2 tt + bb of each 64-block (m = u & 7) holds feature 16 tt + 2 m + bb
  uint32_t uw[NU][4];
#pragma unroll
  for (int h = 0; h < NU; ++h) {
    const int u = tid + NT * h, fb = (u >> 3) * 64 + 2 * (u & 7);
#pragma unroll
    for (int i = 0; i < 4; ++i) uw[h][i] = *(const uint32_t*)(p + (size_t)tok * 4096 + fb + 16 * i);
  }
  float v[NU][8];
  float ss = 0.f;
#pragma unroll
  for (int h = 0; h < NU; ++h) {
    const __nv_bfloat162* b = (const __nv_bfloat162*)uw[h];
#pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(b[i]); v[h][2 * i] = f.x; v[h][2 * i + 1] = f.y; }
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += v[h][i] * v[h][i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) tot += red[i];
  const float r = rsqrtf(tot / 4096.f + eps);
  uint4 o[NU];
#pragma unroll
  for (int h = 0; h < NU; ++h) {
    const int u = tid + NT * h, fb = (u >> 3) * 64 + 2 * (u & 7);
    __nv_bfloat162* ob = (__nv_bfloat162*)&o[h];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = *(const float2*)(w1p + fb + 16 * i);
      ob[i] = __floats2bfloat162_rn(v[h][2 * i] * r * f.x, v[h][2 * i + 1] * r * f.y);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int s = sl[k];
    if (s >= 0) {
#pragma unroll
      for (int h = 0; h < NU; ++h) *(uint4*)(xs + (size_t)s * 4096 + (tid + NT * h) * 8) = o[h];
    }
  }
}

// post-expert norm + routing-weighted sum per token (the finalize at every T; _hm_finalize_kernel's
// math in FP32): out[t] = sum over the token's local routes k, in route order, of (v_k * rsqrt(mean(v_k^2) + 1e-8)) *
// tw[t, k] with v_k = y[slot[t, k]] * w. One CTA of 128 threads per token; thread j owns features 8 j + 1024 i .. + 7
// (i < 4). The local routes are taken two at a time, both rows' loads in flight together, one reduction round per pair.
// GATE: a programmatic dependent of moe_persist, which triggers once its work queue is drained (every item
// held by a resident CTA). Each CTA first waits until the GEMM2 row groups of the chunks holding its token's routed
// rows are all stored (done[c] == 48: 32 GEMM1 + 16 GEMM2 row groups), then reads y through L2 (ld.cg).
#ifndef MX_FIN_MINB
#define MX_FIN_MINB 1
#endif
#ifndef MX_FIN_SMEM
#define MX_FIN_SMEM 0
#endif
template <bool GATE>
__global__ void __launch_bounds__(128, MX_FIN_MINB)
fin_sum_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ slot, const float* __restrict__ tw,
               const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
               const int4* __restrict__ chunks, const int* __restrict__ nch_p, const int* __restrict__ done) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[2][4][2];   // [round parity][warp][route of the pair]
  if constexpr (GATE) {
#if MX_FIN_SMEM
    // the chunks' (first row, rows) staged in smem by all 128 threads (one coalesced round), so each route's
    // chunk scan reads smem instead of one dependent L2 load per chunk
    __shared__ int2 cst[MX_FIN_SMEM];
    const int nch = *(const volatile int*)nch_p;
    const bool fits = nch <= MX_FIN_SMEM;
    if (fits)
      for (int i = tid; i < nch; i += 128) { const int4 ch = __ldg(chunks + i); cst[i] = make_int2(ch.y, ch.z); }
    __syncthreads();
#endif
    if (tid < 8) {
      const int sr = __ldg(slot + tok * 8 + tid);
      if (sr >= 0) {
#if !MX_FIN_SMEM
        const int nch = *(const volatile int*)nch_p;
#endif
        int c = -1;
#if MX_FIN_SMEM
        if (fits) {
          for (int i = 0; i < nch; ++i) {
            const int2 ch = cst[i];
            if (sr >= ch.x && sr < ch.x + ch.y) { c = i; break; }
          }
        } else
#endif
        for (int i = 0; i < nch; ++i) {
          const int4 ch = __ldg(chunks + i);
          if (sr >= ch.y && sr < ch.y + ch.z) { c = i; break; }
        }
        if (c >= 0) {
          while (true) {
            int v;
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(done + c) : "memory");
            if (v >= 48) break;
            __nanosleep(256);
          }
        }
      }
    }
    __syncthreads();
  }
  const int4 sa = __ldg((const int4*)(slot + tok * 8)), sb = __ldg((const int4*)(slot + tok * 8 + 4));
  unsigned m = (sa.x >= 0 ? 1u : 0u) | (sa.y >= 0 ? 2u : 0u) | (sa.z >= 0 ? 4u : 0u) | (sa.w >= 0 ? 8u : 0u) |
               (sb.x >= 0 ? 16u : 0u) | (sb.y >= 0 ? 32u : 0u) | (sb.z >= 0 ? 64u : 0u) | (sb.w >= 0 ? 128u : 0u);
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  const int f0 = 8 * tid;
  if ((tid & 7) == 0) {   // the rows of the routes after the first pair: into L2 now (8 threads share a 128-B line)
    unsigned mm = m & (m - 1);
    mm &= mm - 1;
    while (mm) {
      const int k = __ffs(mm) - 1;
      mm &= mm - 1;
      const __nv_bfloat16* row = y + (size_t)__ldg(slot + tok * 8 + k) * 4096 + f0;
#pragma unroll
      for (int i = 0; i < 4; ++i) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(row + 1024 * i) : "memory");
    }
  }
  int par = 0;
  while (m) {
    const int k0 = __ffs(m) - 1;
    m &= m - 1;
    const int k1 = m ? __ffs(m) - 1 : -1;
    if (m) m &= m - 1;
    const int s0 = __ldg(slot + tok * 8 + k0), s1 = k1 >= 0 ? __ldg(slot + tok * 8 + k1) : s0;
    uint4 y0[4], y1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (GATE) {
        y0[i] = __ldcg((const uint4*)(y + (size_t)s0 * 4096 + f0 + 1024 * i));
        y1[i] = __ldcg((const uint4*)(y + (size_t)s1 * 4096 + f0 + 1024 * i));
      } else {
        y0[i] = __ldg((const uint4*)(y + (size_t)s0 * 4096 + f0 + 1024 * i));
        y1[i] = __ldg((const uint4*)(y + (size_t)s1 * 4096 + f0 + 1024 * i));
      }
    }
    float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 wq = __ldg((const uint4*)(w + f0 + 1024 * i));
      const __nv_bfloat162* wb = (const __nv_bfloat162*)&wq;
      const __nv_bfloat162* a = (const __nv_bfloat162*)&y0[i];
      const __nv_bfloat162* b = (const __nv_bfloat162*)&y1[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 wf = __bfloat1622float2(wb[j]), af = __bfloat1622float2(a[j]), bf = __bfloat1622float2(b[j]);
        const float a0 = af.x * wf.x, a1 = af.y * wf.y, b0 = bf.x * wf.x, b1 = bf.y * wf.y;
        ss0 += a0 * a0 + a1 * a1;
        ss1 += b0 * b0 + b1 * b1;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
      ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
    }
    if (lane == 0) { red[par][warp][0] = ss0; red[par][warp][1] = ss1; }
    __syncthreads();
    const float r0 = rsqrtf((red[par][0][0] + red[par][1][0] + red[par][2][0] + red[par][3][0]) / 4096.f + 1e-8f);
    const float r1 = rsqrtf((red[par][0][1] + red[par][1][1] + red[par][2][1] + red[par][3][1]) / 4096.f + 1e-8f);
    const float t0 = __ldg(tw + tok * 8 + k0), t1 = k1 >= 0 ? __ldg(tw + tok * 8 + k1) : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 wq = __ldg((const uint4*)(w + f0 + 1024 * i));
      const __nv_bfloat162* wb = (const __nv_bfloat162*)&wq;
      const __nv_bfloat162* a = (const __nv_bfloat162*)&y0[i];
      const __nv_bfloat162* b = (const __nv_bfloat162*)&y1[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 wf = __bfloat1622float2(wb[j]), af = __bfloat1622float2(a[j]);
        acc[8 * i + 2 * j] += ((af.x * wf.x) * r0) * t0;
        acc[8 * i + 2 * j + 1] += ((af.y * wf.y) * r0) * t0;
        if (k1 >= 0) {
          const float2 bf = __bfloat1622float2(b[j]);
          acc[8 * i + 2 * j] += ((bf.x * wf.x) * r1) * t1;
          acc[8 * i + 2 * j + 1] += ((bf.y * wf.y) * r1) * t1;
        }
      }
    }
    par ^= 1;   // the next round writes the other red[] half (no second barrier needed)
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 o;
    __nv_bfloat162* ob = (__nv_bfloat162*)&o;
#pragma unroll
    for (int j = 0; j < 4; ++j) ob[j] = __floats2bfloat162_rn(acc[8 * i + 2 * j], acc[8 * i + 2 * j + 1]);
    *(uint4*)(out + (size_t)tok * 4096 + f0 + 1024 * i) = o;
  }
}

// ------------------------------------------------------------------------------------------------ host
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

// A [rows, 4096] bf16 row-major -> 5 TMA maps with boxes {64 cols, 32 * (i + 1) rows} and {64, 136}, 128B swizzle.
torch::Tensor make_tmap(torch::Tensor a) {
  auto t = torch::empty({(int64_t)(5 * sizeof(CUtensorMap))}, torch::dtype(torch::kUInt8));
  for (int i = 0; i < 5; ++i) {
  TORCH_CHECK(a.dim() == 2 && a.size(1) == KDIM && a.scalar_type() == torch::kBFloat16 && a.is_contiguous());
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)KDIM, (cuuint64_t)a.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)KDIM * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(i < 4 ? SUBN * (i + 1) : WIDE)};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a.data_ptr(), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  memcpy((uint8_t*)t.data_ptr() + i * sizeof(CUtensorMap), &m, sizeof(CUtensorMap));
  }
  return t;
}

// The MoE GEMMs at every T (moe_persist_kernel<true>); the last small chunks' GEMM2 items run as K halves when the
// chunk builder set ctl[3] (moe_route up to 4096 tokens)
void moe_gemms_split(torch::Tensor tm1b, torch::Tensor tm2b, torch::Tensor wq1, torch::Tensor gs1, torch::Tensor out1,
                     torch::Tensor wq2, torch::Tensor gs2, torch::Tensor out2, torch::Tensor chunks,
                     torch::Tensor nchunks, torch::Tensor done, torch::Tensor part, torch::Tensor flags,
                     torch::Tensor tm3b) {
  auto stream = at::cuda::getCurrentCUDAStream();
  static int nsm = 0;
  if (!nsm) {
    cudaFuncSetAttribute(moe_persist_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  TMaps tms;
  TORCH_CHECK(tm1b.numel() == 5 * (int64_t)sizeof(CUtensorMap) && tm2b.numel() == 5 * (int64_t)sizeof(CUtensorMap));
  memcpy(&tms.m1[0], tm1b.data_ptr(), 5 * sizeof(CUtensorMap));
  memcpy(&tms.m2[0], tm2b.data_ptr(), 5 * sizeof(CUtensorMap));
  TORCH_CHECK(tm3b.numel() == 5 * (int64_t)sizeof(CUtensorMap));   // make_tmap(y): [3] / [4] = boxes {64, 128 / 136}
  memcpy(&tms.m3[0], (const uint8_t*)tm3b.data_ptr() + 3 * sizeof(CUtensorMap), 2 * sizeof(CUtensorMap));
  TORCH_CHECK(nchunks.numel() >= 4 && part.scalar_type() == torch::kFloat32 && flags.scalar_type() == torch::kInt32);
  cudaLaunchConfig_t cfg = {};   // persistent: one CTA per SM; programmatic dependent launch after the scatter
  cfg.gridDim = dim3(nsm);
  cfg.blockDim = dim3(THREADS);
  cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(
      &cfg, moe_persist_kernel<true>, tms, (const uint8_t*)wq1.data_ptr(), gs1.data_ptr<float>(),
      (__nv_bfloat16*)out1.data_ptr(), (const uint8_t*)wq2.data_ptr(), gs2.data_ptr<float>(),
      (__nv_bfloat16*)out2.data_ptr(), (const int4*)chunks.data_ptr<int>(), nchunks.data_ptr<int>(),
      done.data_ptr<int>(), part.data_ptr<float>(), flags.data_ptr<int>());
  TORCH_CHECK(err == cudaSuccess, "moe_persist_kernel launch: ", cudaGetErrorString(err));
}

void moe_route(torch::Tensor topk_ids, torch::Tensor local_start, torch::Tensor slot, torch::Tensor chunks,
               torch::Tensor nchunks, torch::Tensor done, int64_t nsplit, torch::Tensor flags) {
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(nchunks.numel() >= 4 && flags.numel() >= 16 * nsplit);
  moe_route_kernel<<<1, 1024, 0, stream>>>(topk_ids.data_ptr<int>(), local_start.data_ptr<int>(),
                                           (int)topk_ids.numel(), slot.data_ptr<int>(),
                                           (int4*)chunks.data_ptr<int>(), nchunks.data_ptr<int>(),
                                           done.data_ptr<int>(), (int)nsplit, flags.data_ptr<int>());
}

void fin_sum(torch::Tensor y, torch::Tensor slot, torch::Tensor tw, torch::Tensor w, torch::Tensor out) {
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(tw.scalar_type() == torch::kFloat32 && tw.is_contiguous() && slot.numel() == out.size(0) * 8 &&
              tw.numel() == slot.numel() && out.size(1) == 4096 && w.numel() == 4096);
  fin_sum_kernel<false><<<(int)out.size(0), 128, 0, stream>>>((const __nv_bfloat16*)y.data_ptr(), slot.data_ptr<int>(),
                                                      tw.data_ptr<float>(), (const __nv_bfloat16*)w.data_ptr(),
                                                      (__nv_bfloat16*)out.data_ptr(), nullptr, nullptr, nullptr);
}

// fin_sum as a programmatic dependent launch of moe_gemms_split, gated per token on the chunk counters.
void fin_sum_pdl(torch::Tensor y, torch::Tensor slot, torch::Tensor tw, torch::Tensor w, torch::Tensor out,
                 torch::Tensor chunks, torch::Tensor nchunks, torch::Tensor done) {
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(tw.scalar_type() == torch::kFloat32 && tw.is_contiguous() && slot.numel() == out.size(0) * 8 &&
              tw.numel() == slot.numel() && out.size(1) == 4096 && w.numel() == 4096);
  // no smem pad: a live moe_persist CTA (384 threads, launch bounds (384, 1)) holds the SM's whole register file,
  // so no fin_sum CTA can sit beside it; fin_sum CTAs fill an SM only once its MoE CTA exited
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, fin_sum_kernel<true>, (const __nv_bfloat16*)y.data_ptr(),
      (const int*)slot.data_ptr<int>(), (const float*)tw.data_ptr<float>(), (const __nv_bfloat16*)w.data_ptr(),
      (__nv_bfloat16*)out.data_ptr(), (const int4*)chunks.data_ptr<int>(), (const int*)nchunks.data_ptr<int>(),
      (const int*)done.data_ptr<int>());
  TORCH_CHECK(err == cudaSuccess, "fin_sum_pdl launch: ", cudaGetErrorString(err));
}

void pre_norm_scatter(torch::Tensor p, torch::Tensor w1p, torch::Tensor slot, torch::Tensor xs, double eps) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int tokens = p.size(0);
  if (tokens <= 1536)   // one CTA wave of 256-thread CTAs at T = 753
    pre_norm_scatter_kernel<256><<<tokens, 256, 0, stream>>>((const __nv_bfloat16*)p.data_ptr(), w1p.data_ptr<float>(),
                                                             slot.data_ptr<int>(), (__nv_bfloat16*)xs.data_ptr(),
                                                             (float)eps);
  else
    pre_norm_scatter_kernel<512><<<tokens, 512, 0, stream>>>((const __nv_bfloat16*)p.data_ptr(), w1p.data_ptr<float>(),
                                                             slot.data_ptr<int>(), (__nv_bfloat16*)xs.data_ptr(),
                                                             (float)eps);
}
'''
_MX_DECL = """
torch::Tensor make_tmap(torch::Tensor a);
void moe_gemms_split(torch::Tensor tm1b, torch::Tensor tm2b, torch::Tensor wq1, torch::Tensor gs1, torch::Tensor out1,
                     torch::Tensor wq2, torch::Tensor gs2, torch::Tensor out2, torch::Tensor chunks,
                     torch::Tensor nchunks, torch::Tensor done, torch::Tensor part, torch::Tensor flags,
                     torch::Tensor tm3b);
void moe_route(torch::Tensor topk_ids, torch::Tensor local_start, torch::Tensor slot, torch::Tensor chunks,
               torch::Tensor nchunks, torch::Tensor done, int64_t nsplit, torch::Tensor flags);
void pre_norm_scatter(torch::Tensor p, torch::Tensor w1p, torch::Tensor slot, torch::Tensor xs, double eps);
void fin_sum(torch::Tensor y, torch::Tensor slot, torch::Tensor tw, torch::Tensor w, torch::Tensor out);
void fin_sum_pdl(torch::Tensor y, torch::Tensor slot, torch::Tensor tw, torch::Tensor w, torch::Tensor out,
                 torch::Tensor chunks, torch::Tensor nchunks, torch::Tensor done);
"""
_MX_FUNCS = ["make_tmap", "moe_gemms_split", "moe_route", "pre_norm_scatter", "fin_sum", "fin_sum_pdl"]
_MX_FLAGS = ["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"]
# Variants: _MX_CU is compiled once per variant, with that variant's macro switches (their comment is at the top
# of _MX_CU; no switch = the seed's kernel). routes.moe_route picks the variant per cell; a variant whose build
# failed falls back to the seed's. Each variant is the code of an earlier winning version for
# its cells:
_MX_VARIANTS = {
    "seed": [],                              # the seed kernel: every cell but t1f / t4f (and T >= 8192 always)
    "tq": ["-DMX_TQ=1"],                     # t4f's earlier winner: two-queue; used only if routes._T4F_MX_TWO_QUEUE
    "tqmma": ["-DMX_TQ=1", "-DMX_MMA=1"],    # t1f: + small-N items on mma.sync
    # chunks of up to 144 rows (an expert's tail of <= 16 rows per full chunk joins
    # them, wgmma N = 144); each build encodes its own TMA maps (wide box {64, WIDE}), plus mma.sync small-N items
    "w16mmaf4": ["-DMX_WEXT=16", "-DMX_MMA=1", "-DMX_FIN_SMEM=320", "-DMX_FIN_MINB=4"],
    "w24mmaf4": ["-DMX_WEXT=24", "-DMX_MMA=1", "-DMX_FIN_SMEM=320", "-DMX_FIN_MINB=4"],
}
_MX_BUILDS = {v: {"ext": None, "err": None, "thread": None, "s": None} for v in _MX_VARIANTS}
_MX_BUILD = _MX_BUILDS["seed"]
_MX_CHUNK = 128
_MX_FIN_PDL = 1   # fin_sum as a counter-gated PDL dependent of moe_persist (T < 8192 routes)
_MX_FIN_PDL_MAX_T = 4096   # routes opt in (PDL attr); t4s paired 1.019x geomean over 9 seeds vs plain fin_sum
_KH_NSPLIT = 4   # T <= _KH_SPLIT_MAX_T: the GEMM2 items of up to this many last chunks (<= 32 rows) run as K halves
_KH_SPLIT_MAX_T = 4096
_KH_SPLIT_MAX_T_SLIDING = 1024   # sliding layers run no K-half GEMM2 items at T = 3012


def _mx_build(var):
    box = _MX_BUILDS[var]
    try:
        from torch.utils.cpp_extension import load_inline
        import hashlib
        t0 = time.perf_counter()
        flags = _MX_VARIANTS[var]
        name = f"prefill_moe_gemm_{var}_" + hashlib.sha1((_MX_CU + " ".join(flags)).encode()).hexdigest()[:10]
        box["ext"] = load_inline(name=name, cpp_sources=_MX_DECL, cuda_sources=_MX_CU,
                                 functions=_MX_FUNCS, extra_cuda_cflags=_MX_FLAGS + flags, verbose=False)
        box["s"] = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        box["err"] = e


def _mx_start_build():
    for var in _MX_VARIANTS:
        build_start(_MX_BUILDS[var], lambda v=var: _mx_build(v), f"prefill_moe_build_{var}")


def _mx_ext(var="seed"):
    box = _MX_BUILDS[var]
    if box["ext"] is None:
        _mx_start_build()
        box["thread"].join()
        if box["err"] is not None:
            raise RuntimeError(f"MoE extension build {var} failed: {box['err']}")
    return box["ext"]


# code-word layout: (row half h, k slot j) -> the word bits of the code's magnitude bits 0, 1, 2 and its sign bit.
# dequant_word reads three of the word's four bf16x2 pairs with one rotate and one mask each and the fourth with
# (q & m) | ((q << 8) & m'); every target bit of a pair (bf16 bits 6, 7, 8 and 15 of both halves) reads one code bit.
_MX_POS = {(0, 0): (18, 19, 20, 27), (0, 1): (2, 3, 4, 11), (1, 0): (12, 13, 14, 21), (1, 1): (28, 29, 30, 5),
             (0, 2): (8, 9, 10, 17), (0, 3): (24, 25, 26, 1), (1, 2): (6, 7, 0, 15), (1, 3): (22, 23, 16, 31)}


# K permutation inside every 64-block: bank position q = 16 j + 8 hh + 2 tt + bb holds k = 16 tt + 4 j + 2 hh + bb,
# so a thread's (quad lane tt) codes of one row and 64-K stage are one 16-wide scale block; xs / inter use the same order.
_MX_SIG = [16 * ((q % 8) // 2) + 4 * (q // 16) + (q % 2) + 2 * ((q % 16) // 8) for q in range(64)]


def _mx_pack(w, sf, gemm1):
    """w uint8 [E, N, K/2] (E2M1 pairs, element 2i in the low nibble), sf float8_e4m3fn [E, N, K/16] ->
    uint8 [E, NTB, K/64, 9216]: per (expert, item tb, 64-K chunk) the code words of the item's 4 row blocks of 64
    (128 threads x 4 k16 steps x int32 each, wgmma A-fragment order) then their scale bytes (32 row pairs x 4 k16
    steps x 2 rows each). GEMM1 item tb = row blocks (gate 2tb, up 64+2tb, gate 2tb+1, up 64+2tb+1), the rows of every
    GEMM1 block in GEMM2's K-permuted order (row r = feature _MX_SIG[r] of the block: the kernel's epilogue stores
    accumulator row r at inter position r); GEMM2 item tb = row blocks 4tb..4tb+3. Only a permutation of the codes and
    scale bytes."""
    E, N, K2 = w.shape
    K = 2 * K2
    NB, NKC = N // 64, K // 64
    dev = w.device
    tb = torch.arange(NB // 4, device=dev)
    if gemm1:
        slots = torch.stack([2 * tb, NB // 2 + 2 * tb, 2 * tb + 1, NB // 2 + 2 * tb + 1], 1).reshape(-1)
    else:
        slots = torch.stack([4 * tb, 4 * tb + 1, 4 * tb + 2, 4 * tb + 3], 1).reshape(-1)
    ntb = NB // 4
    out = torch.empty((E, ntb, NKC, 9216), dtype=torch.uint8, device=dev)
    sig = torch.tensor(_MX_SIG, dtype=torch.long, device=dev)
    rows = torch.arange(N, device=dev)
    rperm = rows // 64 * 64 + sig[rows % 64]   # GEMM1: row r of each 64-row block <- feature sig[r] of the block
    for e in range(E):
        p = w[e][rperm] if gemm1 else w[e]
        s = sf[e].view(torch.uint8)[rperm] if gemm1 else sf[e].view(torch.uint8)
        codes = torch.stack((p & 15, p >> 4), -1).reshape(N, K).to(torch.int64)
        codes = codes.view(N, NKC, 64)[:, :, sig].reshape(N, K)   # K permuted inside each 64-block
        cv = codes.view(NB, 4, 2, 8, NKC, 4, 2, 4, 2)          # (blk, w, h, g, kc, j, hh, tt, bb)
        word = torch.zeros((NB, 4, 8, NKC, 4, 4), dtype=torch.int64, device=dev)   # (blk, w, g, kc, j, tt)
        for h in range(2):
            for hh in range(2):
                for bb in range(2):
                    c = cv[:, :, h, :, :, :, hh, :, bb]          # (blk, w, g, kc, j, tt)
                    for b, pos in enumerate(_MX_POS[(h, 2 * hh + bb)]):
                        word |= ((c >> b) & 1) << pos
        word = word.permute(0, 3, 1, 2, 5, 4).contiguous()      # (blk, kc, w, g, tt, j) = (blk, kc, thread, j)
        word = ((word + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)
        wb = word.view(torch.uint8).view(NB, NKC, 2048)
        sb = s.view(NB, 4, 2, 8, NKC, 4).permute(0, 4, 1, 3, 5, 2).reshape(NB, NKC, 256)   # (blk, kc, w, g, j, h)
        wsel = wb[slots].view(ntb, 4, NKC, 2048).permute(0, 2, 1, 3).reshape(ntb, NKC, 8192)
        ssel = sb[slots].view(ntb, 4, NKC, 256).permute(0, 2, 1, 3).reshape(ntb, NKC, 2, 2, 128, 2)
        ssel = ssel.permute(0, 1, 2, 4, 3, 5).reshape(ntb, NKC, 1024)   # (wg, thread, tile, row half)
        out[e] = torch.cat((wsel, ssel), -1)
        del codes, cv, word, wb, sb, wsel, ssel
    return out


def _mx_scales_ok(*sfs):
    """The kernel turns an E4M3 scale byte b into bf16 bits (b << 4) + (237 << 7): exact for positive normal E4M3
    (0x08 <= b <= 0x7E). prepare checks every scale byte; others take the fallback MoE path."""
    return all(bool(((s.view(torch.uint8) >= 0x08) & (s.view(torch.uint8) <= 0x7E)).all()) for s in sfs)


class _MxBank:
    """The repacked NVFP4 bank and per-token-count workspaces."""

    def __init__(self, weights):
        self.w13q = _mx_pack(weights["w13"], weights["w13_sf"], True)
        self.w2q = _mx_pack(weights["w2"], weights["w2_sf"], False)
        self.gs13 = weights["w13_gs"].float().contiguous().clone()
        self.gs2 = weights["w2_gs"].float().contiguous().clone()
        self.pre_w = (1.0 + weights["pre_expert_norm"].float()).contiguous()
        self.post_w = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16).contiguous()
        self.ws = {}

    def workspace(self, tokens, device):
        ws = self.ws.get(tokens)
        if ws is None:
            pairs = tokens * TOP_K
            maxch = pairs // _MX_CHUNK + LOCAL_EXPERTS + 1
            ws = {
                "slot": torch.empty(pairs, dtype=torch.int32, device=device),
                "chunks": torch.zeros((maxch, 4), dtype=torch.int32, device=device),
                # [0]: chunks, [3]: split chunks, [4] / [5]: the MX_TQ variants' queue heads (one workspace per T
                # serves every variant: each call runs its variant's moe_route, which resets what its kernel reads)
                "nch": torch.zeros(8, dtype=torch.int32, device=device),
                "kh_part": torch.empty(16 * _KH_NSPLIT * 2 * 32 * 256, dtype=torch.float32, device=device),
                "kh_flags": torch.zeros(16 * _KH_NSPLIT, dtype=torch.int32, device=device),
                "done": torch.zeros(maxch, dtype=torch.int32, device=device),
                "xs": torch.empty((pairs, D_EXPERT), dtype=torch.bfloat16, device=device),
                "inter": torch.empty((pairs, D_EXPERT), dtype=torch.bfloat16, device=device),
                "y": torch.empty((pairs, D_EXPERT), dtype=torch.bfloat16, device=device),
                "out": torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=device),
            }
            e = _mx_ext()
            ws["tm_xs"] = e.make_tmap(ws["xs"])
            ws["tm_inter"] = e.make_tmap(ws["inter"])
            ws["mx_tm_y"] = e.make_tmap(ws["y"])
            self.ws[tokens] = ws
        return ws

    def route(self, topk_ids, local_start, ws, e=None, sliding=False):
        ids = topk_ids if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() else \
            topk_ids.to(torch.int32).contiguous()
        nsplit = _KH_NSPLIT if ws["out"].shape[0] <= (_KH_SPLIT_MAX_T_SLIDING if sliding else _KH_SPLIT_MAX_T) else 0
        (e or _mx_ext()).moe_route(ids, local_start, ws["slot"], ws["chunks"], ws["nch"], ws["done"], nsplit,
                              ws["kh_flags"])

    def experts(self, pooled, topk_weights, ws, e=None, pdl=False):
        e = e or _mx_ext()
        e.pre_norm_scatter(pooled, self.pre_w, ws["slot"], ws["xs"], 1e-5)
        # the TMA maps' wide box is {64, WIDE} of the extension that encodes them: a build with another WIDE (e.g.
        # w16: 144) needs its own maps, or its producer's expect_tx never completes (the seed's maps deliver 136 rows)
        tm = ws.get(("tm", id(e)))
        if tm is None:
            tm = ws[("tm", id(e))] = (e.make_tmap(ws["xs"]), e.make_tmap(ws["inter"]), e.make_tmap(ws["y"]))
        e.moe_gemms_split(tm[0], tm[1], self.w13q, self.gs13, ws["inter"], self.w2q, self.gs2, ws["y"],
                          ws["chunks"], ws["nch"], ws["done"], ws["kh_part"], ws["kh_flags"], tm[2])
        tw = topk_weights if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous() else \
            topk_weights.float().contiguous()
        if pdl and _MX_FIN_PDL and ws["out"].shape[0] <= _MX_FIN_PDL_MAX_T:   # counter-gated PDL dependent of the MoE kernel
            e.fin_sum_pdl(ws["y"], ws["slot"], tw, self.post_w, ws["out"], ws["chunks"], ws["nch"], ws["done"])
        else:
            e.fin_sum(ws["y"], ws["slot"], tw, self.post_w, ws["out"])   # post-expert norm, weights, sum per token
        return ws["out"]


class _MxMoE:
    """The local experts at T < BIG_MOE_MIN_TOKENS on both layer kinds (fused NVFP4 MoE kernel). The routing
    metadata is built on the router's side stream right after routing (side_work); the pre-expert norm is fused into
    the routed-row scatter, so expert_input is the raw pooler output."""

    MX_VAR = "seed"   # the _MX_VARIANTS build this route runs (routes.py subclasses set it)

    def __init__(self, data, state):
        self.bank = state["mx_bank"]
        self.ws = self.bank.workspace(data["config"]["tokens"], data["stream"].device)
        self.ext = _mx_ext(self.MX_VAR)

    def side_work(self, topk_ids, data):
        self.bank.route(topk_ids, data["local_start"], self.ws, self.ext,
                        bool(data["config"]["window"]) or self.NO_KH_FULL)

    NO_KH_FULL = False   # full layers take the sliding K-half cutoff too (t4f on w16mmaf4)
    PDL = False   # counter-gated PDL fin_sum only on routes that measured it a gain (t1s)

    def __call__(self, expert_input, topk_weights, topk_ids, data, state):
        return self.bank.experts(expert_input.contiguous(), topk_weights, self.ws, self.ext, self.PDL)


# ------------------------------------------------------------------------------------------------ routing, T >= 8192
# The local experts at T >= 8192, both layer kinds: the routing kernels and the pooler + router hook below; the
# MoE object (on the MoE GEMM extension above) is in the section right above _moe_for.
#   _big_route_kernel (Triton: each route's local expert and atomic rank, per-expert counts; the fallback of the
#   routing kernel in the pooler hook).

@triton.jit
def _big_route_kernel(Ids, LocalStart, Counts, Pos, NTOK8, NE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < NTOK8
    ids = tl.load(Ids + r, mask=m, other=0)
    e = (ids - tl.load(LocalStart) + 256) % 256
    loc = m & (e < NE)
    rank = tl.atomic_add(Counts + e, 1, mask=loc)
    tl.store(Pos + r, tl.where(loc, e * NTOK8 + rank, -1), mask=m)


# ------------------------------------------------------------------------------------------------ MoE, T >= 8192
# The local experts at T >= BIG_MOE_MIN_TOKENS on the PERSISTENT fused NVFP4 MoE kernel of the T < 8192 section (its
# extension and its K-permuted bank state["mx_bank"]: one CTA per SM, a type-sorted global item queue, one ring
# for the CTA's life, async epilogue on three storer warps, quad items for <= 32-row chunks, wgmma N in steps of 16).
# Its own routing kernel (moe_route_kernel: ONE 1024-thread CTA over 8T routes, ~95 us at 16K) would end 60-77 us
# after the pooler, on the critical path, so the routing here is gl_route16 (one CUDA kernel in the pooler hook
# above; side_work's Triton _big_route_kernel is the fallback) and only the chunk list is built in moe_route_kernel's
# order:
#   side stream (in the hook, beside the pooler): gl_route16 -> _big16_chunks_kernel
#     (Triton, one program, 32 lanes = local experts: the sorted-row layout packed from 0 by expert, and the
#     chunk list: the wide chunks (an expert's tail of p <= min(8 nf, 56) rows spread over ceil(p / 8) of its nf full
#     chunks: 129..136 rows), every full 128-row chunk, experts by row count largest first (ties by id), an expert's
#     chunks consecutive, then the partial chunks by row count largest first (ties in the same rank order) -- exactly
#     moe_route_kernel's order, which the persistent kernel relies on (its queue = GEMM1 items chunk-major, then
#     GEMM2, must be sorted by item type; the kernel traps otherwise); done[] zeroed; nch = (chunks, 0, 0, 0));
#   main stream: _big16_norm_scatter_kernel (Triton pre-expert norm + scatter, storing each row in the bank's
#     K-permuted column order: position q of every 64-block holds feature 16 tt + 4 j + 2 hh + bb for
#     q = 16 j + 8 hh + 2 tt + bb, as pre_norm_scatter; same RMSNorm math, eps 1e-5, weight 1 + w in FP32;
#     the row is loaded contiguously and permuted in registers, a gathered load ran 20-25 us slower at 16K),
#     moe_gemms_split (moe_persist_kernel<true>: GEMM1 + SwiGLU, GEMM2; no K-half items at this T), fin_sum (the
#     CUDA post-expert norm + routing-weighted sum of the T < 8192 path).
# Weights: the T < 8192 section's bank (lossless NVFP4 repack; no second bank). Activations BF16. Every buffer depends on T only; the
# work counts live on the device (graph-capturable); nothing is kept across calls but shape-sized scratch.


@triton.jit
def _big16_chunks_kernel(Counts, Layout, Chunks, Nch, Done, CHUNK: tl.constexpr, CS: tl.constexpr):
    i = tl.arange(0, 32)
    v = tl.load(Counts + i * CS)
    incl = tl.cumsum(v, 0)
    base = incl - v
    tl.store(Layout + i, base)
    tl.store(Layout + 32, tl.sum(v, 0))
    nf0 = v // CHUNK
    p0 = v - nf0 * CHUNK
    # a tail of p0 <= min(8 nf0, 56) rows is spread over wide = ceil(p0 / 8) of the expert's chunks (129..136 rows)
    wide = tl.where((nf0 >= 1) & (p0 > 0) & (p0 <= 8 * nf0) & (p0 <= 56), (p0 + 7) // 8, 0)
    nfull = nf0 - wide
    part = tl.where(wide > 0, 0, p0)
    vi = v[:, None]
    vj = v[None, :]
    ii = i[:, None]
    jj = i[None, :]
    rank = tl.sum(((vj > vi) | ((vj == vi) & (jj < ii))).to(tl.int32), 1)   # by row count, largest first
    ri = rank[:, None]
    rj = rank[None, :]
    wb = tl.sum(tl.where(rj < ri, wide[None, :], 0), 1)                      # first wide chunk of expert i
    nwide = tl.sum(wide, 0)
    cb = nwide + tl.sum(tl.where(rj < ri, nfull[None, :], 0), 1)             # first full chunk of expert i
    nfull_all = nwide + tl.sum(nfull, 0)
    pi = part[:, None]
    pj = part[None, :]
    pb = tl.sum(((pj > 0) & ((pj > pi) | ((pj == pi) & (rj < ri)))).to(tl.int32), 1)
    npart = tl.sum((part > 0).to(tl.int32), 0)
    zero = tl.zeros([32], tl.int32)
    f = tl.arange(0, 4)[None, :]   # chunk entry (expert, first row, rows, 0): one 16-B store per lane
    # chunk order: wide chunks, full chunks, partial chunks; an expert's rows: its wide chunks (136 rows each, the last
    # one the rest of the tail), then its full chunks
    for k in range(0, tl.max(wide, 0)):
        m = k < wide
        rows = tl.where(k + 1 < wide, CHUNK + 8, CHUNK + p0 - 8 * (wide - 1))
        v4 = tl.where(f == 0, i[:, None], tl.where(f == 1, (base + k * (CHUNK + 8))[:, None],
                                                   tl.where(f == 2, rows[:, None], 0)))
        tl.store(Chunks + (wb + k)[:, None] * 4 + f, v4, mask=m[:, None])
        tl.store(Done + wb + k, zero, mask=m)
    fb0 = base + wide * CHUNK + tl.where(wide > 0, p0, 0)
    for k in range(0, tl.max(nfull, 0)):
        m = k < nfull
        v4 = tl.where(f == 0, i[:, None], tl.where(f == 1, (fb0 + k * CHUNK)[:, None], tl.where(f == 2, CHUNK, 0)))
        tl.store(Chunks + (cb + k)[:, None] * 4 + f, v4, mask=m[:, None])
        tl.store(Done + cb + k, zero, mask=m)
    mp = part > 0
    v4 = tl.where(f == 0, i[:, None], tl.where(f == 1, (base + nfull * CHUNK)[:, None], tl.where(f == 2, part[:, None], 0)))
    tl.store(Chunks + (nfull_all + pb)[:, None] * 4 + f, v4, mask=mp[:, None])
    tl.store(Done + nfull_all + pb, zero, mask=mp)
    tl.store(Nch + i, tl.where(i == 0, nfull_all + npart, 0), mask=i < 4)   # chunks, queue head, CTAs finished, no K halves


@triton.jit
def _big16_norm_scatter_kernel(X, W, Pos, Layout, A, Slot, NTOK8, EPS, TOPK: tl.constexpr, K: tl.constexpr):
    # one program per token: RMSNorm(x) * (1 + w) once, stored to each of its local routes' sorted rows in the bank's
    # K-permuted column order (see above)
    t = tl.program_id(0)
    c = tl.arange(0, K)
    x = tl.load(X + t.to(tl.int64) * K + c).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / K + EPS)
    y = (x * rstd * tl.load(W + c)).to(tl.bfloat16)
    # feature 64 blk + 16 tt + 4 j + 2 hh + bb -> position 64 blk + 16 j + 8 hh + 2 tt + bb (contiguous load and store,
    # the permutation in registers)
    y = tl.reshape(tl.permute(tl.reshape(y, (K // 64, 4, 4, 2, 2)), (0, 2, 3, 1, 4)), (K,))
    for s in tl.static_range(TOPK):
        r = t * TOPK + s
        pos = tl.load(Pos + r)
        if pos < 0:
            tl.store(Slot + r, -1)
        else:
            e = pos // NTOK8
            p = tl.load(Layout + e) + pos - e * NTOK8
            tl.store(Slot + r, p)
            tl.store(A + p.to(tl.int64) * K + c, y)


_BIG16_VAR = "w16mmaf4"   # T >= 8192 MoE on the w16mmaf4 build (mma.sync small-N items, 4-CTA/SM fin_sum)


class _Big16Ws:
    """Per token count scratch (shapes only): routing buffers, the chunk list and the TMA maps."""

    def __init__(self, T, device):
        r = T * TOP_K
        maxch = r // _MX_CHUNK + LOCAL_EXPERTS + 1
        self.counts = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device)
        self.gl_cnt = torch.zeros(LOCAL_EXPERTS * _GL_CNT_STRIDE, dtype=torch.int32, device=device)  # gl_route16
        self.layout = torch.zeros(LOCAL_EXPERTS + 1, dtype=torch.int32, device=device)
        self.pos = torch.empty(r, dtype=torch.int32, device=device)
        self.slot = torch.empty(r, dtype=torch.int32, device=device)
        self.chunks = torch.zeros((maxch, 4), dtype=torch.int32, device=device)
        self.nch = torch.zeros(4, dtype=torch.int32, device=device)
        self.done = torch.zeros(maxch, dtype=torch.int32, device=device)
        self.xs = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=device)
        self.inter = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=device)
        self.y = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=device)
        self.out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=device)
        self.mx_part = torch.zeros(1, dtype=torch.float32, device=device)   # no K-half items at this T
        self.mx_flags = torch.zeros(1, dtype=torch.int32, device=device)
        e = _mx_ext()
        self.tm_xs = e.make_tmap(self.xs)
        self.tm_inter = e.make_tmap(self.inter)
        self.mx_tm_y = e.make_tmap(self.y)
        self.tmaps = {}


class _Big16Experts:
    """T >= BIG_MOE_MIN_TOKENS, both layer kinds: the chunk-list / norm-scatter kernels and fin_sum around the
    persistent GEMM kernel (see the section comment); routes._Big16MoE adds the pooler_router hook and gl_route16."""

    def __init__(self, data, state):
        T = data["config"]["tokens"]
        bufs = state.setdefault("big16_bufs", {})
        ws = bufs.get(T)
        if ws is None:
            ws = bufs[T] = _Big16Ws(T, data["stream"].device)
        self.ws, self.T, self.bank = ws, T, state["mx_bank"]
        self.routed = False

    def side_work(self, topk_ids, data):
        ws, r = self.ws, self.T * TOP_K
        ws.counts.zero_()
        _big_route_kernel[(triton.cdiv(r, 1024),)](topk_ids, data["local_start"], ws.counts, ws.pos, r, 32, 1024,
                                                    num_warps=4)
        _big16_chunks_kernel[(1,)](ws.counts, ws.layout, ws.chunks, ws.nch, ws.done, _MX_CHUNK, 1, num_warps=1)
        self.routed = True

    def __call__(self, expert_input, topk_weights, topk_ids, data, state):
        ws, bk, T = self.ws, self.bank, self.T
        r = T * TOP_K
        if not self.routed:
            self.side_work(topk_ids, data)
        tw = topk_weights.to(torch.float32).contiguous()
        _big16_norm_scatter_kernel[(T,)](expert_input, state["big_pre_w"], ws.pos, ws.layout, ws.xs, ws.slot, r,
                                           1e-5, TOP_K, D_EXPERT, num_warps=4)
        var = _BIG16_VAR if (state.get("mx_var_ok") or {}).get(_BIG16_VAR) else "seed"
        e = _mx_ext(var)
        if var == "seed":
            tm = (ws.tm_xs, ws.tm_inter, ws.mx_tm_y)
        else:   # the variant's own TMA maps (its wide box)
            tm = ws.tmaps.get(var)
            if tm is None:
                tm = ws.tmaps[var] = (e.make_tmap(ws.xs), e.make_tmap(ws.inter), e.make_tmap(ws.y))
        e.moe_gemms_split(tm[0], tm[1], bk.w13q, bk.gs13, ws.inter, bk.w2q, bk.gs2, ws.y,
                          ws.chunks, ws.nch, ws.done, ws.mx_part, ws.mx_flags, tm[2])
        e.fin_sum(ws.y, ws.slot, tw, state["post_expert_w"], ws.out)   # post-expert norm, weights, sum
        return ws.out


def _mx_prepare(state, weights):
    """prepare: the repacked NVFP4 bank of the MoE kernel (every T); its extension (building in a thread since the
    start of prepare) must be ready before the first call."""
    t_mid = time.perf_counter()
    if _mx_scales_ok(weights["w13_sf"], weights["w2_sf"]):
        state["mx_bank"] = _MxBank(weights)
        _mx_ext()
        print(f"[prefill] MoE bank repack + extension join {time.perf_counter() - t_mid:.1f} s (extension build "
              f"{_MX_BUILD['s']:.1f} s)", flush=True)
    else:
        state["mx_bank"] = None
    for var, box in _MX_BUILDS.items():   # every variant joined: no compile left running during the timed calls
        if box["thread"] is not None:
            box["thread"].join()
        if var != "seed":
            print(f"[prefill] MoE extension build {var}: "
                  + (f"failed ({box['err']}), its cells run the seed's" if box["err"] is not None
                     else f"{box['s']:.1f} s"), flush=True)
    state["mx_var_ok"] = {var: box["ext"] is not None for var, box in _MX_BUILDS.items()}
    if state["mx_bank"] is None:
        print("[prefill] a block scale is not a positive normal E4M3 value: the fallback MoE path runs", flush=True)
    state["big_pre_w"] = (1.0 + weights["pre_expert_norm"].float()).contiguous()

# ===== module routes.py =====
# full-layer attention on the llrl / llrl4 builds of k_attn.py (PFC_LLO16: f16 P V accumulators)
# sliding attention on the ll0 build; MoE on the w24 / w16 mma.sync builds with the smem fin_sum

from collections import namedtuple

import torch
import torch.nn.functional as F

pass










pass














pass
pass










pass


# ------------------------------------------------------------------------------------------------ the layer pipeline
# One pipeline for both layer kinds; the stages are hooks. SGLang's forms (used by the fallbacks):
#   _attn_stage            QK-norm (+RoPE), K/V into the FP8 cache, FA3, output norm x gate
#   _pooler_router_stage   the pooler (main stream) beside the router GEMM(s) + routing (side stream)
#   _MidMoE                the local experts at T < BIG_MOE_MIN_TOKENS
#   _BigMoE                the local experts at T >= BIG_MOE_MIN_TOKENS
BIG_MOE_MIN_TOKENS = 8192


# ------------------------------------------------------------------------------------------------ pooler + router hooks
# Router first. At T <= _MX_ROUTER_FIRST_MAX the router's BF16 hi|lo GEMM (one [8192, 512] operand, FP32
# accumulation and output; or, if prepare's timing picks it, a split-K strided batch whose FP32 partials gl_rsum sums
# with the halves on the side stream) runs alone on the main stream BEFORE the pooler, then the halves' sum, the routing and the MoE route
# kernel run on the side stream beside the pooler. Beside the pooler the router GEMM is slowed ~8x and ends ~25 us
# after it at T = 753; alone it takes ~12 us. Above this T _MxMoERouterBeside keeps the same order (its pooler_router).
# Up to 8 tokens the FP32 router (_router_logits) runs.
_MX_ROUTER_FIRST_MAX = 1536


class _MxMoERouterFirst(_MxMoE):
    def pooler_router(self, ffn_input, router_input, data, state):
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        both = None
        if ffn_input.shape[0] <= ROUTER_FP32_MAX_TOKENS:
            logits = _router_logits(ffn_input, router_input, data, state)
        else:
            both = _gl_router_gemm(ffn_input, state)
        # the pooler is enqueued right behind the router GEMM; the halves' add, the routing and the route kernel run on
        # the side stream beside it (on the main stream the add cost 2 us and let the routing kernel's 753 CTAs take
        # the SMs before the pooler, a cooperative cuBLAS kernel, could start)
        ready = torch.cuda.Event()
        ready.record(main_stream)
        expert_input = _glue_gemm(ffn_input, state["dense"]["pooler"], state, "pooler")
        side_stream.wait_event(ready)
        with torch.cuda.stream(side_stream):
            if both is not None:
                logits = _gl_router_logits(both)
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
            self.side_work(topk_ids, data)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids, logits) + ((both,) if both is not None else ()):
                tensor.record_stream(side_stream)
            for tensor in (topk_weights, topk_ids):
                tensor.record_stream(main_stream)
        return expert_input, topk_weights, topk_ids


class _MxMoERouterBeside(_MxMoE):
    """1536 < T < 8192: the router's BF16 hi|lo pair as ONE [8192, 512] GEMM (FP32 out, halves summed in FP32:
    _router_logits' full-layer path, here on both layer kinds) first on the main stream, the pooler right behind it, then the
    halves' sum + routing (one kernel, gl_route) and the route kernel on the side stream beside the pooler.
    (_router_logits' sliding path, SGLang's two [8192, 256] GEMMs, had its second GEMM starved by the pooler: at
    T = 3012 it ended ~23 us after the pooler, and routing + route ~30 us later.)"""

    def pooler_router(self, ffn_input, router_input, data, state):
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        # the router GEMM first, alone on the main stream, the pooler right behind it: a fixed order (as sibling graph
        # branches the two GEMMs started in whichever order the capture produced; a cuBLASLt workspace memset node at
        # the head of one branch was enough to flip it, and pooler-first left ~250 us of routing exposed at 16K); the
        # halves' sum + routing (gl_route: SGLang's MuseSpark routing, bit-identical) and side_work on the side stream
        # beside the pooler
        both = _gl_router_gemm(ffn_input, state)
        ready = torch.cuda.Event()
        ready.record(main_stream)
        expert_input = _glue_gemm(ffn_input, state["dense"]["pooler"], state, "pooler")
        side_stream.wait_event(ready)
        with torch.cuda.stream(side_stream):
            topk_weights, topk_ids = _gl_route(both, state)
            self.side_work(topk_ids, data)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids, both):
                tensor.record_stream(side_stream)
            for tensor in (topk_weights, topk_ids):
                tensor.record_stream(main_stream)
        return expert_input, topk_weights, topk_ids


# Variants: alternative MoE code for two cells, as the _MX_VARIANTS builds of the same kernel
# (pooler + router hooks unchanged).
class _MxMoERouterFirstT1f(_MxMoERouterFirst):
    """Route moe_mx_first_t1f (t1f: full layer, B = 1, T <= 1536): two-queue schedule + mma.sync small-N items
    (an earlier t1f variant)."""
    MX_VAR = "tqmma"


class _MxMoERouterBesideT4f(_MxMoERouterBeside):
    """Route moe_mx_beside_t4f (t4f: full layer, B >= 2, 1536 < T < 8192): two-queue schedule gated to K-half shapes
    (an earlier t4f variant)."""
    MX_VAR = "tq"


# the 144/152-row chunk MoE builds + mma.sync small-N items (+ PDL fin_sum)
_W_VAR = "w24mmaf4"          # T <= 1536 (t1s; also t1f when _W_FULL_FIRST)
_W_VAR_BESIDE = "w16mmaf4"   # 1536 < T < 8192 (t4s; also t4f when _W_FULL_BESIDE)


class _MxMoERouterFirstW(_MxMoERouterFirst):
    MX_VAR = _W_VAR
    PDL = True


class _MxMoERouterBesideW(_MxMoERouterBeside):
    MX_VAR = _W_VAR_BESIDE
    PDL = False
    NO_KH_FULL = True   # t4f on w16mmaf4 without K-half GEMM2 items (paired 1.024x / 1.007x)


# Pooler + router at T >= BIG_MOE_MIN_TOKENS (the stage hook pooler_router): the router is always the one
# [8192, 512] hi|lo GEMM with FP32 output, halves summed in FP32 (SGLang's sliding layers use two
# [8192, 256] GEMMs, whose second one only got SMs at the pooler's drain: ~125 us of routing past the pooler at fs32).
# The router GEMM runs first on the main stream, the pooler right behind it, and the routing (gl_route16: the
# halves' add, SGLang's MuseSpark routing math and the route ranks in one CUDA kernel) + the chunk list on the side
# stream beside the pooler (a fixed order; see pooler_router).


class _Big16MoE(_Big16Experts):
    """T >= BIG_MOE_MIN_TOKENS, both layer kinds: k_moe's _Big16Experts plus the pooler_router hook and gl_route16
    (the routing and route ranks in one glue-extension kernel, then k_moe's chunk-list kernel)."""

    def pooler_router(self, ffn_input, router_input, data, state):
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        # the router GEMM first, alone on the main stream, the pooler right behind it: a fixed order (as sibling graph
        # branches the two GEMMs started in whichever order the capture produced; a cuBLASLt workspace memset node at
        # the head of one branch was enough to flip it, and pooler-first left ~250 us of routing exposed at 16K); the
        # routing (one kernel: halves' add, MuseSpark routing, route ranks) + chunk list on the side stream beside the
        # pooler: it runs in the pooler's tail and ends with it (SGLang's add + routing + the Triton route kernel
        # ended 43-50 us after it)
        both = _gl_router_gemm(ffn_input, state)
        ready = torch.cuda.Event()
        ready.record(main_stream)
        expert_input = _glue_gemm(ffn_input, state["dense"]["pooler"], state, "pooler")
        side_stream.wait_event(ready)
        with torch.cuda.stream(side_stream):
            topk_weights, topk_ids = self.gl_route16(both, data, state)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids, both):
                tensor.record_stream(side_stream)
            for tensor in (topk_weights, topk_ids):
                tensor.record_stream(main_stream)
        return expert_input, topk_weights, topk_ids

    def gl_route16(self, both, data, state):
        """Router GEMM output fp32 [T, 512] -> (topk_weights fp32 [T, 8], topk_ids int32 [T, 8]), with the route
        positions, counts and chunk list side_work would build (one CUDA kernel + the chunk kernel)."""
        ws, T = self.ws, self.T
        w = torch.empty((T, TOP_K), dtype=torch.float32, device=both.device)
        ids = torch.empty((T, TOP_K), dtype=torch.int32, device=both.device)
        ws.gl_cnt.zero_()
        _glue_ext().gl_route16(both, state["glue_router_bias"], data["local_start"], w, ids,
                                       ws.gl_cnt, _GL_CNT_STRIDE, ws.pos, 0.1767766952966369, 1e-15, 1.0)
        _big16_chunks_kernel[(1,)](ws.gl_cnt, ws.layout, ws.chunks, ws.nch, ws.done, _MX_CHUNK, _GL_CNT_STRIDE,
                                     num_warps=1)
        self.routed = True
        return w, ids


# The pooler / router stage at T >= _GLUE_ROUTER_MIN_T for MoE objects without a hook. SGLang runs
# sliding layers' router as two [8192, 256] GEMMs + an add (the second GEMM only gets SMs at the pooler's tail: fs32
# ~120 us after the pooler) and full layers' as one [8192, 512] hi|lo GEMM. Here both layer kinds use the hi|lo GEMM on
# the side stream beside the pooler, and one CUDA kernel (a warp per token) sums hi + lo and does SGLang's MuseSpark routing (sigmoid of
# 0.17678 x logits, + bias to choose the top 8, weights = scores / (sum + 1e-15) x route_scale). MoE objects with a
# pooler_router hook, and T below the threshold, keep _pooler_router_stage.
_GLUE_ROUTER_MIN_T = 8192


def _glue_pooler_router_stage(ffn_input, router_input, data, state, moe):
    if getattr(moe, "pooler_router", None) is not None or ffn_input.shape[0] < _GLUE_ROUTER_MIN_T:
        return _pooler_router_stage(ffn_input, router_input, data, state, moe)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    expert_input = _glue_gemm(ffn_input, state["dense"]["pooler"], state, "pooler")
    with torch.cuda.stream(side_stream):
        both = _glue_gemm(ffn_input, state["glue_router_cat"], state, "router", out_fp32=True)
        topk_weights, topk_ids = _glue_route(both, state)
        side = getattr(moe, "side_work", None)
        if side is not None:
            side(topk_ids, data)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        ffn_input.record_stream(side_stream)
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    return expert_input, topk_weights, topk_ids


# ------------------------------------------------------------------------------------------------ the route table
Route = namedtuple("Route", "attn moe bnd")

ROUTES = {
    # attention: qkv -> o bf16 [T, 1024] (+ the step's K/V rows in the cache); call(data, state, qkv)
    "attn_pfc": ("k_attn", _fa8_prepare, _fa8_pfc_stage),       # 1-token pages: pfc (+ key splits, merge)
    "attn_pfp": ("k_attn", _fa8_prepare, _fa8_pfc_stage),       # sliding, > 300 units: persistent pfp
    # variants: the same routes on other builds of the pfc source (k_attn._FA8_VARIANTS)
    "attn_pfc_ones": ("k_attn", _fa8_prepare, _fa8_ones_stage),  # f32f, f64f: ones-column row sums
    "attn_pfp_ones": ("k_attn", _fa8_prepare, _fa8_ones_stage),  # f32s: the same on pfp
    "attn_pfc_t4f": ("k_attn", _fa8_prepare, _fa8_t4f_stage),    # t4f: ones + full-layer PVT order
    "attn_pfc_t1f": ("k_attn", _fa8_prepare, _fa8_t1f_stage),    # t1f: ones + prescale (lazy max off)
    "attn_pfc_ll0": ("k_attn", _fa8_prepare, _fa8_ll0_stage),    # sliding: ll0 (pfc + pfp)
    "attn_pfc_ll": ("k_attn", _fa8_prepare, _fa8_ll_stage),      # full layers: FP16 QK^T + log-linear exp2
    "attn_fa3": ("k_attn", _fa8_prepare, _fa8_fa3_stage),       # 64-token pages (or no pfc build): front + FA3
    "attn_sglang": ("k_attn", common_prepare, _attn_stage),     # other heads / KV scale != 1: SGLang's stage
    # experts (+ their pooler + router stage): call(data, state) -> the MoE object
    "moe_mx_first": ("k_moe", _mx_prepare, _MxMoERouterFirst),    # T <= 1536: router GEMM, pooler, side routing
    "moe_mx_beside": ("k_moe", _mx_prepare, _MxMoERouterBeside),  # 1536 < T < 8192
    "moe_big16": ("k_moe", _mx_prepare, _Big16MoE),               # T >= 8192: gl_route16 + Triton chunk list
    # variants: the same routes on other builds of the MoE source (k_moe._MX_VARIANTS)
    "moe_mx_first_t1f": ("k_moe", _mx_prepare, _MxMoERouterFirstT1f),    # t1f: two-queue + mma.sync
    "moe_mx_beside_t4f": ("k_moe", _mx_prepare, _MxMoERouterBesideT4f),  # t4f: two-queue; off by default
    "moe_mx_first_w": ("k_moe", _mx_prepare, _MxMoERouterFirstW),     # w24 + mma + PDL fin_sum
    "moe_mx_beside_w": ("k_moe", _mx_prepare, _MxMoERouterBesideW),   # w16 + mma
    "moe_fb_mid": ("k_fallback", _fb_prepare, _MidMoE),          # no MoE bank, T < 8192: humming
    "moe_fb_big": ("k_fallback", _fb_prepare, _BigMoE),          # no MoE bank, T >= 8192: humming / grouped mm
    # boundaries: call = (attention boundary, FFN boundary)
    "bnd_glue": ("k_glue", _glue_prepare, (_glue_attn_boundary, _glue_ffn_boundary)),   # T > 8
    "bnd_sglang": ("common", common_prepare, None),   # T <= 8: SGLang's modules state["attn_boundary" / "ffn_boundary"]
}


# t4f's earlier variant ran the MoE's two-queue schedule (build tq) at T = 3012; here it measured a loss (t4f
# 1.002x with it vs 1.028x on the seed's MoE, two paired runs each; repeated runs found the same), so t4f
# runs the seed's MoE. 1 brings moe_mx_beside_t4f back.
_T4F_MX_TWO_QUEUE = 0

# Variants: the shapes each variant serves (the range it was measured on); everything else, and a
# variant whose build failed, runs the seed's kernel. BEST_MIN_T = the 16K first-turn chunks.
BEST_MIN_T = 8192
# full layers on the PFC_LL build (FP16 QK^T, log-linear exp2 to the E4M3 code)
_ATTN_LL_FULL = 1
_ATTN_LL_SLIDING = 0
_ATTN_LL0_SLIDING = 1   # every sliding layer on the ll0 build (pfc and pfp)


def attn_route(data, state):
    """The attention route from the config and shapes (and which pfc extension variants built)."""
    if not _attn_ok(data):
        return "attn_sglang"
    cfg = data["config"]
    if not (_fa8_use_pfc(cfg) and state.get("fa8_pfc") is not None):
        return "attn_fa3"
    var = state.get("fa8_var") or {}
    if cfg["window"] and _ATTN_LL0_SLIDING and var.get("ll") is not None:   # sliding log-linear
        return "attn_pfc_ll0"
    if _fa8_persist(cfg):   # sliding layers with many units
        # f32s (B1 L16384): the ones-column row sums (measured 1.021x); the L4096 test keeps the seed's
        return "attn_pfp_ones" if cfg["q_len"] >= BEST_MIN_T and var.get("ones") is not None else "attn_pfp"
    if not cfg["window"] and _ATTN_LL_FULL and var.get("ll") is not None:   # full layers: PFC_LL
        return "attn_pfc_ll"
    if cfg["window"] and _ATTN_LL_SLIDING and var.get("llr") is not None and var.get("ll") is not None:
        return "attn_pfc_ll"   # sliding pfc (t1s, t4s): PFC_LL with the turn ring
    if cfg["window"]:       # t1s, t4s: their winners measured within noise of the bar -> the seed's kernel
        return "attn_pfc"
    if cfg["batch"] >= 2:   # t4f: ones + full-layer PVT order (1.039x)
        return "attn_pfc_t4f" if var.get("ones") is not None else "attn_pfc"
    if cfg["q_len"] < BEST_MIN_T:   # t1f (and the B1 ctx3000 L753 test): ones + prescale (1.030x; lazy max off)
        return "attn_pfc_t1f" if var.get("t1f") is not None else "attn_pfc"
    cap = data["page_table"].shape[1] * cfg["page_size"]
    if cap > cfg["q_len"]:  # f32f, f64f (cached context): ones (1.035x / 1.055x)
        return "attn_pfc_ones" if var.get("ones") is not None else "attn_pfc"
    return "attn_pfc"       # f0 (no cached context): its winner measured 1.007x -> the seed's kernel


_W_FULL_FIRST = 1    # full layers at T <= 1536 (t1f) on the w24 build too
_W_FULL_BESIDE = 1   # full layers at 1536 < T < 8192 (t4f) on the w16 build too


def moe_route(data, state):
    """The expert stage for this call's shape (token count only; the fallbacks when prepare found no MoE bank)."""
    tokens = data["config"]["tokens"]
    if tokens >= BIG_MOE_MIN_TOKENS:
        return "moe_fb_big" if state.get("mx_bank") is None else "moe_big16"
    if state.get("mx_bank") is None:   # prepare found block scales the kernel does not take
        return "moe_fb_mid"
    cfg, ok = data["config"], state.get("mx_var_ok") or {}
    if tokens <= _MX_ROUTER_FIRST_MAX:
        if (cfg["window"] or _W_FULL_FIRST) and ok.get(_W_VAR):
            return "moe_mx_first_w"
        # t1f (and the B1 ctx3000 L753 test): two-queue + mma.sync; t1s keeps the seed's
        if not cfg["window"] and cfg["batch"] == 1 and ok.get("tqmma"):
            return "moe_mx_first_t1f"
        return "moe_mx_first"
    # t4f: two-queue only with _T4F_MX_TWO_QUEUE (off: measured a loss); t4s keeps the seed's
    if (cfg["window"] or _W_FULL_BESIDE) and ok.get(_W_VAR_BESIDE):
        return "moe_mx_beside_w"
    if _T4F_MX_TWO_QUEUE and not cfg["window"] and cfg["batch"] >= 2 and ok.get("tq"):
        return "moe_mx_beside_t4f"
    return "moe_mx_beside"


def bnd_route(data):
    return "bnd_glue" if data["config"]["tokens"] > ROUTER_FP32_MAX_TOKENS else "bnd_sglang"


def route_for(data, state):
    return Route(attn_route(data, state), moe_route(data, state), bnd_route(data))


def layer_forward(data, state, route):
    """(next layer's attention input bfloat16 [T, 8192], residual stream float32 [T, 8192], experts int32 [T, 8]),
    and the step's K/V rows written into the cache. MuseSpark1xDecoderLayer.forward with each stage's route."""
    cfg = data["config"]
    tokens = cfg["tokens"]
    dense = state["dense"]
    moe = ROUTES[route.moe][2](data, state)
    if route.attn == "attn_pfc_ll":
        _fa8_rl_early(data, state)   # PFC_RL: the cached prefix's K / V^T tile images beside the qkv GEMM
    # Attention: MuseSpark1xAttention.forward.
    qkv = _glue_gemm(data["attn_input"], dense["qkv_gate"], state, "qkv")
    o = ROUTES[route.attn][2](data, state, qkv)
    attn_output = _glue_gemm(o, dense["o"], state, "o")  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = route.bnd == "bnd_glue"   # tokens > ROUTER_FP32_MAX_TOKENS
    xdg = _glue_attn_boundary(data, state, attn_output) if split_router else None
    if xdg is not None:
        ffn_input, stream, router_input = xdg[0], xdg[1], None
    else:
        ffn_input, stream, router_input = state["attn_boundary"](
            data["stream"], attn_output, branch_dtype=torch.bfloat16,
            router_dtype=None if split_router else torch.float32)
    expert_input, topk_weights, topk_ids = _glue_pooler_router_stage(ffn_input, router_input, data, state,
                                                                             moe)
    expert_output = moe(expert_input, topk_weights, topk_ids, data, state)  # all-reduce: identity
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _glue_gemm(expert_output, dense["unpooler"], state, "unpooler")

    # Post-FFN boundary, with the next layer's pre-attention norm.
    if xdg is not None:
        next_attn_input, stream = _glue_ffn_boundary(data, state, xdg, attn_output, ffn_output)
    else:
        next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids

# ===== module entry.py =====
"""Prefill layer (muse_prefill_layer): one MuseSpark1x decoder layer (attention, router, local experts, the two FP32
residual boundaries) for OKC's prefill shapes, written for H200 (sm_90a).

kernel_fn runs MuseSpark1xDecoderLayer.forward with every stage replaced; each choice below depends on the call's
shapes and config only (token count, layer kind, page size, page-table width, head counts, cache scale), never on
values:
- Dense GEMMs (qkv, o, pooler, unpooler): cuBLAS, or the cuBLASLt algorithm prepare() picked for that (GEMM, token
  count) by timing synthetic inputs (F.linear for any other token count); plans that need a workspace (a memset node
  in the graph) are charged that node's cost, and the pooler takes none.
- Attention (_fa8_stage): a Triton front (QK-norm, RoPE, q -> E4M3, the step's K / V rows into the FP8 cache), then
  for 1-token pages a CUDA FP8 flash-attention forward (pfc; its persistent form pfp on sliding layers with many
  (query block, KV head) units) with the output RMSNorm x sigmoid(gate) in its epilogue. A unit's keys may be split
  over CTAs: equal pieces, or on full layers big pieces plus one small tail piece that fills the last wave's idle SMs
  (a shape-only dispatch model picks the split), or under pfp the units of its last round (at most half a wave) in
  two key halves; a merge kernel combines the pieces' FP32 partials and applies the norm-gate. Full layers with
  >= 32K keys of capacity and at least two waves of units (the 16K chunks) walk each CTA's key tiles last to first
  (FA3's order). 64-token pages use SGLang's FA3 + norm-gate on the front's E4M3 q.
- Attention boundary and FFN boundary (T > 8): persistent CUDA row kernels with SGLang's FusedPostNormResidualPreNorm
  math, BF16 round trips included (T <= 8: SGLang's modules).
- Pooler + router: the router as one BF16 [hi | lo] GEMM with FP32 output, first on the main stream (up to 1536 tokens
  prepare's timing may pick a cuBLASLt split-K strided batch with FP32 partials), the pooler right behind it; the
  halves' (and partials') sum, SGLang's MuseSpark routing and the experts' routing-metadata kernels on a side stream
  beside the pooler (from 1537 tokens the sum and the routing are one CUDA kernel with SGLang's routing math, from
  8192 tokens with the route ranks too); up to 8 tokens the FP32 router.
- Local experts, every token count: one persistent warp-specialized NVFP4 x BF16 MoE kernel (one CTA per SM, work
  items from a queue sorted by item type, TMA / bulk-copy ring, weights dequantized exactly into RS-wgmma A registers,
  GEMM1 + SwiGLU then GEMM2; each epilogue tile is staged in shared memory, a full 128- or 136-row tile written out
  by TMA stores, the others by storer warps), between a pre-expert-norm scatter of the routed rows and a CUDA finalize
  (post-expert norm, routing weights, sum per token). An expert's small row tail rides in widened chunks (up to 136
  rows), and up to 4096 tokens the GEMM2 items of the last <= 4 small chunks run as two K-half work items. Below 8192
  tokens a CUDA kernel builds the routing metadata, and the CUDA scatter lets the MoE kernel (a programmatic dependent
  launch) start its prologue early; from 8192 tokens Triton chunk-list and norm-scatter kernels feed the same kernel.

Precision:
- Dense GEMMs: BF16 x BF16, FP32 accumulation; cuBLASLt split-K only with FP32 partials.
- Router: the FP32 router split once into BF16 hi + lo halves; one GEMM with FP32 accumulation and output (a
  split-K plan's partials are FP32, summed in FP32 in a fixed order), the halves summed in FP32 (FP32
  F.linear up to 8 tokens). Routing: SGLang's MuseSpark routing math (the CUDA routing kernels' outputs matched
  SGLang's bit for bit in our tests).
- Experts: the NVFP4 weights are repacked once in prepare() by permutation only (the same E2M1 codes, each at fixed
  bit positions of 32-bit words, and the same E4M3 block-scale bytes); in the kernel E2M1 x E4M3 becomes an exact
  BF16 product, the FP32 per-expert global scales multiply the FP32 accumulators. Routed rows, the SwiGLU output and
  the expert output are BF16. SwiGLU reads GEMM1's FP32 accumulators (finer than SGLang's BF16 GEMM1 output); its
  SiLU is g / (1 + exp(-g)) in FP32 at every token count (fast-math exp and division, as SGLang's silu_and_mul is
  built on H200). A K-half pair's FP32 partials are added in FP32 in a fixed order. The pre- and post-expert norms
  and the routing-weighted sum use FP32 math.
- Attention: q in E4M3 and the K / V cache in E4M3, as SGLang's FA3 FP8 path; QK^T and P V on FP8 tensor cores into
  FP32 accumulators, as in FA3 (FP8 tensor-core sums keep fewer bits than FP32 adds when they align the products, in
  FA3 as here); P rounded to E4M3 with FA3's scaling, the format and scaling of SGLang's own FA3 FP8 kernel: the
  running row max maps to P = 2^8 (FA3's Max_offset 8). Ours is the row max rounded to F16 where FA3 keeps it in
  FP32, so the max key's P is 2^8 within that rounding and stays below E4M3's largest value, 448, while the
  log2-scaled scores are below 2048 in magnitude. The softmax row sum l is, as in FA3, an FP32 sum of the FP32 P
  before its E4M3 rounding, formed on the CUDA cores: per thread and key tile four independent FADD chains per row,
  added to a running FP32 sum that is rescaled with O whenever the running row max moves, then summed over the
  row's four threads. Split pieces' partials are FP32 and merged in FP32. Every visible key is attended. O / l is
  rounded to BF16 before the output norm x gate, whose sigmoid is 1 / (1 + e^-x) with CUDA's fast __expf and
  __fdividef (relative error ~1e-6 for |x| <= 8 and below 2e-5 wherever the sigmoid is a normal FP32 number: far
  below BF16 rounding). Measured against FP64 attention on sampled exact rows, the error is at the level of
  SGLang's FA3 call on every scored shape (0.92-1.04x its error in samples of 256 and 1,024 rows per shape); the
  full layers with >= 32K keys of capacity and at least two waves of units walk their key tiles in FA3's order
  (last to first), and on those shapes the measured error is at or below FA3's.
- Boundaries: FP32 residual stream with SGLang's own BF16 round trips.

Fallbacks: block scales that are not positive normal E4M3 values (prepare() checks every byte) run SGLang's layer
with humming's NVFP4 GEMMs (_MidMoE / _BigMoE); other head counts or a KV scale != 1 run SGLang's attention
(_attn_stage).

Native code: three torch.utils.cpp_extension.load_inline extensions (attention, MoE, boundaries + routing kernels +
cuBLASLt), each compiled in a thread started at import and joined in prepare(), and Triton kernels. kernel_fn is
CUDA-graph capturable: no host synchronization, no value-dependent host control flow; per-token-count scratch and the
attention split choices depend on shapes only, and nothing derived from a call's data is kept for a later call.

Modular layout (v4 seed; the same kernels, launches and per-cell decisions as the single-file seed, moved):
  entry.py       this file: OKC prepare(weights) / kernel_fn(data, state) as a thin dispatcher, then the harness adapters
  routes.py      the route of each stage per call (shape / config only), ROUTES, and the layer pipeline
  k_attn.py      attention (front, pfc / pfp, FA3 / SGLang forms)      k_moe.py   the fused NVFP4 MoE kernel
  k_glue.py      boundaries, cuBLASLt dense GEMMs, routing kernels      k_fallback.py  humming / SGLang MoE fallbacks
  common.py      SGLang constants and modules, the base state, the build-thread helper

Per-cell variants (beyond the seed): every timed cell runs the code of its fastest earlier version, or the
seed's where that version measured within noise. The
attention and MoE sources carry the winners' changes behind macro switches and are built once per variant
(k_attn._FA8_VARIANTS: seed / ones / t1f; k_moe._MX_VARIANTS: seed / tq / tqmma); routes.attn_route / moe_route
pick the variant per cell.
"""

# The single-file seed's imports, unchanged and in its order (the kernels' modules import what they use).
import json
import time
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from humming.config import GemmType
from humming.layer import HummingMethod
from humming.schema import HummingInputSchema
from humming.schema.modelopt import ModeloptNvfp4WeightSchema
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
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
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

pass
pass
pass
pass
pass
pass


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


# ------------------------------------------------------------------------------------------------ OKC entry points
def prepare(weights: Weights):
    """Once, untimed: SGLang's modules (OKC baseline.prepare without the Marlin bank, plus the [hi | lo] router
    operand), the fallback humming banks, the repacked NVFP4 bank, the extensions (joined) and the cuBLASLt
    choices. Each family prepares its own part of the state (ROUTES in routes.py names them)."""
    # the three load_inline builds, on threads, first (the single-file seed started them at import)
    _fa8_start_build()
    _mx_start_build()
    _glue_start_build()
    t0 = time.perf_counter()
    device = weights["qkv_gate"].device
    state = common_prepare(weights)
    _fb_prepare_bank(state, weights)
    t1 = time.perf_counter()
    _fb_prepare(state, weights)
    _fa8_prepare(state)
    _mx_prepare(state, weights)
    _glue_prepare(state, weights, device)
    torch.cuda.synchronize()
    print(f"[prefill] prepare: SGLang modules + humming bank {t1 - t0:.1f} s, "
          f"the rest {time.perf_counter() - t1:.1f} s", flush=True)
    return state


def kernel_fn(data: Inputs, state):
    """(next layer's attention input bfloat16 [T, 8192], residual stream float32 [T, 8192], experts int32 [T, 8]),
    and the step's K/V rows written into the cache: the route of each stage for this call's shapes and config
    (routes.route_for), then the layer (routes.layer_forward)."""
    return layer_forward(data, state, route_for(data, state))

# run copy 11 of 19
