# okc: problem=muse_prefill_layer
# NOTICE: Apache-2.0; short producer election follows PTX elect.sync semantics.
"""v2811: first-turn shared consumer body."""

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


# Source constants only. Offline experiments select these before graph capture.
# Offline-measured constants; the public shape class is the only dispatch input.
# Context classes use capacity relative to the new-token count and cover nearby shapes.
_SHAPE_TUNING = {'short_sliding': {'narrow_first': True,
                   'expert_ctas_first': 2,
                   'expert_regs_first': 224,
                   'routing_rows': 2,
                   'router_first': True,
                   'expert_ctas': 2,
                   'expert_regs_second': 224},
 'short_full': {'narrow_first': True,
                'expert_ctas_first': 2,
                'expert_regs_first': 224,
                'expert_regs_second': 224,
                'expert_ctas': 2,
                'router_first': True,
                'serial_router': True,
                'gate_pdl': False,
                'final_warps': 4},
 'medium_sliding': {'producer_regs': 128,
                    'router_first': True,
                    'final_warps': 4,
                    'scatter_warps': 2,
                    'gate_pdl': False},
 'medium_full': {'producer_regs': 128, 'cache_block': 4096},
 'large_fresh': {'gather_ctas': 128, 'ffn_pdl': False},
 'large_sliding': {'gather_ctas': 32, 'scatter_fusion': True, 'pack_gqa': False},
 'large_mid_context': {'serial_router': True,
                       'ffn_pdl': False,
                       'gather_ctas': 64,
                       'cache_block': 8192},
 'large_long_context': {'scatter_fusion': True, 'qk_rows': 16, 'cache_block': 2048}}

def _config(tokens, window=0, capacity=0):
    if tokens < 2048:
        key = "short_sliding" if window else "short_full"
    elif tokens < 8192:
        key = "medium_sliding" if window else "medium_full"
    elif window:
        key = "large_sliding"
    elif capacity <= 2 * tokens:
        key = "large_fresh"
    elif capacity <= 4 * tokens:
        key = "large_mid_context"
    else:
        key = "large_long_context"
    return _SHAPE_TUNING.get(key, {})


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
        "router_bias": weights["router_bias"].float().contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "router_pair_t": torch.cat((hi,lo),dim=0).t().contiguous(),
        # pooler rows then router hi/lo rows: one FP32-output GEMM computes both (lossless concatenation)
        "pool_router_t": torch.cat((weights["pooler"],hi,lo),dim=0).t().contiguous(),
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
        "bank": _make_bank(weights),
        "pre_expert_raw_w": weights["pre_expert_norm"].contiguous(),
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    if torch.cuda.get_device_capability(device)[0] == 9:
        _patched_fa3_module()
    del freqs
    torch.cuda.synchronize()
    return state



def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    tune = _config(tokens, cfg["window"], data["page_table"].shape[1] * cfg["page_size"])
    # Attention: MuseSpark1xAttention.forward.
    qkv = _dense_gemm(data["attn_input"], state, "qkv_gate")
    q = (_qk_cache_vec if cfg["rope_theta"] else _qk_cache)(qkv, data, state, rows=tune.get("qk_rows",32), warps=tune.get("qk_warps",4))
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    attn_table=data["page_table"]
    if window==0 and length>8 and tokens>=2048 and tune.get("contiguous_kv",True):
        size=attn_table.shape[1]*cfg["page_size"]
        ck=torch.empty((batch,size,hkv,d),device=k_cache.device,dtype=FP8)
        cv=torch.empty_like(ck)
        gather_block=tune.get("cache_block",1024)
        _gather_cache[(batch,tr.cdiv(size*128,gather_block))](k_cache.view(torch.uint8),v_cache.view(torch.uint8),attn_table,data["cache_seqlens"],ck.view(torch.uint8),cv.view(torch.uint8),size,cfg["page_size"],attn_table.shape[1],gather_block,num_warps=tune.get("cache_warps",4))
        k_cache,v_cache,attn_table=ck,cv,None
    out = _patched_fa3_dispatch(
        q=q.view(tokens, hq, d),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=attn_table,
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        num_splits=tune.get("num_splits",0), pack_gqa=tune.get("pack_gqa",None),
        sm_margin=tune.get("sm_margin",0),
        gate=gate if state["o_norm_gate"]._use_o_norm and state["o_norm_gate"]._use_o_gate and not state["o_norm_gate"]._o_norm.has_weight else None,
        **descale,
    )
    if isinstance(out, tuple) and out[0] is None:
        o = out[1]
    else:
        if isinstance(out, tuple):
            out = out[0]
        o = _norm_gate_tuned(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, state, tune)
    attn_output = _dense_gemm(o, state, "o")  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = _boundary_tuned(state["attn_boundary"], tune, "attn",
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    if 256 <= tokens < 2048 and split_router and torch.cuda.get_device_capability(ffn_input.device)[0] == 9:
        # pooler + router hi/lo in one FP32-output GEMM; routing reads the router columns in place
        both = torch.mm(ffn_input, state["pool_router_t"], out_dtype=torch.float32)
        topk_weights, topk_ids, local_ids = _routing_pair(
            both[:, 4096:4352], both[:, 4352:], state["router_bias"], data["local_start"], rows=tune.get("routing_rows",4))
        expert_input = both[:, :4096]
    else:
        # The router and routing run on a side stream, overlapping the pooler on the main one.
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        if tune.get("serial_router",False): side_stream=main_stream
        side_stream.wait_stream(main_stream)
        if not tune.get("router_first",False):
            expert_input = _dense_gemm(ffn_input, state, "pooler")
        with torch.cuda.stream(side_stream):
            if split_router and tokens < 8192:
                pair = torch.mm(ffn_input, state["router_pair_t"], out_dtype=torch.float32)
                hi,lo = pair[:,:256],pair[:,256:]
                topk_weights, topk_ids, local_ids = _routing_pair(
                    hi, lo, state["router_bias"], data["local_start"], rows=tune.get("routing_rows",4))
            else:
                if split_router:
                    logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
                    logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
                else:
                    logits = F.linear(router_input, state["router"])
                topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
                local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
        if tune.get("router_first",False):
            expert_input = _dense_gemm(ffn_input, state, "pooler")
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids, local_ids):
                tensor.record_stream(main_stream)
    # all-reduce: identity
    expert_output = _experts(expert_input,topk_weights,local_ids,state,normalize_input=True,tuning=tune)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _dense_gemm(expert_output, state, "unpooler")

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream, _ = _boundary_tuned(state["ffn_boundary"], tune, "ffn",stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids


import triton as tr
import triton.language as tl


@tr.jit
def _route_count(Ids, Counts, R: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    c = tl.program_id(1)
    r = c * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(Ids + r, r < R, other=-1)
    tl.store(Counts + e * C + c, tl.sum((v == e).to(tl.int32), 0))


@tr.jit
def _route_prefix(Counts, Prefix, Tiles, C: tl.constexpr, CB: tl.constexpr, BM: tl.constexpr):
    e = tl.arange(0, 32)
    c = tl.arange(0, CB)
    x = tl.load(Counts + e[:, None] * C + c[None, :], c[None, :] < C, other=0)
    y = tl.cumsum(x, 1)
    tl.store(Prefix + e[:, None] * C + c[None, :], y - x, c[None, :] < C)
    n = tl.sum(x, 1)
    t = tl.cumsum(tl.cdiv(n, BM), 0)
    tl.store(Tiles + e + 1, t)
    tl.store(Tiles + 33 + e, n)
    tl.store(Tiles, 0)


@tr.jit
def _route_scatter(Ids, Prefix, Tiles, Sorted, Reverse, R: tl.constexpr, C: tl.constexpr,
                   BM: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    c = tl.program_id(1)
    r = c * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(Ids + r, r < R, other=-1)
    hit = (v == e) & (r < R)
    rank = tl.cumsum(hit.to(tl.int32), 0) - 1
    base = tl.load(Tiles + e) * BM + tl.load(Prefix + e * C + c)
    dst = base + rank
    tl.store(Sorted + dst, r, hit)
    tl.store(Reverse + r, dst, hit)
    # Other slots are marked once, by the e=0 programs.
    tl.store(Reverse + r, -1, (e == 0) & (v >= 32) & (r < R))


@tr.jit
def _decode(Codes, Scale, Global, e, n, k, N: tl.constexpr, K: tl.constexpr):
    if N == 8192:
        n = ((n % 4096) // 64) * 128 + (n % 64) + (n // 4096) * 64
    word = tl.load(Codes + e * (N * K // 8) + n[None, :] * (K // 8) + k[:, None] // 8).to(tl.uint32)
    pair = (k[:,None]//2)%4
    a0 = word & 0x81c081c0
    a1 = ((word >> 4) | (word << 28)) & 0x81c081c0
    a2 = (word << 6) & 0x81c081c0
    a3 = ((word>>6)&0x01000100)|((word<<2)&0x80c080c0)
    packed = tl.where(pair==0,a0,tl.where(pair==1,a1,tl.where(pair==2,a2,a3)))
    bits = ((packed >> (16*(k[:,None]%2)))&65535).to(tl.uint16)
    val = bits.to(tl.bfloat16,bitcast=True)
    sf = tl.load(Scale + (k[:, None] // 64)*(32*N*4) + (e*N+n[None, :])*4 + (k[:, None]//16)%4)
    sf = ((sf.to(tl.uint16)<<4)|0x6000).to(tl.bfloat16, bitcast=True)
    # BF16 multiplication preserves the E2M1 subnormals; FP32 FTZ would lose code 1.
    return tl.inline_asm_elementwise("{.reg .b32 z; mov.b32 z,0; fma.rn.bf16x2 $0, $1, $2, z;}", constraints="=r,r,r",
                                    args=[val, sf], dtype=tl.bfloat16, is_pure=True, pack=2)



@tr.jit
def _grouped_gemm(X, Codes, Scales, Global, Sorted, Counts, Tiles, Y,
                  C: tl.constexpr, CB: tl.constexpr, FIRST: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  SMS: tl.constexpr):
    pid = tl.program_id(0)
    es = tl.arange(0, 32)
    ends = tl.load(Tiles + es + 1)
    total = tl.load(Tiles + 32) * (4096 // BN)
    for tile in range(pid, total, SMS):
        mt = tile // (4096 // BN)
        nt = tile % (4096 // BN)
        e = tl.sum((mt >= ends).to(tl.int32), 0)
        estart = tl.load(Tiles + e)
        chunks = tl.arange(0, CB)
        count = tl.sum(tl.load(Counts + e * C + chunks, chunks < C, other=0), 0)
        rows = (mt - estart) * BM + tl.arange(0, BM)
        grouped = mt * BM + tl.arange(0, BM)
        if FIRST:
            slot = tl.load(Sorted + grouped, rows < count, other=0)
            xr = slot // 8
            # Pair each gate output with the same up column in the same CTA.
            n0 = nt * BN + tl.arange(0, BN)
            n = tl.cat(n0, n0 + 4096)
            acc = tl.full((BM, 2 * BN), 0, tl.float32)
        else:
            xr = grouped
            n = nt * BN + tl.arange(0, BN)
            acc = tl.full((BM, BN), 0, tl.float32)
        ks = tl.arange(0, BK)
        for ki in range(4096 // BK):
            k = ki * BK + ks
            a = tl.load(X + xr[:, None] * 4096 + k[None, :], rows[:, None] < count, other=0)
            b = _decode(Codes, Scales, Global, e, n, k, 8192 if FIRST else 4096, 4096)
            acc = tl.dot(a, b, acc)
        acc *= tl.load(Global + e) * 2251799813685248.0
        if FIRST:
            bf = acc.to(tl.bfloat16).to(tl.float32)
            z = tl.reshape(bf, (BM, 2, BN)).permute(0, 2, 1)
            gate, up = tl.split(z)
            out = gate * tl.sigmoid(gate) * up
            nout = nt * BN + tl.arange(0, BN)
            tl.store(Y + grouped[:, None] * 4096 + nout[None, :], out.to(tl.bfloat16), rows[:, None] < count)
        else:
            tl.store(Y + grouped[:, None] * 4096 + n[None, :], acc.to(tl.bfloat16), rows[:, None] < count)


@tr.jit
def _finalize(Y, Reverse, Weights, Norm, Out, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    _pf_prefetch_finalize_rows(Y, Reverse, t)
    h = tl.arange(0, BLOCK)
    gain = tl.load(Norm + h).to(tl.float32)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for s in range(8):
        r = tl.load(Reverse + t * 8 + s)
        if r >= 0:
            w = tl.load(Weights + t * 8 + s)
            y = tl.load(Y + r * 4096 + h).to(tl.float32)
            y = (y * gain).to(tl.bfloat16).to(tl.float32)
            inv = tl.rsqrt(tl.sum(y * y, 0) / 4096 + 1.e-8)
            acc += w * inv * y
    tl.store(Out + t * 4096 + h, acc.to(tl.bfloat16))

def _experts_plain(x, topk_weights, local_ids, state, tile=(64, 64, 64, 8, 3)):
    bank = state['bank']
    m = x.shape[0]
    bm, bn, bk, warps, stages = tile
    r = m * 8
    c = tr.cdiv(r, 1024)
    counts = torch.empty((32, c), device=x.device, dtype=torch.int32)
    prefix = torch.empty_like(counts)
    tiles = torch.empty((65,), device=x.device, dtype=torch.int32)
    capacity = r + 32 * bm
    sorted_ids = torch.empty((capacity,), device=x.device, dtype=torch.int32)
    reverse = torch.empty((r,), device=x.device, dtype=torch.int32)
    intermediate = torch.empty((capacity, 4096), device=x.device, dtype=torch.bfloat16)
    y = torch.empty_like(intermediate)
    out = torch.empty_like(x)
    _route_count[(32, c)](local_ids, counts, r, c, 1024)
    _route_prefix[(1,)](counts, prefix, tiles, c, tr.next_power_of_2(c), bm, num_warps=8)
    _route_scatter[(32, c)](local_ids, prefix, tiles, sorted_ids, reverse, r, c, bm, 1024)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    for first, a, b, sf, gs, dst in (
        (True, x, bank['w13'], bank['w13_sf'], bank['w13_gs'], intermediate),
        (False, intermediate, bank['w2'], bank['w2_sf'], bank['w2_gs'], y),
    ):
        _grouped_gemm[(sms,)](a, b, sf, gs, sorted_ids, counts, tiles, dst,
                             c, tr.next_power_of_2(c), first, bm, bn, bk, sms,
                             num_warps=warps, num_stages=stages)
    _finalize[(m,)](y, reverse, topk_weights, state['post_expert_w'], out, 4096, num_warps=8)
    return out


def _make_bank(weights):
    bank = {k: weights[k].contiguous() for k in ("w13_gs", "w2_gs")}
    # One byte per group of 16, including subnormal and signed E4M3 scales.
    # Move the scale sign into the sign-magnitude codes; zero scales zero the codes.
    for key in ("w13", "w2"):
        sf = weights[key+"_sf"].float()
        bits = (sf.abs() * (2.0 ** 75)).bfloat16().view(torch.int16).to(torch.int32)
        bank[key+"_sf"] = torch.where(sf==0, 0, (bits-0x6000)>>4).to(torch.uint8)
        sign = ((sf<0).to(torch.uint8)*0x88).repeat_interleave(8,dim=-1)
        code = weights[key] ^ sign
        bank[key] = torch.where((sf==0).repeat_interleave(8,dim=-1), 0, code)
    for key in ("w13", "w13_sf"):
        v = bank[key]
        bank[key] = v.view(32, 2, 64, 64, v.shape[-1]).permute(0, 2, 1, 3, 4).contiguous().view_as(v)
    for key in ("w13", "w2"):
        raw = bank[key].view(torch.int32)
        repacked = torch.empty_like(raw)
        _repack_words[(tr.cdiv(raw.numel(),1024),)](raw,repacked,raw.numel(),1024)
        bank[key] = repacked
    for key in ("w13_sf","w2_sf"):
        v=bank[key]
        bank[key]=v.reshape(32,v.shape[1],64,4).permute(2,0,1,3).contiguous()
    # Native m16k16 A fragments, as in the MoE stream's v16_taper.
    # Eight codes per word and one byte per scale; no precision expansion in state.
    for key in ('w13','w2'):
        packed=weights[key];sf=weights[key+'_sf'].float()
        codes=torch.stack((packed&15,packed>>4),dim=-1).flatten(-2)
        bits=(sf.abs()*2.0**75).bfloat16().view(torch.int16).int()
        scales=torch.where(sf==0,0,(bits-0x6000)>>4).to(torch.uint8)
        codes=codes ^ ((sf<0).to(torch.uint8)*8).repeat_interleave(16,-1)
        codes=torch.where((sf==0).repeat_interleave(16,-1),0,codes)
        if key=='w13':
            codes=codes.view(32,2,512,8,4096).permute(0,2,1,3,4).contiguous().reshape(32,8192,4096)
            scales=scales.view(32,2,512,8,256).permute(0,2,1,3,4).contiguous().reshape(32,8192,256)
        n=codes.shape[1];c=codes.reshape(32,n//256,16,2,8,64,4,2,4,2).int()
        # Output axes: expert, row tile, K64, m16 warp, row-in-eight, lane quartet, k16.
        native=torch.zeros((32,n//256,64,16,8,4,4),device=packed.device,dtype=torch.int32)
        positions=(((15,8,7,6),(31,24,23,22)),((19,12,11,10),(3,28,27,26)),((9,2,1,0),(25,18,17,16)),((13,14,5,4),(29,30,21,20)))
        for half in range(2):
            for kh in range(2):
                for v in range(2):
                    z=c[:,:,:,half,:,:, :,kh,:,v].permute(0,1,4,2,3,6,5)
                    bs,be1,be0,bm=positions[half+2*kh][v]
                    native|=((z>>3)<<bs)|(((z>>2)&1)<<be1)|(((z>>1)&1)<<be0)|((z&1)<<bm)
        bank['native_'+key]=native.reshape(32*(n//256),64,2048)
        bank['native_'+key+'_sf']=scales.reshape(32,n//256,16,2,8,64,4).permute(0,1,5,2,4,6,3).contiguous().view(torch.uint16).reshape(32*(n//256),64,512)
    code=bank['native_w13'];scale=bank['native_w13_sf']
    bank['narrow_w13']=code.reshape(32,32,64,2,1024).permute(0,1,3,2,4).contiguous().reshape(2048,64,1024)
    bank['narrow_w13_sf']=scale.reshape(32,32,64,2,256).permute(0,1,3,2,4).contiguous().reshape(2048,64,256)
    code=bank['native_w2'];scale=bank['native_w2_sf']
    bank['narrow_w2']=code.reshape(32,16,64,2,1024).permute(0,1,3,2,4).contiguous().reshape(1024,64,1024)
    bank['narrow_w2_sf']=scale.reshape(32,16,64,2,256).permute(0,1,3,2,4).contiguous().reshape(1024,64,256)
    return bank


@tr.jit
def _gather_grouped(X, Sorted, Counts, Tiles, GX, Norm, C:tl.constexpr, CB:tl.constexpr,
                    BM:tl.constexpr, SMS:tl.constexpr, NORMALIZE:tl.constexpr):
    ends=tl.load(Tiles+tl.arange(0,32)+1)
    total=tl.load(Tiles+32)*BM
    h=tl.arange(0,4096)
    cs=tl.arange(0,CB)
    for r in range(tl.program_id(0),total,SMS):
        e=tl.sum((r//BM>=ends).to(tl.int32),0)
        begin=tl.load(Tiles+e)*BM
        count=tl.load(Tiles+33+e)
        valid=r-begin<count
        slot=tl.load(Sorted+r,valid,other=0)
        x=tl.load(X+(slot//8)*4096+h,valid,other=0)
        if NORMALIZE:
            xf=x.to(tl.float32)
            gain=(1.0+tl.load(Norm+h).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            x=(xf*tl.rsqrt(tl.sum(xf*xf,0)/4096+1.e-5)*gain).to(tl.bfloat16)
        tl.store(GX+r*4096+h,x)


def _experts(x,topk_weights,local_ids,state,tile=None,normalize_input=False,tuning=None):
    tuning = _config(x.shape[0]) if tuning is None else tuning
    if torch.cuda.get_device_capability(x.device)[0]!=9:
        return _experts_plain(state["pre_expert_norm"](x) if normalize_input else x,topk_weights,local_ids,state)
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language import NVMMASharedLayout
    bank=state['bank'];m=x.shape[0]
    if 2048<=m<8192 and tile is None:return _r25_fused_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if 256<=m<2048 and tile is None:return _r25_gluon_fused_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if m<2048 and tile is None:return _narrow_native_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if tile is None:
        tile=(256,64,64,8,4) if m>=2048 else (128,64,128,4,3)
    bm,bn,bk,warps,stages=tile
    assert bn==64 and bk in (64,128)
    route_block=tuning.get("route_block",1024)
    r=m*8;c=tr.cdiv(r,route_block);cb=tr.next_power_of_2(c)
    counts=torch.empty((32,c),device=x.device,dtype=torch.int32)
    prefix=torch.empty_like(counts);tiles=torch.empty((65,),device=x.device,dtype=torch.int32)
    cap=tr.cdiv(r+32*bm,bm)*bm
    sorted_ids=torch.empty((cap,),device=x.device,dtype=torch.int32)
    reverse=torch.empty((r,),device=x.device,dtype=torch.int32)
    gx=torch.empty((cap,4096),device=x.device,dtype=torch.bfloat16)
    intermediate=torch.empty_like(gx);y=torch.empty_like(gx);out=torch.empty_like(x)
    _route_count[(32,c)](local_ids,counts,r,c,route_block,num_warps=tuning.get("route_warps",4))
    sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("expert_ctas",2 if bm==64 else 1)
    gather_sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("gather_ctas",8)
    if tuning.get("scatter_fusion",m < 8192):
        _pa_scatter_gather[(m+512,)](local_ids,counts,tiles,sorted_ids,reverse,x,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),r,c,cb,bm,route_block,normalize_input,num_warps=tuning.get("scatter_warps",4))
    else:
        _route_prefix[(1,)](counts,prefix,tiles,c,cb,bm,num_warps=tuning.get("prefix_warps",8))
        _route_scatter[(32,c)](local_ids,prefix,tiles,sorted_ids,reverse,r,c,bm,route_block,num_warps=tuning.get("route_warps",4))
        _gather_grouped[(gather_sms,)](x,sorted_ids,counts,tiles,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),c,cb,bm,gather_sms,normalize_input,num_warps=tuning.get("gather_warps",4))
    partial=torch.empty((cap,32),device=x.device,dtype=torch.float32) if m>=8192 else None
    for first,a,key,dst in ((True,gx,'w13',intermediate),(False,intermediate,'w2',y)):
        nw=8192 if first else 4096;phase_bn=bn if first or bm<=128 else 2*bn;nn=2*bn if first else phase_bn
        ad=TensorDescriptor(a,[cap,4096],[4096,1],[bm,bk],NVMMASharedLayout(128,16))
        raw_bk=2*bk if m>=2048 else bk
        cd=TensorDescriptor(bank[key],[32*nw,512],[512,1],[nn,raw_bk//8],NVMMASharedLayout(raw_bk//2,32))
        sd=TensorDescriptor(bank[key+'_sf'],[64,32*nw*4],[32*nw*4,1],[raw_bk//64,nn*4],NVMMASharedLayout(0,8))
        if bm==256 and m<8192:
            _wide_grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,tuning.get("producer_regs",160),num_warps=warps,num_stages=stages)
        elif bm==256:
            if first:
                _deep_grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,tuning.get("producer_regs",160),num_warps=warps,num_stages=stages)
            else:
                _r21_split_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,state['post_expert_w'],partial,c,cb,first,bm,phase_bn,bk,sms,num_warps=4,num_stages=stages)
        else:
            _grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,num_warps=warps,num_stages=stages)
    if m>=8192:_finalize_partial[(m,)](y,reverse,topk_weights,partial,out,4096,num_warps=4)
    else:
        _finalize[(m,)](y,reverse,topk_weights,state['post_expert_w'],out,4096,num_warps=tuning.get("final_warps",4))
    return out


@tr.jit
def _repack_words(P,Q,WORDS:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    p=tl.load(P+i,i<WORDS,other=0).to(tl.uint32)
    q=tl.full((BLOCK,),0,tl.uint32)
    z=p>>0
    q|=((z&8)<<12)|((z&4)<<6)|((z&2)<<6)|((z&1)<<6)
    z=p>>4
    q|=((z&8)<<28)|((z&4)<<22)|((z&2)<<22)|((z&1)<<22)
    z=p>>8
    q|=((z&8)<<16)|((z&4)<<10)|((z&2)<<10)|((z&1)<<10)
    z=p>>12
    q|=((z&8)<<0)|((z&4)<<26)|((z&2)<<26)|((z&1)<<26)
    z=p>>16
    q|=((z&8)<<6)|((z&4)<<0)|((z&2)<<0)|((z&1)<<0)
    z=p>>20
    q|=((z&8)<<22)|((z&4)<<16)|((z&2)<<16)|((z&1)<<16)
    z=p>>24
    q|=((z&8)<<10)|((z&4)<<12)|((z&2)<<4)|((z&1)<<4)
    z=p>>28
    q|=((z&8)<<26)|((z&4)<<28)|((z&2)<<20)|((z&1)<<20)
    tl.store(Q+i,q,i<WORDS)


from triton.experimental import gluon as gu
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import tma as gtma, mbarrier as gbar
from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma as gmma, warpgroup_mma_wait as gmma_wait, fence_async_shared as gfence


@gu.jit
def _gmul(a,s):
    return gl.inline_asm_elementwise("{.reg .b32 z; mov.b32 z,0; fma.rn.bf16x2 $0,$1,$2,z;}",constraints="=r,r,r",args=[a,s],dtype=gl.uint32,is_pure=True,pack=1)


@gu.jit
def _gdecode(w,sf,NN:gl.constexpr,BK:gl.constexpr):
    sf=(sf.to(gl.uint16)<<4)|0x6000
    w=w.to(gl.uint32)
    a0=w&0x81c081c0;a1=((w>>4)|(w<<28))&0x81c081c0;a2=(w<<6)&0x81c081c0
    a3=((w>>6)&0x01000100)|((w<<2)&0x80c080c0)
    ss=gl.join(sf,sf).reshape((NN,BK//8))
    ss=gl.convert_layout(ss,w.type.layout).to(gl.uint32)&65535
    ss=ss|(ss<<16)
    r0=_gmul(a0,ss);r1=_gmul(a1,ss);r2=_gmul(a2,ss);r3=_gmul(a3,ss)
    pairs=gl.join(gl.join(r0,r2),gl.join(r1,r3)).reshape((NN,BK//2))
    lo,hi=gl.inline_asm_elementwise('mov.b32 {$0,$1},$2;',constraints='=h,=h,r',args=[pairs],dtype=(gl.bfloat16,gl.bfloat16),is_pure=True,pack=1)
    return gl.join(lo,hi).reshape((NN,BK))


@gu.jit
def _gprefetch(AD,CD,SD,AS,RC,RS,Empty,RawReady,step,ki,mt,nt,e,
               NW:gl.constexpr,NN:gl.constexpr,BM:gl.constexpr,BK:gl.constexpr,ST:gl.constexpr):
    stage=step%ST;phase=(step//ST)%2
    gbar.wait(Empty.index(stage),phase)
    gbar.expect(RawReady.index(stage),BM*BK*2+NN*BK//2+NN*BK//16)
    gtma.async_load(AD,[mt*BM,ki*BK],RawReady.index(stage),AS.index(stage))
    gtma.async_load(CD,[e*NW+nt*NN,ki*(BK//8)],RawReady.index(stage),RC.index(stage))
    gtma.async_load(SD,[ki*(BK//64),(e*NW+nt*NN)*4],RawReady.index(stage),RS.index(stage))

@gu.jit
def _gproducer(AD,CD,SD,Tiles,AS,BS,RawC,RawS,Ready,Empty,RawReady,
                FIRST:gl.constexpr,BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    NW:gl.constexpr=8192 if FIRST else 4096
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[4],[0]))
    ends=gl.load(Tiles+es+1)
    total=gl.load(Tiles+32)*(4096//BN)
    ST:gl.constexpr=3 if BM==128 else 2
    it=0
    for tile in range(gl.program_id(0),total,SMS):
        mt=tile//(4096//BN);nt=tile%(4096//BN)
        e=gl.sum((mt>=ends).to(gl.int32),0)
        for pre in gl.static_range(ST-1):
            _gprefetch(AD,CD,SD,AS,RawC,RawS,Empty,RawReady,it+pre,pre,mt,nt,e,NW,NN,BM,BK,ST)
        for ki in range(4096//BK):
            step=it+ki;stage=step%ST;phase=(step//ST)%2
            gbar.wait(RawReady.index(stage),phase)
            w=RawC.index(stage).load(gl.BlockedLayout([1,16 if FIRST else 8],[32,1],[4,1] if FIRST else [2,2],[1,0]))
            sf=RawS.index(stage).load(gl.BlockedLayout([1,4],[1,32],[1,4] if FIRST else [2,2],[1,0])).reshape((BK//64,NN,4)).permute((1,0,2)).reshape((NN,BK//16))
            b=_gdecode(w,sf,NN,BK)
            BS.index(stage).store(b)
            gl.barrier();gfence()
            gbar.arrive(Ready.index(stage))
            if ki+ST-1<4096//BK:
                _gprefetch(AD,CD,SD,AS,RawC,RawS,Empty,RawReady,step+ST-1,ki+ST-1,mt,nt,e,NW,NN,BM,BK,ST)
        it+=4096//BK


@gu.jit
def _gconsume_rows(Global,Y,AS,BS,Ready,Empty,e,count,estart,mt,nt,it,
                   FIRST:gl.constexpr,BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,ROWS:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    CW:gl.constexpr=4
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[CW,1],instr_shape=[16,ROWS,16])
    ST:gl.constexpr=3
    acc=gl.full((NN,ROWS),0,gl.float32,ACC)
    for ki in range(4096//BK):
        stage=it%ST;phase=(it//ST)%2
        gbar.wait(Ready.index(stage),phase)
        row_or_mma_handle=gmma(BS.index(stage),AS.index(stage).slice(0,ROWS).permute((1,0)),acc,is_async=True)
        acc=gmma_wait(0,deps=[row_or_mma_handle])
        if CW>4:
            gl.barrier()
        gbar.arrive(Empty.index(stage))
        it+=1
    acc=acc.permute((1,0))*(gl.load(Global+e)*2251799813685248.0)
    if FIRST:
        z=acc.to(gl.bfloat16).to(gl.float32).reshape((ROWS,2,BN)).permute((0,2,1))
        gate,up=gl.split(z)
        out=(gate/(1.0+gl.exp2(-gate*1.4426950408889634))*up).to(gl.bfloat16)
    else:
        out=acc.to(gl.bfloat16)
    OL:gl.constexpr=out.type.layout
    r=gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL))
    n=gl.arange(0,BN,layout=gl.SliceLayout(0,OL))
    rows=(mt-estart)*BM+r
    gl.store(Y+(mt*BM+r[:,None])*4096+(nt*BN+n[None,:]),out,rows[:,None]<count)
    return it

@gu.jit
def _gconsumer(Global,Counts,Tiles,Y,AS,BS,Ready,Empty,
                C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    CW:gl.constexpr=4 if BM==128 else 8
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[CW],[0]))
    ends=gl.load(Tiles+es+1)
    total=gl.load(Tiles+32)*(4096//BN)
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[CW,1],instr_shape=[16,NN,16])
    EP:gl.constexpr=gl.BlockedLayout([1,4],[4,8],[CW//2,2],[1,0])
    ST:gl.constexpr=3 if BM==128 else 2
    it=0
    for tile in range(gl.program_id(0),total,SMS):
        mt=tile//(4096//BN);nt=tile%(4096//BN)
        e=gl.sum((mt>=ends).to(gl.int32),0)
        estart=gl.load(Tiles+e)
        cs=gl.arange(0,CB,layout=gl.BlockedLayout([1],[32],[CW],[0]))
        count=gl.load(Tiles+33+e)
        if count-(mt-estart)*BM<=16:
            it=_gconsume_rows(Global,Y,AS,BS,Ready,Empty,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,16)
        elif count-(mt-estart)*BM<=32:
            it=_gconsume_rows(Global,Y,AS,BS,Ready,Empty,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,32)
        elif count-(mt-estart)*BM<=64:
            it=_gconsume_rows(Global,Y,AS,BS,Ready,Empty,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,64)
        else:
            it=_gconsume_rows(Global,Y,AS,BS,Ready,Empty,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,128)


@gu.jit
def _grouped_gws(ADesc,CDesc,SDesc,Global,Counts,Tiles,Y,
                 C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                 BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    gl.static_assert((BM==128 or BM==256) and BN==(64 if FIRST or BM==128 else 128) and BK==128)
    ST:gl.constexpr=3 if BM==128 else 2
    NN:gl.constexpr=2*BN if FIRST else BN
    AS=gl.allocate_shared_memory(gl.bfloat16,[ST,BM,BK],gl.NVMMASharedLayout(128,16))
    BS=gl.allocate_shared_memory(gl.bfloat16,[ST,NN,BK],gl.NVMMASharedLayout(128,16))
    RC=gl.allocate_shared_memory(gl.int32,[ST,NN,BK//8],gl.NVMMASharedLayout(64,32))
    RS=gl.allocate_shared_memory(gl.uint8,[ST,BK//64,NN*4],gl.NVMMASharedLayout(0,8))
    Ready=gbar.allocate_mbarrier(batch=ST)
    Empty=gbar.allocate_mbarrier(batch=ST)
    RawReady=gbar.allocate_mbarrier(batch=ST)
    for s in gl.static_range(ST):
        gbar.init(Ready.index(s),count=1)
        gbar.init(Empty.index(s),count=1)
        gbar.arrive(Empty.index(s))
        gbar.init(RawReady.index(s),count=1)
    gl.barrier()
    gl.warp_specialize([
      (_gconsumer,(Global,Counts,Tiles,Y,AS,BS,Ready,Empty,C,CB,FIRST,BM,BN,BK,SMS)),
      (_gproducer,(ADesc,CDesc,SDesc,Tiles,AS,BS,RC,RS,Ready,Empty,RawReady,FIRST,BM,BN,BK,SMS)),
    ],[4],[160])
    for s in gl.static_range(ST):
        gbar.invalidate(Ready.index(s));gbar.invalidate(Empty.index(s))
        gbar.invalidate(RawReady.index(s))


@gu.jit
def _pair_graw(CD,SD,RC,RS,RawReady,ki,nt,e,NW:gl.constexpr,NN:gl.constexpr,BK:gl.constexpr):
    gbar.expect(RawReady,NN*BK+NN*BK//8)
    gtma.async_load(CD,[e*NW+nt*NN,ki*(BK//8)],RawReady,RC)
    gtma.async_load(SD,[ki*(BK//64),(e*NW+nt*NN)*4],RawReady,RS)

@gu.jit
def _pair_gproducer(AD,CD,SD,Tiles,AS,BS,RawC,RawS,Ready,Empty,RawReady,AReady,
                FIRST:gl.constexpr,BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    NW:gl.constexpr=8192 if FIRST else 4096
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[4],[0]))
    ends=gl.load(Tiles+es+1)
    total=gl.load(Tiles+32)*(4096//BN)
    ST:gl.constexpr=4
    it=0
    for tile in range(gl.program_id(0),total,SMS):
        mt=tile//(4096//BN);nt=tile%(4096//BN)
        e=gl.sum((mt>=ends).to(gl.int32),0)
        _pair_graw(CD,SD,RawC,RawS,RawReady,0,nt,e,NW,NN,BK)
        for ki in range(0,4096//BK,2):
            gbar.wait(RawReady,(it//2)%2)
            w=RawC.load(gl.BlockedLayout([1,16],[32,1],[4,1],[1,0]))
            sf=RawS.load(gl.BlockedLayout([1,4],[1,32],[1,4],[1,0])).reshape((2,NN,4)).permute((1,0,2))
            w0,w1=gl.split(w.reshape((NN,2,8)).permute((0,2,1)))
            sf0,sf1=gl.split(sf.permute((0,2,1)))
            # Both halves are in registers before the next raw TMA may overwrite them.
            gl.barrier()
            if ki+2<4096//BK:
                _pair_graw(CD,SD,RawC,RawS,RawReady,ki+2,nt,e,NW,NN,BK)
            for part in gl.static_range(2):
                stage=it%ST;phase=(it//ST)%2
                gbar.wait(Empty.index(stage),phase)
                gbar.expect(AReady.index(stage),BM*BK*2)
                gtma.async_load(AD,[mt*BM,(ki+part)*BK],AReady.index(stage),AS.index(stage))
                b=_gdecode(w0 if part==0 else w1,sf0 if part==0 else sf1,NN,BK)
                BS.index(stage).store(b)
                gl.barrier();gfence()
                gbar.arrive(Ready.index(stage))
                it+=1


@gu.jit
def _deep_gconsumer(Global,Counts,Tiles,Y,AS,BS,Ready,Empty,AReady,
                C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    CW:gl.constexpr=4 if BM<=128 else 8
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[CW],[0]))
    ends=gl.load(Tiles+es+1)
    total=gl.load(Tiles+32)*(4096//BN)
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[CW,1],instr_shape=[16,NN,16])
    EP:gl.constexpr=gl.BlockedLayout([1,4],[4,8],[CW//2,2],[1,0])
    ST:gl.constexpr=4
    it=0
    for tile in range(gl.program_id(0),total,SMS):
        mt=tile//(4096//BN);nt=tile%(4096//BN)
        e=gl.sum((mt>=ends).to(gl.int32),0)
        estart=gl.load(Tiles+e)
        cs=gl.arange(0,CB,layout=gl.BlockedLayout([1],[32],[CW],[0]))
        count=gl.load(Tiles+33+e)
        acc=gl.full((BM,NN),0,gl.float32,ACC)
        for ki in range(4096//BK):
            stage=it%ST;phase=(it//ST)%2
            gbar.wait(Ready.index(stage),phase)
            gbar.wait(AReady.index(stage),phase)
            row_or_mma_handle=gmma(AS.index(stage),BS.index(stage).permute((1,0)),acc,is_async=True)
            acc=gmma_wait(1,deps=[row_or_mma_handle])
            if ki>0:
                if CW>4:
                    gl.barrier()
                gbar.arrive(Empty.index((it-1)%ST))
            it+=1
        acc=gmma_wait(0,deps=[acc])
        if CW>4:
            gl.barrier()
        gbar.arrive(Empty.index((it-1)%ST))
        acc=acc*(gl.load(Global+e)*2251799813685248.0)
        if FIRST:
            z=acc.to(gl.bfloat16).to(gl.float32).reshape((BM,2,BN)).permute((0,2,1))
            gate,up=gl.split(z)
            out=(gl.fdiv(gate,1.0+gl.exp2(-gate*1.4426950408889634))*up).to(gl.bfloat16)
        else:
            out=acc.to(gl.bfloat16)
        OL:gl.constexpr=out.type.layout
        r=gl.arange(0,BM,layout=gl.SliceLayout(1,OL))
        n=gl.arange(0,BN,layout=gl.SliceLayout(0,OL))
        rows=(mt-estart)*BM+r
        SB:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[CW,1],[1,0])
        outc=gl.convert_layout(out,SB)
        rc=gl.arange(0,BM,layout=gl.SliceLayout(1,SB))
        nc=gl.arange(0,BN,layout=gl.SliceLayout(0,SB))
        gl.store(Y+(mt*BM+rc[:,None])*4096+(nt*BN+nc[None,:]),outc,((mt-estart)*BM+rc)[:,None]<count)


@gu.jit
def _deep_grouped_gws(ADesc,CDesc,SDesc,Global,Counts,Tiles,Y,
                 C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                 BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr, PRODUCER_REGS:gl.constexpr):
    gl.static_assert((BM==64 or BM==128 or BM==256) and BN==(64 if FIRST or BM<=128 else 128) and BK==64)
    ST:gl.constexpr=4
    NN:gl.constexpr=2*BN if FIRST else BN
    AS=gl.allocate_shared_memory(gl.bfloat16,[ST,BM,BK],gl.NVMMASharedLayout(128,16))
    BS=gl.allocate_shared_memory(gl.bfloat16,[ST,NN,BK],gl.NVMMASharedLayout(128,16))
    RC=gl.allocate_shared_memory(gl.int32,[NN,BK//4],gl.NVMMASharedLayout(64,32))
    RS=gl.allocate_shared_memory(gl.uint8,[2*BK//64,NN*4],gl.NVMMASharedLayout(0,8))
    Ready=gbar.allocate_mbarrier(batch=ST)
    Empty=gbar.allocate_mbarrier(batch=ST)
    RawReady=gbar.allocate_mbarrier()
    AReady=gbar.allocate_mbarrier(batch=ST)
    gbar.init(RawReady,count=1)
    for s in gl.static_range(ST):
        gbar.init(Ready.index(s),count=1)
        gbar.init(Empty.index(s),count=1)
        gbar.arrive(Empty.index(s))
        gbar.init(AReady.index(s),count=1)
    gl.barrier()
    gl.warp_specialize([
      (_deep_gconsumer,(Global,Counts,Tiles,Y,AS,BS,Ready,Empty,AReady,C,CB,FIRST,BM,BN,BK,SMS)),
      (_pair_gproducer,(ADesc,CDesc,SDesc,Tiles,AS,BS,RC,RS,Ready,Empty,RawReady,AReady,FIRST,BM,BN,BK,SMS)),
    ],[4],[PRODUCER_REGS])
    for s in gl.static_range(ST):
        gbar.invalidate(Ready.index(s));gbar.invalidate(Empty.index(s))
        gbar.invalidate(AReady.index(s))
    gbar.invalidate(RawReady)


@gu.jit
def _wide_rows(Global,Y,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,
            FIRST:gl.constexpr,
            BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,ROWS:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    CW:gl.constexpr=4 if BM<=128 else 8
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,2],instr_shape=[16,128 if ROWS>128 else ROWS,16])
    EP:gl.constexpr=gl.BlockedLayout([1,4],[4,8],[CW//2,2],[1,0])
    ST:gl.constexpr=4
    acc=gl.full((NN,ROWS),0,gl.float32,ACC)
    for ki in range(4096//BK):
        stage=it%ST;phase=(it//ST)%2
        gbar.wait(Ready.index(stage),phase)
        gbar.wait(AReady.index(stage),phase)
        row_or_mma_handle=gmma(BS.index(stage),AS.index(stage).slice(0,ROWS).permute((1,0)),acc,is_async=True)
        acc=gmma_wait(1,deps=[row_or_mma_handle])
        if ki>0:
            if CW>4:
                gl.barrier()
            gbar.arrive(Empty.index((it-1)%ST))
        it+=1
    acc=gmma_wait(0,deps=[acc])
    if CW>4:
        gl.barrier()
    gbar.arrive(Empty.index((it-1)%ST))
    acc=acc.permute((1,0))*(gl.load(Global+e)*2251799813685248.0)
    if FIRST:
        z=acc.to(gl.bfloat16).to(gl.float32).reshape((ROWS,2,BN)).permute((0,2,1))
        gate,up=gl.split(z)
        out=(gate/(1.0+gl.exp2(-gate*1.4426950408889634))*up).to(gl.bfloat16)
    else:
        out=acc.to(gl.bfloat16)
    OL:gl.constexpr=out.type.layout
    r=gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL))
    n=gl.arange(0,BN,layout=gl.SliceLayout(0,OL))
    rows=(mt-estart)*BM+r
    gl.store(Y+(mt*BM+r[:,None])*4096+(nt*BN+n[None,:]),out,rows[:,None]<count)


    return it

@gu.jit
def _wide_consumer(Global,Counts,Tiles,Y,AS,BS,Ready,Empty,AReady,
                C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[8],[0]))
    ends=gl.load(Tiles+es+1)
    total=gl.load(Tiles+32)*(4096//BN)
    it=0
    for tile in range(gl.program_id(0),total,SMS):
        mt=tile//(4096//BN);nt=tile%(4096//BN)
        e=gl.sum((mt>=ends).to(gl.int32),0)
        estart=gl.load(Tiles+e);count=gl.load(Tiles+33+e)
        remain=count-(mt-estart)*BM
        if remain<=16:
            it=_wide_rows(Global,Y,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,16)
        elif remain<=32:
            it=_wide_rows(Global,Y,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,32)
        elif remain<=64:
            it=_wide_rows(Global,Y,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,64)
        elif remain<=128:
            it=_wide_rows(Global,Y,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,128)
        else:
            it=_wide_rows(Global,Y,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,256)

@gu.jit
def _wide_grouped_gws(ADesc,CDesc,SDesc,Global,Counts,Tiles,Y,
                 C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                 BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr, PRODUCER_REGS:gl.constexpr):
    gl.static_assert((BM==64 or BM==128 or BM==256) and BN==(64 if FIRST or BM<=128 else 128) and BK==64)
    ST:gl.constexpr=4
    NN:gl.constexpr=2*BN if FIRST else BN
    AS=gl.allocate_shared_memory(gl.bfloat16,[ST,BM,BK],gl.NVMMASharedLayout(128,16))
    BS=gl.allocate_shared_memory(gl.bfloat16,[ST,NN,BK],gl.NVMMASharedLayout(128,16))
    RC=gl.allocate_shared_memory(gl.int32,[NN,BK//4],gl.NVMMASharedLayout(64,32))
    RS=gl.allocate_shared_memory(gl.uint8,[2*BK//64,NN*4],gl.NVMMASharedLayout(0,8))
    Ready=gbar.allocate_mbarrier(batch=ST)
    Empty=gbar.allocate_mbarrier(batch=ST)
    RawReady=gbar.allocate_mbarrier()
    AReady=gbar.allocate_mbarrier(batch=ST)
    gbar.init(RawReady,count=1)
    for s in gl.static_range(ST):
        gbar.init(Ready.index(s),count=1)
        gbar.init(Empty.index(s),count=1)
        gbar.arrive(Empty.index(s))
        gbar.init(AReady.index(s),count=1)
    gl.barrier()
    gl.warp_specialize([
      (_wide_consumer,(Global,Counts,Tiles,Y,AS,BS,Ready,Empty,AReady,C,CB,FIRST,BM,BN,BK,SMS)),
      (_pair_gproducer,(ADesc,CDesc,SDesc,Tiles,AS,BS,RC,RS,Ready,Empty,RawReady,AReady,FIRST,BM,BN,BK,SMS)),
    ],[4],[PRODUCER_REGS])
    for s in gl.static_range(ST):
        gbar.invalidate(Ready.index(s));gbar.invalidate(Empty.index(s))
        gbar.invalidate(AReady.index(s))
    gbar.invalidate(RawReady)


@gu.jit
def _native_decode(w,sf,W:gl.constexpr):
    # Exact dequant8 sequence from muse_moe_w4a16 v55/v59/v61 and moe_wide v20.
    # The same two group16 scale bytes and lossless bit-permuted NVFP4 word.
    r0,r1,r2,r3=gl.inline_asm_elementwise(r"""{
      .reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;
      prmt.b32 s,$5,0,0x4140;
      mad.lo.u32 s,s,16,0x60006000;
      prmt.b32 sl,s,s,0x1010;
      prmt.b32 sh,s,s,0x3232;
      and.b32 a0,$4,0x81c081c0;
      shf.r.wrap.b32 a1,$4,$4,4;
      and.b32 a1,a1,0x81c081c0;
      shl.b32 a2,$4,6;
      and.b32 a2,a2,0x81c081c0;
      shr.u32 t0,$4,6;
      shl.b32 t1,$4,2;
      and.b32 t0,t0,0x01000100;
      lop3.b32 a3,t1,0x80c080c0,t0,0xea;
      mul.rn.bf16x2 $0,a0,sl;
      mul.rn.bf16x2 $1,a1,sh;
      mul.rn.bf16x2 $2,a2,sl;
      mul.rn.bf16x2 $3,a3,sh;
    }""",constraints="=r,=r,=r,=r,r,r",args=[w.to(gl.uint32),sf.to(gl.uint32)],
    dtype=(gl.uint32,gl.uint32,gl.uint32,gl.uint32),is_pure=True,pack=1)
    z=gl.join(gl.join(r0,r2),gl.join(r1,r3)).reshape((W*2,4,4))
    lo,hi=gl.inline_asm_elementwise('mov.b32 {$0,$1},$2;',constraints='=h,=h,r',args=[z],dtype=(gl.bfloat16,gl.bfloat16),is_pure=True,pack=1)
    return gl.join(lo,hi).reshape((W//16,8,4,4,2,2,2)).permute((0,5,1,3,4,2,6)).reshape((W,64))


@tr.jit
def _gather_cache(K,V,Table,Lengths,DK,DV,S:tl.constexpr,P:tl.constexpr,NP:tl.constexpr,BLOCK:tl.constexpr):
 b=tl.program_id(0);i=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
 row_or_mma_handle=i//128;ch=i%128
 page=tl.load(Table+b*NP+row_or_mma_handle//P,row_or_mma_handle<S,other=-1)
 length=tl.load(Lengths+b)
 src=(page*P+row_or_mma_handle%P)*128+ch
 mask=(row_or_mma_handle<S)&(row_or_mma_handle<length)&(page>=0)
 k=tl.load(K+src,mask,other=0);v=tl.load(V+src,mask,other=0)
 tl.store(DK+b*S*128+i,k,row_or_mma_handle<S);tl.store(DV+b*S*128+i,v,row_or_mma_handle<S)


@tr.jit
def _qk_cache_kernel(X, Q, K, V, Pos, CS, Loc, KS, VS,
                     M: tl.constexpr, STRIDE: tl.constexpr, ROPE: tl.constexpr,
                     SCALED: tl.constexpr, ROWS: tl.constexpr):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 64)
    row_or_mma_handle = r // 20
    head = r % 20
    valid = row_or_mma_handle < M
    raw = tl.load(X + row_or_mma_handle[:, None] * STRIDE + head[:, None] * 64 + col[None, :],
                  valid[:, None], other=0)
    x = raw.to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / 64 + 1.e-5)
    x = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        xp = tl.gather(x, tl.broadcast_to((col ^ 1)[None, :], (ROWS, 64)), 1)
        pos = tl.load(Pos + row_or_mma_handle, valid, other=0).to(tl.int64)
        cos = tl.load(CS + pos[:, None] * 64 + col[None, :] // 2, valid[:, None], other=1)
        sin = tl.load(CS + pos[:, None] * 64 + 32 + col[None, :] // 2, valid[:, None], other=0)
        x = tl.where((col[None, :] % 2) == 0, x * cos - xp * sin, x * cos + xp * sin)
        x = x.to(tl.bfloat16).to(tl.float32)
    qmask = valid & (head < 16)
    tl.store(Q + (row_or_mma_handle[:, None] * 16 + head[:, None]) * 64 + col[None, :], x, qmask[:, None])
    loc = tl.load(Loc + row_or_mma_handle, valid, other=-1)
    kval = x
    vval = raw.to(tl.float32)
    if SCALED:
        kval = (kval / tl.load(KS)).to(tl.bfloat16).to(tl.float32)
        vval = (vval / tl.load(VS)).to(tl.bfloat16).to(tl.float32)
    tl.store(K + loc[:, None] * 128 + (head[:, None] - 16) * 64 + col[None, :],
             kval, (valid & (loc >= 0) & (head >= 16) & (head < 18))[:, None])
    tl.store(V + loc[:, None] * 128 + (head[:, None] - 18) * 64 + col[None, :],
             vval, (valid & (loc >= 0) & (head >= 18))[:, None])

def _qk_cache(qkv, data, state, rows=32, warps=4):
    m = qkv.shape[0]
    q = torch.empty((m, 16, 64), device=qkv.device, dtype=FP8)
    _qk_cache_kernel[(tr.cdiv(m * 20, rows),)](qkv, q, data['k_cache'], data['v_cache'],
        data['positions'], state['cos_sin'], data['cache_loc'], data['k_scale'], data['v_scale'],
        m, qkv.stride(0), bool(data['config']['rope_theta']), data['config']['kv_scale'] != 1.,
        rows, num_warps=warps, enable_fp_fusion=False)
    return q

from triton.experimental.gluon.language import BlockedLayout, SliceLayout

@gu.jit
def _qk_cache_vec_kernel(X, Q, K, V, Pos, CS, Loc, KS, VS,
                     M: gl.constexpr, STRIDE: gl.constexpr, ROPE: gl.constexpr,
                     SCALED: gl.constexpr, ROWS: gl.constexpr):
    layout: gl.constexpr = BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = gl.program_id(0) * ROWS + gl.arange(0, ROWS, layout=SliceLayout(1, layout))
    col = gl.arange(0, 64, layout=SliceLayout(0, layout))
    row_or_mma_handle = r // 20
    head = r % 20
    valid = row_or_mma_handle < M
    raw = gl.load(X + row_or_mma_handle[:, None] * STRIDE + head[:, None] * 64 + col[None, :],
                  valid[:, None], other=0)
    x = raw.to(gl.float32)
    inv = gl.rsqrt(gl.sum(x * x, 1) / 64 + 1.e-5)
    x = (x * inv[:, None]).to(gl.bfloat16).to(gl.float32)
    if ROPE:
        xp = gl.gather(x, (col ^ 1)[None, :] + r[:, None] * 0, 1)
        pos = gl.load(Pos + row_or_mma_handle, valid, other=0).to(gl.int64)
        cos = gl.load(CS + pos[:, None] * 64 + col[None, :] // 2, valid[:, None], other=1)
        sin = gl.load(CS + pos[:, None] * 64 + 32 + col[None, :] // 2, valid[:, None], other=0)
        x = gl.where((col[None, :] % 2) == 0, x * cos - xp * sin, x * cos + xp * sin)
        x = x.to(gl.bfloat16).to(gl.float32)
    qmask = valid & (head < 16)
    gl.store(Q + (row_or_mma_handle[:, None] * 16 + head[:, None]) * 64 + col[None, :], x, qmask[:, None])
    loc = gl.load(Loc + row_or_mma_handle, valid, other=-1)
    kval = x
    vval = raw.to(gl.float32)
    if SCALED:
        kval = (kval / gl.load(KS)).to(gl.bfloat16).to(gl.float32)
        vval = (vval / gl.load(VS)).to(gl.bfloat16).to(gl.float32)
    gl.store(K + loc[:, None] * 128 + (head[:, None] - 16) * 64 + col[None, :],
             kval, (valid & (loc >= 0) & (head >= 16) & (head < 18))[:, None])
    gl.store(V + loc[:, None] * 128 + (head[:, None] - 18) * 64 + col[None, :],
             vval, (valid & (loc >= 0) & (head >= 18))[:, None])

def _qk_cache_vec(qkv, data, state, rows=32, warps=4):
    m = qkv.shape[0]
    q = torch.empty((m, 16, 64), device=qkv.device, dtype=FP8)
    _qk_cache_vec_kernel[(tr.cdiv(m * 20, rows),)](qkv, q, data['k_cache'], data['v_cache'],
        data['positions'], state['cos_sin'], data['cache_loc'], data['k_scale'], data['v_scale'],
        m, qkv.stride(0), bool(data['config']['rope_theta']), data['config']['kv_scale'] != 1.,
        rows, num_warps=warps, enable_fp_fusion=False)
    return q

@tr.jit
def _routing_pair_kernel(HI, LO, Bias, Start, P, Ids, Local,
                         M:tl.constexpr, ROWS:tl.constexpr, STRIDE:tl.constexpr):
    r=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    e=tl.arange(0,256)
    hi=tl.load(HI+r[:,None]*STRIDE+e[None,:],(r<M)[:,None],other=0)
    lo=tl.load(LO+r[:,None]*STRIDE+e[None,:],(r<M)[:,None],other=0)
    score=tl.sigmoid((hi+lo)*0.1767766952966369)
    key=score+tl.load(Bias+e)[None,:]
    slot=tl.arange(0,8)
    weights=tl.full((ROWS,8),0.,tl.float32)
    ids=tl.full((ROWS,8),0,tl.int32)
    for i in tl.static_range(8):
        index=tl.argmax(key,1,tie_break_left=True)
        selected=e[None,:]==index[:,None]
        value=tl.sum(tl.where(selected,score,0.),1)
        weights=tl.where(slot[None,:]==i,value[:,None],weights)
        ids=tl.where(slot[None,:]==i,index[:,None],ids)
        key=tl.where(selected,-float('inf'),key)
    weights=weights/(tl.sum(weights,1)+1.e-15)[:,None]
    start=tl.load(Start)
    tl.store(P+r[:,None]*8+slot[None,:],weights,(r<M)[:,None])
    tl.store(Ids+r[:,None]*8+slot[None,:],ids,(r<M)[:,None])
    tl.store(Local+r[:,None]*8+slot[None,:],(ids-start)&255,(r<M)[:,None])

def _routing_pair(hi,lo,bias,start,rows=4):
    m=hi.shape[0]
    p=torch.empty((m,8),device=hi.device,dtype=torch.float32)
    ids=torch.empty((m,8),device=hi.device,dtype=torch.int32)
    local=torch.empty_like(ids)
    _routing_pair_kernel[(tr.cdiv(m,rows),)](hi,lo,bias,start,p,ids,local,m,rows,hi.stride(0),num_warps=4,
                                           enable_fp_fusion=False)
    return p,ids,local


from functools import lru_cache

@lru_cache(None)
def _boundary_module(threads, prefetch, pdl):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    args=make_cpp_args(8192, threads, pdl, prefetch, 1)
    return load_jit("prefill_r16_norm_residual", *args,
        cuda_files=["muse_spark_v12/norm_residual.cuh"],
        cuda_wrappers=[(name, f"MuseSparkNormResidual<{args}, {str(scale).lower()}, {str(router).lower()}>::run")
            for name,scale,router in [("run_std",False,False),("run_std_router",False,True),("run_scale",True,False),("run_scale_router",True,True)]])

@lru_cache(None)
def _gate_module(pdl):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    args=make_cpp_args(torch.bfloat16,64,pdl)
    return load_jit("prefill_r16_norm_gate", *args, cuda_files=["muse_spark_v12/norm_gate.cuh"],
        cuda_wrappers=[("rms_norm_gate",f"NormGateKernel<{args}>::run")])

def _norm_gate_tuned(x,gate,state,tune):
    if "gate_config" not in tune and "gate_pdl" not in tune:return state["o_norm_gate"](x,gate)
    out=torch.empty_like(x)
    _gate_module(tune.get("gate_pdl",True)).rms_norm_gate(x.reshape(-1,64),gate.unsqueeze(1),None,out.reshape(-1,64),16,1.e-5,True,tune.get("gate_config",-1))
    return out

def _boundary_tuned(op,tune,edge,stream,branch,branch_dtype=torch.bfloat16,router_dtype=None):
    if not any(edge+"_"+k in tune for k in ("threads","prefetch","pdl")):
        return op(stream,branch,branch_dtype=branch_dtype,router_dtype=router_dtype)
    op._ensure_cached_weights(branch_dtype)
    out=torch.empty_like(branch);new_stream=torch.empty_like(stream)
    router_out=torch.empty_like(stream) if router_dtype is not None else None
    mod=_boundary_module(tune.get(edge+"_threads",512),tune.get(edge+"_prefetch",False),tune.get(edge+"_pdl",True))
    fn=getattr(mod,("run_scale" if op._post_norm_is_input_scale else "run_std")+("_router" if router_dtype is not None else ""))
    fn(branch,stream,out,new_stream,router_out,op._cc_post_weight if op._post_norm.has_weight else None,
       op._cc_pre_weight if op._pre_norm.has_weight else None,op._cc_alpha,op._cc_beta,op._post_norm.eps,op._pre_norm.eps,False)
    return out,new_stream,router_out


@gu.jit
def _narrow_single_prefetch(AD,CD,SD,AS,RC,RS,Ready,step,ki,mt,nt,e,FIRST:gl.constexpr,BM:gl.constexpr,ROWS:gl.constexpr):
    W:gl.constexpr=128
    NT:gl.constexpr=64 if FIRST else 32
    stage=step%4
    gbar.expect(Ready.index(stage),ROWS*64*2+W*36)
    gtma.async_load(AD,[mt*BM,ki*64],Ready.index(stage),AS.index(stage).slice(0,ROWS))
    gtma.async_load(CD,[e*NT+nt,ki,0],Ready.index(stage),RC.index(stage))
    gtma.async_load(SD,[e*NT+nt,ki,0],Ready.index(stage),RS.index(stage))


@gu.jit
def _narrow_single_rows(AD,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,it,FIRST:gl.constexpr,BM:gl.constexpr,ROWS:gl.constexpr):
    W:gl.constexpr=128
    BN:gl.constexpr=64 if FIRST else 128
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,ROWS,16])
    acc=gl.full((W,ROWS),0,gl.float32,ACC)
    # Exactly64 K steps advance each of4 barrier slots16 times.
    # The ring is drained at tile end and returns to phase0.
    for pre in gl.static_range(3):
        _narrow_single_prefetch(AD,CD,SD,AS,RC,RS,Ready,pre,pre,mt,nt,e,FIRST,BM,ROWS)
    CL:gl.constexpr=gl.BlockedLayout([1,4],[32,1],[4,1],[0,1])
    for outer in range(32):
        for inner in gl.static_range(2):
            ki=outer*2+inner
            stage=ki%4;phase=(ki//4)%2
            gbar.wait(Ready.index(stage),phase)
            w=RC.index(stage)._reinterpret(shape=[W*2,4],layout=gl.NVMMASharedLayout(0,32)).load(gl.BlockedLayout([1,4],[32,1],[4,1],[0,1]))
            ri=gl.arange(0,W*2,layout=gl.SliceLayout(1,CL));ci=gl.arange(0,4,layout=gl.SliceLayout(0,CL))
            sf=RS.index(stage)._reinterpret(shape=[W//2,4],layout=gl.NVMMASharedLayout(0,16)).gather(ri[:,None]//4+ci[None,:]*0,0)
            weights=gl.convert_layout(_native_decode(w,sf,W),gl.DotOperandLayout(0,ACC,2))
            row_or_mma_handle=gmma(weights,AS.index(stage).slice(0,ROWS).permute((1,0)),acc,is_async=True)
            # Future stage is disjoint from this WGMMA's activation operands.
            if ki+3<64:_narrow_single_prefetch(AD,CD,SD,AS,RC,RS,Ready,ki+3,ki+3,mt,nt,e,FIRST,BM,ROWS)
            acc=gmma_wait(0,deps=[row_or_mma_handle])
    acc=acc.permute((1,0))*(gl.load(Global+e)*2251799813685248.0)
    if FIRST:
        z=acc.to(gl.bfloat16).reshape((ROWS,W//16,2,8)).permute((0,1,3,2)).reshape((ROWS,BN,2))
        gate,up=gl.split(z);gate=gate.to(gl.float32);up=up.to(gl.float32)
        out=(gate/(1.0+gl.exp2(-gate*1.4426950408889634))*up).to(gl.bfloat16)
    else:out=acc.to(gl.bfloat16)
    OL:gl.constexpr=out.type.layout
    r=gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL));n=gl.arange(0,BN,layout=gl.SliceLayout(0,OL))
    gl.store(Y+(mt*BM+r[:,None])*4096+nt*BN+n[None,:],out,(mt-start)*BM+r[:,None]<count)
    return 0


@gu.jit
def _narrow_native_grouped_gws(ADesc,AD16,AD32,AD64,CDesc,SDesc,Global,Tiles,Y,FIRST:gl.constexpr,BM:gl.constexpr,SMS:gl.constexpr):
    total=gl.load(Tiles+32)*(64 if FIRST else 32)
    if gl.program_id(0)<total:
        W:gl.constexpr=128
        AS=gl.allocate_shared_memory(gl.bfloat16,[4,BM,64],gl.NVMMASharedLayout(128,16))
        RC=gl.allocate_shared_memory(gl.int32,[4,1,1,W*8],gl.NVMMASharedLayout(0,32,rank=3))
        RS=gl.allocate_shared_memory(gl.uint16,[4,1,1,W*2],gl.NVMMASharedLayout(0,16,rank=3))
        Ready=gbar.allocate_mbarrier(batch=4)
        for stage in gl.static_range(4):gbar.init(Ready.index(stage),count=1)
        gl.barrier()
        BN:gl.constexpr=64 if FIRST else 128
        NT:gl.constexpr=4096//BN
        es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[4],[0]))
        ends=gl.load(Tiles+es+1);total=gl.load(Tiles+32)*NT
        it=0
        for tile in range(gl.program_id(0),total,SMS):
            mt=tile//NT;nt=tile%NT;e=gl.sum((mt>=ends).to(gl.int32),0)
            count=gl.load(Tiles+33+e);start=gl.load(Tiles+e);remain=count-(mt-start)*BM
            if remain<=16:it=_narrow_single_rows(AD16,CDesc,SDesc,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,it,FIRST,BM,16)
            elif remain<=32:it=_narrow_single_rows(AD32,CDesc,SDesc,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,it,FIRST,BM,32)
            elif remain<=64:it=_narrow_single_rows(AD64,CDesc,SDesc,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,it,FIRST,BM,64)
            else:it=_narrow_single_rows(ADesc,CDesc,SDesc,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,it,FIRST,BM,128)
        for stage in gl.static_range(4):gbar.invalidate(Ready.index(stage))


def _narrow_native_experts(x,p,ids,state,normalize,tuning=None):
    tuning = _config(x.shape[0]) if tuning is None else tuning
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language import NVMMASharedLayout as Layout
    m=x.shape[0];bm=128;route_block=tuning.get("route_block",1024);r=m*8;c=tr.cdiv(r,route_block);cb=tr.next_power_of_2(c)
    counts=torch.empty((32,c),device=x.device,dtype=torch.int32);prefix=torch.empty_like(counts)
    tiles=torch.empty((65,),device=x.device,dtype=torch.int32)
    cap=tr.cdiv(r+32*bm,bm)*bm
    sorted_ids=torch.empty((cap,),device=x.device,dtype=torch.int32);reverse=torch.empty((r,),device=x.device,dtype=torch.int32)
    gx=torch.empty((cap,4096),device=x.device,dtype=torch.bfloat16);mid=torch.empty_like(gx);y=torch.empty_like(gx);out=torch.empty_like(x)
    _route_count[(32,c)](ids,counts,r,c,route_block,num_warps=tuning.get("route_warps",4))
    sms=tuning.get("expert_ctas",2)*torch.cuda.get_device_properties(x.device).multi_processor_count
    gather_sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("gather_ctas",16)
    if tuning.get("scatter_fusion",m < 8192):
        _pa_scatter_gather[(m+512,)](ids,counts,tiles,sorted_ids,reverse,x,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),r,c,cb,bm,route_block,normalize,num_warps=tuning.get("scatter_warps",4))
    else:
        _route_prefix[(1,)](counts,prefix,tiles,c,cb,bm,num_warps=tuning.get("prefix_warps",8))
        _route_scatter[(32,c)](ids,prefix,tiles,sorted_ids,reverse,r,c,bm,route_block,num_warps=tuning.get("route_warps",4))
        _gather_grouped[(gather_sms,)](x,sorted_ids,counts,tiles,gx,state.get('pre_expert_raw_w',state['post_expert_w']),c,cb,bm,gather_sms,normalize,num_warps=tuning.get("gather_warps",4))
    for first,a,key,dst in ((True,gx,'w13',mid),(False,mid,'w2',y)):
        bank=state['bank'];prefix='narrow_';code=bank[prefix+key];scale=bank[prefix+key+'_sf']
        width=128;grid=(tr.cdiv(r,bm)+32)*(64 if first else 32)
        ad=TensorDescriptor(a,[cap,4096],[4096,1],[bm,64],Layout(128,16))
        ad16=TensorDescriptor(a,[cap,4096],[4096,1],[16,64],Layout(128,16))
        ad32=TensorDescriptor(a,[cap,4096],[4096,1],[32,64],Layout(128,16))
        ad64=TensorDescriptor(a,[cap,4096],[4096,1],[64,64],Layout(128,16))
        cd=TensorDescriptor(code,list(code.shape),list(code.stride()),[1,1,width*8],Layout(0,32,rank=3))
        sd=TensorDescriptor(scale,list(scale.shape),list(scale.stride()),[1,1,width*2],Layout(0,16,rank=3))
        _narrow_native_grouped_gws[(grid,)](ad,ad16,ad32,ad64,cd,sd,bank[key+'_gs'],tiles,dst,first,bm,grid,num_warps=4,num_stages=4,maxnreg=tuning.get('expert_regs_first',160) if first else tuning.get('expert_regs_second',tuning.get('expert_regs',224)))
    _finalize[(m,)](y,reverse,p,state['post_expert_w'],out,4096,num_warps=tuning.get("final_warps",8))
    return out

# FA3 source: sgl-project/sgl-attn f89bc2306632d1ec5f97b014dded4254f5b4a907.
# Forward-only FP8 Q/K/V and FP8 P, D64, causal, contiguous KV, varlen,
# packed GQA, no splits. Every other feature path uses stock FA3.
_PATCHED_FA3 = None
def _patched_fa3_module():
    global _PATCHED_FA3
    if _PATCHED_FA3 is not None:return _PATCHED_FA3
    from pathlib import Path
    import hashlib
    from torch.utils.cpp_extension import load, get_default_build_root
    tag=hashlib.sha256((_FA3_CPP+str(sorted(_FA3_CUDA.items()))+str(_FA3_HEADERS)).encode()).hexdigest()[:12]
    root=Path(_sctx_extension_root())/('cp_fa3_'+tag);root.mkdir(parents=True,exist_ok=True)
    for name,text in {**_FA3_HEADERS,'entry.cpp':_FA3_CPP,**_FA3_CUDA}.items():
        p=root/name
        if not p.exists() or p.read_text()!=text:p.write_text(text)
    import flashinfer
    cutlass=Path(flashinfer.__file__).resolve().parent/'data/cutlass/include'
    _PATCHED_FA3=load(name='cp_fa3_'+tag,sources=[str(root/'entry.cpp')]+[str(root/n) for n in sorted(_FA3_CUDA)],build_directory=str(root),extra_include_paths=[str(root),str(cutlass)],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','-DNDEBUG','-gencode=arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','--expt-extended-lambda','--use_fast_math','-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED','-DCUTLASS_ENABLE_GDC_FOR_SM90','-DCUTE_USE_PACKED_TUPLE=1','-lineinfo'])
    return _PATCHED_FA3

def _paged_fa3(**kw):
    """FP8 hd64 paged attention on the module's own paged kernels: static single-tile grid (no scheduler metadata),
    static split-KV when the (batch, kv head, 192-row block) tiles fill under half the SMs, own combine."""
    gate=kw.pop('gate',None)  # only this module's fused norm-gate uses it; stock FA3 must never see it
    q,k,v,pt=kw['q'],kw['k_cache'],kw['v_cache'],kw['page_table']
    lengths,cuq,maxq=kw['cache_seqlens'],kw['cu_seqlens_q'],kw['max_seqlen_q']
    window=kw.get('window_size',(-1,-1))[0]
    b,h,hk=lengths.shape[0],q.shape[1],k.shape[2]
    tiles=b*hk*((maxq*(h//hk)+191)//192)
    sms=torch.cuda.get_device_properties(q.device).multi_processor_count
    splits=max(1,min(2,4,sms//max(tiles,1)))
    if tiles>2*sms:  # many waves: FA3's persistent scheduler (stock) overlaps tile prologues; keep it
        return flash_attn_with_kvcache(**kw)
    sched=1
    out=torch.empty(q.shape,device=q.device,dtype=torch.bfloat16)
    lse=torch.empty((h,q.shape[0]),device=q.device,dtype=torch.float32)
    empty=torch.empty(0,device=q.device,dtype=torch.float32)
    fuse_ng=splits>1 and gate is not None and gate.dtype==torch.bfloat16 and gate.stride(-1)==1 and gate.shape[-1]==h*64
    oacc=torch.empty((splits,h,q.shape[0],64),device=q.device,dtype=torch.float32) if splits>1 else empty
    lacc=torch.empty((splits,h,q.shape[0]),device=q.device,dtype=torch.float32) if splits>1 else empty
    md=empty
    y=torch.empty((q.shape[0],h*64),device=q.device,dtype=torch.bfloat16) if fuse_ng else empty
    _patched_fa3_module().run_paged(q,k,v,pt,lengths,cuq,md,out,lse,oacc,lacc,kw.get('k_descale',empty),kw.get('v_descale',empty),maxq,kw['softmax_scale'],window,splits,sched,gate if fuse_ng else empty,y,RMS_EPS)
    return (None,y) if fuse_ng else out

def _patched_fa3_dispatch(**kw):
    gate=kw.pop('gate',None)
    q,k,v=kw['q'],kw['k_cache'],kw['v_cache']
    if kw.get('page_table') is not None and kw.get('causal') and q.shape[-1]==64 and k.shape[-1]==64 and q.dtype==torch.float8_e4m3fn and k.dtype==torch.float8_e4m3fn and q.shape[1]%k.shape[2]==0 and kw.get('window_size',(-1,-1))[1] in (-1,0) and torch.cuda.get_device_capability(q.device)[0]==9:
        return _paged_fa3(gate=gate,**kw)
    if kw.get('page_table') is not None or kw.get('window_size',(-1,-1))!=(-1,-1) or q.shape[0]<2048 or q.shape[-1]!=64 or q.dtype!=torch.float8_e4m3fn or torch.cuda.get_device_capability(q.device)[0]!=9:
        return flash_attn_with_kvcache(**kw)
    from sgl_kernel.flash_attn import get_scheduler_metadata
    b=k.shape[0]
    md=get_scheduler_metadata(b,kw['max_seqlen_q'],k.shape[1],16,2,64,kw['cache_seqlens'],qkv_dtype=q.dtype,cu_seqlens_q=kw['cu_seqlens_q'],causal=True,num_splits=1,pack_gqa=True)
    out=torch.empty(q.shape,device=q.device,dtype=torch.bfloat16)
    lse=torch.empty((16,q.shape[0]),device=q.device,dtype=torch.float32)
    empty=torch.empty(0,device=q.device,dtype=torch.float32)
    _patched_fa3_module().run(q,k,v,kw['cache_seqlens'],kw['cu_seqlens_q'],md,out,lse,kw.get('k_descale',empty),kw.get('v_descale',empty),kw['max_seqlen_q'],kw['softmax_scale'])
    return out


_FA3_CPP = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "flash.h"
void cp_launch(Flash_fwd_params &, cudaStream_t);
#define PAL_DECL(N) void pal_launch_##N(Flash_fwd_params &, cudaStream_t);
PAL_DECL(paged_causal_split_st) PAL_DECL(paged_local_split_st) PAL_DECL(paged_local_st) PAL_DECL(paged_causal_st)
void pal_combine_launch(const float*, const float*, const int*, const int*, void*, int, int, int, int, cudaStream_t);
void pal_combine_ng_launch(const float*, const float*, const void*, int64_t, void*, int, int, int, float, cudaStream_t);
void run(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor lengths,
         at::Tensor cuq, at::Tensor md, at::Tensor o, at::Tensor lse,
         at::Tensor kd, at::Tensor vd, int64_t maxq, double scale) {
  Flash_fwd_params p{};
  p.b=k.size(0); p.b_k=p.b; p.seqlen_q=maxq; p.seqlen_k=k.size(1);
  p.total_q=q.size(0); p.h=q.size(1); p.h_k=k.size(2); p.d=64; p.dv=64;
  p.d_rounded=64; p.dv_rounded=64; p.num_sm=132; p.arch=90;
  p.q_ptr=q.data_ptr(); p.k_ptr=k.data_ptr(); p.v_ptr=v.data_ptr();
  p.o_ptr=o.data_ptr(); p.softmax_lse_ptr=lse.data_ptr();
  p.q_row_stride=q.stride(0); p.q_head_stride=q.stride(1);
  p.k_batch_stride=k.stride(0); p.k_row_stride=k.stride(1); p.k_head_stride=k.stride(2);
  p.v_batch_stride=v.stride(0); p.v_row_stride=v.stride(1); p.v_head_stride=v.stride(2); p.v_dim_stride=1;
  p.o_row_stride=o.stride(0); p.o_head_stride=o.stride(1);
  p.cu_seqlens_q=cuq.data_ptr<int>(); p.seqused_k=lengths.data_ptr<int>();
  p.scale_softmax=scale; p.is_e4m3=true; p.is_causal=true; p.pack_gqa=true;
  p.window_size_left=p.seqlen_k-1; p.window_size_right=0; p.attention_chunk=0;
  p.num_splits=1; p.skip_scheduler_metadata_computation=true;
  int br=(p.b+3)/4*4;
  p.num_splits_dynamic_ptr=md.data_ptr<int>(); p.num_m_blocks_ptr=md.data_ptr<int>()+br;
  p.varlen_batch_idx_ptr=md.data_ptr<int>()+2*br; p.num_nheads_in_l2_ptr=md.data_ptr<int>()+3*br;
  p.tile_count_semaphore=md.data_ptr<int>()+4*br;
  if(kd.numel()) {p.k_descale_ptr=kd.data_ptr<float>(); p.k_descale_batch_stride=kd.stride(0); p.k_descale_head_stride=kd.stride(1);}
  if(vd.numel()) {p.v_descale_ptr=vd.data_ptr<float>(); p.v_descale_batch_stride=vd.stride(0); p.v_descale_head_stride=vd.stride(1);}
  cp_launch(p,at::cuda::getCurrentCUDAStream());
}
// Paged FP8 hd64 attention (page table, any page size), static single-tile scheduler, static split-KV + own combine.
void run_paged(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor page_table, at::Tensor lengths, at::Tensor cuq,
               at::Tensor md, at::Tensor o, at::Tensor lse, at::Tensor oacc, at::Tensor lseacc, at::Tensor kd, at::Tensor vd,
               int64_t maxq, double scale, int64_t window_left, int64_t num_splits, int64_t sched,
               at::Tensor gate, at::Tensor y, double eps) {
  Flash_fwd_params p{};
  bool const paged = true;
  p.b = lengths.size(0); p.b_k = p.b; p.seqlen_q = maxq;
  p.page_size = k.size(1); p.num_pages = k.size(0);
  p.seqlen_k = page_table.size(1) * p.page_size;
  p.total_q = q.size(0); p.h = q.size(1); p.h_k = k.size(2); p.d = 64; p.dv = 64;
  p.d_rounded = 64; p.dv_rounded = 64; p.num_sm = 132; p.arch = 90;
  p.q_ptr = q.data_ptr(); p.k_ptr = k.data_ptr(); p.v_ptr = v.data_ptr();
  p.o_ptr = o.data_ptr(); p.softmax_lse_ptr = lse.data_ptr();
  p.q_row_stride = q.stride(0); p.q_head_stride = q.stride(1);
  p.k_batch_stride = k.stride(0); p.k_row_stride = k.stride(1); p.k_head_stride = k.stride(2);
  p.v_batch_stride = v.stride(0); p.v_row_stride = v.stride(1); p.v_head_stride = v.stride(2); p.v_dim_stride = 1;
  p.o_row_stride = o.stride(0); p.o_head_stride = o.stride(1);
  p.cu_seqlens_q = cuq.data_ptr<int>(); p.seqused_k = lengths.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>(); p.page_table_batch_stride = page_table.stride(0);
  p.pagedkv_tma = false;
  p.scale_softmax = scale; p.is_e4m3 = true; p.pack_gqa = true; p.attention_chunk = 0;
  if (window_left >= 0) { p.is_causal = false; p.is_local = true; p.window_size_left = window_left; p.window_size_right = 0; }
  else { p.is_causal = true; p.is_local = false; p.window_size_left = p.seqlen_k - 1; p.window_size_right = 0; }
  p.num_splits = num_splits; p.skip_scheduler_metadata_computation = true;
  if (num_splits > 1) {
    p.oaccum_ptr = oacc.data_ptr(); p.softmax_lseaccum_ptr = lseacc.data_ptr();
    p.oaccum_split_stride = oacc.stride(0); p.oaccum_head_stride = oacc.stride(1); p.oaccum_row_stride = oacc.stride(2);
    p.lseaccum_split_stride = lseacc.stride(0); p.lseaccum_head_stride = lseacc.stride(1);
  }
  if (sched == 0) {
    int br = (p.b + 3) / 4 * 4;
    p.num_splits_dynamic_ptr = md.data_ptr<int>(); p.num_m_blocks_ptr = md.data_ptr<int>() + br;
    p.varlen_batch_idx_ptr = md.data_ptr<int>() + 2 * br; p.num_nheads_in_l2_ptr = md.data_ptr<int>() + 3 * br;
    p.tile_count_semaphore = md.data_ptr<int>() + 4 * br;
  }
  if (kd.numel()) { p.k_descale_ptr = kd.data_ptr<float>(); p.k_descale_batch_stride = kd.stride(0); p.k_descale_head_stride = kd.stride(1); }
  if (vd.numel()) { p.v_descale_ptr = vd.data_ptr<float>(); p.v_descale_batch_stride = vd.stride(0); p.v_descale_head_stride = vd.stride(1); }
  auto s = at::cuda::getCurrentCUDAStream();
  if (paged == true && (window_left >= 0) == false && (num_splits > 1) == true && sched == 1) { pal_launch_paged_causal_split_st(p, s); } else
  if (paged == true && (window_left >= 0) == true && (num_splits > 1) == true && sched == 1) { pal_launch_paged_local_split_st(p, s); } else
  if (paged == true && (window_left >= 0) == true && (num_splits > 1) == false && sched == 1) { pal_launch_paged_local_st(p, s); } else
  if (paged == true && (window_left >= 0) == false && (num_splits > 1) == false && sched == 1) { pal_launch_paged_causal_st(p, s); } else
   { TORCH_CHECK(false, "pal_fa3: no instantiation for this call"); }
  if (num_splits > 1 && gate.numel() > 0) {
    pal_combine_ng_launch(oacc.data_ptr<float>(), lseacc.data_ptr<float>(), gate.data_ptr(), gate.stride(0), y.data_ptr(),
                          (int)num_splits, (int)p.h, (int)p.total_q, (float)eps, s);
  } else if (num_splits > 1) {
    pal_combine_launch(oacc.data_ptr<float>(), lseacc.data_ptr<float>(), sched == 0 ? md.data_ptr<int>() : nullptr,
                       cuq.data_ptr<int>(), o.data_ptr(), (int)num_splits, (int)p.h, (int)p.total_q, (int)p.b, s);
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("run",&run); m.def("run_paged",&run_paged);}
'''

_FA3_CUDA = {
'combine.cu': r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdint>
#include "pal_trace.h"
// One warp per (token, head): out = sum_s exp(lse_s - max) * O_s / sum_s exp(lse_s - max). Rows of batches the scheduler
// gave a single split were written final by the main kernel and are skipped.
__global__ void pal_combine_kernel(const float* __restrict__ oacc, const float* __restrict__ lseacc, const int* __restrict__ nsd,
                                   const int* __restrict__ cuq, __nv_bfloat16* __restrict__ out, int S, int H, int total_q, int batch) {
  int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (w >= total_q * H) return;
  int t = w / H, h = w % H;
  int b = 0;
  while (b + 1 < batch && cuq[b + 1] <= t) ++b;
  int ns = nsd ? nsd[b] : S;
  if (ns <= 1) return;
  float lmax = -INFINITY;
  for (int s = 0; s < ns; ++s) lmax = fmaxf(lmax, lseacc[((size_t)s * H + h) * total_q + t]);
  float acc0 = 0.f, acc1 = 0.f, den = 0.f;
  if (lmax != -INFINITY) {
    for (int s = 0; s < ns; ++s) {
      float wgt = __expf(lseacc[((size_t)s * H + h) * total_q + t] - lmax);
      const float2 x = reinterpret_cast<const float2*>(oacc + (((size_t)s * H + h) * total_q + t) * 64)[lane];
      acc0 += wgt * x.x; acc1 += wgt * x.y; den += wgt;
    }
  }
  float inv = den > 0.f ? 1.f / den : 0.f;
  reinterpret_cast<__nv_bfloat162*>(out + ((size_t)t * H + h) * 64)[lane] = __floats2bfloat162_rn(acc0 * inv, acc1 * inv);
}
void pal_combine_launch(const float* oacc, const float* lseacc, const int* nsd, const int* cuq, void* out, int S, int H,
                        int total_q, int batch, cudaStream_t s) {
  int warps = total_q * H;
  pal_combine_kernel<<<(warps + 7) / 8, 256, 0, s>>>(oacc, lseacc, nsd, cuq, (__nv_bfloat16*)out, S, H, total_q, batch);
}
// Split combine fused with the attention output's per-head RMS norm (no weight) and sigmoid gate (sglang's
// norm_gate.cuh math: x * rsqrt(mean(x^2) + eps) * 1 / (1 + exp(-g)), x rounded to BF16 first as the unfused path).
// One warp per (token, head); writes y [total_q, H * 64] BF16.
template <int S>
__global__ void __launch_bounds__(256) pal_combine_ng_kernel(const float* __restrict__ oacc, const float* __restrict__ lseacc,
                                      const __nv_bfloat16* __restrict__ gate, int64_t gate_row, __nv_bfloat16* __restrict__ y,
                                      int H, int total_q, float eps) {
  // 16 lanes per (token, head) row, 4 dims per lane; every load is issued before any use.
  int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4, l = threadIdx.x & 15;
  bool live = row < total_q * H;
  int r = live ? row : 0;
  int t = r / H, h = r % H;
  float lse[S]; float4 x[S];
  #pragma unroll
  for (int s = 0; s < S; ++s) {
    lse[s] = lseacc[((size_t)s * H + h) * total_q + t];
    x[s] = reinterpret_cast<const float4*>(oacc + (((size_t)s * H + h) * total_q + t) * 64)[l];
  }
  uint2 graw = reinterpret_cast<const uint2*>(gate + (size_t)t * gate_row + h * 64)[l];
  float lmax = lse[0];
  #pragma unroll
  for (int s = 1; s < S; ++s) lmax = fmaxf(lmax, lse[s]);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, den = 0.f;
  if (lmax != -INFINITY) {
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      float w = __expf(lse[s] - lmax);
      a0 += w * x[s].x; a1 += w * x[s].y; a2 += w * x[s].z; a3 += w * x[s].w; den += w;
    }
  }
  float inv = den > 0.f ? 1.f / den : 0.f;
  float2 v01 = __bfloat1622float2(__floats2bfloat162_rn(a0 * inv, a1 * inv));
  float2 v23 = __bfloat1622float2(__floats2bfloat162_rn(a2 * inv, a3 * inv));
  float ss = fmaf(v01.x, v01.x, fmaf(v01.y, v01.y, fmaf(v23.x, v23.x, v23.y * v23.y)));
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  float rstd = rsqrtf(ss / 64.f + eps);
  float2 g01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&graw.x));
  float2 g23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&graw.y));
  if (live) {
    __nv_bfloat162 y01 = __floats2bfloat162_rn(v01.x * rstd * __fdividef(1.0f, 1.0f + __expf(-g01.x)),
                                               v01.y * rstd * __fdividef(1.0f, 1.0f + __expf(-g01.y)));
    __nv_bfloat162 y23 = __floats2bfloat162_rn(v23.x * rstd * __fdividef(1.0f, 1.0f + __expf(-g23.x)),
                                               v23.y * rstd * __fdividef(1.0f, 1.0f + __expf(-g23.y)));
    uint2 out; out.x = *reinterpret_cast<unsigned*>(&y01); out.y = *reinterpret_cast<unsigned*>(&y23);
    reinterpret_cast<uint2*>(y + ((size_t)t * H + h) * 64)[l] = out;
  }
}
void pal_combine_ng_launch(const float* oacc, const float* lseacc, const void* gate, int64_t gate_row, void* y, int S, int H,
                           int total_q, float eps, cudaStream_t s) {
  int rows = total_q * H, blocks = (rows * 16 + 255) / 256;
  auto g = (const __nv_bfloat16*)gate; auto o = (__nv_bfloat16*)y;
  switch (S) {
    case 2: pal_combine_ng_kernel<2><<<blocks, 256, 0, s>>>(oacc, lseacc, g, gate_row, o, H, total_q, eps); break;
    case 3: pal_combine_ng_kernel<3><<<blocks, 256, 0, s>>>(oacc, lseacc, g, gate_row, o, H, total_q, eps); break;
    default: pal_combine_ng_kernel<4><<<blocks, 256, 0, s>>>(oacc, lseacc, g, gate_row, o, H, total_q, eps); break;
  }
}
std::vector<int64_t> pal_trace_read() {
  std::vector<int64_t> v(PAL_TRACE_N);
#if PAL_TRACE
  cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(v.data(), pal_trace, sizeof(int64_t) * PAL_TRACE_N);
#endif
  return v;
}
void pal_trace_reset() {
#if PAL_TRACE
  std::vector<int64_t> z(PAL_TRACE_N, 0);
  cudaMemcpyToSymbol(pal_trace, z.data(), sizeof(int64_t) * PAL_TRACE_N);
  cudaDeviceSynchronize();
#endif
}
''',
'inst_contig_causal.cu': r'''
#define PAL_LAZY 1
#include "single_launch.h"
void cp_launch(Flash_fwd_params &p, cudaStream_t s) {
  run_flash_fwd<90,64,64,1,cutlass::float_e4m3_t,cutlass::bfloat16_t,
    true,false,false,true,false,false,false,false,true,false,false,false,false>(p,s);
}
''',
'inst_paged_causal_split_st.cu': r'''
#include "single_launch.h"
void pal_launch_paged_causal_split_st(Flash_fwd_params &p, cudaStream_t s) {
  run_flash_fwd<90,64,64,1,cutlass::float_e4m3_t,cutlass::bfloat16_t,
    true,false,false,true,true,false,false,false,true,true,false,false,false,1>(p,s);
}
''',
'inst_paged_causal_st.cu': r'''
#include "single_launch.h"
void pal_launch_paged_causal_st(Flash_fwd_params &p, cudaStream_t s) {
  run_flash_fwd<90,64,64,1,cutlass::float_e4m3_t,cutlass::bfloat16_t,
    true,false,false,true,true,false,false,false,true,false,false,false,false,1>(p,s);
}
''',
'inst_paged_local_split_st.cu': r'''
#include "single_launch.h"
void pal_launch_paged_local_split_st(Flash_fwd_params &p, cudaStream_t s) {
  run_flash_fwd<90,64,64,1,cutlass::float_e4m3_t,cutlass::bfloat16_t,
    false,true,false,true,true,false,false,false,true,true,false,false,false,1>(p,s);
}
''',
'inst_paged_local_st.cu': r'''
#include "single_launch.h"
void pal_launch_paged_local_st(Flash_fwd_params &p, cudaStream_t s) {
  run_flash_fwd<90,64,64,1,cutlass::float_e4m3_t,cutlass::bfloat16_t,
    false,true,false,true,true,false,false,false,true,false,false,false,false,1>(p,s);
}
''',
}

_FA3_HEADERS = {
'block.h': r'''

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

namespace flash {

template <class SeqlenInfo_t, int kBlockM, int kBlockN, bool Is_causal, bool Is_local, bool PackGQA=false, bool Split=false>
struct BlockMN {

    static
    CUTLASS_DEVICE
    cute::tuple<int, int, int> get_n_block_min_max(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const bidb, int const split_idx, int const num_splits,
            int const window_size_left, int const window_size_right,
            cutlass::FastDivmod const& attention_chunk_divmod,
            cutlass::FastDivmod const& qhead_per_khead_divmod) {

        int seqlen_k = seqlen_info.seqlen_k;
        int const seqlen_q = seqlen_info.seqlen_q;
        int n_offset = 0;

        // If local, calculate n_offset and update seqlen_k
        if constexpr (Is_local) {
            int m_idx_min = m_block * kBlockM;
            if (PackGQA) { m_idx_min = qhead_per_khead_divmod.divide(m_idx_min); }
            int const n_idx = m_idx_min + seqlen_k - seqlen_q;
            int n_idx_left = n_idx - window_size_left;
            if (attention_chunk_divmod.divisor > 0) {
                n_idx_left = std::max(n_idx_left, flash::round_down(attention_chunk_divmod, n_idx));
            }
            // unlike previously, we don't divide by kBlockN because we want offset for seqlen_k
            n_offset = std::max(int(0), n_idx_left);
            // Subtract n_offset from seqlen_k for subsequent calculations such as n_block_max
            seqlen_k -= n_offset;
        }

        int n_block_max = cute::ceil_div(seqlen_k, kBlockN);
        if constexpr (Is_causal || Is_local) {
            int m_idx_max = (m_block + 1) * kBlockM;
            // TODO: check off-by-1 error
            if (PackGQA) { m_idx_max = qhead_per_khead_divmod.divide(m_idx_max - 1) + 1 ; }
            // If local, blocking (m_idx_max - m_idx_min + window_size_right + window_size_left)
            n_block_max = std::min(n_block_max,
                                   cute::ceil_div(m_idx_max + seqlen_k - seqlen_q + window_size_right, kBlockN));
        }
        // Now, only adjust n_block_min if split
        int n_block_min = 0;
        // if (threadIdx.x == 128) { printf("Inside, bid.x = %d, bid.y = %d, bid.z = %d, split_idx = %d, n_block_min: %d, n_block_max: %d\n", blockIdx.x, blockIdx.y, blockIdx.z, split_idx, n_block_min, n_block_max); }
        if constexpr (Split) {
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16; // first 16 bits are for num_splits
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            int split_idx_actual = split_idx & 0x0000FFFF;
            int num_splits_actual = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            int num_n_blocks_per_split = n_block_max <= n_block_min ? 0 : cute::ceil_div(n_block_max - n_block_min, num_splits_actual);
            n_block_min = n_block_min + split_idx_actual * num_n_blocks_per_split;
            n_block_max = std::min(n_block_min + num_n_blocks_per_split, n_block_max);
            // if (threadIdx.x == 128) { printf("Inside, bid.x = %d, bid.y = %d, bid.z = %d, split_idx = %d, num_splits_dynamic = %d, num_splits_actual = %d, num_n_blocks_per_split = %d, n_block_min: %d, n_block_max: %d\n", blockIdx.x, blockIdx.y, blockIdx.z, split_idx, num_splits_dynamic, num_splits_actual, num_n_blocks_per_split, n_block_min, n_block_max); }
        }
        // if (threadIdx.x == 128) { printf("After split, inside, bid.y = %d, bid.z = %d, split_idx = %d, n_block_min: %d, n_block_max: %d\n", blockIdx.y, blockIdx.z, split_idx, n_block_min, n_block_max); }
        // Return n_offset to add to KV gmem pointers and use in masks
        return {n_block_min, n_block_max, n_offset};
    }

    static
    CUTLASS_DEVICE
    cute::tuple<int, int> get_n_block_k_new_min_max(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const bidb, int const split_idx, int const num_splits,
            int const window_size_left, int const window_size_right,
            cutlass::FastDivmod const& attention_chunk_divmod,
            cutlass::FastDivmod const& qhead_per_khead_divmod) {

        // TODO: check logic with n_offset
        auto [n_block_min, n_block_max, n_offset] = get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, num_splits,
            window_size_left, window_size_right, attention_chunk_divmod, qhead_per_khead_divmod);
        int const idx_k_new_min = std::max(n_block_min * kBlockN + n_offset - seqlen_info.seqlen_k_og, 0);
        int const idx_k_new_max = std::min(n_block_max * kBlockN + n_offset - seqlen_info.seqlen_k_og, seqlen_info.seqlen_k_new);
        int const n_block_new_min = idx_k_new_min / kBlockN;
        int const n_block_new_max = idx_k_new_max > idx_k_new_min ? cute::ceil_div(idx_k_new_max, kBlockN) : n_block_new_min;
        // if (threadIdx.x == 128 && m_block == 0) { printf("bidb = %d, seqlen_k_new = %d, seqlen_k_og = %d, n_block_min = %d, n_block_max = %d, idx_k_new_min = %d, idx_k_new_max = %d, n_block_new_min = %d, n_block_new_max = %d\n", bidb, seqlen_k_new, seqlen_k_og, n_block_min, n_block_max, idx_k_new_min, idx_k_new_max, n_block_new_min, n_block_new_max);}
        return {n_block_new_min, n_block_new_max};
    }

    static
    CUTLASS_DEVICE
    cute::tuple<int, int> get_m_block_min_max(
            SeqlenInfo_t const& seqlen_info,
            int const n_block, int const bidb,
            int const window_size_left, int const window_size_right, int const sink_token_length) {
        // TODO: support attention_chunk
        int const seqlen_q = seqlen_info.seqlen_q;
        int const seqlen_k = seqlen_info.seqlen_k;
        int m_block_max = cute::ceil_div(seqlen_q, kBlockM);
        if constexpr (Is_local) {
            if (n_block >= cute::ceil_div(sink_token_length, kBlockN)) {
                m_block_max = std::min(m_block_max, cute::ceil_div((n_block + 1) * kBlockN + seqlen_q - seqlen_k + window_size_left, kBlockM));
            }
        }
        int m_block_min = 0;
        if constexpr (Is_causal || Is_local) {
            m_block_min = std::max(m_block_min, (n_block * kBlockN + seqlen_q - seqlen_k - window_size_right) / kBlockM);
        }
        return {m_block_min, m_block_max};
    }

    // If we have separate iterations with causal or local masking at the start, where do we stop
    static
    CUTLASS_DEVICE
    int get_n_block_min_causal_local_mask(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const n_block_min, int const window_size_right,
            cutlass::FastDivmod const& attention_chunk_divmod,
            cutlass::FastDivmod const& qhead_per_khead_divmod) {
        int const m_idx_min = !PackGQA ? m_block * kBlockM : qhead_per_khead_divmod.divide(m_block * kBlockM);
        int const n_idx = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
        int n_idx_right = !Is_local ? n_idx : n_idx + window_size_right;
        if (Is_local && attention_chunk_divmod.divisor > 0) {
            n_idx_right = std::min(n_idx_right, flash::round_up(attention_chunk_divmod, n_idx));
        }
        return std::max(n_block_min, n_idx_right / kBlockN);
    }

    // If we have separate iterations with local masking at the end, where do we stop the non-masked iterations
    static
    CUTLASS_DEVICE
    int get_n_block_min_before_local_mask(
            SeqlenInfo_t const& seqlen_info,
            int const m_block, int const n_block_min, int const window_size_left,
            cutlass::FastDivmod const& attention_chunk_divmod,
            cutlass::FastDivmod const& qhead_per_khead_divmod) {
        int const m_idx_max = !PackGQA ? (m_block + 1) * kBlockM : qhead_per_khead_divmod.divide((m_block + 1) * kBlockM - 1) + 1;
        int const n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
        int n_idx_left = !Is_local ? n_idx : n_idx - window_size_left;
        if (Is_local && attention_chunk_divmod.divisor > 0) {
            n_idx_left = std::max(n_idx_left, flash::round_down(attention_chunk_divmod, n_idx));
        }
        return !Is_local ? n_block_min : std::max(n_block_min, cute::ceil_div(n_idx_left, kBlockN));
    }

};

} // namespace flash


''',
'cuda_check.h': r'''

/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include <assert.h>
#include <stdlib.h>

#define CHECK_CUDA(call)                        \
    do {                                                                                                  \
        cudaError_t status_ = call;                                                                       \
        if (status_ != cudaSuccess) {                                                                     \
            fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
            exit(1);                                                                                      \
        }                                                                                                 \
    } while(0)

#define CHECK_CUDA_KERNEL_LAUNCH() CHECK_CUDA(cudaGetLastError())


''',
'epilogue_fwd.hpp': r'''

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>  // For FastDivMod
#include "cute/tensor.hpp"

#include "cutlass/gemm/collective/builders/sm90_common.inl"
#include "cutlass/epilogue/collective/builders/sm90_common.inl"

#include "seqlen.h"
#include "named_barrier.hpp"
#include "pack_gqa.h"
#include "utils.h"

namespace flash {

using namespace cute;

template <class TileShape_MNK_PV_, class ClusterShape_, class Element_, class ArchTag_,
          int NumEpilogueThreads_, bool Varlen_, bool PackGQA_, bool Split_, bool FP8PermuteCol=false>
struct CollectiveEpilogueFwd {

    using TileShape_MNK_PV = TileShape_MNK_PV_;
    using ClusterShape = ClusterShape_;
    using Element = Element_;
    using ElementPartial = float;
    using ArchTag = ArchTag_;
    static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
    static constexpr bool Varlen = Varlen_;
    static constexpr bool PackGQA = PackGQA_;
    static constexpr bool Split = Split_;
    static constexpr bool Use_smem = !(Split && !Varlen);
    static constexpr bool Use_TMA_O = ArchTag::kMinComputeCapability >= 90 && !Varlen && !Split && !PackGQA;

    static_assert(ArchTag::kMinComputeCapability >= 80);
    static_assert(ArchTag::kMinComputeCapability >= 90 || CUTE_STATIC_V(size(ClusterShape{})) == 1);
    static_assert(sizeof(Element) <= 2);

    static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
    static constexpr int kHeadDimV = get<1>(TileShape_MNK_PV{});

    static constexpr bool LargeHeadDimV = kHeadDimV > 256;

    using GmemTiledCopyOTMA = cute::SM90_TMA_STORE;

    // These are for storing the output tensor without TMA (e.g., for setting output to zero)
    static constexpr int kGmemElemsPerStore = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimV % kGmemElemsPerStore == 0, "Headdim must be a multiple of kGmemElemsPerStore");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). We want each thread to have 4 elements
    // in the M direction and 2 elements in the K direction. In the case of PackGQA, this reduces the number of times
    // we need to call divmod.
    static constexpr int kBytePerRow = kHeadDimV * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerStore;
    // If PackGQA, we split the work of compute O_ptr among threads in the same row, so we need this to within a warp
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0);
    static_assert(NumEpilogueThreads % kGmemThreadsPerRow == 0, "NumEpilogueThreads must be a multiple of kGmemThreadsPerRow");
    using GmemLayoutAtom = Layout<Shape <Int<NumEpilogueThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumEpilogueThreads / kGmemThreadsPerRow");
    using GmemTiledCopyO = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));  // Val layout, 8 or 16 vals per store

    using SmemLayoutAtomOTMA = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK_PV{})), decltype(cute::get<1>(TileShape_MNK_PV{}))>());
    using SmemLayoutOTMA = decltype(tile_to_shape(SmemLayoutAtomOTMA{}, select<0, 1>(TileShape_MNK_PV{})));
    static constexpr int kSwizzle = kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
    static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);
    using SmemLayoutAtomO = decltype(
        composition(Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
                    Layout<Shape<_8, Int<kBlockKGmem>>,
                           Stride<Int<kBlockKGmem>, _1>>{}));
    using SmemLayoutOSTS = decltype(tile_to_shape(SmemLayoutAtomO{}, select<0, 1>(TileShape_MNK_PV{})));
    using SmemLayoutO = std::conditional_t<ArchTag::kMinComputeCapability >= 90, SmemLayoutOTMA, SmemLayoutOSTS>;

    using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;  // (seqlen_q, d, head, batch, num_splits)
    using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t, int64_t>;
    using StrideLSE = cute::Stride<_1, int64_t, int64_t, int64_t>;            // (seqlen_q, head, batch, num_splits)
    // ((qhead_per_khead, seqlen_q), d, nheads_kv, batch, num_splits)
    using ShapeOPacked = std::conditional_t<!PackGQA, ShapeO, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t, int32_t>>;
    using StrideOPacked = std::conditional_t<!PackGQA, StrideO, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t, int64_t>>;
    // ((qhead_per_khead, seqlen_q), nheads_kv, batch, num_splits)
    using ShapeLSEPacked = std::conditional_t<!PackGQA, cute::Shape<int32_t, int32_t, int32_t, int32_t>, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
    using StrideLSEPacked = std::conditional_t<!PackGQA, StrideLSE, cute::Stride<cute::Stride<int64_t, _1>, int64_t, int64_t, int64_t>>;

    using EpilogueTile_MN = decltype(select<0, 1>(TileShape_MNK_PV{}));
    using CopyOpR2S = std::conditional_t<
        ArchTag::kMinComputeCapability >= 90,
        // cute::SM90_U32x4_STSM_N if Element size is 2 bytes (fp16, bf16)
        decltype(cutlass::epilogue::collective::detail::sm90_get_smem_store_op_for_accumulator<StrideO, Element, EpilogueTile_MN>()),
        AutoVectorizingCopyWithAssumedAlignment<128>
    >;
    using SmemCopyAtomO = Copy_Atom<CopyOpR2S, Element>;

    // static constexpr size_t SmemAlignmentO = cutlass::detail::alignment_for_swizzle(SmemLayoutO{});
    // static_assert(SmemAlignmentO >= 128, "Require at least 128B alignment");
    // struct TensorStorage : cute::aligned_struct<SmemAlignmentO> {
    //     cute::array_aligned<Element, Use_smem ? cute::cosize_v<SmemLayoutO> : 0, SmemAlignmentO> smem_o;
    // };
    struct TensorStorage : cute::aligned_struct<128> {
        cute::array_aligned<Element, Use_smem ? cute::cosize_v<SmemLayoutO> : 0> smem_o;
    };

    using TMA_O = std::conditional_t<
        Use_TMA_O,
        decltype(make_tma_copy(
            GmemTiledCopyOTMA{},
            make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeO{}, StrideO{}),
            SmemLayoutOTMA{},
            select<0, 1>(TileShape_MNK_PV{}),
            _1{})),  // no mcast for O
        std::nullptr_t
    >;

    // Host side kernel arguments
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
    };

    // Device side kernel params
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
        TMA_O tma_store_O;
        int const* cu_seqlens = nullptr;
        int const* seqused = nullptr;
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        Tensor mO = make_tensor(make_gmem_ptr(args.ptr_O), args.shape_O, args.stride_O);
        TMA_O tma_store_O = [&]{
            if constexpr (Use_TMA_O) {
                return make_tma_copy(GmemTiledCopyOTMA{}, mO, SmemLayoutO{}, select<0, 1>(TileShape_MNK_PV{}), _1{}); // no mcast
            } else {
                return nullptr;
            }
        }();
        // If PackGQA, reshape O to be ((qhead_per_khead, seqlen_q), head_size, nhead_k, batch_size, num_splits)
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
        // If PackGQA, Reshape LSE to be ((qhead_per_khead, seqlen_q), nhead_k, batch_size, num_splits)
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
                tma_store_O, args.cu_seqlens, args.seqused};
    }

    /// Issue Tma Descriptor Prefetch -- ideally from a single thread for best performance
    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
        if constexpr (Use_TMA_O) {
            cute::prefetch_tma_descriptor(params.tma_store_O.get_tma_descriptor());
        }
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
        if constexpr (Split && Varlen) {
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16; // first 16 bits are for num_splits
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            split_idx &= 0x0000FFFF;  // Only use the lower 16 bits of split_idx
        }
        bool const is_split = !Split ? false : (!Varlen ? true : num_splits > 1);

        Tensor sO = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_o.data()), SmemLayoutO{});
        // Tensor sO_pi = cute::as_position_independent_swizzle_tensor(sO);

        static constexpr bool NeedFP8Permute = FP8PermuteCol && (sizeof(Element) == 2 || sizeof(Element) == 4);
        // If we will possibly need tOrO in FP32, we'd want to permute tOrO before type conversion.
        // Otherwise we can permute after conversion.
        if constexpr (NeedFP8Permute && Split) { flash::permute_output_fp8_Vcolmajor(tOrO); }
        Tensor tOrO_out = make_tensor_like<Element>(tOrO);
        flash::convert_type_out(tOrO, tOrO_out);
        if constexpr (NeedFP8Permute && !Split) { flash::permute_output_fp8_Vcolmajor(tOrO_out); }

        // Make sure all WGs have finished reading V
        // Technically we don't need this if we're not using smem, but the mainloop makes the assumption that
        // all epilogue threads sync at least once during the epilogue (so that we can start loading Q with
        // cp.async if we need).
        flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        // Step 1: Write O from rmem -> smem
        if constexpr (Use_smem) {
            auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
            auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);
            Tensor taccOrO = smem_thr_copy_O.retile_S(tOrO_out);        // ((Atom,AtomNum), MMA_M, MMA_N)
            Tensor taccOsO = smem_thr_copy_O.partition_D(sO);     // ((Atom,AtomNum),PIPE_M,PIPE_N)
            // Tensor taccOsO = smem_thr_copy_O.partition_D(sO_pi);     // ((Atom,AtomNum),PIPE_M,PIPE_N)
            cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
            if constexpr (Use_TMA_O) {
                cutlass::arch::fence_view_async_shared(); // ensure smem writes are visible to TMA
                cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                    cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            } else {
                flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            }
        } else {
            if constexpr (ArchTag::kMinComputeCapability >= 90) {
                #pragma unroll
                for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                    shared_storage.pipelines.barrier_O.arrive(cta_id);
                }
            }
        }

        flash::SeqlenInfo<Varlen, kBlockM> seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
        bool is_varlen = Varlen && params.cu_seqlens;
        int offset_o = seqlen_info.offset;
        int seqlen_o = seqlen_info.seqlen;
        int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);

        // Step 2: Write LSE from rmem -> gmem
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        // (MMA,MMA_M,MMA_K)
        Tensor taccOcO = thread_mma.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        static_assert(decltype(size<0, 0>(taccOcO))::value == 2);
        static_assert(decltype(size<0, 1>(taccOcO))::value == 2);
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        CUTE_STATIC_ASSERT_V(size(lse) == size(taccOcO_row));                     // MMA_M

        using PackGQA_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, Element>;
        using PackGQApartial_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, ElementPartial>;

        Tensor mLSE = make_tensor(make_gmem_ptr((!is_split ? params.ptr_LSE : params.ptr_LSE_partial) + offset_o * get<0>(!is_split ? params.stride_LSE : params.stride_LSE_partial)),
                                  params.shape_LSE_packed,
                                  !is_split ? params.stride_LSE_packed : params.stride_LSE_partial_packed)(_, bidh, !is_varlen ? bidb : 0, !is_split ? 0 : split_idx);
        // if (thread_idx == 0) { printf("Before LSE write, m_block: %d, bidh: %d, bidb: %d, split_idx: %d, offset_o: %d, seqlen_o: %d\n", m_block, bidh, bidb, split_idx, offset_o, seqlen_o); print(mLSE); printf("\n"); }
        if (!LargeHeadDimV || warp_group_idx == 0) {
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

        // Step 3: Write O from smem -> gmem
        if constexpr (Use_TMA_O) {
            Tensor mO = params.tma_store_O.get_tma_tensor(params.shape_O)(_, _, bidh, bidb, split_idx);
            Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
            auto block_tma_O = params.tma_store_O.get_slice(_0{});
            Tensor tOgO = block_tma_O.partition_D(gO);  // (TMA, TMA_M, TMA_K)
            Tensor tOsO = block_tma_O.partition_S(sO); // (TMA, TMA_M, TMA_K)
            int warp_idx_sync = __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarp, 0);
            if (warp_idx_sync == NumEpilogueThreads / cutlass::NumThreadsPerWarp - 1) {
                cutlass::arch::NamedBarrier::sync(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                  cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                if (cute::elect_one_sync()) {
                    cute::copy(params.tma_store_O, tOsO, tOgO);
                    tma_store_arrive();
                    tma_store_wait<0>();
                    #pragma unroll
                    for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                        shared_storage.pipelines.barrier_O.arrive(cta_id);
                    }
                }
            }
        } else {  // Don't use TMA in Varlen case since we don't want to overwrite the output of another sequence
            if (!is_split) {
                Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});
                Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
                // if (thread_idx == 0) { printf("Before O write, m_block: %d, bidh: %d, bidb: %d, split_idx: %d, offset_o: %d, seqlen_o: %d, mO_addr = %p, addr diff = %d\n", m_block, bidh, bidb, split_idx, offset_o, seqlen_o, mO.data(), reinterpret_cast<int>(&mO(0)) - reinterpret_cast<int>(params.ptr_O)); }
                GmemTiledCopyO gmem_tiled_copy_O;
                auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
                Tensor tOsO = gmem_thr_copy_O.partition_S(sO);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
                // Tensor tOsO = gmem_thr_copy_O.partition_S(sO_pi);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
                Tensor tOrO = make_fragment_like(tOsO);
                cute::copy(gmem_tiled_copy_O, tOsO, tOrO);
                if constexpr (ArchTag::kMinComputeCapability >= 90) {
                    cutlass::arch::fence_view_async_shared(); // ensure smem reads are done before next TMA to smem_v
                    #pragma unroll
                    for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                        shared_storage.pipelines.barrier_O.arrive(cta_id);
                    }
                }
                if constexpr (!PackGQA) {
                    // (BLK_M,BLK_K) -> (blk_m,blk_k)
                    Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
                    Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOsO)));
                    #pragma unroll
                    for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
                    Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
                    // Clear_OOB_K must be false since we don't want to write zeros to gmem
                    flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                        gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
                    );
                } else {
                    // If PackGQA, we split the work of compute O_ptr among threads in the same row
                    PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
                }
            } else {
                Tensor mOpartial = make_tensor(make_gmem_ptr(params.ptr_O_partial + offset_o * get<0>(params.stride_O_partial)), params.shape_O_packed, params.stride_O_partial_packed)(_, _, bidh, !is_varlen ? bidb : 0, split_idx);
                Tensor gOpartial = local_tile(mOpartial, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
                // We already arrived on barrier_O earlier if !Use_smem
                if constexpr (Use_smem) {
                    if constexpr (ArchTag::kMinComputeCapability >= 90) {
                        #pragma unroll
                        for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                            shared_storage.pipelines.barrier_O.arrive(cta_id);
                        }
                    }
                }
                if constexpr (!PackGQA) {
                    static constexpr int kGmemElemsPerStoreDirect = 2;
                    cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementPartial> gmem_copy_direct;
                    // Reshape acc from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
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
    }

    CUTLASS_DEVICE void
    store_tail() {
        // Don't need to do tma_store_wait<0>() here since we already did in @store
    }

    // Write 0 to output and -inf to LSE
    CUTLASS_DEVICE void
    store_zero(
         Params const& params,
         int thread_idx,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord
         ) {
        static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        int num_splits = get<4>(params.shape_O_packed);
        if constexpr (Split && Varlen) {
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16; // first 16 bits are for num_splits
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            split_idx &= 0x0000FFFF;  // Only use the lower 16 bits of split_idx
        }
        bool const is_split = !Split ? false : (!Varlen ? true : num_splits > 1);

        flash::SeqlenInfo<Varlen, kBlockM> seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
        bool const is_varlen = Varlen && params.cu_seqlens;
        int offset_o = seqlen_info.offset;
        int seqlen_o = seqlen_info.seqlen;
        int qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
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
                    int m_idx, h_idx;
                    m_idx = params.qhead_per_khead_divmod.divmod(h_idx, row);
                    // mLSE has shape ((qhead_per_khead, seqlen_q)) and it's unhappy with just 1 "make_coord"
                    mLSE(make_coord(make_coord(h_idx, m_idx))) = -INFINITY;
                }
            }
        }

        // If split, we don't have to write 0 to mOpartial if the mha_combine kernel is used,
        // since it will not use the value of O if LSE is -inf.
        if (!is_split) {
            Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});

            GmemTiledCopyO gmem_tiled_copy_O;
            auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
            Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
            if constexpr (!PackGQA) {
                Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
                #pragma unroll
                for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
                Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
                Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
                Tensor tOrO = make_fragment_like(tOgO);
                cute::clear(tOrO);
                // Clear_OOB_K must be false since we don't want to write zeros to gmem
                flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                    gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
                );
            } else {
                // If PackGQA, we split the work of compute O_ptr among threads in the same row
                using PackGQA_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, Element>;
                Tensor tOrO = make_tensor<Element>(make_shape(Shape<_1, Int<kGmemElemsPerStore>>{}, size<1>(tOcO), size<2>(tOcO)));
                cute::clear(tOrO);
                PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
            }
        }

    }

};

} // namespace flash


''',
'flash.h': r'''

/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cuda.h>
#include <vector>

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Qkv_params {
    using index_t = int64_t;
    // The QKV matrices.
    void *__restrict__ q_ptr;
    void *__restrict__ k_ptr;
    void *__restrict__ v_ptr;

    // The stride between rows of the Q, K and V matrices.
    index_t q_batch_stride;
    index_t k_batch_stride;
    index_t v_batch_stride;
    index_t q_row_stride;
    index_t k_row_stride;
    index_t v_row_stride;
    index_t q_head_stride;
    index_t k_head_stride;
    index_t v_head_stride;
    index_t v_dim_stride;

    // The number of heads.
    int h, h_k;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Flash_fwd_params : public Qkv_params {
    using index_t = int64_t;

    // The O matrix (output).
    void * __restrict__ o_ptr;
    void * __restrict__ oaccum_ptr;

    // The stride between rows of O.
    index_t o_batch_stride;
    index_t o_row_stride;
    index_t o_head_stride;

    // The pointer to the softmax sum.
    void * __restrict__ softmax_lse_ptr;
    void * __restrict__ softmax_lseaccum_ptr;

    // For FP8 scaling
    float * __restrict__ q_descale_ptr;
    float * __restrict__ k_descale_ptr;
    float * __restrict__ v_descale_ptr;
    index_t q_descale_batch_stride;
    index_t q_descale_head_stride;
    index_t k_descale_batch_stride;
    index_t k_descale_head_stride;
    index_t v_descale_batch_stride;
    index_t v_descale_head_stride;

    // The dimensions.
    int b, seqlen_q, seqlen_k, seqlen_knew, d, seqlen_q_rounded, seqlen_k_rounded, d_rounded, rotary_dim;
    int total_q, total_k, total_knew;
    int b_k;  // When having KV cache and with cache_batch_idx, K & V might have larger batch size than Q
    int dv, dv_rounded;  // For the case where V headdim is different from Q/K headdim

    // The scaling factors for the kernel.
    float scale_softmax;
    float softcap;

    // array of length b+1 holding starting offset of each sequence.
    int * __restrict__ cu_seqlens_q;
    int * __restrict__ cu_seqlens_k;
    int * __restrict__ cu_seqlens_knew;
    int * __restrict__ leftpad_k;

    // If provided, the actual length of each q/k sequence.
    int *__restrict__ seqused_q;
    int *__restrict__ seqused_k;

    // The stride between rows of Oaccum.
    index_t oaccum_split_stride;
    index_t oaccum_batch_stride;
    index_t oaccum_row_stride;
    index_t oaccum_head_stride;

    // The stride between rows of LSEaccum.
    index_t lseaccum_split_stride;
    index_t lseaccum_batch_stride;
    index_t lseaccum_head_stride;

    // The K_new and V_new matrices.
    void * __restrict__ knew_ptr;
    void * __restrict__ vnew_ptr;

    // The stride between rows of the Q, K and V matrices.
    index_t knew_batch_stride;
    index_t vnew_batch_stride;
    index_t knew_row_stride;
    index_t vnew_row_stride;
    index_t knew_head_stride;
    index_t vnew_head_stride;

    void *__restrict__ qv_ptr;
    index_t qv_batch_stride;
    index_t qv_row_stride;
    index_t qv_head_stride;

    // The cos and sin matrices for rotary embedding.
    void * __restrict__ rotary_cos_ptr;
    void * __restrict__ rotary_sin_ptr;
    int *__restrict__ seqlens_rotary;

    // The indices to index into the KV cache.
    int * __restrict__ kv_batch_idx;

    // Paged KV cache
    int * __restrict__ page_table;
    index_t page_table_batch_stride;
    int page_size;
    int num_pages;
    bool pagedkv_tma;

    // The dropout probability (probability of keeping an activation).
    float p_dropout;
    // uint32_t p_dropout_in_uint;
    // uint16_t p_dropout_in_uint16_t;
    uint8_t p_dropout_in_uint8_t;

    // Scale factor of 1 / (1 - p_dropout).
    float rp_dropout;

    // Local window size
    int window_size_left, window_size_right;
    int attention_chunk;

    // Pointer to the RNG seed (idx 0) and offset (idx 1).
    uint64_t * rng_state;

    bool is_bf16;
    bool is_fp32;
    bool is_e4m3;
    bool is_causal;
    bool is_local;

    bool is_rotary_interleaved;

    int num_splits;  // For split-KV version
    bool pack_gqa;

    int * __restrict__ tile_count_semaphore;
    int * __restrict__ num_m_blocks_ptr;
    // int * __restrict__ num_n_blocks_ptr;
    int * __restrict__ num_splits_dynamic_ptr;
    int * __restrict__ varlen_batch_idx_ptr; // virtual -> actual
    int * __restrict__ num_nheads_in_l2_ptr;
    bool skip_scheduler_metadata_computation;
    bool varlen_sort_batches;
    int tile_count_semaphore_offset;
    bool head_swizzle;
    bool prepare_varlen_pdl;

    int arch;
    int num_sm;
    bool only_qv;
    
    // Learnable sink
    void *__restrict__ sink_ptr;
    int * __restrict__ sparse_mask_fine;

    // sparse mask
    int sparse_mask_k_block_size;
    int sparse_mask_q_tile_size;
    int sparse_mask_max_k_blocks;

    int sparse_mask_fine_k_stride;
    int sparse_mask_fine_q_stride;

    bool use_sparse_mask;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Flash_bwd_params : public Flash_fwd_params {
    using index_t = int64_t;

    // The dO and dQKV matrices.
    void *__restrict__ do_ptr;
    void *__restrict__ dq_ptr;
    void *__restrict__ dk_ptr;
    void *__restrict__ dv_ptr;

    // To accumulate dQ
    void *__restrict__ dq_accum_ptr;
    void *__restrict__ dk_accum_ptr;
    void *__restrict__ dv_accum_ptr;

    // // To accumulate dK and dV in case we're splitting the bwd along seqlen_q
    // dimension void *__restrict__ dk_accum_ptr; void *__restrict__
    // dv_accum_ptr;

    // The stride between rows of the dO, dQ, dK and dV matrices.
    index_t do_batch_stride;
    index_t do_row_stride;
    index_t do_head_stride;
    index_t dq_batch_stride;
    index_t dk_batch_stride;
    index_t dv_batch_stride;
    index_t dq_row_stride;
    index_t dk_row_stride;
    index_t dv_row_stride;
    index_t dq_head_stride;
    index_t dk_head_stride;
    index_t dv_head_stride;

    // The pointer to the softmax d sum.
    void *__restrict__ dsoftmax_sum;
    void *__restrict__ softmax_lse_log2_ptr;

    int *__restrict__ dq_semaphore;
    int *__restrict__ dk_semaphore;
    int *__restrict__ dv_semaphore;

    bool deterministic;
    index_t dq_accum_split_stride;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA>
void run_mha_fwd_(Flash_fwd_params &params, cudaStream_t stream);
void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl);
template <int Arch, typename T, int kHeadDim, bool Has_softcap>
void run_mha_bwd_(Flash_bwd_params &params, cudaStream_t stream);
template <typename T, typename Tpartial, int kBlockK>
void run_mha_fwd_combine_(Flash_fwd_params &params, cudaStream_t stream, bool enable_pdl);


''',
'flash_fwd_kernel_sm90.h': r'''#ifndef PAL_FUSED_COMBINE
#define PAL_FUSED_COMBINE 0
#endif
#include <cuda_bf16.h>


/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cute/tensor.hpp"

#include <cutlass/cutlass.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/kernel_hardware_info.h>
#include "cutlass/pipeline/pipeline.hpp"

#include "cutlass/arch/grid_dependency_control.h"

#include "seqlen.h"
#include "utils.h"
#include "softmax.h"
#include "tile_scheduler.hpp"

namespace flash {

using namespace cute;

template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class FlashAttnFwdSm90 {

public:

    // Type Aliases
    using CollectiveMainloop = CollectiveMainloop_;
    using CollectiveEpilogue = CollectiveEpilogue_;
    static constexpr bool Is_causal = CollectiveMainloop::Is_causal;
    static constexpr bool Is_local = CollectiveMainloop::Is_local;
    static_assert(CollectiveMainloop::Varlen == CollectiveEpilogue::Varlen);
    static constexpr bool Has_softcap = CollectiveMainloop::Has_softcap;
    static constexpr bool Varlen = CollectiveMainloop::Varlen;
    static constexpr bool Split = CollectiveMainloop::Split;
    static constexpr bool Is_FP8 = CollectiveMainloop::Is_FP8;
    static constexpr bool Transpose_V = CollectiveMainloop::Transpose_V;
    static constexpr bool AppendKV = CollectiveMainloop::AppendKV;
    static constexpr bool HasQv = CollectiveMainloop::HasQv;
    static constexpr bool OnlyQv = CollectiveMainloop::OnlyQv;
    static constexpr bool Use_TMA_Q = CollectiveMainloop::Use_TMA_Q;
    static constexpr bool Use_TMA_KV = CollectiveMainloop::Use_TMA_KV;
    static constexpr bool Use_TMA_O = CollectiveEpilogue::Use_TMA_O;
    static constexpr bool PackGQA = CollectiveMainloop::PackGQA;
    static constexpr int NumProducerThreads = CollectiveMainloop::NumProducerThreads;
    static constexpr bool SameHeadDim = CollectiveMainloop::SameHeadDim;
    static constexpr bool LargeHeadDimV = CollectiveMainloop::LargeHeadDimV;
    static constexpr bool Has_sparse_mask = CollectiveMainloop::Has_sparse_mask;
    static_assert(CollectiveMainloop::LargeHeadDimV == CollectiveEpilogue::LargeHeadDimV);
    using SeqlenInfo_t = typename CollectiveMainloop::SeqlenInfo_t;

    // Mainloop derived types
    using TiledMmaQK = typename CollectiveMainloop::TiledMmaQK;
    using TileShape_MNK = typename CollectiveMainloop::TileShape_MNK;
    using TileShape_MNK_PV = typename CollectiveMainloop::TileShape_MNK_PV;
    using TiledMmaPV = typename CollectiveMainloop::TiledMmaPV;
    using ArchTag = typename CollectiveMainloop::ArchTag;
    using ClusterShape = typename CollectiveMainloop::ClusterShape;
    using MainloopArguments = typename CollectiveMainloop::Arguments;
    using MainloopParams = typename CollectiveMainloop::Params;
    using BarrierQ = std::conditional_t<Use_TMA_Q, cutlass::arch::ClusterTransactionBarrier, cutlass::arch::ClusterBarrier>;
    using SmemLayoutSink = typename CollectiveMainloop::SmemLayoutSink;

    // Epilogue derived types
    using EpilogueArguments = typename CollectiveEpilogue::Arguments;
    using EpilogueParams = typename CollectiveEpilogue::Params;

    static_assert(ArchTag::kMinComputeCapability >= 90);

    using TileScheduler = TileScheduler_;
    using TileSchedulerArguments = typename flash::TileSchedulerArguments;
    using TileSchedulerParams = typename TileScheduler::Params;

    static constexpr uint32_t NumLoadWarpGroups = 1;
    static constexpr uint32_t NumMmaWarpGroups = CUTE_STATIC_V(size(TiledMmaPV{})) / cutlass::NumThreadsPerWarpGroup;
    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMmaPV{})) + (NumLoadWarpGroups * cutlass::NumThreadsPerWarpGroup);
    static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
    static_assert(NumMmaWarpGroups == 1 || NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);

    /// Register requirement for Load and Math WGs
    // If we use cp.async to load K and V, we need more registers for the producer WG.
    static constexpr uint32_t LoadRegisterRequirement = (NumMmaWarpGroups == 1 ? 56 : (NumMmaWarpGroups == 2 ? ((Use_TMA_KV) ? 24 : 40) : 32));
    static constexpr uint32_t MmaRegisterRequirement = (NumMmaWarpGroups == 1 ? 256 : (NumMmaWarpGroups == 2 ? ((Use_TMA_KV) ? 240 : 232) : 160));
    // If you want to print from the producer warp, you'd need to increase the number of registers
    // Otherwise you'll get CUDA error.
    // static constexpr uint32_t LoadRegisterRequirement = 40;
    // static constexpr uint32_t MmaRegisterRequirement = NumMmaWarpGroups == 2 ? 232 : 152;

    // Kernel level shared memory storage
    // We overlap the shared memory for the mainloop and epilogue. However, we only want smem_o to overlap with smem_v
    // and nothing else, so we'll pad in case sizeof(smem_o) > sizeof(smem_v).
    static constexpr int mainloop_smem_padding_ = int(sizeof(typename CollectiveEpilogue::TensorStorage)) - int(sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v)));
    static constexpr int mainloop_smem_padding = mainloop_smem_padding_ < 0 ? 0 : mainloop_smem_padding_;
    struct SharedStorage {
        struct TensorStorage : cute::aligned_struct<128, _1> {
            union {
                struct {
                    cute::array<uint32_t, mainloop_smem_padding / sizeof(uint32_t)> padding_;
                    typename CollectiveMainloop::TensorStorage mainloop;
                };
                // We want smem_o to line up with the start of smem_v
                typename CollectiveEpilogue::TensorStorage epilogue;
            };
        } tensors;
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
            alignas(16) typename CollectiveMainloop::MainloopPipelineMask::SharedStorage pipeline_mask;
        } pipelines;

    };

    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    // Device side arguments
    struct Arguments {
        MainloopArguments mainloop{};
        EpilogueArguments epilogue{};
        cutlass::KernelHardwareInfo hw_info{};
        TileSchedulerArguments scheduler{};
    };

    // Kernel entry point API
    struct Params {
        MainloopParams mainloop{};
        EpilogueParams epilogue{};
        cutlass::KernelHardwareInfo hw_info{};
        TileSchedulerParams scheduler{};
    };

    //
    // Methods
    //

    // Convert to underlying arguments. In this case, a simple copy for the aliased type.
    static
    Params
    to_underlying_arguments(Arguments const& args) {
        CUTLASS_TRACE_HOST("to_underlying_arguments():");

        // Get SM count if needed, otherwise use user supplied SM count
        int sm_count = args.hw_info.sm_count;
        if (sm_count <= 0) {
            CUTLASS_TRACE_HOST("  WARNING: Arguments do not include a valid SM count.\n"
                "  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
            sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
        }

        CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);

        cutlass::KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};
        return {
            CollectiveMainloop::to_underlying_arguments(args.mainloop),
            CollectiveEpilogue::to_underlying_arguments(args.epilogue),
            hw_info,
            TileScheduler::to_underlying_arguments(args.scheduler)
        };
    }

    // Computes the kernel launch grid shape based on runtime parameters
    static dim3
    get_grid_shape(Params const& params) {
        return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.sm_count);
    }

    static dim3
    get_block_shape() {
        return dim3(MaxThreadsPerBlock, 1, 1);
    }


#if PAL_FUSED_COMBINE
    // Last-arriving split CTA of a (m_block, kv head, batch) tile merges every split's partial O / LSE (L2, ld.cg)
    // into the final BF16 O: no separate combine kernel. The per-tile counter self-resets for the next call.
    template <typename BlockCoord>
    CUTLASS_DEVICE void pal_fused_combine(Params const& params, BlockCoord const& block_coord, int thread_idx) {
        static constexpr int kNumMma = NumMmaWarpGroups * cutlass::NumThreadsPerWarpGroup;
        static constexpr int kBM = get<0>(TileShape_MNK_PV{});
        auto [m_block, bidh, bidb, split_raw] = block_coord;
        int const ns = int(uint32_t(split_raw) >> 16);
        if (ns <= 1) { return; }
        __shared__ int pal_last;
        __threadfence();
        cutlass::arch::NamedBarrier::sync(kNumMma, static_cast<uint32_t>(FwdNamedBarriers::AppendKV));
        if (thread_idx == 0) {
            int const tile = (int(blockIdx.z) * (int(gridDim.y) / ns) + bidh) * int(gridDim.x) + int(blockIdx.x);
            int* sem = params.scheduler.semaphore;
            int const old = atomicAdd(sem + tile, 1);
            pal_last = old == ns - 1;
            if (old == ns - 1) { sem[tile] = 0; }
        }
        cutlass::arch::NamedBarrier::sync(kNumMma, static_cast<uint32_t>(FwdNamedBarriers::AppendKV));
        if (!pal_last) { return; }
        __threadfence();
        auto const& ep = params.epilogue;
        int const qhead = ep.qhead_per_khead_divmod.divisor;
        int const offset = ep.cu_seqlens ? ep.cu_seqlens[bidb] : 0;
        int const seqlen = ep.cu_seqlens ? ep.cu_seqlens[bidb + 1] - offset : int(get<0>(ep.shape_O));
        int const rows = seqlen * qhead;
        int64_t const o_row = get<0>(ep.stride_O), o_head = get<2>(ep.stride_O);
        int64_t const p_row = get<0>(ep.stride_O_partial), p_head = get<2>(ep.stride_O_partial), p_split = get<4>(ep.stride_O_partial);
        int64_t const l_head = get<1>(ep.stride_LSE_partial), l_split = get<3>(ep.stride_LSE_partial);
        for (int idx = thread_idx; idx < kBM * 16; idx += kNumMma) {
            int const r = idx >> 4, c = (idx & 15) * 4;
            int const pr = m_block * kBM + r;
            if (pr >= rows) { continue; }
            int const t = offset + pr / qhead, h = bidh * qhead + pr % qhead;
            float lmax = -INFINITY;
            for (int s = 0; s < ns; ++s) { lmax = fmaxf(lmax, __ldcg(ep.ptr_LSE_partial + s * l_split + h * l_head + t)); }
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, den = 0.f;
            if (lmax != -INFINITY) {
                for (int s = 0; s < ns; ++s) {
                    float const w = __expf(__ldcg(ep.ptr_LSE_partial + s * l_split + h * l_head + t) - lmax);
                    float4 const x = __ldcg(reinterpret_cast<float4 const*>(ep.ptr_O_partial + s * p_split + h * p_head + t * p_row + c));
                    a0 += w * x.x; a1 += w * x.y; a2 += w * x.z; a3 += w * x.w; den += w;
                }
            }
            float const inv = den > 0.f ? 1.f / den : 0.f;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(ep.ptr_O) + t * o_row + h * o_head + c);
            o2[0] = __floats2bfloat162_rn(a0 * inv, a1 * inv);
            o2[1] = __floats2bfloat162_rn(a2 * inv, a3 * inv);
        }
    }
#endif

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
        using MainloopPipelineMask = typename CollectiveMainloop::MainloopPipelineMask;
        using PipelineState = typename CollectiveMainloop::PipelineState;
        using PipelineParamsK = typename MainloopPipelineK::Params;
        using PipelineParamsV = typename MainloopPipelineV::Params;
        using PipelineParamsVt = typename MainloopPipelineVt::Params;
        using PipelineParamsKVNew = typename MainloopPipelineKVNew::Params;
        using PipelineParamsMask = typename MainloopPipelineMask::Params;

        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

        int const lane_predicate = cute::elect_one_sync();
        int const warp_idx = cutlass::canonical_warp_idx_sync();

        // Issue Tma Descriptor Prefetch from a single thread
        if (warp_idx == 0 && lane_predicate) {
            CollectiveMainloop::prefetch_tma_descriptors(params.mainloop);
            CollectiveEpilogue::prefetch_tma_descriptors(params.epilogue);
        }

        // Obtain warp index
        int const warp_group_thread_idx = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
        int warp_group_idx = cutlass::canonical_warp_group_idx();

        if (warp_idx == 0 && lane_predicate) {
            shared_storage.pipelines.barrier_Q.init(Use_TMA_Q ? 1 : NumProducerThreads /*numThreads*/);
            if constexpr (HasQv) {
                shared_storage.pipelines.barrier_Qv.init(Use_TMA_Q ? 1 : NumProducerThreads /*numThreads*/);
            }
            shared_storage.pipelines.barrier_O.init(size(ClusterShape{}) * (Use_TMA_O ? 1 : NumMmaThreads) /*numThreads*/);
        }

        // We're counting on pipeline_k to call cutlass::arch::fence_barrier_init();
        PipelineParamsK pipeline_params_k;
        pipeline_params_k.role = warp_group_idx == 0
            ? MainloopPipelineK::ThreadCategory::Producer
            : MainloopPipelineK::ThreadCategory::Consumer;
        if constexpr (Use_TMA_KV) {
            pipeline_params_k.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
            pipeline_params_k.is_leader = warp_group_thread_idx == 0;
            pipeline_params_k.num_consumers = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
        } else {
            pipeline_params_k.consumer_arv_count = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
            pipeline_params_k.producer_arv_count = NumProducerThreads;
        }

        // mask pipeline params: TMA path uses transaction_bytes, cp.async path uses arv_count
        PipelineParamsMask pipeline_params_mask;
        pipeline_params_mask.role = warp_group_idx == 0
            ? MainloopPipelineMask::ThreadCategory::Producer
            : MainloopPipelineMask::ThreadCategory::Consumer;
        if constexpr (CollectiveMainloop::Use_TMA_Mask) {
            pipeline_params_mask.transaction_bytes = CollectiveMainloop::TmaTransactionBytesMask;
            pipeline_params_mask.is_leader = warp_group_thread_idx == 0;
            pipeline_params_mask.num_consumers = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
        } else {
            pipeline_params_mask.consumer_arv_count = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
            pipeline_params_mask.producer_arv_count = NumProducerThreads;
        }

        static_assert(is_same_v<PipelineParamsK, PipelineParamsVt>);
        PipelineParamsVt pipeline_params_vt = pipeline_params_k;
        if constexpr (Use_TMA_KV && !SameHeadDim) {
            pipeline_params_vt.transaction_bytes = CollectiveMainloop::TmaTransactionBytesV;
            if constexpr (LargeHeadDimV) { pipeline_params_vt.num_consumers = NumMmaThreads; }
        } else {
            if constexpr (LargeHeadDimV) { pipeline_params_vt.consumer_arv_count = NumMmaThreads; }
        }

        MainloopPipelineK pipeline_k = [&] {
            if constexpr (Use_TMA_KV) {
                return MainloopPipelineK(shared_storage.pipelines.pipeline_k, pipeline_params_k, ClusterShape{});
            } else {
                return MainloopPipelineK(shared_storage.pipelines.pipeline_k, pipeline_params_k);
            }
        }();
        MainloopPipelineMask pipeline_mask = [&] {
            if constexpr (CollectiveMainloop::Use_TMA_Mask) {
                return MainloopPipelineMask(shared_storage.pipelines.pipeline_mask, pipeline_params_mask, ClusterShape{});
            } else {
                return MainloopPipelineMask(shared_storage.pipelines.pipeline_mask, pipeline_params_mask);
            }
        }();
        // MainloopPipelineV pipeline_v(shared_storage.pipelines.pipeline_v, pipeline_params_v, ClusterShape{});
        MainloopPipelineV pipeline_v = [&] {
            if constexpr (!Transpose_V) {
                static_assert(is_same_v<PipelineParamsK, PipelineParamsV>);
                if constexpr (Use_TMA_KV) {
                    return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_vt, ClusterShape{});
                } else {
                    return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_vt);
                }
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
        // If we need to transpose V (e.g. FP8 and V is row-major), we use pipeline_vt for the TMA, then
        // the producer WG will read from pipeline_vt and write to pipeline_v.
        // If we don't need to transpose V, we use pipeline_v for the TMA, and pipeline_vt won't be used.
        // Technically for pipeline_params_vt, warp0 of WG0 is the producer and all of WG0 are consumers.
        // However, the thread role isn't used in the pipeline implementation.
        MainloopPipelineVt pipeline_vt = [&] {
            if constexpr (Use_TMA_KV) {
                pipeline_params_vt.num_consumers = NumProducerThreads; // TMA_V is only consumed by the producer WG
                return MainloopPipelineVt(shared_storage.pipelines.pipeline_vt, pipeline_params_vt, ClusterShape{});
            } else {
                pipeline_params_vt.consumer_arv_count = NumProducerThreads; // TMA_V is only consumed by the producer WG
                return MainloopPipelineVt(shared_storage.pipelines.pipeline_vt, pipeline_params_vt);
            }
        }();

        PipelineParamsKVNew pipeline_params_kv_new;
        pipeline_params_kv_new.role = warp_group_idx == 0
            ? MainloopPipelineKVNew::ThreadCategory::Producer
            : MainloopPipelineKVNew::ThreadCategory::Consumer;
        pipeline_params_kv_new.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
        pipeline_params_kv_new.is_leader = warp_group_thread_idx == 0;
        pipeline_params_kv_new.num_consumers = NumMmaThreads;
        auto pipeline_k_new = cute::conditional_return<AppendKV>(MainloopPipelineKVNew(shared_storage.pipelines.pipeline_k_new, pipeline_params_kv_new, ClusterShape{}), nullptr);
        if constexpr (!SameHeadDim) {
            pipeline_params_kv_new.transaction_bytes = CollectiveMainloop::TmaTransactionBytesV;
        }
        auto pipeline_v_new = cute::conditional_return<AppendKV>(MainloopPipelineKVNew(shared_storage.pipelines.pipeline_v_new, pipeline_params_kv_new, ClusterShape{}), nullptr);

        CollectiveMainloop mainloop;
        CollectiveEpilogue epilogue;

        // Load sinks [H_q] to smem
        const bool has_sink = params.mainloop.ptr_sink != nullptr;
        const int num_heads = get<2>(params.mainloop.shape_Q);
        Tensor gSink = make_tensor(make_gmem_ptr(params.mainloop.ptr_sink), make_shape(num_heads));
        Tensor sSink = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_sink.data()), SmemLayoutSink{});
        if (has_sink) {
            #pragma unroll
            for (int i = threadIdx.x; i < num_heads; i += blockDim.x) {
                sSink(i) = gSink(i);
            }
        }

        // We need this to guarantee that the Pipeline init is visible to all producers and consumer blocks in the Cluster
        if constexpr (size(ClusterShape{}) > 1) {
            cute::cluster_arrive_relaxed();
            cute::cluster_wait();
        } else {
            __syncthreads();
        }

        TileScheduler scheduler(reinterpret_cast<typename TileScheduler::SharedStorage*>(&shared_storage.pipelines.smem_scheduler));

        if (warp_group_idx == 0) {  // Producer
            cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();

            // The pipelines for AppendKV and main attention are different, since e.g. main attention
            // might use cp.async to load KV (if PagedKVNonTMA) while AppendKV always uses TMA to load
            // KV_new. Since the pipeline states are different, we have to manually sync to make
            // sure the two pipelines don't race when accessing smem_k and smem_v.
            PipelineState smem_pipe_write = cutlass::make_producer_start_state<MainloopPipelineK>();
            PipelineState smem_pipe_write_new = cutlass::make_producer_start_state<MainloopPipelineKVNew>();
            int work_idx = 0;
            int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
            static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
            if constexpr (SingleProducerWarp) {
                if (warp_idx_in_warpgroup != 0) { return; }
            }
            if (!SingleProducerWarp && warp_idx_in_warpgroup != 0) { scheduler.init_consumer(); }

            cutlass::arch::wait_on_dependent_grids();

            // Load Q, K, V
            for (auto work_tile_info = SingleProducerWarp || warp_idx_in_warpgroup == 0 ? scheduler.template get_initial_work</*IsProducerWarp=*/true>(params.scheduler) : scheduler.template get_initial_work</*IsProducerWarp=*/false>(params.scheduler);
                 work_tile_info.is_valid(params.scheduler);
                 work_tile_info = SingleProducerWarp || warp_idx_in_warpgroup == 0 ? scheduler.template get_next_work</*IsProducerWarp=*/true>(params.scheduler, work_tile_info) : scheduler.template get_next_work</*IsProducerWarp=*/false>(params.scheduler, work_tile_info)) {

                auto block_coord = work_tile_info.get_block_coord(params.scheduler);
                SeqlenInfo_t seqlen_info{
                    get<2>(block_coord) /*bidb*/,
                    get<0>(params.mainloop.shape_Q),
                    !params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
                    get<0>(params.mainloop.shape_K_new),
                    params.mainloop.cu_seqlens_q, params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new,
                    params.mainloop.seqused_q, params.mainloop.seqused_k, params.mainloop.leftpad_k,
                    params.mainloop.seqlens_rotary
                };
                if constexpr (AppendKV) {
                    bool tile_new_valid = mainloop.load_kv_new(
                        params.mainloop, pipeline_k_new, pipeline_v_new,
                        smem_pipe_write_new, shared_storage, seqlen_info, block_coord, work_idx);
                    if (tile_new_valid) {
                        // if (threadIdx.x == 0) { printf("Producer: Before sync\n"); }
                        cutlass::arch::NamedBarrier::sync(NumMmaThreads + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::AppendKV) /*id*/);
                        // if (threadIdx.x == 0) { printf("Producer: After sync\n"); }
                    }
                }
                auto scheduler_prefetch = [&scheduler, &params, &work_tile_info]() {
                    scheduler.prefetch_next_work(params.scheduler, work_tile_info);
                };
                // pipeline_vt won't be used if we don't need to transpose V.
                mainloop.load(params.mainloop, pipeline_k, pipeline_v, pipeline_vt, pipeline_mask, smem_pipe_write,
                                         shared_storage, scheduler_prefetch, seqlen_info, block_coord, work_idx);
            }
            mainloop.load_tail(pipeline_k, pipeline_v, pipeline_vt, pipeline_mask, smem_pipe_write, shared_storage, work_idx);
        } else {  // Consumer
            cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();

            // Initialize matmul objects.
            TiledMmaPV tiled_mma_pv;

            PipelineState smem_pipe_read;
            PipelineState smem_pipe_read_new;
            // We don't need separate variables smem_pipe_release_k and smem_pipe_release_v
            // (like in Cutlass's gemm) because the read and release pipeline states are always the same.

            scheduler.init_consumer();
            mainloop.mma_init();

            int work_idx = 0;
            CUTLASS_PRAGMA_NO_UNROLL
            for (auto work_tile_info = scheduler.template get_initial_work</*IsProducerWarp=*/false>(params.scheduler);
                 work_tile_info.is_valid(params.scheduler);
                 // get_next_work will be called before the epilogue
                 ) {
                auto block_coord = work_tile_info.get_block_coord(params.scheduler);
                int const bidb = get<2>(block_coord);
                SeqlenInfo_t seqlen_info{
                    bidb,
                    get<0>(params.mainloop.shape_Q),
                    !params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
                    get<0>(params.mainloop.shape_K_new),
                    params.mainloop.cu_seqlens_q, params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new,
                    params.mainloop.seqused_q, params.mainloop.seqused_k, params.mainloop.leftpad_k,
                    params.mainloop.seqlens_rotary
                };
                if constexpr (AppendKV) {
                    bool tile_new_valid = mainloop.store_kv_new(
                        params.mainloop, pipeline_k_new, pipeline_v_new, smem_pipe_read_new,
                        threadIdx.x - MmaThreadOffset, shared_storage, seqlen_info, block_coord);
                    if (tile_new_valid) {
                        // if (threadIdx.x == 128) { printf("Consumer: Before sync\n"); }
                        // We need this sync so that the gmem write from the consumers is visible to the producer
                        // that might do TMA read after that.
                        asm volatile ("fence.proxy.async.global;");
                        cutlass::arch::NamedBarrier::arrive(NumMmaThreads + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::AppendKV) /*id*/);
                        // arrive is enough, we don't need sync. The producer will sync, which means
                        // after that sync we're guaranteed that the AppendKV pipeline have finished
                        // loading and consumer smem_k and smem_v.
                        // if (threadIdx.x == 128) { printf("Consumer: After sync\n"); }
                    }
                }
                // If there's tanh softcap, the scaling will be done before tanh.
                float softmax_scale_log2 = params.mainloop.softmax_scale_log2;
                if constexpr (Is_FP8 && !Has_softcap) {
                    int const bidh = get<1>(block_coord);
                    int const bidh_kv = !PackGQA ? params.mainloop.qhead_per_khead_divmod.divide(bidh) : bidh;
                    float const q_descale = params.mainloop.ptr_q_descale == nullptr ? 1.0f : params.mainloop.ptr_q_descale[bidb * get<0>(params.mainloop.stride_q_descale) + bidh_kv * get<1>(params.mainloop.stride_q_descale)];
                    float const k_descale = params.mainloop.ptr_k_descale == nullptr ? 1.0f : params.mainloop.ptr_k_descale[bidb * get<0>(params.mainloop.stride_k_descale) + bidh_kv * get<1>(params.mainloop.stride_k_descale)];
                    softmax_scale_log2 *= q_descale * k_descale;
                }
                
                flash::Softmax<!LargeHeadDimV ? 2 * (2 * kBlockM / NumMmaThreads) : 2, /*Max_offset=*/!Is_FP8 ? 0 : 8> softmax(softmax_scale_log2);

                if (has_sink) {
                    int const split_idx = get<3>(block_coord);
                    if (!Split || (split_idx & 0x0000FFFF) == 0) {
                        int const bidh = get<1>(block_coord);
                        if (!PackGQA) {
                            softmax.template set_row_sink</*Is_packGQA=*/PackGQA>(sSink, bidh);
                        } {
                            int const m_block = get<0>(block_coord);
                            int const qhead_per_khead = params.mainloop.qhead_per_khead_divmod.divisor;
                            TiledMmaQK tiled_mma_qk;
                            auto thread_mma_qk = tiled_mma_qk.get_thread_slice(threadIdx.x - MmaThreadOffset);
                            Tensor coord_S = cute::make_identity_tensor(select<0, 1>(TileShape_MNK{}));
                            Tensor tCoord_S = thread_mma_qk.partition_C(coord_S);
                            auto tCoord_rowcol = make_tensor(
                                tCoord_S.data(),
                                flash::convert_layout_acc_rowcol</*Transposed=*/false>(tCoord_S.layout())
                            );
                            const int row_start = m_block * kBlockM + get<0>(tCoord_rowcol(_0{}, _0{}));
                            const int row_step = get<0>(tCoord_rowcol(_1{}, _0{})) - get<0>(tCoord_rowcol(_0{}, _0{}));
                            softmax.template set_row_sink</*Is_packGQA=*/PackGQA>(sSink, bidh, qhead_per_khead, row_start, row_step);
                        }
                    }
                }

                // Attention output (GEMM-II) accumulator.
                Tensor tOrO = partition_fragment_C(tiled_mma_pv, select<0, 1>(TileShape_MNK_PV{}));
                bool tile_valid;
                if constexpr (!LargeHeadDimV) {
                    tile_valid = mainloop.mma(
                        params.mainloop, pipeline_k, pipeline_v, pipeline_mask, smem_pipe_read,
                        tOrO, softmax, threadIdx.x - MmaThreadOffset, work_idx, seqlen_info, block_coord, shared_storage);
                } else {  // mma_pv might not compile if !LargeHeadDimV
                    if (warp_group_idx == 1) {
                        tile_valid = mainloop.mma(
                            params.mainloop, pipeline_k, pipeline_v, pipeline_mask, smem_pipe_read,
                            tOrO, softmax, threadIdx.x - MmaThreadOffset, work_idx, seqlen_info, block_coord, shared_storage);
                    } else {
                        tile_valid = mainloop.mma_pv(
                            params.mainloop, pipeline_v, smem_pipe_read,
                            tOrO, softmax, threadIdx.x - MmaThreadOffset, seqlen_info, block_coord, shared_storage);
                    }
                }
                // Do this here before the epilogue so that the next tile is ready to go.
                work_tile_info = scheduler.template get_next_work</*IsProducerWarp=*/false>(params.scheduler, work_tile_info);
                if constexpr (Split && Varlen) {
                    if (!work_tile_info.is_valid(params.scheduler)) {  // Last tile
                        cutlass::arch::launch_dependent_grids();
                    }
                }
                if (tile_valid) {
                    // if (threadIdx.x == 128) { printf("Before epilogue, bid.x = %d, bid.y = %d, bid.z = %d, m_block = %d, bidb = %d, split_idx = %d\n", blockIdx.x, blockIdx.y, blockIdx.z, m_block, bidb, split_idx); }
                    epilogue.store(params.epilogue, tOrO, softmax.row_sum, shared_storage, tiled_mma_pv,
                                   threadIdx.x - MmaThreadOffset, block_coord);
                } else {
                    // Write 0 to gO and -inf to gLSE.
                    epilogue.store_zero(params.epilogue, threadIdx.x - MmaThreadOffset, block_coord);
                }
#if PAL_FUSED_COMBINE
                if constexpr (Split) { pal_fused_combine(params, block_coord, threadIdx.x - MmaThreadOffset); }
#endif
            }
            epilogue.store_tail();
        }

    }

};

} // namespace flash


''',
'mainloop_fwd_sm90_tma_gmma_ws.hpp': r'''#ifndef PAL_SCHED
#define PAL_SCHED 1
#endif
#ifndef PAL_TREE
#define PAL_TREE 0
#endif
#ifndef PAL_STAGES
#define PAL_STAGES 2
#endif
#ifndef PAL_LAZY
#define PAL_LAZY 0
#endif
#ifndef PAL_TAU
#define PAL_TAU 0.75
#endif
#ifndef PAL_BLOCKN
#define PAL_BLOCKN 160
#endif
#ifndef PAL_BLOCKM
#define PAL_BLOCKM 192
#endif
#ifndef PAL_NOMAX
#define PAL_NOMAX 0
#endif
#ifndef PAL_PTPF
#define PAL_PTPF 0
#endif
#ifndef PAL_POLY
#define PAL_POLY 0
#endif


/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include "cutlass/pipeline/pipeline.hpp"

#include "cute/tensor.hpp"

#include "cutlass/gemm/collective/builders/sm90_common.inl"

#include "named_barrier.hpp"
#include "seqlen.h"
#include "block.h"
#include "mask.h"
#include "pack_gqa.h"
#include "paged_kv.h"
#include "rotary.h"
#include "utils.h"
#include "sm90_pipeline_no_cluster.hpp"

namespace flash {

using namespace cute;

template <int Stages, class ClusterShape_, class TileShape_MNK_, int kHeadDimV, class Element_, class ElementAccum_, class ArchTag_,
        bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool PagedKVNonTMA_, bool AppendKV_, bool HasQv_, bool OnlyQv_,
        bool MmaPV_is_RS, bool IntraWGOverlap, bool PackGQA_, bool Split_, bool V_colmajor_, class ElementSink_, bool Has_sparse_mask_=false, int kBlockH_=1>
struct CollectiveMainloopFwdSm90 {

    static constexpr int kStages = Stages;
    using ClusterShape = ClusterShape_;
    using TileShape_MNK = TileShape_MNK_;
    using TileShape_MNK_PV = Shape<decltype(get<0>(TileShape_MNK{})), Int<kHeadDimV>, decltype(get<1>(TileShape_MNK{}))>;
    using TileShape_MNK_QV = Shape<decltype(get<0>(TileShape_MNK{})), decltype(get<1>(TileShape_MNK{})), Int<kHeadDimV>>;
    using Element = Element_;
    using ElementAccum = ElementAccum_;
    using ElementSink = ElementSink_;
    using ArchTag = ArchTag_;
    static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;;
    static constexpr bool Is_causal = Is_causal_;
    static constexpr bool Is_local = Is_local_;
    static constexpr bool Has_softcap = Has_softcap_;
    static constexpr bool Varlen = Varlen_;
    static constexpr bool PagedKVNonTMA = PagedKVNonTMA_;
    static constexpr bool AppendKV = AppendKV_;
    static constexpr bool HasQv = HasQv_;
    static constexpr bool OnlyQv = OnlyQv_;
    static constexpr bool PackGQA = PackGQA_;
    static constexpr bool PackGQA_TMA = PackGQA && kBlockH_ > 1;
    static constexpr bool Split = Split_;
    static constexpr bool V_colmajor = V_colmajor_;
    static constexpr bool Has_sparse_mask = Has_sparse_mask_;
    static constexpr bool Transpose_V = Is_FP8 && !V_colmajor;
    static constexpr bool Use_TMA_Q = !PackGQA || PackGQA_TMA;
    static constexpr bool Use_TMA_KV = !PagedKVNonTMA;
    static_assert(Use_TMA_KV || CUTE_STATIC_V(size(ClusterShape{})) == 1, "If not using TMA for KV, ClusterShape must be 1");
    static_assert(Use_TMA_KV || !V_colmajor, "If not using TMA for KV, V_colmajor is not supported");
    static constexpr bool SameHeadDim = get<2>(TileShape_MNK{}) == kHeadDimV;
    static constexpr bool LargeHeadDimV = kHeadDimV > 256;
    static_assert(!OnlyQv || HasQv, "OnlyQv requires HasQv");

    static_assert(ArchTag::kMinComputeCapability >= 90);

    static constexpr cute::GMMA::Major MmaMajorV = !Is_FP8 && !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;
    static constexpr cute::GMMA::Major TmaMajorV = !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;

    static constexpr int kBlockM = get<0>(TileShape_MNK{});
    static constexpr int kBlockN = get<1>(TileShape_MNK{});
    static constexpr int kHeadDim = get<2>(TileShape_MNK{});
    static constexpr int kBlockH = kBlockH_;
    static constexpr int kNumInt32PerBlock = (kBlockN + 31) / 32;

    using SeqlenInfo_t = flash::SeqlenInfoQKNewK<Varlen, AppendKV>;
    using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local, PackGQA, Split>;

    static_assert(!LargeHeadDimV || kHeadDimV % 256 == 0);
    static_assert(!LargeHeadDimV || kBlockM <= 64, "kBlockM must be 64 or less for large Headdim_V");
    static_assert(!LargeHeadDimV || !MmaPV_is_RS, "MmaPV must be SS for large Headdim_V");

    // Register bandwidth is actually a bottleneck so we don't want Q to be in registers.
    // Leaving this option here for reference.
    static constexpr bool MmaQK_is_RS = false;
    // We can have MmaPV with P in smem in rmem to reduce register pressure at the cost of more smem.
    static_assert(!(!MmaPV_is_RS && Is_FP8), "MmaPV must be RS if FP8");
    static_assert(!(!MmaPV_is_RS && Transpose_V), "MmaPV must be RS if Transpose_V");

    // Slightly faster in this case to have WG1 use RS instead of SS to avoid waiting for the P smem write
    static constexpr bool MmaPV_use_RS_WG1 = !MmaPV_is_RS && kHeadDim == 64 && kHeadDimV == 512;

    using AtomLayoutQK = Layout<Shape<Int<kBlockM / 64>, _1, _1>>;
    using TiledMmaQK = decltype(cute::make_tiled_mma(
        std::conditional_t<
            !MmaQK_is_RS,
            decltype(cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK>()),
            decltype(cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK>())
        >{},
        AtomLayoutQK{}));
    using AtomLayoutPV = std::conditional_t<
        !LargeHeadDimV,
        AtomLayoutQK,
        Layout<Shape<_1, Int<kHeadDimV / 256>, _1>>
    >;
    using TiledMmaPV = decltype(cute::make_tiled_mma(
        std::conditional_t<
            !MmaPV_is_RS,
            decltype(cute::GMMA::ss_op_selector<Element, Element, ElementAccum,
                     TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>()),
            decltype(cute::GMMA::rs_op_selector<Element, Element, ElementAccum,
                     TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>())
        >{},
        AtomLayoutPV{}));
    using TiledMmaQV = decltype(cute::make_tiled_mma(
        cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK_QV>(),
        AtomLayoutQK{}));
    // For hdim64,512, WG1 can use RS but WG2 must use SS
    using TiledMmaPV_RS = decltype(cute::make_tiled_mma(
        cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>(),
        AtomLayoutPV{}));

    static constexpr int NumMmaThreadsQK = size(TiledMmaQK{});
    static constexpr int NumMmaThreads = size(TiledMmaPV{});
    static constexpr int NumProducerThreads = !Transpose_V && Use_TMA_KV && Use_TMA_Q ? cutlass::NumThreadsPerWarp : cutlass::NumThreadsPerWarpGroup;
    static_assert(NumMmaThreadsQK % cutlass::NumThreadsPerWarpGroup == 0);
    static_assert(NumMmaThreads % cutlass::NumThreadsPerWarpGroup == 0);
    static constexpr int NumMmaWarpGroups = NumMmaThreads / cutlass::NumThreadsPerWarpGroup;
    static_assert(NumMmaWarpGroups == 1 || NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);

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

    using SmemLayoutAtomVtMma = decltype(cutlass::gemm::collective::detail::ss_smem_selector<MmaMajorV, Element,
                                         Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
    using SmemLayoutVtMma = decltype(tile_to_shape(
        SmemLayoutAtomVtMma{},
        make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
        std::conditional_t<MmaMajorV == GMMA::Major::K, cute::Step<_1, _2, _3>, cute::Step<_2, _1, _3>>{}));

    using SmemLayoutAtomQv = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK_QV{})), decltype(cute::get<2>(TileShape_MNK_QV{}))>());
    using SmemLayoutQv = decltype(tile_to_shape(SmemLayoutAtomQv{}, select<0, 2>(TileShape_MNK_QV{})));
    using SmemLayoutAtomVMmaQV = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<1>(TileShape_MNK_QV{})), decltype(cute::get<2>(TileShape_MNK_QV{}))>());
    using SmemLayoutVMmaQV = decltype(tile_to_shape(
        SmemLayoutAtomVMmaQV{},
        make_shape(shape<1>(TileShape_MNK_QV{}), Int<kHeadDimV>{}, Int<kStages>{})));
    static_assert(CUTE_STATIC_V(size(SmemLayoutVMmaQV{})) == size(SmemLayoutVtMma{}));

    // Only used if we're using cp.async to load V
    using SmemLayoutAtomVCpAsync = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<1>(TileShape_MNK{})), Int<kHeadDimV>>());
    using SmemLayoutVCpAsync = decltype(tile_to_shape(
        SmemLayoutAtomVCpAsync{},
        make_shape(shape<1>(TileShape_MNK{}), Int<kHeadDimV>{}, Int<kStages>{})));

    using SmemLayoutAtomP = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<1>(TileShape_MNK{}))>());
    using SmemLayoutP = decltype(tile_to_shape(SmemLayoutAtomP{}, select<0, 1>(TileShape_MNK{})));

    // Only for LargeHeadDimV where WG0 sends WG1 the scales
    using SmemLayoutScale = cute::Layout<cute::Shape<Int<kBlockM>, Int<kStages>>>;

    using SmemCopyAtomP = Copy_Atom<cute::SM90_U32x4_STSM_N, Element>;

    using SmemLayoutSink = Layout<Shape<_64>>;

    // Use LDSM.T and STSM to transpose V in the case of FP8 and V being row-major.
    // For FP16/BF16 we don't do any transposing.
    static_assert(!Transpose_V || (kHeadDimV % 32 == 0 && kBlockN % 32 == 0));
    static constexpr bool kHeadDimV_multiple_64 = kHeadDimV % 64 == 0;
    // Either kHeadDimV is a multiple of 64 (in which case we use a block size of 64 x 32 for the transpose),
    // or we need kBlockN to be a multiple of 64 (in which case we use a block size of 32 x 64 for the transpose).
    static_assert(!Transpose_V || (kHeadDimV_multiple_64 || kBlockN % 64 == 0));
    using LDSM_thread_shape  = std::conditional_t<kHeadDimV_multiple_64, Shape<_32, _4, _1, _1>, Shape<_16, _4, _1, _2>>;
    using LDSM_thread_stride = std::conditional_t<kHeadDimV_multiple_64, Stride<_4, _1, _0, _0>, Stride<_4, _1, _0, _64>>;
    using LDSM_value_shape = Shape<_2, _2, _1, _4>;
    using LDSM_value_stride = Stride<_1, _2, _16, _4>;
    using LDSM_divide_shape = std::conditional_t<kHeadDimV_multiple_64, Shape<_64, _8>, Shape<_32, _8>>;
    using S2RTiledCopyVt = decltype(make_tiled_copy(
        Copy_Atom<SM75_U16x8_LDSM_T, Element>{}, Layout<LDSM_thread_shape, LDSM_thread_stride>{},
        Layout<LDSM_value_shape, LDSM_value_stride>{}));

    using STSM_thread_shape  = std::conditional_t<kHeadDimV_multiple_64, Shape<_8, _4, _4, _1>, Shape<_8, _4, _2, _2>>;
    using STSM_thread_stride = std::conditional_t<kHeadDimV_multiple_64, Stride<_4, _1, _32, _0>, Stride<_4, _1, _32, _64>>;
    using STSM_value_shape = Shape<_1, _4, _2, _2>;
    using STSM_value_stride = Stride<_0, _1, _4, _8>;
    using STSM_divide_shape = Shape<_8, _16>;
    // These will not permute the columns of V (the kHeadDimV dimension) but incur bank conflicts
    // so a little slower (e.g. 1150 TFLOPS for hdim 256 instead of 1200 TFLOPS).
    // Instead we will permute the cols of V, and un-permute the cols of O in the epilogue.
    // using STSM_value_shape = Shape<_2, _4, _1, _2>;
    // using STSM_value_stride = Stride<_4, _1, _0, _8>;
    // using STSM_divide_shape = Shape<_16, _16>;
    using R2STiledCopyV = decltype(make_tiled_copy(
        Copy_Atom<SM90_U32x4_STSM_N, Element>{}, Layout<STSM_thread_shape, STSM_thread_stride>{},
        Layout<STSM_value_shape, STSM_value_stride>{}));

    using GmemTiledCopyQ = cute::SM90_TMA_LOAD;
    using GmemTiledCopyKV = decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<0>(ClusterShape{})));

    // We use CpAsync for K and V if PagedKVNonTMA and AppendKV, since TMA doesn't work there
    static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    // We want each thread to have at least 2 loads in the K direction since in the case of non-interleaved
    // rotary (combining elements at indices 0 and rotary_dim/2, 1 and rotary_dim/2+1, etc), each thread will
    // load twice from the same row.
    static constexpr int kBytePerHalfRow = kHeadDimGCD / 2 * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerHalfRow % 128 == 0 ? 128 : (kBytePerHalfRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(NumMmaThreads % kGmemThreadsPerRow == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRow");
    // We assume threads loading the same row are in the same warp. This is for an optimization in PagedKVNonTMA where
    // these threads share the same page table entry and share the work of computing pointers to paged K and paged V.
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
    using GmemLayoutAtom = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    // If AppendKV, we'll be loading Q for rotary, and we assume divisibility to avoid predication
    static_assert(!AppendKV || kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumMmaThreads / kGmemThreadsPerRow");
    using GmemTiledCopyAppendKV = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per store

    using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideQK = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using StrideV = std::conditional_t<!V_colmajor, StrideQK, cute::Stride<_1, int64_t, int64_t, int64_t>>;
    // ((qhead_per_khead, seqlen_q), d, nheads_kv, batch, num_splits)
    using ShapeQPacked = std::conditional_t<!PackGQA, ShapeQKV, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
    using StrideQPacked = std::conditional_t<!PackGQA, StrideQK, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t>>;
    using ShapePageTable = cute::Shape<int32_t, int32_t>;  // (batch, max_num_pages_per_seq)
    using StridePageTable = cute::Stride<int64_t, _1>;
    using ShapeRotary = cute::Shape<int32_t, int32_t>;  // (seqlen_ro, rotary_dim // 2)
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
        ClusterShape{})); // mcast along M mode for this N load, if any

    using TMA_V = decltype(make_tma_copy(
        GmemTiledCopyKV{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, select<1, 0, 2, 3>(StrideV{})),
        take<0, 2>(SmemLayoutVt{}),
        select<1, 2>(TileShape_MNK_PV{}),
        size<0>(ClusterShape{}))); // mcast along M mode for this N load, if any

    using TMA_Qv_ = decltype(make_tma_copy_A_sm90(
        GmemTiledCopyQ{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
        SmemLayoutQv{},
        TileShape_MNK_QV{},
        ClusterShape{}));
    using TMA_Qv = std::conditional_t<HasQv, TMA_Qv_, std::nullptr_t>;

    // Mask shape: (total_q, max_k_blocks * num_int32_per_block)
    using ShapeMask = cute::Shape<int32_t, int32_t>;
    using StrideMask = cute::Stride<int64_t, _1>;
    // Simple row-major layout for mask in smem: (kBlockM, kNumInt32PerBlock, kStages)
    using SmemLayoutMask = Layout<Shape<Int<kBlockM>, Int<kNumInt32PerBlock>, Int<kStages>>,
                                   Stride<Int<kNumInt32PerBlock>, _1, Int<kBlockM * kNumInt32PerBlock>>>;
    using TMA_Mask_ = decltype(make_tma_copy(
        SM90_TMA_LOAD{},
        make_tensor(make_gmem_ptr(static_cast<int32_t const*>(nullptr)), ShapeMask{}, StrideMask{}),
        take<0, 2>(SmemLayoutMask{}),
        Shape<Int<kBlockM>, Int<kNumInt32PerBlock>>{},
        _1{}));
    using TMA_Mask = std::conditional_t<Has_sparse_mask && Use_TMA_KV, TMA_Mask_, std::nullptr_t>;

    // Set the bytes transferred in this TMA transaction (may involve multiple issues)
    static constexpr uint32_t TmaTransactionBytesQ = static_cast<uint32_t>(size(SmemLayoutQ{}) * cutlass::sizeof_bits_v<Element> / 8);
    static constexpr uint32_t TmaTransactionBytesK = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutK{})) * cutlass::sizeof_bits_v<Element> / 8);
    static constexpr uint32_t TmaTransactionBytesV = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutVt{})) * cutlass::sizeof_bits_v<Element> / 8);
    static constexpr uint32_t TmaTransactionBytesQv = static_cast<uint32_t>(size(SmemLayoutQv{}) * cutlass::sizeof_bits_v<Element> / 8);
    static constexpr uint32_t TmaTransactionBytesMask = static_cast<uint32_t>(kBlockM * kNumInt32PerBlock * sizeof(int));

    // Whether to use TMA for loading mask (same condition as K/V TMA)
    static constexpr bool Use_TMA_Mask = Use_TMA_KV && Has_sparse_mask;

    using PipelineTmaAsync = std::conditional_t<CUTE_STATIC_V(size(ClusterShape{})) == 1, typename cutlass::PipelineTmaAsyncNoCluster<kStages>, typename cutlass::PipelineTmaAsync<kStages>>;
    // For mask, we don't need cluster multicast, so always use PipelineTmaAsyncNoCluster
    using PipelineTmaAsyncMask = typename cutlass::PipelineTmaAsyncNoCluster<kStages>;
    using MainloopPipelineK = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    using MainloopPipelineV = std::conditional_t<!Transpose_V && Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    using MainloopPipelineVt = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    using MainloopPipelineMask = std::conditional_t<Use_TMA_Mask, PipelineTmaAsyncMask, typename cutlass::PipelineAsync<kStages>>;
    // We always use TMA for K_new and V_new
    using MainloopPipelineKVNew = PipelineTmaAsync;
    using PipelineState = cutlass::PipelineState<kStages>;

    // If PackGQA, we use cp.async (instead of TMA) to load Q, so we want smem_q to be aligned
    // and have sQ being position_independent_swizzle_tensor.
    // If !Use_TMA_KV, we use cp.async (instead of TMA) to load K & V, so we want smem_k and smem_v to be aligned.
    static constexpr size_t SmemAlignmentQ = Use_TMA_Q && !MmaQK_is_RS ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQ{});
    static constexpr size_t SmemAlignmentK = Use_TMA_KV && !AppendKV ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutK{});
    static constexpr size_t SmemAlignmentVtNoTranspose = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
    static constexpr size_t SmemAlignmentQv = Use_TMA_Q ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQv{});
    static_assert(SmemAlignmentQ >= 128 and SmemAlignmentK >= 128 && SmemAlignmentVtNoTranspose >= 128, "Require at least 128B alignment");
    static constexpr size_t SmemAlignmentP = cutlass::detail::alignment_for_swizzle(SmemLayoutP{});
    static_assert(SmemAlignmentP >= 128, "Require at least 128B alignment");

    using SmemP_t = std::conditional_t<MmaPV_is_RS, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutP>, SmemAlignmentP>>;
    using SmemScale_t = std::conditional_t<!LargeHeadDimV, cute::array<float, 0>, cute::array_aligned<float, cute::cosize_v<SmemLayoutScale>, 128>>;
    using SmemQv_t = std::conditional_t<!HasQv, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutQv>, SmemAlignmentQv>>;
    using SmemMask_t = std::conditional_t<!Has_sparse_mask, cute::array<int, 0>, cute::array_aligned<int, kStages * kBlockM * kNumInt32PerBlock, 128>>;
    // Sometimes even with SmemP_t = cute::array<Element, 0>, putting it in the TensorStorage struct causes
    // smem size to go from 227KB to 228KB and we get "invalid argument".

    struct TensorStorageWithoutPNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
        cute::array_aligned<ElementSink, cute::cosize_v<SmemLayoutSink>, 128> smem_sink;
        SmemMask_t smem_mask;
    };

    struct TensorStorageWithPNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose, SmemAlignmentP), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
        SmemP_t smem_p;
        cute::array_aligned<ElementSink, cute::cosize_v<SmemLayoutSink>, 128> smem_sink;
        SmemMask_t smem_mask;
    };
    struct TensorStorageWithPScaleNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose, SmemAlignmentP), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
        SmemP_t smem_p;
        SmemScale_t smem_scale;
        cute::array_aligned<ElementSink, cute::cosize_v<SmemLayoutSink>, 128> smem_sink;
        SmemMask_t smem_mask;
    };

    using TensorStorageNoTranspose = std::conditional_t<
        MmaPV_is_RS,
        TensorStorageWithoutPNoTranspose,
        std::conditional_t<!LargeHeadDimV, TensorStorageWithPNoTranspose, TensorStorageWithPScaleNoTranspose>
    >;

    static constexpr size_t SmemAlignmentVt = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
    static constexpr size_t SmemAlignmentV = cutlass::detail::alignment_for_swizzle(SmemLayoutVtMma{});
    static_assert(SmemAlignmentVt >= 128 and SmemAlignmentV >= 128, "Require at least 128B alignment");
    struct TensorStorageTransposeV : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentV), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVtMma>, SmemAlignmentV> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVt> smem_vt;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
        SmemScale_t smem_scale;
        cute::array_aligned<ElementSink, cute::cosize_v<SmemLayoutSink>, 128> smem_sink;
        SmemMask_t smem_mask;
    };

    using TensorStorage = std::conditional_t<!Transpose_V, TensorStorageNoTranspose, TensorStorageTransposeV>;

    // These are tuned for speed. They don't affect correctness.
    static constexpr bool UseSchedulerBarrier = PAL_SCHED;
    static constexpr bool RescaleOBeforeGemm = kHeadDim > 128 && (!Is_FP8 || V_colmajor) && IntraWGOverlap;

    // Host side kernel arguments
    struct Arguments {
        Element const* const ptr_Q;
        ShapeQKV const shape_Q;
        StrideQK const stride_Q;
        Element* const ptr_K;  // not Element const* since we might append to KV cache in-place
        ShapeQKV const shape_K;
        StrideQK const stride_K;
        Element* const ptr_V;
        int32_t const headdim_v;
        StrideV const stride_V;
        Element const* const ptr_K_new;
        ShapeQKV const shape_K_new;
        StrideQK const stride_K_new;
        Element const* const ptr_V_new;
        StrideV const stride_V_new;
        Element const* const ptr_Qv;
        StrideQK const stride_Qv;
        Element const* const ptr_rotary_cos;
        ShapeRotary const shape_rotary;
        StrideRotary const stride_rotary_cos;
        Element const* const ptr_rotary_sin;
        StrideRotary const stride_rotary_sin;
        bool const is_rotary_interleaved;
        int const* const ptr_pagetable;
        ShapePageTable const shape_pagetable;
        StridePageTable const stride_pagetable;
        float const softmax_scale;
        float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
        StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
        int const window_size_left = -1, window_size_right = -1, attention_chunk = 0;
        float const softcap_val;
        int const num_splits;
        int const* const kv_batch_idx = nullptr;
        int const* const cu_seqlens_q = nullptr;
        int const* const cu_seqlens_k = nullptr;
        int const* const cu_seqlens_k_new = nullptr;
        int const* const seqused_q = nullptr;
        int const* const seqused_k = nullptr;
        int const* const leftpad_k = nullptr;
        int const* const seqlens_rotary = nullptr;
        ElementSink const* const ptr_sink = nullptr;
        int const* sparse_mask_fine = nullptr;       // [total_q, max_k_blocks, num_int32_per_block] bitmap
        int sparse_mask_max_k_blocks = 0;            // ceil(max_seqlen_k / kBlockN)
        int sparse_mask_fine_q_stride = 0;           // = max_k_blocks * num_int32_per_block
        int sparse_mask_fine_k_stride = 0;           // = num_int32_per_block
        int total_q = 0;                             // total number of Q positions (for TMA Mask)
    };

    // Device side kernel params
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
        Element const* const ptr_K_new;
        ShapeQKV const shape_K_new;
        StrideQK const stride_K_new;
        Element const* const ptr_V_new;
        StrideV const stride_V_new;
        Element const* const ptr_Qv;
        StrideV const stride_Qv;
        ShapeQPacked const shape_Qv_packed;
        StrideQPacked const stride_Qv_packed;
        Element const* const ptr_rotary_cos;
        ShapeRotary const shape_rotary;
        StrideRotary const stride_rotary_cos;
        Element const* const ptr_rotary_sin;
        StrideRotary const stride_rotary_sin;
        bool const is_rotary_interleaved;
        int const* const ptr_pagetable;
        ShapePageTable const shape_pagetable;
        StridePageTable const stride_pagetable;
        cutlass::FastDivmod page_size_divmod;
        cutlass::FastDivmod blockN_per_page_size_divmod;
        cutlass::FastDivmod qhead_per_khead_divmod;
        TMA_Q tma_load_Q;
        TMA_K tma_load_K;
        TMA_V tma_load_V;
        TMA_K tma_load_K_new;
        TMA_V tma_load_V_new;
        TMA_Qv tma_load_Qv;
        TMA_Mask tma_load_Mask;
        float const softmax_scale_log2;
        float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
        StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
        float const softcap_val;
        int const window_size_left, window_size_right;
        cutlass::FastDivmod attention_chunk_divmod;
        int const num_splits;
        int const* const kv_batch_idx = nullptr;
        int const* const cu_seqlens_q = nullptr;
        int const* const cu_seqlens_k = nullptr;
        int const* const cu_seqlens_k_new = nullptr;
        int const* const seqused_q = nullptr;
        int const* const seqused_k = nullptr;
        int const* const leftpad_k = nullptr;
        int const *const seqlens_rotary = nullptr;
        ElementSink const* const ptr_sink = nullptr;
        int const* sparse_mask_fine = nullptr;              // [total_q, max_k_blocks, num_int32_per_block] bitmap
        int sparse_mask_max_k_blocks = 0;                   // ceil(max_seqlen_k / kBlockN)
        int sparse_mask_fine_q_stride = 0;                  // = max_k_blocks * num_int32_per_block
        int sparse_mask_fine_k_stride = 0;                  // = num_int32_per_block
        int total_q = 0;                                    // total number of Q positions (for TMA Mask)
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        Tensor mQ = make_tensor(make_gmem_ptr(args.ptr_Q), args.shape_Q, args.stride_Q);
        TMA_Q tma_load_Q = make_tma_copy_A_sm90(
            GmemTiledCopyQ{},
            mQ,
            SmemLayoutQ{},
            TileShape_MNK{},
            ClusterShape{}); // no mcast for Q
        Tensor mK = make_tensor(make_gmem_ptr(args.ptr_K), args.shape_K, args.stride_K);
        TMA_K tma_load_K = make_tma_copy_B_sm90(
            GmemTiledCopyKV{},
            mK,
            take<0, 2>(SmemLayoutK{}),
            TileShape_MNK{},
            ClusterShape{}); // mcast along M mode for this N load, if any
        Tensor mV = make_tensor(make_gmem_ptr(args.ptr_V),
                                make_shape(args.headdim_v, get<0>(args.shape_K), get<2>(args.shape_K), get<3>(args.shape_K)),
                                select<1, 0, 2, 3>(args.stride_V));
        TMA_V tma_load_V = make_tma_copy(
            GmemTiledCopyKV{},
            mV,
            take<0, 2>(SmemLayoutVt{}),
            select<1, 2>(TileShape_MNK_PV{}),
            size<0>(ClusterShape{})); // mcast along M mode for this N load, if any
        Tensor mKnew = make_tensor(make_gmem_ptr(args.ptr_K_new), args.shape_K_new, args.stride_K_new);
        TMA_K tma_load_K_new = make_tma_copy_B_sm90(
            GmemTiledCopyKV{},
            cute::conditional_return<AppendKV>(mKnew, mK),
            take<0, 2>(SmemLayoutK{}),
            TileShape_MNK{},
            ClusterShape{}); // mcast along M mode for this N load, if any
        Tensor mVnew = make_tensor(make_gmem_ptr(args.ptr_V_new),
                                   make_shape(args.headdim_v, get<0>(args.shape_K_new), get<2>(args.shape_K_new), get<3>(args.shape_K_new)),
                                   select<1, 0, 2, 3>(args.stride_V_new));
        TMA_V tma_load_V_new = make_tma_copy(
            GmemTiledCopyKV{},
            cute::conditional_return<AppendKV>(mVnew, mV),
            take<0, 2>(SmemLayoutVt{}),
            select<1, 2>(TileShape_MNK_PV{}),
            size<0>(ClusterShape{})); // mcast along M mode for this N load, if any
        auto shape_Qv = make_shape(get<0>(args.shape_Q), args.headdim_v, get<2>(args.shape_Q), get<3>(args.shape_Q));
        Tensor mQv = make_tensor(make_gmem_ptr(args.ptr_Qv), shape_Qv, args.stride_Qv);
        TMA_Qv tma_load_Qv = [&] {
            if constexpr (HasQv) {
                return make_tma_copy_A_sm90(
                    GmemTiledCopyQ{},
                    mQv,
                    SmemLayoutQv{},
                    TileShape_MNK_QV{},
                    ClusterShape{}); // no mcast for Qv
            } else {
                return nullptr;
            }
        }();
        // Create TMA descriptor for mask if Has_sparse_mask and Use_TMA_KV
        TMA_Mask tma_load_Mask = [&] {
            if constexpr (Has_sparse_mask && Use_TMA_KV) {
                // Mask shape: (total_q, max_k_blocks * num_int32_per_block)
                // total_q is the first dimension, sparse_mask_fine_q_stride is the row stride
                auto shape_Mask = make_shape(
                    static_cast<int32_t>(args.total_q),                      // total_q rows
                    static_cast<int32_t>(args.sparse_mask_fine_q_stride)     // max_k_blocks * num_int32_per_block cols
                );
                auto stride_Mask = make_stride(args.sparse_mask_fine_q_stride, Int<1>{});
                Tensor mMask = make_tensor(make_gmem_ptr(args.sparse_mask_fine), shape_Mask, stride_Mask);
                return make_tma_copy(
                    SM90_TMA_LOAD{},
                    mMask,
                    take<0, 2>(SmemLayoutMask{}),
                    Shape<Int<kBlockM>, Int<kNumInt32PerBlock>>{},
                    _1{});  // no multicast for mask
            } else {
                return nullptr;
            }
        }();
        // If PackGQA, reshape Q to be ((qhead_per_khead, seqlen_q), head_size, nhead_k, batch_size)
        int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K));
        auto const shape_Q_packed = cute::conditional_return<!PackGQA>(
            args.shape_Q,
            make_shape(make_shape(qhead_per_khead, get<0>(args.shape_Q)), get<1>(args.shape_Q), get<2>(args.shape_K), get<3>(args.shape_Q))
        );
        auto const stride_Q_packed = cute::conditional_return<!PackGQA>(
            args.stride_Q,
            make_stride(make_stride(get<2>(args.stride_Q), get<0>(args.stride_Q)), get<1>(args.stride_Q), get<2>(args.stride_Q) * qhead_per_khead, get<3>(args.stride_Q))
        );
        auto const shape_Qv_packed = cute::conditional_return<!PackGQA>(
            shape_Qv,
            make_shape(make_shape(qhead_per_khead, get<0>(shape_Qv)), get<1>(shape_Qv), get<2>(args.shape_K), get<3>(shape_Qv))
        );
        auto const stride_Qv_packed = cute::conditional_return<!PackGQA>(
            args.stride_Qv,
            make_stride(make_stride(get<2>(args.stride_Qv), get<0>(args.stride_Qv)), get<1>(args.stride_Qv), get<2>(args.stride_Qv) * qhead_per_khead, get<3>(args.stride_Qv))
        );
        if (get<1>(args.shape_rotary) > 0) {
            assert(args.ptr_rotary_cos != nullptr && args.ptr_rotary_sin != nullptr);
        }
        assert(args.num_splits >= 1);
        int page_size = !args.ptr_pagetable ? 1 : get<0>(args.shape_K);
        if (!PagedKVNonTMA && args.ptr_pagetable != nullptr) {
            assert(page_size % kBlockN == 0);
            assert(!args.leftpad_k);
        }
        // Avoid dividing by zero
        cutlass::FastDivmod attention_chunk_divmod(args.attention_chunk >= 1 ? args.attention_chunk : 1);
        attention_chunk_divmod.divisor = args.attention_chunk;
        // If there's tanh softcapping, we do tanh(scores * softmax_scale / softcap_val) * softcap_val.
        // Right after this, we multiply by log2(e) before applying exp2.
        // To reduce the number of instructions, we instead pre-multiply softmax_scale / softcap_val
        // (assigning it to params.softcap_val) and pre-multiply softcap_val * log2(e)
        // (assigning it to params.softmax_scale_log2).
        return {args.ptr_Q, args.shape_Q, args.stride_Q, shape_Q_packed, stride_Q_packed,
                args.ptr_K, args.shape_K, args.stride_K, args.ptr_V, args.headdim_v, args.stride_V,
                args.ptr_K_new, args.shape_K_new, args.stride_K_new, args.ptr_V_new, args.stride_V_new,
                args.ptr_Qv, args.stride_Qv, shape_Qv_packed, stride_Qv_packed,
                args.ptr_rotary_cos, args.shape_rotary, args.stride_rotary_cos,
                args.ptr_rotary_sin, args.stride_rotary_sin, args.is_rotary_interleaved,
                args.ptr_pagetable, args.shape_pagetable, args.stride_pagetable,
                cutlass::FastDivmod(page_size),  // page_size_divmod
                cutlass::FastDivmod(!args.ptr_pagetable ? 1 : cute::ceil_div(page_size, kBlockN)),  // blockN_per_page_size_divmod
                cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
                tma_load_Q, tma_load_K, tma_load_V, tma_load_K_new, tma_load_V_new, tma_load_Qv, tma_load_Mask,
                !Has_softcap ? float(args.softmax_scale * M_LOG2E) : float(args.softcap_val * M_LOG2E),
                args.ptr_q_descale, args.ptr_k_descale, args.ptr_v_descale,
                args.stride_q_descale, args.stride_k_descale, args.stride_v_descale,
                !Has_softcap ? 0.f : args.softmax_scale / args.softcap_val,
                args.window_size_left, args.window_size_right, attention_chunk_divmod,
                !Split ? 1 : args.num_splits,
                args.kv_batch_idx,
                args.cu_seqlens_q, args.cu_seqlens_k, args.cu_seqlens_k_new,
                args.seqused_q, args.seqused_k, args.leftpad_k, args.seqlens_rotary, args.ptr_sink,
                args.sparse_mask_fine,
                args.sparse_mask_max_k_blocks,
                args.sparse_mask_fine_q_stride, args.sparse_mask_fine_k_stride,
            };
    }

    /// Issue Tma Descriptor Prefetch -- ideally from a single thread for best performance
    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
        if constexpr (Use_TMA_Q) {
            cute::prefetch_tma_descriptor(params.tma_load_Q.get_tma_descriptor());
            if constexpr (HasQv) {
                cute::prefetch_tma_descriptor(params.tma_load_Qv.get_tma_descriptor());
            }
        }
        if constexpr (Use_TMA_KV) {
            cute::prefetch_tma_descriptor(params.tma_load_K.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_load_V.get_tma_descriptor());
        }
        if constexpr (AppendKV) {
            cute::prefetch_tma_descriptor(params.tma_load_K_new.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_load_V_new.get_tma_descriptor());
        }
        if constexpr (Use_TMA_Mask) {
            cute::prefetch_tma_descriptor(params.tma_load_Mask.get_tma_descriptor());
        }
    }

    template <typename SchedulerPrefetch, typename SharedStorage>
    CUTLASS_DEVICE void
    load(Params const& params,
         MainloopPipelineK pipeline_k,
         MainloopPipelineV pipeline_v,
         MainloopPipelineVt pipeline_vt,
         MainloopPipelineMask pipeline_mask,
         PipelineState& smem_pipe_write,
         SharedStorage &shared_storage,
         SchedulerPrefetch const& scheduler_prefetch,
         SeqlenInfo_t const& seqlen_info,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
         int &work_idx
         ) {

        // some of these are captured in lambda so can't use structured binding
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const split_idx = get<3>(block_coord);
        // Update seqlen_info using n_offset:
        // offset_k -> offset_k + n_offset
        // seqlen_k -> seqlen_k - n_offset
        auto [n_block_min, n_block_max, n_offset] = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        // It's possible to have n_block_max <= n_block_min. Loading K can cause illegal memory access.
        if constexpr (Is_causal || Is_local || Varlen || Split) {
            if (n_block_max <= n_block_min) {
                scheduler_prefetch();
                return;
            }
        }

        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sK_pi = as_position_independent_swizzle_tensor(sK);
        // as_position_independent_swizzle_tensor makes address calculation easier when we do LDSM & STSM to transpose.
        // But it requires smem_vt and smem_v to be aligned to e.g 512 bytes.
        Tensor sVt = [&] {
            if constexpr (!Transpose_V) {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
            } else {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVt{}));
            }
        }();
        // Only used if Transpose_V
        Tensor sV = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{}));
        // Only used if we're using cp.async to load V
        Tensor sVcpasync = [&] {
            if constexpr (!Transpose_V) {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVCpAsync{}));
            } else {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVCpAsync{}));
            }
        }();
        Tensor sQv = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_qv.data()), SmemLayoutQv{});

        int const thread_idx = threadIdx.x % NumProducerThreads;
        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
        int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];

        // Prepare the TMA loads
        uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
        constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
        uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};

        bool const is_varlen_q = Varlen && params.cu_seqlens_q;
        bool const is_varlen_k = Varlen && params.cu_seqlens_k;
        Tensor mQ = params.tma_load_Q.get_tma_tensor(params.shape_Q)(_, _, bidh, !is_varlen_q ? bidb : 0);
        Tensor mK_TMA = params.tma_load_K.get_tma_tensor(params.shape_K)(_, _, bidh_kv, _);
        auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
        Tensor mVt_TMA = params.tma_load_V.get_tma_tensor(shape_V)(_, _, bidh_kv, _);

        Tensor gQ = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQ), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));  // (M, K)
        // if (cute::thread0()) { printf("Varlen = %d, params.leftpad_k = %p, leftpad_k = %d\n", Varlen, params.leftpad_k, leftpad_k); }
        // Now add n_offset to update KV gmem pointers
        Tensor gK_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k + n_offset, _0{}, _0{}), mK_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}, _));  // (N, K, _, _)
        Tensor gVt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k + n_offset, _0{}), mVt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _, _));  // (K, N, _, _)

        auto block_tma_Q = params.tma_load_Q.get_slice(_0{});
        Tensor tQgQ = group_modes<0, 3>(block_tma_Q.partition_S(gQ));  // (TMA)
        Tensor tQsQ = group_modes<0, 3>(block_tma_Q.partition_D(sQ));  // (TMA)
        if (Use_TMA_Q && thread_idx == 0) { prefetch(params.tma_load_Q, tQgQ); }
        // tma_partition doesn't handle position_independent_swizzle_tensor correctly, so we need to do it manually
        auto block_tma_K = params.tma_load_K.get_slice(cluster_local_block_id.x);
        Tensor tKgK_TMA = group_modes<0, 3>(block_tma_K.partition_S(gK_TMA));  // (TMA, k, batch)
        Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K.partition_D(sK));  // (TMA, PIPE)
        auto block_tma_V = params.tma_load_V.get_slice(cluster_local_block_id.x);
        Tensor tVgVt_TMA = group_modes<0, 3>(block_tma_V.partition_S(gVt_TMA));  // (TMA, k, batch)
        Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V.partition_D(sVt));  // (TMA, PIPE)
        auto [tQvgQv, tQvsQv] = [&] {
            if constexpr (HasQv) {
                auto shape_Qv = make_shape(get<0>(params.shape_Q), params.headdim_v, get<2>(params.shape_Q), get<3>(params.shape_Q));
                Tensor mQv = params.tma_load_Qv.get_tma_tensor(shape_Qv)(_, _, bidh, !is_varlen_q ? bidb : 0);
                Tensor gQv = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQv), select<0, 2>(TileShape_MNK_QV{}), make_coord(m_block, _0{}));  // (M, Kv)
                auto block_tma_Qv = params.tma_load_Qv.get_slice(_0{});
                Tensor tQvgQv = group_modes<0, 3>(block_tma_Qv.partition_S(gQv));  // (TMA)
                Tensor tQvsQv = group_modes<0, 3>(block_tma_Qv.partition_D(sQv));  // (TMA)
                return cute::make_tuple(tQvgQv, tQvsQv);
            } else {
                return cute::make_tuple(nullptr, nullptr);
            }
        }();

        // This is used to index into the batch dimension of mK and mV
        int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;

        using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumProducerThreads, Element, Transpose_V || !IntraWGOverlap /*KV_Same_Iter*/>;
        PagedKVManager_t paged_kv_manager(
            params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
            params.ptr_K, params.shape_K, params.stride_K,
            params.ptr_V, params.headdim_v, params.stride_V,
            params.page_size_divmod, params.blockN_per_page_size_divmod,
            bidb_kv, bidh_kv, thread_idx, seqlen_info.seqlen_k - n_offset, seqlen_info.leftpad_k + n_offset, bidb_kv_idx
        );

        // Set up for transposing V, only used if Transpose_V
        S2RTiledCopyVt s2r_tiled_copy_vt;
        R2STiledCopyV r2s_tiled_copy_v;
        auto s2r_thr_copy_vt = s2r_tiled_copy_vt.get_thread_slice(thread_idx);
        auto r2s_thr_copy_v = r2s_tiled_copy_v.get_thread_slice(thread_idx);
        // flat_divide(sVt, LDSM_divide_shape{}):  (64, 8, kHeadDim / 64, kBlockN / 8, kStages)
        Tensor tTranssVt_ = s2r_thr_copy_vt.partition_S(flat_divide(sVt, LDSM_divide_shape{}));  // ((16, 1), 1, 1, kHeadDim / 64, kBlockN / 32, kStages)
        // flat_divide(sV, STSM_divide_shape{}):  (8, 16, kHeadDim / 8, (4, kBlockN / 64), kStages)
        Tensor tTranssV_ = r2s_thr_copy_v.partition_D(flat_divide(sV, STSM_divide_shape{}));  // ((16, 1), 1, 1, kHeadDim / 64, (2, kBlockN / 64), kStages)
        CUTE_STATIC_ASSERT_V(rank(tTranssVt_) == rank(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<0>(tTranssVt_) == size<0>(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<1>(tTranssVt_) == size<1>(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<2>(tTranssVt_) == size<2>(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<3>(tTranssVt_) == size<3>(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<4>(tTranssVt_) == size<4>(tTranssV_));
        // Faster to have 2 LDSM.T, byte permute, STSM for better ILP
        static constexpr int Transpose_ILP = (size<2>(tTranssVt_) * size<3>(tTranssVt_)) % 2 == 0 ? 2 : 1;
        Tensor tTranssVt = logical_divide(group_modes<1, rank(tTranssVt_) - 1>(tTranssVt_), Shape<Underscore, Int<Transpose_ILP>>{});  // ((16, 1), (2, kHeadDim / 64 * kBlockN / 32 / 2), kStages)
        Tensor tTranssV = logical_divide(group_modes<1, rank(tTranssV_) - 1>(tTranssV_), Shape<Underscore, Int<Transpose_ILP>>{});  // ((16, 1), (2, kHeadDim / 64 * kBlockN / 32 / 2), kStages)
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

        uint16_t mcast_mask_kv = 0;
        if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
            auto block_layout = Layout<ClusterShape>{}; // (m,n) -> block_id
            for (int m = 0; m < size<0>(block_layout); ++m) {
                mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
            }
        }

        // Set up TMA for Mask loading
        Tensor sMask = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_mask.data()), SmemLayoutMask{});
        auto tMaskgMask_tMasksMask_tuple = [&] {
            if constexpr (Use_TMA_Mask) {
                // For TMA, we create tensor views using the TMA descriptor
                // The mask is laid out as (total_q, max_k_blocks * num_int32_per_block) in gmem
                // We load tile of (kBlockM, kNumInt32PerBlock) at a time
                auto shape_Mask_gmem = make_shape(
                    static_cast<int32_t>(params.total_q),                     // total_q rows (must match TMA descriptor)
                    static_cast<int32_t>(params.sparse_mask_fine_q_stride)    // total cols = max_k_blocks * num_int32_per_block
                );
                Tensor mMask_TMA = params.tma_load_Mask.get_tma_tensor(shape_Mask_gmem);
                // Apply offset for this Q block
                Tensor gMask_TMA = local_tile(
                    domain_offset(make_coord(seqlen_info.offset_q, _0{}), mMask_TMA),
                    Shape<Int<kBlockM>, Int<kNumInt32PerBlock>>{},
                    make_coord(_, _)  // (m_block, n_block * kNumInt32PerBlock offset)
                );
                auto block_tma_Mask = params.tma_load_Mask.get_slice(_0{});
                Tensor tMaskgMask = group_modes<0, 3>(block_tma_Mask.partition_S(gMask_TMA));  // (TMA, m_block, k_offset)
                Tensor tMasksMask = group_modes<0, 3>(block_tma_Mask.partition_D(sMask));  // (TMA, PIPE)
                return cute::make_tuple(tMaskgMask, tMasksMask);
            } else {
                return cute::make_tuple(nullptr, nullptr);
            }
        }();
        auto tMaskgMask_TMA = cute::get<0>(tMaskgMask_tMasksMask_tuple);
        auto tMasksMask_TMA = cute::get<1>(tMaskgMask_tMasksMask_tuple);

        auto load_Mask = [&] (int const m_block, int const n_block, auto const& smem_pipe_write) {
            if constexpr (!Has_sparse_mask) {
                return;
            } else if constexpr (Use_TMA_Mask) {
                // TMA path: single thread triggers TMA load
                pipeline_mask.producer_acquire(smem_pipe_write);
                copy(params.tma_load_Mask.with(*pipeline_mask.producer_get_barrier(smem_pipe_write), 0 /*mcast_mask*/, TMA::CacheHintSm90::EVICT_FIRST),
                    tMaskgMask_TMA(_, m_block, n_block), tMasksMask_TMA(_, smem_pipe_write.index()));
            } else {
                // cp.async path
                pipeline_mask.producer_acquire(smem_pipe_write);

                int* stage_smem_base = shared_storage.tensors.mainloop.smem_mask.data() +
                                        smem_pipe_write.index() * (kBlockM * kNumInt32PerBlock);

                int const* src_base_common = params.sparse_mask_fine +
                                                n_block * params.sparse_mask_fine_k_stride +
                                                (seqlen_info.offset_q + m_block * kBlockM) * params.sparse_mask_fine_q_stride;

                constexpr int total_elems = kBlockM * kNumInt32PerBlock;

                int const block_row_start = m_block * kBlockM;

                #pragma unroll
                for (int i = thread_idx; i < total_elems; i += NumProducerThreads) {

                    int const row_offset = i / kNumInt32PerBlock;
                    int const word_idx   = i % kNumInt32PerBlock;

                    int const row_logic = block_row_start + row_offset;
                    bool const valid = (row_logic < seqlen_info.seqlen_q);

                    int const* src = src_base_common +
                                        row_offset * params.sparse_mask_fine_q_stride +
                                        word_idx;

                    flash::cp_async_ca_zfill(stage_smem_base + i, src, valid);
                }

                flash::cp_async_fence();
                pipeline_mask.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
            }
        };

        auto load_K = [&] (int const n_block, auto const& smem_pipe_write, auto need_seqlenk_masking_type) {
            pipeline_k.producer_acquire(smem_pipe_write);
            if constexpr (!PagedKVNonTMA) {
                auto [n_block_idx, bidb_kv_idx] = paged_kv_manager.get_indices_for_K_TMA();
                copy(params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_LAST),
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
                copy(params.tma_load_V.with(*pipeline_v_load.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_LAST),
                    tVgVt_TMA(_, n_block_idx, bidb_kv_idx), tVsVt_TMA(_, smem_pipe_write.index()));
            } else {
                constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
                paged_kv_manager.template load_V<Seqlenk_mask>(n_block, sVcpasync(_, _, smem_pipe_write.index()));
                pipeline_v_load.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
            }
        };

        auto copy_Vt_to_V = [&] (auto const& smem_pipe_write) {
            // Instead of maintaining smem_pipe_read as a separate variable, we can just use smem_pipe_write,
            // and exploit the invariance that smem_pipe_write.phase() == smem_pipe_read.phase() ^ 1.
            // This saves 1 or 2 registers.
            PipelineState smem_pipe_read{smem_pipe_write.index(), smem_pipe_write.phase() ^ 1, smem_pipe_write.count()};
            pipeline_vt.consumer_wait(smem_pipe_read);
            pipeline_v.producer_acquire(smem_pipe_write);
            transpose_V(smem_pipe_write.index());
            // SMEM fence to make sure V is transposed before math
            cutlass::arch::fence_view_async_shared();
            pipeline_v.producer_commit(smem_pipe_write);
            // Very important: PipelineTmaAsync::consumer_release assumes that the warpgroup is synchronized
            // before calling. Without this we get race conditions.
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, cutlass::arch::ReservedNamedBarriers::TransposeBarrier /*id*/);
            pipeline_vt.consumer_release(smem_pipe_read);
        };

        int n_block = n_block_max - 1;

        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        // If this is true, we're guaranteed that only the first warp will execute this function
        static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
        bool should_load_KV = !Use_TMA_KV || ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync());

        if (should_load_KV) {
            if constexpr (PagedKVNonTMA) {
                paged_kv_manager.template load_page_table<true /*Seqlenk_mask*/, true /*First_iter*/>(n_block);
#if PAL_PTPF
                if (n_block - 1 >= n_block_min) { paged_kv_manager.prefetch_page_table(n_block - 1); }
#endif
            } else {
                paged_kv_manager.template load_page_table_TMA<true /*First_iter*/>(n_block);
            }
            if constexpr (Transpose_V) { load_V(n_block, smem_pipe_write, cute::true_type{} /*Seqlenk_mask*/); }
            // if (thread_idx == 0) { printf("Producer: main load, before load_K, index = %d\n", smem_pipe_write.index());}
            load_K(n_block, smem_pipe_write, cute::true_type{} /*Seqlenk_mask*/);
            // if (thread_idx == 0) { printf("Producer: main load, after load K, index = %d\n", smem_pipe_write.index());}
        }

        if constexpr (Has_sparse_mask) {
            // TMA path: should_load_KV thread triggers the load; cp.async path: all threads participate
            if constexpr (Use_TMA_Mask) {
                if (should_load_KV) { load_Mask(m_block, n_block, smem_pipe_write); }
            } else {
                load_Mask(m_block, n_block, smem_pipe_write);
            }
        }

        if constexpr (Use_TMA_Q) {
            // Wait for the MMA warpgroups to signal that smem_q is ready
            if (SingleProducerWarp || warp_idx_in_warpgroup == 0) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
            }

            if ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync()) {
                shared_storage.pipelines.barrier_Q.arrive_and_expect_tx(TmaTransactionBytesQ);
                copy(params.tma_load_Q.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Q), 0 /*mcast_mask*/, !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_LAST),
                    tQgQ, tQsQ);
                if constexpr (HasQv) {
                    shared_storage.pipelines.barrier_Qv.arrive_and_expect_tx(TmaTransactionBytesQv);
                    copy(params.tma_load_Qv.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Qv), 0 /*mcast_mask*/, !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_LAST),
                        tQvgQv, tQvsQv);
                }
            }
        } else {  // Load Q with cp.async
            cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
            Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
            Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
            using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumProducerThreads, Element>;
            PackGQAt::load_Q(mQ, sQ_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
            auto &barrier_Q = shared_storage.pipelines.barrier_Q;
            cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Q));
            barrier_Q.arrive();
            if constexpr (HasQv) {
                Tensor mQv = make_tensor(make_gmem_ptr(params.ptr_Qv + seqlen_info.offset_q * get<0>(params.stride_Qv)), params.shape_Qv_packed, params.stride_Qv_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
                Tensor sQv_pi = cute::as_position_independent_swizzle_tensor(sQv);
                using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK_QV{}), get<2>(TileShape_MNK_QV{}), NumProducerThreads, Element>;
                PackGQAt::load_Q(mQv, sQv_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
                auto &barrier_Qv = shared_storage.pipelines.barrier_Qv;
                cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Qv));
                barrier_Qv.arrive();
            }
        }

        // Wait for the MMA WGs to signal that smem_v are ready and V can be copied from gmem
        // Need ClusterBarrier, not just NamedBarrier. Otherwise we might have CTA 0 finishing the
        // TMA store on O first, call TMA multicast load on V, before CTA 1 can finishing TMA store on O.
        // if (thread_idx == 0) { printf("Producer: main load, before barrier_O, work_idx = %d\n", work_idx);}
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
        // if (thread_idx == 0) { printf("Producer: main load, after barrier_O\n");}

        if constexpr (!Transpose_V && !IntraWGOverlap) {
            if (should_load_KV) { load_V(n_block, smem_pipe_write, cute::true_type{} /*Seqlenk_mask*/); }
        }
        int n_block_prev = n_block;
        --n_block;
        #pragma unroll (!Transpose_V && Use_TMA_KV && !Has_sparse_mask ? 2 : 1)
        for (; n_block >= n_block_min; --n_block) {
            PipelineState smem_pipe_write_v = smem_pipe_write; // copy the state, write_v is always 1 step behind
            ++smem_pipe_write;
            if (should_load_KV) {
                if constexpr (PagedKVNonTMA) {
#if PAL_PTPF
                    paged_kv_manager.use_prefetched_page_table();
                    if (n_block - 1 >= n_block_min) { paged_kv_manager.prefetch_page_table(n_block - 1); }
#else
                    paged_kv_manager.template load_page_table<false /*Seqlenk_mask*/>(n_block);
#endif
                } else {
                    paged_kv_manager.load_page_table_TMA(n_block);
                }
                if constexpr (Transpose_V) { load_V(n_block, smem_pipe_write, cute::false_type{} /*Seqlenk_mask*/); }
                load_K(n_block, smem_pipe_write, cute::false_type{} /*Seqlenk_mask*/);
                if constexpr (!Transpose_V) {
                    if constexpr (IntraWGOverlap) {
                        load_V(n_block_prev, smem_pipe_write_v, cute::true_type{} /*Seqlenk_mask*/);
                    } else {
                        load_V(n_block, smem_pipe_write, cute::false_type{} /*Seqlenk_mask*/);
                    }
                }
            }
            if constexpr (Has_sparse_mask) {
                // TMA path: should_load_KV thread triggers the load; cp.async path: all threads participate
                if constexpr (Use_TMA_Mask) {
                    if (should_load_KV) { load_Mask(m_block, n_block, smem_pipe_write); }
                } else {
                    load_Mask(m_block, n_block, smem_pipe_write);
                }
            }
            n_block_prev = n_block;
            if constexpr (Transpose_V) { copy_Vt_to_V(smem_pipe_write_v); }
        }
        scheduler_prefetch();
        if constexpr (!Transpose_V && IntraWGOverlap) {
            if (should_load_KV) { load_V(n_block_prev, smem_pipe_write, cute::true_type{} /*Seqlenk_mask*/); }
        }
        if constexpr (Transpose_V) { copy_Vt_to_V(smem_pipe_write); }
        ++smem_pipe_write;
        // At the end, all threads have the correct smem_pipe_write.
        ++work_idx;
    }

    template <typename SharedStorage>
    CUTLASS_DEVICE void
    load_tail(MainloopPipelineK pipeline_k, MainloopPipelineV pipeline_v, MainloopPipelineVt pipeline_vt, MainloopPipelineMask pipeline_mask,
              PipelineState& smem_pipe_write, SharedStorage &shared_storage, int const work_idx) {
        // If we don't wait for barrier_O here, when using Cluster, CTA0 might exit early and CTA1 will
        // try to arrive on barrier_O of CTA0, causing "unspecified launch failure".
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        // Issue the epilogue waits
        // TODO: check if this should be called by 1 thread or more
        if (warp_idx_in_warpgroup == 0 && cute::elect_one_sync()) {
            /* This helps avoid early exit of blocks in Cluster
            *  Waits for all stages to either be released (all Consumer UNLOCKs), or if the stage was never used
            *  then would just be acquired since the phase was still inverted from make_producer_start_state
            */
            pipeline_k.producer_tail(smem_pipe_write);
            pipeline_v.producer_tail(smem_pipe_write);
            if constexpr (Has_sparse_mask) {pipeline_mask.producer_tail(smem_pipe_write);}
            if constexpr (Transpose_V) { pipeline_vt.producer_tail(smem_pipe_write); }
        }
    }

    CUTLASS_DEVICE void
    warp_scheduler_barrier_sync() {
        if constexpr (UseSchedulerBarrier) {
            cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync() /*id*/);
        }
    }

    CUTLASS_DEVICE void
    warp_scheduler_barrier_arrive() {
        if constexpr (UseSchedulerBarrier) {
            static_assert(NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
            int const cur_WG = flash::canonical_warp_group_idx_nosync() - 1;
            int const next_WG = NumMmaWarpGroups == 2
                ? 1 - cur_WG
                : (cur_WG < NumMmaWarpGroups - 1 ? cur_WG + 1 : 0);
            cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) + next_WG /*id*/);
        }
    }

    CUTLASS_DEVICE void
    mma_init() {
        int warp_group_idx = flash::canonical_warp_group_idx_nosync();
        // Tell producers that smem_q is ready
        if (!LargeHeadDimV || warp_group_idx == 1) {
            cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
        }
        if (LargeHeadDimV && warp_group_idx > 1) {
            cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
        }
        if constexpr (UseSchedulerBarrier) {
            // We have NamedBarrier for up to 3 WGs
            static_assert(NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
            // WG1 needs the very first signal to start
            if (warp_group_idx == 1) {
                cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) /*id*/);
            }
        }
    }

    template <typename SharedStorage, typename FrgTensorO, typename Softmax>
    CUTLASS_DEVICE bool
    mma(Params const& params,
        MainloopPipelineK pipeline_k,
        MainloopPipelineV pipeline_v,
        MainloopPipelineMask pipeline_mask,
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
        static constexpr int kBlockM = get<0>(TileShape_MNK{});
        static constexpr int kBlockN = get<1>(TileShape_MNK{});

        // can't use auto [m_block, ...] = block_coord since structured binding cannot be captured in lambda
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const split_idx = get<3>(block_coord);
        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
        auto [n_block_min, n_block_max, n_offset] = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        // It's possible to have n_block_max <= n_block_min. We don't want to load Q or change any barrier
        if constexpr (Is_causal || Is_local || Varlen || Split) {
            if (n_block_max <= n_block_min) { return false; }
        }

        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
        Tensor sP = [&] {
            if constexpr (MmaPV_is_RS) {
                // We might not have smem_p if !MmaPV_is_RS, just use smem_q as a placeholder since we don't use it
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutP{});
            } else {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_p.data()), SmemLayoutP{});
            }
        }();
        Tensor sScale = [&] {
            if constexpr (LargeHeadDimV) {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_scale.data()), SmemLayoutScale{});
            } else { // won't be used, just a placeholder
                return make_tensor(make_smem_ptr(static_cast<float*>(nullptr)), SmemLayoutScale{});
            }
        }();
        Tensor sQv = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_qv.data()), SmemLayoutQv{});
        Tensor sVMmaQV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVMmaQV{});

        if constexpr (!MmaQK_is_RS) {
            static_assert(stride<0>(typename TiledMmaQK::ALayout{}) == 0 and
                        stride<0>(typename TiledMmaQK::BLayout{}) == 0 and
                        size<0>(typename TiledMmaQK::ALayout{}) == cutlass::NumThreadsPerWarpGroup and
                        size<0>(typename TiledMmaQK::BLayout{}) == cutlass::NumThreadsPerWarpGroup,
                "Stride of the first mode must be 0 and the size of the mode must be NumThreadsPerWarpGroup");
        }
        static constexpr int MmaWarpGroups = size(TiledMmaPV{}) / cutlass::NumThreadsPerWarpGroup;
        Layout warp_group_thread_layout = make_layout(make_shape(Int<MmaWarpGroups>{}),
                                                      make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));

        int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        TiledMmaQK tiled_mma_qk;
        TiledMmaPV tiled_mma_pv;
        TiledMmaQV tiled_mma_qv;
        auto wg_mma_qk = tiled_mma_qk.get_slice(warp_group_thread_layout(warp_group_idx));
        auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));
        auto wg_mma_qv = tiled_mma_qv.get_slice(warp_group_thread_layout(warp_group_idx));

        auto smem_tiled_copy_P = make_tiled_copy_C(SmemCopyAtomP{}, tiled_mma_qk);
        auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(thread_idx);

        // Allocate "fragments/descriptors"
        Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
        Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
        Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
        Tensor tOsP = wg_mma_pv.partition_fragment_A(sP);
        Tensor tSrQv = wg_mma_qv.partition_fragment_A(sQv);
        Tensor tSrV = wg_mma_qv.partition_fragment_B(sVMmaQV);
        Tensor tPsP = smem_thr_copy_P.partition_D(cute::as_position_independent_swizzle_tensor(sP));

        // For storing scales to smem, only used when LargeHeadDimV
        auto thread_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma_pv.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        auto store_scales = [&](auto& scales, int stage) {
            static_assert(CUTE_STATIC_V(size(scales)) == CUTE_STATIC_V(size(taccOcO_row)));
            #pragma unroll
            for (int mi = 0; mi < size(taccOcO_row); ++mi) {
                if (get<1>(taccOcO_row(_0{})) == 0) {
                    sScale(get<0>(taccOcO_row(mi)), stage) = scales(mi);
                }
            }
        };

        auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
            auto barrier_state = pipeline.consumer_try_wait(smem_pipe_read);
            pipeline.consumer_wait(smem_pipe_read, barrier_state);
        };

        int const seqlen_q = seqlen_info.seqlen_q;
        // Compute actual seqlen_k for this mma worktile
        int const seqlen_k = seqlen_info.seqlen_k - n_offset;
        // Precompute m_idx_min and m_idx_max for mask helper inlining (seqlen_k already adjusted by n_offset)
        int const m_idx_min = !PackGQA ? m_block * kBlockM : params.qhead_per_khead_divmod.divide(m_block * kBlockM);
        int const m_idx_max = !PackGQA ? (m_block + 1) * kBlockM : params.qhead_per_khead_divmod.divide((m_block + 1) * kBlockM - 1) + 1;
        int n_block = n_block_max - 1;

        flash::Mask<kBlockM, kBlockN, PackGQA, TiledMmaQK> mask(
            thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0 /*sink_token_length*/,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod
        );

        // Sparse mask for Masked MHA (topk-based sparse attention)
        // Note: When Has_sparse_mask is true, we don't need causal mask since NSA indexer already ensures causality
        [[maybe_unused]] flash::SparseMask<kBlockM, kBlockN, PackGQA, TiledMmaQK> sparse_mask(
            thread_idx, seqlen_q, seqlen_k,
            params.sparse_mask_max_k_blocks,
            params.qhead_per_khead_divmod
        );

        float softcap_val = params.softcap_val;
        if constexpr (Has_softcap && Is_FP8) {
            float const q_descale = params.ptr_q_descale == nullptr ? 1.0f : params.ptr_q_descale[bidb * get<0>(params.stride_q_descale) + bidh_kv * get<1>(params.stride_q_descale)];
            float const k_descale = params.ptr_k_descale == nullptr ? 1.0f : params.ptr_k_descale[bidb * get<0>(params.stride_k_descale) + bidh_kv * get<1>(params.stride_k_descale)];
            softcap_val *= q_descale * k_descale;
        }
        // Softcapping needs to happen before masking since if we apply after masking, softcapping
        // can turn -inf to e.g. -50.0, which can affect the attention softmax.
        auto scoremod_premask_fn = [&](auto& tSrS) {
            if constexpr (Has_softcap) { flash::apply_softcap(tSrS, softcap_val); }
        };

        auto write_P_to_smem = [&](auto& tOrP) {
            if constexpr (LargeHeadDimV) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
            }
            cute::copy(smem_tiled_copy_P, smem_thr_copy_P.retile_S(tOrP), tPsP);
        };

        auto arrive_on_P_write_barrier = [&] {
            cutlass::arch::fence_view_async_shared();
            __syncwarp();  // Only need syncwarp since each warp is using its own P values for MmaPV
            if constexpr (LargeHeadDimV) {
                cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
            }
        };

        auto &barrier_Q = shared_storage.pipelines.barrier_Q;
        if constexpr (!AppendKV) {
            barrier_Q.wait(work_idx % 2);
        } else {
            if (get<1>(params.shape_rotary) > 0) {  // Apply rotary to Q
                using Rotary_t = Rotary<kBlockM, kHeadDim, NumMmaThreadsQK, Element, !(Is_causal || Is_local) /*FixedPosition*/>;
                Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
                                params.ptr_rotary_sin, params.stride_rotary_sin,
                                params.is_rotary_interleaved, thread_idx, seqlen_q,
                                seqlen_info.seqlen_rotary);
                Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
                int const qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
                if (params.is_rotary_interleaved) {
                    auto [tRrCos, tRrSin] = cute::conditional_return<!PackGQA>(
                        rotary.template load_cos_sin<true /*kInterleaved*/>(m_block),
                        rotary.template load_cos_sin_packgqa<true /*kInterleaved*/>(m_block, params.qhead_per_khead_divmod)
                    );
                    barrier_Q.wait(work_idx % 2);
                    rotary.apply_Q_interleaved(sQ_pi, tRrCos, tRrSin, m_block, qhead_per_khead);
                } else {
                    auto [tRrCosCont, tRrSinCont] = cute::conditional_return<!PackGQA>(
                        rotary.template load_cos_sin<false /*kInterleaved*/>(m_block),
                        rotary.template load_cos_sin_packgqa<false /*kInterleaved*/>(m_block, params.qhead_per_khead_divmod)
                    );
                    barrier_Q.wait(work_idx % 2);
                    rotary.apply_Q_contiguous(sQ_pi, tRrCosCont, tRrSinCont, m_block, qhead_per_khead);
                }
                // SMEM fence to make sure the rotated Q is visible to GMMA
                cutlass::arch::fence_view_async_shared();
                cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK, static_cast<uint32_t>(FwdNamedBarriers::QueryRotated) /*id*/);
            } else {
                barrier_Q.wait(work_idx % 2);
            }
        }

        if constexpr (MmaQK_is_RS) {
            using SmemCopyAtomQ = Copy_Atom<cute::SM75_U32x4_LDSM_N, Element>;
            auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_qk);
            auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(thread_idx);
            Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
            Tensor tSsQ_copy_view = smem_thr_copy_Q.partition_S(cute::as_position_independent_swizzle_tensor(sQ));
            cute::copy(smem_tiled_copy_Q, tSsQ_copy_view, tSrQ_copy_view);
        }

        if constexpr (IntraWGOverlap) {
            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
            consumer_wait(pipeline_k, smem_pipe_read);
            if constexpr (!OnlyQv) {
                flash::gemm<true, -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
                warpgroup_wait<0>();
            }
            pipeline_k.consumer_release(smem_pipe_read);
            if constexpr (HasQv) {
                shared_storage.pipelines.barrier_Qv.wait(work_idx % 2);
                consumer_wait(pipeline_v, smem_pipe_read);
                flash::gemm</*zero_init=*/OnlyQv, /*wg_wait=*/0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
            }
            scoremod_premask_fn(tSrS);
            // Apply mask: use sparse_mask when Has_sparse_mask, otherwise use regular causal/local mask
            if constexpr (Has_sparse_mask) {
                consumer_wait(pipeline_mask, smem_pipe_read);
                uint32_t const* mask_ptr = reinterpret_cast<uint32_t const*>(
                    shared_storage.tensors.mainloop.smem_mask.data() +
                    smem_pipe_read.index() * (kBlockM * kNumInt32PerBlock)
                );
                sparse_mask.template apply<true /*Seqlenk_mask*/>(tSrS, m_block, n_block, mask_ptr);
                pipeline_mask.consumer_release(smem_pipe_read);
            } else {
                mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
            }

            Tensor scores_scale = softmax.template max_get_scale</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
            // Don't need to store scales to send to WG1 (in the case of LargeHeadDimV) since it's 1.f

            softmax.template online_softmax</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
            if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
            Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
            Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
            convert_type_out(tOrP_acc, tOrP);
            if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
            if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
            if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
            --n_block;

            // Need to initialize tOrO in the case of RescaleOBeforeGemm where we will scale tOrO even in the 1st iter
            clear(tOrO);
            // tiled_mma_pv.accumulate_ = GMMA::ScaleOut::Zero;

            // Each step does gemm0 for iter n_block, gemm1 for iter n_block + 1, and softmax for iter n_block.
            auto fwd_step = [&](int const n_block, auto mask_fn, auto check_inf_type) {
                static constexpr bool Check_inf = decltype(check_inf_type)::value;
                PipelineState smem_pipe_read_v(smem_pipe_read.index(), smem_pipe_read.phase(), smem_pipe_read.count());
                ++smem_pipe_read;
                Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_k, smem_pipe_read); }
                warp_scheduler_barrier_sync();
                if constexpr (!OnlyQv) {
                    flash::gemm<true, -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
                }
                if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
                if constexpr(!HasQv) {
                    if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_v, smem_pipe_read_v); }
                }
                flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
                warp_scheduler_barrier_arrive();
                warpgroup_wait<1>();
                pipeline_k.consumer_release(smem_pipe_read);  // release K
                if constexpr (HasQv) {
                    warpgroup_wait<0>();
                    pipeline_v.consumer_release(smem_pipe_read_v);  // release V
                    consumer_wait(pipeline_v, smem_pipe_read);
                    flash::gemm</*zero_init=*/OnlyQv, /*wg_wait=*/0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
                }
                scoremod_premask_fn(tSrS);
                if constexpr (Has_sparse_mask) {
                    consumer_wait(pipeline_mask, smem_pipe_read);
                }
                mask_fn(tSrS, n_block);
                if constexpr (Has_sparse_mask) {
                    pipeline_mask.consumer_release(smem_pipe_read); // release mask
                }
                cute::copy(softmax.template max_get_scale</*Is_first=*/false, Check_inf>(tSrS), scores_scale);
                if constexpr (LargeHeadDimV) { store_scales(scores_scale, smem_pipe_read_v.index()); }
                softmax.template online_softmax</*Is_first=*/false, Check_inf>(tSrS);
                if constexpr (!HasQv) {
                    warpgroup_wait<0>();
                    pipeline_v.consumer_release(smem_pipe_read_v);  // release V
                }
                if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
                convert_type_out(make_tensor(tSrS.data(), tOrP.layout()), tOrP);
                if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
                if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
                if constexpr (!RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
                if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
            };

            // When Has_sparse_mask is true, apply sparse_mask for all iterations
            // (Is_causal and Is_local are both false in this case, so we need a separate branch)
            if constexpr (Has_sparse_mask) {
                auto sparse_mask_fn = [&](auto& tSrS, int n_block) {
                    uint32_t const* mask_ptr = reinterpret_cast<uint32_t const*>(
                        shared_storage.tensors.mainloop.smem_mask.data() +
                        smem_pipe_read.index() * (kBlockM * kNumInt32PerBlock)
                    );
                    sparse_mask.template apply<false /*Seqlenk_mask*/>(tSrS, m_block, n_block, mask_ptr);
                };
                #pragma unroll 1
                for (; n_block >= n_block_min; --n_block) {
                    fwd_step(n_block, sparse_mask_fn, cute::true_type{} /*check_inf*/);
                }
            } else {
                if constexpr (Is_causal || Is_local) { // Separate iterations with causal or local masking
                    auto mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block); };
                    int n_block_min_causal_local_mask;
                    {
                        int const n_idx_cm = m_idx_min + seqlen_k - seqlen_q;
                        int n_idx_right = !Is_local ? n_idx_cm : n_idx_cm + params.window_size_right;
                        if constexpr (Is_local) { if (params.attention_chunk_divmod.divisor > 0) { n_idx_right = std::min(n_idx_right, flash::round_up(params.attention_chunk_divmod, n_idx_cm)); } }
                        n_block_min_causal_local_mask = std::max(n_block_min, n_idx_right / kBlockN);
                    }
                    #pragma unroll 1
                    for (; n_block >= n_block_min_causal_local_mask; --n_block) {
                        fwd_step(n_block, mask_fn, cute::true_type{} /*check_inf*/);
                    }
                }

                int n_block_min_before_local_mask;
                {
                    int const n_idx_bm = m_idx_max + seqlen_k - seqlen_q;
                    int n_idx_left = !Is_local ? n_idx_bm : n_idx_bm - params.window_size_left;
                    if constexpr (Is_local) { if (params.attention_chunk_divmod.divisor > 0) { n_idx_left = std::max(n_idx_left, flash::round_down(params.attention_chunk_divmod, n_idx_bm)); } }
                    n_block_min_before_local_mask = !Is_local ? n_block_min : std::max(n_block_min, cute::ceil_div(n_idx_left, kBlockN));
                }
                auto no_mask_fn = [](auto& tSrS, int n_block) { };
                #pragma unroll 1
                for (; n_block >= n_block_min_before_local_mask; --n_block) {
                    fwd_step(n_block, no_mask_fn, cute::false_type{} /*check_inf*/);
                }
                // Separate masking iterations on the left for local attention
                if constexpr (Is_local) {
                    auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, false /*Causal_mask*/, Is_local>(tSrS, m_block, n_block); };
                    #pragma unroll 1
                    for (; n_block >= n_block_min; --n_block) {
                        fwd_step(n_block, local_mask_fn, cute::bool_constant<Is_local>{} /*check_inf*/);
                    }
                }
            }
            // Tell producers that smem_q is ready
            cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
            if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
            if constexpr (!HasQv) { consumer_wait(pipeline_v, smem_pipe_read); }
            flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read.index()), tOrO);
            float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
            cute::copy(softmax.finalize(v_descale), scores_scale);
            if constexpr (LargeHeadDimV) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
                store_scales(scores_scale, smem_pipe_read.index());
                cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
            }
            warpgroup_wait<0>();
            pipeline_v.consumer_release(smem_pipe_read);  // release V, otherwise producers will hang
            softmax.rescale_o(tOrO, scores_scale);
            if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
            ++smem_pipe_read;

        } else {  // No intra-WG overlap

            warp_scheduler_barrier_sync();

            auto fwd_step = [&](int const n_block, auto mask_fn, auto is_first_iter_type, auto check_inf_type) {
                static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
                static constexpr bool Check_inf = decltype(check_inf_type)::value;
                auto smem_pipe_read_prev = smem_pipe_read;
                if constexpr (!Is_first_iter) { ++smem_pipe_read; }
                Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                consumer_wait(pipeline_k, smem_pipe_read);
                if constexpr (!OnlyQv) {
                    flash::gemm<true, -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
                }
                if constexpr (!HasQv) {
                    warp_scheduler_barrier_arrive();
                    warpgroup_wait<0>();
                    pipeline_k.consumer_release(smem_pipe_read);  // release K
                } else {
                    if constexpr (Is_first_iter) {
                        shared_storage.pipelines.barrier_Qv.wait(work_idx % 2);
                    }
                    consumer_wait(pipeline_v, smem_pipe_read);
                    flash::gemm</*zero_init=*/OnlyQv, /*wg_wait=*/-1>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
                    warp_scheduler_barrier_arrive();
                    warpgroup_wait<1>();
                    pipeline_k.consumer_release(smem_pipe_read);  // release K
                    warpgroup_wait<0>();
                }
                scoremod_premask_fn(tSrS);
                if constexpr (Has_sparse_mask) {
                    consumer_wait(pipeline_mask, smem_pipe_read);
                }
                mask_fn(tSrS, n_block);
                if constexpr (Has_sparse_mask) {
                    pipeline_mask.consumer_release(smem_pipe_read); // release mask
                }
                Tensor scores_scale = softmax.template max_get_scale</*Is_first=*/Is_first_iter, Check_inf>(tSrS);
                if constexpr (LargeHeadDimV && !Is_first_iter) { store_scales(scores_scale, smem_pipe_read_prev.index()); }
                softmax.template online_softmax</*Is_first=*/Is_first_iter, Check_inf>(tSrS);
                if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
                Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
                Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
                convert_type_out(tOrP_acc, tOrP);
                if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
                if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
                if constexpr (!Is_first_iter) { softmax.rescale_o(tOrO, scores_scale); }
                if constexpr (!MmaPV_is_RS && !MmaPV_use_RS_WG1) { arrive_on_P_write_barrier(); }
                if constexpr (!HasQv) { consumer_wait(pipeline_v, smem_pipe_read); }
                warp_scheduler_barrier_sync();
                if constexpr (!MmaPV_use_RS_WG1) {
                    flash::gemm</*zero_init=*/Is_first_iter, /*wg_wait=*/-1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read.index()), tOrO);
                } else {
                    TiledMmaPV_RS tiled_mma_pv_rs;
                    flash::gemm</*zero_init=*/Is_first_iter, /*wg_wait=*/-1>(tiled_mma_pv_rs, tOrP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
                }
                if constexpr (!MmaPV_is_RS && MmaPV_use_RS_WG1) { arrive_on_P_write_barrier(); }
                warpgroup_wait<0>();
                pipeline_v.consumer_release(smem_pipe_read);  // release V
            };

            // First iteration mask function: use sparse_mask when Has_sparse_mask
            auto first_iter_mask_fn = [&](auto& tSrS, int n_block) {
                if constexpr (Has_sparse_mask) {
                    uint32_t const* mask_ptr = reinterpret_cast<uint32_t const*>(
                        shared_storage.tensors.mainloop.smem_mask.data() +
                        smem_pipe_read.index() * (kBlockM * kNumInt32PerBlock)
                    );
                    sparse_mask.template apply<true /*Seqlenk_mask*/>(tSrS, m_block, n_block, mask_ptr);
                } else {
                    mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
                }
            };
            fwd_step(n_block, first_iter_mask_fn, cute::true_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/);
            --n_block;
            if constexpr (Is_causal || Is_local) { // Separate iterations with causal or local masking
                auto mask_fn = [&](auto& tSrS, int n_block) {
                    if constexpr (Has_sparse_mask) {
                        uint32_t const* mask_ptr = reinterpret_cast<uint32_t const*>(
                            shared_storage.tensors.mainloop.smem_mask.data() +
                            smem_pipe_read.index() * (kBlockM * kNumInt32PerBlock)
                        );
                        sparse_mask.template apply<false /*Seqlenk_mask*/>(tSrS, m_block, n_block, mask_ptr);
                    } else {
                        mask.template apply<false /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
                    }
                };
                int n_block_min_causal_local_mask;
                {
                    int const n_idx_cm = m_idx_min + seqlen_k - seqlen_q;
                    int n_idx_right = !Is_local ? n_idx_cm : n_idx_cm + params.window_size_right;
                    if constexpr (Is_local) { if (params.attention_chunk_divmod.divisor > 0) { n_idx_right = std::min(n_idx_right, flash::round_up(params.attention_chunk_divmod, n_idx_cm)); } }
                    n_block_min_causal_local_mask = std::max(n_block_min, n_idx_right / kBlockN);
                }
                #pragma unroll 1
                for (; n_block >= n_block_min_causal_local_mask; --n_block) {
                    fwd_step(n_block, mask_fn, cute::false_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/);
                }
            }
            int n_block_min_before_local_mask;
            {
                int const n_idx_bm = m_idx_max + seqlen_k - seqlen_q;
                int n_idx_left = !Is_local ? n_idx_bm : n_idx_bm - params.window_size_left;
                if constexpr (Is_local) { if (params.attention_chunk_divmod.divisor > 0) { n_idx_left = std::max(n_idx_left, flash::round_down(params.attention_chunk_divmod, n_idx_bm)); } }
                n_block_min_before_local_mask = !Is_local ? n_block_min : std::max(n_block_min, cute::ceil_div(n_idx_left, kBlockN));
            }
            auto no_mask_fn = [](auto& tSrS, int n_block) { };
            #pragma unroll 1
            for (; n_block >= n_block_min_before_local_mask; --n_block) {
                fwd_step(n_block, no_mask_fn, cute::false_type{} /*is_first_iter*/, cute::false_type{} /*check_inf*/);
            }
            // Separate masking iterations on the left for local attention
            if constexpr (Is_local) {
                auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, false /*Causal_mask*/, Is_local>(tSrS, m_block, n_block); };
                #pragma unroll 1
                for (; n_block >= n_block_min; --n_block) {
                    fwd_step(n_block, local_mask_fn, cute::false_type{} /*is_first_iter*/, cute::bool_constant<Is_local>{} /*check_inf*/);
                }
            }
            warp_scheduler_barrier_arrive();
            // Tell producers that smem_q is ready
            cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
            float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
            Tensor scores_scale = softmax.finalize(v_descale);
            if constexpr (LargeHeadDimV) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
                store_scales(scores_scale, smem_pipe_read.index());
                cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
            }
            softmax.rescale_o(tOrO, scores_scale);
            if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
            ++smem_pipe_read;
        }
        ++work_idx;
        return true;
    }

    template <typename SharedStorage, typename FrgTensorO, typename Softmax>
    CUTLASS_DEVICE bool
    mma_pv(Params const& params,
           MainloopPipelineV pipeline_v,
           PipelineState& smem_pipe_read,
           FrgTensorO& tOrO,
           Softmax& softmax,
           int const thread_idx,
           SeqlenInfo_t const& seqlen_info,
           cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
           SharedStorage& shared_storage
           ) {
        static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");
        // can't use auto [m_block, ...] = block_coord since structured binding cannot be captured in lambda
        int const m_block = get<0>(block_coord);
        int const bidb = get<2>(block_coord);
        int const split_idx = get<3>(block_coord);
        auto [n_block_min, n_block_max, n_offset_pv] = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        // It's possible to have n_block_max <= n_block_min. We don't want to load Q or change any barrier
        if constexpr (Is_causal || Is_local || Varlen || Split) {
            if (n_block_max <= n_block_min) { return false; }
        }

        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
        Tensor sP = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_p.data()), SmemLayoutP{});
        Tensor sScale = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_scale.data()), SmemLayoutScale{});
        static constexpr int MmaWarpGroups = size(TiledMmaPV{}) / cutlass::NumThreadsPerWarpGroup;
        Layout warp_group_thread_layout = make_layout(make_shape(Int<MmaWarpGroups>{}),
                                                      make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));

        int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        TiledMmaPV tiled_mma_pv;
        auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));

        // Allocate "fragments/descriptors"
        Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
        Tensor tOsP = wg_mma_pv.partition_fragment_A(sP);

        // For load scales to smem, pretend thread_idx is thread_idx % 128
        auto thread_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx % cutlass::NumThreadsPerWarpGroup);
        Tensor taccOcO = thread_mma_pv.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        auto load_scales = [&](auto& scales, int stage) {
            static_assert(CUTE_STATIC_V(size(scales)) == CUTE_STATIC_V(size(taccOcO_row)));
            #pragma unroll
            for (int mi = 0; mi < size(taccOcO_row); ++mi) {
                scales(mi) = sScale(get<0>(taccOcO_row(mi)), stage);
            }
        };

        // clear(tOrO);
        // tiled_mma_pv.accumulate_ = GMMA::ScaleOut::Zero;

        typename Softmax::TensorT scores_scale;

        int n_block = n_block_max - 1;
        // If HasQv, then by the time P is ready, V must have been ready as well
        if constexpr (!HasQv) { pipeline_v.consumer_wait(smem_pipe_read); }
        cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
        flash::gemm</*zero_init=*/true, /*wg_wait=*/0>(tiled_mma_pv, tOsP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
        cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
        pipeline_v.consumer_release(smem_pipe_read);  // release V
        --n_block;

        #pragma unroll 1
        for (; n_block >= n_block_min; --n_block) {
            cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
            load_scales(scores_scale, smem_pipe_read.index());
            softmax.rescale_o(tOrO, scores_scale);
            ++smem_pipe_read;
            if constexpr (!HasQv) {
                auto barrier_state = pipeline_v.consumer_try_wait(smem_pipe_read);
                pipeline_v.consumer_wait(smem_pipe_read, barrier_state);
            }
            flash::gemm</*zero_init=*/false, /*wg_wait=*/0>(tiled_mma_pv, tOsP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
            cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
            pipeline_v.consumer_release(smem_pipe_read);  // release V
        };
        cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
        load_scales(scores_scale, smem_pipe_read.index());
        cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
        softmax.rescale_o(tOrO, scores_scale);
        if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
        ++smem_pipe_read;
        return true;
    }

    template <typename SharedStorage>
    CUTLASS_DEVICE bool
    load_kv_new(Params const& params,
         MainloopPipelineKVNew pipeline_k_new,
         MainloopPipelineKVNew pipeline_v_new,
         PipelineState& smem_pipe_write,
         SharedStorage &shared_storage,
         SeqlenInfo_t const& seqlen_info,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
         int const work_idx
         ) {

        auto [m_block, bidh, bidb, split_idx] = block_coord;
        auto [n_block_new_min, n_block_new_max] = BlockMN_t::get_n_block_k_new_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);

        if (n_block_new_max <= n_block_new_min) { return false; }

        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sVt = [&] {
            if constexpr (!Transpose_V) {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
            } else {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVt{});
            }
        }();

        // int const thread_idx = threadIdx.x % NumProducerThreads;
        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;

        // Prepare the TMA loads
        uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
        constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
        uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};

        bool const is_varlen_k_new = Varlen && params.cu_seqlens_k_new;
        Tensor mKnew_TMA = params.tma_load_K_new.get_tma_tensor(params.shape_K_new)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);
        auto shape_Vnew = make_shape(params.headdim_v, get<0>(params.shape_K_new), get<2>(params.shape_K_new), get<3>(params.shape_K_new));
        Tensor mVnewt_TMA = params.tma_load_V_new.get_tma_tensor(shape_Vnew)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);

        Tensor gKnew_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k_new, _0{}), mKnew_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
        Tensor gVnewt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k_new), mVnewt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _));  // (K, N, _)

        auto block_tma_K_new = params.tma_load_K_new.get_slice(cluster_local_block_id.x);
        Tensor tKgKnew_TMA = group_modes<0, 3>(block_tma_K_new.partition_S(gKnew_TMA));  // (TMA, k)
        Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K_new.partition_D(sK));  // (TMA, PIPE)
        auto block_tma_V_new = params.tma_load_V_new.get_slice(cluster_local_block_id.x);
        Tensor tVgVnewt_TMA = group_modes<0, 3>(block_tma_V_new.partition_S(gVnewt_TMA));  // (TMA, k)
        Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V_new.partition_D(sVt));  // (TMA, PIPE)

        uint16_t mcast_mask_kv = 0;
        if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
            auto block_layout = Layout<ClusterShape>{}; // (m,n) -> block_id
            for (int m = 0; m < size<0>(block_layout); ++m) {
                mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
            }
        }

        auto load_K_new = [&] (int const n_block, auto const& smem_pipe_write) {
            pipeline_k_new.producer_acquire(smem_pipe_write);
            copy(params.tma_load_K_new.with(*pipeline_k_new.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_FIRST),
                tKgKnew_TMA(_, n_block), tKsK_TMA(_, smem_pipe_write.index()));
        };

        auto load_V_new = [&] (int const n_block, auto const& smem_pipe_write) {
            pipeline_v_new.producer_acquire(smem_pipe_write);
            copy(params.tma_load_V_new.with(*pipeline_v_new.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_FIRST),
                tVgVnewt_TMA(_, n_block), tVsVt_TMA(_, smem_pipe_write.index()));
        };

        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        // If this is true, we're guaranteed that only the first warp will execute this function
        static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
        bool should_load_KV = (SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync();

        int n_block = n_block_new_max - 1;
        // Need to wait for barrier_O even before load_K_new since the pipelines for AppendKV
        // and the main attention are not the same. We want to make sure the consumers
        // have finished reading all smem_k and smem_v for the previous iteration.
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
        if (should_load_KV) { load_K_new(n_block, smem_pipe_write); }
        // if (thread_idx == 0) { printf("Producer: Done loading K, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
        if (should_load_KV) { load_V_new(n_block, smem_pipe_write); }
        // if (thread_idx == 0) { printf("Producer: Done loading V, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
        ++smem_pipe_write;
        --n_block;
        // if (thread_idx == 0) { printf("Producer: before for loop\n"); }
        #pragma unroll 1
        for (; n_block >= n_block_new_min; --n_block) {
            if (should_load_KV) {
                load_K_new(n_block, smem_pipe_write);
                // if (thread_idx == 0) { printf("Producer: Done loading K, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
                load_V_new(n_block, smem_pipe_write);
                // if (thread_idx == 0) { printf("Producer: Done loading V, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
            }
            ++smem_pipe_write;
        }
        // if (thread_idx == 0) { printf("Producer: after for loop\n"); }
        // At the end, all threads have the correct smem_pipe_write.
        return true;
    }

    template <typename SharedStorage>
    CUTLASS_DEVICE bool
    store_kv_new(Params const& params,
                 MainloopPipelineKVNew pipeline_k_new,
                 MainloopPipelineKVNew pipeline_v_new,
                 PipelineState& smem_pipe_read,
                 int const thread_idx,
                 SharedStorage &shared_storage,
                 SeqlenInfo_t const& seqlen_info,
                 cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord
    ) {
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        auto [n_block_new_min, n_block_new_max] = BlockMN_t::get_n_block_k_new_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        if (n_block_new_max <= n_block_new_min) { return false; }

        // as_position_independent_swizzle_tensor makes address calculation easier
        Tensor sK = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{}));
        // We want to use SmemLayoutVCpAsync to have shape (kBlockN, kHeadDim) instead of (kHeadDim, kBlockN)
        Tensor sV = [&] {
            if constexpr (!Transpose_V) {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVCpAsync{}));
            } else {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVCpAsync{}));
            }
        }();

        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
        int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];

        bool const is_varlen_k = Varlen && params.cu_seqlens_k;
        Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
        auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
        Tensor mV = make_tensor(make_gmem_ptr(params.ptr_V), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);

        int const offset_k = seqlen_info.offset_k + seqlen_info.seqlen_k_og;
        Tensor gK = local_tile(domain_offset(make_coord(offset_k, _0{}), mK), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
        Tensor gV = local_tile(domain_offset(make_coord(offset_k, _0{}), mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));  // (N, K_v, _)

        static constexpr int kBlockN = get<1>(TileShape_MNK{});
        static constexpr int kHeadDim = get<2>(TileShape_MNK{});
        int const seqlen_k_new = seqlen_info.seqlen_k_new;
        using Rotary_t = Rotary<kBlockN, kHeadDim, NumMmaThreads, Element>;
        Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
                        params.ptr_rotary_sin, params.stride_rotary_sin,
                        params.is_rotary_interleaved, thread_idx, seqlen_k_new,
                        seqlen_info.seqlen_rotary);

        // This is used to index into the batch dimension of mK and mV
        int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;

        using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumMmaThreads, Element, true /*KV_Same_Iter*/, 2 /*LoadsPerRow_LB*/>;
        PagedKVManager_t paged_kv_manager(
            params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
            params.ptr_K, params.shape_K, params.stride_K,
            params.ptr_V, params.headdim_v, params.stride_V,
            params.page_size_divmod, params.blockN_per_page_size_divmod,
            bidb_kv, bidh_kv, thread_idx, seqlen_k_new, offset_k, bidb_kv_idx
            // passing offset_k instead of leftpad_k will move the PageTable pointer to the right position
        );

        if constexpr (UseSchedulerBarrier) {
            // WG1 already got the very first signal from mma_init(), but we'll be using the same NamedBarrier.
            // So we'll need to "cancel it out" here and then re-signal it at the end.
            if (flash::canonical_warp_group_idx_nosync() == 1) {
                cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) /*id*/);
            }
        }

        static_assert(std::is_same_v<GmemLayoutAtom, typename Rotary_t::LayoutAtom>);
        static_assert(!PagedKVNonTMA || std::is_same_v<GmemLayoutAtom, typename PagedKVManager_t::GmemLayoutAtomKVCpAsync>);
        GmemTiledCopyAppendKV gmem_tiled_copy_kv;
        auto gmem_thr_copy_kv = gmem_tiled_copy_kv.get_thread_slice(thread_idx);
        Tensor tKsK = gmem_thr_copy_kv.partition_S(sK);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tKgK = gmem_thr_copy_kv.partition_D(gK);
        Tensor tVsV = gmem_thr_copy_kv.partition_S(sV);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tVgV = gmem_thr_copy_kv.partition_D(gV);
        Tensor cK = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tKcK = gmem_thr_copy_kv.partition_D(cK);
        Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));
        #pragma unroll
        for (int k = 0; k < size(tKpK); ++k) { tKpK(k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(params.shape_K); }
        Tensor cV = cute::make_identity_tensor(select<2, 1>(TileShape_MNK_PV{}));  // (BLK_N,BLK_K_V) -> (blk_n,blk_k_v)
        Tensor tVcV = cute::conditional_return<SameHeadDim>(tKcK, gmem_thr_copy_kv.partition_D(cV));
        Tensor tVpV_ = make_tensor<bool>(make_shape(size<2>(tVsV)));
        #pragma unroll
        for (int k = 0; k < size(tVpV_); ++k) { tVpV_(k) = get<1>(tVcV(_0{}, _0{}, k)) < params.headdim_v; }
        Tensor tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);

        auto store_K = [&] (int const n_block, auto const& smem_pipe_read) {
            int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
            if (get<1>(params.shape_rotary) <= 0) {
                pipeline_k_new.consumer_wait(smem_pipe_read);
                Tensor tKsK_cur = tKsK(_, _, _, smem_pipe_read.index());
                if constexpr (!PagedKVNonTMA) {
                    Tensor tKgK_cur = tKgK(_, _, _, n_block);
                    // Clear_OOB_K must be false since we don't want to write zeros to gmem
                    flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                        gmem_tiled_copy_kv, tKsK_cur, tKgK_cur, tKcK, tKpK, std::min(seqlen_k_new - n_block * kBlockN, kBlockN)
                    );
                } else {
                    paged_kv_manager.store_K(n_block, tKsK_cur);
                }
            } else {
                Tensor gK_cur = gK(_, _, n_block);
                auto tPrKPtr = cute::conditional_return<PagedKVNonTMA>(paged_kv_manager.compute_K_ptr(), nullptr);
                if (params.is_rotary_interleaved) {
                    auto [tRrCos, tRrSin] = rotary.template load_cos_sin<true /*kInterleaved*/>(n_block);
                    pipeline_k_new.consumer_wait(smem_pipe_read);
                    rotary.template apply_K_interleaved<PagedKVNonTMA>(sK(_, _, smem_pipe_read.index()), gK_cur, tKpK, tRrCos, tRrSin, tPrKPtr, n_block);
                } else {
                    auto [tRrCosCont, tRrSinCont] = rotary.template load_cos_sin<false /*kInterleaved*/>(n_block);
                    pipeline_k_new.consumer_wait(smem_pipe_read);
                    rotary.template apply_K_contiguous<PagedKVNonTMA>(sK(_, _, smem_pipe_read.index()), gK_cur, tKpK, tRrCosCont, tRrSinCont, tPrKPtr, n_block, get<1>(params.shape_K));
                }
            }
            // Without this fence I'm getting race condition when seqlen_k is large
            cutlass::arch::fence_view_async_shared();
            // Very important: PipelineTmaAsync::consumer_release assumes that the warpgroup is synchronized
            // before calling.
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync() /*id*/);
            pipeline_k_new.consumer_release(smem_pipe_read);
            // if (thread_idx == 0) { print_tensor(tKpK); printf("\n"); printf("seqlen_limit = %d\n", seqlen_k_new - n_block * kBlockN);}
        };

        auto store_V = [&] (int const n_block, auto const& smem_pipe_read) {
            pipeline_v_new.consumer_wait(smem_pipe_read);
            int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
            Tensor tVsV_cur = tVsV(_, _, _, smem_pipe_read.index());
            if constexpr (!PagedKVNonTMA) {
                Tensor tVgV_cur = tVgV(_, _, _, n_block);
                // Clear_OOB_K must be false since we don't want to write zeros to gmem
                flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                    gmem_tiled_copy_kv, tVsV_cur, tVgV_cur, tVcV, tVpV, n_limit);
            } else {
                paged_kv_manager.store_V(n_block, tVsV_cur);
            }
            cutlass::arch::fence_view_async_shared();
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync() /*id*/);
            pipeline_v_new.consumer_release(smem_pipe_read);
        };

        #pragma unroll 1
        for (int n_block = n_block_new_max - 1; n_block >= n_block_new_min; --n_block) {
            if constexpr (PagedKVNonTMA) { paged_kv_manager.template load_page_table<true /*Seqlenk_mask*/>(n_block); }
            store_K(n_block, smem_pipe_read);
            // if (thread_idx == 0) { printf("Done storing K, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
            store_V(n_block, smem_pipe_read);
            // if (thread_idx == 0) { printf("Done storing V, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
            ++smem_pipe_read;
        }
        // if (thread_idx == 0) { printf("After for loop\n"); }

        // Re-signaling the NamedBarrier that we "canceled out"
        if constexpr (UseSchedulerBarrier) {
            if (flash::canonical_warp_group_idx_nosync() == 1) {
                cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) /*id*/);
            }
        }

        return true;

    }

};

} // namespace flash


''',
'mask.h': r'''

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"  // For cutlass::FastDivmod

#include "utils.h"

namespace flash {

using namespace cute;

template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma, bool SwapAB=false>
struct Mask {

    static_assert(!(PackGQA && SwapAB), "Cannot be both PackGQA and SwapAB");

    int const thread_idx;
    int const seqlen_q, seqlen_k;
    int const window_size_left, window_size_right, sink_token_length;
    cutlass::FastDivmod const attention_chunk_divmod;
    cutlass::FastDivmod const qhead_per_khead_divmod;

    CUTLASS_DEVICE
    Mask(const int thread_idx, const int seqlen_q, const int seqlen_k,
         const int window_size_left, const int window_size_right, const int sink_token_length,
         cutlass::FastDivmod const &attention_chunk_divmod,
         cutlass::FastDivmod const &qhead_per_khead_divmod)
        : thread_idx(thread_idx)
        , seqlen_q(seqlen_q)
        , seqlen_k(seqlen_k)
        , window_size_left(window_size_left)
        , window_size_right(window_size_right)
        , sink_token_length(sink_token_length)
        , attention_chunk_divmod(attention_chunk_divmod)
        , qhead_per_khead_divmod(qhead_per_khead_divmod)
    {
    };

    template <bool Seqlenk_mask=false, bool Causal_mask=false, bool Local_mask=false,
        typename Engine, typename Layout>
    CUTLASS_DEVICE
    void apply(Tensor<Engine, Layout> &tSrS, const int m_block, const int n_block) const {
        static_assert(!(Causal_mask && Local_mask), "Cannot be both causal and local");
        static_assert(Layout::rank == 3, "Only support 3D Tensor");
        if (!Seqlenk_mask && !Causal_mask && !Local_mask) { return; }

        auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
        auto thread0_mma = TiledMma{}.get_thread_slice(_0{});

        static constexpr int Row = !SwapAB ? 0 : 1, Col = !SwapAB ? 1 : 0;

        Tensor cS = cute::make_identity_tensor(Shape<Int<!SwapAB ? kBlockM : kBlockN>, Int<!SwapAB ? kBlockN : kBlockM>>{});
        Tensor tScS = thread_mma.partition_C(cS);
        Tensor tSrS_rowcol = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol</*Transposed=*/SwapAB>(tSrS.layout()));
        Tensor tScS_rowcol = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol</*Transposed=*/SwapAB>(tScS.layout()));
        Tensor t0ScS = thread0_mma.partition_C(cS);
        Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), flash::convert_layout_acc_rowcol</*Transposed=*/SwapAB>(t0ScS.layout()));
        // We want to use the col indices of thread0 to compare, since that is known at compile time.
        // So we subtract the limit by the first col index of this thread (get<Col>(tScS_rowcol(_0{}, _0{})))
        int const thread_col_offset = get<Col>(tScS_rowcol(_0{}, _0{}));
        int const seqlenk_col_limit = seqlen_k - n_block * kBlockN - thread_col_offset;
        if constexpr (!Causal_mask && !Local_mask) {
            if constexpr (Seqlenk_mask) {  // Just masking based on col
                #pragma unroll
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    if (int(get<Col>(t0ScS_rowcol(_0{}, n))) >= seqlenk_col_limit) {
                        #pragma unroll
                        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) { tSrS_rowcol(m, n) = -INFINITY; }
                    }
                }
            }
        } else {  // mask based on both row and col
            if constexpr (!SwapAB) {
                // If PackGQA, we split the work of compute divmod among threads in the same row
                static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
                static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
                static_assert(!PackGQA || CUTE_STATIC_V(size<0>(tSrS_rowcol)) <= kMmaThreadsPerRow);
                int mma_m_idx;
                // Might get OOB but it's ok since we'll check it later
                if constexpr (PackGQA) {
                    mma_m_idx = qhead_per_khead_divmod.divide(m_block * kBlockM + get<Row>(tScS_rowcol(thread_idx % kMmaThreadsPerRow, _0{})));
                }
                int const causal_row_offset = 1 + seqlen_k - n_block * kBlockN - seqlen_q - thread_col_offset;
                if constexpr (Causal_mask) {
                    #pragma unroll
                    for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
                        int const row_idx = !PackGQA
                            ? get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM
                            :  __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
                        int const col_limit_right = !Seqlenk_mask
                            ? row_idx + causal_row_offset
                            : __viaddmin_s32(row_idx, causal_row_offset, seqlenk_col_limit);
                        #pragma unroll
                        for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                            if (int(get<Col>(t0ScS_rowcol(_0{}, n))) >= col_limit_right) { tSrS_rowcol(m, n) = -INFINITY; }
                        }
                    }
                } else {
                    int const local_row_offset_right = causal_row_offset + window_size_right;
                    int const local_row_offset_left = causal_row_offset - 1 - window_size_left;
                    int const col_limit_sink = sink_token_length - n_block * kBlockN;  // TODO: subtract thread_col_offset?
                    #pragma unroll
                    for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
                        int const row_idx = !PackGQA
                            ? get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM
                            :  __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
                        int col_limit_right = !Seqlenk_mask
                            ? row_idx + local_row_offset_right
                            : __viaddmin_s32(row_idx, local_row_offset_right, seqlenk_col_limit);
                        int col_limit_left = row_idx + local_row_offset_left;
                        if (attention_chunk_divmod.divisor > 0) {
                            int col_limit_left_chunk = flash::round_down(attention_chunk_divmod, row_idx + seqlen_k - seqlen_q) - n_block * kBlockN - thread_col_offset;
                            col_limit_left = std::max(col_limit_left, col_limit_left_chunk);
                            col_limit_right = std::min(col_limit_right, col_limit_left_chunk + attention_chunk_divmod.divisor);
                        }
                        #pragma unroll
                        for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                            int const col_idx = int(get<Col>(t0ScS_rowcol(m, n)));
                            if (col_idx >= col_limit_right || (col_idx < col_limit_left && col_idx >= col_limit_sink)) { tSrS_rowcol(m, n) = -INFINITY; }
                        }
                    }
                }
            } else {
                // TODO: backward does not support attention_chunk yet
                int const thread_row_offset = get<Row>(tScS_rowcol(_0{}, _0{}));
                int const causal_row_offset = seqlenk_col_limit - seqlen_q + m_block * kBlockM + thread_row_offset;
                if constexpr (Causal_mask) {
                    #pragma unroll
                    for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                        int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));
                        // If col0 is beyond the column limit, we want to mask out the entire column, by setting
                        // row limit to be kBlockM.
                        int const row_limit_top = col0 >= seqlenk_col_limit ? kBlockM : col0 - causal_row_offset;
                        #pragma unroll
                        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
                            if (int(get<Row>(t0ScS_rowcol(m, _0{}))) < row_limit_top) { tSrS_rowcol(m, n) = -INFINITY; }
                        }
                    }
                } else {
                    int const col_limit_sink = sink_token_length - n_block * kBlockN - thread_col_offset;
                    #pragma unroll
                    for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                        int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));
                        // If col0 is beyond the column limit, we want to mask out the entire column, by setting
                        // row limit to be kBlockM.
                        int const row_limit_top = col0 >= seqlenk_col_limit ? kBlockM : col0 - causal_row_offset - window_size_right;
                        int const row_limit_bot = col0 < col_limit_sink ? kBlockM : col0 - causal_row_offset + window_size_left;
                        #pragma unroll
                        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
                            int const row_idx = int(get<Row>(t0ScS_rowcol(m, _0{})));
                            if (row_idx < row_limit_top || row_idx > row_limit_bot) { tSrS_rowcol(m, n) = -INFINITY; }
                        }
                    }
                }
            }
        }
    };

};

template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma, bool SwapAB=false>
struct SparseMask {
    static constexpr int kNumInt32PerBlock = (kBlockN + 31) / 32;

    int const thread_idx;
    int const seqlen_q, seqlen_k;
    int const max_k_blocks;
    cutlass::FastDivmod const qhead_per_khead_divmod;

    CUTLASS_DEVICE
    SparseMask(const int thread_idx, const int seqlen_q, const int seqlen_k,
               int const max_k_blocks,
               cutlass::FastDivmod const qhead_per_khead_divmod
            )
        : thread_idx(thread_idx)
        , seqlen_q(seqlen_q)
        , seqlen_k(seqlen_k)
        , max_k_blocks(max_k_blocks)
        , qhead_per_khead_divmod(qhead_per_khead_divmod)
    {
    }

    // smem_mask_ptr -> current smem in stage
    // Reordered layout: bits are grouped by quad_lane for optimal GMMA access
    //   For kBlockN=128 (4 words, 32 bits per quad_lane):
    //     - word0: quad_lane 0, word1: quad_lane 1, word2: quad_lane 2, word3: quad_lane 3
    //   For kBlockN=64 (2 words, 16 bits per quad_lane):
    //     - word0 low 16: quad_lane 0, word0 high 16: quad_lane 1
    //     - word1 low 16: quad_lane 2, word1 high 16: quad_lane 3
    template <bool Seqlenk_mask=false, typename Engine, typename Layout>
    CUTLASS_DEVICE
    void apply(Tensor<Engine, Layout> &tSrS, const int m_block, const int n_block,
               uint32_t const* __restrict__ smem_mask_ptr) const {

        auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
        auto thread0_mma = TiledMma{}.get_thread_slice(_0{});
        static constexpr int Row = !SwapAB ? 0 : 1, Col = !SwapAB ? 1 : 0;

        Tensor cS = cute::make_identity_tensor(Shape<Int<!SwapAB ? kBlockM : kBlockN>, Int<!SwapAB ? kBlockN : kBlockM>>{});
        Tensor tScS = thread_mma.partition_C(cS);
        Tensor t0ScS = thread0_mma.partition_C(cS);
        Tensor tSrS_rowcol = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol</*Transposed=*/SwapAB>(tSrS.layout()));
        Tensor tScS_rowcol = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol</*Transposed=*/SwapAB>(tScS.layout()));
        Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), flash::convert_layout_acc_rowcol</*Transposed=*/SwapAB>(t0ScS.layout()));

        static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});

        // Compute quad_lane from thread_col_offset (compile-time derivable per thread)
        // quad_lane 0,1,2,3 have thread_col_offset 0,2,4,6 respectively
        int const thread_col_offset = get<Col>(tScS_rowcol(_0{}, _0{}));
        int const quad_lane = thread_col_offset / 2;

        // For seqlenk_mask: use thread0's column indices (compile-time known) with adjusted limit
        int const seqlenk_col_limit = seqlen_k - n_block * kBlockN - thread_col_offset;

        const bool is_block_safe = n_block < max_k_blocks;

        #pragma unroll
        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
            int local_row = get<Row>(tScS_rowcol(m, _0{}));

            int global_row_idx;
            if constexpr (!PackGQA) {
                global_row_idx = local_row + m_block * kBlockM;
            } else {
                int mma_m_idx = qhead_per_khead_divmod.divide(m_block * kBlockM + local_row);
                global_row_idx = __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
            }

            bool const is_row_safe = (global_row_idx < seqlen_q) && is_block_safe;
            if (!is_row_safe) {
                #pragma unroll
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    tSrS_rowcol(m, n) = -INFINITY;
                }
                continue;
            }

            if constexpr (kBlockN == 128) {
                // Reordered layout: each quad_lane's 32 bits are in one word
                // Read only the word needed by this thread's quad_lane
                uint32_t const mask_word = smem_mask_ptr[local_row * 4 + quad_lane];

                #pragma unroll
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    // In reordered layout, bit index = n (compile-time known!)
                    bool const mask_bit = (mask_word >> n) & 1;

                    if constexpr (Seqlenk_mask) {
                        // Use thread0's column index (compile-time known) with adjusted limit
                        int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));
                        bool const is_valid = col0 < seqlenk_col_limit;
                        bool const final_keep = is_valid && mask_bit;
                        if (!final_keep) {
                            tSrS_rowcol(m, n) = -INFINITY;
                        }
                    } else {
                        if (!mask_bit) {
                            tSrS_rowcol(m, n) = -INFINITY;
                        }
                    }
                }
            } else if constexpr (kBlockN == 64) {
                // Reordered layout: quad_lane 0,1 share word0, quad_lane 2,3 share word1
                // Each quad_lane gets 16 bits (low or high half)
                int const word_idx = quad_lane / 2;
                int const half_idx = quad_lane % 2;
                uint32_t const full_word = smem_mask_ptr[local_row * 2 + word_idx];
                uint32_t const mask_word = half_idx ? (full_word >> 16) : full_word;

                #pragma unroll
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    // In reordered layout, bit index = n (compile-time known!)
                    bool const mask_bit = (mask_word >> n) & 1;

                    if constexpr (Seqlenk_mask) {
                        int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));
                        bool const is_valid = col0 < seqlenk_col_limit;
                        bool const final_keep = is_valid && mask_bit;
                        if (!final_keep) {
                            tSrS_rowcol(m, n) = -INFINITY;
                        }
                    } else {
                        if (!mask_bit) {
                            tSrS_rowcol(m, n) = -INFINITY;
                        }
                    }
                }
            } else {
                // General case for other kBlockN values (fallback to original logic)
                // This assumes the mask is NOT reordered for non-standard sizes
                #pragma unroll
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    int const token_in_block = int(get<Col>(tScS_rowcol(m, n)));
                    int const word_idx = token_in_block / 32;
                    int const bit_idx = token_in_block % 32;

                    bool const mask_bit = (smem_mask_ptr[local_row * kNumInt32PerBlock + word_idx] >> bit_idx) & 1;

                    if constexpr (Seqlenk_mask) {
                        bool const is_valid = (n_block * kBlockN + token_in_block < seqlen_k);
                        bool const final_keep = is_valid && mask_bit;
                        if (!final_keep) {
                            tSrS_rowcol(m, n) = -INFINITY;
                        }
                    } else {
                        if (!mask_bit) {
                            tSrS_rowcol(m, n) = -INFINITY;
                        }
                    }
                }
            }
        }
    }
};

} // namespace flash


''',
'named_barrier.hpp': r'''

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cutlass/arch/barrier.h"

namespace flash {

////////////////////////////////////////////////////////////////////////////////////////////////////

// cutlass::arch::NamedBarrier::sync/arrive are only enabled Sm90 even though they work
// for Sm80 as well. We reimplement them here, enabled for both Sm90 and Sm80.

CUTLASS_DEVICE
static void named_barrier_sync(uint32_t num_threads, uint32_t barrier_id_) {
    static constexpr uint32_t ReservedNamedBarrierCount = static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier);
    uint32_t barrier_id = barrier_id_ + ReservedNamedBarrierCount;
    asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(num_threads));
    cutlass::arch::synclog_emit_named_barrier_arrive_and_wait(__LINE__, num_threads, barrier_id);
}

CUTLASS_DEVICE
static void named_barrier_sync(uint32_t num_threads, cutlass::arch::ReservedNamedBarriers reserved_named_barriers) {
    uint32_t barrier_id = static_cast<uint32_t>(reserved_named_barriers);
    asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(num_threads));
    cutlass::arch::synclog_emit_named_barrier_arrive_and_wait(__LINE__, num_threads, barrier_id);
}

CUTLASS_DEVICE
static void named_barrier_arrive(uint32_t num_threads, uint32_t barrier_id_) {
    static constexpr uint32_t ReservedNamedBarrierCount = static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier);
    uint32_t barrier_id = barrier_id_ + ReservedNamedBarrierCount;
    cutlass::arch::synclog_emit_named_barrier_arrive(__LINE__, num_threads, barrier_id);
    asm volatile("bar.arrive %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}

CUTLASS_DEVICE
static void named_barrier_arrive(uint32_t num_threads, cutlass::arch::ReservedNamedBarriers reserved_named_barriers) {
    uint32_t barrier_id = static_cast<uint32_t>(reserved_named_barriers);
    cutlass::arch::synclog_emit_named_barrier_arrive(__LINE__, num_threads, barrier_id);
    asm volatile("bar.arrive %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}


////////////////////////////////////////////////////////////////////////////////////////////////////
// Enumerates the reserved named barriers to avoid potential conflicts

enum class FwdNamedBarriers {
    QueryEmpty = 0,
    WarpSchedulerWG1 = 1,
    WarpSchedulerWG2 = 2,
    WarpSchedulerWG3 = 3,
    AppendKV = 4,
    QueryRotated = 5,
    PFull = 6,
    PEmpty = 7,
};

enum class BwdNamedBarriers {
    KVEmpty = 0,
    PdS = 1,
    dQEmptyWG1 = 2,
    dQEmptyWG2 = 3,
    dQEmptyWG3 = 4,
    dQFullWG1 = 5,
    dQFullWG2 = 6,
    dQFullWG3 = 7,
};

} // flash


''',
'pack_gqa.h': r'''

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"  // For cutlass::FastDivmod

#include "utils.h"

namespace flash {

using namespace cute;

template <int kBlockM, int kHeadDim, int NumThreads, typename Element>
struct PackGQAManager {
    // We use CpAsync for Q, since TMA doesn't work there
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static constexpr int kGmemElemsPerStore = kGmemElemsPerLoad;
    static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    // In the case of PackGQA, this reduces the number of times we need to call divmod.
    static constexpr int kBytePerRow = kHeadDim * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");
    // We assume threads loading the same row are in the same warp. This is for an optimization in PagedKV where
    // these threads share the same page table entry and share the work of computing pointers to paged K and paged V.
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
    using GmemCopyAtomCpAsync = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, Element>;
    using GmemLayoutAtom = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyQCpAsync = decltype(
        make_tiled_copy(GmemCopyAtomCpAsync{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load

    // Was trying to have each WG loading Q to the rows in sQ that only that WG needs so that we only need
    // to sync within each WG, but didn't seem to be any faster.
    // using GmemLayoutAtomWG = Layout<Shape <Int<128 / kGmemThreadsPerRow>, Int<NumThreads / 128>, Int<kGmemThreadsPerRow> >,
    //     Stride<Int<kGmemThreadsPerRow>, _128, _1>>;
    // using GmemTiledCopyQCpAsyncWG = decltype(
    //     make_tiled_copy(GmemCopyAtomCpAsync{},
    //                     GmemLayoutAtomNew{},
    //                     Layout<Shape<_1, _1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load

    using GmemTiledCopyO = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));  // Val layout, 8 or 16 vals per store

    template <int NumThreadsPerRow=kGmemThreadsPerRow, typename Engine, typename Layout, typename TensorC>
    CUTLASS_DEVICE
    static auto
    compute_ptr(Tensor<Engine, Layout> &tensor, TensorC const &tRows,
                cutlass::FastDivmod const &qhead_per_khead_divmod, int const thread_idx, int const m_block) {
        // tensor of shape ((qhead_per_khead, seqlen_q))
        static constexpr int NumPtrPerThread = cute::ceil_div(CUTE_STATIC_V(cute::size(tRows)), NumThreadsPerRow);
        using TensorType = typename Engine::value_type;
        Tensor tPrPtr = make_tensor<TensorType const*>(Shape<Int<NumPtrPerThread>>{});
        #pragma unroll
        for (int i = 0; i < NumPtrPerThread; ++i) {
            int const row = i * NumThreads + get<0>(tRows(thread_idx % NumThreadsPerRow));
            int const idx = m_block * kBlockM + row;
            int m_idx, h_idx;
            m_idx = qhead_per_khead_divmod.divmod(h_idx, idx);
            tPrPtr[i] = &tensor(make_coord(make_coord(h_idx, m_idx)));
        }
        return tPrPtr;
    }


    template <typename TensormQ, typename TensorsQ>
    CUTLASS_DEVICE
    static void
    load_Q(TensormQ const &mQ,  // ((qhead_per_khead, seqlen_q), headdim)
           TensorsQ &sQ,  // (kBlockM, kHeadDim)
           cutlass::FastDivmod const &qhead_per_khead_divmod,
           int const thread_idx, int const seqlen_q, int const m_block
          )
    {
        GmemTiledCopyQCpAsync gmem_tiled_copy_Q_cp_async;
        // GmemTiledCopyQCpAsyncNew gmem_tiled_copy_Q_cp_async;
        auto gmem_thr_copy_Q_cp_async = gmem_tiled_copy_Q_cp_async.get_thread_slice(thread_idx);
        Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
        Tensor tQcQ = gmem_thr_copy_Q_cp_async.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        Tensor tQsQ = gmem_thr_copy_Q_cp_async.partition_D(sQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        // Tensor tQcQ_ = gmem_thr_copy_Q_cp_async.partition_S(cute::flat_divide(cQ, _64{}));       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        // Tensor tQsQ_ = gmem_thr_copy_Q_cp_async.partition_D(cute::flat_divide(sQ, _64{}));       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        // Tensor tQcQ = group_modes<1, rank(tQcQ_) - 1>(tQcQ_);
        // Tensor tQsQ = group_modes<1, rank(tQsQ_) - 1>(tQsQ_);
        Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
        #pragma unroll
        for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < size<1>(mQ); }

        // Similar to loading K and V when PagedKV, it's expensive to compute the pointers for Q.
        // We split the work among threads loading the same row of Q, then __shfl_sync the pointers.
        Tensor mQ_0 = mQ(_, _0{});
        Tensor tQcQ_row = tQcQ(_0{}, _, _0{});
        Tensor tPrQPtr = compute_ptr(mQ_0, tQcQ_row, qhead_per_khead_divmod, thread_idx, m_block);
        int const qhead_per_khead = qhead_per_khead_divmod.divisor;
        #pragma unroll
        for (int m = 0; m < size<1>(tQsQ); ++m) {
            int idx = m_block * kBlockM + get<0>(tQcQ(_0{}, m, _0{}));
            Element const* q_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrQPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            if (idx < seqlen_q * qhead_per_khead) {
                // if (thread_idx == 0) { printf("m: %d, m_idx: %d, h_idx: %d, q_ptr = %p, q_ptr_og = %p\n", m, m_idx, h_idx, q_ptr, &mQ_copy(0, make_coord(h_idx, m_idx), 0));}
                Tensor mQ_cur = make_tensor(make_gmem_ptr(q_ptr), Shape<Int<kHeadDim>>{});
                Tensor mQ_cur_copy = cute::tiled_divide(mQ_cur, Shape<Int<kGmemElemsPerLoad>>{});
                #pragma unroll
                for (int k = 0; k < size<2>(tQsQ); ++k) {
                    int ki = get<1>(tQcQ(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    // the "tiled_copy.with(tQpQ(k))"" will fill in zero for columns where tQpQ(k) is false
                    // TODO: check this
                    cute::copy(gmem_tiled_copy_Q_cp_async.with(tQpQ(k)), mQ_cur_copy(_, ki), tQsQ(_, m, k));
                }
            } // Don't need to fill in 0s for sQ since we're not gonna write the output to gmem for those rows
        }
    };

    template <typename TensormLSE, typename TensorsLSE, typename TiledMma>
    CUTLASS_DEVICE
    static void
    store_LSE(TensormLSE &mLSE,  // ((qhead_per_khead, seqlen_q))
              TensorsLSE const &tLSErLSE,  // (kBlockM) split across threads according to tiled_mma
              TiledMma tiled_mma,
              cutlass::FastDivmod const &qhead_per_khead_divmod,
              int const thread_idx, int const seqlen_o, int const m_block
             )
    {
        Tensor caccO = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma.partition_C(caccO);                           // (MMA,MMA_M,MMA_K)
        Tensor taccOcO_row = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()))(_, _0{});
        CUTE_STATIC_ASSERT_V(size(tLSErLSE) == size(taccOcO_row));                     // MMA_M

        // If PackGQA, we split the work of compute divmod among threads in the same row
        static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
        static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
        static_assert(CUTE_STATIC_V(size(tLSErLSE)) <= kMmaThreadsPerRow);
        static_assert(CUTE_STATIC_V(size(taccOcO_row)) <= kMmaThreadsPerRow);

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
    };

    template <typename TensormO, typename TensorrO>
    CUTLASS_DEVICE
    static void
    store_O(TensormO &mO,  // ((qhead_per_khead, seqlen_o), headdim)
            TensorrO const &tOrO,  // (kBlockM, kHeadDim) split across threads according to gmem_tiled_copy_O
            cutlass::FastDivmod const &qhead_per_khead_divmod,
            int const thread_idx, int const seqlen_o, int const m_block
          )
    {
        GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor cO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});    // (BLK_M,BLK_K) -> (blk_m,blk_k)
        Tensor tOcO = gmem_thr_copy_O.partition_D(cO);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < size<1>(mO); }

        // Similar to loading K and V when PagedKV, it's expensive to compute the pointers for O.
        // We split the work among threads loading the same row of O, then __shfl_sync the pointers.
        Tensor mO_0 = mO(_, _0{});
        Tensor tOcO_row = tOcO(_0{}, _, _0{});
        Tensor tPrOPtr = compute_ptr(mO_0, tOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
        int const qhead_per_khead = qhead_per_khead_divmod.divisor;
        #pragma unroll
        for (int m = 0; m < size<1>(tOrO); ++m) {
            int idx = m_block * kBlockM + get<0>(tOcO(_0{}, m, _0{}));
            Element* o_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrOPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            if (idx < seqlen_o * qhead_per_khead) {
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
    store_O_direct(TensormO &mO,  // ((qhead_per_khead, seqlen_o), headdim)
                   TensorrO const &tOrO,  // (kBlockM, kHeadDim) split across threads according to tiled_mma
                   TiledMma tiled_mma,
                   cutlass::FastDivmod const &qhead_per_khead_divmod,
                   int const thread_idx, int const seqlen_o, int const m_block
                 )
    {
        static constexpr int kGmemElemsPerStoreDirect = 2;
        cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element> gmem_copy_direct;
        // Reshape acc from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
        Tensor tOrO_rowcol = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
        Tensor tOrO_copy = cute::tiled_divide(tOrO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});

        Tensor caccO = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma.partition_C(caccO);                           // (MMA,MMA_M,MMA_K)
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        Tensor taccOcO_col = taccOcO_rowcol(_0{}, _);

        // If PackGQA, we split the work of compute divmod among threads in the same row
        static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
        static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
        static_assert(CUTE_STATIC_V(size(taccOcO_row)) <= kMmaThreadsPerRow);

        // Similar to loading K and V when PagedKV, it's expensive to compute the pointers for O.
        // We split the work among threads loading the same row of O, then __shfl_sync the pointers.
        Tensor mO_0 = mO(_, _0{});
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
    };

};

} // namespace flash


''',
'paged_kv.h': r'''#ifndef PAL_SCHED
#define PAL_SCHED 1
#endif
#ifndef PAL_TREE
#define PAL_TREE 0
#endif
#ifndef PAL_STAGES
#define PAL_STAGES 2
#endif
#ifndef PAL_LAZY
#define PAL_LAZY 0
#endif
#ifndef PAL_TAU
#define PAL_TAU 0.75
#endif
#ifndef PAL_BLOCKN
#define PAL_BLOCKN 160
#endif
#ifndef PAL_BLOCKM
#define PAL_BLOCKM 192
#endif
#ifndef PAL_NOMAX
#define PAL_NOMAX 0
#endif
#ifndef PAL_PTPF
#define PAL_PTPF 0
#endif
#ifndef PAL_POLY
#define PAL_POLY 0
#endif


/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"  // For cutlass::FastDivmod

#include "utils.h"

namespace flash {

using namespace cute;

template <int kBlockN, int kHeadDim, int kHeadDimV, int NumThreads, typename Element, bool KV_Same_Iter=false, int LoadsPerRow_LB=1>
struct PagedKVManager {
    // If KV_Same_Iter=false, then we do load_page_table(0), load_K(0), load_page_table(1), load_K(1), load_V(0),
    // load_page_table(2), load_K(2), load_V(1), etc.
    // So we need to compute the V pointers for the previous iteration.

    // LoadsPerRow_LB is the lower bound on number of loads per row in the K direction. This is useful for
    // rotary where we want each thread to have at least 2 loads per row.

    static constexpr bool SameHeadDim = (kHeadDim == kHeadDimV);
    static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);

    // We use CpAsync for K and V if PagedKV, since TMA doesn't work there
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    // In the case of PackGQA, this reduces the number of times we need to call divmod.
    static_assert(kHeadDimGCD % LoadsPerRow_LB == 0, "Headdim and HeaddimV must be a multiple of LoadsPerRow_LB");
    static constexpr int kBytePerRow = kHeadDimGCD / LoadsPerRow_LB * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");
    // We assume threads loading the same row are in the same warp. This is for an optimization in PagedKV where
    // these threads share the same page table entry and share the work of computing pointers to paged K and paged V.
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
    using GmemCopyAtomCpAsync = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, Element>;
    using GmemLayoutAtomKVCpAsync = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                           Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyKVCpAsync = decltype(
        make_tiled_copy(GmemCopyAtomCpAsync{},
                        GmemLayoutAtomKVCpAsync{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load
    using GmemTiledCopyKVStore = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtomKVCpAsync{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load

    using ShapeKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapePageTable = cute::Shape<int32_t, int32_t>;  // (batch, max_num_pages_per_seq)
    using StridePageTable = cute::Stride<int64_t, _1>;

    using TensorPageTable = decltype(make_tensor(make_gmem_ptr(static_cast<int const*>(nullptr)), ShapePageTable{}, StridePageTable{})(int(0), _));
    using TensorKV = decltype(make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeKV{}, StrideKV{})(_, _, int(0), _));
    using GmemThrCopyKVCpAsync = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)));
    using TensortKcK = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{})));
    using TensortKpK = decltype(make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{}));
    using TensortVcV = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{})));
    using TensortVpV = decltype(make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{}));

    // For PagedKV, it's expensive the calculate the pointers to K and V for each page table entry,
    // since those require int64_t arithmetic. We optimize by having threads split this work.
    // Typically there are 8 threads loading per row (e.g. hdim 64 and 128), and there are 11 rows
    // that each thread needs to load for the case of hdim 128 and kBlockN = 176.
    // So each of those 8 threads will calculate the K_ptr and V_ptr for 11 / 8 = 2 rows.
    // We then use __shfl_sync to broadcast the pointers to the other threads in the warp.
    static_assert(CUTE_STATIC_V(size<1>(TensortKcK{})) == CUTE_STATIC_V(size<1>(TensortVcV{})));
    static constexpr int kPageEntryPerThread = cute::ceil_div(size<1>(TensortKcK{}), kGmemThreadsPerRow);
    using TensorPageOffset = decltype(make_tensor<cute::tuple<int, int>>(Shape<Int<kPageEntryPerThread>>{}));
    using TensorKVPtr = decltype(make_tensor<Element*>(Shape<Int<kPageEntryPerThread>>{}));

    GmemTiledCopyKVCpAsync gmem_tiled_copy_kv;
    cutlass::FastDivmod const &page_size_divmod;
    cutlass::FastDivmod const &blockN_per_page_size_divmod;
    int const thread_idx;
    int const seqlen_k;
    int const leftpad_k;
    int const* const ptr_page_table;
    GmemThrCopyKVCpAsync const gmem_thr_copy_kv;
    TensorPageTable mPageTable;
    TensorKV mK_paged, mV_paged;
    TensortKpK tKpK;
    TensortVpV tVpV;
    TensorPageOffset tPrPageOffset;
    TensorPageOffset tPrPageOffsetNext;
    TensorKVPtr tPrVPtr;
    int bidb_kv_idx, bidb_kv_idx_prev, n_block_idx, n_block_idx_prev;  // Only used for TMA

    CUTLASS_DEVICE
    PagedKVManager(int const* const ptr_page_table_,
                   ShapePageTable const &shape_pagetable, StridePageTable const &stride_pagetable,
                   Element* const ptr_K, ShapeKV const &shape_K, StrideKV const &stride_K,
                   Element* const ptr_V, int const headdim_v, StrideKV const &stride_V,
                   cutlass::FastDivmod const &page_size_divmod,
                   cutlass::FastDivmod const &blockN_per_page_size_divmod,
                   int const bidb, int const bidh, int const thread_idx, int const seqlen_k, int const leftpad_k,
                   int bidb_kv_idx
                   )
        : page_size_divmod(page_size_divmod)
        , blockN_per_page_size_divmod(blockN_per_page_size_divmod)
        , thread_idx(thread_idx)
        , seqlen_k(seqlen_k)
        , leftpad_k(leftpad_k)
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
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        #pragma unroll
        for (int k = 0; k < size<1>(tKpK); ++k) { tKpK(_0{}, k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(shape_K); }
        Tensor tVpV_ = make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{});
        Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
        #pragma unroll
        for (int k = 0; k < size<1>(tVpV_); ++k) { tVpV_(_0{}, k) = get<1>(tVcV(_0{}, _0{}, k)) < get<1>(shape_V); }
        tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);
    };

    template <bool Seqlenk_mask=false, bool First_iter=false>
    CUTLASS_DEVICE
    void load_page_table(const int n_block) {
        // The uncoalesced gmem load is intentional. This is so that each thread only loads the page table entries
        // it needs, and we don't need any sync between warps.
        // Assuming 8 threads per row, and 176 rows, then the rows from 0 to 175 are loaded by
        // threads 0, 8, 16, ..., 120, 1, 9, ..., 121, 2, 10, ..., 122, etc.
        #pragma unroll
        for (int i = 0; i < kPageEntryPerThread; ++i) {
            int const row = i * NumThreads + (thread_idx % kGmemThreadsPerRow) * (NumThreads / kGmemThreadsPerRow) + (thread_idx / kGmemThreadsPerRow);
            int const row_idx = n_block * kBlockN + row;
            int page_idx, page_offset;
            page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
            // Add the condition (i + 1) * NumThreads <= kBlockN since that is an upper bound of row
            // and is known at compile time. It avoids branching when e.g., kBlockN = 176 and i = 0.
            int const page = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k) ? mPageTable[page_idx] : 0;
            tPrPageOffset[i] = {page, page_offset};
            // if (cute::thread0()) { printf("row = %d, page_idx = %d, page_offset = %d, page = %d, leftpad_k = %d, seqlen_k = %d\n", row, page_idx, page_offset, page, leftpad_k, seqlen_k); }
        }
        if constexpr (First_iter && !KV_Same_Iter) { compute_V_ptr(); }
    };

    CUTLASS_DEVICE
    void prefetch_page_table(const int n_block) {
        #pragma unroll
        for (int i = 0; i < kPageEntryPerThread; ++i) {
            int const row = i * NumThreads + (thread_idx % kGmemThreadsPerRow) * (NumThreads / kGmemThreadsPerRow) + (thread_idx / kGmemThreadsPerRow);
            int const row_idx = n_block * kBlockN + row;
            int page_idx, page_offset;
            page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
            int const page = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && row_idx < seqlen_k ? mPageTable[page_idx] : 0;
            tPrPageOffsetNext[i] = {page, page_offset};
        }
    };

    CUTLASS_DEVICE
    void use_prefetched_page_table() {
        #pragma unroll
        for (int i = 0; i < kPageEntryPerThread; ++i) { tPrPageOffset[i] = tPrPageOffsetNext[i]; }
    };

    template <bool First_iter=false>
    CUTLASS_DEVICE
    void load_page_table_TMA(const int n_block) {
        // We require that page size is a multiple of kBlockN, and there's no leftpad_k
        if (ptr_page_table) {
            bidb_kv_idx = mPageTable[blockN_per_page_size_divmod.divmod(n_block_idx, n_block)];
        } else {
            n_block_idx = n_block;
        }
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
        // Do we need bound check to make sure the row doesn't go above kBlockN
        static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;

        Tensor tPrKPtr = compute_K_ptr();

        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor tKsK = gmem_thr_copy_kv.partition_D(sK);
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);

        // We want to use the row indices of thread0 to compare, since that is known at compile time.
        // So we subtract the limit by the first row index of this thread (get<0>(tKcK(_0{}, _0{}, _0{})))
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
            }  // Don't need to clear out the rest of the smem since we'll mask out the scores anyway
        }
    };

    template <bool Seqlenk_mask=false, typename TensorV>
    CUTLASS_DEVICE
    void load_V(const int n_block, TensorV &&sV) {
        // Do we need bound check to make sure the row doesn't go above kBlockN
        static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;

        if constexpr (KV_Same_Iter) { compute_V_ptr(); }
        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor tVsV = gmem_thr_copy_kv.partition_D(sV);
        Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
        Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);

        int const seqlenk_row_limit = seqlen_k - n_block * kBlockN - get<0>(tVcV(_0{}, _0{}, _0{}));
        #pragma unroll
        for (int m = 0; m < size<1>(tVsV); ++m) {
            // Faster to rely on the cp.async to clear smem that are out of bound,
            // rather than calling cute::clear directly.
            // We have to be careful not to write to smem past `kBlockN` if !EvenN.
            // If kBlockN doesn't evenly divide the tiled copy, only the last `m` needs to checked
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

    template <typename TensorK>
    CUTLASS_DEVICE
    void store_K(const int n_block, TensorK &&tKrK) {
        Tensor tPrKPtr = compute_K_ptr();
        // We're using the same partitioning as GmemTiledCopyKVCpAsync (used for loading)
        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);

        GmemTiledCopyKVStore gmem_tiled_copy_kv_store;
        // We want to use the row indices of thread0 to compare, since that is known at compile time.
        // So we subtract the limit by the first row index of this thread (get<0>(tKcK(_0{}, _0{}, _0{})))
        // int const seqlenk_row_limit = seqlen_k - n_block * kBlockN - get<0>(tKcK(_0{}, _0{}, _0{}));
        int const seqlenk_row_limit = std::min(seqlen_k - n_block * kBlockN, kBlockN) - get<0>(tKcK(_0{}, _0{}, _0{}));
        // if (threadIdx.x == 128) { printf("bidx = %d, bidy = %d, bidz = %d, seqlen_k = %d, seqlenk_row_limit = %d\n", blockIdx.x, blockIdx.y, blockIdx.z, seqlen_k, seqlenk_row_limit); }
        #pragma unroll
        for (int m = 0; m < size<1>(tKrK); ++m) {
            bool const should_load = get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
            Element* k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
            Tensor mK_paged_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
            Tensor mK_paged_cur_copy = cute::tiled_divide(mK_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
            if (should_load) {
                #pragma unroll
                for (int k = 0; k < size<2>(tKrK); ++k) {
                    int const ki = get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    if (tKpK(_0{}, k)) {
                        cute::copy(gmem_tiled_copy_kv_store, tKrK(_, m, k), mK_paged_cur_copy(_, ki));
                    }
                }
            }
        }
    };

    template <typename TensorV>
    CUTLASS_DEVICE
    void store_V(const int n_block, TensorV &&tVrV) {
        if constexpr (KV_Same_Iter) { compute_V_ptr(); }
        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
        Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);

        GmemTiledCopyKVStore gmem_tiled_copy_kv_store;
        int const seqlenk_row_limit = std::min(seqlen_k - n_block * kBlockN, kBlockN) - get<0>(tVcV(_0{}, _0{}, _0{}));
        #pragma unroll
        for (int m = 0; m < size<1>(tVrV); ++m) {
            bool const should_load = get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
            Element* v_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrVPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            Tensor mV_paged_cur = make_tensor(make_gmem_ptr(v_ptr), Shape<Int<kHeadDimV>>{});
            Tensor mV_paged_cur_copy = cute::tiled_divide(mV_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
            if (should_load) {
                #pragma unroll
                for (int k = 0; k < size<2>(tVrV); ++k) {
                    int const ki = get<1>(tVcV(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    if (tVpV(_0{}, k)) {
                        cute::copy(gmem_tiled_copy_kv_store, tVrV(_, m, k), mV_paged_cur_copy(_, ki));
                    }
                }
            }
        }
        if constexpr (!KV_Same_Iter) { compute_V_ptr(); }
    };


};

} // namespace flash


''',
'pal_trace.h': r'''#define PAL_TRACE 0

#pragma once
#define PAL_TRACE_N (264 * 64)
#if PAL_TRACE
static __device__ long long pal_trace[PAL_TRACE_N];
#define PAL_PUT(slot, val) do { if (blockIdx.x < 264 && (slot) < 64) pal_trace[blockIdx.x * 64 + (slot)] = (long long)(val); } while (0)
#define PAL_STAMP(slot) do { long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); PAL_PUT(slot, _t); } while (0)
#else
#define PAL_PUT(slot, val) do {} while (0)
#define PAL_STAMP(slot) do {} while (0)
#endif
''',
'rotary.h': r'''

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include "utils.h"

namespace flash {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine1, typename Layout1, typename Engine2, typename Layout2>
CUTLASS_DEVICE void
apply_rotary_interleaved(Tensor<Engine1, Layout1> &rK,
                         Tensor<Engine2, Layout2> const &rCos,
                         Tensor<Engine2, Layout2> const &rSin) {
    CUTE_STATIC_ASSERT_V(rank(rK) == _1{});
    CUTE_STATIC_ASSERT_V(rank(rCos) == _1{});
    CUTE_STATIC_ASSERT_V(rank(rSin) == _1{});
    CUTE_STATIC_ASSERT_V(size<0>(rCos) == size<0>(rSin));
    static_assert(decltype(size<0>(rK))::value == decltype(size<0>(rCos))::value * 2);
    static_assert(decltype(size<0>(rCos))::value % 2 == 0);  // Since we do fast conversion from fp16/bf16 to fp32
    Tensor K_fp32 = make_tensor_like<float>(rK);
    convert_type_out(rK, K_fp32);
    Tensor cos_fp32 = make_tensor_like<float>(rCos);
    convert_type_out(rCos, cos_fp32);
    Tensor sin_fp32 = make_tensor_like<float>(rSin);
    convert_type_out(rSin, sin_fp32);
    #pragma unroll
    for (int i = 0; i < size<0>(K_fp32) / 2; ++i) {
        float real = K_fp32[2 * i] * cos_fp32[i] - K_fp32[2 * i + 1] * sin_fp32[i];
        float imag = K_fp32[2 * i] * sin_fp32[i] + K_fp32[2 * i + 1] * cos_fp32[i];
        K_fp32[2 * i] = real;
        K_fp32[2 * i + 1] = imag;
    }
    convert_type_out(K_fp32, rK);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine1, typename Layout1, typename Engine2, typename Layout2>
CUTLASS_DEVICE void
apply_rotary_contiguous(Tensor<Engine1, Layout1> &rK_left,
                        Tensor<Engine1, Layout1> &rK_right,
                        Tensor<Engine2, Layout2> const &rCos,
                        Tensor<Engine2, Layout2> const &rSin) {
    CUTE_STATIC_ASSERT_V(rank(rK_left) == _1{});
    CUTE_STATIC_ASSERT_V(rank(rK_right) == _1{});
    CUTE_STATIC_ASSERT_V(rank(rCos) == _1{});
    CUTE_STATIC_ASSERT_V(rank(rSin) == _1{});
    CUTE_STATIC_ASSERT_V(size<0>(rK_left) == size<0>(rK_right));
    CUTE_STATIC_ASSERT_V(size<0>(rK_left) == size<0>(rCos));
    CUTE_STATIC_ASSERT_V(size<0>(rCos) == size<0>(rSin));
    static_assert(decltype(size<0>(rCos))::value % 2 == 0);  // Since we do fast conversion from fp16/bf16 to fp32
    Tensor K_left_fp32 = make_tensor_like<float>(rK_left);
    convert_type_out(rK_left, K_left_fp32);
    Tensor K_right_fp32 = make_tensor_like<float>(rK_right);
    convert_type_out(rK_right, K_right_fp32);
    Tensor cos_fp32 = make_tensor_like<float>(rCos);
    convert_type_out(rCos, cos_fp32);
    Tensor sin_fp32 = make_tensor_like<float>(rSin);
    convert_type_out(rSin, sin_fp32);
    #pragma unroll
    for (int i = 0; i < size<0>(K_left_fp32); ++i) {
        float real = K_left_fp32[i] * cos_fp32[i] - K_right_fp32[i] * sin_fp32[i];
        float imag = K_left_fp32[i] * sin_fp32[i] + K_right_fp32[i] * cos_fp32[i];
        K_left_fp32[i] = real;
        K_right_fp32[i] = imag;
    }
    convert_type_out(K_left_fp32, rK_left);
    convert_type_out(K_right_fp32, rK_right);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int kBlockMN, int kHeadDim, int NumThreads, typename Element, bool FixedPosition=false>
struct Rotary {

    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    // We want each thread to have at least 2 loads in the K direction since in the case of non-interleaved
    // rotary (combining elements at indices 0 and rotary_dim/2, 1 and rotary_dim/2+1, etc), each thread will
    // load twice from the same row.
    static constexpr int kBytePerHalfRow = kHeadDim / 2 * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerHalfRow % 128 == 0 ? 128 : (kBytePerHalfRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");
    // We assume threads loading the same row are in the same warp.
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");

    using LayoutAtom = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    using TiledCopyQK = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        LayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per store
    using GmemTiledCopyRotary = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<64>, Element>{},
                        LayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad / 2>>>{}));  // Val layout, 4 or 8 vals per store
    using GmemTiledCopyRotaryCont = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        LayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per store

    using ShapeRotary = cute::Shape<int32_t, int32_t>;  // (seqlen_ro, rotary_dim // 2)
    using StrideRotary = cute::Stride<int64_t, _1>;

    using GmemThrCopyRotary = decltype(GmemTiledCopyRotary{}.get_thread_slice(int(0)));
    using GmemThrCopyRotaryCont = decltype(GmemTiledCopyRotaryCont{}.get_thread_slice(int(0)));
    using TensortRcR = decltype(GmemTiledCopyRotary{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{})));
    using TensortRpR = decltype(make_tensor<bool>(make_shape(size<2>(TensortRcR{}))));
    using TensortRcRCont = decltype(GmemTiledCopyRotaryCont{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{})));
    using TensortRpRCont = decltype(make_tensor<bool>(make_shape(size<2>(TensortRcRCont{}))));
    using TensormR = decltype(make_tensor(
        make_gmem_ptr((Element const*)nullptr),
        ShapeRotary{},
        make_stride(cute::conditional_return<FixedPosition>(_0{}, int64_t(0)), _1{})));
    using TensortRgR = decltype(
        GmemTiledCopyRotary{}.get_thread_slice(int(0)).partition_S(make_tensor(
            make_gmem_ptr((Element const*)nullptr),
            make_shape(Int<kBlockMN>{}, Int<kHeadDim / 2>{}, int(0)),
            make_stride(cute::conditional_return<FixedPosition>(_0{}, int64_t(0)), _1{}, cute::conditional_return<FixedPosition>(_0{}, int64_t(0))))));
    using TensortRgRCont = decltype(
        GmemTiledCopyRotaryCont{}.get_thread_slice(int(0)).partition_S(make_tensor(
            make_gmem_ptr((Element const*)nullptr),
            make_shape(Int<kBlockMN>{}, Int<kHeadDim / 2>{}, int(0)),
            make_stride(cute::conditional_return<FixedPosition>(_0{}, int64_t(0)), _1{}, cute::conditional_return<FixedPosition>(_0{}, int64_t(0))))));

    GmemTiledCopyRotary gmem_tiled_copy_rotary;
    GmemTiledCopyRotaryCont gmem_tiled_copy_rotary_cont;
    bool const is_rotary_interleaved;
    int const rotary_dim;
    int const thread_idx;
    int const max_seqlen;
    GmemThrCopyRotary const gmem_thr_copy_rotary;
    GmemThrCopyRotaryCont const gmem_thr_copy_rotary_cont;
    TensortRpR tRpR;
    TensortRpRCont tRpRCont;
    TensormR mCos, mSin;
    TensortRgR tRgCos, tRgSin;
    TensortRgRCont tRgCosCont, tRgSinCont;

    CUTLASS_DEVICE
    Rotary(Element const* const ptr_rotary_cos, ShapeRotary const &shape_rotary, StrideRotary const &stride_rotary_cos_,
           Element const* const ptr_rotary_sin, StrideRotary const &stride_rotary_sin_,
           bool const is_rotary_interleaved, int const thread_idx, int const max_seqlen, int const start_idx)
        : is_rotary_interleaved(is_rotary_interleaved)
        , rotary_dim(get<1>(shape_rotary) * 2)
        , thread_idx(thread_idx)
        , max_seqlen(max_seqlen)
        , gmem_thr_copy_rotary(gmem_tiled_copy_rotary.get_thread_slice(thread_idx))
        , gmem_thr_copy_rotary_cont(gmem_tiled_copy_rotary_cont.get_thread_slice(thread_idx))

    {
        auto stride_rotary_cos = make_stride(cute::conditional_return<!FixedPosition>(get<0>(stride_rotary_cos_), _0{}), get<1>(stride_rotary_cos_));
        auto stride_rotary_sin = make_stride(cute::conditional_return<!FixedPosition>(get<0>(stride_rotary_sin_), _0{}), get<1>(stride_rotary_sin_));
        mCos = make_tensor(make_gmem_ptr(ptr_rotary_cos + start_idx * get<0>(stride_rotary_cos_)), shape_rotary, stride_rotary_cos);
        mSin = make_tensor(make_gmem_ptr(ptr_rotary_sin + start_idx * get<0>(stride_rotary_sin_)), shape_rotary, stride_rotary_sin);
        Tensor gCos = local_tile(mCos, Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{}, make_coord(_, _0{}));  // (MN, K / 2, _)
        Tensor gSin = local_tile(mSin, Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{}, make_coord(_, _0{}));  // (MN, K / 2, _)
        tRgCos = gmem_thr_copy_rotary.partition_S(gCos);
        tRgSin = gmem_thr_copy_rotary.partition_S(gSin);
        tRgCosCont = gmem_thr_copy_rotary_cont.partition_S(gCos);
        tRgSinCont = gmem_thr_copy_rotary_cont.partition_S(gSin);
        Tensor cR = cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{});  // (BLK_N,BLK_K / 2)
        Tensor tRcR = gmem_thr_copy_rotary.partition_D(cR);
        tRpR = make_tensor<bool>(make_shape(size<2>(tRcR)));
        #pragma unroll
        for (int k = 0; k < size(tRpR); ++k) { tRpR(k) = get<1>(tRcR(_0{}, _0{}, k)) < get<1>(shape_rotary); }
        Tensor tRcRCont = gmem_thr_copy_rotary_cont.partition_D(cR);
        tRpRCont = make_tensor<bool>(make_shape(size<2>(tRcRCont)));
        #pragma unroll
        for (int k = 0; k < size(tRpRCont); ++k) { tRpRCont(k) = get<1>(tRcRCont(_0{}, _0{}, k)) < get<1>(shape_rotary); }
    };

    template <bool kInterleaved=true>
    CUTLASS_DEVICE
    auto load_cos_sin(int const block) {
        using GmemTiledCopyRo = std::conditional_t<kInterleaved, GmemTiledCopyRotary, GmemTiledCopyRotaryCont>;
        auto gmem_thr_copy_ro = cute::conditional_return<kInterleaved>(gmem_thr_copy_rotary, gmem_thr_copy_rotary_cont);
        Tensor tRpRCur = cute::conditional_return<kInterleaved>(tRpR, tRpRCont);
        Tensor tRgCosCur = cute::conditional_return<kInterleaved>(tRgCos, tRgCosCont)(_, _, _, block);
        Tensor tRgSinCur = cute::conditional_return<kInterleaved>(tRgSin, tRgSinCont)(_, _, _, block);
        // make_tensor_like, not make_fragment_like. If the row_stride is _0{} we want to keep it that way
        Tensor tRrCos = make_tensor_like(tRgCosCur);
        Tensor tRrSin = make_tensor_like(tRgSinCur);
        Tensor cR = cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{});  // (BLK_N,BLK_K / 2)
        Tensor tRcR = gmem_thr_copy_ro.partition_D(cR);
        // If FixedPosition, only copy the first row as we only need the cos/sin for position cache_seqlens
        #pragma unroll
        for (int m = 0; m < (!FixedPosition ? size<1>(tRrCos) : 1); ++m) {
            if (get<0>(tRcR(_0{}, m, _0{})) < std::min(max_seqlen - block * kBlockMN, kBlockMN)) {
                #pragma unroll
                for (int k = 0; k < size<2>(tRrCos); ++k) {
                    if (tRpRCur(k)) {
                        cute::copy(GmemTiledCopyRo{}, tRgCosCur(_, m, k), tRrCos(_, m, k));
                        cute::copy(GmemTiledCopyRo{}, tRgSinCur(_, m, k), tRrSin(_, m, k));
                    }
                }
            }
        }
        return cute::make_tuple(tRrCos, tRrSin);;
    }

    template <bool kInterleaved=true>
    CUTLASS_DEVICE
    auto load_cos_sin_packgqa(int const block, cutlass::FastDivmod const &qhead_per_khead_divmod) {
        static constexpr int kGmemElemsPerLoadCur = kInterleaved ? kGmemElemsPerLoad / 2 : kGmemElemsPerLoad;
        using GmemTiledCopyRo = std::conditional_t<kInterleaved, GmemTiledCopyRotary, GmemTiledCopyRotaryCont>;
        auto gmem_thr_copy_ro = cute::conditional_return<kInterleaved>(gmem_thr_copy_rotary, gmem_thr_copy_rotary_cont);
        Tensor tRpRCur = cute::conditional_return<kInterleaved>(tRpR, tRpRCont);
        // make_tensor_like, not make_fragment_like. If the row_stride is _0{} we want to keep it that way
        Tensor tRrCos = make_tensor_like(cute::conditional_return<kInterleaved>(tRgCos, tRgCosCont)(_, _, _, _0{}));
        Tensor tRrSin = make_tensor_like(cute::conditional_return<kInterleaved>(tRgSin, tRgSinCont)(_, _, _, _0{}));
        int const qhead_per_khead = qhead_per_khead_divmod.divisor;
        Tensor cR = cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{});  // (BLK_N,BLK_K / 2)
        Tensor tRcR = gmem_thr_copy_ro.partition_D(cR);

        // The main bottleneck here is actually instruction cache misses.

        // Similar to PagedKVNonTMA, it's expensive to compute the pointers.
        // We split the work among threads loading the same row, then __shfl_sync the pointers.
        static constexpr int NumPtrPerThread = cute::ceil_div(CUTE_STATIC_V(cute::size<1>(tRrCos)), kGmemThreadsPerRow);
        Tensor tPrCosPtr = make_tensor<Element const*>(Shape<Int<NumPtrPerThread>>{});
        Tensor tPrSinPtr = make_tensor<Element const*>(Shape<Int<NumPtrPerThread>>{});
        #pragma unroll
        for (int i = 0; i < NumPtrPerThread; ++i) {
            int const row = i * NumThreads + get<0>(tRcR(_0{}, thread_idx % kGmemThreadsPerRow, _0{}));
            int const idx = block * kBlockMN + row;
            int row_actual = qhead_per_khead_divmod.divide(idx);
            tPrCosPtr[i] = &mCos(row_actual, _0{});
            tPrSinPtr[i] = &mSin(row_actual, _0{});
        }

        #pragma unroll
        for (int m = 0; m < (!FixedPosition ? size<1>(tRgCos) : 1); ++m) {
            int const idx = block * kBlockMN + get<0>(tRcR(_0{}, m, _0{}));
            Element const* cos_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrCosPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            Element const* sin_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrSinPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            if (idx < max_seqlen * qhead_per_khead) {
                Tensor mCos_copy = cute::tiled_divide(make_tensor(make_gmem_ptr(cos_ptr), Shape<Int<kHeadDim / 2>>{}),
                                                    Shape<Int<kGmemElemsPerLoadCur>>{});
                Tensor mSin_copy = cute::tiled_divide(make_tensor(make_gmem_ptr(sin_ptr), Shape<Int<kHeadDim / 2>>{}),
                                                    Shape<Int<kGmemElemsPerLoadCur>>{});
                #pragma unroll
                for (int k = 0; k < size<2>(tRgCos); ++k) {
                    int const ki = get<1>(tRcR(_0{}, _0{}, k)) / (kGmemElemsPerLoadCur);
                    if (tRpRCur(k)) {
                        cute::copy(GmemTiledCopyRo{}, mCos_copy(_, ki), tRrCos(_, m, k));
                        cute::copy(GmemTiledCopyRo{}, mSin_copy(_, ki), tRrSin(_, m, k));
                    }
                }
            }
        }
        return cute::make_tuple(tRrCos, tRrSin);
    }

    template <typename TensorsQ, typename TensortRrR>
    CUTLASS_DEVICE
    void
    apply_Q_interleaved(TensorsQ &sQ,  // (kBlockM, kHeadDim)
                        TensortRrR const &tRrCos,   // (kBlockM, kHeadDim / 2) split according to GmemThrCopyRotary
                        TensortRrR const &tRrSin,   // (kBlockM, kHeadDim / 2) split according to GmemThrCopyRotary
                        int const m_block, int const qhead_per_khead=1)
    {
        TiledCopyQK tiled_copy_q;
        auto gmem_thr_copy_q = tiled_copy_q.get_thread_slice(thread_idx);
        Tensor tQsQ = gmem_thr_copy_q.partition_S(sQ);
        Tensor tQcQ = gmem_thr_copy_q.partition_S(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim>>{}));

        CUTE_STATIC_ASSERT_V(rank(tQsQ) == _3{});
        CUTE_STATIC_ASSERT_V(rank(tRrCos) == _3{});
        CUTE_STATIC_ASSERT_V(rank(tRrSin) == _3{});
        CUTE_STATIC_ASSERT_V(size<1>(tQsQ) == size<1>(tRrCos));
        CUTE_STATIC_ASSERT_V(size<2>(tQsQ) == size<2>(tRrCos));
        CUTE_STATIC_ASSERT_V(size<1>(tQsQ) == size<1>(tRrSin));
        CUTE_STATIC_ASSERT_V(size<2>(tQsQ) == size<2>(tRrSin));
        CUTE_STATIC_ASSERT_V(size<0>(tRrCos) == size<0>(tRrSin));
        static_assert(decltype(size<0>(tQsQ))::value == decltype(size<0>(tRrCos))::value * 2);
        static_assert(decltype(size<0>(tRrCos))::value % 2 == 0);  // Since we do fast conversion from fp16/bf16 to fp32

        #pragma unroll
        for (int m = 0; m < size<1>(tQsQ); ++m) {
            if (get<0>(tQcQ(_0{}, m, _0{})) < std::min(max_seqlen * qhead_per_khead - m_block * kBlockMN, kBlockMN)) {
                #pragma unroll
                for (int k = 0; k < size<2>(tQsQ); ++k) {
                    if (tRpR(k)) {
                        Tensor rQ = make_fragment_like(tQsQ(_, m, k));
                        cute::copy(tiled_copy_q, tQsQ(_, m, k), rQ);
                        apply_rotary_interleaved(rQ, tRrCos(_, m, k), tRrSin(_, m, k));
                        cute::copy(tiled_copy_q, rQ, tQsQ(_, m, k));
                    }
                }
            }
        }
    };

    template <typename TensorsQ, typename TensortRrR>
    CUTLASS_DEVICE
    void
    apply_Q_contiguous(TensorsQ &sQ,  // (kBlockM, kHeadDim)
                       TensortRrR const &tRrCosCont, // (kBlockM, kHeadDim / 2) split according to GmemThrCopyRotaryCont
                       TensortRrR const &tRrSinCont, // (kBlockM, kHeadDim / 2) split according to GmemThrCopyRotaryCont
                       int const m_block, int const qhead_per_khead=1)
    {
        TiledCopyQK tiled_copy_q;
        auto gmem_thr_copy_q = tiled_copy_q.get_thread_slice(thread_idx);
        Tensor sQ_copy = cute::tiled_divide(sQ, Shape<_1, Int<kGmemElemsPerLoad>>{});
        Tensor tQcQ = gmem_thr_copy_q.partition_S(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{}));

        CUTE_STATIC_ASSERT_V(rank(tQcQ) == _3{});
        CUTE_STATIC_ASSERT_V(rank(tRrCosCont) == _3{});
        CUTE_STATIC_ASSERT_V(rank(tRrSinCont) == _3{});
        CUTE_STATIC_ASSERT_V(size<1>(tQcQ) == size<1>(tRrCosCont));
        CUTE_STATIC_ASSERT_V(size<2>(tQcQ) == size<2>(tRrCosCont));
        CUTE_STATIC_ASSERT_V(size<1>(tQcQ) == size<1>(tRrSinCont));
        CUTE_STATIC_ASSERT_V(size<2>(tQcQ) == size<2>(tRrSinCont));
        CUTE_STATIC_ASSERT_V(size<0>(tRrCosCont) == size<0>(tRrSinCont));
        CUTE_STATIC_ASSERT_V(size<0>(tQcQ) == size<0>(tRrCosCont));
        static_assert(decltype(size<0>(tRrCosCont))::value % 2 == 0);  // Since we do fast conversion from fp16/bf16 to fp32

        #pragma unroll
        for (int m = 0; m < size<1>(tQcQ); ++m) {
            int const row = get<0>(tQcQ(_0{}, m, _0{}));
            if (row < std::min(max_seqlen * qhead_per_khead - m_block * kBlockMN, kBlockMN)) {
                #pragma unroll
                for (int k = 0; k < size<2>(tQcQ); ++k) {
                    int const col = get<1>(tQcQ(_0{}, _0{}, k));
                    if (col < rotary_dim / 2) {
                        int const col_idx_left = col / kGmemElemsPerLoad;
                        int const col_idx_right = col / kGmemElemsPerLoad + rotary_dim / (2 * kGmemElemsPerLoad);
                        Tensor rQ_left = make_fragment_like(sQ_copy(_, row, col_idx_left));
                        cute::copy(tiled_copy_q, sQ_copy(_, row, col_idx_left), rQ_left);
                        Tensor rQ_right = make_fragment_like(rQ_left);
                        cute::copy(tiled_copy_q, sQ_copy(_, row, col_idx_right), rQ_right);
                        apply_rotary_contiguous(rQ_left, rQ_right, tRrCosCont(_, m, k), tRrSinCont(_, m, k));
                        cute::copy(tiled_copy_q, rQ_left, sQ_copy(_, row, col_idx_left));
                        cute::copy(tiled_copy_q, rQ_right, sQ_copy(_, row, col_idx_right));
                    }
                }
            }
        }
    };

    template <bool PagedKVNonTMA=false, typename TensorsK, typename TensorgK, typename TensorpK, typename TensortRrR, typename TensorKPtr>
    CUTLASS_DEVICE
    void
    apply_K_interleaved(TensorsK const &sK,  // (kBlockN, kHeadDim)
                        TensorgK &gK,  // (kBlockN, kHeadDim)
                        TensorpK const &tKpK,  // (kBlockN, kHeadDim) split according to ThrCopyKV
                        TensortRrR const &tRrCos,   // (kBlockN, kHeadDim/2) split according to GmemThrCopyRotary
                        TensortRrR const &tRrSin,   // (kBlockN, kHeadDim/2) split according to GmemThrCopyRotary
                        TensorKPtr const &tPrKPtr,
                        int const n_block)
    {
        TiledCopyQK tiled_copy_k;
        auto gmem_thr_copy_q = tiled_copy_k.get_thread_slice(thread_idx);
        Tensor tKsK = gmem_thr_copy_q.partition_S(sK);
        Tensor tKgK = gmem_thr_copy_q.partition_S(gK);
        Tensor tKcK = gmem_thr_copy_q.partition_S(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim>>{}));

        CUTE_STATIC_ASSERT_V(rank(tKsK) == _3{});
        CUTE_STATIC_ASSERT_V(rank(tRrCos) == _3{});
        CUTE_STATIC_ASSERT_V(rank(tRrSin) == _3{});
        CUTE_STATIC_ASSERT_V(size<1>(tKsK) == size<1>(tRrCos));
        CUTE_STATIC_ASSERT_V(size<2>(tKsK) == size<2>(tRrCos));
        CUTE_STATIC_ASSERT_V(size<1>(tKsK) == size<1>(tRrSin));
        CUTE_STATIC_ASSERT_V(size<2>(tKsK) == size<2>(tRrSin));
        CUTE_STATIC_ASSERT_V(size<0>(tRrCos) == size<0>(tRrSin));
        static_assert(decltype(size<0>(tKsK))::value == decltype(size<0>(tRrCos))::value * 2);
        static_assert(decltype(size<0>(tRrCos))::value % 2 == 0);  // Since we do fast conversion from fp16/bf16 to fp32
        if constexpr (PagedKVNonTMA) {
            static_assert(decltype(size(tPrKPtr))::value == cute::ceil_div(size<1>(tKcK), kGmemThreadsPerRow));
        }

        #pragma unroll
        for (int m = 0; m < size<1>(tKsK); ++m) {
            int const row = get<0>(tKcK(_0{}, m, _0{}));
            auto mK_cur_copy = [&] {
                if constexpr (PagedKVNonTMA) {
                    Element* k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
                    Tensor mK_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
                    return cute::tiled_divide(mK_cur, Shape<Int<kGmemElemsPerLoad>>{});
                } else {
                    return nullptr;
                }
            }();
            if (row < std::min(max_seqlen - n_block * kBlockMN, kBlockMN)) {
                #pragma unroll
                for (int k = 0; k < size<2>(tKsK); ++k) {
                    if (tKpK(k)) {
                        Tensor rK = make_fragment_like(tKsK(_, m, k));
                        cute::copy(tiled_copy_k, tKsK(_, m, k), rK);
                        if (tRpR(k)) { apply_rotary_interleaved(rK, tRrCos(_, m, k), tRrSin(_, m, k)); }
                        if constexpr (!PagedKVNonTMA) {
                            cute::copy(tiled_copy_k, rK, tKgK(_, m, k));
                        } else {
                            int const ki = get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                            cute::copy(tiled_copy_k, rK, mK_cur_copy(_, ki));
                        }
                    }
                }
            }
        }
    };

    template <bool PagedKVNonTMA=false, typename TensorsK, typename TensorgK, typename TensorpK, typename TensortRrR, typename TensorKPtr>
    CUTLASS_DEVICE
    void
    apply_K_contiguous(TensorsK const &sK,  // (kBlockN, kHeadDim)
                       TensorgK &gK,  // (kBlockN, kHeadDim)
                       TensorpK const &tKpK,  // (kBlockN, kHeadDim) split according to ThrCopyKV
                       TensortRrR const &tRrCosCont,   // (kBlockN, kHeadDim/2) split according to GmemThrCopyRotaryCont
                       TensortRrR const &tRrSinCont,   // (kBlockN, kHeadDim/2) split according to GmemThrCopyRotaryCont
                       TensorKPtr const &tPrKPtr,
                       int const n_block, int const max_k)
    {
        TiledCopyQK tiled_copy_k;
        auto gmem_thr_copy_q = tiled_copy_k.get_thread_slice(thread_idx);
        Tensor sK_copy = cute::tiled_divide(sK, Shape<_1, Int<kGmemElemsPerLoad>>{});
        Tensor gK_copy = cute::tiled_divide(gK, Shape<_1, Int<kGmemElemsPerLoad>>{});
        Tensor tKcK = gmem_thr_copy_q.partition_S(cute::make_identity_tensor(Shape<Int<kBlockMN>, Int<kHeadDim / 2>>{}));

        CUTE_STATIC_ASSERT_V(rank(tKcK) == _3{});
        CUTE_STATIC_ASSERT_V(rank(tRrCosCont) == _3{});
        CUTE_STATIC_ASSERT_V(rank(tRrSinCont) == _3{});
        CUTE_STATIC_ASSERT_V(size<1>(tKcK) == size<1>(tRrCosCont));
        CUTE_STATIC_ASSERT_V(size<2>(tKcK) == size<2>(tRrCosCont));
        CUTE_STATIC_ASSERT_V(size<1>(tKcK) == size<1>(tRrSinCont));
        CUTE_STATIC_ASSERT_V(size<2>(tKcK) == size<2>(tRrSinCont));
        CUTE_STATIC_ASSERT_V(size<0>(tRrCosCont) == size<0>(tRrSinCont));
        CUTE_STATIC_ASSERT_V(size<0>(tKcK) == size<0>(tRrCosCont));
        static_assert(decltype(size<0>(tRrCosCont))::value % 2 == 0);  // Since we do fast conversion from fp16/bf16 to fp32
        if constexpr (PagedKVNonTMA) {
            static_assert(decltype(size(tPrKPtr))::value == cute::ceil_div(size<1>(tKcK), kGmemThreadsPerRow));
        }

        const int ro_dim_vec = rotary_dim / kGmemElemsPerLoad;
        const int non_ro_dim_vec = (max_k - rotary_dim) / kGmemElemsPerLoad;
        #pragma unroll
        for (int m = 0; m < size<1>(tKcK); ++m) {
            int const row = get<0>(tKcK(_0{}, m, _0{}));
            Tensor gK_cur_copy = [&] {
                if constexpr (PagedKVNonTMA) {
                    Element* k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
                    Tensor mK_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
                    return cute::tiled_divide(mK_cur, Shape<Int<kGmemElemsPerLoad>>{});
                } else {
                    return gK_copy(_, row, _);
                }
            }();
            if (row < std::min(max_seqlen - n_block * kBlockMN, kBlockMN)) {
                #pragma unroll
                for (int k = 0; k < size<2>(tKcK); ++k) {
                    if (tKpK(k)) {
                        int const col = get<1>(tKcK(_0{}, _0{}, k));
                        bool rotate = col < rotary_dim / 2;
                        int const col_idx_left = rotate ? col / kGmemElemsPerLoad : (col + rotary_dim / 2) / kGmemElemsPerLoad;
                        int const col_idx_right = col_idx_left + (rotate ? ro_dim_vec / 2 : non_ro_dim_vec / 2);
                        Tensor rK_left = make_fragment_like(sK_copy(_, row, col_idx_left));
                        cute::copy(tiled_copy_k, sK_copy(_, row, col_idx_left), rK_left);
                        Tensor rK_right = make_fragment_like(rK_left);
                        cute::copy(tiled_copy_k, sK_copy(_, row, col_idx_right), rK_right);
                        if (rotate) {
                            apply_rotary_contiguous(rK_left, rK_right, tRrCosCont(_, m, k), tRrSinCont(_, m, k));
                        }
                        cute::copy(tiled_copy_k, rK_left, gK_cur_copy(_, col_idx_left));
                        if (col_idx_right * kGmemElemsPerLoad < max_k) {
                            cute::copy(tiled_copy_k, rK_right, gK_cur_copy(_, col_idx_right));
                        }
                    }
                }
            }
        }
    };

};

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace flash


''',
'seqlen.h': r'''

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

namespace flash {

// We consolidate all the info related to sequence length here. This is so that we can do all
// the gmem reads once at the beginning of each tile, rather than having to repeat these reads
// to compute various things like n_block_min, n_block_max, etc.

template <bool Varlen, int kBlock>
struct SeqlenInfo {

    int const offset, offset_padded;
    int const seqlen;

    CUTLASS_DEVICE
    SeqlenInfo(int const bidb, int const seqlen_static, int const* const cu_seqlens, int const* const seqused)
        : offset(!Varlen || cu_seqlens == nullptr ? 0 : cu_seqlens[bidb])
        , offset_padded(!Varlen || cu_seqlens == nullptr ? 0 : (cu_seqlens[bidb] + bidb * kBlock) / kBlock * kBlock)
        , seqlen(!Varlen
                 ? seqlen_static
                 : (seqused ? seqused[bidb] : (cu_seqlens ? cu_seqlens[bidb + 1] - cu_seqlens[bidb] : seqlen_static)))
    {
    }

};

template <bool Varlen, int kBlockM>
struct SeqlenInfoQK {

    int const offset_q, offset_k, offset_q_padded;
    int const seqlen_q, seqlen_k;

    CUTLASS_DEVICE
    SeqlenInfoQK(int const bidb, int const seqlen_q_static, int const seqlen_k_static,
                 int const* const cu_seqlens_q, int const* const cu_seqlens_k,
                 int const* const seqused_q, int const* const seqused_k
                 )
        : offset_q(!Varlen || cu_seqlens_q == nullptr ? 0 : cu_seqlens_q[bidb])
        , offset_k(!Varlen || cu_seqlens_k == nullptr ? 0 : cu_seqlens_k[bidb])
        // If varlen, the layout for dPSum, LSE_log2, and dQaccum is that we pad each sequence in the batch
        // by an extra kBlockM, so that the write for each sequence doesn't touch the next sequence.
        // Sequence i starts at cu_seqlens[i] + i * kBlockM and ends at cu_seqlens[i + 1] + i * kBlockM
        // However, the start must align to multiples of kBlockM.
        , offset_q_padded(!Varlen || cu_seqlens_q == nullptr ? 0 : (cu_seqlens_q[bidb] + bidb * kBlockM) / kBlockM * kBlockM)
        , seqlen_q(!Varlen
                   ? seqlen_q_static
                   : (seqused_q ? seqused_q[bidb] : (cu_seqlens_q ? cu_seqlens_q[bidb + 1] - cu_seqlens_q[bidb] : seqlen_q_static)))
        , seqlen_k(!Varlen
                   ? seqlen_k_static
                   : (seqused_k ? seqused_k[bidb] : (cu_seqlens_k ? cu_seqlens_k[bidb + 1] - cu_seqlens_k[bidb] : seqlen_k_static)))
    {
    }

};

template <bool Varlen, bool AppendKV>
struct SeqlenInfoQKNewK {

    static_assert(!(AppendKV && !Varlen), "AppendKV is only supported with Varlen");

    int const leftpad_k;
    int const offset_q, offset_k, offset_k_new;
    int const seqlen_q, seqlen_k_og, seqlen_k_new, seqlen_k, seqlen_rotary;

    CUTLASS_DEVICE
    SeqlenInfoQKNewK(int const bidb, int const seqlen_q_static, int const seqlen_k_static, int const shape_K_new_0,
                     int const* const cu_seqlens_q, int const* const cu_seqlens_k, int const* const cu_seqlens_k_new,
                     int const* const seqused_q, int const* const seqused_k, int const* const ptr_leftpad_k,
                     int const* const seqlens_rotary
                     )
        : leftpad_k(ptr_leftpad_k ? ptr_leftpad_k[bidb] : 0)
        , offset_q(!Varlen || cu_seqlens_q == nullptr ? 0 : cu_seqlens_q[bidb])
        , offset_k(!Varlen ? 0 : (cu_seqlens_k ? cu_seqlens_k[bidb] : 0) + leftpad_k)
        , offset_k_new(!AppendKV || cu_seqlens_k_new == nullptr ? 0 : cu_seqlens_k_new[bidb])
        , seqlen_q(!Varlen
                   ? seqlen_q_static
                   : (seqused_q ? seqused_q[bidb] : (cu_seqlens_q ? cu_seqlens_q[bidb + 1] - cu_seqlens_q[bidb] : seqlen_q_static)))
        , seqlen_k_og(!Varlen
                      ? seqlen_k_static
                      : (seqused_k ? seqused_k[bidb] : (cu_seqlens_k ? cu_seqlens_k[bidb + 1] - cu_seqlens_k[bidb] : seqlen_k_static)) - leftpad_k)
        , seqlen_k_new(!AppendKV
                       ? 0
                       : (cu_seqlens_k_new ? cu_seqlens_k_new[bidb + 1] - cu_seqlens_k_new[bidb] : shape_K_new_0))
        , seqlen_k(!AppendKV ? seqlen_k_og : seqlen_k_og + seqlen_k_new)
        , seqlen_rotary(!AppendKV || !seqlens_rotary ? seqlen_k_og + leftpad_k : seqlens_rotary[bidb])
    {
    }

};

} // namespace flash


''',
'single_launch.h': r'''#ifndef PAL_SCHED
#define PAL_SCHED 1
#endif
#ifndef PAL_TREE
#define PAL_TREE 0
#endif
#ifndef PAL_STAGES
#define PAL_STAGES 2
#endif
#ifndef PAL_LAZY
#define PAL_LAZY 0
#endif
#ifndef PAL_TAU
#define PAL_TAU 0.75
#endif
#ifndef PAL_BLOCKN
#define PAL_BLOCKN 160
#endif
#ifndef PAL_BLOCKM
#define PAL_BLOCKM 192
#endif
#ifndef PAL_NOMAX
#define PAL_NOMAX 0
#endif
#ifndef PAL_PTPF
#define PAL_PTPF 0
#endif
#ifndef PAL_POLY
#define PAL_POLY 0
#endif


/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"  // For device_kernel
#include <cutlass/kernel_hardware_info.h>
#include "cutlass/cluster_launch.hpp"
#include "cutlass/kernel_launch.h"

#include "flash.h"
#include "tile_size.h"
#include "tile_scheduler.hpp"
#include "flash_fwd_kernel_sm90.h"
#include "mainloop_fwd_sm90_tma_gmma_ws.hpp"
#include "epilogue_fwd.hpp"

using namespace cute;

template <int Arch, int kHeadDim, int kHeadDimV, int ClusterM, typename Element, typename ElementOut,
          bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool PagedKVNonTMA, bool AppendKV, bool HasQv, bool OnlyQv,
          bool PackGQA, bool Split, bool V_colmajor, bool Use_one_mma_wg, bool Has_sparse_mask=false, int PalSched=0>
void run_flash_fwd(Flash_fwd_params &params, cudaStream_t stream) {
    static_assert(!(Is_causal && Is_local), "Causal and Local cannot be enabled at the same time");
    static_assert(!(AppendKV && V_colmajor), "AppendKV and V_colmajor cannot be enabled at the same time");
    static_assert(!(AppendKV && !Varlen), "AppendKV requires Varlen");
    static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;
    static constexpr bool FP8_TransposeV = Is_FP8 && !V_colmajor;
    using ArchTag = std::conditional_t<Arch >= 90, cutlass::arch::Sm90, cutlass::arch::Sm80>;
    using ElementSink=cutlass::bfloat16_t;

    // Can't use structured binding since it's not compatible with constexpr
    static constexpr std::tuple<int, int, bool, bool> kBlockMN_RS_IntraWGOverlap = tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element) /*element_size*/, V_colmajor, PagedKVNonTMA, Has_softcap, Use_one_mma_wg);
    static constexpr std::tuple<int, int, int, int, bool> kBlockMN_kNWarps_Stages_RS = tile_size_fwd_sm8x(Arch == 86 || Arch == 89, kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element) /*element_size*/, PagedKVNonTMA, Varlen && Split, Has_softcap, AppendKV);
    static constexpr int kBlockM = Arch >= 90 ? std::get<0>(kBlockMN_RS_IntraWGOverlap) : std::get<0>(kBlockMN_kNWarps_Stages_RS);
    static constexpr int kBlockN = Arch >= 90 ? std::get<1>(kBlockMN_RS_IntraWGOverlap) : std::get<1>(kBlockMN_kNWarps_Stages_RS);
    static constexpr bool MmaPV_is_RS = std::get<2>(kBlockMN_RS_IntraWGOverlap);
    static constexpr bool IntraWGOverlap = std::get<3>(kBlockMN_RS_IntraWGOverlap);
    static constexpr int kNWarps = std::get<2>(kBlockMN_kNWarps_Stages_RS);
    static constexpr int kStages = Arch >= 90 ? PAL_STAGES : std::get<3>(kBlockMN_kNWarps_Stages_RS);
    static constexpr bool Q_in_regs = Arch >= 90 ? false : std::get<4>(kBlockMN_kNWarps_Stages_RS);

    using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using TileShape_MNK_PV = cute::Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
    using ClusterShape = cute::Shape<Int<ClusterM>, _1, _1>;
    static_assert(Arch >= 90, "sm_90a build: the Sm80 mainloop and kernel are not included");
    using CollectiveMainloop = flash::CollectiveMainloopFwdSm90<kStages, ClusterShape, TileShape_MNK, kHeadDimV, Element, float, cutlass::arch::Sm90, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, HasQv, OnlyQv, MmaPV_is_RS, IntraWGOverlap, PackGQA, Split, V_colmajor, ElementSink, Has_sparse_mask>;
    using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, FP8_TransposeV>;

    static constexpr int NumProducerThreads = Arch >= 90 ? CollectiveMainloop::NumProducerThreads : CollectiveMainloop::NumMmaThreads;
    static constexpr bool LPT = Is_causal || Is_local;
    static constexpr bool Sort = !Is_local;
    using SchedulerPersistent = std::conditional_t<Varlen,
        flash::VarlenDynamicPersistentTileScheduler<kBlockM, kBlockN, CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, Arch >= 90 /*WarpSpecialized*/, LPT, Sort, true /*Prepared*/>,
        std::conditional_t<!Is_causal && !Is_local,
            flash::StaticPersistentTileScheduler<Split>,
            flash::DynamicPersistentTileScheduler<CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, Arch >= 90 /*WarpSpecialized*/>
        >
    >;
    using SchedulerSingleTile = flash::SingleTileScheduler<Varlen, Split, PackGQA, kBlockM>;
    // If Split then we probably don't have enough work for PersistentScheduler to be useful.
    // However, if Varlen (e.g., during decode where we have max_seqlens), using PersistentScheduler is better
    // since we'll avoid launching a bunch of thread blocks that immediately exit.
    // On Sm80, noncausal persistent seems a bit slower.
    static constexpr bool UsePersistentScheduler = Arch >= 90 ? !(Split && !Varlen) : ((Is_causal && !Varlen) || (Varlen && Split));
    using Scheduler = std::conditional_t<PalSched >= 1 || !UsePersistentScheduler, SchedulerSingleTile, SchedulerPersistent>;
    using AttnKernel = flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>>;

    bool const is_varlen_q = params.cu_seqlens_q;
    bool const is_varlen_k = params.cu_seqlens_k;
    bool const is_varlen_k_new = params.cu_seqlens_knew;
    int seqlen_q = !is_varlen_q ? params.seqlen_q : params.total_q;
    int batch_q = !is_varlen_q ? params.b : 1;
    int batch_k = !is_varlen_k ? (params.kv_batch_idx ? params.b_k : params.b) : 1;
    typename CollectiveMainloop::StrideV v_strides =
        cute::conditional_return<!V_colmajor>(
            make_stride(params.v_row_stride, _1{}, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0),
            make_stride(_1{}, params.v_dim_stride, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0));
    typename CollectiveMainloop::Arguments mainloop_args = {
        static_cast<Element const*>(params.q_ptr),
        {seqlen_q, params.d, params.h, batch_q},  // shape_Q
        {params.q_row_stride, _1{}, params.q_head_stride, !is_varlen_q ? params.q_batch_stride : 0},  // stride_Q
        static_cast<Element*>(params.k_ptr),
        {!params.page_table ? (!is_varlen_k ? params.seqlen_k : params.total_k) : params.page_size,
            params.d, params.h_k, !params.page_table ? batch_k : params.num_pages},  // shape_K
        {params.k_row_stride, _1{}, params.k_head_stride, !is_varlen_k ? params.k_batch_stride : 0},  // stride_K
        static_cast<Element*>(params.v_ptr),
        params.dv,  // headdim_v
        v_strides,  // stride_V
        static_cast<Element const*>(params.knew_ptr),
        {!is_varlen_k_new ? params.seqlen_knew : params.total_knew, params.d, params.h_k, !is_varlen_k_new ? params.b : 1},  // shape_K_new
        {params.knew_row_stride, _1{}, params.knew_head_stride, !is_varlen_k_new ? params.knew_batch_stride : 0},  // stride_K_new
        static_cast<Element const*>(params.vnew_ptr),
        {params.vnew_row_stride, _1{}, params.vnew_head_stride, !is_varlen_k_new ? params.vnew_batch_stride : 0}, // stride_V_new
        static_cast<Element const*>(params.qv_ptr),
        {params.qv_row_stride, _1{}, params.qv_head_stride, !is_varlen_q ? params.qv_batch_stride : 0},  // stride_Qv
        static_cast<Element const*>(params.rotary_cos_ptr),
        {params.seqlen_k, params.rotary_dim / 2},  // shape_rotary, the seqlen shape doesn't matter
        {params.rotary_dim / 2, _1{}},  // stride_rotary_cos
        static_cast<Element const*>(params.rotary_sin_ptr),
        {params.rotary_dim / 2, _1{}},  // stride_rotary_sin
        params.is_rotary_interleaved,
        params.page_table,
        // if page_size is not set, avoid dividing by zero
        {params.kv_batch_idx ? params.b_k : params.b, !params.page_table ? 0 : params.seqlen_k / params.page_size}, // shape_page_table
        {params.page_table_batch_stride, _1{}},  // stride_page_table
        params.scale_softmax,
        params.q_descale_ptr, params.k_descale_ptr, params.v_descale_ptr,
        {params.q_descale_batch_stride, params.q_descale_head_stride},
        {params.k_descale_batch_stride, params.k_descale_head_stride},
        {params.v_descale_batch_stride, params.v_descale_head_stride},
        params.window_size_left, params.window_size_right, params.attention_chunk,
        params.softcap,
        params.num_splits,
        params.kv_batch_idx,
        params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
        params.seqused_q, params.seqused_k,
        params.leftpad_k, params.seqlens_rotary,
        static_cast<ElementSink const*>(params.sink_ptr)
    };
    // Sparse Mask for Masked MHA (topk-based sparse attention), SM90 only
    if constexpr (Arch >= 90) {
        mainloop_args.sparse_mask_fine = params.sparse_mask_fine;
        mainloop_args.sparse_mask_max_k_blocks = params.sparse_mask_max_k_blocks;
        mainloop_args.sparse_mask_fine_q_stride = params.sparse_mask_fine_q_stride;
        mainloop_args.sparse_mask_fine_k_stride = params.sparse_mask_fine_k_stride;
        mainloop_args.total_q = params.total_q;
    }
    typename CollectiveEpilogue::Arguments epilogue_args {
        static_cast<ElementOut*>(params.o_ptr),
        {seqlen_q, params.dv, params.h, batch_q, params.num_splits},  // shape_O
        {params.o_row_stride, _1{}, params.o_head_stride, !is_varlen_q ? params.o_batch_stride : 0, 0}, // stride_O
        static_cast<float*>(params.oaccum_ptr),
        {params.oaccum_row_stride, _1{}, params.oaccum_head_stride, !is_varlen_q ? params.oaccum_batch_stride : 0, params.oaccum_split_stride}, // stride_O_partial
        static_cast<float*>(params.softmax_lse_ptr),
        {_1{}, seqlen_q, !is_varlen_q ? params.h * seqlen_q : 0, 0},  // stride_LSE
        static_cast<float*>(params.softmax_lseaccum_ptr),
        {_1{}, seqlen_q, !is_varlen_q ? params.h * seqlen_q : 0, params.h * seqlen_q * batch_q},  // stride_LSE_partial
        params.h_k,
        params.cu_seqlens_q, params.seqused_q
    };

    int qhead_per_khead = !PackGQA ? 1 : cutlass::ceil_div(params.h, params.h_k);
    int num_blocks_m = cutlass::ceil_div(params.seqlen_q * qhead_per_khead, get<0>(TileShape_MNK{}));
    num_blocks_m = cutlass::round_up(num_blocks_m, size<0>(ClusterShape{}));
    typename flash::TileSchedulerArguments scheduler_args {
        num_blocks_m, !PackGQA ? params.h : params.h_k, params.b, params.num_splits,
        params.h / params.h_k,
        params.seqlen_q,
        params.seqlen_k, params.d, params.dv, sizeof(Element),
        params.tile_count_semaphore, params.cu_seqlens_q, params.seqused_q,
        params.num_splits_dynamic_ptr,
        params.num_m_blocks_ptr,
        params.varlen_batch_idx_ptr,
        params.num_nheads_in_l2_ptr
    };


    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
        mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args
    });

    dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
    dim3 block_dims = AttnKernel::get_block_shape();
    int smem_size = AttnKernel::SharedStorageSize;
    // int smem_size_q = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_q));
    // int smem_size_k = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_k));
    // int smem_size_v = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v));
    // printf("smem_size = %d, q = %d, k = %d, v = %d\n", smem_size, smem_size_q, smem_size_k, smem_size_v);
    // Get the ptr to kernel function.
    if constexpr (size(ClusterShape{}) > 1) {
        void const* kernel = (void const*) cutlass::device_kernel<AttnKernel>;
        if (smem_size >= 48 * 1024) {
            CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
        dim3 cluster_dims(size<0>(ClusterShape{}), size<1>(ClusterShape{}), size<2>(ClusterShape{}));
        cutlass::ClusterLaunchParams launch_params{grid_dims, block_dims, cluster_dims, smem_size, stream};
        cutlass::launch_kernel_on_cluster(launch_params, kernel, kernel_params);
    } else {
        auto kernel = cutlass::device_kernel<AttnKernel>;
        if (smem_size >= 48 * 1024) {
            CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
        // kernel<<<grid_dims, block_dims, smem_size, stream>>>(kernel_params);
        cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params,
                                           Arch >= 90 && Varlen && !params.skip_scheduler_metadata_computation && params.prepare_varlen_pdl /*launch_with_pdl*/);
    }
    CHECK_CUDA_KERNEL_LAUNCH();
}


''',
'sm90_pipeline_no_cluster.hpp': r'''

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include<cutlass/pipeline/sm90_pipeline.hpp>

namespace cutlass {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

// As of Cutlass v3.6.0, if size(ClusterShape) == 1, PipelineTmaAsync has all threads
// signaling the barrier during consumer_release. This causes a perf regression in FA3
// forward pass (especially hdim 128 causal). We instead reimplement the version of
// PipelineTmaAsync before v3.6.0 where only 1 out of 128 threads signals the barrier.
//
// Assumption: params.num_consumers % NumThreadsPerWarpGroup == 0
template <int Stages_, class Base=cutlass::PipelineTmaAsync<Stages_>>
class PipelineTmaAsyncNoCluster: public Base {
public:
  using FullBarrier = typename Base::FullBarrier;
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
      // Barrier FULL and EMPTY init
      constexpr int producer_arv_cnt = 1;
      uint32_t const num_consumer_warpgroups_per_cluster = (params.num_consumers + NumThreadsPerWarpGroup - 1) / NumThreadsPerWarpGroup;
      uint32_t const multicast_consumer_arrival_count = num_consumer_warpgroups_per_cluster;

      cutlass::arch::detail::initialize_barrier_array_pair_aligned<decltype(storage.full_barrier_), decltype(storage.empty_barrier_), Stages>(
          storage.full_barrier_, storage.empty_barrier_, producer_arv_cnt, multicast_consumer_arrival_count);
    }
    cutlass::arch::fence_barrier_init();
  }

  template<class ClusterShape, class InitBarriers, class InitMasks>
  CUTLASS_DEVICE
  PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape, InitBarriers = {}, InitMasks = {})
      : Base(storage, params, make_shape(_1{}, _1{}, _1{}) /*cluster_shape*/, cute::false_type{} /*init_barriers*/, cute::false_type{} /*init_masks*/)
      , empty_barrier_ptr_(&storage.empty_barrier_[0]) {

    int warp_idx = canonical_warp_idx_sync();
    int lane_predicate = cute::elect_one_sync();

    static_assert(cute::is_same_v<InitBarriers, cute::true_type> || cute::is_same_v<InitBarriers, cute::false_type>);
    static_assert(cute::is_same_v<InitMasks, cute::true_type> || cute::is_same_v<InitMasks, cute::false_type>);
    if constexpr (cute::is_same_v<InitBarriers, cute::true_type>) {
      init_barriers(storage, params);
    }

  }

  // Constructor
  template<class ClusterShape>
  CUTLASS_DEVICE
  PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape)
      : PipelineTmaAsyncNoCluster(storage, params, cluster_shape, cute::true_type{}, cute::true_type{}) { }

  template<class ClusterShape, class InitBarriers>
  CUTLASS_DEVICE
  PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape, InitBarriers = {})
      : PipelineTmaAsyncNoCluster(storage, params, cluster_shape, InitBarriers{}, cute::true_type{}) { }

  CUTLASS_DEVICE
  void consumer_release(PipelineState state) {
    consumer_release(state.index());
  }

private:
  EmptyBarrier* const empty_barrier_ptr_ = nullptr;

  // Consumer signalling Producer of completion
  // Ensures all blocks in the Same Row and Column get notifed.
  CUTLASS_DEVICE
  void consumer_release(uint32_t stage, uint32_t skip = false) {
    empty_barrier_ptr_[stage].arrive(0 /*dst_blockid_*/, uint32_t(threadIdx.x % cutlass::NumThreadsPerWarpGroup == 0) & (!skip) /*is_signaling_thread*/);
  }

};


////////////////////////////////////////////////////////////////////////////////////////////////////

} // end namespace cutlass


''',
'softmax.h': r'''#ifndef PAL_SCHED
#define PAL_SCHED 1
#endif
#ifndef PAL_TREE
#define PAL_TREE 0
#endif
#ifndef PAL_STAGES
#define PAL_STAGES 2
#endif
#ifndef PAL_LAZY
#define PAL_LAZY 0
#endif
#ifndef PAL_TAU
#define PAL_TAU 0.75
#endif
#ifndef PAL_BLOCKN
#define PAL_BLOCKN 160
#endif
#ifndef PAL_BLOCKM
#define PAL_BLOCKM 192
#endif
#ifndef PAL_NOMAX
#define PAL_NOMAX 0
#endif
#ifndef PAL_PTPF
#define PAL_PTPF 0
#endif
#ifndef PAL_POLY
#define PAL_POLY 0
#endif

/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cmath>

#include <cute/tensor.hpp>

#include <cutlass/numeric_types.h>

#include "utils.h"

namespace flash {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void thread_reduce_(Tensor<Engine0, Layout0> const &tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
    static_assert(Layout0::rank == 2, "Only support 2D Tensor");
    static_assert(Layout1::rank == 1, "Only support 1D Tensor");
    CUTE_STATIC_ASSERT_V(size<0>(summary) == size<0>(tensor));
    #pragma unroll
    for (int ni = 0; ni < size<1>(tensor); ni++) {
        #pragma unroll
        for (int mi = 0; mi < size<0>(tensor); mi++) {
            summary(mi) = zero_init && ni == 0 ? tensor(mi, ni) : op(summary(mi), tensor(mi, ni));
        }
    }
}

template<typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void quad_allreduce_(Tensor<Engine0, Layout0> &dst, Tensor<Engine1, Layout1> &src, Operator &op) {
    CUTE_STATIC_ASSERT_V(size(dst) == size(src));
    #pragma unroll
    for (int i = 0; i < size(dst); i++) {
        dst(i) = Allreduce<4>::run(src(i), op);
    }
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void reduce_(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
    thread_reduce_<zero_init>(tensor, summary, op);
    quad_allreduce_(summary, summary, op);
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_max(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &max){
    MaxOp<float> max_op;
#if PAL_TREE
    constexpr int N = CUTE_STATIC_V(size<1>(tensor));
    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); mi++) {
        float v[N];
        #pragma unroll
        for (int ni = 0; ni < N; ni++) { v[ni] = tensor(mi, ni); }
        #pragma unroll
        for (int s = 1; s < N; s *= 2) {
            #pragma unroll
            for (int i = 0; i + s < N; i += 2 * s) { v[i] = max_op(v[i], v[i + s]); }
        }
        max(mi) = zero_init ? v[0] : max_op(max(mi), v[0]);
    }
    quad_allreduce_(max, max, max_op);
#else
    reduce_<zero_init>(tensor, max, max_op);
#endif
}

template<bool zero_init=true, bool warp_reduce=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &sum){
    SumOp<float> sum_op;
    thread_reduce_<zero_init>(tensor, sum, sum_op);
    if constexpr (warp_reduce) { quad_allreduce_(sum, sum, sum_op); }
}

// Apply the exp to all the elements.
template <bool Scale_max=true, bool Check_inf=true, int Max_offset=0,
        typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_exp2(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> const &max, const float scale) {
    // For FP8, we can subtract max by 8.0 so that the value after exp2 is in the range of [0, 256].
    // This lets us use more of the FP8 range (instead of just [0, 1]) to reduce underflow.
    static constexpr float max_offset = float(Max_offset);  // We can only template on int, not float
    static_assert(Layout0::rank == 2, "Only support 2D Tensor");
    static_assert(Layout1::rank == 1, "Only support 1D Tensor");
    CUTE_STATIC_ASSERT_V(size<0>(max) == size<0>(tensor));
    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); ++mi) {
        // If max is -inf, then all elements must have been -inf (possibly due to masking).
        // We don't want (-inf - (-inf)) since that would give NaN.
        const float max_scaled = Check_inf
            ? (max(mi) == -INFINITY ? 0.f : (!Scale_max ? max(mi) : max(mi) * scale) - max_offset)
            : (!Scale_max ? max(mi) : max(mi) * scale) - max_offset;
        #pragma unroll
        for (int ni = 0; ni < size<1>(tensor); ++ni)  {
            // Instead of computing exp(x - max), we compute exp2(x * log_2(e) -
            // max * log_2(e)). This allows the compiler to use the ffma
            // instruction instead of fadd and fmul separately.
            tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int kNRows, int Max_offset=0>
struct Softmax {

    using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
    TensorT row_max, row_sum;
    float const softmax_scale_log2;

    bool has_sink = false;
    TensorT row_sink;

    CUTLASS_DEVICE Softmax(float const softmax_scale_log2_) : softmax_scale_log2(softmax_scale_log2_) {};

    template<bool Is_first, bool Check_inf=false, typename Tensor0>
    __forceinline__ __device__ TensorT max_get_scale(Tensor0 &acc_s) {
        // Reshape acc_s from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
        TensorT scores_scale;
        if constexpr (Is_first) {
            flash::template reduce_max</*zero_init=*/true>(scores, row_max);
            cute::fill(scores_scale, 1.f);
        } else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev);
#if PAL_NOMAX
            if constexpr (!Check_inf) { cute::fill(scores_scale, 1.f); return scores_scale; }
#endif
            flash::template reduce_max</*zero_init=*/false>(scores, row_max);
            #pragma unroll
            for (int mi = 0; mi < size(row_max); ++mi) {
                float scores_max_cur = !Check_inf
                    ? row_max(mi)
                    : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
#if PAL_LAZY
                if (!Check_inf && (scores_max_cur - scores_max_prev(mi)) * softmax_scale_log2 <= float(PAL_TAU)) {
                    row_max(mi) = scores_max_prev(mi); scores_scale(mi) = 1.f; continue;
                }
#endif
                scores_scale(mi) = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
                row_sum(mi) *= scores_scale(mi);
            }
        }
        return scores_scale;
    };

    template<bool Is_packGQA, typename Tensor0>
    __forceinline__ __device__ void set_row_sink(Tensor0 &sSink, int bidh, int qhead_per_khead = 0, int row_start = 0, int row_step = 0) {
        has_sink = true;
        if constexpr (!Is_packGQA) {
            #pragma unroll
            for(int mi = 0; mi < size(row_sink); ++mi) {
                row_sink(mi) = static_cast<float>(sSink(bidh));
            }
        } else {
            #pragma unroll
            for(int mi = 0; mi < size(row_sink); ++mi) {
                int row   = row_start + mi * row_step;
                int head  = bidh * qhead_per_khead + row % qhead_per_khead; 
                row_sink(mi) = static_cast<float>(sSink(head));
            }
        }
    }

    template<bool Is_first, bool Check_inf=false, typename Tensor0>
    __forceinline__ __device__ void online_softmax(Tensor0 &acc_s) {
        // Reshape acc_s from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
        TensorT max_scaled_values;
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            max_scaled_values(mi) = Check_inf
                ? (row_max(mi) == -INFINITY ? 0.f : row_max(mi) * softmax_scale_log2 - float(Max_offset))
                : row_max(mi) * softmax_scale_log2 - float(Max_offset);
        }
        SumOp<float> sum_op;
        #pragma unroll
        for (int nb = 0; nb < size<1>(scores); nb += 4) {
            #pragma unroll
            for (int ni = nb; ni < nb + 4 && ni < size<1>(scores); ++ni) {
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) {
#if PAL_POLY
                    if ((ni % PAL_POLY) == PAL_POLY - 1) {
                        float const x_ = fmaxf(scores(mi, ni) * softmax_scale_log2 - max_scaled_values(mi), -127.f);
                        float const r_ = x_ + 12582912.f;
                        float const f_ = x_ - (r_ - 12582912.f);
                        float const p_ = fmaf(fmaf(fmaf(0.0555041086648216f, f_, 0.2402264923172305f), f_, 0.6931471805599453f), f_, 1.0f);
                        scores(mi, ni) = __int_as_float(__float_as_int(p_) + (__float_as_int(r_) << 23));
                    } else
#endif
                    scores(mi, ni) = exp2f(scores(mi, ni) * softmax_scale_log2 - max_scaled_values(mi));
                }
            }
            #pragma unroll
            for (int ni = nb; ni < nb + 4 && ni < size<1>(scores); ++ni) {
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) {
                    row_sum(mi) = Is_first && ni == 0 ? scores(mi, ni) : sum_op(row_sum(mi), scores(mi, ni));
                }
            }
        }
    };

    __forceinline__ __device__ TensorT finalize(float const final_scale=1.f) {
        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);

        TensorT scores_scale;
        #pragma unroll
        for (int mi = 0; mi < size(row_sum); ++mi) {
            if (row_max(mi) == -INFINITY) { row_max(mi) = 0.f; }
            
            float sum = row_sum(mi);
            if (has_sink) {
                const float max_scaled = row_max(mi) * softmax_scale_log2 - Max_offset;
                float const extra = exp2f(float(M_LOG2E) * row_sink(mi) - max_scaled);
                sum += extra;
            }
            
            float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
            scores_scale(mi) = inv_sum * final_scale;
            // For FP8, we might have scaled the output of exp by 2**8 so we need to divide sum by that amount.
            if constexpr (Max_offset != 0) {
                static constexpr float sum_scale = 1.f / float(1 << Max_offset);
                sum *= sum_scale;
            }
            row_sum(mi) = (sum == 0.f || sum != sum) ? -INFINITY : row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);
        }
        return scores_scale;
    };

    template<typename Tensor1>
    __forceinline__ __device__ void rescale_o(Tensor1 &acc_o, TensorT const &scores_scale) {
        // Reshape acc_o from (MMA=4, MMA_M, MMA_K) to (nrow=(2, MMA_M), ncol=(2, MMA_K))
        Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        static_assert(CUTE_STATIC_V(size<0>(acc_o_rowcol)) == kNRows);
#if PAL_LAZY
        bool pal_need = false;
        #pragma unroll
        for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) { pal_need |= scores_scale(mi) != 1.f; }
        if (!__any_sync(0xffffffffu, pal_need)) { return; }
#endif
        #pragma unroll
        for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= scores_scale(mi); }
        }
    };

};

}  // namespace flash

''',
'tile_scheduler.hpp': r'''
/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cutlass/fast_math.h"
#include "cutlass/arch/barrier.h"

#include "named_barrier.hpp"
#include "utils.h"

namespace flash {

///////////////////////////////////////////////////////////////////////////////

// Host side kernel arguments
struct TileSchedulerArguments {
    // num_head is num_head_q if not PackGQA, else num_head_k
    int const num_blocks, num_head, num_batch, num_splits;
    int const qhead_per_khead;
    int const seqlen;  // Only used if Varlen and cu_seqlens == nullptr and seqused == nullptr
    int const seqlen_k, headdim, headdim_v, element_size;  // Used to calculate L2 swizzling
    int* const tile_count_semaphore = nullptr;
    int const* const cu_seqlens = nullptr;
    int const* const seqused = nullptr;
    int const* const num_splits_dynamic_ptr = nullptr;
    int const* const num_m_blocks_ptr = nullptr;
    int const* const varlen_batch_idx_ptr = nullptr;
    // int const* const num_n_blocks_ptr = nullptr;
    int const* const num_nheads_in_l2_ptr = nullptr;
};

///////////////////////////////////////////////////////////////////////////////

template<bool Varlen=false, bool Split=false, bool PackGQA=false, int kBlock=128>
class SingleTileScheduler {

public:

    using SharedStorage = int;

    // Device side kernel params
    struct Params {
        int const num_blocks, num_head, num_batch, num_splits;
        int const qhead_per_khead;
        int const seqlen;
        cutlass::FastDivmod nsplits_divmod;
        int const* const cu_seqlens;
        int const* const seqused;
        int const* const num_splits_dynamic_ptr = nullptr;
        int* semaphore = nullptr;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        assert(!Split || !Varlen || args.num_splits_dynamic_ptr != nullptr);
        assert(!Split || !Varlen || args.num_splits < (1 << 16)); // We use the top 16 bits to store num_splits
        return {args.num_blocks, args.num_head, args.num_batch, !Split ? 1 : args.num_splits,
                args.qhead_per_khead, args.seqlen,
                cutlass::FastDivmod(!Split ? 1 : args.num_splits),
                !Varlen ? nullptr : args.cu_seqlens, !Varlen ? nullptr : args.seqused,
                args.num_splits_dynamic_ptr, args.tile_count_semaphore};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(params.num_blocks), uint32_t((!Split ? 1 : params.num_splits) * params.num_head), uint32_t(params.num_batch)};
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
            return {block_idx, bidh, bidb, !Split ? 0 : split_idx};
        }

    };

    CUTLASS_DEVICE
    SingleTileScheduler(SharedStorage* const smem_scheduler) { }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        WorkTileInfo work_info {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z), 0};
        if constexpr (Split) {
            int split_idx;
            work_info.bidh = params.nsplits_divmod.divmod(split_idx, work_info.bidh);
            work_info.split_idx = split_idx;
        }
        bool is_valid_tile = true;
        if constexpr (Varlen) {
            int seqlen = params.seqused
                ? params.seqused[work_info.bidb]
                : (params.cu_seqlens ? params.cu_seqlens[work_info.bidb + 1] - params.cu_seqlens[work_info.bidb] : params.seqlen);
            if constexpr (PackGQA) { seqlen *= params.qhead_per_khead; }
            is_valid_tile = work_info.block_idx * kBlock < seqlen;
        }
        if constexpr (Varlen && Split) {
            int num_splits_dynamic = params.num_splits_dynamic_ptr ? params.num_splits_dynamic_ptr[work_info.bidb] : params.num_splits;
            is_valid_tile &= work_info.split_idx < num_splits_dynamic;
            // Use the top 16 bits to store num_splits
            work_info.split_idx |= (num_splits_dynamic << 16);
        }
        work_info.bidb = is_valid_tile ? work_info.bidb : -1;
        return work_info;
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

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

///////////////////////////////////////////////////////////////////////////////

template<bool Split=false>
class StaticPersistentTileScheduler {

public:

    using SharedStorage = int;

    // Device side kernel params
    struct Params {
        int total_blocks;
        cutlass::FastDivmod m_block_divmod, head_divmod;
        cutlass::FastDivmod nsplits_divmod;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        return {args.num_blocks * args.num_head * args.num_batch * (!Split ? 1 : args.num_splits),
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head * (!Split ? 1 : args.num_splits)),
                cutlass::FastDivmod(!Split ? 1 : args.num_splits)};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int block, bidh, bidb;
            bidb = params.head_divmod.divmod(bidh, params.m_block_divmod.divmod(block, tile_idx));
            int split_idx = 0;
            if constexpr (Split) {
                bidh = params.nsplits_divmod.divmod(split_idx, bidh);
            }
            return {block, bidh, bidb, split_idx};
        }

    };

    CUTLASS_DEVICE
    StaticPersistentTileScheduler(SharedStorage* const smem_scheduler) {};

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x)};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        return {current_work.tile_idx + int(gridDim.x)};
    }

};

///////////////////////////////////////////////////////////////////////////////

template<int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp,
        bool Split=false, bool PackGQA=false, bool WarpSpecialized=true>
class DynamicPersistentTileScheduler {

    // This scheduler targets the causal (or local) case where each tile takes different
    // amount of time. We use longest-processing-time-first scheduling:
    // the longest remaining tile is assigned to the first SM that's free.
    // SM indicates they are free by incrementing a semaphore.
    // However, we have to make sure K & V still fit into L2 cache, so we perform scheduling
    // on "sections" of the head & batch dimension, each section consisting of e.g. 8 heads.
    // This is the L2 swizzling part. The size of each section is precomputed based on the
    // size of K & V and the L2 cache size.

    static_assert(WarpSpecialized || NumProducerThreads == NumMmaThreads);
    static constexpr int NumThreads = WarpSpecialized ? NumMmaThreads + NumProducerThreads : NumMmaThreads;

public:
    using SharedStorage = int;

protected:
    SharedStorage* const tile_count_smem;

public:

    // Device side kernel params
    struct Params {
        int const total_blocks;
        cutlass::FastDivmod const m_block_divmod, head_divmod;
        cutlass::FastDivmod const l2_minor_divmod, l2_major_divmod;
        cutlass::FastDivmod const l2_minor_residual_divmod;
        int const num_hb_quotient;
        int* const tile_count_semaphore;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        long long const size_one_kv_head = long(args.seqlen_k) * long(args.headdim + args.headdim_v) * long(args.element_size);
        int const size_l2 = 32 * 1024 * 1024;  // 32 MB for K & V
        // Swizzle is the size of each "section". Round swizzle to a power of 2
        // If not PackGQA already, the size of each section can increase by qhead_per_khead
        // Need to be careful about the case where only one head will fit
        auto find_log2_floor = [&](int n) { return 31 - cutlass::clz(n); };
        // Seems faster if swizzle if a power of 2
        int const swizzle = (size_l2 < size_one_kv_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_kv_head))) * (PackGQA ? 1 : args.qhead_per_khead);
        // If we're in the last section (called residual), we don't want to divide by
        // swizzle. Instead we want to divide by the remainder.
        int const num_hb_remainder = (args.num_head * args.num_batch) % swizzle;
        int const num_split_blocks = args.num_blocks * (!Split ? 1 : args.num_splits);
        // printf("num_split_blocks = %d, num_head = %d, num_batch = %d, swizzle = %d, PackGQA = %d, qhead_per_khead = %d, num_hb_remainder = %d\n", num_split_blocks, args.num_head, args.num_batch, swizzle, int(PackGQA), args.qhead_per_khead, num_hb_remainder);
        assert(args.tile_count_semaphore != nullptr);
        return {num_split_blocks * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
                cutlass::FastDivmod(swizzle), cutlass::FastDivmod(swizzle * num_split_blocks),
                // don't divide by 0
                cutlass::FastDivmod(num_hb_remainder > 0 ? num_hb_remainder : 1),
                (args.num_head * args.num_batch) / swizzle,
                args.tile_count_semaphore};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int block, bidh, bidb;
            int l2_mod, bidhb, bidhb_residual;
            bidhb = params.l2_major_divmod.divmod(l2_mod, tile_idx);
            // If we're in the last section (called residual), we don't want to divide by
            // swizzle. Instead we want to divide by the remainder.
            if (bidhb < params.num_hb_quotient) {
                block = params.l2_minor_divmod.divmod(bidhb_residual, l2_mod);
            } else {
                block = params.l2_minor_residual_divmod.divmod(bidhb_residual, l2_mod);
            }
            bidb = params.head_divmod.divmod(bidh, bidhb * params.l2_minor_divmod.divisor + bidhb_residual);
            int split_idx = 0;
            if constexpr (Split) {
                split_idx = params.m_block_divmod.divmod(block, block);
            }
            // Longest-processing-time-first
            block = params.m_block_divmod.divisor - 1 - block;
            return {block, bidh, bidb, split_idx};
        }

    };

    CUTLASS_DEVICE
    DynamicPersistentTileScheduler(SharedStorage* const smem_scheduler) : tile_count_smem(smem_scheduler) {};

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x)};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {
        if (WarpSpecialized || cutlass::canonical_warp_idx_sync() > 0) {
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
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
            // thread 0 already has the right tile_idx, just need to broadcast to the rest of warp 0
            int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0 /*lane*/);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            if (threadIdx.x % NumProducerThreads == 0) {
                *tile_count_smem = current_work.tile_idx;
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            return {new_tile_idx};
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            int tile_idx = *tile_count_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            return {tile_idx};
        }
    }

};

///////////////////////////////////////////////////////////////////////////////

template <bool Varlen, int kBlock, bool SPT = false>
class SingleTileBwdLPTScheduler {

public:

    using SharedStorage = int;

    // Device side kernel params
    struct Params {
        int const total_blocks;
        cutlass::FastDivmod const block_divmod, head_divmod;
        cutlass::FastDivmod const l2_minor_divmod, l2_major_divmod;
        cutlass::FastDivmod const l2_minor_residual_divmod;
        int const num_hb_quotient;
        int const seqlen;
        int const* const cu_seqlens;
        int const* const seqused;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        // Since it's the bwd pass, seqlen_k get passed to args.seqlen and seqlen_q is passed to args.seqlen_k
        long long const size_one_qdo_head = long(args.seqlen_k) * long(args.headdim + args.headdim_v) * long(args.element_size);
        long long const size_one_dqaccum_head = long(args.seqlen_k) * long(args.headdim) * sizeof(float);
        long long const size_one_head = size_one_qdo_head + size_one_dqaccum_head;
        int const size_l2 = 40 * 1024 * 1024;  // 40 MB for Q, dO, and dQaccum
        // Swizzle is the size of each "section". Round swizzle to a power of 2
        // Need to be careful about the case where only one head will fit
        auto find_log2_floor = [&](int n) { return 31 - cutlass::clz(n); };
        // Seems faster if swizzle if a power of 2
        int const swizzle = size_l2 < size_one_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_head));
        // If we're in the last section (called residual), we don't want to divide by
        // swizzle. Instead we want to divide by the remainder.
        int const num_hb_remainder = (args.num_head * args.num_batch) % swizzle;
        // printf("num_blocks = %d, num_head = %d, num_batch = %d, size_one_head = %d, ratio = %d, swizzle = %d, num_hb_remainder = %d\n", args.num_blocks, args.num_head, args.num_batch, size_one_head, size_l2 / size_one_head, swizzle, num_hb_remainder);
        assert(args.tile_count_semaphore != nullptr);
        return {args.num_blocks * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
                cutlass::FastDivmod(swizzle), cutlass::FastDivmod(swizzle * args.num_blocks),
                // don't divide by 0
                cutlass::FastDivmod(num_hb_remainder > 0 ? num_hb_remainder : 1),
                (args.num_head * args.num_batch) / swizzle,
                args.seqlen, !Varlen ? nullptr : args.cu_seqlens, !Varlen ? nullptr : args.seqused};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(params.total_blocks)};
    }

    struct WorkTileInfo {
        int block;
        int bidh;
        int bidb;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return bidb >= 0;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            return {block, bidh, bidb, 0 /*split_idx*/};
        }

    };

    CUTLASS_DEVICE
    SingleTileBwdLPTScheduler(SharedStorage* const smem_scheduler) { }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        int tile_idx = blockIdx.x;
        int block, bidh, bidb;
        int l2_mod, bidhb, bidhb_residual;
        bidhb = params.l2_major_divmod.divmod(l2_mod, tile_idx);
        // If we're in the last section (called residual), we don't want to divide by
        // swizzle. Instead we want to divide by the remainder.
        if (bidhb < params.num_hb_quotient) {
            block = params.l2_minor_divmod.divmod(bidhb_residual, l2_mod);
        } else {
            block = params.l2_minor_residual_divmod.divmod(bidhb_residual, l2_mod);
        }
        bidb = params.head_divmod.divmod(bidh, bidhb * params.l2_minor_divmod.divisor + bidhb_residual);
        bool is_valid_tile = true;
        int num_blocks;
        if constexpr (Varlen) {
            int seqlen = params.seqused
                ? params.seqused[bidb]
                : (params.cu_seqlens ? params.cu_seqlens[bidb + 1] - params.cu_seqlens[bidb] : params.seqlen);
            num_blocks = cute::ceil_div(seqlen, Int<kBlock>{});
            is_valid_tile = block < num_blocks;
        } else {
            num_blocks = params.block_divmod.divisor;
        }
        if constexpr (SPT) {
            block = num_blocks - block - 1;
        }
        return {block, bidh, is_valid_tile ? bidb : -1};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        return {0, 0, -1};
    }

};

///////////////////////////////////////////////////////////////////////////////

template<int kBlockM, int kBlockN, int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp,
         bool Split=false, bool PackGQA=false, bool WarpSpecialized=true, bool LPT = false, bool Sort = false, bool Prepared = true>
class VarlenDynamicPersistentTileScheduler {

    static_assert(WarpSpecialized || NumProducerThreads == NumMmaThreads);
    static constexpr int NumThreads = WarpSpecialized ? NumMmaThreads + NumProducerThreads : NumMmaThreads;

public:
    using SharedStorage = int4;

protected:
    SharedStorage* const work_info_smem;

public:

    // Device side kernel params
    struct Params {
        int num_head, num_batch;
        int const qhead_per_khead;
        int const seqlen;
        // int const max_kvblocks_in_l2;
        cutlass::FastDivmod head_divmod;
        cutlass::FastDivmod nsplits_divmod;
        int* const tile_count_semaphore;
        int const* const cu_seqlens;
        int const* const seqused;
        int const* const num_splits_dynamic_ptr;
        int const* const num_m_blocks_ptr;
        int const* const varlen_batch_idx_ptr;
        // int const* const num_n_blocks_ptr;
        int const* const num_nheads_in_l2_ptr;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        // If Split, for the purpose of scheduling, we pretend that instead there are
        // (args.num_splits * args.num_head) number of heads.
        assert(args.tile_count_semaphore != nullptr);
        assert(args.num_head < (1 << 16));  // We use the top 16 bits to store num_splits & split_idx
        assert(!Split || args.num_splits < (1 << 8)); // We use the top 8 bits to store num_splits
        // int const size_l2 = 50 * 1024 * 1024; // 50 MB
        // int const size_one_kvblock = kBlockN * (args.headdim + args.headdim_v) * args.element_size;
        // int max_kvblocks_in_l2 = size_l2 / size_one_kvblock;
        return {args.num_head, args.num_batch,
                args.qhead_per_khead, args.seqlen,
                // max_kvblocks_in_l2,
                cutlass::FastDivmod(args.num_head),
                cutlass::FastDivmod(!Split ? 1 : args.num_splits),
                args.tile_count_semaphore, args.cu_seqlens, args.seqused,
                args.num_splits_dynamic_ptr,
                args.num_m_blocks_ptr,
                args.varlen_batch_idx_ptr,
                // aras.num_n_blocks_ptr,
                args.num_nheads_in_l2_ptr};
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
            // if (blockIdx.x >= 0 && (threadIdx.x == 128 || threadIdx.x == 0)) { printf("blockIdx.x = %d, threadIdx.x = %d, checking valid, bidb = %d, params.num_batch = %d\n", blockIdx.x, threadIdx.x, bidb, params.num_batch); }
            return bidb < params.num_batch;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            auto get_actual_batch = [&](int virtual_batch) {
                if constexpr(Prepared && Sort) {
                    return params.varlen_batch_idx_ptr[virtual_batch];
                } else {
                    return virtual_batch;
                }
            };
            if constexpr (!Split) {
                return {block, bidh, get_actual_batch(bidb), 0 /*split_idx*/};
            } else {
                // the top 8 bits of bidh store num_splits and the next 8 bits store split_idx
                // reinterpret_cast to uint32_t to make sure we're not doing sign extension when we shift
                uint32_t bidh_packed = reinterpret_cast<uint32_t const&>(bidh);
                uint32_t bidh_actual_u = bidh_packed & 0x0000FFFF;
                int bidh_actual = reinterpret_cast<int&>(bidh_actual_u);
                // Use the top 16 bits of split_idx to store num_splits and the next 16 bits to store split_idx
                uint32_t split_idx_u = ((bidh_packed & 0x00FF0000) >> 16) + ((bidh_packed & 0xFF000000) >> 8);
                int split_idx = reinterpret_cast<int&>(split_idx_u);
                // int bidh_actual = params.nsplits_divmod.divmod(split_idx, bidh);
                // if (threadIdx.x == 128) {
                //     printf("blockIdx.x = %d, bidb = %d, bidh = %d, bidh_actual = %d, split_idx = %d\n", blockIdx.x, bidb, bidh, bidh_actual, split_idx);
                // }
                return {block, bidh_actual, get_actual_batch(bidb), split_idx};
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
            if constexpr (Prepared) {
                return batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1
                    ? params.num_m_blocks_ptr[batch_idx] : 0;
            } else {
                int seqlen = params.seqlen * (!PackGQA ? 1 : params.qhead_per_khead);
                if (seqlen > kBlockM) {
                    if (params.seqused) {
                        seqlen = batch_idx < params.num_batch ? params.seqused[batch_idx] : 0;
                    } else if (params.cu_seqlens) {
                        int cur_cu_seqlen = batch_idx <= params.num_batch ? params.cu_seqlens[batch_idx] : 0;
                        int next_cu_seqlen = __shfl_down_sync(0xffffffff, cur_cu_seqlen, 1);
                        seqlen = next_cu_seqlen - cur_cu_seqlen;
                    } else {
                        seqlen = params.seqlen;
                    }
                    if constexpr (PackGQA) { seqlen *= params.qhead_per_khead; }
                }
                return batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1
                    ? cute::ceil_div(seqlen, kBlockM) : 0;
                    // ? params.num_m_blocks_ptr[batch_idx] : 0;
            }
        };

        auto get_num_splits = [&] (int bidb_start) {
            int batch_idx = lane + bidb_start;
            bool is_valid = batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1;
            if constexpr (!Split) {
                return is_valid ? 1 : 0;
            } else if constexpr(Prepared) {
                return is_valid ? params.num_splits_dynamic_ptr[batch_idx] : 0;
            } else {
                return is_valid ? params.nsplits_divmod.divisor : 0;
            }
        };

        int num_m_blocks = get_num_m_blocks(current_work.bidb);  // Different for each lane
        int num_splits = get_num_splits(current_work.bidb);
        int num_split_m_blocks = !Split ? num_m_blocks : num_m_blocks * num_splits;
        // Cumulative number of blocks for the next 31 batches
        int num_m_blocks_cumulative = warp_prefix_sum(num_split_m_blocks);
        // Total number of blocks for the next 31 batches
        int m_blocks_in_group = __shfl_sync(0xffffffff, num_m_blocks_cumulative, cutlass::NumThreadsPerWarp - 1);
        // Only the lower 16 bits are the actual bidh
        // int current_bidh = !Split ? current_work.bidh : (current_work.bidh & 0x0000FFFF);
        // int group_end_tile = current_work.tile_idx - current_work.block - current_bidh * __shfl_sync(0xffffffff, num_split_m_blocks, 0 /*lane*/) + m_blocks_in_group * params.num_head;  // Same for all lanes
        // if constexpr (Split) {
        //     int current_split_idx = (current_work.bidh & 0x00FF0000) >> 16;
        //     group_end_tile -= current_split_idx * __shfl_sync(0xffffffff, num_m_blocks, 0 /*lane*/);
        // }
        // NEW: current_work.tile_idx holds group_start_tile for starting batch
        int group_end_tile = current_work.tile_idx + m_blocks_in_group * params.num_head;  // Same for all lanes
        int bidb = current_work.bidb;
        // if (blockIdx.x <= 9 && threadIdx.x == 0) {
        //     printf("Before while, blockIdx.x = %d, threadIdx.x = %d, bidb = %d, num_m_blocks = %d, next_tile_idx = %d, cur tile_idx = %d, cur block = %d, cur bidh = %d, num_split_m_blocks = %d, group_end_tile = %d, m_blocks_in_group = %d\n", blockIdx.x, threadIdx.x, current_work.bidb, num_m_blocks, next_tile_idx, current_work.tile_idx, current_work.block, current_bidh, num_split_m_blocks, group_end_tile, m_blocks_in_group);
        // }
        // if (threadIdx.x == 0 && blockIdx.x == 0) { printf("tile_idx = %d, group_end_tile = %d, num_m_blocks_cumulative = %d, m_blocks_in_group = %d\n", current_work.tile_idx, group_end_tile, num_m_blocks_cumulative, m_blocks_in_group); }
        while (group_end_tile <= next_tile_idx) {
            bidb += cutlass::NumThreadsPerWarp - 1;
            if (bidb >= params.num_batch) {
                // if (blockIdx.x <= 9 && threadIdx.x == 0) {
                //     printf("Returning early, blockIdx.x = %d, threadIdx.x = %d, bidb = %d, num_m_blocks = %d, next_tile_idx = %d, group_end_tile = %d, m_blocks_in_group = %d\n", blockIdx.x, threadIdx.x, bidb, num_m_blocks, next_tile_idx, group_end_tile, m_blocks_in_group);
                // }
                return {next_tile_idx, 0, 0, params.num_batch};
            }
            num_m_blocks = get_num_m_blocks(bidb);
            num_splits = get_num_splits(bidb);
            num_split_m_blocks = !Split ? num_m_blocks : num_m_blocks * num_splits;
            num_m_blocks_cumulative = warp_prefix_sum(num_split_m_blocks);
            m_blocks_in_group = __shfl_sync(0xffffffff, num_m_blocks_cumulative, cutlass::NumThreadsPerWarp - 1);
            group_end_tile += m_blocks_in_group * params.num_head;
            // if (blockIdx.x <= 9 && threadIdx.x == 0) {
            //     printf("Bottom of while, blockIdx.x = %d, threadIdx.x = %d, bidb = %d, num_m_blocks = %d, next_tile_idx = %d, group_end_tile = %d, m_blocks_in_group = %d\n", blockIdx.x, threadIdx.x, bidb, num_m_blocks, next_tile_idx, group_end_tile, m_blocks_in_group);
            // }
        }
        int group_start_tile = group_end_tile - m_blocks_in_group * params.num_head;
        // The next problem to process is the first one that does not have ending tile position
        // that is greater than or equal to tile index.
        int batch_idx_in_group = __popc(__ballot_sync(0xffffffff, group_start_tile + num_m_blocks_cumulative * params.num_head <= next_tile_idx));
        // if (threadIdx.x == 31 || threadIdx.x == 0) { printf("blockIdx.x = %d, tidx %d, group_start_tile = %d, num_m_blocks_cumulative = %d, num_head = %d, next_tile_idx = %d, ballot = %x, batch_idx_in_group = %d\n", blockIdx.x, threadIdx.x, group_start_tile, num_m_blocks_cumulative, params.num_head, next_tile_idx, tmp, batch_idx_in_group); }
        bidb += batch_idx_in_group;
        num_m_blocks = __shfl_sync(0xffffffff, num_m_blocks, batch_idx_in_group);
        if constexpr (Split) { num_splits = __shfl_sync(0xffffffff, num_splits, batch_idx_in_group); }
        group_start_tile += (batch_idx_in_group == 0 ? 0 : __shfl_sync(0xffffffff, num_m_blocks_cumulative, batch_idx_in_group - 1)) * params.num_head;
        int mh_block = next_tile_idx - group_start_tile;
        int block, bidh;
        if constexpr (LPT) {
            if (!Split || num_splits == 1) {
                // NOTE: code for computing nheads_in_l2 directly left as reference
                // int num_n_blocks = params.num_n_blocks_ptr ? params.num_n_blocks_ptr[bidb] : num_m_blocks;
                // auto find_log2_floor = [&](int n) { return 31 - cutlass::clz(n); };
                // int nheads_in_l2 = params.max_kvblocks_in_l2 < num_n_blocks
                //     ? 1 : 1 << find_log2_floor(params.max_kvblocks_in_l2 / num_n_blocks);
                // if constexpr (!PackGQA) { nheads_in_l2 *= params.qhead_per_khead; }
                // nheads_in_l2 = min(nheads_in_l2, params.num_head);
                auto get_nheads_in_l2 = [&](int batch_idx) {
                    if constexpr(Prepared) {
                        return params.num_head; // both KV heads fit H200 L2 for this D64 dispatch
                    } else {
                        return !PackGQA ? params.qhead_per_khead : 1;
                    }
                };
                int nheads_in_l2 = get_nheads_in_l2(bidb);
                int mh_in_l2 = nheads_in_l2 * num_m_blocks;
                int section_idx = mh_block / mh_in_l2;
                int l2_mod = mh_block - section_idx * mh_in_l2;
                // tail section
                int nheads_remainder = params.num_head - section_idx * nheads_in_l2;
                int nheads_in_this_section = nheads_in_l2 <= nheads_remainder ? nheads_in_l2 : nheads_remainder;
                block = l2_mod / nheads_in_this_section;
                int bidh_residual = l2_mod - block * nheads_in_this_section;
                bidh = section_idx * nheads_in_l2 + bidh_residual;
                if constexpr(Split) {
                    // remember to set num_splits = 1 in work tile
                    uint32_t bidh_packed = reinterpret_cast<uint32_t&>(bidh) + (reinterpret_cast<uint32_t&>(num_splits) << 24);
                    bidh = reinterpret_cast<int&>(bidh_packed);
                }
            } else {
                // NOTE: leave traverse heads first version for reference
                // block = params.head_divmod.divmod(bidh, mh_block);
                // if constexpr (Split) {
                //     int split_idx = block / num_m_blocks;
                //     block = block - split_idx * num_m_blocks;
                //     uint32_t bidh_packed = reinterpret_cast<uint32_t&>(bidh) + (reinterpret_cast<uint32_t&>(split_idx) << 16) + (reinterpret_cast<uint32_t&>(num_splits) << 24);
                //     bidh = reinterpret_cast<int&>(bidh_packed);
                // }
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
        } else {
            bidh = mh_block / num_m_blocks;
            block = mh_block - bidh * num_m_blocks;
            if constexpr (Split) {
                int bidh_actual = bidh / num_splits;
                int split_idx = bidh - bidh_actual * num_splits;
                // TODO: idk why this gives wrong answer nondeterministically
                // int bidh_actual, split_idx;
                // split_idx = params.head_divmod.divmod(bidh_actual, bidh);
                // Use the top 8 bits to store num_splits and the next 8 bits to store split_idx
                // reinterpret_cast to uint32_t to make sure we're not doing sign extension when we shift
                uint32_t bidh_packed = reinterpret_cast<uint32_t&>(bidh_actual) + (reinterpret_cast<uint32_t&>(split_idx) << 16) + (reinterpret_cast<uint32_t&>(num_splits) << 24);
                // if (threadIdx.x == 0) {
                //     printf("blockIdx.x = %d, group_start_tiled = %d, bidb = %d, batch_idx_in_group = %d, mh_block = %d, num_m_blocks = %d, bidh = %d, bidh_actual = %d, split_idx = %d, num_splits = %d, bidh_packed = %d\n", blockIdx.x, group_start_tile, bidb, batch_idx_in_group, mh_block, num_m_blocks, bidh, bidh_actual, split_idx, num_splits, bidh_packed);
                // }
                bidh = reinterpret_cast<int&>(bidh_packed);
            }
            // if (blockIdx.x <= 9 && threadIdx.x == 0) {
            //     printf("Before returning, blockIdx.x = %d, threadIdx.x = %d, group_start_tile = %d, batch_idx_in_group = %d, bidb = %d, num_m_blocks = %d, next_tile_idx = %d, group_end_tile = %d, m_blocks_in_group = %d, mh_block = %d, bidh = %d, block = %d\n", blockIdx.x, threadIdx.x, group_start_tile, batch_idx_in_group, bidb, num_m_blocks, next_tile_idx, group_end_tile, m_blocks_in_group, mh_block, bidh, block);
            // }
        }
        return {group_start_tile, block, bidh, bidb};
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
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            return work_info;
        } else {
            return get_next_work<false>(params, {0, 0, 0, 0});
        }
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {
        // Don't arrive at the TileCountSmemEmpty barrier here, because get_initial_work will do that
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
            // thread 0 has the next tile_idx, just need to broadcast to the rest of warp 0
            int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0 /*lane*/);
            WorkTileInfo work_info = {__shfl_sync(0xffffffff, current_work.tile_idx, 1 /*lane*/), current_work.block, current_work.bidh, current_work.bidb};
            work_info = tile_idx_to_work_tile(params, new_tile_idx, work_info);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
                *work_info_smem = make_int4(work_info.tile_idx, work_info.block, work_info.bidh, work_info.bidb);
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            return work_info;
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            int4 work_info = *work_info_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            return WorkTileInfo{work_info.x, work_info.y, work_info.z, work_info.w};
        }
    }

};

///////////////////////////////////////////////////////////////////////////////

} // flash

''',
'tile_size.h': r'''#ifndef PAL_SCHED
#define PAL_SCHED 1
#endif
#ifndef PAL_TREE
#define PAL_TREE 0
#endif
#ifndef PAL_STAGES
#define PAL_STAGES 2
#endif
#ifndef PAL_LAZY
#define PAL_LAZY 0
#endif
#ifndef PAL_TAU
#define PAL_TAU 0.75
#endif
#ifndef PAL_BLOCKN
#define PAL_BLOCKN 160
#endif
#ifndef PAL_BLOCKM
#define PAL_BLOCKM 192
#endif
#ifndef PAL_NOMAX
#define PAL_NOMAX 0
#endif
#ifndef PAL_PTPF
#define PAL_PTPF 0
#endif
#ifndef PAL_POLY
#define PAL_POLY 0
#endif


/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <tuple>

// Return {kBlockM, kBlockN, MmaPV_is_RS, IntraWGOverlap}
constexpr std::tuple<int, int, bool, bool> tile_size_fwd_sm90(
        int headdim, int headdim_v, bool is_causal, bool is_local, int element_size=2,
        bool v_colmajor=false, bool paged_kv_non_TMA=false, bool softcap=false, bool use_one_mma_wg=false) {
    if (element_size == 2) {
        if (headdim <= 64) {
            // return {same_hdim ? 192 : 64, same_hdim ? 128 : 64, same_hdim, same_hdim};
            // With this workaround in Cutlass 3.8, tile size 192 x 128 got slower for non-causal, idk why
            // https://github.com/NVIDIA/cutlass/blob/833f6990e031b48b4cd2fcf55e0849c51ef6bac2/include/cute/container/tuple.hpp#L131
            if (headdim_v == 512) {
                return {64, 64, false, false};
            } else if (headdim_v == 256) {
                return {128, 96, true, false};
            } else {
                if (use_one_mma_wg) {
                    return {64, 192, true, true};
                } else {
                    // Switch to tile size 192 x 192 for now
                    bool const use_blockN_128 = is_causal || (!is_local && paged_kv_non_TMA);
                    return {192, use_blockN_128 ? 128 : 192, use_blockN_128, true};
                }
            }
            // Good for long seqlen (>= 4k) but suffers from tile quantization at short seqlen
            // return {192, is_causal || is_local ? 192 : 176, true, false};
        } else if (headdim <= 96) {
            return {192, is_local || paged_kv_non_TMA ? 128 : 144, false, true};
        } else if (headdim <= 128) {
            if (use_one_mma_wg) {
                return {64, is_causal || is_local || paged_kv_non_TMA ? 128 : 176, true, true};
            } else {
                bool const use_blockN_128 = is_causal || is_local || paged_kv_non_TMA;
                return {128, use_blockN_128 ? 128 : 176, true, true};
            }
            // {128, 192, true, false} and {192, 128, false, true} are quite good too
            // 128 x 192 hits the limit of smem if MmaPV_is_RS, 128 x 144 hits the limit if !MmaPV_is_RS
        } else if (headdim <= 192) {
            return {128, paged_kv_non_TMA || is_local ? 96 : (headdim_v <= 128 ? 128 : 112), true, true};  // 128 x 112 hits the limit of smem
        } else {
            return {128, is_local ? 64 : 80, true, true};  // 128 x 80 hits the limit of smem
        }
    } else {
        if (headdim <= 64) {
            if (use_one_mma_wg) {
                return {64, 128, true, true};
            } else {
                return {PAL_BLOCKM, PAL_BLOCKN, true, true};
            }
        } else if (headdim <= 96) {
            return {192, 128, true, true};
        } else if (headdim <= 128) {
            if (use_one_mma_wg) {
                return {64, 96, true, true};
            } else {
                return {128, paged_kv_non_TMA ? 160 : (v_colmajor || (softcap && is_local) ? 192 : 224), true, true};
            }
        } else if (headdim <= 192) {
            return {128, (paged_kv_non_TMA || softcap) && is_local ? 128 : 160, true, true};
        } else {
            return {128, is_local ? 64 : 128, true, !paged_kv_non_TMA};  // PagedKV uses more registers so we disabled IntraWGOverlap
        }
    }
}

// Return {kBlockM, kBlockN, kNWarps, kStages, Q_in_regs}
constexpr std::tuple<int, int, int, int, bool> tile_size_fwd_sm8x(
        bool sm86_or_89, int headdim, int headdim_v, bool is_causal, bool is_local, int element_size=2,
        bool paged_kv=false, bool varlen_and_split=false,
        bool softcap=false, bool append_kv=false) {
    if (element_size == 2) {
        if (headdim <= 64) {
            return {128, varlen_and_split ? 80 : (is_local ? 96 : 112), 4, 1, false};
        } else if (headdim <= 96) {
            return {128, varlen_and_split || is_local ? 48 : 64, 4, 1, false};
        } else if (headdim <= 128) {
            bool const use_8_warps = sm86_or_89 | varlen_and_split;
            return {128, use_8_warps ? (varlen_and_split ? (is_local ? 96 : 112) : (is_local ? 96 : 128)) : (is_local ? 48 : 64), use_8_warps ? 8 : 4, 1, use_8_warps};
        } else if (headdim <= 192) {
            bool const kBlockN_64 = append_kv || is_local || varlen_and_split || paged_kv;
            return {128, kBlockN_64 ? 64 : 96, 8, sm86_or_89 ? 1 : 2, !kBlockN_64};
        } else {
            return {128, sm86_or_89 ? (append_kv ? 32 : (varlen_and_split || is_local ? 48 : 64)) : (append_kv ? 48 : (varlen_and_split || is_local ? 64 : 96)), 8, 1, sm86_or_89 && !append_kv};
        }
    } else {
        // Placeholder for now
        return {128, 64, 8, 2, false};
    }
}


''',
'utils.h': r'''

/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
#endif

#include <cute/tensor.hpp>

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include "cuda_check.h"

namespace flash {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

// A wrapper for the kernel that is used to guard against compilation on
// architectures that will never use the kernel. The purpose of this is to
// reduce the size of the compiled binary.
// Adapted from https://github.com/vllm-project/vllm/blob/4d29e91be84d27ca313d657eee92c067439a4c23/csrc/quantization/cutlass_w8a8/scaled_mm_c2x.cuh#L55
template <typename Kernel>
struct enable_sm90_or_later : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        Kernel::operator()(std::forward<Args>(args)...);
#endif
    }
};

template <typename Kernel>
struct enable_sm80_to_sm89 : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ <= 890)
        Kernel::operator()(std::forward<Args>(args)...);
#endif
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct MaxOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x > y ? x : y; }
};

template <>
struct MaxOp<float> {
// This is slightly faster
__device__ __forceinline__ float operator()(float const &x, float const &y) { return max(x, y); }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct SumOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x + y; }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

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

////////////////////////////////////////////////////////////////////////////////////////////////////

template<>
struct Allreduce<2> {
template<typename T, typename Operator>
static __device__ __forceinline__ T run(T x, Operator &op) {
    x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
    return x;
}
};

////////////////////////////////////////////////////////////////////////////////////////////////////

CUTLASS_HOST_DEVICE
int div_floor(cutlass::FastDivmod const& divmod, int dividend) {
    // Take care of the negative case: https://stackoverflow.com/questions/39304681/division-with-negative-dividend-but-rounded-towards-negative-infinity
    // Maybe the compiler will turn the -1 - * into bit negation operation, I haven't checked.
    return dividend >= 0 ? divmod.divide(dividend) : -1 - divmod.divide(-1 - dividend);
}

CUTLASS_HOST_DEVICE
int round_down(cutlass::FastDivmod const& divmod, int dividend) {
    return div_floor(divmod, dividend) * divmod.divisor;
}

CUTLASS_HOST_DEVICE
int round_up(cutlass::FastDivmod const& divmod, int dividend) {
    return div_floor(divmod, dividend - 1) * divmod.divisor + divmod.divisor;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// For SM80, convert acc_layout from (MMA=4, MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, MMA_N))
// For SM90, convert acc_layout from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
template<bool Transposed=false, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_rowcol(Layout0 acc_layout) {
    if constexpr (decltype(rank<0>(acc_layout))::value == 3) {  // SM90
        static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
        static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
        static_assert(decltype(rank(acc_layout))::value == 3);
        auto l = acc_layout;
        if constexpr (!Transposed) {
            return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)));
        } else {
             return make_layout(make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
        }

    } else {  // SM80
        static_assert(decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        auto l = logical_divide(acc_layout, Shape<_2>{});  // ((2, 2), MMA_M, MMA_N)
        if constexpr (!Transposed) {
            return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
        } else {
            return make_layout(make_layout(get<0, 0>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
        }
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// For SM80, convert acc_layout from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
// if using m16n8k16, or to (4, MMA_M, MMA_N) if using m16n8k8.
// For SM90, FP16/BF16, convert acc_layout from ((2, 2, N / 8), MMA_M, MMA_N) to ((2, 2, 2), MMA_M, (N / 16, MMA_N))
// For SM90, FP8, convert acc_layout from ((2, 2, N / 8), MMA_M, MMA_N) to ((4, 2, 2), MMA_M, (N / 32, MMA_N))
template<typename MMA_Traits, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_Aregs(Layout0 acc_layout) {
    using X = Underscore;
    if constexpr (decltype(rank<0>(acc_layout))::value == 3) {  // SM90
        static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
        static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
        static_assert(decltype(rank(acc_layout))::value == 3);
        static_assert(decltype(rank(get<0>(acc_layout)))::value == 3);
        if constexpr (sizeof(typename MMA_Traits::ValTypeA) == 2) {
            auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});  // ((2, N / 16))
            return make_layout(make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)), get<1>(acc_layout), coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
        } else {
            static_assert(sizeof(typename MMA_Traits::ValTypeA) == 1);
            static_assert(decltype(stride<0, 0>(acc_layout))::value == 1);
            static_assert(decltype(stride<0, 1>(acc_layout))::value == 2);
            auto l = logical_divide(get<0, 2>(acc_layout), Tile<Layout<Shape<_2, _2>>>{});  // (((2, 2), N / 32))
            // This combines the first two modes (<0, 0> and <0, 1>) into one mode.
            // Will require register shuffling later to be correct.
            return make_layout(make_layout(Layout<_4>{}, get<0, 0, 0>(l), get<0, 0, 1>(l)),
                               get<1>(acc_layout),
                               coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));  // ((4, 2, 2), MMA_M, N / 32 * MMA_N)
            // This combination is right but doesn't work with register shuffling.
            // return make_layout(make_layout(coalesce(make_layout(get<0, 0>(acc_layout), get<0, 0, 0>(l))), get<0, 1>(acc_layout), get<0, 0, 1>(l)),
            //                    get<1>(acc_layout),
            //                    coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
        }
    } else {  // SM80
        static_assert(decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        constexpr int mma_shape_K = get<2>(typename MMA_Traits::Shape_MNK{});
        static_assert(mma_shape_K == 8 || mma_shape_K == 16);
        if constexpr (mma_shape_K == 8) {
            return acc_layout;
        } else {
            auto l = logical_divide(acc_layout, Shape<X, X, _2>{});  // (4, MMA_M, (2, MMA_N / 2)))
            return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
        }
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename To_type, typename Engine, typename Layout>
CUTLASS_DEVICE auto convert_type_unsafe(Tensor<Engine, Layout> const &tensor) {
    using From_type = typename Engine::value_type;
    static constexpr int numel = decltype(size(tensor))::value;
    cutlass::NumericArrayConverter<To_type, From_type, numel> convert_op;
    // HACK: this requires tensor to be "contiguous"
    auto frag = convert_op(*reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()));
    return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
    // Unsafe because we're returning a tensor with memory allocated on the stack. If the compiler does not
    // inline this function, then the memory might not be valid.
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine, typename Layout, typename EngineOut>
CUTLASS_DEVICE void convert_type_out(Tensor<Engine, Layout> const &tensor, Tensor<EngineOut, Layout> &out) {
    // Somehow if we allocate out inside this function and return it, e2e is slower and the output can be wrong.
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

////////////////////////////////////////////////////////////////////////////////////////////////////

// Blocks until all but N previous cp.async.commit_group operations have committed.
// This differs from cute::cp_async_wait in that when N = 0 we don't call cp.async.wait_all
// (which is equivalent to commit_group then wait_group 0).
// Instead we just call cp.async.wait_group 0, which is slightly faster.
// https://github.com/NVIDIA/cutlass/blob/master/include/cute/arch/copy_sm80.hpp#L113
template <int N>
CUTE_HOST_DEVICE
void cp_async_wait() {
#if defined(CUTE_ARCH_CP_ASYNC_SM80_ENABLED)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename TS, typename TD>
CUTE_HOST_DEVICE
void cp_async_ca_zfill(TD* smem_ptr, TS const* gmem_ptr, bool pred) {
    SM80_CP_ASYNC_CACHEALWAYS_ZFILL<TS, TD>::copy(*gmem_ptr, *smem_ptr, pred);
}

////////////////////////////////////////////////////////////////////////////////////////////////////


template <bool A, class Mma, class Tensor0>
CUTLASS_DEVICE
auto mma_partition_fragment_AB(Mma const& mma, Tensor0 const& tensor0) {
    if constexpr (A) {
        return mma.partition_fragment_A(tensor0);
    } else {
        return mma.partition_fragment_B(tensor0);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool zero_init=false, int wg_wait=0, bool SwapAB=false, int M_slice=-1,
        typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
CUTLASS_DEVICE void gemm(TiledMma& tiled_mma, Tensor0 const& tCrA, Tensor1 const& tCrB, Tensor2& tCrC) {
    if constexpr (M_slice >= 0) {
        static constexpr int MMA_M = decltype(size<1>(tCrC))::value;
        static_assert(M_slice < MMA_M);
        // After logical_divide, C has shape ((2,2,V), (MMA_M, 1), MMA_N)
        Tensor tCrC_slice = cute::logical_divide(tCrC, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
        if constexpr (!SwapAB) {
            Tensor tCrA_slice = cute::logical_divide(tCrA, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
            gemm<zero_init, wg_wait, SwapAB, /*M_slice=*/-1>(tiled_mma, tCrA_slice, tCrB, tCrC_slice);
        } else {
            Tensor tCrB_slice = cute::logical_divide(tCrB, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
            gemm<zero_init, wg_wait, SwapAB, /*M_slice=*/-1>(tiled_mma, tCrA, tCrB_slice, tCrC_slice);
        }
    } else {
        constexpr bool Is_RS = !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;
        // Need to cast away const on tCrA since warpgroup_fence_operand doesn't take const
        if constexpr (Is_RS) {
            if constexpr (!SwapAB) {
                warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA));
            } else {
                warpgroup_fence_operand(const_cast<Tensor1 &>(tCrB));
            }
        }
        warpgroup_fence_operand(tCrC);
        warpgroup_arrive();
        if constexpr (zero_init) {
            tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
        }
        static constexpr int kNumKIters = CUTE_STATIC_V(size<2>(tCrA));
        static constexpr int kMaxKIters = 16;
        // Unroll the K mode manually to set scale D to 1
        CUTLASS_PRAGMA_UNROLL
        for (int k_block = 0; k_block < std::min(kNumKIters, kMaxKIters); ++k_block) {
            if constexpr (!SwapAB) {
                cute::gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
            } else {
                cute::gemm(tiled_mma, tCrB(_,_,k_block), tCrA(_,_,k_block), tCrC);
            }
            tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        }
        // In the case of large kNumKIters, the compiler chooses to store the smem addresses
        // in registers, causing spills. This loop forces the compiler to recompute the addresses.
        if constexpr (kNumKIters > kMaxKIters) {
            // This will always be zero, just a way to force the compiler to recompute the smem
            // addresses. This results in USEL instructions. There's probably a better way to do this.
            int const k_offset = cutlass::canonical_warp_group_idx() < 128 ? 0 : 1;
            CUTLASS_PRAGMA_UNROLL
            for (int k_block = kMaxKIters; k_block < kNumKIters; ++k_block) {
                if constexpr (!SwapAB) {
                    cute::gemm(tiled_mma, tCrA(_,_,k_block + k_offset), tCrB(_,_,k_block + k_offset), tCrC);
                } else {
                    cute::gemm(tiled_mma, tCrB(_,_,k_block + k_offset), tCrA(_,_,k_block + k_offset), tCrC);
                }
                tiled_mma.accumulate_ = GMMA::ScaleOut::One;
            }
        }
        warpgroup_commit_batch();
        if constexpr (wg_wait >= 0) { warpgroup_wait<wg_wait>(); }
        warpgroup_fence_operand(tCrC);
        if constexpr (Is_RS) {
            if constexpr (!SwapAB) {
                warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA));
            } else {
                warpgroup_fence_operand(const_cast<Tensor1 &>(tCrB));
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<bool A_in_regs=false, bool B_in_regs=false, bool SwapAB=false,
         typename Tensor0, typename Tensor1,
         typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB, typename Hook>
CUTLASS_DEVICE void gemm_sm80(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                              Tensor4 const& tCsB, TiledMma tiled_mma,
                              TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                              ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, Hook fn) {
    if constexpr (SwapAB) {
        gemm_sm80<B_in_regs, A_in_regs>(acc, tCrB, tCrA, tCsB, tCsA, tiled_mma, smem_tiled_copy_B, smem_tiled_copy_A, smem_thr_copy_B, smem_thr_copy_A, fn);
    } else {
        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
        if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }
        if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{})); }
        #pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if (i < size<2>(tCrA) - 1) {
                if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
                if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1)); }
            }
            if constexpr (!std::is_same_v<Hook, std::nullptr_t>) {
                if (i == 0) { fn(); }
            }
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
         typename TiledMma, typename TiledCopy, typename ThrCopy>
CUTLASS_DEVICE void gemm_rs_sm80(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsB,
                                 TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
                                 ThrCopy smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool zero_init=false, typename Atom, typename TA, typename TB, typename TC>
CUTLASS_DEVICE void gemm_sm100(Atom& atom, TA const& tA, TB const& tB, TC&& tC) {
    static constexpr int rA = decltype(rank(tA))::value;
    static constexpr int rB = decltype(rank(tB))::value;
    static constexpr int rC = decltype(rank(tC))::value;
    static_assert(rA == 3 && rB == 3 && rC == 3);

    if constexpr (zero_init) { atom.accumulate_ = decltype(atom.accumulate_)::Zero; }
    CUTLASS_PRAGMA_UNROLL
    for (int k_block = 0; k_block < size<2>(tA); k_block++) {
        cute::gemm(atom, tA(_,_,k_block), tB(_,_,k_block), tC);
        atom.accumulate_ = decltype(atom.accumulate_)::One;
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <class a_type, class b_type, class c_type,
          int M, int N, UMMA::Major a_major, UMMA::Major b_major,
          UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg, class... TAs, class... TMs>
CUTE_HOST_DEVICE constexpr
auto
to_tiled_mma_sm100_ts(
    TiledMMA<MMA_Atom<
      MMA_Traits<SM100_MMA_F8F6F4_SS, a_type, b_type, c_type,
                    cute::C<M>, cute::C<N>,
                    cute::integral_constant<UMMA::Major, a_major>,
                    cute::integral_constant<UMMA::Major, b_major>,
                    cute::integral_constant<UMMA::ScaleIn, a_neg>,
                    cute::integral_constant<UMMA::ScaleIn, b_neg>>,
      TAs...>, TMs...>) {

  return TiledMMA<MMA_Atom<
    MMA_Traits<SM100_MMA_F8F6F4_TS<a_type, b_type, c_type,
                                M, N,
                                a_major, b_major,
                                a_neg, b_neg, UMMA::Saturate::False>>,
    TAs...>, TMs...>{};
}

template <class a_type, class b_type, class c_type,
          int M, int N, UMMA::Major a_major, UMMA::Major b_major,
          UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg, class... TAs, class... TMs>
CUTE_HOST_DEVICE constexpr
auto
to_tiled_mma_sm100_ts(
    TiledMMA<MMA_Atom<
      SM100_MMA_F16BF16_SS<a_type, b_type, c_type,
                    M, N,
                    a_major,
                    b_major,
                    a_neg,
                    b_neg>,
      TAs...>, TMs...>) {
  return TiledMMA<MMA_Atom<
    SM100_MMA_F16BF16_TS<a_type, b_type, c_type,
                                M, N,
                                a_major, b_major,
                                a_neg, b_neg, UMMA::Saturate::False>,
    TAs...>, TMs...>{};
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=false, bool Clear_OOB_K=true,
          class CopyAtom, class TV, class Tiler, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
CUTLASS_DEVICE void copy(TiledCopy<CopyAtom, TV, Tiler> const &tiled_copy, Tensor<Engine0, Layout0> const &S,
                         Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
                         Tensor<Engine3, Layout3> const &predicate_K, const int max_MN=0) {
    // Decay TiledCopy to CopyAtom
    auto copy_atom = static_cast<CopyAtom const&>(tiled_copy);
    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));                     // MMA
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));                     // MMA_K
    // There's no case where !Clear_OOB_K && Clear_OOB_MN
    static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
    auto has_with_bool = cute::is_valid([](auto t)->void_t<decltype(declval<typename decltype(t)::Traits>().with(true))>{}, copy_atom);
    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        bool predicate_mn = Is_even_MN || get<0>(identity_MN(_0{}, m, _0{})) < max_MN;
        if constexpr (Is_even_MN || !Clear_OOB_MN) {
            if (Is_even_MN || predicate_mn) {
                #pragma unroll
                for (int k = 0; k < size<2>(S); ++k) {
                    if constexpr (Is_even_K || !Clear_OOB_K) {
                        if (Is_even_K || predicate_K(k)) { cute::copy(copy_atom, S(_, m, k), D(_, m, k)); }
                    } else {  // Clear_OOB_K == true && Is_even_K == false
                        // If copy traits can be transformed with a predicate value, do it, otherwise branch here
                        if constexpr (has_with_bool) {
                            cute::copy(copy_atom.with(predicate_K(k)), S(_, m, k), D(_, m, k));
                        } else {
                            if (predicate_K(k)) {
                                cute::copy(copy_atom, S(_, m, k), D(_, m, k));
                            } else {
                                cute::clear(D(_, m, k));
                            }
                        }
                    }
                }
            }
        } else {  // Clear_OOB_MN == true && Is_even_MN == false, also implies Clear_OOB_K == true
            if constexpr (!has_with_bool) {
                if (predicate_mn) {
                    #pragma unroll
                    for (int k = 0; k < size<2>(S); ++k) {
                        if (Is_even_K || predicate_K(k)) {
                            cute::copy(copy_atom, S(_, m, k), D(_, m, k));
                        } else if (Clear_OOB_K) {
                            cute::clear(D(_, m, k));
                        }
                    }
                } else {
                    cute::clear(D(_, m, _));
                }
            } else {  // combine the mn predicate with the k predicate
                #pragma unroll
                for (int k = 0; k < size<2>(S); ++k) {
                    cute::copy(copy_atom.with(predicate_mn && (Is_even_K || predicate_K(k))), S(_, m, k), D(_, m, k));
                }
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Byte permute and shuffle to match register layout of
// (FP8 downcasted) accumulator of GEMM-I to FP8 operand A of GEMM-II.
template <typename Fragment>
CUTLASS_DEVICE void permute_Aregs_fp8(Fragment &frag) {
    // frag has shape ((4, 2, 2), MMA_M, MMA_N), each element is 8 bits
    static_assert(decltype(size<0, 0>(frag))::value == 4);
    static_assert(decltype(size<0, 1>(frag))::value == 2);
    static_assert(decltype(stride<0, 0>(frag))::value == 1);
    static_assert(decltype(stride<0, 1>(frag))::value == 4);
    static_assert(sizeof(typename Fragment::value_type) == 1);

    int quad_idx = threadIdx.x % 4;
    bool lane_03 = quad_idx == 0 || quad_idx == 3;
    int selector_upper = lane_03 ? 0x5410 : 0x1054;
    int selector_lower = lane_03 ? 0x7632 : 0x3276;

    static constexpr int upper_map[4] = {0, 3, 1, 2};
    // static constexpr int lower_map[4] = {1, 2, 0, 3};

    Tensor frag_64b = recast<uint2>(frag);  // ((1, 1, 2), MMA_M, MMA_N)
    #pragma unroll
    for (int i = 0; i < size(frag_64b); ++i) {
        uint32_t upper = frag_64b[i].x;
        uint32_t lower = frag_64b[i].y;
        uint32_t upper0 = lane_03 ? upper : lower;
        uint32_t lower0 = lane_03 ? lower : upper;
        upper0 = __shfl_sync(uint32_t(-1), upper0, upper_map[quad_idx], 4);
        // lower0 = __shfl_sync(uint32_t(-1), lower0, lower_map[quad_idx], 4);
        lower0 = __shfl_sync(uint32_t(-1), lower0, upper_map[quad_idx] ^ 1, 4);
        frag_64b[i].x = __byte_perm(upper0, lower0, selector_upper);
        frag_64b[i].y = __byte_perm(upper0, lower0, selector_lower);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Fragment>
CUTLASS_DEVICE void permute_Cregs_fp8(Fragment &frag) {
    // frag has shape ((2, 2, N / 8), MMA_M, MMA_N), each element is 32 bits
    static_assert(decltype(size<0, 0>(frag))::value == 2);
    static_assert(decltype(size<0, 1>(frag))::value == 2);
    static_assert(decltype(size<0, 2>(frag))::value % 2 == 0);
    static_assert(decltype(stride<0, 0>(frag))::value == 1);
    static_assert(sizeof(typename Fragment::value_type) == 4);
    Tensor frag_64b = group_modes<1, 3>(recast<uint2>(frag));  // ((1, 2, N / 8), (MMA_M, MMA_N))
    #pragma unroll
    for (int mi = 0; mi < size<1>(frag_64b); ++mi) {
        #pragma unroll
        for (int i = 0; i < size<0, 2>(frag_64b) / 2; ++i) {
            cutlass::swap(frag_64b(make_coord(_0{}, _1{}, 2 * i), mi), frag_64b(make_coord(_0{}, _0{}, 2 * i + 1), mi));
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8(Fragment &out) {
    // out has shape ((2, 2, N / 8), MMA_M, MMA_N), each element is 32 bits
    static_assert(decltype(size<0, 0>(out))::value == 2);
    static_assert(decltype(size<0, 1>(out))::value == 2);
    static_assert(decltype(size<0, 2>(out))::value % 2 == 0);
    static_assert(decltype(stride<0, 0>(out))::value == 1);
    static_assert(sizeof(typename Fragment::value_type) == 4);
    Tensor frag = group_modes<1, 3>(out);  // ((2, 2, N / 8), (MMA_M, MMA_N))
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

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8_Vcolmajor(Fragment &frag) {
    // frag has shape ((2, 2, N / 8), MMA_M, MMA_N), each element is 16 bits
    static_assert(decltype(size<0, 0>(frag))::value == 2);
    static_assert(decltype(size<0, 1>(frag))::value == 2);
    static_assert(decltype(stride<0, 0>(frag))::value == 1);
    static_assert(sizeof(typename Fragment::value_type) == 2 || sizeof(typename Fragment::value_type) == 4);

    int quad_idx = threadIdx.x % 4;
    bool lane_03 = quad_idx == 0 || quad_idx == 3;

    static constexpr int upper_map[4] = {0, 2, 3, 1};
    // static constexpr int lower_map[4] = {2, 0, 1, 3};

    // if (blockIdx.x == 0 && threadIdx.x == 128) { print_tensor(frag); }
    using type2 = std::conditional_t<sizeof(typename Fragment::value_type) == 2, uint32_t, uint64_t>;
    Tensor frag_2 = group_modes<1, 3>(recast<type2>(frag));  // ((1, 2, N / 8), (MMA_M, MMA_N))
    // if (blockIdx.x == 0 && threadIdx.x == 128) { print(frag); printf("\n"); print(frag_2); }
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
                upper0 = __shfl_sync(uint32_t(-1), upper0, upper_map[quad_idx], 4);
                // lower0 = __shfl_sync(uint32_t(-1), lower0, lower_map[quad_idx], 4);
                lower0 = __shfl_sync(uint32_t(-1), lower0, upper_map[quad_idx] ^ 2, 4);
                frag_2(make_coord(_0{}, j, 2 * i), mi) = lane_03 ? upper0 : lower0;
                frag_2(make_coord(_0{}, j, 2 * i + 1), mi) = lane_03 ? lower0 : upper0;
            }
        }
    }
    // if (blockIdx.x == 0 && threadIdx.x == 128) { print_tensor(frag); }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine, typename Layout>
CUTLASS_DEVICE void apply_softcap(Tensor<Engine, Layout> &tensor, float const softcap){
    #pragma unroll
    for (int i = 0; i < size(tensor); ++i) {
        tensor(i) = cutlass::fast_tanh(tensor(i) * softcap);
    }
}

template <typename Engine, typename Layout>
CUTLASS_DEVICE auto calculate_dtanh(Tensor<Engine, Layout> &tensor){
    Tensor out = make_fragment_like<float>(tensor);
    #pragma unroll
    for (int i = 0; i < size(tensor); ++i) {
        out(i) = 1.f - (tensor(i) * tensor(i));
    }
    return out;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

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

////////////////////////////////////////////////////////////////////////////////////////////////////

template<class T>
CUTE_DEVICE T warp_uniform(T a) {
    return __shfl_sync(0xffffffff, a, 0);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

CUTLASS_DEVICE
int canonical_warp_group_idx_nosync() {
    return threadIdx.x / cutlass::NumThreadsPerWarpGroup;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace flash


''',
}

_FA3_LICENSE = r'''
BSD 3-Clause License

Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

'''

@tr.jit
def _finalize_partial(Y, Reverse, Weights, Partial, Out, BLOCK:tl.constexpr):
    t=tl.program_id(0);h=tl.arange(0,BLOCK);n=tl.arange(0,32)
    acc=tl.full((BLOCK,),0,tl.float32)
    for slot in range(8):
        row=tl.load(Reverse+t*8+slot)
        if row>=0:
            ss=tl.sum(tl.load(Partial+row*32+n),0)
            inv=tl.rsqrt(ss/4096+1.e-8)
            y=tl.load(Y+row*4096+h).to(tl.float32)
            w=tl.load(Weights+t*8+slot)
            acc+=w*inv*y
    tl.store(Out+t*4096+h,acc.to(tl.bfloat16))

@gu.jit
def _r21_split_consumer(Global,Counts,Tiles,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,
                C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr,ROWBASE:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    CW:gl.constexpr=4
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[CW],[0]))
    ends=gl.load(Tiles+es+1)
    total=gl.load(Tiles+32)*(4096//BN)
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[CW,1],instr_shape=[16,NN,16])
    EP:gl.constexpr=gl.BlockedLayout([1,4],[4,8],[CW//2,2],[1,0])
    ST:gl.constexpr=4
    it=0
    for tile in range(gl.program_id(0),total,SMS):
        mt=tile//(4096//BN);nt=tile%(4096//BN)
        e=gl.sum((mt>=ends).to(gl.int32),0)
        estart=gl.load(Tiles+e)
        cs=gl.arange(0,CB,layout=gl.BlockedLayout([1],[32],[CW],[0]))
        count=gl.load(Tiles+33+e)
        acc=gl.full((128,NN),0,gl.float32,ACC)
        for ki in range(4096//BK):
            stage=it%ST;phase=(it//ST)%2
            gbar.wait(Ready.index(stage),phase)
            gbar.wait(AReady.index(stage),phase)
            row_or_mma_handle=gmma(AS.index(stage).slice(ROWBASE,128),BS.index(stage).permute((1,0)),acc,is_async=True)
            acc=gmma_wait(2,deps=[row_or_mma_handle])
            if ki>=2:
                gbar.arrive(Empty.index((it-2)%ST))
            it+=1
        acc=gmma_wait(0,deps=[acc])
        for tail in gl.static_range(2):
            gbar.arrive(Empty.index((it-2+tail)%ST))
        acc=acc*(gl.load(Global+e)*2251799813685248.0)
        if FIRST:
            z=acc.to(gl.bfloat16).to(gl.float32).reshape((128,2,BN)).permute((0,2,1))
            gate,up=gl.split(z)
            out=(gl.fdiv(gate,1.0+gl.exp2(-gate*1.4426950408889634))*up).to(gl.bfloat16)
        else:
            out=acc.to(gl.bfloat16)
        OL:gl.constexpr=out.type.layout
        r=gl.arange(0,128,layout=gl.SliceLayout(1,OL))
        n=gl.arange(0,BN,layout=gl.SliceLayout(0,OL))
        r=r+ROWBASE
        rows=(mt-estart)*BM+r
        if not FIRST:
            gain=gl.load(Norm+nt*BN+n).to(gl.float32)
            out=(out.to(gl.float32)*gain[None,:]).to(gl.bfloat16)
            f=out.to(gl.float32)
            ss=gl.sum(f*f,1)
            gl.store(Partial+(mt*BM+r)*(4096//BN)+nt,ss,rows<count)
        SB:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[4,1],[1,0])
        outc=gl.convert_layout(out,SB)
        rc=gl.arange(0,128,layout=gl.SliceLayout(1,SB))+ROWBASE
        nc=gl.arange(0,BN,layout=gl.SliceLayout(0,SB))
        gl.store(Y+(mt*BM+rc[:,None])*4096+(nt*BN+nc[None,:]),outc,((mt-estart)*BM+rc)[:,None]<count)

@gu.jit
def _r21_split_gws(ADesc,CDesc,SDesc,Global,Counts,Tiles,Y,Norm,Partial,
                 C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                 BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    gl.static_assert((BM==64 or BM==128 or BM==256) and BN==(64 if FIRST or BM<=128 else 128) and BK==64)
    ST:gl.constexpr=4
    NN:gl.constexpr=2*BN if FIRST else BN
    AS=gl.allocate_shared_memory(gl.bfloat16,[ST,BM,BK],gl.NVMMASharedLayout(128,16))
    BS=gl.allocate_shared_memory(gl.bfloat16,[ST,NN,BK],gl.NVMMASharedLayout(128,16))
    RC=gl.allocate_shared_memory(gl.int32,[NN,BK//4],gl.NVMMASharedLayout(64,32))
    RS=gl.allocate_shared_memory(gl.uint8,[2*BK//64,NN*4],gl.NVMMASharedLayout(0,8))
    Ready=gbar.allocate_mbarrier(batch=ST)
    Empty=gbar.allocate_mbarrier(batch=ST)
    RawReady=gbar.allocate_mbarrier()
    AReady=gbar.allocate_mbarrier(batch=ST)
    gbar.init(RawReady,count=1)
    for s in gl.static_range(ST):
        gbar.init(Ready.index(s),count=1)
        gbar.init(Empty.index(s),count=2)
        gbar.arrive(Empty.index(s),count=2)
        gbar.init(AReady.index(s),count=1)
    gl.barrier()
    gl.warp_specialize([
      (_r21_split_consumer,(Global,Counts,Tiles,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,C,CB,FIRST,BM,BN,BK,SMS,0)),
      (_r21_split_consumer,(Global,Counts,Tiles,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,C,CB,FIRST,BM,BN,BK,SMS,128)),
      (_pair_gproducer,(ADesc,CDesc,SDesc,Tiles,AS,BS,RC,RS,Ready,Empty,RawReady,AReady,FIRST,BM,BN,BK,SMS)),
    ],[4,4],[168,160])
    for s in gl.static_range(ST):
        gbar.invalidate(Ready.index(s));gbar.invalidate(Empty.index(s))
        gbar.invalidate(AReady.index(s))
    gbar.invalidate(RawReady)

# Native short decode port: our kernels_codex/moe_wide/v20_wide_finalilp.py dequant8 / compute_item_wg.
_R23_CUDA='// CP273: short W128 expert tiles, exact NVFP4 decoder from moe_wide v20.\n// K32 register-A ping-pong; native WGMMA permits N=16,32,...,128 token tails.\n#include <ATen/ATen.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\nusing T=at::Tensor;using u64=unsigned long long;\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned a){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(a):"memory");}\n__device__ __forceinline__ void expect(unsigned a,int n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void waitbar(unsigned a,int phase){unsigned x;do{asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;selp.u32 %0,1,0,p;}":"=r"(x):"r"(a),"r"(phase):"memory");}while(!x);}\n__device__ __forceinline__ void copy2(unsigned dst,const CUtensorMap* map,int k,int row,unsigned bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar):"memory");}\n__device__ __forceinline__ void bulk(unsigned dst,const void* src,int bytes,unsigned bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}\n__device__ __forceinline__ u64 desc(unsigned a){return u64((a&0x3ffff)>>4)|(u64(1)<<16)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void decode(unsigned w,unsigned sf,unsigned* a){\n asm volatile("{.reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;"\n "prmt.b32 s,%5,0,0x4140;mad.lo.u32 s,s,16,0x60006000;"\n "prmt.b32 sl,s,s,0x1010;prmt.b32 sh,s,s,0x3232;"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,4;and.b32 a1,a1,0x81c081c0;"\n "shl.b32 a2,%4,6;and.b32 a2,a2,0x81c081c0;shr.u32 t0,%4,6;shl.b32 t1,%4,2;"\n "and.b32 t0,t0,0x01000100;lop3.b32 a3,t1,0x80c080c0,t0,0xea;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(w),"r"(sf));\n}\ntemplate<int N>__device__ __forceinline__ void mma(float*,const unsigned*,u64);\ntemplate<>__device__ __forceinline__ void mma<16>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%12,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<32>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%20,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<48>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%24,%25,%26,%27},%28,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<64>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%36,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<80>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%40,%41,%42,%43},%44,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<96>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%48,%49,%50,%51},%52,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<112>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%56,%57,%58,%59},%60,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<128>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%68,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]),"+f"(acc[56]),"+f"(acc[57]),"+f"(acc[58]),"+f"(acc[59]),"+f"(acc[60]),"+f"(acc[61]),"+f"(acc[62]),"+f"(acc[63]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\nstruct Maps{CUtensorMap m[8];};\nconstexpr int AB=128*64*2,STEP=AB+4096+512,SHARED=4*STEP;\ntemplate<int R>__device__ __forceinline__ void prefetch(unsigned char*sm,u64*bar,const CUtensorMap*ad,\n const int*code,const unsigned short*scale,int ki,int mt,int slab){\n int st=ki&3;if(threadIdx.x==0){expect(sa(bar+st),R*128+4608);copy2(sa(sm+st*STEP),ad,ki*64,mt*128,sa(bar+st));\n bulk(sa(sm+st*STEP+AB),code+(size_t(slab)*64+ki)*1024,4096,sa(bar+st));\n bulk(sa(sm+st*STEP+AB+4096),scale+(size_t(slab)*64+ki)*256,512,sa(bar+st));}\n}\ntemplate<int R,bool FIRST>__device__ __forceinline__ void tile(unsigned char*sm,u64*bar,const CUtensorMap*ad,\n const int*code,const unsigned short*scale,const float*global,__nv_bfloat16*out,int mt,int nt,int e,int valid){\n constexpr int FRAG=R/2;int tid=threadIdx.x,lane=tid&31,warp=tid>>5;\n constexpr int NT=FIRST?64:32;int slab=e*NT+nt;\n float acc[2][FRAG];unsigned bank[2][2][2][4];\n #pragma unroll\n for(int m=0;m<2;m++){\n  #pragma unroll\n  for(int j=0;j<FRAG;j++)acc[m][j]=0.f;\n }\n #pragma unroll\n for(int pre=0;pre<3;pre++)prefetch<R>(sm,bar,ad,code,scale,pre,mt,slab);\n for(int ki=0;ki<64;ki++){\n  int st=ki&3;waitbar(sa(bar+st),(ki>>2)&1);\n  const unsigned*rc=reinterpret_cast<const unsigned*>(sm+st*STEP+AB);\n  const unsigned short*rs=reinterpret_cast<const unsigned short*>(sm+st*STEP+AB+4096);\n  uint4 raw[2];uint2 sf[2];\n  #pragma unroll\n  for(int m=0;m<2;m++){\n   raw[m]=*reinterpret_cast<const uint4*>(rc+m*512+tid*4);\n   sf[m]=*reinterpret_cast<const uint2*>(rs+m*128+(tid&~3));\n  }\n  #pragma unroll\n  for(int half=0;half<2;half++){\n   #pragma unroll\n   for(int m=0;m<2;m++){\n    #pragma unroll\n    for(int k=0;k<2;k++){\n     unsigned w=half?(k?raw[m].w:raw[m].z):(k?raw[m].y:raw[m].x);\n     unsigned s=half?sf[m].y:sf[m].x;s=(s>>(16*k))&65535;\n     decode(w,s,bank[half][m][k]);\n     #pragma unroll\n     for(int j=0;j<4;j++)asm volatile("" :"+r"(bank[half][m][k][j]));\n    }\n   }\n   asm volatile("wgmma.fence.sync.aligned;":::"memory");\n   #pragma unroll\n   for(int k=0;k<2;k++){\n    #pragma unroll\n    for(int m=0;m<2;m++)mma<R>(acc[m],bank[half][m][k],desc(sa(sm+st*STEP+(half*2+k)*32)));\n   }\n  }\n  asm volatile("wgmma.commit_group.sync.aligned;":::"memory");\n  if(ki+3<64)prefetch<R>(sm,bar,ad,code,scale,ki+3,mt,slab);\n  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n }\n asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n float gs=global[e]*2251799813685248.f;\n #pragma unroll\n for(int m=0;m<2;m++){\n  #pragma unroll\n  for(int j=0;j<FRAG;j++)asm volatile("" :"+f"(acc[m][j]));\n  #pragma unroll\n  for(int j=0;j<FRAG;j+=4){\n   int row=8*(j/4)+2*(lane%4),wrow=m*64+warp*16+lane/4;\n   #pragma unroll\n   for(int p=0;p<2;p++)if(row+p<valid){\n    if constexpr(FIRST){\n     float g=__bfloat162float(__float2bfloat16_rn(acc[m][j+p]*gs));\n     float u=__bfloat162float(__float2bfloat16_rn(acc[m][j+2+p]*gs));\n     float ex,in=-g*1.4426950408889634f;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(ex):"f"(in));\n     float z=(g/(1.f+ex))*u;\n     out[size_t(mt*128+row+p)*4096+nt*64+(wrow/16)*8+wrow%8]=__float2bfloat16_rn(z);\n    }else{\n     out[size_t(mt*128+row+p)*4096+nt*128+wrow]=__float2bfloat16_rn(acc[m][j+p]*gs);\n     out[size_t(mt*128+row+p)*4096+nt*128+wrow+8]=__float2bfloat16_rn(acc[m][j+2+p]*gs);\n    }\n   }\n  }\n }\n}\ntemplate<bool FIRST>__global__ __launch_bounds__(128,2) void short_native(\n const __grid_constant__ Maps maps,const int*code,const unsigned short*scale,const float*global,\n const int*tiles,__nv_bfloat16*out,bool fine){\n int nt=blockIdx.x%(FIRST?64:32),mt=blockIdx.x/(FIRST?64:32);if(mt>=tiles[32])return;\n int lane=threadIdx.x&31;int end=tiles[lane+1];int e=__popc(__ballot_sync(0xffffffff,mt>=end));\n int valid=min(128,tiles[33+e]-(mt-tiles[e])*128);\n extern __shared__ __align__(1024) unsigned char sm[];__shared__ u64 bar[4];\n if(threadIdx.x<4)init(sa(bar+threadIdx.x));asm volatile("fence.mbarrier_init.release.cluster;":::"memory");__syncthreads();\n int rows=fine?((valid+15)/16)*16:(valid<=16?16:valid<=32?32:valid<=64?64:128);\n #define C(R) case R:tile<R,FIRST>(sm,bar,&maps.m[R/16-1],code,scale,global,out,mt,nt,e,valid);break;\n switch(rows){C(16)C(32)C(48)C(64)C(80)C(96)C(112)C(128)}\n #undef C\n}\nMaps maps_for(T x){Maps maps;for(int i=0;i<8;i++){\n uint64_t dims[2]={4096,uint64_t(x.size(0))},strides[1]={8192};uint32_t box[2]={64,uint32_t((i+1)*16)},es[2]={1,1};\n auto e=cuTensorMapEncodeTiled(&maps.m[i],CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(e==CUDA_SUCCESS,"map ",int(e));}return maps;}\nvoid run(T x,T code,T scale,T global,T tiles,T out,bool first,bool fine,int grid){\n auto maps=maps_for(x);auto f=first?short_native<true>:short_native<false>;\n static bool once=[](){C10_CUDA_CHECK(cudaFuncSetAttribute(short_native<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,SHARED));C10_CUDA_CHECK(cudaFuncSetAttribute(short_native<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,SHARED));return true;}();(void)once;\n f<<<grid,128,SHARED,at::cuda::getCurrentCUDAStream()>>>(maps,code.data_ptr<int>(),reinterpret_cast<const unsigned short*>(scale.data_ptr()),global.data_ptr<float>(),tiles.data_ptr<int>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),fine);C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n// A job is claimed only by a resident CTA. All gate jobs are claimed before\n// any down job, so every unsatisfied dependency belongs to an executing CTA.\n// There is no dependency on a nonresident block, even at one CTA per SM.\n__global__ __launch_bounds__(128,2) void fused_native(\n const __grid_constant__ Maps gate_maps,const __grid_constant__ Maps down_maps,\n const int*c1,const unsigned short*s1,const float*g1,\n const int*c2,const unsigned short*s2,const float*g2,\n const int*tiles,__nv_bfloat16*mid,__nv_bfloat16*out,int*queue,bool fine){\n extern __shared__ __align__(1024) unsigned char sm[];\n __shared__ u64 bar[4];__shared__ int work;\n int total=tiles[32],tid=threadIdx.x,lane=tid&31;\n while(true){\n  if(tid==0)work=atomicAdd(queue,1);\n  __syncthreads();int job=work;if(job>=total*96)return;\n  bool first=job<total*64;int phasejob=first?job:job-total*64;\n  int nt=phasejob%(first?64:32),mt=phasejob/(first?64:32);\n  int end=tiles[lane+1];int e=__popc(__ballot_sync(0xffffffff,mt>=end));\n  int valid=min(128,tiles[33+e]-(mt-tiles[e])*128);\n  if(!first){\n   if(tid==0){unsigned arrived;\n    do{asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(arrived):"l"(queue+1+mt):"memory");}\n    while(arrived!=64);\n   }\n   __syncthreads();asm volatile("fence.proxy.async.global;":::"memory");\n  }\n  if(tid<4)init(sa(bar+tid));\n  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");__syncthreads();\n  int rows=fine?((valid+15)/16)*16:(valid<=16?16:valid<=32?32:valid<=64?64:128);\n  if(first){\n   #define C(R) case R:tile<R,true>(sm,bar,&gate_maps.m[R/16-1],c1,s1,g1,mid,mt,nt,e,valid);break;\n   switch(rows){C(16)C(32)C(48)C(64)C(80)C(96)C(112)C(128)}\n   #undef C\n   // Publish every thread\'s BF16 intermediate stores before the tile counter.\n   __threadfence();asm volatile("fence.proxy.async.global;":::"memory");__syncthreads();\n   if(tid==0){unsigned old;asm volatile("atom.add.release.gpu.global.u32 %0,[%1],1;":"=r"(old):"l"(queue+1+mt):"memory");}\n  }else{\n   #define C(R) case R:tile<R,false>(sm,bar,&down_maps.m[R/16-1],c2,s2,g2,out,mt,nt,e,valid);break;\n   switch(rows){C(16)C(32)C(48)C(64)C(80)C(96)C(112)C(128)}\n   #undef C\n  }\n  __syncthreads();\n  if(tid<4)asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(sa(bar+tid)):"memory");\n  __syncthreads();\n }\n}\nvoid run_fused(T x,T c1,T s1,T g1,T c2,T s2,T g2,T tiles,T mid,T out,T queue,bool fine,int grid){\n auto a=maps_for(x),b=maps_for(mid);\n static bool once=[](){C10_CUDA_CHECK(cudaFuncSetAttribute(fused_native,cudaFuncAttributeMaxDynamicSharedMemorySize,SHARED));return true;}();(void)once;\n fused_native<<<grid,128,SHARED,at::cuda::getCurrentCUDAStream()>>>(a,b,\n  c1.data_ptr<int>(),reinterpret_cast<const unsigned short*>(s1.data_ptr()),g1.data_ptr<float>(),\n  c2.data_ptr<int>(),reinterpret_cast<const unsigned short*>(s2.data_ptr()),g2.data_ptr<float>(),\n  tiles.data_ptr<int>(),reinterpret_cast<__nv_bfloat16*>(mid.data_ptr()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),queue.data_ptr<int>(),fine);\n C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n// A job is claimed only by a resident CTA. All gate jobs are claimed before\n// any down job, so every unsatisfied dependency belongs to an executing CTA.\n// There is no dependency on a nonresident block, even at one CTA per SM.\n__global__ __launch_bounds__(128,2) void cold_fused_native(\n const __grid_constant__ Maps gate_maps,const __grid_constant__ Maps down_maps,\n const int*c1,const unsigned short*s1,const float*g1,\n const int*c2,const unsigned short*s2,const float*g2,\n const int*tiles,__nv_bfloat16*mid,__nv_bfloat16*out,int*queue,const int4*jobs,const int*meta,bool fine){\n extern __shared__ __align__(1024) unsigned char sm[];\n __shared__ u64 bar[4];__shared__ int work;\n int hot=meta[2],total=meta[3]-hot,tid=threadIdx.x,lane=tid&31;\n while(true){\n  if(tid==0)work=atomicAdd(queue,1);\n  __syncthreads();int job=work;if(job>=total*96)return;\n  bool first=job<total*64;int phasejob=first?job:job-total*64;\n  int nt=phasejob%(first?64:32);int4 j=jobs[hot+phasejob/(first?64:32)];\n  int mt=j.x,e=j.y;\n  int valid=min(128,tiles[33+e]-(mt-tiles[e])*128);\n  if(!first){\n   if(tid==0){unsigned arrived;\n    do{asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(arrived):"l"(queue+1+mt):"memory");}\n    while(arrived!=64);\n   }\n   __syncthreads();asm volatile("fence.proxy.async.global;":::"memory");\n  }\n  if(tid<4)init(sa(bar+tid));\n  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");__syncthreads();\n  int rows=fine?((valid+15)/16)*16:(valid<=16?16:valid<=32?32:valid<=64?64:128);\n  if(first){\n   #define C(R) case R:tile<R,true>(sm,bar,&gate_maps.m[R/16-1],c1,s1,g1,mid,mt,nt,e,valid);break;\n   switch(rows){C(16)C(32)C(48)C(64)C(80)C(96)C(112)C(128)}\n   #undef C\n   // Publish every thread\'s BF16 intermediate stores before the tile counter.\n   __threadfence();asm volatile("fence.proxy.async.global;":::"memory");__syncthreads();\n   if(tid==0){unsigned old;asm volatile("atom.add.release.gpu.global.u32 %0,[%1],1;":"=r"(old):"l"(queue+1+mt):"memory");}\n  }else{\n   #define C(R) case R:tile<R,false>(sm,bar,&down_maps.m[R/16-1],c2,s2,g2,out,mt,nt,e,valid);break;\n   switch(rows){C(16)C(32)C(48)C(64)C(80)C(96)C(112)C(128)}\n   #undef C\n  }\n  __syncthreads();\n  if(tid<4)asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(sa(bar+tid)):"memory");\n  __syncthreads();\n }\n}\nvoid run_fused_tail(T x,T c1,T s1,T g1,T c2,T s2,T g2,T tiles,T mid,T out,T queue,T jobs,T meta,bool fine,int grid){\n auto a=maps_for(x),b=maps_for(mid);\n static bool once=[](){C10_CUDA_CHECK(cudaFuncSetAttribute(cold_fused_native,cudaFuncAttributeMaxDynamicSharedMemorySize,SHARED));return true;}();(void)once;\n cold_fused_native<<<grid,128,SHARED,at::cuda::getCurrentCUDAStream()>>>(a,b,\n  c1.data_ptr<int>(),reinterpret_cast<const unsigned short*>(s1.data_ptr()),g1.data_ptr<float>(),\n  c2.data_ptr<int>(),reinterpret_cast<const unsigned short*>(s2.data_ptr()),g2.data_ptr<float>(),\n  tiles.data_ptr<int>(),reinterpret_cast<__nv_bfloat16*>(mid.data_ptr()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),queue.data_ptr<int>(),reinterpret_cast<const int4*>(jobs.data_ptr<int>()),meta.data_ptr<int>(),fine);\n C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nnamespace pa_h1 {\n// CP273: short W128 expert tiles, exact NVFP4 decoder from moe_wide v20.\n// K32 register-A ping-pong; native WGMMA permits N=16,32,...,128 token tails.\nusing T=at::Tensor;using u64=unsigned long long;\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned a){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(a):"memory");}\n__device__ __forceinline__ void expect(unsigned a,int n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void waitbar(unsigned a,int phase){unsigned x;do{asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;selp.u32 %0,1,0,p;}":"=r"(x):"r"(a),"r"(phase):"memory");}while(!x);}\n__device__ __forceinline__ void copy2(unsigned dst,const CUtensorMap* map,int k,int row,unsigned bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar):"memory");}\n__device__ __forceinline__ void bulk(unsigned dst,const void* src,int bytes,unsigned bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}\n__device__ __forceinline__ u64 desc(unsigned a){return u64((a&0x3ffff)>>4)|(u64(1)<<16)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void decode(unsigned w,unsigned sf,unsigned* a){\n asm volatile("{.reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;"\n "prmt.b32 s,%5,0,0x4140;mad.lo.u32 s,s,16,0x60006000;"\n "prmt.b32 sl,s,s,0x1010;prmt.b32 sh,s,s,0x3232;"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,4;and.b32 a1,a1,0x81c081c0;"\n "shl.b32 a2,%4,6;and.b32 a2,a2,0x81c081c0;shr.u32 t0,%4,6;shl.b32 t1,%4,2;"\n "and.b32 t0,t0,0x01000100;lop3.b32 a3,t1,0x80c080c0,t0,0xea;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(w),"r"(sf));\n}\ntemplate<int N>__device__ __forceinline__ void mma(float*,const unsigned*,u64);\ntemplate<>__device__ __forceinline__ void mma<16>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%12,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<32>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%20,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<48>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%24,%25,%26,%27},%28,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<64>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%36,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<80>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%40,%41,%42,%43},%44,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<96>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%48,%49,%50,%51},%52,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<112>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%56,%57,%58,%59},%60,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\ntemplate<>__device__ __forceinline__ void mma<128>(float*acc,const unsigned*a,u64 b){asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%68,1,1,1,0;" : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]),"+f"(acc[56]),"+f"(acc[57]),"+f"(acc[58]),"+f"(acc[59]),"+f"(acc[60]),"+f"(acc[61]),"+f"(acc[62]),"+f"(acc[63]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");}\n\n// PA26 H1. The header, exact decoder, and RS mma helpers come from v349.\nstruct Maps { CUtensorMap m[8]; };\nstruct Job { int mt, e, nt, valid, rows, id; };\nstruct Sync { u64 full[12], empty[12], job_full[2], job_empty[2]; Job jobs[2]; };\nconstexpr int RING_BYTES=159744, SHARED=RING_BYTES+32768;\n__device__ __forceinline__ void init_count(unsigned a,int n) {\n asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(a),"r"(n):"memory");\n}\n__device__ __forceinline__ void arrive(unsigned a) {\n asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(a):"memory");\n}\n__device__ __forceinline__ void arrive_if(unsigned a,int active) {\n asm volatile("{.reg .pred p;setp.ne.u32 p,%1,0;@p mbarrier.arrive.shared::cta.b64 _,[%0];}"::"r"(a),"r"(active):"memory");\n}\n__device__ __forceinline__ void wait_uniform(unsigned a,unsigned phase) {\n asm volatile("{.reg .pred p;Lwait: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra.uni Lwait;}"::"r"(a),"r"(phase):"memory");\n}\n__device__ __forceinline__ uint4 lds128(unsigned a) {\n uint4 v;asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;\n}\n// PA38: inherited native scales are [WG,m64,quad,K16pair] uint16.\n__device__ __forceinline__ uint2 lds64(unsigned a) {\n uint2 v;asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.y):"r"(a));return v;\n}\n__device__ __forceinline__ int stages(int r) { return r>=112?6:r==96?7:r>=64?8:r==48?10:12; }\ntemplate<int WG>__device__ __forceinline__ void wgbar() {\n if constexpr(WG==0)asm volatile("bar.sync 1,128;":::"memory");\n else asm volatile("bar.sync 2,128;":::"memory");\n}\n__device__ __forceinline__ void consumer_bar(int wg) {\n if(wg==0)wgbar<0>();else wgbar<1>();\n}\n__device__ __forceinline__ u64 timer() { u64 t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t));return t; }\n\ntemplate<bool FIRST>__device__ __forceinline__ void produce(\n unsigned char*sm,Sync*sync,const Maps*maps,const unsigned char*code,const unsigned char*scale,const int4*list,int*meta) {\n constexpr int NT=FIRST?32:16;\n int*counter=meta+(FIRST?0:1);int total=meta[2]*NT;\n int job=atomicAdd(counter,1),next=atomicAdd(counter,1),seq=0,previous_rows=0;\n unsigned used=0,phase=0;\n while(true) {\n  int js=seq&1;\n  if(seq>=2)waitbar(sa(sync->job_empty+js),((seq>>1)-1)&1);\n  if(job>=total) {\n   sync->jobs[js].id=-1;arrive(sa(sync->job_full+js));break;\n  }\n  int4 t=list[job/NT];int nt=job%NT;\n  // Changing ring geometry requires the preceding epilogue/consumer to drain.\n  // Equal-N jobs stream straight across the boundary; barriers are never reset.\n  if(seq && previous_rows!=t.z)waitbar(sa(sync->job_empty+((seq-1)&1)),((seq-1)>>1)&1);\n  sync->jobs[js]={t.x,t.y,nt,t.w,t.z,job};arrive(sa(sync->job_full+js));\n  const int nstage=stages(t.z),bytes=t.z*128+9216;\n  const unsigned char*w=code+(size_t(t.y*NT+nt)*64)*8192;\n  const unsigned char*s=scale+(size_t(t.y*NT+nt)*64)*1024;\n  int st=0;\n  #pragma unroll 1\n  for(int k=0;k<64;k++) {\n   unsigned bit=1u<<st;\n   if(used&bit) { waitbar(sa(sync->empty+st),(phase>>st)&1);phase^=bit; }\n   used|=bit;\n   unsigned b=sa(sync->full+st),a=sa(sm+st*bytes);\n   expect(b,bytes);pa_h1::copy2(a,&maps->m[t.z/16-1],k*64,t.x*128,b);\n   bulk(a+t.z*128,w+size_t(k)*8192,8192,b);\n   bulk(a+t.z*128+8192,s+size_t(k)*1024,1024,b);\n   if(++st==nstage)st=0;\n  }\n  previous_rows=t.z;job=next;next=atomicAdd(counter,1);seq++;\n }\n}\n\ntemplate<int R>__device__ __forceinline__ void mma_group(float*,float*,const unsigned(&)[2][4][4],u64);\ntemplate<>__device__ __forceinline__ void mma_group<16>(float*a,float*b,const unsigned(&w)[2][4][4],u64 d) {asm volatile(\n"{\\n"\n".reg .b64 d0,d1,d2,d3;\\n"\n"mov.b64 d0,%48;\\n"\n"add.u64 d1,d0,2;\\n"\n"add.u64 d2,d0,4;\\n"\n"add.u64 d3,d0,6;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15},{%32,%33,%34,%35},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15},{%36,%37,%38,%39},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%24,%25,%26,%27},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15},{%40,%41,%42,%43},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%28,%29,%30,%31},d3,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15},{%44,%45,%46,%47},d3,1,1,1,0;\\n"\n"wgmma.commit_group.sync.aligned;\\n"\n"wgmma.wait_group.sync.aligned 1;\\n"\n"}\\n"\n:"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3]),"+f"(b[4]),"+f"(b[5]),"+f"(b[6]),"+f"(b[7])\n:"r"(w[0][0][0]),"r"(w[0][0][1]),"r"(w[0][0][2]),"r"(w[0][0][3]),"r"(w[0][1][0]),"r"(w[0][1][1]),"r"(w[0][1][2]),"r"(w[0][1][3]),"r"(w[0][2][0]),"r"(w[0][2][1]),"r"(w[0][2][2]),"r"(w[0][2][3]),"r"(w[0][3][0]),"r"(w[0][3][1]),"r"(w[0][3][2]),"r"(w[0][3][3]),"r"(w[1][0][0]),"r"(w[1][0][1]),"r"(w[1][0][2]),"r"(w[1][0][3]),"r"(w[1][1][0]),"r"(w[1][1][1]),"r"(w[1][1][2]),"r"(w[1][1][3]),"r"(w[1][2][0]),"r"(w[1][2][1]),"r"(w[1][2][2]),"r"(w[1][2][3]),"r"(w[1][3][0]),"r"(w[1][3][1]),"r"(w[1][3][2]),"r"(w[1][3][3]),"l"(d):"memory");}\n\ntemplate<>__device__ __forceinline__ void mma_group<32>(float*a,float*b,const unsigned(&w)[2][4][4],u64 d) {asm volatile(\n"{\\n"\n".reg .b64 d0,d1,d2,d3;\\n"\n"mov.b64 d0,%64;\\n"\n"add.u64 d1,d0,2;\\n"\n"add.u64 d2,d0,4;\\n"\n"add.u64 d3,d0,6;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%32,%33,%34,%35},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%48,%49,%50,%51},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%36,%37,%38,%39},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%52,%53,%54,%55},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%40,%41,%42,%43},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%56,%57,%58,%59},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%44,%45,%46,%47},d3,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%60,%61,%62,%63},d3,1,1,1,0;\\n"\n"wgmma.commit_group.sync.aligned;\\n"\n"wgmma.wait_group.sync.aligned 1;\\n"\n"}\\n"\n:"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3]),"+f"(b[4]),"+f"(b[5]),"+f"(b[6]),"+f"(b[7]),"+f"(b[8]),"+f"(b[9]),"+f"(b[10]),"+f"(b[11]),"+f"(b[12]),"+f"(b[13]),"+f"(b[14]),"+f"(b[15])\n:"r"(w[0][0][0]),"r"(w[0][0][1]),"r"(w[0][0][2]),"r"(w[0][0][3]),"r"(w[0][1][0]),"r"(w[0][1][1]),"r"(w[0][1][2]),"r"(w[0][1][3]),"r"(w[0][2][0]),"r"(w[0][2][1]),"r"(w[0][2][2]),"r"(w[0][2][3]),"r"(w[0][3][0]),"r"(w[0][3][1]),"r"(w[0][3][2]),"r"(w[0][3][3]),"r"(w[1][0][0]),"r"(w[1][0][1]),"r"(w[1][0][2]),"r"(w[1][0][3]),"r"(w[1][1][0]),"r"(w[1][1][1]),"r"(w[1][1][2]),"r"(w[1][1][3]),"r"(w[1][2][0]),"r"(w[1][2][1]),"r"(w[1][2][2]),"r"(w[1][2][3]),"r"(w[1][3][0]),"r"(w[1][3][1]),"r"(w[1][3][2]),"r"(w[1][3][3]),"l"(d):"memory");}\n\ntemplate<>__device__ __forceinline__ void mma_group<48>(float*a,float*b,const unsigned(&w)[2][4][4],u64 d) {asm volatile(\n"{\\n"\n".reg .b64 d0,d1,d2,d3;\\n"\n"mov.b64 d0,%80;\\n"\n"add.u64 d1,d0,2;\\n"\n"add.u64 d2,d0,4;\\n"\n"add.u64 d3,d0,6;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%48,%49,%50,%51},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%64,%65,%66,%67},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%52,%53,%54,%55},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%68,%69,%70,%71},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%56,%57,%58,%59},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%72,%73,%74,%75},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%60,%61,%62,%63},d3,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%76,%77,%78,%79},d3,1,1,1,0;\\n"\n"wgmma.commit_group.sync.aligned;\\n"\n"wgmma.wait_group.sync.aligned 1;\\n"\n"}\\n"\n:"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3]),"+f"(b[4]),"+f"(b[5]),"+f"(b[6]),"+f"(b[7]),"+f"(b[8]),"+f"(b[9]),"+f"(b[10]),"+f"(b[11]),"+f"(b[12]),"+f"(b[13]),"+f"(b[14]),"+f"(b[15]),"+f"(b[16]),"+f"(b[17]),"+f"(b[18]),"+f"(b[19]),"+f"(b[20]),"+f"(b[21]),"+f"(b[22]),"+f"(b[23])\n:"r"(w[0][0][0]),"r"(w[0][0][1]),"r"(w[0][0][2]),"r"(w[0][0][3]),"r"(w[0][1][0]),"r"(w[0][1][1]),"r"(w[0][1][2]),"r"(w[0][1][3]),"r"(w[0][2][0]),"r"(w[0][2][1]),"r"(w[0][2][2]),"r"(w[0][2][3]),"r"(w[0][3][0]),"r"(w[0][3][1]),"r"(w[0][3][2]),"r"(w[0][3][3]),"r"(w[1][0][0]),"r"(w[1][0][1]),"r"(w[1][0][2]),"r"(w[1][0][3]),"r"(w[1][1][0]),"r"(w[1][1][1]),"r"(w[1][1][2]),"r"(w[1][1][3]),"r"(w[1][2][0]),"r"(w[1][2][1]),"r"(w[1][2][2]),"r"(w[1][2][3]),"r"(w[1][3][0]),"r"(w[1][3][1]),"r"(w[1][3][2]),"r"(w[1][3][3]),"l"(d):"memory");}\n\ntemplate<>__device__ __forceinline__ void mma_group<64>(float*a,float*b,const unsigned(&w)[2][4][4],u64 d) {asm volatile(\n"{\\n"\n".reg .b64 d0,d1,d2,d3;\\n"\n"mov.b64 d0,%96;\\n"\n"add.u64 d1,d0,2;\\n"\n"add.u64 d2,d0,4;\\n"\n"add.u64 d3,d0,6;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%64,%65,%66,%67},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%80,%81,%82,%83},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%68,%69,%70,%71},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%84,%85,%86,%87},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%72,%73,%74,%75},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%88,%89,%90,%91},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%76,%77,%78,%79},d3,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%92,%93,%94,%95},d3,1,1,1,0;\\n"\n"wgmma.commit_group.sync.aligned;\\n"\n"wgmma.wait_group.sync.aligned 1;\\n"\n"}\\n"\n:"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3]),"+f"(b[4]),"+f"(b[5]),"+f"(b[6]),"+f"(b[7]),"+f"(b[8]),"+f"(b[9]),"+f"(b[10]),"+f"(b[11]),"+f"(b[12]),"+f"(b[13]),"+f"(b[14]),"+f"(b[15]),"+f"(b[16]),"+f"(b[17]),"+f"(b[18]),"+f"(b[19]),"+f"(b[20]),"+f"(b[21]),"+f"(b[22]),"+f"(b[23]),"+f"(b[24]),"+f"(b[25]),"+f"(b[26]),"+f"(b[27]),"+f"(b[28]),"+f"(b[29]),"+f"(b[30]),"+f"(b[31])\n:"r"(w[0][0][0]),"r"(w[0][0][1]),"r"(w[0][0][2]),"r"(w[0][0][3]),"r"(w[0][1][0]),"r"(w[0][1][1]),"r"(w[0][1][2]),"r"(w[0][1][3]),"r"(w[0][2][0]),"r"(w[0][2][1]),"r"(w[0][2][2]),"r"(w[0][2][3]),"r"(w[0][3][0]),"r"(w[0][3][1]),"r"(w[0][3][2]),"r"(w[0][3][3]),"r"(w[1][0][0]),"r"(w[1][0][1]),"r"(w[1][0][2]),"r"(w[1][0][3]),"r"(w[1][1][0]),"r"(w[1][1][1]),"r"(w[1][1][2]),"r"(w[1][1][3]),"r"(w[1][2][0]),"r"(w[1][2][1]),"r"(w[1][2][2]),"r"(w[1][2][3]),"r"(w[1][3][0]),"r"(w[1][3][1]),"r"(w[1][3][2]),"r"(w[1][3][3]),"l"(d):"memory");}\n\ntemplate<>__device__ __forceinline__ void mma_group<80>(float*a,float*b,const unsigned(&w)[2][4][4],u64 d) {asm volatile(\n"{\\n"\n".reg .b64 d0,d1,d2,d3;\\n"\n"mov.b64 d0,%112;\\n"\n"add.u64 d1,d0,2;\\n"\n"add.u64 d2,d0,4;\\n"\n"add.u64 d3,d0,6;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%80,%81,%82,%83},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79},{%96,%97,%98,%99},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%84,%85,%86,%87},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79},{%100,%101,%102,%103},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%88,%89,%90,%91},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79},{%104,%105,%106,%107},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%92,%93,%94,%95},d3,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79},{%108,%109,%110,%111},d3,1,1,1,0;\\n"\n"wgmma.commit_group.sync.aligned;\\n"\n"wgmma.wait_group.sync.aligned 1;\\n"\n"}\\n"\n:"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3]),"+f"(b[4]),"+f"(b[5]),"+f"(b[6]),"+f"(b[7]),"+f"(b[8]),"+f"(b[9]),"+f"(b[10]),"+f"(b[11]),"+f"(b[12]),"+f"(b[13]),"+f"(b[14]),"+f"(b[15]),"+f"(b[16]),"+f"(b[17]),"+f"(b[18]),"+f"(b[19]),"+f"(b[20]),"+f"(b[21]),"+f"(b[22]),"+f"(b[23]),"+f"(b[24]),"+f"(b[25]),"+f"(b[26]),"+f"(b[27]),"+f"(b[28]),"+f"(b[29]),"+f"(b[30]),"+f"(b[31]),"+f"(b[32]),"+f"(b[33]),"+f"(b[34]),"+f"(b[35]),"+f"(b[36]),"+f"(b[37]),"+f"(b[38]),"+f"(b[39])\n:"r"(w[0][0][0]),"r"(w[0][0][1]),"r"(w[0][0][2]),"r"(w[0][0][3]),"r"(w[0][1][0]),"r"(w[0][1][1]),"r"(w[0][1][2]),"r"(w[0][1][3]),"r"(w[0][2][0]),"r"(w[0][2][1]),"r"(w[0][2][2]),"r"(w[0][2][3]),"r"(w[0][3][0]),"r"(w[0][3][1]),"r"(w[0][3][2]),"r"(w[0][3][3]),"r"(w[1][0][0]),"r"(w[1][0][1]),"r"(w[1][0][2]),"r"(w[1][0][3]),"r"(w[1][1][0]),"r"(w[1][1][1]),"r"(w[1][1][2]),"r"(w[1][1][3]),"r"(w[1][2][0]),"r"(w[1][2][1]),"r"(w[1][2][2]),"r"(w[1][2][3]),"r"(w[1][3][0]),"r"(w[1][3][1]),"r"(w[1][3][2]),"r"(w[1][3][3]),"l"(d):"memory");}\n\ntemplate<>__device__ __forceinline__ void mma_group<96>(float*a,float*b,const unsigned(&w)[2][4][4],u64 d) {asm volatile(\n"{\\n"\n".reg .b64 d0,d1,d2,d3;\\n"\n"mov.b64 d0,%128;\\n"\n"add.u64 d1,d0,2;\\n"\n"add.u64 d2,d0,4;\\n"\n"add.u64 d3,d0,6;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%96,%97,%98,%99},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95},{%112,%113,%114,%115},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%100,%101,%102,%103},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95},{%116,%117,%118,%119},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%104,%105,%106,%107},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95},{%120,%121,%122,%123},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%108,%109,%110,%111},d3,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95},{%124,%125,%126,%127},d3,1,1,1,0;\\n"\n"wgmma.commit_group.sync.aligned;\\n"\n"wgmma.wait_group.sync.aligned 1;\\n"\n"}\\n"\n:"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3]),"+f"(b[4]),"+f"(b[5]),"+f"(b[6]),"+f"(b[7]),"+f"(b[8]),"+f"(b[9]),"+f"(b[10]),"+f"(b[11]),"+f"(b[12]),"+f"(b[13]),"+f"(b[14]),"+f"(b[15]),"+f"(b[16]),"+f"(b[17]),"+f"(b[18]),"+f"(b[19]),"+f"(b[20]),"+f"(b[21]),"+f"(b[22]),"+f"(b[23]),"+f"(b[24]),"+f"(b[25]),"+f"(b[26]),"+f"(b[27]),"+f"(b[28]),"+f"(b[29]),"+f"(b[30]),"+f"(b[31]),"+f"(b[32]),"+f"(b[33]),"+f"(b[34]),"+f"(b[35]),"+f"(b[36]),"+f"(b[37]),"+f"(b[38]),"+f"(b[39]),"+f"(b[40]),"+f"(b[41]),"+f"(b[42]),"+f"(b[43]),"+f"(b[44]),"+f"(b[45]),"+f"(b[46]),"+f"(b[47])\n:"r"(w[0][0][0]),"r"(w[0][0][1]),"r"(w[0][0][2]),"r"(w[0][0][3]),"r"(w[0][1][0]),"r"(w[0][1][1]),"r"(w[0][1][2]),"r"(w[0][1][3]),"r"(w[0][2][0]),"r"(w[0][2][1]),"r"(w[0][2][2]),"r"(w[0][2][3]),"r"(w[0][3][0]),"r"(w[0][3][1]),"r"(w[0][3][2]),"r"(w[0][3][3]),"r"(w[1][0][0]),"r"(w[1][0][1]),"r"(w[1][0][2]),"r"(w[1][0][3]),"r"(w[1][1][0]),"r"(w[1][1][1]),"r"(w[1][1][2]),"r"(w[1][1][3]),"r"(w[1][2][0]),"r"(w[1][2][1]),"r"(w[1][2][2]),"r"(w[1][2][3]),"r"(w[1][3][0]),"r"(w[1][3][1]),"r"(w[1][3][2]),"r"(w[1][3][3]),"l"(d):"memory");}\n\ntemplate<>__device__ __forceinline__ void mma_group<112>(float*a,float*b,const unsigned(&w)[2][4][4],u64 d) {asm volatile(\n"{\\n"\n".reg .b64 d0,d1,d2,d3;\\n"\n"mov.b64 d0,%144;\\n"\n"add.u64 d1,d0,2;\\n"\n"add.u64 d2,d0,4;\\n"\n"add.u64 d3,d0,6;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%112,%113,%114,%115},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111},{%128,%129,%130,%131},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%116,%117,%118,%119},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111},{%132,%133,%134,%135},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%120,%121,%122,%123},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111},{%136,%137,%138,%139},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%124,%125,%126,%127},d3,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111},{%140,%141,%142,%143},d3,1,1,1,0;\\n"\n"wgmma.commit_group.sync.aligned;\\n"\n"wgmma.wait_group.sync.aligned 1;\\n"\n"}\\n"\n:"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3]),"+f"(b[4]),"+f"(b[5]),"+f"(b[6]),"+f"(b[7]),"+f"(b[8]),"+f"(b[9]),"+f"(b[10]),"+f"(b[11]),"+f"(b[12]),"+f"(b[13]),"+f"(b[14]),"+f"(b[15]),"+f"(b[16]),"+f"(b[17]),"+f"(b[18]),"+f"(b[19]),"+f"(b[20]),"+f"(b[21]),"+f"(b[22]),"+f"(b[23]),"+f"(b[24]),"+f"(b[25]),"+f"(b[26]),"+f"(b[27]),"+f"(b[28]),"+f"(b[29]),"+f"(b[30]),"+f"(b[31]),"+f"(b[32]),"+f"(b[33]),"+f"(b[34]),"+f"(b[35]),"+f"(b[36]),"+f"(b[37]),"+f"(b[38]),"+f"(b[39]),"+f"(b[40]),"+f"(b[41]),"+f"(b[42]),"+f"(b[43]),"+f"(b[44]),"+f"(b[45]),"+f"(b[46]),"+f"(b[47]),"+f"(b[48]),"+f"(b[49]),"+f"(b[50]),"+f"(b[51]),"+f"(b[52]),"+f"(b[53]),"+f"(b[54]),"+f"(b[55])\n:"r"(w[0][0][0]),"r"(w[0][0][1]),"r"(w[0][0][2]),"r"(w[0][0][3]),"r"(w[0][1][0]),"r"(w[0][1][1]),"r"(w[0][1][2]),"r"(w[0][1][3]),"r"(w[0][2][0]),"r"(w[0][2][1]),"r"(w[0][2][2]),"r"(w[0][2][3]),"r"(w[0][3][0]),"r"(w[0][3][1]),"r"(w[0][3][2]),"r"(w[0][3][3]),"r"(w[1][0][0]),"r"(w[1][0][1]),"r"(w[1][0][2]),"r"(w[1][0][3]),"r"(w[1][1][0]),"r"(w[1][1][1]),"r"(w[1][1][2]),"r"(w[1][1][3]),"r"(w[1][2][0]),"r"(w[1][2][1]),"r"(w[1][2][2]),"r"(w[1][2][3]),"r"(w[1][3][0]),"r"(w[1][3][1]),"r"(w[1][3][2]),"r"(w[1][3][3]),"l"(d):"memory");}\n\ntemplate<>__device__ __forceinline__ void mma_group<128>(float*a,float*b,const unsigned(&w)[2][4][4],u64 d) {asm volatile(\n"{\\n"\n".reg .b64 d0,d1,d2,d3;\\n"\n"mov.b64 d0,%160;\\n"\n"add.u64 d1,d0,2;\\n"\n"add.u64 d2,d0,4;\\n"\n"add.u64 d3,d0,6;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%128,%129,%130,%131},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%144,%145,%146,%147},d0,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%132,%133,%134,%135},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%148,%149,%150,%151},d1,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%136,%137,%138,%139},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%152,%153,%154,%155},d2,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%140,%141,%142,%143},d3,1,1,1,0;\\n"\n"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%156,%157,%158,%159},d3,1,1,1,0;\\n"\n"wgmma.commit_group.sync.aligned;\\n"\n"wgmma.wait_group.sync.aligned 1;\\n"\n"}\\n"\n:"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3]),"+f"(b[4]),"+f"(b[5]),"+f"(b[6]),"+f"(b[7]),"+f"(b[8]),"+f"(b[9]),"+f"(b[10]),"+f"(b[11]),"+f"(b[12]),"+f"(b[13]),"+f"(b[14]),"+f"(b[15]),"+f"(b[16]),"+f"(b[17]),"+f"(b[18]),"+f"(b[19]),"+f"(b[20]),"+f"(b[21]),"+f"(b[22]),"+f"(b[23]),"+f"(b[24]),"+f"(b[25]),"+f"(b[26]),"+f"(b[27]),"+f"(b[28]),"+f"(b[29]),"+f"(b[30]),"+f"(b[31]),"+f"(b[32]),"+f"(b[33]),"+f"(b[34]),"+f"(b[35]),"+f"(b[36]),"+f"(b[37]),"+f"(b[38]),"+f"(b[39]),"+f"(b[40]),"+f"(b[41]),"+f"(b[42]),"+f"(b[43]),"+f"(b[44]),"+f"(b[45]),"+f"(b[46]),"+f"(b[47]),"+f"(b[48]),"+f"(b[49]),"+f"(b[50]),"+f"(b[51]),"+f"(b[52]),"+f"(b[53]),"+f"(b[54]),"+f"(b[55]),"+f"(b[56]),"+f"(b[57]),"+f"(b[58]),"+f"(b[59]),"+f"(b[60]),"+f"(b[61]),"+f"(b[62]),"+f"(b[63])\n:"r"(w[0][0][0]),"r"(w[0][0][1]),"r"(w[0][0][2]),"r"(w[0][0][3]),"r"(w[0][1][0]),"r"(w[0][1][1]),"r"(w[0][1][2]),"r"(w[0][1][3]),"r"(w[0][2][0]),"r"(w[0][2][1]),"r"(w[0][2][2]),"r"(w[0][2][3]),"r"(w[0][3][0]),"r"(w[0][3][1]),"r"(w[0][3][2]),"r"(w[0][3][3]),"r"(w[1][0][0]),"r"(w[1][0][1]),"r"(w[1][0][2]),"r"(w[1][0][3]),"r"(w[1][1][0]),"r"(w[1][1][1]),"r"(w[1][1][2]),"r"(w[1][1][3]),"r"(w[1][2][0]),"r"(w[1][2][1]),"r"(w[1][2][2]),"r"(w[1][2][3]),"r"(w[1][3][0]),"r"(w[1][3][1]),"r"(w[1][3][2]),"r"(w[1][3][3]),"l"(d):"memory");}\n\n\ntemplate<int R,int P>__device__ __forceinline__ void step(\n unsigned sm,unsigned full,unsigned empty,int&st,unsigned&phase,int k,\n unsigned codes,unsigned scales,float(&acc)[2][R/2],unsigned(&bank)[2][2][4][4],int tid) {\n constexpr int S=R>=112?6:R==96?7:R>=64?8:R==48?10:12,STEP=R*128+9216;\n unsigned bit=1u<<st;\n wait_uniform(full+st*8,(phase>>st)&1);phase^=bit;\n unsigned base=sm+st*STEP;\n uint4 raw0=lds128(base+codes),raw1=lds128(base+codes+2048);\n uint2 sf0=lds64(base+scales),sf1=lds64(base+scales+256);\n #pragma unroll\n for(int m=0;m<2;m++) {\n  uint4 raw=m?raw1:raw0;unsigned s01=m?sf1.x:sf0.x,s23=m?sf1.y:sf0.y;\n  #pragma unroll\n  for(int q=0;q<4;q++) {\n   unsigned w=q==0?raw.x:q==1?raw.y:q==2?raw.z:raw.w;\n   unsigned s=(q<2?s01:s23)>>(16*(q&1));\n   decode(w,s,bank[P][m][q]);\n  }\n }\n mma_group<R>(acc[0],acc[1],bank[P],desc(base));\n arrive_if(empty+(st?st-1:S-1)*8,k && tid==0);\n if(++st==S)st=0;\n}\n\ntemplate<int R,bool FIRST>__device__ __forceinline__ void consume(\n unsigned char*sm,Sync*sync,const float*global,__nv_bfloat16*out,int js,unsigned&phase,int wg,u64*trace) {\n constexpr int FRAG=R/2,S=R>=112?6:R==96?7:R>=64?8:R==48?10:12;\n int tid=threadIdx.x&127,lane=tid&31,warp=tid>>5;\n float acc[2][FRAG];unsigned bank[2][2][4][4];\n #pragma unroll\n for(int m=0;m<2;m++) {\n  #pragma unroll\n  for(int q=0;q<FRAG;q++)acc[m][q]=0.f;\n }\n unsigned codes=R*128+wg*4096+tid*16,scales=R*128+8192+wg*512+(tid>>2)*8;\n int st=0;\n // The two parity banks have static indices even though the stage ring is dynamic.\n #pragma unroll 1\n for(int k=0;k<64;k+=2) {\n  step<R,0>(sa(sm),sa(sync->full),sa(sync->empty),st,phase,k,codes,scales,acc,bank,tid);\n  step<R,1>(sa(sm),sa(sync->full),sa(sync->empty),st,phase,k+1,codes,scales,acc,bank,tid);\n }\n asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n if(tid==0)arrive(sa(sync->empty+(63%S)));\n // The descriptor remains owned until job_empty. Reload epilogue-only fields\n // after the tensor loop, avoiding six live metadata registers during decode.\n volatile Job*jp=sync->jobs+js;\n Job j={jp->mt,jp->e,jp->nt,jp->valid,jp->rows,jp->id};\n if(trace && tid==0)trace[(size_t(j.id)*2+wg)*8+3]=timer();\n float gs=global[j.e]*2251799813685248.f;\n __nv_bfloat16*epi=reinterpret_cast<__nv_bfloat16*>(sm+RING_BYTES+wg*16384);\n // A down WG writes 128 channels. Reuse its 16-KiB tile once per m64 slice.\n #pragma unroll\n for(int chunk=0;chunk<(FIRST?1:2);chunk++) {\n  #pragma unroll\n  for(int m=0;m<2;m++)if(FIRST || m==chunk) {\n   #pragma unroll\n   for(int q=0;q<FRAG;q+=4) {\n    int row=8*(q/4)+2*(lane&3),wr=warp*16+(lane>>2);\n    #pragma unroll\n    for(int p=0;p<2;p++) {\n     if constexpr(FIRST) {\n      float g=__bfloat162float(__float2bfloat16_rn(acc[m][q+p]*gs));\n      float u=__bfloat162float(__float2bfloat16_rn(acc[m][q+2+p]*gs));\n      float ex,in=-g*1.4426950408889634f;\n      asm("ex2.approx.ftz.f32 %0,%1;":"=f"(ex):"f"(in));\n      epi[(row+p)*64+m*32+(wr/16)*8+wr%8]=__float2bfloat16_rn((g/(1.f+ex))*u);\n     }else {\n      epi[(row+p)*64+wr]=__float2bfloat16_rn(acc[m][q+p]*gs);\n      epi[(row+p)*64+wr+8]=__float2bfloat16_rn(acc[m][q+2+p]*gs);\n     }\n    }\n   }\n  }\n  consumer_bar(wg);\n  #pragma unroll\n  for(int v=tid;v<R*8;v+=128) {\n   int row=v/8,col=(v&7)*8;\n   if(row<j.valid) {\n    int channel=FIRST?j.nt*128+wg*64:j.nt*256+wg*128+chunk*64;\n    *reinterpret_cast<uint4*>(out+size_t(j.mt*128+row)*4096+channel+col)=\n       *reinterpret_cast<const uint4*>(epi+row*64+col);\n   }\n  }\n  consumer_bar(wg);\n }\n}\n\ntemplate<bool FIRST>__global__ __launch_bounds__(384,1) void h1(\n const __grid_constant__ Maps maps,const unsigned char*code,const unsigned char*scale,const float*global,\n const int4*list,int*meta,__nv_bfloat16*out,u64*trace) {\n extern __shared__ __align__(1024) unsigned char sm[];__shared__ Sync sync;\n if(threadIdx.x<12) { init_count(sa(sync.full+threadIdx.x),1);init_count(sa(sync.empty+threadIdx.x),2); }\n if(threadIdx.x<2) { init_count(sa(sync.job_full+threadIdx.x),1);init_count(sa(sync.job_empty+threadIdx.x),2); }\n asm volatile("fence.mbarrier_init.release.cluster;":::"memory");__syncthreads();\n int role=__shfl_sync(0xffffffff,threadIdx.x>>7,0);\n if(role==0) {\n  asm volatile("setmaxnreg.dec.sync.aligned.u32 40;":::"memory");\n  if(threadIdx.x==0)produce<FIRST>(sm,&sync,&maps,code,scale,list,meta);\n }else {\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;":::"memory");\n  int wg=role-1,tid=threadIdx.x&127;unsigned phase=0;\n  int seq=0,js=0;waitbar(sa(sync.job_full),0);\n  int rows=sync.jobs[0].id<0?0:sync.jobs[0].rows;\n  // LPT and increasing atomic reservations imply nonincreasing N for each CTA.\n  // Separate forward-only N loops prevent ptxas from treating all eight\n  // asynchronous accumulator allocations as live around a shared backedge.\n  #define C(R) \\\n  while(rows==R) { \\\n   if(trace && tid==0) { \\\n    int id=sync.jobs[js].id;u64*t=trace+(size_t(id)*2+wg)*8; \\\n    t[0]=timer();t[1]=0;t[2]=0;t[3]=0;t[4]=0; \\\n    unsigned smid;asm volatile("mov.u32 %0,%%smid;":"=r"(smid));t[5]=smid;t[6]=id;t[7]=blockIdx.x; \\\n   } \\\n   consume<R,FIRST>(sm,&sync,global,out,js,phase,wg,trace); \\\n   if(trace && tid==0)trace[(size_t(sync.jobs[js].id)*2+wg)*8+4]=timer(); \\\n   if(tid==0)arrive(sa(sync.job_empty+js)); \\\n   seq++;js=seq&1;waitbar(sa(sync.job_full+js),(seq>>1)&1); \\\n   rows=sync.jobs[js].id<0?0:sync.jobs[js].rows; \\\n  }\n  C(128) C(112) C(96)\n  #undef C\n }\n __syncthreads();\n}\n\nMaps maps_for(T x) {\n Maps maps;for(int i=0;i<8;i++) {\n  uint64_t dims[2]={4096,uint64_t(x.size(0))},strides[1]={8192};uint32_t box[2]={64,uint32_t((i+1)*16)},es[2]={1,1};\n  auto e=cuTensorMapEncodeTiled(&maps.m[i],CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box,es,\n   CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(e==CUDA_SUCCESS,"map ",int(e));\n }return maps;\n}\nvoid attributes() {\n static bool once=[](){\n  C10_CUDA_CHECK(cudaFuncSetAttribute(h1<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,SHARED));\n  C10_CUDA_CHECK(cudaFuncSetAttribute(h1<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,SHARED));return true;\n }();(void)once;\n}\nvoid run(T x,T code,T scale,T global,T list,T meta,T out,bool first,T trace) {\n attributes();auto maps=maps_for(x);auto f=first?h1<true>:h1<false>;\n f<<<132,384,SHARED,at::cuda::getCurrentCUDAStream()>>>(maps,reinterpret_cast<const unsigned char*>(code.data_ptr<int>()),\n  reinterpret_cast<const unsigned char*>(scale.data_ptr<uint16_t>()),global.data_ptr<float>(),\n  reinterpret_cast<const int4*>(list.data_ptr()),meta.data_ptr<int>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),\n  trace.numel()?reinterpret_cast<u64*>(trace.data_ptr()):nullptr);C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\nstd::vector<int64_t> info(bool first) {\n attributes();auto f=first?h1<true>:h1<false>;cudaFuncAttributes a;int occ;\n C10_CUDA_CHECK(cudaFuncGetAttributes(&a,f));\n C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,f,384,SHARED));\n return {a.numRegs,int64_t(a.sharedSizeBytes),int64_t(a.localSizeBytes),occ,SHARED};\n}\n}\n\nvoid run_h1(T x,T code,T scale,T global,T jobs,T meta,T out,bool first,T trace) {\n pa_h1::run(x,code,scale,global,jobs,meta,out,first,trace);\n}\nstd::vector<int64_t> info_h1(bool first) { return pa_h1::info(first); }\n'
_R23_CPP='#include <torch/extension.h>\nvoid run(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,bool,bool,int);\nvoid run_fused(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,bool,int);\n\nvoid run_h1(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,bool,at::Tensor);\nstd::vector<int64_t> info_h1(bool);\nvoid run_fused_tail(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,bool,int);\n\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);m.def("run_fused",&run_fused);m.def("run_h1",&run_h1);m.def("info_h1",&info_h1);m.def("run_fused_tail",&run_fused_tail);}\n'
_R23_NATIVE=None
def _r23_native_module():
    global _R23_NATIVE
    if _R23_NATIVE is None:
        import hashlib,os
        from pathlib import Path
        from torch.utils.cpp_extension import load, get_default_build_root
        tag=hashlib.sha256((_R23_CUDA+_R23_CPP).encode()).hexdigest()[:12]
        d=Path(_sctx_extension_root())/('cp_prefill_native_'+tag)
        d.mkdir(parents=True,exist_ok=True)
        for name,value in [('entry.cu',_R23_CUDA),('entry.cpp',_R23_CPP)]:
            p=d/name
            if not p.exists() or p.read_text()!=value:p.write_text(value)
        os.environ['MAX_JOBS']='8';os.environ['TORCH_CUDA_ARCH_LIST']='9.0a'
        _R23_NATIVE=load(name='cp273_'+tag,sources=[str(d/'entry.cpp'),str(d/'entry.cu')],build_directory=str(d),extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--use_fast_math','-lineinfo','-Xptxas=-v'],extra_cflags=['-O3'],extra_ldflags=['-lcuda'],verbose=False)
    return _R23_NATIVE

class _R23NativeShort:
    arg_names=['ADesc','AD16','AD32','AD64','CDesc','SDesc','Global','Tiles','Y','FIRST','BM','SMS']
    def __getitem__(self,grid):
        def call(ad,ad16,ad32,ad64,cd,sd,gs,tiles,y,first,bm,sms,**kw):
            _r23_native_module().run(ad.base,cd.base,sd.base,gs,tiles,y,first,True,int(grid[0]))
        return call
_r23_native_grouped_gws=_R23NativeShort()
_r23_prepare_previous=prepare
def prepare(weights):
    _r23_native_module()
    return _r23_prepare_previous(weights)

@tr.jit
def _pa_scatter_gather(Ids,Counts,Tiles,Sorted,Reverse,X,GX,Norm,R:tl.constexpr,C:tl.constexpr,CB:tl.constexpr,BM:tl.constexpr,BLOCK:tl.constexpr,NORMALIZE:tl.constexpr):
    row_or_mma_handle=tl.program_id(0)
    es=tl.arange(0,32);cs=tl.arange(0,CB)
    cnt=tl.load(Counts+es[:,None]*C+cs[None,:],(cs<C)[None,:],other=0)
    n=tl.sum(cnt,1);nt=tl.cdiv(n,BM);ends=tl.cumsum(nt,0);starts=ends-nt
    if row_or_mma_handle==0:
        tl.store(Tiles+es,starts);tl.store(Tiles+33+es,n);tl.store(Tiles+32,tl.sum(nt,0))
    h=tl.arange(0,4096)
    if row_or_mma_handle<R//8:
        slots=tl.arange(0,8);route=row_or_mma_handle*8+slots
        eid=tl.load(Ids+route)
        local=(eid>=0)&(eid<32)
        start=tl.gather(starts,tl.minimum(tl.maximum(eid,0),31),0)*BM
        chunk=(row_or_mma_handle*8)//BLOCK
        counts=tl.load(Counts+eid[:,None]*C+cs[None,:],local[:,None]&(cs<C)[None,:],other=0)
        before=tl.sum(tl.where((cs<chunk)[None,:],counts,0),1)
        rr=chunk*BLOCK+tl.arange(0,BLOCK)
        vv=tl.load(Ids+rr,rr<R,other=-1)
        rank=tl.sum(((vv[None,:]==eid[:,None])&(rr[None,:]<route[:,None])).to(tl.int32),1)
        dst=start+before+rank
        tl.store(Reverse+route,tl.where(local,dst,-1))
        tl.store(Sorted+dst,route,local)
        if tl.sum(local.to(tl.int32),0)>0:
            x=tl.load(X+row_or_mma_handle*4096+h)
            if NORMALIZE:
                xf=x.to(tl.float32)
                gain=(1.+tl.load(Norm+h).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                x=(xf*tl.rsqrt(tl.sum(xf*xf,0)/4096.+1.e-5)*gain).to(tl.bfloat16)
            for j in tl.static_range(8):
                d=tl.sum(tl.where(slots==j,dst,0),0)
                hit=tl.sum(tl.where(slots==j,local.to(tl.int32),0),0)>0
                if hit:tl.store(GX+d*4096+h,x)
    else:
        # 16 CTAs per expert own disjoint padding rows. No output row races.
        work=row_or_mma_handle-R//8;e=work//16;lane=work%16
        pad_start=tl.sum(tl.where(es==e,starts,0),0)*BM
        size=tl.sum(tl.where(es==e,n,0),0)
        end=tl.sum(tl.where(es==e,ends,0),0)*BM
        for row in range(pad_start+size+lane,end,16):
            tl.store(GX+row*4096+h,tl.full((4096,),0,tl.bfloat16))


_DENSE_LT_CPP = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cublasLt.h>\n#include <vector>\n#include <set>\n#include <string>\n#define LTCK(x) TORCH_CHECK((x)==CUBLAS_STATUS_SUCCESS,"cuBLASLt: ",#x)\nstruct LTPlan {\n cublasLtHandle_t h;\n cublasLtMatmulDesc_t op;\n cublasLtMatrixLayout_t a,b,c;\n std::vector<cublasLtMatmulAlgo_t> algos;\n std::vector<std::vector<int64_t>> configs;\n bool swap,fp32;\n size_t workspace;\n static const std::vector<cublasLtMatmulAlgoConfigAttributes_t>& attrs(){\n  static std::vector<cublasLtMatmulAlgoConfigAttributes_t> a={CUBLASLT_ALGO_CONFIG_ID,\n   CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,\n   CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,\n   CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,\n   CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};return a;\n }\n std::vector<int64_t> config(const cublasLtMatmulAlgo_t& algo){\n  std::vector<int64_t> v;size_t sz;\n  for(auto attr:attrs()){int val=0;size_t bytes=(attr==CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID||attr==CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)?2:4;\n   auto st=cublasLtMatmulAlgoConfigGetAttribute(&algo,attr,&val,bytes,&sz);\n   v.push_back(st==CUBLAS_STATUS_SUCCESS?val:0);}\n  return v;\n }\n LTPlan(int m,int n,int k,bool sw,bool wt,bool fp,size_t ws,int request,std::vector<int64_t> chosen):swap(sw),fp32(fp),workspace(ws){\n  LTCK(cublasLtCreate(&h));LTCK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));\n  cublasOperation_t ta=swap?(wt?CUBLAS_OP_T:CUBLAS_OP_N):CUBLAS_OP_N;\n  cublasOperation_t tb=swap?CUBLAS_OP_T:(wt?CUBLAS_OP_N:CUBLAS_OP_T);\n  LTCK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));\n  LTCK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));\n  int wr=wt?k:n,wc=wt?n:k;\n  LTCK(cublasLtMatrixLayoutCreate(&a,CUDA_R_16BF,swap?wr:m,swap?wc:k,swap?wc:k));\n  LTCK(cublasLtMatrixLayoutCreate(&b,CUDA_R_16BF,swap?m:wr,swap?k:wc,swap?k:wc));\n  auto row=CUBLASLT_ORDER_ROW;\n  LTCK(cublasLtMatrixLayoutSetAttribute(a,CUBLASLT_MATRIX_LAYOUT_ORDER,&row,sizeof(row)));\n  LTCK(cublasLtMatrixLayoutSetAttribute(b,CUBLASLT_MATRIX_LAYOUT_ORDER,&row,sizeof(row)));\n  LTCK(cublasLtMatrixLayoutCreate(&c,fp?CUDA_R_32F:CUDA_R_16BF,swap?n:m,swap?m:n,n));\n  if(!swap)LTCK(cublasLtMatrixLayoutSetAttribute(c,CUBLASLT_MATRIX_LAYOUT_ORDER,&row,sizeof(row)));\n  if(!chosen.empty()){\n   cublasLtMatmulAlgo_t alg;\n   LTCK(cublasLtMatmulAlgoInit(h,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16BF,CUDA_R_16BF,\n     fp?CUDA_R_32F:CUDA_R_16BF,fp?CUDA_R_32F:CUDA_R_16BF,chosen[0],&alg));\n   for(size_t j=1;j<chosen.size();j++){int v=chosen[j];LTCK(cublasLtMatmulAlgoConfigSetAttribute(&alg,attrs()[j],&v,j>=7?2:4));}\n   cublasLtMatmulHeuristicResult_t check;\n   LTCK(cublasLtMatmulAlgoCheck(h,op,a,b,c,c,&alg,&check));\n   TORCH_CHECK(check.state==CUBLAS_STATUS_SUCCESS && check.workspaceSize<=ws,"invalid fixed algo");\n   algos.push_back(alg);configs.push_back(config(alg));return;\n  }\n  TORCH_CHECK(false,"a fixed algorithm is required");\n }\n ~LTPlan(){cublasLtMatrixLayoutDestroy(a);cublasLtMatrixLayoutDestroy(b);cublasLtMatrixLayoutDestroy(c);cublasLtMatmulDescDestroy(op);cublasLtDestroy(h);}\n void run(torch::Tensor w,torch::Tensor x,torch::Tensor out,torch::Tensor ws,int i,float beta){\n  float alpha=1;\n  LTCK(cublasLtMatmul(h,op,&alpha,swap?w.data_ptr():x.data_ptr(),a,swap?x.data_ptr():w.data_ptr(),b,\n    &beta,out.data_ptr(),c,out.data_ptr(),c,&algos.at(i),ws.data_ptr(),workspace,at::cuda::getCurrentCUDAStream().stream()));\n }\n};\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){\n pybind11::class_<LTPlan>(m,"Plan")\n .def(pybind11::init<int,int,int,bool,bool,bool,size_t,int,std::vector<int64_t>>())\n .def_readonly("configs",&LTPlan::configs).def("run",&LTPlan::run);\n}\n'

_DENSE_LT_MODULE = None
_DENSE_LT_PLANS = {'large': {'o': (True, True, (66, 29, 35, 1, 0, 0, 1, 0, 3)), 'pooler': (False, True, (66, 29, 35, 1, 0, 0, 1, 0, 3)), 'unpooler': (False, True, (66, 29, 35, 1, 0, 0, 1, 0, 3))}, 'short': {'pooler': (True, True, (66, 32, 35, 1, 0, 0, 7, 0, 5)), 'unpooler': (True, True, (66, 32, 35, 1, 0, 0, 7, 0, 5)), 'o': (True, False, (66, 32, 35, 1, 0, 0, 5, 0, 3))}, 'medium': {'qkv_gate': (True, True, (66, 496, 35, 1, 0, 0, 5, 0, 2)), 'pooler': (False, True, (66, 24, 35, 1, 0, 0, 7, 0, 5)), 'unpooler': (False, False, (66, 501, 35, 1, 0, 0, 7, 0, 5)), 'o': (False, True, (66, 407, 35, 1, 0, 0, 7, 0, 5))}}

def _dense_lt_module():
    global _DENSE_LT_MODULE
    if _DENSE_LT_MODULE is None:
        import hashlib
        from pathlib import Path
        from torch.utils.cpp_extension import load, get_default_build_root
        tag = hashlib.sha256(_DENSE_LT_CPP.encode()).hexdigest()[:16]
        root = Path(_sctx_extension_root()) / ("prefill_dense_lt_" + tag)
        root.mkdir(parents=True, exist_ok=True)
        source = root / "entry.cpp"
        if not source.exists() or source.read_text() != _DENSE_LT_CPP:
            source.write_text(_DENSE_LT_CPP)
        _DENSE_LT_MODULE = load(name="prefill_dense_lt_" + tag, sources=[str(source)],
            build_directory=str(root), with_cuda=True, extra_cflags=["-O3"],
            extra_ldflags=["-lcublasLt"], verbose=False)
    return _DENSE_LT_MODULE

def _dense_gemm(x, state, name):
    m, k = x.shape
    w = state["dense"][name]
    n = w.shape[0]
    shape_class = "short" if m < 2048 else "medium" if m < 8192 else "large"
    config = _DENSE_LT_PLANS.get(shape_class, {}).get(name)
    if not state.get("dense_lt_enabled", False) or config is None:
        return _gemm(x, w)
    key = (name, m)
    plans = state["dense_lt_plans"]
    if key not in plans:
        swap, transposed, algo = config
        # A fixed shape-only algorithm, validated by cuBLASLt for nearby M too.
        # An unsupported geometry falls back to the normal BF16 GEMM.
        try:
            plans[key] = _dense_lt_module().Plan(m,n,k,swap,transposed,False,
                64*1024*1024,0,list(algo))
        except RuntimeError:
            plans[key] = None
    plan = plans[key]
    if plan is None:
        return _gemm(x, w)
    out = torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
    workspace = torch.empty(64*1024*1024,device=x.device,dtype=torch.uint8)
    weight = state["dense_lt_transposed"][name] if config[1] else w
    plan.run(weight,x,out,workspace,0,0.)
    return out

_prepare_before_dense_lt = prepare
def prepare(weights):
    state = _prepare_before_dense_lt(weights)
    state["dense_lt_enabled"] = torch.cuda.get_device_capability(weights["qkv_gate"].device)[0] == 9
    state["dense_lt_plans"] = {}
    if state["dense_lt_enabled"]:
        _dense_lt_module()
        names = {name for plans in _DENSE_LT_PLANS.values() for name, config in plans.items() if config[1]}
        state["dense_lt_transposed"] = {name: state["dense"][name].t().contiguous() for name in names}
    return state


@tr.jit
def _r25_route_count(Ids, Counts, Queue, Q:tl.constexpr, R: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    c = tl.program_id(1)
    r = c * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(Ids + r, r < R, other=-1)
    tl.store(Counts + e * C + c, tl.sum((v == e).to(tl.int32), 0))
    for q in range(tl.program_id(0)*C+tl.program_id(1),Q,32*C):
        tl.store(Queue+q,0)


def _r25_fused_experts(x,p,ids,state,normalize,tuning=None):
    tuning = _config(x.shape[0]) if tuning is None else tuning
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language import NVMMASharedLayout as Layout
    m=x.shape[0];bm=128;route_block=tuning.get("route_block",1024);r=m*8;c=tr.cdiv(r,route_block);cb=tr.next_power_of_2(c)
    counts=torch.empty((32,c),device=x.device,dtype=torch.int32);prefix=torch.empty_like(counts)
    tiles=torch.empty((65,),device=x.device,dtype=torch.int32)
    cap=tr.cdiv(r+32*bm,bm)*bm
    sorted_ids=torch.empty((cap,),device=x.device,dtype=torch.int32);reverse=torch.empty((r,),device=x.device,dtype=torch.int32)
    gx=torch.empty((cap,4096),device=x.device,dtype=torch.bfloat16);mid=torch.empty_like(gx);y=torch.empty_like(gx);out=torch.empty_like(x)
    queue=torch.empty((cap//bm+1,),device=x.device,dtype=torch.int32)
    _r25_route_count[(32,c)](ids,counts,queue,cap//bm+1,r,c,route_block,num_warps=tuning.get("route_warps",4))
    sms=tuning.get("expert_ctas",2)*torch.cuda.get_device_properties(x.device).multi_processor_count
    gather_sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("gather_ctas",16)
    if tuning.get("scatter_fusion",m < 8192):
        _pa_scatter_gather[(m+512,)](ids,counts,tiles,sorted_ids,reverse,x,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),r,c,cb,bm,route_block,normalize,num_warps=tuning.get("scatter_warps",4))
    else:
        _route_prefix[(1,)](counts,prefix,tiles,c,cb,bm,num_warps=tuning.get("prefix_warps",8))
        _route_scatter[(32,c)](ids,prefix,tiles,sorted_ids,reverse,r,c,bm,route_block,num_warps=tuning.get("route_warps",4))
        _gather_grouped[(gather_sms,)](x,sorted_ids,counts,tiles,gx,state.get('pre_expert_raw_w',state['post_expert_w']),c,cb,bm,gather_sms,normalize,num_warps=tuning.get("gather_warps",4))
    bank=state['bank']
    _r23_native_module().run_fused(gx,bank['narrow_w13'],bank['narrow_w13_sf'],bank['w13_gs'],
        bank['narrow_w2'],bank['narrow_w2_sf'],bank['w2_gs'],tiles,mid,y,queue,m>=2048,sms)
    _finalize[(m,)](y,reverse,p,state['post_expert_w'],out,4096,num_warps=tuning.get("final_warps",8))
    return out


_SP753 = {'sg': 2.0, 'lg': 2.0, 'order': 0, 'lreg': 255, 'sreg': 128, 'sst': 4, 'lst': 4, 'lim': 32, 'npair': 3, 'ser': 0, 'dec': 1}   # CTA counts as multiples of the SM count; launch order (0: small queue first); ring depths

# H1 uses the inherited native code/scale tensors without another weight bank.
@tr.jit
def _h1_jobs(Tiles,Jobs,Meta,CAP:tl.constexpr,B:tl.constexpr):
    t=tl.arange(0,B)
    total=tl.load(Tiles+32)
    e=tl.sum((t[:,None]>=tl.load(Tiles+tl.arange(0,32)[None,:]+1)).to(tl.int32),1)
    start=tl.load(Tiles+tl.minimum(e,31))
    count=tl.load(Tiles+33+tl.minimum(e,31))
    valid=tl.minimum(128,count-(t-start)*128)
    rows=tl.cdiv(valid,16)*16
    key=tl.where(t<total,rows*1048576+(B-t),0)
    order=tl.sort(key,descending=True)
    source=B-(order%1048576)
    ex=tl.sum((source[:,None]>=tl.load(Tiles+tl.arange(0,32)[None,:]+1)).to(tl.int32),1)
    st=tl.load(Tiles+tl.minimum(ex,31))
    co=tl.load(Tiles+33+tl.minimum(ex,31))
    live=tl.minimum(128,co-(source-st)*128)
    tl.store(Jobs+t*4+0,source,t<total)
    tl.store(Jobs+t*4+1,ex,t<total)
    tl.store(Jobs+t*4+2,tl.cdiv(live,16)*16,t<total)
    tl.store(Jobs+t*4+3,live,t<total)
    tl.store(Meta+0,0);tl.store(Meta+1,0);tl.store(Meta+2,tl.sum(((t<total)&(rows>=96)).to(tl.int32),0));tl.store(Meta+3,total)


@gu.jit
def _h1_cold_gluon_fused(G0,G16,G32,G64,C13,S13,GS13,Mid,D0,D16,D32,D64,C2,S2,GS2,Y,Tiles,Queue,Jobs,Meta,BM:gl.constexpr,SMS:gl.constexpr):
    AS=gl.allocate_shared_memory(gl.bfloat16,[4,BM,64],gl.NVMMASharedLayout(128,16))
    RC=gl.allocate_shared_memory(gl.int32,[4,1,1,128*8],gl.NVMMASharedLayout(0,32,rank=3))
    RS=gl.allocate_shared_memory(gl.uint16,[4,1,1,128*2],gl.NVMMASharedLayout(0,16,rank=3))
    Ready=gbar.allocate_mbarrier(batch=4)
    for stage in gl.static_range(4):gbar.init(Ready.index(stage),count=1)
    gl.barrier()
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[4],[0]))
    lanes=gl.arange(0,128,layout=gl.BlockedLayout([1],[32],[4],[0]))
    hot=gl.load(Meta+2);total=gl.load(Meta+3)-hot
    job=gl.atomic_add(Queue,1,sem="relaxed",scope="gpu")
    while job < total*96:
        first=job<total*64
        phasejob=gl.where(first,job,job-total*64)
        nt=phasejob%gl.where(first,64,32);ji=hot+phasejob//gl.where(first,64,32)
        mt=gl.load(Jobs+ji*4);e=gl.load(Jobs+ji*4+1)
        count=gl.load(Tiles+33+e);start=gl.load(Tiles+e);remain=count-(mt-start)*BM
        if first:
            if remain<=16:_narrow_single_rows(G16,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,16)
            elif remain<=32:_narrow_single_rows(G32,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,32)
            elif remain<=64:_narrow_single_rows(G64,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,64)
            else:_narrow_single_rows(G0,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,128)
            gl.inline_asm_elementwise("membar.gl; fence.proxy.async.global; mov.u32 $0, $1;","=r,r",[lanes],dtype=gl.int32,is_pure=False,pack=1)
            gl.barrier()
            gl.atomic_add(Queue+1+mt,1,sem="release",scope="gpu")
        else:
            arrived=gl.inline_asm_elementwise("ld.acquire.gpu.global.u32 $0, [$1];","=r,l",[Queue+1+mt],dtype=gl.int32,is_pure=False,pack=1)
            while arrived!=64:
                arrived=gl.inline_asm_elementwise("ld.acquire.gpu.global.u32 $0, [$1];","=r,l",[Queue+1+mt],dtype=gl.int32,is_pure=False,pack=1)
            gl.barrier()
            gl.inline_asm_elementwise("fence.proxy.async.global; mov.u32 $0, $1;","=r,r",[lanes],dtype=gl.int32,is_pure=False,pack=1)
            if remain<=16:_narrow_single_rows(D16,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,16)
            elif remain<=32:_narrow_single_rows(D32,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,32)
            elif remain<=64:_narrow_single_rows(D64,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,64)
            else:_narrow_single_rows(D0,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,128)
        gl.barrier()
        job=gl.atomic_add(Queue,1,sem="relaxed",scope="gpu")
    for stage in gl.static_range(4):gbar.invalidate(Ready.index(stage))
_H1_TAIL_CONCURRENT=True
_h1_previous_prepare=prepare
def prepare(weights):
    state=_h1_previous_prepare(weights)
    state['h1_tail_stream']=torch.cuda.Stream(weights['qkv_gate'].device)
    return state

def _h1_cold_call(gx,mid,y,tiles,jobs,meta,queue,state,m,sms,cap):
    bank=state['bank']
    if m>=2048:
        _r23_native_module().run_fused_tail(gx,bank['narrow_w13'],bank['narrow_w13_sf'],bank['w13_gs'],
            bank['narrow_w2'],bank['narrow_w2_sf'],bank['w2_gs'],tiles,mid,y,queue,jobs,meta,True,sms)
    else:
        from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
        from triton.experimental.gluon.language import NVMMASharedLayout as Layout
        descriptors=[]
        for a,key,dst in ((gx,'w13',mid),(mid,'w2',y)):
            code=bank['narrow_'+key];scale=bank['narrow_'+key+'_sf']
            ads=[TensorDescriptor(a,[cap,4096],[4096,1],[rows,64],Layout(128,16)) for rows in (128,16,32,64)]
            cd=TensorDescriptor(code,list(code.shape),list(code.stride()),[1,1,128*8],Layout(0,32,rank=3))
            sd=TensorDescriptor(scale,list(scale.shape),list(scale.stride()),[1,1,128*2],Layout(0,16,rank=3))
            descriptors.extend([*ads,cd,sd,bank[key+'_gs'],dst])
        _h1_cold_gluon_fused[(sms,)](*descriptors,tiles,queue,jobs,meta,128,sms,num_warps=4,num_stages=4,maxnreg=255)

def _h1_hybrid_experts(x,p,ids,state,normalize,tuning=None):
    tuning=_config(x.shape[0]) if tuning is None else tuning
    m=x.shape[0];bm=128;route_block=tuning.get('route_block',1024)
    r=m*8;c=tr.cdiv(r,route_block);cb=tr.next_power_of_2(c)
    counts=torch.empty((32,c),device=x.device,dtype=torch.int32)
    tiles=torch.empty((65,),device=x.device,dtype=torch.int32)
    cap=tr.cdiv(r+32*bm,bm)*bm
    sorted_ids=torch.empty((cap,),device=x.device,dtype=torch.int32)
    reverse=torch.empty((r,),device=x.device,dtype=torch.int32)
    gx=torch.empty((cap,4096),device=x.device,dtype=torch.bfloat16)
    mid=torch.empty_like(gx);y=torch.empty_like(gx);out=torch.empty_like(x)
    jobs=torch.empty((cap//128,4),device=x.device,dtype=torch.int32)
    meta=torch.empty((4,),device=x.device,dtype=torch.int32)
    queue=torch.empty((cap//128+1,),device=x.device,dtype=torch.int32)
    trace=torch.empty((0,),device=x.device,dtype=torch.int64)
    _r25_route_count[(32,c)](ids,counts,queue,cap//128+1,r,c,route_block,num_warps=tuning.get('route_warps',4))
    _pa_scatter_gather[(m+512,)](ids,counts,tiles,sorted_ids,reverse,x,gx,
        state.get('pre_expert_raw_w',state['post_expert_w']),r,c,cb,bm,route_block,normalize,num_warps=tuning.get("scatter_warps",4))
    _h1_jobs[(1,)](tiles,jobs,meta,cap//128,tr.next_power_of_2(cap//128),num_warps=8)
    sms=tuning.get('expert_ctas',2)*torch.cuda.get_device_properties(x.device).multi_processor_count
    current=torch.cuda.current_stream(x.device)
    if _H1_TAIL_CONCURRENT:state['h1_tail_stream'].wait_stream(current)
    for first,a,key,dst in ((True,gx,'w13',mid),(False,mid,'w2',y)):
        _r23_native_module().run_h1(a,state['bank']['native_'+key],state['bank']['native_'+key+'_sf'],state['bank'][key+'_gs'],jobs,meta,dst,first,trace)
    if _H1_TAIL_CONCURRENT:
        with torch.cuda.stream(state['h1_tail_stream']):
            _h1_cold_call(gx,mid,y,tiles,jobs,meta,queue,state,m,sms,cap)
        current.wait_stream(state['h1_tail_stream'])
    else:_h1_cold_call(gx,mid,y,tiles,jobs,meta,queue,state,m,sms,cap)
    _finalize[(m,)](y,reverse,p,state['post_expert_w'],out,4096,num_warps=tuning.get('final_warps',8))
    return out

_h1_previous_experts=_experts
def _experts(x,topk_weights,local_ids,state,tile=None,normalize_input=False,tuning=None):
    if 2048<=x.shape[0]<8192 and tile is None and torch.cuda.get_device_capability(x.device)[0]==9:
        return _h1_hybrid_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    return _h1_previous_experts(x,topk_weights,local_ids,state,tile,normalize_input,tuning)


# Independently confirmed round29 increments.

@tr.jit
def _r26_sort_tiles(Tiles,Jobs,B:tl.constexpr):
    t=tl.arange(0,B)
    total=tl.load(Tiles+32)
    ends=tl.load(Tiles+tl.arange(0,32)+1)
    e=tl.minimum(tl.sum((t[:,None]>=ends[None,:]).to(tl.int32),1),31)
    start=tl.load(Tiles+e);count=tl.load(Tiles+33+e)
    live=count-(t-start)*256
    rows=tl.where(live<=64,64,tl.where(live<=128,128,256))
    key=tl.where(t<total,rows*1048576+(B-t),0)
    order=tl.sort(key,descending=True)
    tl.store(Jobs+2*t,B-(order%1048576),t<total)
    tl.store(Jobs+2*t+1,order//1048576,t<total)


@gu.jit
def _r26_down_rows(Global,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,
                   FIRST:gl.constexpr,BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,
                   ROWBASE:gl.constexpr,ROWS:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,NN,16])
    ST:gl.constexpr=4
    acc=gl.full((ROWS,NN),0,gl.float32,ACC)
    for ki in range(4096//BK):
        stage=it%ST;phase=(it//ST)%2
        gbar.wait(Ready.index(stage),phase)
        row_or_mma_handle=gmma(AS.index(stage).slice(ROWBASE,ROWS),BS.index(stage).permute((1,0)),acc,is_async=True)
        acc=gmma_wait(1,deps=[row_or_mma_handle])
        if ki>=1:
            gbar.arrive(Empty.index((it-1)%ST))
        it+=1
    acc=gmma_wait(0,deps=[acc])
    for tail in gl.static_range(1):
        gbar.arrive(Empty.index((it-1+tail)%ST))
    acc=acc*(gl.load(Global+e)*2251799813685248.0)
    if FIRST:
        z=acc.to(gl.bfloat16).to(gl.float32).reshape((ROWS,2,BN)).permute((0,2,1))
        gate,up=gl.split(z)
        out=(gl.fdiv(gate,1.0+gl.exp2(-gate*1.4426950408889634))*up).to(gl.bfloat16)
    else:
        out=acc.to(gl.bfloat16)
    OL:gl.constexpr=out.type.layout
    r=gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL))
    n=gl.arange(0,BN,layout=gl.SliceLayout(0,OL))
    r=r+ROWBASE
    rows=(mt-estart)*BM+r
    if not FIRST:
        gain=gl.load(Norm+nt*BN+n).to(gl.float32)
        out=(out.to(gl.float32)*gain[None,:]).to(gl.bfloat16)
        f=out.to(gl.float32)
        ss=gl.sum(f*f,1)
        gl.store(Partial+(mt*BM+r)*(4096//BN)+nt,ss,rows<count)
    SB:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[4,1],[1,0])
    outc=gl.convert_layout(out,SB)
    rc=gl.arange(0,ROWS,layout=gl.SliceLayout(1,SB))+ROWBASE
    nc=gl.arange(0,BN,layout=gl.SliceLayout(0,SB))
    gl.store(Y+(mt*BM+rc[:,None])*4096+(nt*BN+nc[None,:]),outc,((mt-estart)*BM+rc)[:,None]<count)
    return it


@gu.jit
def _p16_ready_producer(AD,CD,SD,Tiles,Jobs,AS,BS,RawC,RawS,RawC1,RawS1,Ready,Empty,RawReady,RawReady1,AReady,
                FIRST:gl.constexpr,BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    NW:gl.constexpr=8192 if FIRST else 4096
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[4],[0]))
    ends=gl.load(Tiles+es+1)
    total=gl.load(Tiles+32)*(4096//BN)
    ST:gl.constexpr=4
    it=0
    for tile in range(gl.program_id(0),total,SMS):
        mt=gl.load(Jobs+2*(tile//(4096//BN)));nt=tile%(4096//BN)
        e=gl.sum((mt>=ends).to(gl.int32),0)
        _pair_graw(CD,SD,RawC,RawS,RawReady,0,nt,e,NW,NN,BK)
        _pair_graw(CD,SD,RawC1,RawS1,RawReady1,2,nt,e,NW,NN,BK)
        for ki in range(0,4096//BK,4):
            for h in gl.static_range(2):
                kk=ki+2*h
                if h==0:
                    gbar.wait(RawReady,(it//4)%2)
                    w=RawC.load(gl.BlockedLayout([1,16],[32,1],[4,1],[1,0]))
                    sf=RawS.load(gl.BlockedLayout([1,4],[1,32],[1,4],[1,0])).reshape((2,NN,4)).permute((1,0,2))
                else:
                    gbar.wait(RawReady1,(it//4)%2)
                    w=RawC1.load(gl.BlockedLayout([1,16],[32,1],[4,1],[1,0]))
                    sf=RawS1.load(gl.BlockedLayout([1,4],[1,32],[1,4],[1,0])).reshape((2,NN,4)).permute((1,0,2))
                w0,w1=gl.split(w.reshape((NN,2,8)).permute((0,2,1)))
                sf0,sf1=gl.split(sf.permute((0,2,1)))
                gl.barrier()
                if kk+4<4096//BK:
                    if h==0:
                        _pair_graw(CD,SD,RawC,RawS,RawReady,kk+4,nt,e,NW,NN,BK)
                    else:
                        _pair_graw(CD,SD,RawC1,RawS1,RawReady1,kk+4,nt,e,NW,NN,BK)
                for part in gl.static_range(2):
                    stage=it%ST;phase=(it//ST)%2
                    gbar.wait(Empty.index(stage),phase)
                    gbar.expect(Ready.index(stage),BM*BK*2)
                    gtma.async_load(AD,[mt*BM,(kk+part)*BK],Ready.index(stage),AS.index(stage))
                    b=_gdecode(w0 if part==0 else w1,sf0 if part==0 else sf1,NN,BK)
                    BS.index(stage).store(b)
                    it+=1
                gfence();gl.barrier()
                gbar.arrive(Ready.index((it-2)%ST))
                gbar.arrive(Ready.index((it-1)%ST))


@gu.jit
def _cp378_r21_split_consumer(Global,Counts,Tiles,Jobs,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,
                C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr,ROWBASE:gl.constexpr):
    NN:gl.constexpr=2*BN if FIRST else BN
    CW:gl.constexpr=4
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[CW],[0]))
    ends=gl.load(Tiles+es+1)
    total=gl.load(Tiles+32)*(4096//BN)
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[CW,1],instr_shape=[16,NN,16])
    EP:gl.constexpr=gl.BlockedLayout([1,4],[4,8],[CW//2,2],[1,0])
    ST:gl.constexpr=4
    it=0
    tile=gl.program_id(0)
    while (tile<total)&(gl.load(Jobs+2*(tile//(4096//BN))+1,mask=tile<total,other=0)>(128 if ROWBASE else 64)):
        mt=gl.load(Jobs+2*(tile//(4096//BN)));nt=tile%(4096//BN)
        e=gl.sum((mt>=ends).to(gl.int32),0)
        estart=gl.load(Tiles+e);count=gl.load(Tiles+33+e)
        it=_r26_down_rows(Global,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,ROWBASE,128)
        tile+=SMS
    if ROWBASE==0:
        while tile<total:
            mt=gl.load(Jobs+2*(tile//(4096//BN)));nt=tile%(4096//BN)
            e=gl.sum((mt>=ends).to(gl.int32),0)
            estart=gl.load(Tiles+e);count=gl.load(Tiles+33+e)
            it=_r26_down_rows(Global,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,e,count,estart,mt,nt,it,FIRST,BM,BN,BK,ROWBASE,64)
            tile+=SMS
    else:
        # Inactive upper WG releases each stage; the live lower WG retains its
        # own arrival until WGMMA has completed, protecting the shared data.
        while tile<total:
            for ki in range(4096//BK):
                stage=it%ST;phase=(it//ST)%2
                gbar.wait(Ready.index(stage),phase)
                gbar.arrive(Empty.index(stage))
                it+=1
            tile+=SMS


@gu.jit
def _cp378_r21_split_gws(ADesc,CDesc,SDesc,Global,Counts,Tiles,Jobs,Y,Norm,Partial,
                 C:gl.constexpr,CB:gl.constexpr,FIRST:gl.constexpr,
                 BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,SMS:gl.constexpr):
    gl.static_assert((BM==64 or BM==128 or BM==256) and BN==(64 if FIRST or BM<=128 else 128) and BK==64)
    ST:gl.constexpr=4
    NN:gl.constexpr=2*BN if FIRST else BN
    AS=gl.allocate_shared_memory(gl.bfloat16,[ST,BM,BK],gl.NVMMASharedLayout(128,16))
    BS=gl.allocate_shared_memory(gl.bfloat16,[ST,NN,BK],gl.NVMMASharedLayout(128,16))
    RC=gl.allocate_shared_memory(gl.int32,[NN,BK//4],gl.NVMMASharedLayout(64,32))
    RS=gl.allocate_shared_memory(gl.uint8,[2*BK//64,NN*4],gl.NVMMASharedLayout(0,8))
    RC1=gl.allocate_shared_memory(gl.int32,[NN,BK//4],gl.NVMMASharedLayout(64,32))
    RS1=gl.allocate_shared_memory(gl.uint8,[2*BK//64,NN*4],gl.NVMMASharedLayout(0,8))
    Ready=gbar.allocate_mbarrier(batch=ST)
    Empty=gbar.allocate_mbarrier(batch=ST)
    RawReady=gbar.allocate_mbarrier()
    RawReady1=gbar.allocate_mbarrier()
    AReady=Ready
    gbar.init(RawReady,count=1)
    gbar.init(RawReady1,count=1)
    for s in gl.static_range(ST):
        gbar.init(Ready.index(s),count=2)
        gbar.init(Empty.index(s),count=2)
        gbar.arrive(Empty.index(s),count=2)
    gl.barrier()
    gl.warp_specialize([
      (_cp378_r21_split_consumer,(Global,Counts,Tiles,Jobs,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,C,CB,FIRST,BM,BN,BK,SMS,0)),
      (_cp378_r21_split_consumer,(Global,Counts,Tiles,Jobs,Y,Norm,Partial,AS,BS,Ready,Empty,AReady,C,CB,FIRST,BM,BN,BK,SMS,128)),
      (_p16_ready_producer,(ADesc,CDesc,SDesc,Tiles,Jobs,AS,BS,RC,RS,RC1,RS1,Ready,Empty,RawReady,RawReady1,AReady,FIRST,BM,BN,BK,SMS)),
    ],[4,4],[176,152])
    for s in gl.static_range(ST):
        gbar.invalidate(Ready.index(s));gbar.invalidate(Empty.index(s))
    gbar.invalidate(RawReady)
    gbar.invalidate(RawReady1)


def _cp378_tail_experts(x,topk_weights,local_ids,state,tile=None,normalize_input=False,tuning=None):
    tuning = _config(x.shape[0]) if tuning is None else tuning
    if torch.cuda.get_device_capability(x.device)[0]!=9:
        return _experts_plain(state["pre_expert_norm"](x) if normalize_input else x,topk_weights,local_ids,state)
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language import NVMMASharedLayout
    bank=state['bank'];m=x.shape[0]
    if 2048<=m<8192 and tile is None:return _r25_fused_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if 256<=m<2048 and tile is None:return _r25_gluon_fused_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if m<2048 and tile is None:return _narrow_native_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if tile is None:
        tile=(256,64,64,8,4) if m>=2048 else (128,64,128,4,3)
    bm,bn,bk,warps,stages=tile
    assert bn==64 and bk in (64,128)
    route_block=tuning.get("route_block",1024)
    r=m*8;c=tr.cdiv(r,route_block);cb=tr.next_power_of_2(c)
    counts=torch.empty((32,c),device=x.device,dtype=torch.int32)
    prefix=torch.empty_like(counts);tiles=torch.empty((65,),device=x.device,dtype=torch.int32)
    cap=tr.cdiv(r+32*bm,bm)*bm
    sorted_ids=torch.empty((cap,),device=x.device,dtype=torch.int32)
    reverse=torch.empty((r,),device=x.device,dtype=torch.int32)
    gx=torch.empty((cap,4096),device=x.device,dtype=torch.bfloat16)
    intermediate=torch.empty_like(gx);y=torch.empty_like(gx);out=torch.empty_like(x)
    _route_count[(32,c)](local_ids,counts,r,c,route_block,num_warps=tuning.get("route_warps",4))
    sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("expert_ctas",2 if bm==64 else 1)
    gather_sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("gather_ctas",8)
    if tuning.get("scatter_fusion",m < 8192):
        _pa_scatter_gather[(m+512,)](local_ids,counts,tiles,sorted_ids,reverse,x,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),r,c,cb,bm,route_block,normalize_input,num_warps=tuning.get("scatter_warps",4))
    else:
        _route_prefix[(1,)](counts,prefix,tiles,c,cb,bm,num_warps=tuning.get("prefix_warps",8))
        _route_scatter[(32,c)](local_ids,prefix,tiles,sorted_ids,reverse,r,c,bm,route_block,num_warps=tuning.get("route_warps",4))
        _gather_grouped[(gather_sms,)](x,sorted_ids,counts,tiles,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),c,cb,bm,gather_sms,normalize_input,num_warps=tuning.get("gather_warps",4))
    jobs=torch.empty((cap//bm,2),device=x.device,dtype=torch.int32) if m>=8192 else None
    if m>=8192:_r26_sort_tiles[(1,)](tiles,jobs,tr.next_power_of_2(cap//bm),num_warps=8)
    partial=torch.empty((cap,32),device=x.device,dtype=torch.float32) if m>=8192 else None
    for first,a,key,dst in ((True,gx,'w13',intermediate),(False,intermediate,'w2',y)):
        nw=8192 if first else 4096;phase_bn=bn if first or bm<=128 else 2*bn;nn=2*bn if first else phase_bn
        ad=TensorDescriptor(a,[cap,4096],[4096,1],[bm,bk],NVMMASharedLayout(128,16))
        raw_bk=2*bk if m>=2048 else bk
        cd=TensorDescriptor(bank[key],[32*nw,512],[512,1],[nn,raw_bk//8],NVMMASharedLayout(raw_bk//2,32))
        sd=TensorDescriptor(bank[key+'_sf'],[64,32*nw*4],[32*nw*4,1],[raw_bk//64,nn*4],NVMMASharedLayout(0,8))
        if bm==256 and m<8192:
            _wide_grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,tuning.get("producer_regs",160),num_warps=warps,num_stages=stages)
        elif bm==256:
            if first:
                _cp378_r21_split_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,jobs,dst,state['post_expert_w'],partial,c,cb,first,bm,phase_bn,bk,sms,num_warps=4,num_stages=stages)
            else:
                _cp378_r21_split_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,jobs,dst,state['post_expert_w'],partial,c,cb,first,bm,phase_bn,bk,sms,num_warps=4,num_stages=stages)
        else:
            _grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,num_warps=warps,num_stages=stages)
    if m>=8192:_finalize_partial[(m,)](y,reverse,topk_weights,partial,out,4096,num_warps=4)
    else:
        _finalize[(m,)](y,reverse,topk_weights,state['post_expert_w'],out,4096,num_warps=tuning.get("final_warps",4))
    return out


_cp378_previous_experts=_experts
def _experts(x,topk_weights,local_ids,state,tile=None,normalize_input=False,tuning=None):
    tune=_config(x.shape[0]) if tuning is None else tuning
    if tune.get("ready_tails",False) and x.shape[0]>=8192 and tile is None and torch.cuda.get_device_capability(x.device)[0]==9:
        return _cp378_tail_experts(x,topk_weights,local_ids,state,tile,normalize_input,tune)
    return _cp378_previous_experts(x,topk_weights,local_ids,state,tile,normalize_input,tuning)


_SHAPE_TUNING['large_long_context'].update({'ready_tails': True})


_SHAPE_TUNING['large_mid_context'].update({'ready_tails': True})


_SHAPE_TUNING['large_sliding'].update({'ready_tails': True})


_SHAPE_TUNING['medium_full'].update({'final_warps': 4})


_SHAPE_TUNING['short_full'].update({'serial_router': False, 'routing_rows': 2})


_SHAPE_TUNING['short_sliding'].update({'final_warps': 4, 'scatter_warps': 2})


# Exact five-function search-prefill v123 port; uses the existing narrow bank.
@gu.jit
def _part_sum(a,b):return a+b

@gu.jit
def _part_prefetch(AD,CD,SD,AS,RC,RS,Ready,step,ki,mt,nt,e,FIRST:gl.constexpr,BM:gl.constexpr,ROWS:gl.constexpr,ST:gl.constexpr):
    W:gl.constexpr=128
    NT:gl.constexpr=64 if FIRST else 32
    stage=step%ST
    gbar.expect(Ready.index(stage),ROWS*64*2+W*36)
    gtma.async_load(AD,[mt*BM,ki*64],Ready.index(stage),AS.index(stage).slice(0,ROWS))
    gtma.async_load(CD,[e*NT+nt,ki,0],Ready.index(stage),RC.index(stage))
    gtma.async_load(SD,[e*NT+nt,ki,0],Ready.index(stage),RS.index(stage))

@gu.jit
def _cp772_decode(w,sf,selector,W:gl.constexpr):
    # Exact dequant8 sequence from muse_moe_w4a16 v55/v59/v61 and moe_wide v20.
    # The same two group16 scale bytes and lossless bit-permuted NVFP4 word.
    r0,r1,r2,r3=gl.inline_asm_elementwise(r"""{
      .reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;
      prmt.b32 s,$5,0,$6;
      mad.lo.u32 s,s,16,0x60006000;
      prmt.b32 sl,s,s,0x1010;
      prmt.b32 sh,s,s,0x3232;
      and.b32 a0,$4,0x81c081c0;
      shf.r.wrap.b32 a1,$4,$4,4;
      and.b32 a1,a1,0x81c081c0;
      shl.b32 a2,$4,6;
      and.b32 a2,a2,0x81c081c0;
      shr.u32 t0,$4,6;
      shl.b32 t1,$4,2;
      and.b32 t0,t0,0x01000100;
      lop3.b32 a3,t1,0x80c080c0,t0,0xea;
      mul.rn.bf16x2 $0,a0,sl;
      mul.rn.bf16x2 $1,a1,sh;
      mul.rn.bf16x2 $2,a2,sl;
      mul.rn.bf16x2 $3,a3,sh;
    }""",constraints="=r,=r,=r,=r,r,r,r",args=[w.to(gl.uint32),sf.to(gl.uint32),selector],
    dtype=(gl.uint32,gl.uint32,gl.uint32,gl.uint32),is_pure=True,pack=1)
    z=gl.join(gl.join(r0,r2),gl.join(r1,r3)).reshape((W*2,4,4))
    lo,hi=gl.inline_asm_elementwise('mov.b32 {$0,$1},$2;',constraints='=h,=h,r',args=[z],dtype=(gl.bfloat16,gl.bfloat16),is_pure=True,pack=1)
    return gl.join(lo,hi).reshape((W//16,8,4,4,2,2,2)).permute((0,5,1,3,4,2,6)).reshape((W,64))

@gu.jit
def _cp847_decode(w,sf,selector,W:gl.constexpr):
    # dec=1: same arithmetic as _cp772_decode; the two scale broadcasts are spelled as half-register packs so ptxas
    # can fold them into the HMUL2 .H0_H0/.H1_H1 operand swizzle instead of two PRMTs per code word.
    r0,r1,r2,r3=gl.inline_asm_elementwise(r"""{
      .reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;
      .reg .b16 l,h;
      prmt.b32 s,$5,0,$6;
      mad.lo.u32 s,s,16,0x60006000;
      mov.b32 {l,h},s;
      mov.b32 sl,{l,l};
      mov.b32 sh,{h,h};
      and.b32 a0,$4,0x81c081c0;
      shf.r.wrap.b32 a1,$4,$4,4;
      and.b32 a1,a1,0x81c081c0;
      shl.b32 a2,$4,6;
      and.b32 a2,a2,0x81c081c0;
      shr.u32 t0,$4,6;
      shl.b32 t1,$4,2;
      and.b32 t0,t0,0x01000100;
      lop3.b32 a3,t1,0x80c080c0,t0,0xea;
      mul.rn.bf16x2 $0,a0,sl;
      mul.rn.bf16x2 $1,a1,sh;
      mul.rn.bf16x2 $2,a2,sl;
      mul.rn.bf16x2 $3,a3,sh;
    }""",constraints="=r,=r,=r,=r,r,r,r",args=[w.to(gl.uint32),sf.to(gl.uint32),selector],
    dtype=(gl.uint32,gl.uint32,gl.uint32,gl.uint32),is_pure=True,pack=1)
    z=gl.join(gl.join(r0,r2),gl.join(r1,r3)).reshape((W*2,4,4))
    lo,hi=gl.inline_asm_elementwise('mov.b32 {$0,$1},$2;',constraints='=h,=h,r',args=[z],dtype=(gl.bfloat16,gl.bfloat16),is_pure=True,pack=1)
    return gl.join(lo,hi).reshape((W//16,8,4,4,2,2,2)).permute((0,5,1,3,4,2,6)).reshape((W,64))

@gu.jit
def _cp_decode(w,sf,selector,W:gl.constexpr,DEC:gl.constexpr):
    if DEC==1:out=_cp847_decode(w,sf,selector,W)
    else:out=_cp772_decode(w,sf,selector,W)
    return out

@gu.jit
def _part_rows(AD,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,it,FIRST:gl.constexpr,BM:gl.constexpr,ROWS:gl.constexpr,ST:gl.constexpr,DEC:gl.constexpr):
    W:gl.constexpr=128
    BN:gl.constexpr=64 if FIRST else 128
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,ROWS,16])
    acc=gl.full((W,ROWS),0,gl.float32,ACC)
    # All supported ST divide64 with an even number of phase flips.
    # The ring is drained at tile end and returns to phase0.
    for pre in gl.static_range(ST-1):
        _part_prefetch(AD,CD,SD,AS,RC,RS,Ready,pre,pre,mt,nt,e,FIRST,BM,ROWS,ST)
    CL:gl.constexpr=gl.BlockedLayout([1,4],[32,1],[4,1],[0,1])
    for outer in range(32):
        for inner in gl.static_range(2):
            ki=outer*2+inner
            stage=ki%ST;phase=(ki//ST)%2
            gbar.wait(Ready.index(stage),phase)
            w=RC.index(stage)._reinterpret(shape=[W*2,4],layout=gl.NVMMASharedLayout(0,32)).load(gl.BlockedLayout([1,4],[32,1],[4,1],[0,1]))
            ri=gl.arange(0,W*2,layout=gl.SliceLayout(1,CL));ci=gl.arange(0,4,layout=gl.SliceLayout(0,CL))
            cj=gl.arange(0,2,layout=gl.SliceLayout(0,CL))
            packed_sf=RS.index(stage)._reinterpret(dtype=gl.uint32,shape=[W//2,2],layout=gl.NVMMASharedLayout(0,32)).gather(ri[:,None]//4+cj[None,:]*0,0)
            sf=gl.convert_layout(gl.join(packed_sf,packed_sf).reshape((W*2,4)),CL)
            selector=gl.where(ci[None,:]%2==0,0x4140,0x4342).to(gl.uint32)
            weights=gl.convert_layout(_cp_decode(w,sf,selector,W,DEC),gl.DotOperandLayout(0,ACC,2))
            row_or_mma_handle=gmma(weights,AS.index(stage).slice(0,ROWS).permute((1,0)),acc,is_async=True)
            # Future stage is disjoint from this WGMMA's activation operands.
            if ki+ST-1<64:_part_prefetch(AD,CD,SD,AS,RC,RS,Ready,ki+ST-1,ki+ST-1,mt,nt,e,FIRST,BM,ROWS,ST)
            acc=gmma_wait(0,deps=[row_or_mma_handle])
    acc=acc.permute((1,0))*(gl.load(Global+e)*2251799813685248.0)
    if FIRST:
        z=acc.to(gl.bfloat16).reshape((ROWS,W//16,2,8)).permute((0,1,3,2)).reshape((ROWS,BN,2))
        gate,up=gl.split(z);gate=gate.to(gl.float32);up=up.to(gl.float32)
        out=(gate/(1.0+gl.exp2(-gate*1.4426950408889634))*up).to(gl.bfloat16)
    else:out=acc.to(gl.bfloat16)
    if ROWS>=64:
        if FIRST:
            out=gl.convert_layout(out,gl.BlockedLayout([2,2],[8,4],[1,4],[1,0]))
        else:
            out=gl.convert_layout(out,gl.BlockedLayout([2,2],[4,8],[1,4],[1,0]))
    OL:gl.constexpr=out.type.layout
    r=gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL));n=gl.arange(0,BN,layout=gl.SliceLayout(0,OL))
    gl.store(Y+(mt*BM+r[:,None])*4096+nt*BN+n[None,:],out,(mt-start)*BM+r[:,None]<count)
    return 0

@gu.jit
def _pair_prefetch(AD,CD,SD,AS,RC,RS,Ready,step,ki,mt,nt,e,FIRST:gl.constexpr,BM:gl.constexpr,ROWS:gl.constexpr,ST:gl.constexpr):
    # One expect covers A [ROWS,64] + codes/scales of N-tiles nt and nt+1 (slots 2*stage, 2*stage+1).
    W:gl.constexpr=128
    NT:gl.constexpr=64 if FIRST else 32
    stage=step%ST
    gbar.expect(Ready.index(stage),ROWS*64*2+2*W*36)
    gtma.async_load(AD,[mt*BM,ki*64],Ready.index(stage),AS.index(stage).slice(0,ROWS))
    gtma.async_load(CD,[e*NT+nt,ki,0],Ready.index(stage),RC.index(2*stage))
    gtma.async_load(SD,[e*NT+nt,ki,0],Ready.index(stage),RS.index(2*stage))
    gtma.async_load(CD,[e*NT+nt+1,ki,0],Ready.index(stage),RC.index(2*stage+1))
    gtma.async_load(SD,[e*NT+nt+1,ki,0],Ready.index(stage),RS.index(2*stage+1))

@gu.jit
def _pair_frag(RC,RS,slot,ACC:gl.constexpr,W:gl.constexpr,DEC:gl.constexpr):
    CL:gl.constexpr=gl.BlockedLayout([1,4],[32,1],[4,1],[0,1])
    w=RC.index(slot)._reinterpret(shape=[W*2,4],layout=gl.NVMMASharedLayout(0,32)).load(CL)
    ri=gl.arange(0,W*2,layout=gl.SliceLayout(1,CL));ci=gl.arange(0,4,layout=gl.SliceLayout(0,CL))
    cj=gl.arange(0,2,layout=gl.SliceLayout(0,CL))
    packed_sf=RS.index(slot)._reinterpret(dtype=gl.uint32,shape=[W//2,2],layout=gl.NVMMASharedLayout(0,32)).gather(ri[:,None]//4+cj[None,:]*0,0)
    sf=gl.convert_layout(gl.join(packed_sf,packed_sf).reshape((W*2,4)),CL)
    selector=gl.where(ci[None,:]%2==0,0x4140,0x4342).to(gl.uint32)
    return gl.convert_layout(_cp_decode(w,sf,selector,W,DEC),gl.DotOperandLayout(0,ACC,2))

@gu.jit
def _pair_store(acc,Global,Y,e,count,start,mt,nt,FIRST:gl.constexpr,BM:gl.constexpr,ROWS:gl.constexpr):
    W:gl.constexpr=128
    BN:gl.constexpr=64 if FIRST else 128
    acc=acc.permute((1,0))*(gl.load(Global+e)*2251799813685248.0)
    if FIRST:
        z=acc.to(gl.bfloat16).reshape((ROWS,W//16,2,8)).permute((0,1,3,2)).reshape((ROWS,BN,2))
        gate,up=gl.split(z);gate=gate.to(gl.float32);up=up.to(gl.float32)
        out=(gate/(1.0+gl.exp2(-gate*1.4426950408889634))*up).to(gl.bfloat16)
    else:out=acc.to(gl.bfloat16)
    OL:gl.constexpr=out.type.layout
    r=gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL));n=gl.arange(0,BN,layout=gl.SliceLayout(0,OL))
    gl.store(Y+(mt*BM+r[:,None])*4096+nt*BN+n[None,:],out,(mt-start)*BM+r[:,None]<count)

@gu.jit
def _pair_rows(AD,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,FIRST:gl.constexpr,BM:gl.constexpr,ROWS:gl.constexpr,ST:gl.constexpr,DEC:gl.constexpr):
    # Two adjacent N-tiles (nt, nt+1) of one (expert, m-tile) share the A tile: two independent decode chains per K-step,
    # two accumulators each in today's K order (bit-identical), one gmma_wait(0) per K-step.
    W:gl.constexpr=128
    ACC:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,ROWS,16])
    acc0=gl.full((W,ROWS),0,gl.float32,ACC)
    acc1=gl.full((W,ROWS),0,gl.float32,ACC)
    for pre in gl.static_range(ST-1):
        _pair_prefetch(AD,CD,SD,AS,RC,RS,Ready,pre,pre,mt,nt,e,FIRST,BM,ROWS,ST)
    for outer in range(32):
        for inner in gl.static_range(2):
            ki=outer*2+inner
            stage=ki%ST;phase=(ki//ST)%2
            gbar.wait(Ready.index(stage),phase)
            w0=_pair_frag(RC,RS,2*stage,ACC,W,DEC)
            w1=_pair_frag(RC,RS,2*stage+1,ACC,W,DEC)
            a=AS.index(stage).slice(0,ROWS).permute((1,0))
            h0=gmma(w0,a,acc0,is_async=True)
            h1=gmma(w1,a,acc1,is_async=True)
            if ki+ST-1<64:_pair_prefetch(AD,CD,SD,AS,RC,RS,Ready,ki+ST-1,ki+ST-1,mt,nt,e,FIRST,BM,ROWS,ST)
            acc0,acc1=gmma_wait(0,deps=[h0,h1])
    _pair_store(acc0,Global,Y,e,count,start,mt,nt,FIRST,BM,ROWS)
    _pair_store(acc1,Global,Y,e,count,start,mt,nt+1,FIRST,BM,ROWS)
    return 0

@gu.jit
def _pair_job(AD16,AD32,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,remain,FIRST:gl.constexpr,BM:gl.constexpr,ST:gl.constexpr,NPAIR:gl.constexpr,DEC:gl.constexpr):
    # NPAIR=1: paired chains for <=16-row tiles, 17..32-row tails run the two N-tiles back to back on today's path.
    # NPAIR=2: paired chains for both.  NPAIR=3: per-N-tile tickets; <=16-row tiles: even ticket = pair (nt,nt+1), odd = no-op;
    # 17..32-row tails: one N-tile per ticket on today's path (finer load balance).
    if remain<=16:
        if NPAIR==3:
            if nt%2==0:_pair_rows(AD16,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,FIRST,BM,16,ST,DEC)
        else:_pair_rows(AD16,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,FIRST,BM,16,ST,DEC)
    else:
        if NPAIR==2:_pair_rows(AD32,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,FIRST,BM,32,ST,DEC)
        elif NPAIR==3:_part_rows(AD32,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,FIRST,BM,32,ST,DEC)
        else:
            _part_rows(AD32,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,FIRST,BM,32,ST,DEC)
            _part_rows(AD32,CD,SD,Global,Y,AS,RC,RS,Ready,e,count,start,mt,nt+1,0,FIRST,BM,32,ST,DEC)
    return 0

@gu.jit
def _part_fused(G0,G16,G32,G64,C13,S13,GS13,Mid,D0,D16,D32,D64,C2,S2,GS2,Y,Tiles,Queue,BM:gl.constexpr,SMS:gl.constexpr,ST:gl.constexpr,LIMIT:gl.constexpr,SMALL:gl.constexpr,NPAIR:gl.constexpr,DEC:gl.constexpr):
    AS=gl.allocate_shared_memory(gl.bfloat16,[ST,LIMIT if SMALL else BM,64],gl.NVMMASharedLayout(128,16))
    PAIR:gl.constexpr=SMALL and NPAIR>0 and LIMIT==32
    NSLOT:gl.constexpr=2*ST if PAIR else ST
    FINE:gl.constexpr=PAIR and NPAIR==3
    HALF:gl.constexpr=PAIR and NPAIR!=3
    RC=gl.allocate_shared_memory(gl.int32,[NSLOT,1,1,128*8],gl.NVMMASharedLayout(0,32,rank=3))
    RS=gl.allocate_shared_memory(gl.uint16,[NSLOT,1,1,128*2],gl.NVMMASharedLayout(0,16,rank=3))
    Ready=gbar.allocate_mbarrier(batch=ST)
    for stage in gl.static_range(ST):gbar.init(Ready.index(stage),count=1)
    gl.barrier()
    es=gl.arange(0,32,layout=gl.BlockedLayout([1],[32],[4],[0]))
    lanes=gl.arange(0,128,layout=gl.BlockedLayout([1],[32],[4],[0]))
    starts=gl.load(Tiles+es);ends=gl.load(Tiles+es+1)
    counts=gl.load(Tiles+33+es)
    small=((counts%BM>0)&(counts%BM<=LIMIT)).to(gl.int32)
    amounts=small if SMALL else ends-starts-small
    local_ends=gl.associative_scan(amounts,0,_part_sum)
    total=gl.sum(amounts,0)
    QID:gl.constexpr=0 if SMALL else 1
    job=gl.atomic_add(Queue+QID,1,sem="relaxed",scope="gpu")
    GJ:gl.constexpr=32 if HALF else 64
    DJ:gl.constexpr=16 if HALF else 32
    while job < total*(GJ+DJ):
        first=job<total*GJ
        phasejob=gl.where(first,job,job-total*GJ)
        q=phasejob%gl.where(first,GJ,DJ);ji=phasejob//gl.where(first,GJ,DJ)
        nt=q*2 if HALF else q
        e=gl.sum((ji>=local_ends).to(gl.int32),0)
        count=gl.load(Tiles+33+e);start=gl.load(Tiles+e)
        before=gl.sum(gl.where(es<e,amounts,0),0)
        mt=start+(count+BM-1)//BM-1 if SMALL else start+ji-before
        remain=count-(mt-start)*BM
        if first:
            if SMALL:
                if LIMIT==16:
                    _part_rows(G16,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,16,ST,DEC)
                elif PAIR:
                    _pair_job(G16,G32,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,remain,True,BM,ST,NPAIR,DEC)
                elif LIMIT==32:
                    if remain<=16:_part_rows(G16,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,16,ST,DEC)
                    else:_part_rows(G32,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,32,ST,DEC)
                elif LIMIT==64:
                    if remain<=16:_part_rows(G16,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,16,ST,DEC)
                    elif remain<=32:_part_rows(G32,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,32,ST,DEC)
                    else:_part_rows(G64,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,64,ST,DEC)
            else:
                if LIMIT==16:
                    if remain<=32:_part_rows(G32,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,32,ST,DEC)
                    elif remain<=64:_part_rows(G64,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,64,ST,DEC)
                    else:_part_rows(G0,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,128,ST,DEC)
                elif LIMIT==32:
                    if remain<=64:_part_rows(G64,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,64,ST,DEC)
                    else:_part_rows(G0,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,128,ST,DEC)
                elif LIMIT==64:
                    _part_rows(G0,C13,S13,GS13,Mid,AS,RC,RS,Ready,e,count,start,mt,nt,0,True,BM,128,ST,DEC)
            gl.inline_asm_elementwise("membar.gl; fence.proxy.async.global; mov.u32 $0, $1;","=r,r",[lanes],dtype=gl.int32,is_pure=False,pack=1)
            gl.barrier()
            if FINE:gl.atomic_add(Queue+2+mt,gl.where(remain<=16,gl.where(nt%2==0,2,0),1),sem="release",scope="gpu")
            else:gl.atomic_add(Queue+2+mt,2 if PAIR else 1,sem="release",scope="gpu")
        else:
            arrived=gl.inline_asm_elementwise("ld.acquire.gpu.global.u32 $0, [$1];","=r,l",[Queue+2+mt],dtype=gl.int32,is_pure=False,pack=1)
            if FINE:
                skip=((remain<=16)&(nt%2==1)).to(gl.int32)
                while (arrived!=64)&(skip==0):
                    arrived=gl.inline_asm_elementwise("ld.acquire.gpu.global.u32 $0, [$1];","=r,l",[Queue+2+mt],dtype=gl.int32,is_pure=False,pack=1)
            else:
                while arrived!=64:
                    arrived=gl.inline_asm_elementwise("ld.acquire.gpu.global.u32 $0, [$1];","=r,l",[Queue+2+mt],dtype=gl.int32,is_pure=False,pack=1)
            gl.barrier()
            gl.inline_asm_elementwise("fence.proxy.async.global; mov.u32 $0, $1;","=r,r",[lanes],dtype=gl.int32,is_pure=False,pack=1)
            if SMALL:
                if LIMIT==16:
                    _part_rows(D16,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,16,ST,DEC)
                elif PAIR:
                    _pair_job(D16,D32,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,remain,False,BM,ST,NPAIR,DEC)
                elif LIMIT==32:
                    if remain<=16:_part_rows(D16,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,16,ST,DEC)
                    else:_part_rows(D32,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,32,ST,DEC)
                elif LIMIT==64:
                    if remain<=16:_part_rows(D16,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,16,ST,DEC)
                    elif remain<=32:_part_rows(D32,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,32,ST,DEC)
                    else:_part_rows(D64,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,64,ST,DEC)
            else:
                if LIMIT==16:
                    if remain<=32:_part_rows(D32,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,32,ST,DEC)
                    elif remain<=64:_part_rows(D64,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,64,ST,DEC)
                    else:_part_rows(D0,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,128,ST,DEC)
                elif LIMIT==32:
                    if remain<=64:_part_rows(D64,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,64,ST,DEC)
                    else:_part_rows(D0,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,128,ST,DEC)
                elif LIMIT==64:
                    _part_rows(D0,C2,S2,GS2,Y,AS,RC,RS,Ready,e,count,start,mt,nt,0,False,BM,128,ST,DEC)
        gl.barrier()
        job=gl.atomic_add(Queue+QID,1,sem="relaxed",scope="gpu")
    for stage in gl.static_range(ST):gbar.invalidate(Ready.index(stage))

def _r25_gluon_fused_experts(x,p,ids,state,normalize,tuning=None):
    tuning = _config(x.shape[0]) if tuning is None else tuning
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language import NVMMASharedLayout as Layout
    m=x.shape[0];bm=128;route_block=tuning.get("route_block",1024);r=m*8;c=tr.cdiv(r,route_block);cb=tr.next_power_of_2(c)
    counts=torch.empty((32,c),device=x.device,dtype=torch.int32);prefix=torch.empty_like(counts)
    tiles=torch.empty((65,),device=x.device,dtype=torch.int32)
    cap=tr.cdiv(r+32*bm,bm)*bm
    sorted_ids=torch.empty((cap,),device=x.device,dtype=torch.int32);reverse=torch.empty((r,),device=x.device,dtype=torch.int32)
    gx=torch.empty((cap,4096),device=x.device,dtype=torch.bfloat16);mid=torch.empty_like(gx);y=torch.empty_like(gx);out=torch.empty_like(x)
    queue=torch.empty((cap//bm+2,),device=x.device,dtype=torch.int32)
    _r25_route_count[(32,c)](ids,counts,queue,cap//bm+2,r,c,route_block,num_warps=tuning.get("route_warps",4))
    sms=tuning.get("expert_ctas",2)*torch.cuda.get_device_properties(x.device).multi_processor_count
    gather_sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("gather_ctas",16)
    if tuning.get("scatter_fusion",m < 8192):
        _pa_scatter_gather[(m+512,)](ids,counts,tiles,sorted_ids,reverse,x,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),r,c,cb,bm,route_block,normalize,num_warps=tuning.get("scatter_warps",4))
    else:
        _route_prefix[(1,)](counts,prefix,tiles,c,cb,bm,num_warps=tuning.get("prefix_warps",8))
        _route_scatter[(32,c)](ids,prefix,tiles,sorted_ids,reverse,r,c,bm,route_block,num_warps=tuning.get("route_warps",4))
        _gather_grouped[(gather_sms,)](x,sorted_ids,counts,tiles,gx,state.get('pre_expert_raw_w',state['post_expert_w']),c,cb,bm,gather_sms,normalize,num_warps=tuning.get("gather_warps",4))
    descriptors=[];bank=state['bank']
    for a,key,dst in ((gx,'w13',mid),(mid,'w2',y)):
        code=bank['narrow_'+key];scale=bank['narrow_'+key+'_sf']
        ads=[TensorDescriptor(a,[cap,4096],[4096,1],[rows,64],Layout(128,16)) for rows in (128,16,32,64)]
        cd=TensorDescriptor(code,list(code.shape),list(code.stride()),[1,1,128*8],Layout(0,32,rank=3))
        sd=TensorDescriptor(scale,list(scale.shape),list(scale.stride()),[1,1,128*2],Layout(0,16,rank=3))
        descriptors.extend([*ads,cd,sd,bank[key+'_gs'],dst])
    nsm=torch.cuda.get_device_properties(x.device).multi_processor_count
    small_sms=int(round(_SP753['sg']*nsm));large_sms=int(round(_SP753['lg']*nsm))
    current=torch.cuda.current_stream(x.device);tail=state["h1_tail_stream"]
    tail.wait_stream(current)
    def launch_small():
        with torch.cuda.stream(tail):
            _part_fused[(small_sms,)](*descriptors,tiles,queue,bm,2*nsm,_SP753['sst'],_SP753['lim'],True,_SP753['npair'],_SP753['dec'],num_warps=4,num_stages=4,maxnreg=_SP753['sreg'])
    def launch_large():
        _part_fused[(large_sms,)](*descriptors,tiles,queue,bm,2*nsm,_SP753['lst'],_SP753['lim'],False,0,_SP753['dec'],num_warps=4,num_stages=4,maxnreg=_SP753['lreg'])
    if _SP753['ser']:
        # diagnostic: small queue strictly after the large kernel (no co-residency)
        launch_large();tail.wait_stream(current);launch_small()
    elif _SP753['order']==0:
        launch_small();launch_large()
    else:
        launch_large();launch_small()
    current.wait_stream(tail)
    _finalize[(m,)](y,reverse,p,state['post_expert_w'],out,4096,num_warps=tuning.get("final_warps",8))
    return out



_CP478_CUDA_FLAGS = ['-O3', '--std=c++17', '-gencode=arch=compute_90a,code=sm_90a']

def _cp478_extension(cuda_source, cpp_source):
    import hashlib
    from pathlib import Path
    from torch.utils.cpp_extension import get_default_build_root, load_inline
    signature = cuda_source + '\0' + cpp_source + '\0' + repr(_CP478_CUDA_FLAGS)
    name = 'prefill_cp478_' + hashlib.sha256(signature.encode()).hexdigest()[:20]
    root = Path(_sctx_extension_root()) / name
    root.mkdir(parents=True, exist_ok=True)
    return load_inline(name=name, cpp_sources=cpp_source, cuda_sources=cuda_source,
        extra_cflags=['-O3', '-std=c++17'], extra_cuda_cflags=_CP478_CUDA_FLAGS,
        build_directory=str(root), with_cuda=True, functions=None,
        no_implicit_headers=True, verbose=False)

_CP478_VECTOR_BINDING = '#include <pybind11/pybind11.h>\n#include <cstdint>\nextern "C" int run(const void*,const void*,void*,void*,const void*,const void*,const void*,const void*,int,int,int,int,int,float,float,void*);\nint run_binding(uintptr_t b,uintptr_t s,uintptr_t o,uintptr_t ns,uintptr_t post,uintptr_t pre,uintptr_t a,uintptr_t beta,int rows,int threads,int keep,int scale,int grid,float pe,float re,uintptr_t stream){return run(reinterpret_cast<void*>(b),reinterpret_cast<void*>(s),reinterpret_cast<void*>(o),reinterpret_cast<void*>(ns),reinterpret_cast<void*>(post),reinterpret_cast<void*>(pre),reinterpret_cast<void*>(a),reinterpret_cast<void*>(beta),rows,threads,keep,scale,grid,pe,re,reinterpret_cast<void*>(stream));}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run_binding);}\n'
_CP478_INDIRECT_BINDING = '#include <pybind11/pybind11.h>\n#include <cstdint>\nextern "C" int run(const void*,const void*,void*,void*,const void*,const void*,const void*,const void*,int,int,int,int,int,float,float,void*,const void*,const void*);\nint run_binding(uintptr_t b,uintptr_t s,uintptr_t o,uintptr_t ns,uintptr_t post,uintptr_t pre,uintptr_t a,uintptr_t beta,int rows,int threads,int keep,int scale,int grid,float pe,float re,uintptr_t stream,uintptr_t mapping,uintptr_t total){return run(reinterpret_cast<void*>(b),reinterpret_cast<void*>(s),reinterpret_cast<void*>(o),reinterpret_cast<void*>(ns),reinterpret_cast<void*>(post),reinterpret_cast<void*>(pre),reinterpret_cast<void*>(a),reinterpret_cast<void*>(beta),rows,threads,keep,scale,grid,pe,re,reinterpret_cast<void*>(stream),reinterpret_cast<void*>(mapping),reinterpret_cast<void*>(total));}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run_binding);}\n'
_CP478_CONDITIONAL_BINDING = '\n#include <pybind11/pybind11.h>\n#include <pybind11/stl.h>\n#include <cstdint>\n#include <string>\n#include <utility>\n#include <vector>\nextern "C" int begin(const void*,const int*,int,void*,void*,void**);\nextern "C" int body_begin(void*,int);\nextern "C" int body_end(void*);\nextern "C" void finish(void*);\nextern "C" int error_stage();\nextern "C" const char* error_string(int);\nstd::pair<int,uintptr_t> begin_binding(uintptr_t total,const std::vector<int>& caps,uintptr_t main,uintptr_t side){\n  void* context=nullptr;\n  int code=begin(reinterpret_cast<void*>(total),caps.data(),int(caps.size()),\n                 reinterpret_cast<void*>(main),reinterpret_cast<void*>(side),&context);\n  return {code,reinterpret_cast<uintptr_t>(context)};\n}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){\n  m.def("begin",&begin_binding);\n  m.def("body_begin",[](uintptr_t context,int index){return body_begin(reinterpret_cast<void*>(context),index);});\n  m.def("body_end",[](uintptr_t context){return body_end(reinterpret_cast<void*>(context));});\n  m.def("finish",[](uintptr_t context){finish(reinterpret_cast<void*>(context));});\n  m.def("error_stage",&error_stage);\n  m.def("error_string",[](int code){return std::string(error_string(code));});\n}\n'

_CP453_LIB=None
_CP453_SOURCE='// CP463: conventional vector boundary with one barrier per reduction.\n// Coefficients stay in registers across persistent rows; BF16 storage points\n// remain explicit. This does not fuse a GEMM or change its throughput budget.\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\nstruct alignas(16) B8 { __nv_bfloat162 v[4]; };\nstruct alignas(16) F4 { float v[4]; };\n__device__ __forceinline__ B8 lb(const __nv_bfloat16* p) {\n  B8 x; *reinterpret_cast<uint4*>(&x)=*reinterpret_cast<const uint4*>(p); return x;\n}\n__device__ __forceinline__ F4 lf(const float* p) {\n  F4 x; *reinterpret_cast<uint4*>(&x)=*reinterpret_cast<const uint4*>(p); return x;\n}\n__device__ __forceinline__ void sb(__nv_bfloat16* p,const B8& x) {\n  *reinterpret_cast<uint4*>(p)=*reinterpret_cast<const uint4*>(&x);\n}\n__device__ __forceinline__ void sf(float* p,const F4& x) {\n  *reinterpret_cast<uint4*>(p)=*reinterpret_cast<const uint4*>(&x);\n}\ntemplate<int THREADS> __device__ __forceinline__ float sum(float x,float* sm) {\n  #pragma unroll\n  for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffff,x,d);\n  if((threadIdx.x&31)==0)sm[threadIdx.x>>5]=x;\n  __syncthreads();\n  const int lane=threadIdx.x&31;\n  x=lane<THREADS/32?sm[lane]:0.f;\n  #pragma unroll\n  for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffff,x,d);\n  return x;\n}\n\ntemplate<int TH,bool POST,bool KEEP,bool FMA> __global__ __launch_bounds__(TH,TH==512?2:1)\nvoid boundary(const __nv_bfloat16* __restrict__ b,const float* __restrict__ s,\n    __nv_bfloat16* __restrict__ o,float* __restrict__ ns,\n    const __nv_bfloat16* __restrict__ post,const __nv_bfloat16* __restrict__ pre,\n    const float* __restrict__ alpha,const float* __restrict__ beta,\n    int rows,float eps_post,float eps_pre) {\n  constexpr int PACKS=8192/(TH*8);\n  __shared__ float sm[2*(TH/32)];\n  F4 ga[KEEP?PACKS:1][2],gb[KEEP?PACKS:1][2];\n  B8 pw[KEEP?PACKS:1],qw[POST&&KEEP?PACKS:1];\n  if constexpr(KEEP) {\n    #pragma unroll\n    for(int p=0;p<PACKS;p++) {\n      int col=(p*TH+threadIdx.x)*8;\n      ga[p][0]=lf(alpha+col);ga[p][1]=lf(alpha+col+4);\n      gb[p][0]=lf(beta+col);gb[p][1]=lf(beta+col+4);\n      pw[p]=lb(pre+col);if constexpr(POST)qw[p]=lb(post+col);\n    }\n  }\n  for(int row=blockIdx.x;row<rows;row+=gridDim.x) {\n    B8 x[PACKS];F4 stream[PACKS][2];float total=0.f;float total_x=0.f,total_y=0.f;\n    #pragma unroll\n    for(int p=0;p<PACKS;p++) {\n      int col=(p*TH+threadIdx.x)*8;size_t off=size_t(row)*8192+col;\n      x[p]=lb(b+off);stream[p][0]=lf(s+off);stream[p][1]=lf(s+off+4);\n      if constexpr(POST) {\n        B8 w;if constexpr(KEEP)w=qw[p];else w=lb(post+col);\n        #pragma unroll\n        for(int q=0;q<4;q++)x[p].v[q]=__hmul2(x[p].v[q],w.v[q]);\n      }\n      #pragma unroll\n      for(int q=0;q<4;q++) {\n        float2 v=__bfloat1622float2(x[p].v[q]);\n        if constexpr(POST){total_x=fmaf(v.x,v.x,total_x);total_y=fmaf(v.y,v.y,total_y);}else{total=fmaf(v.x,v.x,total);total=fmaf(v.y,v.y,total);}\n      }\n    }\n    if constexpr(POST)total=total_x+total_y;\n    float inv=rsqrtf(sum<TH>(total,sm)*(1.f/8192)+eps_post);\n    asm volatile("" : "+f"(inv) :: "memory");\n    float pre_total=0.f;float pre_x=0.f,pre_y=0.f;\n    #pragma unroll\n    for(int p=0;p<PACKS;p++) {\n      int col=(p*TH+threadIdx.x)*8;size_t off=size_t(row)*8192+col;\n      F4 a[2],bt[2];\n      #pragma unroll\n      for(int h=0;h<2;h++) {\n        if constexpr(KEEP){a[h]=ga[p][h];bt[h]=gb[p][h];}\n        else {a[h]=lf(alpha+col+h*4);bt[h]=lf(beta+col+h*4);}\n      }\n      #pragma unroll\n      for(int q=0;q<4;q++) {\n        float2 v=__bfloat1622float2(x[p].v[q]);\n        v=__bfloat1622float2(__floats2bfloat162_rn(v.x*inv,v.y*inv));\n        int h=q/2,l=(q%2)*2;\n        // Retain separate FP32 products at the residual storage boundary.\n        float sx,sy;\n        if constexpr(FMA) {\n          sx=fmaf(a[h].v[l],stream[p][h].v[l],__fmul_rn(bt[h].v[l],v.x));\n          sy=fmaf(a[h].v[l+1],stream[p][h].v[l+1],__fmul_rn(bt[h].v[l+1],v.y));\n        } else {\n          sx=__fadd_rn(__fmul_rn(a[h].v[l],stream[p][h].v[l]),__fmul_rn(bt[h].v[l],v.x));\n          sy=__fadd_rn(__fmul_rn(a[h].v[l+1],stream[p][h].v[l+1]),__fmul_rn(bt[h].v[l+1],v.y));\n        }\n        stream[p][h].v[l]=sx;stream[p][h].v[l+1]=sy;\n        if constexpr(POST){pre_x=fmaf(sx,sx,pre_x);pre_y=fmaf(sy,sy,pre_y);}else{pre_total=fmaf(sx,sx,pre_total);pre_total=fmaf(sy,sy,pre_total);}\n      }\n      sf(ns+off,stream[p][0]);sf(ns+off+4,stream[p][1]);\n    }\n    if constexpr(POST)pre_total=pre_x+pre_y;\n    float r=rsqrtf(sum<TH>(pre_total,sm+TH/32)*(1.f/8192)+eps_pre);\n    asm volatile("" : "+f"(r) :: "memory");\n    #pragma unroll\n    for(int p=0;p<PACKS;p++) {\n      int col=(p*TH+threadIdx.x)*8;B8 w,out;\n      if constexpr(KEEP)w=pw[p];else w=lb(pre+col);\n      #pragma unroll\n      for(int q=0;q<4;q++) {\n        float2 wf=__bfloat1622float2(w.v[q]);int h=q/2,l=(q%2)*2;\n        out.v[q]=__floats2bfloat162_rn((stream[p][h].v[l]*r)*wf.x,(stream[p][h].v[l+1]*r)*wf.y);\n      }\n      sb(o+size_t(row)*8192+col,out);\n    }\n    // Separate scratch regions and the next reduction protect reuse.\n  }\n}\n\nextern "C" int run(const void* b,const void* s,void* o,void* ns,\n    const void* post,const void* pre,const void* a,const void* beta,\n    int rows,int threads,int keep,int scale,int grid,float pe,float re,void* stream) {\n  #define LAUNCH(T,P,K,F) boundary<T,P,K,F><<<grid,T,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)b,(const float*)s,(__nv_bfloat16*)o,(float*)ns,(const __nv_bfloat16*)post,(const __nv_bfloat16*)pre,(const float*)a,(const float*)beta,rows,pe,re)\n  #define SEL(T) if(scale){LAUNCH(T,true,false,false);}else if(rows<8192){LAUNCH(T,false,false,true);}else{LAUNCH(T,false,false,false);}\n  if(threads==512){SEL(512)}else return 1;\n  return int(cudaGetLastError());\n}\n'
def _cp453_module():
    global _CP453_LIB
    if _CP453_LIB is None:
        _CP453_LIB = _cp478_extension(_CP453_SOURCE, _CP478_VECTOR_BINDING)
    return _CP453_LIB

_cp453_old_boundary=_boundary_tuned
def _boundary_tuned(op,tune,edge,stream,branch,branch_dtype=torch.bfloat16,router_dtype=None):
    if (branch.shape[0]<256 or (edge=='ffn' and branch.shape[0]>=8192) or router_dtype is not None
        or torch.cuda.get_device_capability(branch.device)[0]!=9):
        return _cp453_old_boundary(op,tune,edge,stream,branch,branch_dtype,router_dtype)
    op._ensure_cached_weights(torch.bfloat16)
    out=torch.empty_like(branch);ns=torch.empty_like(stream);m=branch.shape[0]
    scale=edge=='ffn'
    values=(branch,stream,out,ns,op._cc_post_weight if scale else None,op._cc_pre_weight,op._cc_alpha,op._cc_beta)
    code=_cp453_module().run(*[0 if v is None else v.data_ptr() for v in values],m,512,0,int(scale),min(m,1056) if scale and m>=2048 else m,
        op._post_norm.eps,op._pre_norm.eps,torch.cuda.current_stream().cuda_stream)
    if code:raise RuntimeError('CP453 boundary launch error '+str(code))
    return out,ns,None
_cp453_old_prepare=prepare
def prepare(weights):
    _cp453_module()
    return _cp453_old_prepare(weights)



def _cp470_base_prefix(x,topk_weights,local_ids,state,tile=None,normalize_input=False,tuning=None, row_map=None, row_count=None):
    tuning = _config(x.shape[0]) if tuning is None else tuning
    if torch.cuda.get_device_capability(x.device)[0]!=9:
        return _experts_plain(state["pre_expert_norm"](x) if normalize_input else x,topk_weights,local_ids,state)
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language import NVMMASharedLayout
    bank=state['bank'];m=x.shape[0]
    if 2048<=m<8192 and tile is None:return _r25_fused_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if 256<=m<2048 and tile is None:return _r25_gluon_fused_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if m<2048 and tile is None:return _narrow_native_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if tile is None:
        tile=(256,64,64,8,4) if m>=2048 else (128,64,128,4,3)
    bm,bn,bk,warps,stages=tile
    assert bn==64 and bk in (64,128)
    route_block=tuning.get("route_block",1024)
    r=m*8;c=tr.cdiv(r,route_block);cb=tr.next_power_of_2(c)
    counts=torch.empty((32,c),device=x.device,dtype=torch.int32)
    prefix=torch.empty_like(counts);tiles=torch.empty((65,),device=x.device,dtype=torch.int32)
    cap=tr.cdiv(r+32*bm,bm)*bm
    sorted_ids=torch.empty((cap,),device=x.device,dtype=torch.int32)
    reverse=torch.empty((r,),device=x.device,dtype=torch.int32)
    gx=torch.empty((cap,4096),device=x.device,dtype=torch.bfloat16)
    intermediate=torch.empty_like(gx);y=torch.empty_like(gx);out=torch.empty_like(x)
    _route_count[(32,c)](local_ids,counts,r,c,route_block,num_warps=tuning.get("route_warps",4))
    sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("expert_ctas",2 if bm==64 else 1)
    gather_sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("gather_ctas",8)
    if tuning.get("scatter_fusion",m < 8192):
        _pa_scatter_gather[(m+512,)](local_ids,counts,tiles,sorted_ids,reverse,x,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),r,c,cb,bm,route_block,normalize_input,num_warps=tuning.get("scatter_warps",4))
    else:
        _route_prefix[(1,)](counts,prefix,tiles,c,cb,bm,num_warps=tuning.get("prefix_warps",8))
        _route_scatter[(32,c)](local_ids,prefix,tiles,sorted_ids,reverse,r,c,bm,route_block,num_warps=tuning.get("route_warps",4))
        _gather_grouped[(gather_sms,)](x,sorted_ids,counts,tiles,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),c,cb,bm,gather_sms,normalize_input,num_warps=tuning.get("gather_warps",4))
    partial=torch.empty((cap,32),device=x.device,dtype=torch.float32) if m>=8192 else None
    for first,a,key,dst in ((True,gx,'w13',intermediate),(False,intermediate,'w2',y)):
        nw=8192 if first else 4096;phase_bn=bn if first or bm<=128 else 2*bn;nn=2*bn if first else phase_bn
        ad=TensorDescriptor(a,[cap,4096],[4096,1],[bm,bk],NVMMASharedLayout(128,16))
        raw_bk=2*bk if m>=2048 else bk
        cd=TensorDescriptor(bank[key],[32*nw,512],[512,1],[nn,raw_bk//8],NVMMASharedLayout(raw_bk//2,32))
        sd=TensorDescriptor(bank[key+'_sf'],[64,32*nw*4],[32*nw*4,1],[raw_bk//64,nn*4],NVMMASharedLayout(0,8))
        if bm==256 and m<8192:
            _wide_grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,tuning.get("producer_regs",160),num_warps=warps,num_stages=stages)
        elif bm==256:
            if first:
                _deep_grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,tuning.get("producer_regs",160),num_warps=warps,num_stages=stages)
            else:
                _r21_split_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,state['post_expert_w'],partial,c,cb,first,bm,phase_bn,bk,sms,num_warps=4,num_stages=stages)
        else:
            _grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,num_warps=warps,num_stages=stages)
    assert m>=8192
    return y,reverse,topk_weights,partial,out


def _cp470_ready_prefix(x,topk_weights,local_ids,state,tile=None,normalize_input=False,tuning=None, row_map=None, row_count=None):
    tuning = _config(x.shape[0]) if tuning is None else tuning
    if torch.cuda.get_device_capability(x.device)[0]!=9:
        return _experts_plain(state["pre_expert_norm"](x) if normalize_input else x,topk_weights,local_ids,state)
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language import NVMMASharedLayout
    bank=state['bank'];m=x.shape[0]
    if 2048<=m<8192 and tile is None:return _r25_fused_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if 256<=m<2048 and tile is None:return _r25_gluon_fused_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if m<2048 and tile is None:return _narrow_native_experts(x,topk_weights,local_ids,state,normalize_input,tuning)
    if tile is None:
        tile=(256,64,64,8,4) if m>=2048 else (128,64,128,4,3)
    bm,bn,bk,warps,stages=tile
    assert bn==64 and bk in (64,128)
    route_block=tuning.get("route_block",1024)
    r=m*8;c=tr.cdiv(r,route_block);cb=tr.next_power_of_2(c)
    counts=torch.empty((32,c),device=x.device,dtype=torch.int32)
    prefix=torch.empty_like(counts);tiles=torch.empty((65,),device=x.device,dtype=torch.int32)
    cap=tr.cdiv(r+32*bm,bm)*bm
    sorted_ids=torch.empty((cap,),device=x.device,dtype=torch.int32)
    reverse=torch.empty((r,),device=x.device,dtype=torch.int32)
    gx=torch.empty((cap,4096),device=x.device,dtype=torch.bfloat16)
    intermediate=torch.empty_like(gx);y=torch.empty_like(gx);out=torch.empty_like(x)
    _route_count[(32,c)](local_ids,counts,r,c,route_block,num_warps=tuning.get("route_warps",4))
    sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("expert_ctas",2 if bm==64 else 1)
    gather_sms=torch.cuda.get_device_properties(x.device).multi_processor_count*tuning.get("gather_ctas",8)
    if tuning.get("scatter_fusion",m < 8192):
        _pa_scatter_gather[(m+512,)](local_ids,counts,tiles,sorted_ids,reverse,x,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),r,c,cb,bm,route_block,normalize_input,num_warps=tuning.get("scatter_warps",4))
    else:
        _route_prefix[(1,)](counts,prefix,tiles,c,cb,bm,num_warps=tuning.get("prefix_warps",8))
        _route_scatter[(32,c)](local_ids,prefix,tiles,sorted_ids,reverse,r,c,bm,route_block,num_warps=tuning.get("route_warps",4))
        _gather_grouped[(gather_sms,)](x,sorted_ids,counts,tiles,gx,state.get("pre_expert_raw_w",state["post_expert_w"]),c,cb,bm,gather_sms,normalize_input,num_warps=tuning.get("gather_warps",4))
    jobs=torch.empty((cap//bm,2),device=x.device,dtype=torch.int32) if m>=8192 else None
    if m>=8192:_r26_sort_tiles[(1,)](tiles,jobs,tr.next_power_of_2(cap//bm),num_warps=8)
    partial=torch.empty((cap,32),device=x.device,dtype=torch.float32) if m>=8192 else None
    for first,a,key,dst in ((True,gx,'w13',intermediate),(False,intermediate,'w2',y)):
        nw=8192 if first else 4096;phase_bn=bn if first or bm<=128 else 2*bn;nn=2*bn if first else phase_bn
        ad=TensorDescriptor(a,[cap,4096],[4096,1],[bm,bk],NVMMASharedLayout(128,16))
        raw_bk=2*bk if m>=2048 else bk
        cd=TensorDescriptor(bank[key],[32*nw,512],[512,1],[nn,raw_bk//8],NVMMASharedLayout(raw_bk//2,32))
        sd=TensorDescriptor(bank[key+'_sf'],[64,32*nw*4],[32*nw*4,1],[raw_bk//64,nn*4],NVMMASharedLayout(0,8))
        if bm==256 and m<8192:
            _wide_grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,tuning.get("producer_regs",160),num_warps=warps,num_stages=stages)
        elif bm==256:
            if first:
                _cp378_r21_split_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,jobs,dst,state['post_expert_w'],partial,c,cb,first,bm,phase_bn,bk,sms,num_warps=4,num_stages=stages)
            else:
                _cp378_r21_split_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,jobs,dst,state['post_expert_w'],partial,c,cb,first,bm,phase_bn,bk,sms,num_warps=4,num_stages=stages)
        else:
            _grouped_gws[(sms,)](ad,cd,sd,bank[key+'_gs'],counts,tiles,dst,c,cb,first,bm,phase_bn,bk,sms,num_warps=warps,num_stages=stages)
    assert m>=8192
    return y,reverse,topk_weights,partial,out


@tr.jit
def _cp445_flags(Ids, Rank, Counts, M:tl.constexpr, B:tl.constexpr):
    r=tl.program_id(0)*B+tl.arange(0,B)
    slot=tl.arange(0,8)
    ids=tl.load(Ids+r[:,None]*8+slot[None,:],r[:,None]<M,other=255)
    live=tl.sum(((ids>=0)&(ids<32)).to(tl.int32),1)>0
    ranks=tl.cumsum(live.to(tl.int32),0)-1
    tl.store(Rank+r,tl.where(live,ranks,-1),r<M)
    tl.store(Counts+tl.program_id(0),tl.sum(live.to(tl.int32),0))

@tr.jit
def _cp445_finalize_partial(Y,Reverse,Weights,Partial,Out,Map,Total,BLOCK:tl.constexpr):
    t=tl.program_id(0);h=tl.arange(0,BLOCK);n=tl.arange(0,32)
    dst=tl.load(Map+t);count=tl.load(Total)
    if dst>=0:
        acc=tl.full((BLOCK,),0,tl.float32)
        for slot in range(8):
            row=tl.load(Reverse+t*8+slot)
            if row>=0:
                ss=tl.sum(tl.load(Partial+row*32+n),0)
                inv=tl.rsqrt(ss/4096+1.e-8)
                y=tl.load(Y+row*4096+h).to(tl.float32)
                w=tl.load(Weights+t*8+slot)
                acc+=w*inv*y
        tl.store(Out+dst*4096+h,acc.to(tl.bfloat16))
    # Fixed prefix GEMMs must see zeros beyond the dynamic live row count.
    # This region is disjoint from every compacted live-row store above.
    if t>=count:tl.store(Out+t*4096+h,tl.full((BLOCK,),0,tl.bfloat16))

@tr.jit
def _cp470_map(Rank,Counts,Map,Inverse,Total,M:tl.constexpr,B:tl.constexpr,CB:tl.constexpr):
    c=tl.arange(0,CB);n=tl.load(Counts+c,c<tl.cdiv(M,B),other=0)
    before=tl.sum(tl.where(c<tl.program_id(0),n,0),0);total=tl.sum(n,0)
    r=tl.program_id(0)*B+tl.arange(0,B);q=tl.load(Rank+r,r<M,other=-1)
    live=(q>=0)&(r<M);prefix=tl.cumsum(live.to(tl.int32),0)
    dst=tl.where(live,q+before,-1)
    permutation=tl.where(live,dst,total+r-before-prefix)
    tl.store(Map+r,dst,r<M)
    tl.store(Inverse+permutation,r,r<M)
    if tl.program_id(0)==0:tl.store(Total,total)

@tr.jit
def _cp470_zero_tail(Y,M:tl.constexpr,CAP:tl.constexpr,BLOCK:tl.constexpr):
    x=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    tl.store(Y+CAP*8192+x,tl.full((BLOCK,),0,tl.bfloat16),x<(M-CAP)*8192)

_CP470_BOUND_LIB=None
_CP470_BOUND_SOURCE='// CP495_inverse: conventional vector boundary with one barrier per reduction.\n// Coefficients stay in registers across persistent rows; BF16 storage points\n// remain explicit. This does not fuse a GEMM or change its throughput budget.\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\nstruct alignas(16) B8 { __nv_bfloat162 v[4]; };\n\n__device__ __forceinline__ B8 lb_masked(const __nv_bfloat16* p,int live) {\n  uint4 v;\n  asm volatile("{ .reg .pred p; setp.ne.s32 p,%5,0; mov.b32 %0,0; mov.b32 %1,0; mov.b32 %2,0; mov.b32 %3,0; @p ld.global.nc.v4.b32 {%0,%1,%2,%3},[%4]; }"\n    : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p),"r"(live):"memory");\n  B8 x;*reinterpret_cast<uint4*>(&x)=v;return x;\n}\n\nstruct alignas(16) F4 { float v[4]; };\n__device__ __forceinline__ B8 lb(const __nv_bfloat16* p) {\n  B8 x; *reinterpret_cast<uint4*>(&x)=*reinterpret_cast<const uint4*>(p); return x;\n}\n__device__ __forceinline__ F4 lf(const float* p) {\n  F4 x; *reinterpret_cast<uint4*>(&x)=*reinterpret_cast<const uint4*>(p); return x;\n}\n__device__ __forceinline__ void sb(__nv_bfloat16* p,const B8& x) {\n  *reinterpret_cast<uint4*>(p)=*reinterpret_cast<const uint4*>(&x);\n}\n__device__ __forceinline__ void sf(float* p,const F4& x) {\n  *reinterpret_cast<uint4*>(p)=*reinterpret_cast<const uint4*>(&x);\n}\ntemplate<int THREADS> __device__ __forceinline__ float sum(float x,float* sm) {\n  #pragma unroll\n  for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffff,x,d);\n  if((threadIdx.x&31)==0)sm[threadIdx.x>>5]=x;\n  __syncthreads();\n  const int lane=threadIdx.x&31;\n  x=lane<THREADS/32?sm[lane]:0.f;\n  #pragma unroll\n  for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffff,x,d);\n  return x;\n}\n\ntemplate<int TH,bool POST,bool KEEP> __global__ __launch_bounds__(TH,TH==512?2:1)\nvoid boundary(const __nv_bfloat16* __restrict__ b,const float* __restrict__ s,\n    __nv_bfloat16* __restrict__ o,float* __restrict__ ns,\n    const __nv_bfloat16* __restrict__ post,const __nv_bfloat16* __restrict__ pre,\n    const float* __restrict__ alpha,const float* __restrict__ beta,\n    int rows,float eps_post,float eps_pre,const int* row_map,const int* total_rows) {\n  constexpr int PACKS=8192/(TH*8);\n  __shared__ float sm[2*(TH/32)];\n  F4 ga[KEEP?PACKS:1][2],gb[KEEP?PACKS:1][2];\n  B8 pw[KEEP?PACKS:1],qw[POST&&KEEP?PACKS:1];\n  if constexpr(KEEP) {\n    #pragma unroll\n    for(int p=0;p<PACKS;p++) {\n      int col=(p*TH+threadIdx.x)*8;\n      ga[p][0]=lf(alpha+col);ga[p][1]=lf(alpha+col+4);\n      gb[p][0]=lf(beta+col);gb[p][1]=lf(beta+col+4);\n      pw[p]=lb(pre+col);if constexpr(POST)qw[p]=lb(post+col);\n    }\n  }\n  const int row=blockIdx.x;\n  if(row<rows) {\n    const int target_row=__ldg(row_map+row);\n    if(row>=__ldg(total_rows)) {\n      // Every input to this branch is exactly zero by the fresh route census.\n      // Do not read the unused BF16 GEMM tail, which may be uninitialized.\n      F4 stream[PACKS][2];float ss=0.f;\n      #pragma unroll\n      for(int p=0;p<PACKS;p++) {\n        int col=(p*TH+threadIdx.x)*8;size_t off=size_t(target_row)*8192+col;\n        #pragma unroll\n        for(int h=0;h<2;h++) {\n          F4 a=lf(alpha+col+h*4);stream[p][h]=lf(s+off+h*4);\n          #pragma unroll\n          for(int j=0;j<4;j++) {\n            float value=__fadd_rn(__fmul_rn(a.v[j],stream[p][h].v[j]),0.f);\n            stream[p][h].v[j]=value;ss=fmaf(value,value,ss);\n          }\n          sf(ns+off+h*4,stream[p][h]);\n        }\n      }\n      float r=rsqrtf(sum<TH>(ss,sm)*(1.f/8192)+eps_pre);\n      #pragma unroll\n      for(int p=0;p<PACKS;p++) {\n        int col=(p*TH+threadIdx.x)*8;B8 w=lb(pre+col),out;\n        #pragma unroll\n        for(int q=0;q<4;q++) {\n          float2 wf=__bfloat1622float2(w.v[q]);int h=q/2,j=(q%2)*2;\n          out.v[q]=__floats2bfloat162_rn((stream[p][h].v[j]*r)*wf.x,(stream[p][h].v[j+1]*r)*wf.y);\n        }\n        sb(o+size_t(target_row)*8192+col,out);\n      }\n      return;\n    }\n\n    B8 x[PACKS];F4 stream[PACKS][2];float total=0.f;\n    #pragma unroll\n    for(int p=0;p<PACKS;p++) {\n      int col=(p*TH+threadIdx.x)*8;size_t off=size_t(row)*8192+col;\n      x[p]=lb(b+off);\n      if constexpr(POST) {\n        B8 w;if constexpr(KEEP)w=qw[p];else w=lb(post+col);\n        #pragma unroll\n        for(int q=0;q<4;q++)x[p].v[q]=__hmul2(x[p].v[q],w.v[q]);\n      }\n      #pragma unroll\n      for(int q=0;q<4;q++) {\n        float2 v=__bfloat1622float2(x[p].v[q]);\n        total=fmaf(v.x,v.x,total);total=fmaf(v.y,v.y,total);\n      }\n    }\n    float inv=rsqrtf(sum<TH>(total,sm)*(1.f/8192)+eps_post);\n    asm volatile("" : "+f"(inv) :: "memory");\n    float pre_total=0.f;\n    #pragma unroll\n    for(int p=0;p<PACKS;p++) {\n      int col=(p*TH+threadIdx.x)*8;size_t off=size_t(target_row)*8192+col;\n      stream[p][0]=lf(s+off);stream[p][1]=lf(s+off+4);\n      F4 a[2],bt[2];\n      #pragma unroll\n      for(int h=0;h<2;h++) {\n        if constexpr(KEEP){a[h]=ga[p][h];bt[h]=gb[p][h];}\n        else {a[h]=lf(alpha+col+h*4);bt[h]=lf(beta+col+h*4);}\n      }\n      #pragma unroll\n      for(int q=0;q<4;q++) {\n        float2 v=__bfloat1622float2(x[p].v[q]);\n        v=__bfloat1622float2(__floats2bfloat162_rn(v.x*inv,v.y*inv));\n        int h=q/2,l=(q%2)*2;\n        // Retain separate FP32 products at the residual storage boundary.\n        float sx=__fadd_rn(__fmul_rn(a[h].v[l],stream[p][h].v[l]),__fmul_rn(bt[h].v[l],v.x));\n        float sy=__fadd_rn(__fmul_rn(a[h].v[l+1],stream[p][h].v[l+1]),__fmul_rn(bt[h].v[l+1],v.y));\n        stream[p][h].v[l]=sx;stream[p][h].v[l+1]=sy;\n        pre_total=fmaf(sx,sx,pre_total);pre_total=fmaf(sy,sy,pre_total);\n      }\n      sf(ns+off,stream[p][0]);sf(ns+off+4,stream[p][1]);\n    }\n    float r=rsqrtf(sum<TH>(pre_total,sm+TH/32)*(1.f/8192)+eps_pre);\n    asm volatile("" : "+f"(r) :: "memory");\n    #pragma unroll\n    for(int p=0;p<PACKS;p++) {\n      int col=(p*TH+threadIdx.x)*8;B8 w,out;\n      if constexpr(KEEP)w=pw[p];else w=lb(pre+col);\n      #pragma unroll\n      for(int q=0;q<4;q++) {\n        float2 wf=__bfloat1622float2(w.v[q]);int h=q/2,l=(q%2)*2;\n        out.v[q]=__floats2bfloat162_rn((stream[p][h].v[l]*r)*wf.x,(stream[p][h].v[l+1]*r)*wf.y);\n      }\n      sb(o+size_t(target_row)*8192+col,out);\n    }\n    // Separate scratch regions and the next reduction protect reuse.\n  }\n}\n\nextern "C" int run(const void* b,const void* s,void* o,void* ns,\n    const void* post,const void* pre,const void* a,const void* beta,\n    int rows,int threads,int keep,int scale,int grid,float pe,float re,void* stream,const void* row_map,const void* total_rows) {\n  #define LAUNCH(T,P,K) boundary<T,P,K><<<grid,T,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)b,(const float*)s,(__nv_bfloat16*)o,(float*)ns,(const __nv_bfloat16*)post,(const __nv_bfloat16*)pre,(const float*)a,(const float*)beta,rows,pe,re,(const int*)row_map,(const int*)total_rows)\n  #define SEL(T) LAUNCH(T,true,false);\n  if(threads==512){SEL(512)}else return 1;\n  return int(cudaGetLastError());\n}\n'

def _cp470_bound_module():
    global _CP470_BOUND_LIB
    if _CP470_BOUND_LIB is None:
        _CP470_BOUND_LIB = _cp478_extension(_CP470_BOUND_SOURCE, _CP478_INDIRECT_BINDING)
    return _CP470_BOUND_LIB

_CP470_COND_LIB=None
_CP470_COND_SOURCE='// CP454: select a shape-only dense plan from a fresh device live-row count.\n// CUDA owns the body graphs. No tensor value is copied to the host.\n#include <cuda_runtime.h>\n#include <stdint.h>\n#include <new>\n\nstruct Caps { int count; int rows[32]; };\nstruct Builder { cudaStream_t side; cudaGraph_t* bodies; int count; };\nstatic thread_local int last_stage=0;\n__global__ void select_rows(const int* total, cudaGraphConditionalHandle handle, Caps caps) {\n  const int n=*total;\n  unsigned which=0;\n  if(n>0) {\n    which=1;\n    while(which<unsigned(caps.count) && n>caps.rows[which-1])++which;\n  }\n  cudaGraphSetConditional(handle,which);\n}\n\nextern "C" int begin(const void* total,const int* capacities,int count,void* main_stream,void* side_stream,void** result) {\n  *result=nullptr;last_stage=0;\n  if(count<1||count>32)return int(cudaErrorInvalidValue);\n  cudaStream_t main=(cudaStream_t)main_stream,side=(cudaStream_t)side_stream;\n  cudaStreamCaptureStatus status; cudaGraph_t graph;\n  const cudaGraphNode_t* deps=nullptr;size_t dep_count=0;\n  #define CHECK(stage,expr) do{auto err=(expr);if(err!=cudaSuccess){last_stage=stage;return int(err);}}while(0)\n  CHECK(1,cudaStreamGetCaptureInfo(main,&status,nullptr,&graph,&deps,nullptr,&dep_count));\n  if(status!=cudaStreamCaptureStatusActive)return -1;\n  cudaGraphConditionalHandle handle;\n  CHECK(2,cudaGraphConditionalHandleCreate(&handle,graph,0,0));\n  Caps caps{};caps.count=count;for(int i=0;i<count;i++)caps.rows[i]=capacities[i];\n  select_rows<<<1,1,0,main>>>((const int*)total,handle,caps);\n  CHECK(3,cudaGetLastError());\n  CHECK(4,cudaStreamGetCaptureInfo(main,&status,nullptr,&graph,&deps,nullptr,&dep_count));\n  cudaGraphNodeParams p{};p.type=cudaGraphNodeTypeConditional;\n  p.conditional.handle=handle;p.conditional.type=cudaGraphCondTypeSwitch;p.conditional.size=count+1;\n  cudaGraphNode_t node;\n  CHECK(5,cudaGraphAddNode(&node,graph,deps,nullptr,dep_count,&p));\n  CHECK(6,cudaStreamUpdateCaptureDependencies(main,&node,nullptr,1,cudaStreamSetCaptureDependencies));\n  *result=new Builder{side,p.conditional.phGraph_out,count+1};\n  return 0;\n}\nextern "C" int body_begin(void* context,int index) {\n  auto* b=(Builder*)context;if(index<0||index>=b->count)return int(cudaErrorInvalidValue);\n  last_stage=7;\n  return int(cudaStreamBeginCaptureToGraph(b->side,b->bodies[index],nullptr,nullptr,0,cudaStreamCaptureModeRelaxed));\n}\nextern "C" int body_end(void* context) {\n  auto* b=(Builder*)context;cudaGraph_t graph;last_stage=8;\n  return int(cudaStreamEndCapture(b->side,&graph));\n}\nextern "C" void finish(void* context) {delete(Builder*)context;}\nextern "C" int error_stage(){return last_stage;}\nextern "C" const char* error_string(int code){return cudaGetErrorString(cudaError_t(code));}\n'

class _CP470ConditionalFooter:
    def __init__(self, module):
        self.lib = module
    def check(self, code):
        if code:
            raise RuntimeError(f'conditional plan stage {self.lib.error_stage()}: {code} {self.lib.error_string(code)}')
    def capture(self, total, capacities, main, side, call):
        code, context = self.lib.begin(total.data_ptr(), capacities, main.cuda_stream, side.cuda_stream)
        if code == -1:
            call(capacities[-1])
            return
        self.check(code)
        try:
            for index, cap in enumerate([0] + capacities):
                self.check(self.lib.body_begin(context, index))
                with torch.cuda.stream(side):
                    call(cap)
                self.check(self.lib.body_end(context))
        finally:
            self.lib.finish(context)

def _cp470_cond_module():
    global _CP470_COND_LIB
    if _CP470_COND_LIB is None:
        module = _cp478_extension(_CP470_COND_SOURCE, _CP478_CONDITIONAL_BINDING)
        _CP470_COND_LIB = _CP470ConditionalFooter(module)
    return _CP470_COND_LIB

def _cp470_capacities(m):
    # At least256 saved rows pays for a compact branch; larger counts use the
    # complete original footer.128-row quantization, bounded to32branches.
    step=max(128,((m+240*128-1)//(240*128))*128)
    first=min(m,((m*7//8+step-1)//step)*step)
    return list(range(first,m-255,step))+[m]


def _cp470_expert_prefix(x,weights,ids,state,tune):
    m=x.shape[0];b=128;c=tr.cdiv(m,b)
    rank=torch.empty((m,),device=x.device,dtype=torch.int32)
    counts=torch.empty((c,),device=x.device,dtype=torch.int32)
    row_map=torch.empty_like(rank);inverse=torch.empty_like(rank)
    total=torch.empty((1,),device=x.device,dtype=torch.int32)
    _cp445_flags[(c,)](ids,rank,counts,m,b,num_warps=4)
    _cp470_map[(c,)](rank,counts,row_map,inverse,total,m,b,tr.next_power_of_2(c),num_warps=4)
    call=_cp470_ready_prefix if tune.get('ready_tails',False) else _cp470_base_prefix
    pending=call(x,weights,ids,state,normalize_input=True,tuning=tune)
    return pending,row_map,inverse,total

def _cp470_footer(pending,row_map,inverse,total,state,tune,stream):
    y,reverse,weights,partial,x=pending
    m=x.shape[0];k=4096;n=8192;caps=_cp470_capacities(m);name='unpooler'
    w=state['dense'][name];f=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
    out=torch.empty_like(f);ns=torch.empty_like(stream)
    config=_DENSE_LT_PLANS['large'][name];plans=state['dense_lt_plans']
    for cap in caps:
        key=(name,cap)
        if key not in plans:
            swap,transposed,algo=config
            try:plans[key]=_dense_lt_module().Plan(cap,n,k,swap,transposed,False,64*1024*1024,0,list(algo))
            except RuntimeError:plans[key]=None
    workspace=torch.empty(64*1024*1024,device=x.device,dtype=torch.uint8)
    weight=state['dense_lt_transposed'][name] if config[1] else w
    op=state['ffn_boundary'];op._ensure_cached_weights(torch.bfloat16)
    standard=_boundary_module(tune.get('ffn_threads',512),tune.get('ffn_prefetch',False),tune.get('ffn_pdl',True))
    def product(cap):
        if cap==m:
            _finalize_partial[(m,)](y,reverse,weights,partial,x,4096,num_warps=tune.get('final_warps',4))
        elif cap:
            _cp445_finalize_partial[(m,)](y,reverse,weights,partial,x,row_map,total,4096,num_warps=4)
        if cap:
            plan=plans[(name,cap)]
            if plan is None:f[:cap].copy_(_gemm(x[:cap],w))
            else:plan.run(weight,x[:cap],f[:cap],workspace,0,0.)
        if cap==0:
            _cp470_zero_tail[(tr.cdiv(m*8192,4096),)](f,m,0,4096,num_warps=4)
        if cap==m or cap==0:
            standard.run_scale(f,stream,out,ns,None,op._cc_post_weight,op._cc_pre_weight,
                op._cc_alpha,op._cc_beta,op._post_norm.eps,op._pre_norm.eps,False)
        else:
            vals=(f,stream,out,ns,op._cc_post_weight,op._cc_pre_weight,op._cc_alpha,op._cc_beta)
            code=_cp470_bound_module().run(*[v.data_ptr() for v in vals],m,512,0,1,m,
                op._post_norm.eps,op._pre_norm.eps,torch.cuda.current_stream().cuda_stream,
                inverse.data_ptr(),total.data_ptr())
            if code:raise RuntimeError('CP470 boundary launch error '+str(code))
    _cp470_cond_module().capture(total,caps,torch.cuda.current_stream(),state['cp470_stream'],product)
    return out,ns

_cp470_previous_prepare=prepare
def prepare(weights):
    _cp470_bound_module();_cp470_cond_module()
    state=_cp470_previous_prepare(weights);state['cp470_stream']=torch.cuda.Stream()
    return state

_cp470_previous_kernel=kernel_fn
def kernel_fn(data, state):
    if data["config"]["tokens"]<8192 or torch.cuda.get_device_capability(data["attn_input"].device)[0]!=9:
        return _cp470_previous_kernel(data,state)
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    tune = _config(tokens, cfg["window"], data["page_table"].shape[1] * cfg["page_size"])
    # Attention: MuseSpark1xAttention.forward.
    qkv = _dense_gemm(data["attn_input"], state, "qkv_gate")
    q = (_qk_cache_vec if cfg["rope_theta"] else _qk_cache)(qkv, data, state, rows=tune.get("qk_rows",32), warps=tune.get("qk_warps",4))
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    attn_table=data["page_table"]
    if window==0 and length>8 and tokens>=2048 and tune.get("contiguous_kv",True):
        size=attn_table.shape[1]*cfg["page_size"]
        ck=torch.empty((batch,size,hkv,d),device=k_cache.device,dtype=FP8)
        cv=torch.empty_like(ck)
        gather_block=tune.get("cache_block",1024)
        _gather_cache[(batch,tr.cdiv(size*128,gather_block))](k_cache.view(torch.uint8),v_cache.view(torch.uint8),attn_table,data["cache_seqlens"],ck.view(torch.uint8),cv.view(torch.uint8),size,cfg["page_size"],attn_table.shape[1],gather_block,num_warps=tune.get("cache_warps",4))
        k_cache,v_cache,attn_table=ck,cv,None
    out = _patched_fa3_dispatch(
        q=q.view(tokens, hq, d),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=attn_table,
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        num_splits=tune.get("num_splits",0), pack_gqa=tune.get("pack_gqa",None),
        sm_margin=tune.get("sm_margin",0),
        gate=gate if state["o_norm_gate"]._use_o_norm and state["o_norm_gate"]._use_o_gate and not state["o_norm_gate"]._o_norm.has_weight else None,
        **descale,
    )
    if isinstance(out, tuple) and out[0] is None:
        o = out[1]
    else:
        if isinstance(out, tuple):
            out = out[0]
        o = _norm_gate_tuned(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, state, tune)
    attn_output = _dense_gemm(o, state, "o")  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = _boundary_tuned(state["attn_boundary"], tune, "attn",
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    # The router and routing run on a side stream, overlapping the pooler on the main one.
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    if tune.get("serial_router",False): side_stream=main_stream
    side_stream.wait_stream(main_stream)
    if not tune.get("router_first",False):
        expert_input = _dense_gemm(ffn_input, state, "pooler")
    with torch.cuda.stream(side_stream):
        if split_router and tokens < 8192:
            pair = torch.mm(ffn_input, state["router_pair_t"], out_dtype=torch.float32)
            hi,lo = pair[:,:256],pair[:,256:]
            topk_weights, topk_ids, local_ids = _routing_pair(
                hi, lo, state["router_bias"], data["local_start"], rows=tune.get("routing_rows",4))
        else:
            if split_router:
                logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
                logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
            else:
                logits = F.linear(router_input, state["router"])
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
            local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
    if tune.get("router_first",False):
        expert_input = _dense_gemm(ffn_input, state, "pooler")
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids, local_ids):
            tensor.record_stream(main_stream)
    # all-reduce: identity
    pending,row_map,inverse,row_count = _cp470_expert_prefix(expert_input,topk_weights,local_ids,state,tune)
    next_attn_input,stream = _cp470_footer(pending,row_map,inverse,row_count,state,tune,stream)
    return next_attn_input,stream,topk_ids



# PA75 complete expert phase; one native weight bank.
_PA75_CUDA='#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n\nnamespace pa70b {\nusing u64=unsigned long long;\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned a){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(a):"memory");}\n__device__ __forceinline__ void expect(unsigned a,int n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void waitbar(unsigned a,int phase){unsigned x;do{asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;selp.u32 %0,1,0,p;}":"=r"(x):"r"(a),"r"(phase):"memory");}while(!x);}\n__device__ __forceinline__ void copy2(unsigned dst,const CUtensorMap* map,int k,int row,unsigned bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar):"memory");}\n__device__ __forceinline__ void bulk(unsigned dst,const void* src,int bytes,unsigned bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}\n__device__ __forceinline__ u64 desc(unsigned a){return u64((a&0x3ffff)>>4)|(u64(1)<<16)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void decode(unsigned w,unsigned sf,unsigned* a){\n asm volatile("{.reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;"\n "prmt.b32 s,%5,0,0x4140;mad.lo.u32 s,s,16,0x60006000;"\n "prmt.b32 sl,s,s,0x1010;prmt.b32 sh,s,s,0x3232;"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,4;and.b32 a1,a1,0x81c081c0;"\n "shl.b32 a2,%4,6;and.b32 a2,a2,0x81c081c0;shr.u32 t0,%4,6;shl.b32 t1,%4,2;"\n "and.b32 t0,t0,0x01000100;lop3.b32 a3,t1,0x80c080c0,t0,0xea;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(w),"r"(sf));\n}\ntemplate<int N,int WAIT>__device__ __forceinline__ void group(float*,const unsigned(&)[4][4],u64);\ntemplate<>__device__ __forceinline__ void group<16,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%25,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},%26,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},%27,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<16,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%25,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},%26,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},%27,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<32,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%32,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%33,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},%34,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},%35,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<32,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%32,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%33,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},%34,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},%35,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<64,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%48,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},%49,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},%50,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},%51,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<64,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%48,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},%49,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},%50,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},%51,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<128,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%80,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},%81,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},%82,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},%83,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<128,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%80,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},%81,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},%82,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},%83,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<256,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%144,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},%145,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%136,%137,%138,%139},%146,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%140,%141,%142,%143},%147,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<256,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%144,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},%145,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%136,%137,%138,%139},%146,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%140,%141,%142,%143},%147,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\n__device__ __forceinline__ void retain(const unsigned(&a)[4][4]) {\n asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]):"memory");\n}\n}\n\nnamespace pa70b {\nstruct Job { int row, slab, valid, half, expert, reserved0, reserved1, reserved2; };\nstruct Sync { u64 full[4],empty[4]; int job; };\nstruct Args { const unsigned char*code;const unsigned char*scale;const float*global;\n const Job*jobs;int count,slabs,ld;const int*count_ptr;__nv_bfloat16*out;u64*trace; };\n__device__ __forceinline__ u64 timer(){u64 t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t));return t;}\n__device__ __forceinline__ unsigned smid(){unsigned t;asm volatile("mov.u32 %0,%%smid;":"=r"(t));return t;}\n__device__ __forceinline__ void init_n(unsigned a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void arrive(unsigned a){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(a):"memory");}\n__device__ __forceinline__ void wait_uniform(unsigned a,int phase){asm volatile("{.reg .pred p;W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra.uni W;}"::"r"(a),"r"(phase):"memory");}\n__device__ __forceinline__ void cluster_sync(){asm volatile("barrier.cluster.arrive.release.aligned;barrier.cluster.wait.acquire.aligned;":::"memory");}\ntemplate<int CL>__device__ __forceinline__ void copy_mc(unsigned dst,const CUtensorMap*map,int k,int row,unsigned bar){\n asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0],[%1,{%2,%3}],[%4],%5;"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar),"h"((unsigned short)((1<<CL)-1)):"memory");\n}\ntemplate<int N,int CW>struct Layout {\n static constexpr int AB=N*128,WB=CW*2048,SB=CW*256,STEP=(AB+WB+SB+1023)/1024*1024;\n static constexpr int BYTES=4*STEP+1024;\n};\ntemplate<bool MC,int CW>__device__ __forceinline__ void release(Sync*s,int slot,int tid){\n if constexpr(MC){if(tid<4/CW){unsigned a;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(a):"r"(sa(s->empty+slot)),"r"(tid));asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];"::"r"(a):"memory");}}\n else if(tid==0)arrive(sa(s->empty+slot));\n}\n__device__ __forceinline__ bool leader(){unsigned r;\n asm volatile("{.reg .pred p;elect.sync _|p,0xffffffff;selp.u32 %0,1,0,p;}":"=r"(r));\n return r!=0;\n}\ntemplate<int N,int CW,bool MC>__device__ __forceinline__ void issue(\n unsigned char*sm,Sync*s,const CUtensorMap*map,Args a,Job job,int slice,int k){\n if(leader()){\n using L=Layout<N,CW>;int st=k&3;\n if(k>=4)wait_uniform(sa(s->empty+st),((k>>2)-1)&1);\n unsigned base=sa(sm+st*L::STEP),bar=sa(s->full+st);\n expect(bar,L::AB+L::WB+L::SB);\n if constexpr(MC)copy_mc<4/CW>(base+slice*(N/4)*128,map,k*64,job.row+slice*(N/4),bar);\n else copy2(base,map,k*64,job.row,bar);\n bulk(base+L::AB,a.code+size_t(job.slab)*64*8192+slice*2048+size_t(k)*8192,L::WB,bar);\n bulk(base+L::AB+L::WB,a.scale+size_t(job.slab)*64*1024+slice*256+size_t(k)*1024,L::SB,bar);\n }\n}\ntemplate<int N,int CW,bool MC,int PIPE,int P>__device__ __forceinline__ void step(\n unsigned char*sm,Sync*s,int k,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][4][4]){\n using L=Layout<N,CW>;int st=k&3;\n wait_uniform(sa(s->full+st),(k>>2)&1);\n unsigned base=sa(sm+st*L::STEP),rc=base+L::AB+wg*2048+tid*16;\n unsigned rs=base+L::AB+L::WB+wg*256+(tid>>2)*8;\n uint4 raw;uint2 sf;\n asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(raw.x),"=r"(raw.y),"=r"(raw.z),"=r"(raw.w):"r"(rc):"memory");\n asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(sf.x),"=r"(sf.y):"r"(rs):"memory");\n #pragma unroll\n for(int q=0;q<4;q++){\n  unsigned w=q==0?raw.x:q==1?raw.y:q==2?raw.z:raw.w;\n  unsigned f=(q<2?sf.x:sf.y)>>(16*(q&1));decode(w,f,bank[P][q]);\n }\n group<N,PIPE>(acc,bank[P],desc(base));\n if constexpr(PIPE){retain(bank[P^1]);if(k)release<MC,CW>(s,(k-1)&3,tid);}\n else release<MC,CW>(s,st,tid);\n}\ntemplate<int N,int CW,bool MC,int PIPE,bool FIRST>__global__ __maxnreg__(N==256?(MC?192:200):N==128?(MC?128:136):N==64?112:96)\nvoid stream(const __grid_constant__ CUtensorMap map,Args a){\n extern __shared__ __align__(1024) unsigned char sm[];\n using L=Layout<N,CW>;Sync*s=reinterpret_cast<Sync*>(sm+4*L::STEP);\n int tid=threadIdx.x&127,role=__shfl_sync(0xffffffff,threadIdx.x/128,0);\n constexpr int CL=N>32?4/CW:1;\n int rank=N>32?blockIdx.x%CL:0;\n if(threadIdx.x<4){init(sa(s->full+threadIdx.x));init_n(sa(s->empty+threadIdx.x),MC?4:CW);}\n asm volatile("fence.mbarrier_init.release.cluster;":::"memory");__syncthreads();\n if constexpr(MC)cluster_sync();\n int count=(a.count_ptr?*a.count_ptr:a.count)*(N<=32?2:1);\n for(int cursor=blockIdx.x/CL;;cursor+=gridDim.x/CL){\n  int ji=cursor;\n  if constexpr(N<=32){\n   // count_ptr refers to {fresh_count, fresh_queue_counter}; reset is in graph.\n   if(a.count_ptr){\n    if(threadIdx.x==0)s->job=atomicAdd(const_cast<int*>(a.count_ptr)+1,1);\n    __syncthreads();ji=s->job;\n   }\n  }\n  if(ji>=count)break;\n  Job j{};int source_job=N<=32?ji/2:ji;j.row=a.jobs[source_job].row;j.slab=a.jobs[source_job].slab;if constexpr(N<=32)j.half=a.jobs[source_job].half;int slice=N>32?rank*CW:j.half*2+(ji&1);\n  // Publish entry stamps immediately: do not carry four timestamp registers\n  // across the MMA loop and accidentally block cold-CTA admission.\n  if(a.trace && tid==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+role*8;\n   t[0]=timer();t[3]=clock64();t[5]=smid();t[6]=blockIdx.x;t[7]=ji;\n  }\n  // The extra trace record describes the inline supply span, not another WG.\n  if(a.trace && threadIdx.x==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+CW*8;\n   t[0]=timer();t[3]=clock64();t[5]=smid();t[6]=blockIdx.x;t[7]=ji;t[1]=0;\n  }\n  if(threadIdx.x<32){\n   #pragma unroll\n   for(int k=0;k<3;k++)issue<N,CW,MC>(sm,s,&map,a,j,slice,k);\n  }\n  u64 loopend=0;\n  {\n   float acc[N/2]={};unsigned bank[2][4][4]={};\n   #pragma unroll 1\n   for(int k=0;k<60;k+=2){\n    step<N,CW,MC,PIPE,0>(sm,s,k,role,tid,acc,bank);\n    if(threadIdx.x<32)issue<N,CW,MC>(sm,s,&map,a,j,slice,k+3);\n    step<N,CW,MC,PIPE,1>(sm,s,k+1,role,tid,acc,bank);\n    if(threadIdx.x<32)issue<N,CW,MC>(sm,s,&map,a,j,slice,k+4);\n   }\n   // Fixed drain: remove copy-range predicates and final-supply stamps from\n   // every inner-loop iteration. Bank parity remains static across the tail.\n   step<N,CW,MC,PIPE,0>(sm,s,60,role,tid,acc,bank);\n   if(threadIdx.x<32){\n    issue<N,CW,MC>(sm,s,&map,a,j,slice,63);\n    if(a.trace && threadIdx.x==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+CW*8;t[2]=timer();t[4]=clock64();}\n   }\n   step<N,CW,MC,PIPE,1>(sm,s,61,role,tid,acc,bank);\n   step<N,CW,MC,PIPE,0>(sm,s,62,role,tid,acc,bank);\n   step<N,CW,MC,PIPE,1>(sm,s,63,role,tid,acc,bank);\n   asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n   if constexpr(PIPE)release<MC,CW>(s,3,tid);\n   loopend=timer();\n   asm volatile("":::"memory");const volatile Job*late=a.jobs+source_job;j.valid=late->valid;j.expert=late->expert;\n   // Both cold WGs must retire before either overwrites the activation ring.\n   asm volatile("bar.sync 2,%0;"::"n"(CW*128):"memory");\n   __nv_bfloat16*epi=reinterpret_cast<__nv_bfloat16*>(sm)+role*N*64;\n   int lane=tid&31,warp=tid>>5;\n   float gs=a.global[j.expert]*2251799813685248.f;\n   #pragma unroll\n   for(int q=0;q<N/2;q+=4){\n    int row=8*(q/4)+2*(lane&3),wr=warp*16+(lane>>2);\n    #pragma unroll\n    for(int p=0;p<2;p++){\n     if constexpr(FIRST){\n      // Keep each rounded SwiGLU result in one short PTX lifetime. Unrolled\n      // C++ reciprocal expressions hoist 64 independent temporaries to 255 regs.\n      unsigned dst=sa(epi+(row+p)*32+(wr/16)*8+wr%8);\n      asm volatile("{.reg .f32 g,u,z; .reg .b16 h; .reg .b32 b;"\n       "mul.f32 g,%0,%2;cvt.rn.bf16.f32 h,g;mov.b32 b,{0,h};mov.b32 g,b;"\n       "mul.f32 u,%1,%2;cvt.rn.bf16.f32 h,u;mov.b32 b,{0,h};mov.b32 u,b;"\n       "mul.f32 z,g,0fBFB8AA3B;ex2.approx.ftz.f32 z,z;add.f32 z,z,0f3F800000;"\n       "rcp.approx.ftz.f32 z,z;mul.f32 g,g,z;mul.f32 g,g,u;"\n       "cvt.rn.bf16.f32 h,g;st.shared.b16 [%3],h;}"\n       ::"f"(acc[q+p]),"f"(acc[q+2+p]),"f"(gs),"r"(dst):"memory");\n     }else{\n      epi[(row+p)*64+wr]=__float2bfloat16_rn(acc[q+p]*gs);\n      epi[(row+p)*64+wr+8]=__float2bfloat16_rn(acc[q+2+p]*gs);\n     }\n    }\n   }\n   asm volatile("bar.sync 2,%0;"::"n"(CW*128):"memory");\n   constexpr int COLS=FIRST?32:64;\n   for(int v=tid;v<N*COLS/8;v+=128){int row=v/(COLS/8),col=v%(COLS/8)*8;\n    if(row<j.valid){int chan=(j.slab%a.slabs)*(FIRST?128:256)+(slice+role)*COLS;\n     *reinterpret_cast<uint4*>(a.out+size_t(j.row+row)*a.ld+chan+col)=*reinterpret_cast<const uint4*>(epi+row*COLS+col);\n    }\n   }\n  }\n  u64 end=timer(),cend=clock64();\n  if(a.trace && tid==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+role*8;\n   t[1]=loopend;t[2]=end;t[4]=cend;\n  }\n  __syncthreads();\n  // Do not reuse DSMEM/ring storage until all remote consumers have released it.\n  if constexpr(MC)cluster_sync();\n }\n}\n} // namespace pa70b\nnamespace pa70b_api {\nusing namespace pa70b;\n#define CK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA %d %s\\n",__LINE__,cudaGetErrorString(e));abort();}}while(0)\n#define DK(x) do{auto e=(x);if(e!=CUDA_SUCCESS){fprintf(stderr,"DRIVER %d %d\\n",__LINE__,int(e));abort();}}while(0)\nstruct Info {int regs,shared,local,active_blocks,active_clusters,threads;};\ntemplate<int N,int CW,bool MC,int PIPE,bool FIRST>void launch(Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,bool query){\n auto f=stream<N,CW,MC,PIPE,FIRST>;constexpr int bytes=Layout<N,CW>::BYTES,threads=CW*128;\n CK(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));\n CK(cudaFuncSetAttribute(f,cudaFuncAttributePreferredSharedMemoryCarveout,100));\n cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=bytes;cfg.stream=st;\n cudaLaunchAttribute at[1];if constexpr(MC){at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim={4/CW,1,1};cfg.attrs=at;cfg.numAttrs=1;}\n if(query){cudaFuncAttributes fa;CK(cudaFuncGetAttributes(&fa,f));int blocks,clusters=0;CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,threads,bytes));if constexpr(MC)CK(cudaOccupancyMaxActiveClusters(&clusters,f,&cfg));*info={fa.numRegs,bytes+int(fa.sharedSizeBytes),int(fa.localSizeBytes),blocks,clusters,threads};return;}\n CUtensorMap map;uint64_t dims[2]={4096,uint64_t(rows)},strides[1]={8192};uint32_t box[2]={64,N/(MC?4/CW:1)},es[2]={1,1};\n DK(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<__nv_bfloat16*>(x),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n CK(cudaLaunchKernelEx(&cfg,f,map,a));\n}\ntemplate<int N,bool FIRST>void choose(bool mc,int pipe,Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,bool query){\n if constexpr(N<=32){if(pipe)launch<N,1,false,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,1,false,0,FIRST>(a,x,rows,grid,st,info,query);}\n else{if(mc){if(pipe)launch<N,2,true,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,true,0,FIRST>(a,x,rows,grid,st,info,query);}else{if(pipe)launch<N,2,false,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,false,0,FIRST>(a,x,rows,grid,st,info,query);}}\n}\nextern "C" void pa70b_run(int n,int first,int mc,int pipe,Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,int query){\n #define CASE(N) case N:if(first)choose<N,true>(mc,pipe,a,x,rows,grid,st,info,query);else choose<N,false>(mc,pipe,a,x,rows,grid,st,info,query);break;\n switch(n){CASE(64) CASE(128) CASE(256) default:abort();}\n #undef CASE\n}\n}\n#undef CK\n#undef DK\n\nnamespace pa68 {\nusing u64=unsigned long long;\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned a){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(a):"memory");}\n__device__ __forceinline__ void expect(unsigned a,int n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void waitbar(unsigned a,int phase){unsigned x;do{asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;selp.u32 %0,1,0,p;}":"=r"(x):"r"(a),"r"(phase):"memory");}while(!x);}\n__device__ __forceinline__ void copy2(unsigned dst,const CUtensorMap* map,int k,int row,unsigned bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar):"memory");}\n__device__ __forceinline__ void bulk(unsigned dst,const void* src,int bytes,unsigned bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}\n__device__ __forceinline__ u64 desc(unsigned a){return u64((a&0x3ffff)>>4)|(u64(1)<<16)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void decode(unsigned w,unsigned sf,unsigned* a){\n asm volatile("{.reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;"\n "prmt.b32 s,%5,0,0x4140;mad.lo.u32 s,s,16,0x60006000;"\n "prmt.b32 sl,s,s,0x1010;prmt.b32 sh,s,s,0x3232;"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,4;and.b32 a1,a1,0x81c081c0;"\n "shl.b32 a2,%4,6;and.b32 a2,a2,0x81c081c0;shr.u32 t0,%4,6;shl.b32 t1,%4,2;"\n "and.b32 t0,t0,0x01000100;lop3.b32 a3,t1,0x80c080c0,t0,0xea;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(w),"r"(sf));\n}\ntemplate<int N,int WAIT>__device__ __forceinline__ void group(float*,const unsigned(&)[4][4],u64);\ntemplate<>__device__ __forceinline__ void group<16,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%25,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},%26,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},%27,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<16,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%25,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},%26,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},%27,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<32,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%32,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%33,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},%34,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},%35,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<32,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%32,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%33,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},%34,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},%35,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<64,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%48,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},%49,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},%50,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},%51,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<64,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%48,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},%49,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},%50,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},%51,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<128,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%80,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},%81,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},%82,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},%83,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<128,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%80,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},%81,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},%82,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},%83,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<256,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%144,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},%145,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%136,%137,%138,%139},%146,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%140,%141,%142,%143},%147,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<256,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%144,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},%145,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%136,%137,%138,%139},%146,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%140,%141,%142,%143},%147,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\n__device__ __forceinline__ void retain(const unsigned(&a)[4][4]) {\n asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]):"memory");\n}\n\ntemplate<int N,int WAIT>__device__ __forceinline__ void subgroup(float*,const unsigned(&)[4],u64);\ntemplate<>__device__ __forceinline__ void subgroup<16,0>(float*d,const unsigned(&a)[4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%12,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void subgroup<16,1>(float*d,const unsigned(&a)[4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%12,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void subgroup<32,0>(float*d,const unsigned(&a)[4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%20,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void subgroup<32,1>(float*d,const unsigned(&a)[4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%20,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b):"memory");\n}\n__device__ __forceinline__ void retain4(const unsigned(&a)[4]){\n asm volatile(""::"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]):"memory");\n}\n}\n\nnamespace pa68 {\nstruct Job { int row, slab, valid, half, expert, reserved0, reserved1, reserved2; };\nstruct Sync { u64 full[4],empty[4]; int job; };\nstruct Args { const unsigned char*code;const unsigned char*scale;const float*global;\n const Job*jobs;int count,slabs,ld;const int*count_ptr;__nv_bfloat16*out;u64*trace; };\n__device__ __forceinline__ u64 timer(){u64 t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t));return t;}\n__device__ __forceinline__ unsigned smid(){unsigned t;asm volatile("mov.u32 %0,%%smid;":"=r"(t));return t;}\n__device__ __forceinline__ void init_n(unsigned a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void arrive(unsigned a){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(a):"memory");}\n__device__ __forceinline__ void wait_uniform(unsigned a,int phase){asm volatile("{.reg .pred p;W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra.uni W;}"::"r"(a),"r"(phase):"memory");}\n__device__ __forceinline__ void cluster_sync(){asm volatile("barrier.cluster.arrive.release.aligned;barrier.cluster.wait.acquire.aligned;":::"memory");}\ntemplate<int CL>__device__ __forceinline__ void copy_mc(unsigned dst,const CUtensorMap*map,int k,int row,unsigned bar){\n asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0],[%1,{%2,%3}],[%4],%5;"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar),"h"((unsigned short)((1<<CL)-1)):"memory");\n}\ntemplate<int N,int CW>struct Layout {\n static constexpr int AB=N*128,WB=CW*2048,SB=CW*256,STEP=(AB+WB+SB+1023)/1024*1024;\n static constexpr int BYTES=4*STEP+1024;\n};\ntemplate<bool MC,int CW>__device__ __forceinline__ void release(Sync*s,int slot,int tid){\n if constexpr(MC){if(tid<4/CW){unsigned a;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(a):"r"(sa(s->empty+slot)),"r"(tid));asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];"::"r"(a):"memory");}}\n else if(tid==0)arrive(sa(s->empty+slot));\n}\n__device__ __forceinline__ bool leader(){unsigned r;\n asm volatile("{.reg .pred p;elect.sync _|p,0xffffffff;selp.u32 %0,1,0,p;}":"=r"(r));\n return r!=0;\n}\ntemplate<int N,int CW,bool MC>__device__ __forceinline__ void issue(\n unsigned char*sm,Sync*s,const CUtensorMap*map,Args a,Job job,int slice,int k){\n if(leader()){\n using L=Layout<N,CW>;int st=k&3;\n if(k>=4)wait_uniform(sa(s->empty+st),((k>>2)-1)&1);\n unsigned base=sa(sm+st*L::STEP),bar=sa(s->full+st);\n expect(bar,L::AB+L::WB+L::SB);\n if constexpr(MC)copy_mc<4/CW>(base+slice*(N/4)*128,map,k*64,job.row+slice*(N/4),bar);\n else copy2(base,map,k*64,job.row,bar);\n bulk(base+L::AB,a.code+size_t(job.slab)*64*8192+slice*2048+size_t(k)*8192,L::WB,bar);\n bulk(base+L::AB+L::WB,a.scale+size_t(job.slab)*64*1024+slice*256+size_t(k)*1024,L::SB,bar);\n }\n}\ntemplate<int N,int CW,bool MC,int PIPE,int P>__device__ __forceinline__ void step(\n unsigned char*sm,Sync*s,int k,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][4][4]){\n using L=Layout<N,CW>;int st=k&3;\n wait_uniform(sa(s->full+st),(k>>2)&1);\n unsigned base=sa(sm+st*L::STEP),rc=base+L::AB+wg*2048+tid*16;\n unsigned rs=base+L::AB+L::WB+wg*256+(tid>>2)*8;\n uint4 raw;uint2 sf;\n asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(raw.x),"=r"(raw.y),"=r"(raw.z),"=r"(raw.w):"r"(rc):"memory");\n asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(sf.x),"=r"(sf.y):"r"(rs):"memory");\n #pragma unroll\n for(int q=0;q<4;q++){\n  unsigned w=q==0?raw.x:q==1?raw.y:q==2?raw.z:raw.w;\n  unsigned f=(q<2?sf.x:sf.y)>>(16*(q&1));decode(w,f,bank[P][q]);\n }\n group<N,PIPE>(acc,bank[P],desc(base));\n if constexpr(PIPE){retain(bank[P^1]);if(k)release<MC,CW>(s,(k-1)&3,tid);}\n else release<MC,CW>(s,st,tid);\n}\ntemplate<int N,int CW,int PIPE,int Q>__device__ __forceinline__ void fragment(\n unsigned base,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][4]){\n using L=Layout<N,CW>;unsigned w,sf;\n unsigned rc=base+L::AB+wg*2048+tid*16+Q*4;\n unsigned rs=base+L::AB+L::WB+wg*256+(tid>>2)*8+(Q/2)*4;\n asm volatile("ld.shared.b32 %0,[%1];":"=r"(w):"r"(rc):"memory");\n asm volatile("ld.shared.b32 %0,[%1];":"=r"(sf):"r"(rs):"memory");\n decode(w,sf>>(16*(Q&1)),bank[Q&1]);\n subgroup<N,PIPE>(acc,bank[Q&1],desc(base)+Q*2);\n retain4(bank[(Q&1)^1]);\n}\ntemplate<int N,int CW,bool MC,int PIPE,int P>__device__ __forceinline__ void step(\n unsigned char*sm,Sync*s,int k,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][4]){\n static_assert(N<=32);using L=Layout<N,CW>;int st=k&3;\n wait_uniform(sa(s->full+st),(k>>2)&1);unsigned base=sa(sm+st*L::STEP);\n fragment<N,CW,PIPE,0>(base,wg,tid,acc,bank);\n if(k)release<MC,CW>(s,(k-1)&3,tid);\n fragment<N,CW,PIPE,1>(base,wg,tid,acc,bank);\n fragment<N,CW,PIPE,2>(base,wg,tid,acc,bank);\n fragment<N,CW,PIPE,3>(base,wg,tid,acc,bank);\n}\ntemplate<int N,int CW,bool MC,int PIPE,bool FIRST>__global__ __maxnreg__(N==256?208:N==128?136:N==64?112:56)\nvoid stream(const __grid_constant__ CUtensorMap map,Args a){\n extern __shared__ __align__(1024) unsigned char sm[];\n using L=Layout<N,CW>;Sync*s=reinterpret_cast<Sync*>(sm+4*L::STEP);\n int tid=threadIdx.x&127,role=__shfl_sync(0xffffffff,threadIdx.x/128,0);\n constexpr int CL=N>32?4/CW:1;\n int rank=N>32?blockIdx.x%CL:0;\n if(threadIdx.x<4){init(sa(s->full+threadIdx.x));init_n(sa(s->empty+threadIdx.x),MC?4:CW);}\n asm volatile("fence.mbarrier_init.release.cluster;":::"memory");__syncthreads();\n if constexpr(MC)cluster_sync();\n int count=a.count_ptr?*a.count_ptr:a.count;\n for(int cursor=blockIdx.x/CL;;cursor+=gridDim.x/CL){\n  int ji=cursor;\n  if constexpr(N<=32){\n   // count_ptr refers to {fresh_count, fresh_queue_counter}; reset is in graph.\n   if(a.count_ptr){\n    if(threadIdx.x==0)s->job=atomicAdd(const_cast<int*>(a.count_ptr)+1,1);\n    __syncthreads();ji=s->job;\n   }\n  }\n  if(ji>=count)break;\n  Job j{};if constexpr(N<=32){j.row=a.jobs[ji].row;j.slab=a.jobs[ji].slab;j.half=a.jobs[ji].half;}else j=a.jobs[ji];int slice=N>32?rank*CW:j.half*2;\n  // Publish entry stamps immediately: do not carry four timestamp registers\n  // across the MMA loop and accidentally block cold-CTA admission.\n  if(a.trace && tid==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+role*8;\n   t[0]=timer();t[3]=clock64();t[5]=smid();t[6]=blockIdx.x;t[7]=ji;\n  }\n  // The extra trace record describes the inline supply span, not another WG.\n  if(a.trace && threadIdx.x==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+CW*8;\n   t[0]=timer();t[3]=clock64();t[5]=smid();t[6]=blockIdx.x;t[7]=ji;t[1]=0;\n  }\n  if(threadIdx.x<32){\n   #pragma unroll\n   for(int k=0;k<3;k++)issue<N,CW,MC>(sm,s,&map,a,j,slice,k);\n  }\n  u64 loopend=0;\n  {\n   float acc[N/2]={};using Bank=std::conditional_t<(N<=32),unsigned[2][4],unsigned[2][4][4]>;Bank bank{};\n   #pragma unroll 1\n   for(int k=0;k<60;k+=2){\n    step<N,CW,MC,PIPE,0>(sm,s,k,role,tid,acc,bank);\n    if(threadIdx.x<32)issue<N,CW,MC>(sm,s,&map,a,j,slice,k+3);\n    step<N,CW,MC,PIPE,1>(sm,s,k+1,role,tid,acc,bank);\n    if(threadIdx.x<32)issue<N,CW,MC>(sm,s,&map,a,j,slice,k+4);\n   }\n   // Fixed drain: remove copy-range predicates and final-supply stamps from\n   // every inner-loop iteration. Bank parity remains static across the tail.\n   step<N,CW,MC,PIPE,0>(sm,s,60,role,tid,acc,bank);\n   if(threadIdx.x<32){\n    issue<N,CW,MC>(sm,s,&map,a,j,slice,63);\n    if(a.trace && threadIdx.x==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+CW*8;t[2]=timer();t[4]=clock64();}\n   }\n   step<N,CW,MC,PIPE,1>(sm,s,61,role,tid,acc,bank);\n   step<N,CW,MC,PIPE,0>(sm,s,62,role,tid,acc,bank);\n   step<N,CW,MC,PIPE,1>(sm,s,63,role,tid,acc,bank);\n   asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n   if constexpr(PIPE||N<=32)release<MC,CW>(s,3,tid);\n   loopend=timer();\n   if constexpr(N<=32){asm volatile("":::"memory");const volatile Job*q=a.jobs+ji;j.valid=q->valid;j.expert=q->expert;}\n   // Both cold WGs must retire before either overwrites the activation ring.\n   asm volatile("bar.sync 2,%0;"::"n"(CW*128):"memory");\n   __nv_bfloat16*epi=reinterpret_cast<__nv_bfloat16*>(sm)+role*N*64;\n   int lane=tid&31,warp=tid>>5;\n   float gs=a.global[j.expert]*2251799813685248.f;\n   #pragma unroll\n   for(int q=0;q<N/2;q+=4){\n    int row=8*(q/4)+2*(lane&3),wr=warp*16+(lane>>2);\n    #pragma unroll\n    for(int p=0;p<2;p++){\n     if constexpr(FIRST){\n      float g=__bfloat162float(__float2bfloat16_rn(acc[q+p]*gs));\n      float u=__bfloat162float(__float2bfloat16_rn(acc[q+2+p]*gs));\n      float ex;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(ex):"f"(-g*1.4426950408889634f));\n      epi[(row+p)*32+(wr/16)*8+wr%8]=__float2bfloat16_rn((g/(1.f+ex))*u);\n     }else{\n      epi[(row+p)*64+wr]=__float2bfloat16_rn(acc[q+p]*gs);\n      epi[(row+p)*64+wr+8]=__float2bfloat16_rn(acc[q+2+p]*gs);\n     }\n    }\n   }\n   asm volatile("bar.sync 2,%0;"::"n"(CW*128):"memory");\n   constexpr int COLS=FIRST?32:64;\n   for(int v=tid;v<N*COLS/8;v+=128){int row=v/(COLS/8),col=v%(COLS/8)*8;\n    if(row<j.valid){int chan=(j.slab%a.slabs)*(FIRST?128:256)+(slice+role)*COLS;\n     *reinterpret_cast<uint4*>(a.out+size_t(j.row+row)*a.ld+chan+col)=*reinterpret_cast<const uint4*>(epi+row*COLS+col);\n    }\n   }\n  }\n  u64 end=timer(),cend=clock64();\n  if(a.trace && tid==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+role*8;\n   t[1]=loopend;t[2]=end;t[4]=cend;\n  }\n  __syncthreads();\n  // Do not reuse DSMEM/ring storage until all remote consumers have released it.\n  if constexpr(MC)cluster_sync();\n }\n}\n} // namespace pa68\nnamespace pa68_api {\nusing namespace pa68;\n#define CK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA %d %s\\n",__LINE__,cudaGetErrorString(e));abort();}}while(0)\n#define DK(x) do{auto e=(x);if(e!=CUDA_SUCCESS){fprintf(stderr,"DRIVER %d %d\\n",__LINE__,int(e));abort();}}while(0)\nstruct Info {int regs,shared,local,active_blocks,active_clusters,threads;};\ntemplate<int N,int CW,bool MC,int PIPE,bool FIRST>void launch(Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,bool query){\n auto f=stream<N,CW,MC,PIPE,FIRST>;constexpr int bytes=Layout<N,CW>::BYTES,threads=CW*128;\n CK(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));\n CK(cudaFuncSetAttribute(f,cudaFuncAttributePreferredSharedMemoryCarveout,100));\n cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=bytes;cfg.stream=st;\n cudaLaunchAttribute at[1];if constexpr(MC){at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim={4/CW,1,1};cfg.attrs=at;cfg.numAttrs=1;}\n if(query){cudaFuncAttributes fa;CK(cudaFuncGetAttributes(&fa,f));int blocks,clusters=0;CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,threads,bytes));if constexpr(MC)CK(cudaOccupancyMaxActiveClusters(&clusters,f,&cfg));*info={fa.numRegs,bytes+int(fa.sharedSizeBytes),int(fa.localSizeBytes),blocks,clusters,threads};return;}\n CUtensorMap map;uint64_t dims[2]={4096,uint64_t(rows)},strides[1]={8192};uint32_t box[2]={64,N/(MC?4/CW:1)},es[2]={1,1};\n DK(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<__nv_bfloat16*>(x),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n CK(cudaLaunchKernelEx(&cfg,f,map,a));\n}\ntemplate<int N,bool FIRST>void choose(bool mc,int pipe,Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,bool query){\n if constexpr(N<=32){if(pipe)launch<N,2,false,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,false,0,FIRST>(a,x,rows,grid,st,info,query);}\n else{if(mc){if(pipe)launch<N,2,true,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,true,0,FIRST>(a,x,rows,grid,st,info,query);}else{if(pipe)launch<N,2,false,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,false,0,FIRST>(a,x,rows,grid,st,info,query);}}\n}\nextern "C" void pa68_run(int n,int first,int mc,int pipe,Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,int query){\n #define CASE(N) case N:if(first)choose<N,true>(mc,pipe,a,x,rows,grid,st,info,query);else choose<N,false>(mc,pipe,a,x,rows,grid,st,info,query);break;\n switch(n){CASE(16) CASE(32) default:abort();}\n #undef CASE\n}\n}\n#undef CK\n#undef DK\n\nnamespace pa71d {\nusing u64=unsigned long long;\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned a){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(a):"memory");}\n__device__ __forceinline__ void expect(unsigned a,int n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void waitbar(unsigned a,int phase){unsigned x;do{asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;selp.u32 %0,1,0,p;}":"=r"(x):"r"(a),"r"(phase):"memory");}while(!x);}\n__device__ __forceinline__ void copy2(unsigned dst,const CUtensorMap* map,int k,int row,unsigned bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar):"memory");}\n__device__ __forceinline__ void bulk(unsigned dst,const void* src,int bytes,unsigned bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}\n__device__ __forceinline__ u64 desc(unsigned a){return u64((a&0x3ffff)>>4)|(u64(1)<<16)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void decode(unsigned w,unsigned sf,unsigned* a){\n asm volatile("{.reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;"\n "prmt.b32 s,%5,0,0x4140;mad.lo.u32 s,s,16,0x60006000;"\n "prmt.b32 sl,s,s,0x1010;prmt.b32 sh,s,s,0x3232;"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,4;and.b32 a1,a1,0x81c081c0;"\n "shl.b32 a2,%4,6;and.b32 a2,a2,0x81c081c0;shr.u32 t0,%4,6;shl.b32 t1,%4,2;"\n "and.b32 t0,t0,0x01000100;lop3.b32 a3,t1,0x80c080c0,t0,0xea;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(w),"r"(sf));\n}\ntemplate<int N,int WAIT>__device__ __forceinline__ void group(float*,const unsigned(&)[4][4],u64);\ntemplate<>__device__ __forceinline__ void group<16,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%25,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},%26,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},%27,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<16,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%25,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},%26,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},%27,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<32,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%32,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%33,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},%34,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},%35,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<32,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%32,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%33,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},%34,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},%35,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<64,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%48,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},%49,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},%50,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},%51,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<64,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%48,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},%49,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},%50,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},%51,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<128,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%80,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},%81,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},%82,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},%83,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<128,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%80,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},%81,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},%82,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},%83,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<256,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%144,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},%145,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%136,%137,%138,%139},%146,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%140,%141,%142,%143},%147,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<256,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%144,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},%145,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%136,%137,%138,%139},%146,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%140,%141,%142,%143},%147,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\n__device__ __forceinline__ void retain(const unsigned(&a)[4][4]) {\n asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]):"memory");\n}\n\n\ntemplate<int N,int WAIT>__device__ __forceinline__ void group_pair(float*,const unsigned(&)[2][4],u64);\ntemplate<>__device__ __forceinline__ void group_pair<16,0>(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%16,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%17,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b),"l"(b+2):"memory");\n}\ntemplate<>__device__ __forceinline__ void group_pair<16,1>(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%16,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%17,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b),"l"(b+2):"memory");\n}\ntemplate<>__device__ __forceinline__ void group_pair<32,0>(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%25,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b),"l"(b+2):"memory");\n}\ntemplate<>__device__ __forceinline__ void group_pair<32,1>(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%25,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b),"l"(b+2):"memory");\n}\n__device__ __forceinline__ void retain_pair(const unsigned(&a)[2][4]){asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]):"memory");}\n}\n\nnamespace pa71d {\nstruct Job { int row, slab, valid, half, expert, reserved0, reserved1, reserved2; };\nstruct Sync { u64 full[4],empty[4]; int job,count; };\nstruct Args { const unsigned char*code;const unsigned char*scale;const float*global;\n const Job*jobs;int count,slabs,ld;const int*count_ptr;__nv_bfloat16*out;u64*trace; };\n__device__ __forceinline__ u64 timer(){u64 t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t));return t;}\n__device__ __forceinline__ unsigned smid(){unsigned t;asm volatile("mov.u32 %0,%%smid;":"=r"(t));return t;}\n__device__ __forceinline__ void init_n(unsigned a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void arrive(unsigned a){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(a):"memory");}\n__device__ __forceinline__ void wait_uniform(unsigned a,int phase){asm volatile("{.reg .pred p;W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra.uni W;}"::"r"(a),"r"(phase):"memory");}\n__device__ __forceinline__ void cluster_sync(){asm volatile("barrier.cluster.arrive.release.aligned;barrier.cluster.wait.acquire.aligned;":::"memory");}\ntemplate<int CL>__device__ __forceinline__ void copy_mc(unsigned dst,const CUtensorMap*map,int k,int row,unsigned bar){\n asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0],[%1,{%2,%3}],[%4],%5;"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar),"h"((unsigned short)((1<<CL)-1)):"memory");\n}\ntemplate<int N,int CW>struct Layout {\n static constexpr int AB=N*128,WB=CW*2048,SB=CW*256,STEP=(AB+WB+SB+1023)/1024*1024;\n static constexpr int BYTES=4*STEP+1024;\n};\ntemplate<bool MC,int CW>__device__ __forceinline__ void release(Sync*s,int slot,int tid){\n if constexpr(MC){if(tid<4/CW){unsigned a;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(a):"r"(sa(s->empty+slot)),"r"(tid));asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];"::"r"(a):"memory");}}\n else if(tid==0)arrive(sa(s->empty+slot));\n}\n__device__ __forceinline__ bool leader(){unsigned r;\n asm volatile("{.reg .pred p;elect.sync _|p,0xffffffff;selp.u32 %0,1,0,p;}":"=r"(r));\n return r!=0;\n}\ntemplate<int N,int CW,bool MC>__device__ __forceinline__ void issue(\n unsigned char*sm,Sync*s,const CUtensorMap*map,Args a,Job job,int slice,int k){\n if(leader()){\n using L=Layout<N,CW>;int st=k&3;\n if(k>=4)wait_uniform(sa(s->empty+st),((k>>2)-1)&1);\n unsigned base=sa(sm+st*L::STEP),bar=sa(s->full+st);\n expect(bar,L::AB+L::WB+L::SB);\n if constexpr(MC)copy_mc<4/CW>(base+slice*(N/4)*128,map,k*64,job.row+slice*(N/4),bar);\n else copy2(base,map,k*64,job.row,bar);\n bulk(base+L::AB,a.code+size_t(job.slab)*64*8192+slice*2048+size_t(k)*8192,L::WB,bar);\n bulk(base+L::AB+L::WB,a.scale+size_t(job.slab)*64*1024+slice*256+size_t(k)*1024,L::SB,bar);\n }\n}\ntemplate<int N,int CW,bool MC,int PIPE,int P>__device__ __forceinline__ void step(\n unsigned char*sm,Sync*s,int k,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][4][4]){\n using L=Layout<N,CW>;int st=k&3;\n wait_uniform(sa(s->full+st),(k>>2)&1);\n unsigned base=sa(sm+st*L::STEP),rc=base+L::AB+wg*2048+tid*16;\n unsigned rs=base+L::AB+L::WB+wg*256+(tid>>2)*8;\n uint4 raw;uint2 sf;\n asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(raw.x),"=r"(raw.y),"=r"(raw.z),"=r"(raw.w):"r"(rc):"memory");\n asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(sf.x),"=r"(sf.y):"r"(rs):"memory");\n #pragma unroll\n for(int q=0;q<4;q++){\n  unsigned w=q==0?raw.x:q==1?raw.y:q==2?raw.z:raw.w;\n  unsigned f=(q<2?sf.x:sf.y)>>(16*(q&1));decode(w,f,bank[P][q]);\n }\n group<N,PIPE>(acc,bank[P],desc(base));\n if constexpr(PIPE){retain(bank[P^1]);if(k)release<MC,CW>(s,(k-1)&3,tid);}\n else release<MC,CW>(s,st,tid);\n}\ntemplate<int N,int CW,int PIPE,int P>__device__ __forceinline__ void fragment_pair(\n unsigned base,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][2][4]){\n using L=Layout<N,CW>;unsigned w0,w1,sf;\n unsigned rc=base+L::AB+wg*2048+tid*16+P*8;\n unsigned rs=base+L::AB+L::WB+wg*256+(tid>>2)*8+P*4;\n asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(w0),"=r"(w1):"r"(rc):"memory");\n asm volatile("ld.shared.b32 %0,[%1];":"=r"(sf):"r"(rs):"memory");\n decode(w0,sf,bank[P][0]);decode(w1,sf>>16,bank[P][1]);\n group_pair<N,PIPE>(acc,bank[P],desc(base)+P*4);retain_pair(bank[P^1]);\n}\ntemplate<int N,int CW,bool MC,int PIPE,int P>__device__ __forceinline__ void step(\n unsigned char*sm,Sync*s,int k,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][2][4]){\n static_assert(N<=32);using L=Layout<N,CW>;int st=k&3;\n wait_uniform(sa(s->full+st),(k>>2)&1);unsigned base=sa(sm+st*L::STEP);\n fragment_pair<N,CW,PIPE,0>(base,wg,tid,acc,bank);\n if(k)release<MC,CW>(s,(k-1)&3,tid);\n fragment_pair<N,CW,PIPE,1>(base,wg,tid,acc,bank);\n}\ntemplate<int N,int CW,bool MC,int PIPE,bool FIRST>__global__ __maxnreg__(N==256?208:N==128?136:N==64?112:64)\nvoid stream(const __grid_constant__ CUtensorMap map,Args a){\n extern __shared__ __align__(1024) unsigned char sm[];\n using L=Layout<N,CW>;Sync*s=reinterpret_cast<Sync*>(sm+4*L::STEP);\n int tid=threadIdx.x&127,role=__shfl_sync(0xffffffff,threadIdx.x/128,0);\n constexpr int CL=N>32?4/CW:1;\n int rank=N>32?blockIdx.x%CL:0;\n if(threadIdx.x<4){init(sa(s->full+threadIdx.x));init_n(sa(s->empty+threadIdx.x),MC?4:CW);}\n if(threadIdx.x==0)s->count=*a.count_ptr;\n asm volatile("fence.mbarrier_init.release.cluster;":::"memory");__syncthreads();\n if constexpr(MC)cluster_sync();\n for(;;){\n  if(threadIdx.x==0)s->job=atomicAdd(const_cast<int*>(a.count_ptr)+1,1);\n  __syncthreads();int ji=s->job;int count=*reinterpret_cast<volatile int*>(&s->count);\n  if(ji>=count)break;\n  Job j{};if constexpr(N<=32){j.row=a.jobs[ji].row;j.slab=a.jobs[ji].slab;j.half=a.jobs[ji].half;}else j=a.jobs[ji];int slice=N>32?rank*CW:j.half*2;\n  // Publish entry stamps immediately: do not carry four timestamp registers\n  // across the MMA loop and accidentally block cold-CTA admission.\n  if(a.trace && tid==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+role*8;\n   t[0]=timer();t[3]=clock64();t[5]=smid();t[6]=blockIdx.x;t[7]=ji;\n  }\n  // The extra trace record describes the inline supply span, not another WG.\n  if(a.trace && threadIdx.x==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+CW*8;\n   t[0]=timer();t[3]=clock64();t[5]=smid();t[6]=blockIdx.x;t[7]=ji;t[1]=0;\n  }\n  if(threadIdx.x<32){\n   #pragma unroll\n   for(int k=0;k<3;k++)issue<N,CW,MC>(sm,s,&map,a,j,slice,k);\n  }\n  u64 loopend=0;\n  {\n   float acc[N/2]={};using Bank=std::conditional_t<(N<=32),unsigned[2][2][4],unsigned[2][4][4]>;Bank bank{};\n   #pragma unroll 1\n   for(int k=0;k<60;k+=2){\n    step<N,CW,MC,PIPE,0>(sm,s,k,role,tid,acc,bank);\n    if(threadIdx.x<32)issue<N,CW,MC>(sm,s,&map,a,j,slice,k+3);\n    step<N,CW,MC,PIPE,1>(sm,s,k+1,role,tid,acc,bank);\n    if(threadIdx.x<32)issue<N,CW,MC>(sm,s,&map,a,j,slice,k+4);\n   }\n   // Fixed drain: remove copy-range predicates and final-supply stamps from\n   // every inner-loop iteration. Bank parity remains static across the tail.\n   step<N,CW,MC,PIPE,0>(sm,s,60,role,tid,acc,bank);\n   if(threadIdx.x<32){\n    issue<N,CW,MC>(sm,s,&map,a,j,slice,63);\n    if(a.trace && threadIdx.x==0){int sj=*reinterpret_cast<volatile int*>(&s->job);u64*t=a.trace+(size_t(sj)*CL+rank)*(CW+1)*8+CW*8;t[2]=timer();t[4]=clock64();}\n   }\n   step<N,CW,MC,PIPE,1>(sm,s,61,role,tid,acc,bank);\n   step<N,CW,MC,PIPE,0>(sm,s,62,role,tid,acc,bank);\n   step<N,CW,MC,PIPE,1>(sm,s,63,role,tid,acc,bank);\n   asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n   if constexpr(PIPE||N<=32)release<MC,CW>(s,3,tid);\n   loopend=timer();\n   asm volatile("":::"memory");ji=*reinterpret_cast<volatile int*>(&s->job);\n   if constexpr(N<=32){asm volatile("":::"memory");const volatile Job*q=a.jobs+ji;j.valid=q->valid;j.expert=q->expert;}\n   // Both cold WGs must retire before either overwrites the activation ring.\n   asm volatile("bar.sync 2,%0;"::"n"(CW*128):"memory");\n   __nv_bfloat16*epi=reinterpret_cast<__nv_bfloat16*>(sm)+role*N*64;\n   int lane=tid&31,warp=tid>>5;\n   float gs=a.global[j.expert]*2251799813685248.f;\n   #pragma unroll\n   for(int q=0;q<N/2;q+=4){\n    int row=8*(q/4)+2*(lane&3),wr=warp*16+(lane>>2);\n    #pragma unroll\n    for(int p=0;p<2;p++){\n     if constexpr(FIRST){\n      float g=__bfloat162float(__float2bfloat16_rn(acc[q+p]*gs));\n      float u=__bfloat162float(__float2bfloat16_rn(acc[q+2+p]*gs));\n      float ex;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(ex):"f"(-g*1.4426950408889634f));\n      epi[(row+p)*32+(wr/16)*8+wr%8]=__float2bfloat16_rn((g/(1.f+ex))*u);\n     }else{\n      epi[(row+p)*64+wr]=__float2bfloat16_rn(acc[q+p]*gs);\n      epi[(row+p)*64+wr+8]=__float2bfloat16_rn(acc[q+2+p]*gs);\n     }\n    }\n   }\n   asm volatile("bar.sync 2,%0;"::"n"(CW*128):"memory");\n   constexpr int COLS=FIRST?32:64;\n   for(int v=tid;v<N*COLS/8;v+=128){int row=v/(COLS/8),col=v%(COLS/8)*8;\n    if(row<j.valid){int chan=(j.slab%a.slabs)*(FIRST?128:256)+(slice+role)*COLS;\n     *reinterpret_cast<uint4*>(a.out+size_t(j.row+row)*a.ld+chan+col)=*reinterpret_cast<const uint4*>(epi+row*COLS+col);\n    }\n   }\n  }\n  u64 end=timer(),cend=clock64();\n  if(a.trace && tid==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+role*8;\n   t[1]=loopend;t[2]=end;t[4]=cend;\n  }\n  __syncthreads();\n  // Do not reuse DSMEM/ring storage until all remote consumers have released it.\n  if constexpr(MC)cluster_sync();\n }\n}\n} // namespace pa71d\nnamespace pa71d_api {\nusing namespace pa71d;\n#define CK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA %d %s\\n",__LINE__,cudaGetErrorString(e));abort();}}while(0)\n#define DK(x) do{auto e=(x);if(e!=CUDA_SUCCESS){fprintf(stderr,"DRIVER %d %d\\n",__LINE__,int(e));abort();}}while(0)\nstruct Info {int regs,shared,local,active_blocks,active_clusters,threads;};\ntemplate<int N,int CW,bool MC,int PIPE,bool FIRST>void launch(Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,bool query){\n auto f=stream<N,CW,MC,PIPE,FIRST>;constexpr int bytes=Layout<N,CW>::BYTES,threads=CW*128;\n CK(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));\n CK(cudaFuncSetAttribute(f,cudaFuncAttributePreferredSharedMemoryCarveout,100));\n cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=bytes;cfg.stream=st;\n cudaLaunchAttribute at[1];if constexpr(MC){at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim={4/CW,1,1};cfg.attrs=at;cfg.numAttrs=1;}\n if(query){cudaFuncAttributes fa;CK(cudaFuncGetAttributes(&fa,f));int blocks,clusters=0;CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,threads,bytes));if constexpr(MC)CK(cudaOccupancyMaxActiveClusters(&clusters,f,&cfg));*info={fa.numRegs,bytes+int(fa.sharedSizeBytes),int(fa.localSizeBytes),blocks,clusters,threads};return;}\n CUtensorMap map;uint64_t dims[2]={4096,uint64_t(rows)},strides[1]={8192};uint32_t box[2]={64,N/(MC?4/CW:1)},es[2]={1,1};\n DK(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<__nv_bfloat16*>(x),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n CK(cudaLaunchKernelEx(&cfg,f,map,a));\n}\ntemplate<int N,bool FIRST>void choose(bool mc,int pipe,Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,bool query){\n if constexpr(N<=32){if(pipe)launch<N,2,false,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,false,0,FIRST>(a,x,rows,grid,st,info,query);}\n else{if(mc){if(pipe)launch<N,2,true,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,true,0,FIRST>(a,x,rows,grid,st,info,query);}else{if(pipe)launch<N,2,false,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,false,0,FIRST>(a,x,rows,grid,st,info,query);}}\n}\nextern "C" void pa71d_run(int n,int first,int mc,int pipe,Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,int query){\n if(!query&&!a.count_ptr){fprintf(stderr,"PA71d requires a fresh device count/queue pointer\\n");abort();}\n #define CASE(N) case N:if(first)choose<N,true>(mc,pipe,a,x,rows,grid,st,info,query);else choose<N,false>(mc,pipe,a,x,rows,grid,st,info,query);break;\n switch(n){CASE(16) default:abort();}\n #undef CASE\n}\n}\n#undef CK\n#undef DK\n\n\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cstdint>\n\nnamespace pa76i { using u64=unsigned long long;\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned a){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(a):"memory");}\n__device__ __forceinline__ void expect(unsigned a,int n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void waitbar(unsigned a,int phase){unsigned x;do{asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;selp.u32 %0,1,0,p;}":"=r"(x):"r"(a),"r"(phase):"memory");}while(!x);}\n__device__ __forceinline__ void copy2(unsigned dst,const CUtensorMap* map,int k,int row,unsigned bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar):"memory");}\n__device__ __forceinline__ void bulk(unsigned dst,const void* src,int bytes,unsigned bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}\n__device__ __forceinline__ u64 desc(unsigned a){return u64((a&0x3ffff)>>4)|(u64(1)<<16)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void decode(unsigned w,unsigned sf,unsigned* a){\n asm volatile("{.reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;"\n "prmt.b32 s,%5,0,0x4140;mad.lo.u32 s,s,16,0x60006000;"\n "prmt.b32 sl,s,s,0x1010;prmt.b32 sh,s,s,0x3232;"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,4;and.b32 a1,a1,0x81c081c0;"\n "shl.b32 a2,%4,6;and.b32 a2,a2,0x81c081c0;shr.u32 t0,%4,6;shl.b32 t1,%4,2;"\n "and.b32 t0,t0,0x01000100;lop3.b32 a3,t1,0x80c080c0,t0,0xea;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(w),"r"(sf));\n}\ntemplate<int N,int WAIT>__device__ __forceinline__ void group(float*,const unsigned(&)[4][4],u64);\ntemplate<>__device__ __forceinline__ void group<16,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%25,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},%26,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},%27,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<16,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%25,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},%26,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},%27,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<32,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%32,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%33,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},%34,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},%35,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<32,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%32,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%33,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},%34,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},%35,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<64,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%48,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},%49,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},%50,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},%51,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<64,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%48,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},%49,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},%50,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},%51,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<128,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%80,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},%81,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},%82,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},%83,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<128,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%80,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},%81,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},%82,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},%83,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<256,0>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%144,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},%145,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%136,%137,%138,%139},%146,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%140,%141,%142,%143},%147,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\ntemplate<>__device__ __forceinline__ void group<256,1>(float*d,const unsigned(&a)[4][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%144,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},%145,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%136,%137,%138,%139},%146,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%140,%141,%142,%143},%147,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;" :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b+0),"l"(b+2),"l"(b+4),"l"(b+6):"memory");\n}\n__device__ __forceinline__ void retain(const unsigned(&a)[4][4]) {\n asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]):"memory");\n}\n\n\ntemplate<int N,int WAIT>__device__ __forceinline__ void group_pair(float*,const unsigned(&)[2][4],u64);\ntemplate<>__device__ __forceinline__ void group_pair<16,0>(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%16,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%17,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b),"l"(b+2):"memory");\n}\ntemplate<>__device__ __forceinline__ void group_pair<16,1>(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%16,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},%17,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b),"l"(b+2):"memory");\n}\ntemplate<>__device__ __forceinline__ void group_pair<32,0>(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%25,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 0;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b),"l"(b+2):"memory");\n}\ntemplate<>__device__ __forceinline__ void group_pair<32,1>(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},%24,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},%25,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b),"l"(b+2):"memory");\n}\n__device__ __forceinline__ void retain_pair(const unsigned(&a)[2][4]){asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]):"memory");}\n\n}\n\n\n#include <type_traits>\nnamespace pa76i {\nstruct Job { int row, slab, valid, half, expert, reserved0, reserved1, reserved2; };\nstruct Sync { u64 full[4],empty[4]; int job,count,row;alignas(16) u64 code_base;u64 scale_base; };\nstruct Args { const unsigned char*code;const unsigned char*scale;const float*global;\n const Job*jobs;int count,slabs,ld;const int*count_ptr;__nv_bfloat16*out;u64*trace; };\n__device__ __forceinline__ u64 timer(){u64 t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t));return t;}\n__device__ __forceinline__ unsigned smid(){unsigned t;asm volatile("mov.u32 %0,%%smid;":"=r"(t));return t;}\n__device__ __forceinline__ void init_n(unsigned a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(a),"r"(n):"memory");}\n__device__ __forceinline__ void arrive(unsigned a){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(a):"memory");}\n__device__ __forceinline__ void wait_uniform(unsigned a,int phase){asm volatile("{.reg .pred p;W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra.uni W;}"::"r"(a),"r"(phase):"memory");}\n__device__ __forceinline__ void cluster_sync(){asm volatile("barrier.cluster.arrive.release.aligned;barrier.cluster.wait.acquire.aligned;":::"memory");}\ntemplate<int CL>__device__ __forceinline__ void copy_mc(unsigned dst,const CUtensorMap*map,int k,int row,unsigned bar){\n asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0],[%1,{%2,%3}],[%4],%5;"::"r"(dst),"l"(map),"r"(k),"r"(row),"r"(bar),"h"((unsigned short)((1<<CL)-1)):"memory");\n}\ntemplate<int N,int CW>struct Layout {\n static constexpr int AB=N*128,WB=CW*2048,SB=CW*256,STEP=(AB+WB+SB+1023)/1024*1024;\n static constexpr int BYTES=4*STEP+1024;\n};\ntemplate<bool MC,int CW>__device__ __forceinline__ void release(Sync*s,int slot,int tid){\n if constexpr(MC){if(tid<4/CW){unsigned a;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(a):"r"(sa(s->empty+slot)),"r"(tid));asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];"::"r"(a):"memory");}}\n else if(tid==0)arrive(sa(s->empty+slot));\n}\n__device__ __forceinline__ bool leader(){unsigned r;\n asm volatile("{.reg .pred p;elect.sync _|p,0xffffffff;selp.u32 %0,1,0,p;}":"=r"(r));\n return r!=0;\n}\ntemplate<int N,int CW,bool MC>__device__ __forceinline__ void issue(\n unsigned char*sm,Sync*s,const CUtensorMap*map,Args a,Job job,int slice,int k){\n if(leader()){\n using L=Layout<N,CW>;int st=k&3;\n if(k>=4)wait_uniform(sa(s->empty+st),((k>>2)-1)&1);\n unsigned base=sa(sm+st*L::STEP),bar=sa(s->full+st);\n expect(bar,L::AB+L::WB+L::SB);\n if constexpr(N<=32){\n  int row=*reinterpret_cast<volatile int*>(&s->row);\n  u64 cb,sb;\n  asm volatile("ld.shared.v2.b64 {%0,%1},[%2];":"=l"(cb),"=l"(sb):"r"(sa(&s->code_base)):"memory");\n  const unsigned char*code=reinterpret_cast<const unsigned char*>(cb);\n  const unsigned char*scale=reinterpret_cast<const unsigned char*>(sb);\n  copy2(base,map,k*64,row,bar);\n  bulk(base+L::AB,code+size_t(k)*8192,L::WB,bar);\n  bulk(base+L::AB+L::WB,scale+size_t(k)*1024,L::SB,bar);\n }else{\n if constexpr(MC)copy_mc<4/CW>(base+slice*(N/4)*128,map,k*64,job.row+slice*(N/4),bar);\n else copy2(base,map,k*64,job.row,bar);\n bulk(base+L::AB,a.code+size_t(job.slab)*64*8192+slice*2048+size_t(k)*8192,L::WB,bar);\n bulk(base+L::AB+L::WB,a.scale+size_t(job.slab)*64*1024+slice*256+size_t(k)*1024,L::SB,bar);\n }\n }\n}\ntemplate<int N,int CW,bool MC,int PIPE,int P>__device__ __forceinline__ void step(\n unsigned char*sm,Sync*s,int k,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][4][4]){\n using L=Layout<N,CW>;int st=k&3;\n wait_uniform(sa(s->full+st),(k>>2)&1);\n unsigned base=sa(sm+st*L::STEP),rc=base+L::AB+wg*2048+tid*16;\n unsigned rs=base+L::AB+L::WB+wg*256+(tid>>2)*8;\n uint4 raw;uint2 sf;\n asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(raw.x),"=r"(raw.y),"=r"(raw.z),"=r"(raw.w):"r"(rc):"memory");\n asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(sf.x),"=r"(sf.y):"r"(rs):"memory");\n #pragma unroll\n for(int q=0;q<4;q++){\n  unsigned w=q==0?raw.x:q==1?raw.y:q==2?raw.z:raw.w;\n  unsigned f=(q<2?sf.x:sf.y)>>(16*(q&1));decode(w,f,bank[P][q]);\n }\n group<N,PIPE>(acc,bank[P],desc(base));\n if constexpr(PIPE){retain(bank[P^1]);if(k)release<MC,CW>(s,(k-1)&3,tid);}\n else release<MC,CW>(s,st,tid);\n}\ntemplate<int N,int CW,int PIPE,int P>__device__ __forceinline__ void fragment_pair(\n unsigned base,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][2][4]){\n using L=Layout<N,CW>;unsigned w0,w1,sf;\n unsigned rc=base+L::AB+wg*2048+tid*16+P*8;\n unsigned rs=base+L::AB+L::WB+wg*256+(tid>>2)*8+P*4;\n asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(w0),"=r"(w1):"r"(rc):"memory");\n asm volatile("ld.shared.b32 %0,[%1];":"=r"(sf):"r"(rs):"memory");\n decode(w0,sf,bank[P][0]);decode(w1,sf>>16,bank[P][1]);\n group_pair<N,PIPE>(acc,bank[P],desc(base)+P*4);retain_pair(bank[P^1]);\n}\ntemplate<int N,int CW,bool MC,int PIPE,int P>__device__ __forceinline__ void step(\n unsigned char*sm,Sync*s,int k,int wg,int tid,float(&acc)[N/2],unsigned(&bank)[2][2][4]){\n static_assert(N<=32);using L=Layout<N,CW>;int st=k&3;\n wait_uniform(sa(s->full+st),(k>>2)&1);unsigned base=sa(sm+st*L::STEP);\n fragment_pair<N,CW,PIPE,0>(base,wg,tid,acc,bank);\n if(k)release<MC,CW>(s,(k-1)&3,tid);\n fragment_pair<N,CW,PIPE,1>(base,wg,tid,acc,bank);\n}\ntemplate<int N,int CW,bool MC,int PIPE,bool FIRST>__global__ __maxnreg__(N==256?208:N==128?136:N==64?112:64)\nvoid stream(const __grid_constant__ CUtensorMap map,Args a){\n extern __shared__ __align__(1024) unsigned char sm[];\n using L=Layout<N,CW>;Sync*s=reinterpret_cast<Sync*>(sm+4*L::STEP);\n int tid=threadIdx.x&127,role=__shfl_sync(0xffffffff,threadIdx.x/128,0);\n constexpr int CL=N>32?4/CW:1;\n int rank=N>32?blockIdx.x%CL:0;\n if(threadIdx.x<4){init(sa(s->full+threadIdx.x));init_n(sa(s->empty+threadIdx.x),MC?4:CW);}\n if(threadIdx.x==0)s->count=*a.count_ptr;\n asm volatile("fence.mbarrier_init.release.cluster;":::"memory");__syncthreads();\n if constexpr(MC)cluster_sync();\n for(;;){\n  if(threadIdx.x==0){\n   int ix=atomicAdd(const_cast<int*>(a.count_ptr)+1,1);s->job=ix;\n   if(ix<s->count){auto q=a.jobs[ix];s->row=q.row;int sl=q.half*2;\n    s->code_base=reinterpret_cast<u64>(a.code+size_t(q.slab)*64*8192+sl*2048);\n    s->scale_base=reinterpret_cast<u64>(a.scale+size_t(q.slab)*64*1024+sl*256);}\n  }\n  __syncthreads();int ji=s->job;int count=*reinterpret_cast<volatile int*>(&s->count);\n  if(ji>=count)break;\n  Job j{};int slice=0;\n  // Publish entry stamps immediately: do not carry four timestamp registers\n  // across the MMA loop and accidentally block cold-CTA admission.\n  if(a.trace && tid==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+role*8;\n   t[0]=timer();t[3]=clock64();t[5]=smid();t[6]=blockIdx.x;t[7]=ji;\n  }\n  // The extra trace record describes the inline supply span, not another WG.\n  if(a.trace && threadIdx.x==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+CW*8;\n   t[0]=timer();t[3]=clock64();t[5]=smid();t[6]=blockIdx.x;t[7]=ji;t[1]=0;\n  }\n  if(threadIdx.x<32){\n   #pragma unroll\n   for(int k=0;k<3;k++)issue<N,CW,MC>(sm,s,&map,a,j,slice,k);\n  }\n  u64 loopend=0;\n  {\n   float acc[N/2]={};using Bank=std::conditional_t<(N<=32),unsigned[2][2][4],unsigned[2][4][4]>;Bank bank{};\n   #pragma unroll 1\n   for(int k=0;k<60;k+=2){\n    step<N,CW,MC,PIPE,0>(sm,s,k,role,tid,acc,bank);\n    if(threadIdx.x<32)issue<N,CW,MC>(sm,s,&map,a,j,slice,k+3);\n    step<N,CW,MC,PIPE,1>(sm,s,k+1,role,tid,acc,bank);\n    if(threadIdx.x<32)issue<N,CW,MC>(sm,s,&map,a,j,slice,k+4);\n   }\n   // Fixed drain: remove copy-range predicates and final-supply stamps from\n   // every inner-loop iteration. Bank parity remains static across the tail.\n   step<N,CW,MC,PIPE,0>(sm,s,60,role,tid,acc,bank);\n   if(threadIdx.x<32){\n    issue<N,CW,MC>(sm,s,&map,a,j,slice,63);\n    if(a.trace && threadIdx.x==0){int sj=*reinterpret_cast<volatile int*>(&s->job);u64*t=a.trace+(size_t(sj)*CL+rank)*(CW+1)*8+CW*8;t[2]=timer();t[4]=clock64();}\n   }\n   step<N,CW,MC,PIPE,1>(sm,s,61,role,tid,acc,bank);\n   step<N,CW,MC,PIPE,0>(sm,s,62,role,tid,acc,bank);\n   step<N,CW,MC,PIPE,1>(sm,s,63,role,tid,acc,bank);\n   asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n   if constexpr(PIPE||N<=32)release<MC,CW>(s,3,tid);\n   loopend=timer();\n   asm volatile("":::"memory");ji=*reinterpret_cast<volatile int*>(&s->job);\n   if constexpr(N<=32){asm volatile("":::"memory");const volatile Job*q=a.jobs+ji;j.row=q->row;j.slab=q->slab;j.half=q->half;j.valid=q->valid;j.expert=q->expert;slice=j.half*2;}\n   // Both cold WGs must retire before either overwrites the activation ring.\n   asm volatile("bar.sync 2,%0;"::"n"(CW*128):"memory");\n   __nv_bfloat16*epi=reinterpret_cast<__nv_bfloat16*>(sm)+role*N*64;\n   int lane=tid&31,warp=tid>>5;\n   float gs=a.global[j.expert]*2251799813685248.f;\n   #pragma unroll\n   for(int q=0;q<N/2;q+=4){\n    int row=8*(q/4)+2*(lane&3),wr=warp*16+(lane>>2);\n    #pragma unroll\n    for(int p=0;p<2;p++){\n     if constexpr(FIRST){\n      unsigned dst=sa(epi+(row+p)*32+(wr/16)*8+wr%8);\n      asm volatile("{.reg .f32 g,u,z; .reg .b16 h; .reg .b32 b;"\n       "mul.f32 g,%0,%2;cvt.rn.bf16.f32 h,g;mov.b32 b,{0,h};mov.b32 g,b;"\n       "mul.f32 u,%1,%2;cvt.rn.bf16.f32 h,u;mov.b32 b,{0,h};mov.b32 u,b;"\n       "mul.f32 z,g,0fBFB8AA3B;ex2.approx.ftz.f32 z,z;add.f32 z,z,0f3F800000;"\n       "rcp.approx.ftz.f32 z,z;mul.f32 g,g,z;mul.f32 g,g,u;"\n       "cvt.rn.bf16.f32 h,g;st.shared.b16 [%3],h;}"\n       ::"f"(acc[q+p]),"f"(acc[q+2+p]),"f"(gs),"r"(dst):"memory");\n     }else{\n      epi[(row+p)*64+wr]=__float2bfloat16_rn(acc[q+p]*gs);\n      epi[(row+p)*64+wr+8]=__float2bfloat16_rn(acc[q+2+p]*gs);\n     }\n    }\n   }\n   asm volatile("bar.sync 2,%0;"::"n"(CW*128):"memory");\n   constexpr int COLS=FIRST?32:64;\n   for(int v=tid;v<N*COLS/8;v+=128){int row=v/(COLS/8),col=v%(COLS/8)*8;\n    if(row<j.valid){int chan=(j.slab%a.slabs)*(FIRST?128:256)+(slice+role)*COLS;\n     *reinterpret_cast<uint4*>(a.out+size_t(j.row+row)*a.ld+chan+col)=*reinterpret_cast<const uint4*>(epi+row*COLS+col);\n    }\n   }\n  }\n  u64 end=timer(),cend=clock64();\n  if(a.trace && tid==0){u64*t=a.trace+(size_t(ji)*CL+rank)*(CW+1)*8+role*8;\n   t[1]=loopend;t[2]=end;t[4]=cend;\n  }\n  __syncthreads();\n  // Do not reuse DSMEM/ring storage until all remote consumers have released it.\n  if constexpr(MC)cluster_sync();\n }\n}\n} // namespace pa76i\n\nnamespace pa76i_api {\n\n#include <cstdio>\n#include <cstdlib>\nusing namespace pa76i;\n#define CK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA %d %s\\n",__LINE__,cudaGetErrorString(e));abort();}}while(0)\n#define DK(x) do{auto e=(x);if(e!=CUDA_SUCCESS){fprintf(stderr,"DRIVER %d %d\\n",__LINE__,int(e));abort();}}while(0)\nstruct Info {int regs,shared,local,active_blocks,active_clusters,threads;};\ntemplate<int N,int CW,bool MC,int PIPE,bool FIRST>void launch(Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,bool query){\n auto f=stream<N,CW,MC,PIPE,FIRST>;constexpr int bytes=Layout<N,CW>::BYTES,threads=CW*128;\n CK(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));\n CK(cudaFuncSetAttribute(f,cudaFuncAttributePreferredSharedMemoryCarveout,100));\n cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=bytes;cfg.stream=st;\n cudaLaunchAttribute at[1];if constexpr(MC){at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim={4/CW,1,1};cfg.attrs=at;cfg.numAttrs=1;}\n if(query){cudaFuncAttributes fa;CK(cudaFuncGetAttributes(&fa,f));int blocks,clusters=0;CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,threads,bytes));if constexpr(MC)CK(cudaOccupancyMaxActiveClusters(&clusters,f,&cfg));*info={fa.numRegs,bytes+int(fa.sharedSizeBytes),int(fa.localSizeBytes),blocks,clusters,threads};return;}\n CUtensorMap map;uint64_t dims[2]={4096,uint64_t(rows)},strides[1]={8192};uint32_t box[2]={64,N/(MC?4/CW:1)},es[2]={1,1};\n DK(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<__nv_bfloat16*>(x),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n CK(cudaLaunchKernelEx(&cfg,f,map,a));\n}\ntemplate<int N,bool FIRST>void choose(bool mc,int pipe,Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,bool query){\n if constexpr(N<=32){if(pipe)launch<N,2,false,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,false,0,FIRST>(a,x,rows,grid,st,info,query);}\n else{if(mc){if(pipe)launch<N,2,true,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,true,0,FIRST>(a,x,rows,grid,st,info,query);}else{if(pipe)launch<N,2,false,1,FIRST>(a,x,rows,grid,st,info,query);else launch<N,2,false,0,FIRST>(a,x,rows,grid,st,info,query);}}\n}\nextern "C" void pa76i_run(int n,int first,int mc,int pipe,Args a,const __nv_bfloat16*x,int rows,int grid,cudaStream_t st,Info*info,int query){\n if(!query&&!a.count_ptr){fprintf(stderr,"PA76 requires a fresh device count/queue pointer\\n");abort();}\n #define CASE(N) case N:if(first)choose<N,true>(mc,pipe,a,x,rows,grid,st,info,query);else choose<N,false>(mc,pipe,a,x,rows,grid,st,info,query);break;\n switch(n){CASE(32) default:abort();}\n #undef CASE\n}\n\n}\n'

_CP503_WRAPPER='\n#include <vector>\ntemplate<class A> A cp503_args(int first,uint64_t code,uint64_t scale,uint64_t global,\n    uint64_t jobs,uint64_t count,uint64_t out) {\n A a{};a.code=reinterpret_cast<decltype(a.code)>(code);\n a.scale=reinterpret_cast<decltype(a.scale)>(scale);\n a.global=reinterpret_cast<decltype(a.global)>(global);\n a.jobs=reinterpret_cast<decltype(a.jobs)>(jobs);a.count=0;\n a.slabs=first?32:16;a.ld=4096;\n a.count_ptr=reinterpret_cast<decltype(a.count_ptr)>(count);\n a.out=reinterpret_cast<decltype(a.out)>(out);a.trace=nullptr;return a;\n}\nstd::vector<int> cp503_query(int n,int first) {\n #define QUERY(NS) {NS##_api::Info i{};NS::Args a{};NS##_api::NS##_run(n,first,n>32,1,a,nullptr,0,132,nullptr,&i,1);return {i.regs,i.shared,i.local,i.active_blocks,i.active_clusters,i.threads};}\n if(n>32)QUERY(pa70b)\n else if(n==16)QUERY(pa71d)\n else QUERY(pa76i)\n #undef QUERY\n}\nvoid cp503_run(int n,int first,uint64_t code,uint64_t scale,uint64_t global,\n uint64_t jobs,uint64_t count,uint64_t out,uint64_t x,int rows,int grid,uint64_t stream) {\n const auto*input=reinterpret_cast<const __nv_bfloat16*>(x);\n auto st=reinterpret_cast<cudaStream_t>(stream);\n #define RUN(NS) {auto a=cp503_args<NS::Args>(first,code,scale,global,jobs,count,out);NS##_api::NS##_run(n,first,n>32,1,a,input,rows,grid,st,nullptr,0);}\n if(n>32)RUN(pa70b)\n else if(n==16)RUN(pa71d)\n else RUN(pa76i)\n #undef RUN\n}\n'
_CP503_BINDING='\n#include <pybind11/pybind11.h>\n#include <pybind11/stl.h>\n#include <cstdint>\n#include <vector>\nstd::vector<int> cp503_query(int,int);\nvoid cp503_run(int,int,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,int,int,uint64_t);\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("query",&cp503_query);m.def("run",&cp503_run);}\n'
_PA75_LIBRARY = None
def _pa75_native_module():
    global _PA75_LIBRARY
    if _PA75_LIBRARY is None:
        import hashlib
        from pathlib import Path
        from torch.utils.cpp_extension import load, get_default_build_root
        source=_PA75_CUDA+_CP503_WRAPPER
        tag=hashlib.sha256((source+_CP503_BINDING).encode()).hexdigest()[:16]
        name='cp503_width_streams_'+tag
        root=Path(_sctx_extension_root())/name
        root.mkdir(parents=True,exist_ok=True)
        sources=[]
        for filename,text in (('module.cu',source),('binding.cpp',_CP503_BINDING)):
            path=root/filename
            if not path.exists() or path.read_text()!=text:path.write_text(text)
            sources.append(str(path))
        _PA75_LIBRARY=load(name=name,sources=sources,build_directory=str(root),
            extra_cuda_cflags=['-O3','-std=c++17','-gencode=arch=compute_90a,code=sm_90a'],
            extra_cflags=['-O3','-std=c++17'],extra_ldflags=['-lcuda'],verbose=False)
    return _PA75_LIBRARY

_pa75_previous_prepare=prepare
_pa75_previous_experts=_experts
def prepare(weights):
    native=_PA75Native()
    state=_pa75_previous_prepare(weights)
    state['pa75_native']=native
    state['pa75_grids'],state['pa75_resources']=native.setup()
    state['pa46_streams']={n:torch.cuda.Stream()for n in(128,64,32,16)}
    return state

@tr.jit
def _pa75_jobs(Tiles, Jobs, Meta, B: tl.constexpr, JOB_CAP: tl.constexpr):
    # One launch produces all five width classes for both projections. The
    # first 32 slab CTAs make gate/up jobs, the remaining 16 make down jobs.
    slab_pid = tl.program_id(0)
    cls = tl.program_id(1)
    phase = (slab_pid >= 32).to(tl.int32)
    slab = tl.where(phase == 0, slab_pid, slab_pid - 32)
    slabs = tl.where(phase == 0, 32, 16)
    width = 16 << cls
    halves = tl.where(width <= 32, 2, 1)
    t = tl.arange(0, B)
    ends = tl.load(Tiles + tl.arange(0, 32) + 1)
    e = tl.minimum(tl.sum((t[:, None] >= ends[None, :]).to(tl.int32), 1), 31)
    start = tl.load(Tiles + e)
    count = tl.load(Tiles + 33 + e)
    total = tl.load(Tiles + 32)
    valid = tl.minimum(count - (t - start) * 256, 256)
    chosen = tl.where(valid <= 16, 16, tl.where(valid <= 32, 32,
             tl.where(valid <= 64, 64, tl.where(valid <= 128, 128, 256))))
    live = (t < total) & (valid > 0) & (chosen == width)
    rank = tl.cumsum(live.to(tl.int32), 0) - 1
    fields = tl.arange(0, 8)
    for half in range(halves):
        slot = (rank * slabs + slab) * halves + half
        value = tl.where(fields[None, :] == 0, t[:, None] * 256,
                tl.where(fields[None, :] == 1, e[:, None] * slabs + slab,
                tl.where(fields[None, :] == 2, valid[:, None],
                tl.where(fields[None, :] == 3, half,
                tl.where(fields[None, :] == 4, e[:, None], 0)))))
        ptr = Jobs + ((phase * 5 + cls) * JOB_CAP + slot[:, None]) * 8 + fields[None, :]
        tl.store(ptr, value, live[:, None])
    if slab == 0:
        tl.store(Meta + (phase * 5 + cls) * 2, tl.sum(live.to(tl.int32), 0) * slabs * halves)
        tl.store(Meta + (phase * 5 + cls) * 2 + 1, 0)

def _pa75_buffers(torch, max_tiles, device):
    # Shape bound: every token tile can expand into at most 32 slabs x 2 halves.
    cap = max_tiles * 64
    jobs = torch.empty((2, 5, cap, 8), dtype=torch.int32, device=device)
    meta = torch.empty((2, 5, 2), dtype=torch.int32, device=device)
    return jobs, meta

def _pa75_build(tiles, jobs, meta, max_tiles):
    _pa75_jobs[(48, 5)](tiles, jobs, meta, tr.next_power_of_2(max_tiles), jobs.shape[2], num_warps=4)



class _PA75Native:
    def __init__(self):
        self.library=_pa75_native_module()

    def setup(self):
        grids,resources={},[]
        names=('regs','shared','local','active_blocks','active_clusters','threads')
        for phase in range(2):
            for width in (256,128,64,32,16):
                info=dict(zip(names,self.library.query(width,int(phase==0))))
                hot=width>32
                grid=min(132,(512//info['threads'])*info['active_clusters'])if hot else 132
                assert grid>0 and (not hot or grid%2==0)
                grids[phase,width]=grid
                resources.append(dict(phase=phase,width=width,grid=grid,**info))
        return grids,resources

    def run(self,phase,width,x,y,bank,jobs,meta,grid,stream):
        key='w13'if phase==0 else'w2'
        code,scale,gs=(bank['native_'+key],bank['native_'+key+'_sf'],bank[key+'_gs'])
        assert code.shape[1:]==(64,2048)and scale.shape[1:]==(64,512)
        self.library.run(width,int(phase==0),code.data_ptr(),scale.data_ptr(),gs.data_ptr(),
            jobs.data_ptr(),meta.data_ptr(),y.data_ptr(),x.data_ptr(),x.shape[0],grid,stream.cuda_stream)

def _pa75_experts(x, weights, ids, state, tile=None, normalize_input=False, tuning=None):
    if not (1024 <= x.shape[0] < 8192) or tile is not None:
        return _pa75_previous_experts(x, weights, ids, state, tile, normalize_input, tuning)
    tuning = _config(x.shape[0]) if tuning is None else tuning
    m, bm, r = x.shape[0], 256, x.shape[0] * 8
    block = tuning.get('route_block', 1024)
    c = tr.cdiv(r, block)
    max_tiles = tr.cdiv(r, bm) + 32
    cap = max_tiles * bm
    counts = torch.empty((32, c), device=x.device, dtype=torch.int32)
    tiles = torch.empty(65, device=x.device, dtype=torch.int32)
    sorted_ids = torch.empty(cap, device=x.device, dtype=torch.int32)
    reverse = torch.empty(r, device=x.device, dtype=torch.int32)
    gx = torch.empty((cap, 4096), device=x.device, dtype=torch.bfloat16)
    mid, y, out = torch.empty_like(gx), torch.empty_like(gx), torch.empty_like(x)
    jobs, meta = _pa75_buffers(torch, max_tiles, x.device)
    _route_count[(32, c)](ids, counts, r, c, block, num_warps=tuning.get('route_warps', 4))
    _pa_scatter_gather[(m + 512,)](
        ids, counts, tiles, sorted_ids, reverse, x, gx,
        state.get('pre_expert_raw_w', state['post_expert_w']), r, c, tr.next_power_of_2(c),
        bm, block, normalize_input, num_warps=tuning.get('scatter_warps', 4))
    _pa75_build(tiles, jobs, meta, max_tiles)
    main = torch.cuda.current_stream(x.device)
    streams={256:main,**state['pa46_streams']}
    for width in (128,64,32,16):streams[width].wait_stream(main)
    for width in (256,128,64,32,16):
        stream=streams[width]
        with torch.cuda.stream(stream):
            for phase, source, dest in ((0,gx,mid),(1,mid,y)):
                cls=width.bit_length()-5
                state['pa75_native'].run(phase,width,source,dest,state['bank'],jobs[phase,cls],
                           meta[phase,cls],state['pa75_grids'][phase,width],stream)
    for width in (128,64,32,16):main.wait_stream(streams[width])
    _finalize[(m,)](y, reverse, weights, state['post_expert_w'], out, 4096,
                        num_warps=tuning.get('final_warps', 8))
    return out
_experts=_pa75_experts


# CP525 native shared-decode correction.

_PF525_PREFIX = '\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cstdint>\n#include <vector>\n#include <stdexcept>\nnamespace pf872_medium {\nusing u64=unsigned long long;\nusing bf=__nv_bfloat16;\nconstexpr int WB=0,RB=4608,MAXST=16,MAXRAW=16;\n// Ring depths per job width: narrow jobs keep more K64 groups in flight in the same 110,592-byte ring budget.\ntemplate<int N>struct Depth{static constexpr int ST=N<=32?16:(N<=64?8:4),RAW=N<=16?16:8;};\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned p,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}\n__device__ __forceinline__ void arrive(unsigned p){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(p):"memory");}\n__device__ __forceinline__ void expect(unsigned p,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(bytes):"memory");}\n__device__ __forceinline__ void wait(unsigned p,int ph){asm volatile("{.reg .pred q; again: mbarrier.try_wait.parity.shared::cta.b64 q,[%0],%1; @!q bra.uni again;}"::"r"(p),"r"(ph):"memory");}\n__device__ __forceinline__ void csync(){asm volatile("barrier.cluster.arrive.release.aligned;barrier.cluster.wait.acquire.aligned;":::"memory");}\n__device__ __forceinline__ unsigned sw(int r,int c){return unsigned(r*128+c*2)^unsigned((r&7)*16);}\n__device__ __forceinline__ u64 desc(unsigned p){return u64((p&0x3ffff)>>4)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void copy3(unsigned dst,const CUtensorMap*map,int x,int y,int z,unsigned bar){\n asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3,%4}],[%5];"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(z),"r"(bar):"memory");}\ntemplate<int CL>__device__ __forceinline__ void copya(unsigned dst,const CUtensorMap*map,int x,int y,unsigned bar){\n if constexpr(CL>1)asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0],[%1,{%2,%3}],[%4],%5;"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar),"h"((unsigned short)((1<<CL)-1)):"memory");\n else asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar):"memory");}\ntemplate<int HALF>__device__ __forceinline__ void decode_select(unsigned w,unsigned sf,unsigned(&v)[4]){\n asm volatile("{.reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;.reg .b16 l,h;"\n "prmt.b32 s,%5,0,%6;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,3;and.b32 a1,a1,0x81c081c0;shf.r.wrap.b32 a2,%4,%4,6;and.b32 a2,a2,0x81c081c0;"\n "and.b32 t0,%4,0x001b001b;mul.lo.u32 a3,t0,4228;and.b32 a3,a3,0x81c081c0;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(w),"r"(sf),"n"(HALF?0x4342:0x4140));}\n// pq01 quad-shared scale prep: lane p of each quad builds scale pair p of this half-step, SHFL distributes the four.\n__constant__ unsigned pq_k16=16;\n__device__ __forceinline__ void decode_pair(unsigned w,unsigned x,unsigned(&v)[4]){\n asm volatile("{.reg .b32 sl,sh,a0,a1,a2,a3,t0,t1;.reg .b16 l,h;"\n "mov.b32 {l,h},%5;mov.b32 sl,{l,l};mov.b32 sh,{h,h};"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,3;and.b32 a1,a1,0x81c081c0;shf.r.wrap.b32 a2,%4,%4,6;and.b32 a2,a2,0x81c081c0;"\n "and.b32 t0,%4,0x001b001b;mul.lo.u32 a3,t0,4228;and.b32 a3,a3,0x81c081c0;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(w),"r"(x));}\n__device__ __forceinline__ void quad_decode(unsigned rp,int h,int lane,const unsigned(&words)[4],unsigned(&b)[4][4]){\n unsigned sfw;\n asm volatile("ld.shared.b32 %0,[%1];":"=r"(sfw):"r"(rp+4096+h*256+(lane/4)*8+((lane>>1)&1)*4):"memory");\n const unsigned sel=(lane&1)?0x4342u:0x4140u;\n unsigned x;asm("prmt.b32 %0,%1,0,%2;":"=r"(x):"r"(sfw),"r"(sel));\n x=x*pq_k16+0x60006000u;\n unsigned xs[4];\n #pragma unroll\n for(int j=0;j<4;j++)xs[j]=__shfl_sync(0xffffffffu,x,(lane&28)|j);\n decode_pair(words[0],xs[0],b[0]);decode_pair(words[1],xs[1],b[1]);decode_pair(words[2],xs[2],b[2]);decode_pair(words[3],xs[3],b[3]);\n}\nstruct Args {const int*jobs;const int*count;const float*gs;bf*out;const unsigned*codes;const unsigned short*scales;};\nstruct Sync {u64 ready[MAXST],empty[MAXST],raw[MAXRAW/2],done;};\ntemplate<int N>struct Layout {static constexpr int AB=N*128,STEP=AB+WB,RAWBASE=Depth<N>::ST*STEP,SYNC=(RAWBASE+Depth<N>::RAW*RB+1023)/1024*1024,BYTES=SYNC+1024;};\ntemplate<int N>constexpr bool depth_ok(){constexpr int S=Depth<N>::ST,R=Depth<N>::RAW;\n return S%2==0&&64%S==0&&(64/S)%2==0&&S<=MAXST&&R%2==0&&64%R==0&&(64/R)%2==0&&R<=MAXRAW\n  &&Layout<N>::RAWBASE+R*RB<=Layout<144>::SYNC;}\nstatic_assert(depth_ok<16>()&&depth_ok<32>()&&depth_ok<48>()&&depth_ok<64>()&&depth_ok<80>()&&depth_ok<96>()\n &&depth_ok<112>()&&depth_ok<128>()&&depth_ok<144>()&&Layout<144>::BYTES==111616,"ring depths");\ntemplate<int CL>__device__ __forceinline__ void release(unsigned bar,int lane){\n if((lane&31)<CL){unsigned remote=bar;if constexpr(CL>1){asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(remote):"r"(bar),"r"(lane&31));asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];"::"r"(remote):"memory");}else arrive(remote);}}\n\n\n__device__ __forceinline__ void bulk(unsigned dst,const void*src,int bytes,unsigned bar){\n asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");\n}\ntemplate<int N>__device__ __forceinline__ void raw(unsigned char*sm,Sync*s,const unsigned*cd,const unsigned short*sd,int k,int slab,int quarter){\n constexpr int RAW=Depth<N>::RAW;\n unsigned base=sa(sm+Layout<N>::RAWBASE+(k%RAW)*RB),bar=sa(s->raw+(k%RAW)/2);\n expect(bar,2*RB);\n // Immutable packet: 4096 code bytes followed by 512 scale bytes.\n const unsigned char*packet=reinterpret_cast<const unsigned char*>(cd);\n bulk(base,packet+((size_t(slab)*2+quarter/2)*64+k)*RB,2*RB,bar);\n}\n__device__ __forceinline__ void group128(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("{.reg .b64 d0,d1;mov.b64 d0,%72;add.u64 d1,d0,2;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},d1,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b):"memory");\n}\n\n__device__ __forceinline__ void group256(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("{.reg .b64 d0,d1;mov.b64 d0,%136;add.u64 d1,d0,2;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},d1,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b):"memory");\n}\n\n__device__ __forceinline__ void retain(const unsigned(&a)[2][4]){\n asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),\n                  "r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]):"memory");\n}\n\ntemplate<int N,int CL>__device__ __forceinline__ void producer(unsigned char*sm,Sync*s,const CUtensorMap*ad,const unsigned*cd,const unsigned short*sd,int row,int slab,int quarter,int rank,int seq){\n constexpr int ST=Depth<N>::ST,RAW=Depth<N>::RAW;\n if((threadIdx.x&127)!=0)return;\n // The previous job\'s consumer has retired every group (raw and activation rings free).\n if(seq>0)wait(sa(&s->done),(seq-1)&1);\n for(int k=0;k<RAW;k+=2)raw<N>(sm,s,cd,sd,k,slab,quarter);\n for(int k=0;k<64;k++){\n  int slot=k%ST,ph=(k/ST)&1;\n  if(k>=ST||seq>0)wait(sa(s->empty+slot),ph^1);\n  // All four consumer warps retired the complete K64 group before raw refill.\n  if(k>=ST && (k&1)==0){\n   int next=k-ST+RAW;\n   if(next<64){\n    // Credit for k-ST proves every consumer warp has already decoded\n    // k-ST+1. WGMMA holds register weights, so both raw slots are reusable.\n    raw<N>(sm,s,cd,sd,next,slab,quarter);\n   }\n  }\n  unsigned base=sa(sm+slot*Layout<N>::STEP);\n  expect(sa(s->ready+slot),Layout<N>::AB);\n  if constexpr(N/CL<=256)copya<CL>(base+rank*(Layout<N>::AB/CL),ad,k*64,row+rank*(N/CL),sa(s->ready+slot));\n  else {copya<CL>(base,ad,k*64,row,sa(s->ready+slot));copya<CL>(base+32768,ad,k*64,row+256,sa(s->ready+slot));}\n }\n // ST > RAW: raw pairs k-ST+RAW for k in [64, 64+ST-RAW) still need the credit for group k-ST.\n for(int k=64;k<64+ST-RAW;k+=2){\n  wait(sa(s->empty+k%ST),((k/ST)&1)^1);\n  raw<N>(sm,s,cd,sd,k-ST+RAW,slab,quarter);\n }\n}\ntemplate<int N>__device__ __forceinline__ void single(float(&)[N/2],const unsigned(&)[4][4],u64);\ntemplate<>__device__ __forceinline__ void single<16>(float(&acc)[8],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%24;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<32>(float(&acc)[16],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%32;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<48>(float(&acc)[24],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%40;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%24,%25,%26,%27},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%28,%29,%30,%31},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%32,%33,%34,%35},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%36,%37,%38,%39},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<64>(float(&acc)[32],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%48;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<80>(float(&acc)[40],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%56;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%40,%41,%42,%43},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%44,%45,%46,%47},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%48,%49,%50,%51},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%52,%53,%54,%55},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<96>(float(&acc)[48],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%64;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%48,%49,%50,%51},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%52,%53,%54,%55},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%56,%57,%58,%59},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%60,%61,%62,%63},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<112>(float(&acc)[56],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%72;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%56,%57,%58,%59},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%60,%61,%62,%63},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%64,%65,%66,%67},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%68,%69,%70,%71},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<128>(float(&acc)[64],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%80;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]),"+f"(acc[56]),"+f"(acc[57]),"+f"(acc[58]),"+f"(acc[59]),"+f"(acc[60]),"+f"(acc[61]),"+f"(acc[62]),"+f"(acc[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<144>(float(&acc)[72],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%88;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},{%72,%73,%74,%75},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},{%76,%77,%78,%79},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},{%80,%81,%82,%83},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},{%84,%85,%86,%87},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]),"+f"(acc[56]),"+f"(acc[57]),"+f"(acc[58]),"+f"(acc[59]),"+f"(acc[60]),"+f"(acc[61]),"+f"(acc[62]),"+f"(acc[63]),"+f"(acc[64]),"+f"(acc[65]),"+f"(acc[66]),"+f"(acc[67]),"+f"(acc[68]),"+f"(acc[69]),"+f"(acc[70]),"+f"(acc[71]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\n__device__ __forceinline__ void retain4(const unsigned(&a)[4][4]){\n asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),\n "r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),\n "r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),\n "r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]):"memory");\n}\ntemplate<int N,int CL,int P>__device__ __forceinline__ void step(unsigned char*sm,Sync*s,int k,int wg,int lane,float(&acc)[2][N/2],unsigned(&bank)[2][4][4]){\n constexpr int ST=Depth<N>::ST,RAW=Depth<N>::RAW;\n int slot=k%ST;\n // The first K64 in each pair acquires both contiguous raw packets.\n if((k&1)==0)wait(sa(s->raw+(k%RAW)/2),(k/RAW)&1);\n unsigned rp=sa(sm+Layout<N>::RAWBASE+(k%RAW)*RB);\n #pragma unroll\n for(int h=0;h<2;h++){\n  unsigned words[4],sf[2];\n  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(words[0]),"=r"(words[1]),"=r"(words[2]),"=r"(words[3]):"r"(rp+h*2048+lane*16):"memory");\n  if constexpr(N<=48)quad_decode(rp,h,lane,words,bank[h]);\n  else{\n  asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(sf[0]),"=r"(sf[1]):"r"(rp+4096+h*256+(lane/4)*8):"memory");\n  decode_select<0>(words[0],sf[0],bank[h][0]);decode_select<1>(words[1],sf[0],bank[h][1]);decode_select<0>(words[2],sf[1],bank[h][2]);decode_select<1>(words[3],sf[1],bank[h][3]);\n  }\n  if(h==0)wait(sa(s->ready+slot),(k/ST)&1);\n  single<N>(acc[h],bank[h],desc(sa(sm+slot*Layout<N>::STEP)));\n  // The other half remains live until the new group retires it.\n  retain4(bank[h^1]);\n }\n if(k>0)release<CL>(sa(s->empty+(k-1)%ST),lane);\n}\n\n__device__ __forceinline__ float pf_silu(float g,float u){\n float v;\n asm("{.reg .f32 t,e,d,q;mul.f32 t,%1,0fBFB8AA3B;"\n     "ex2.approx.ftz.f32 e,t;add.f32 d,e,0f3F800000;"\n     "div.full.f32 q,%1,d;mul.f32 %0,q,%2;}"\n     :"=f"(v):"f"(g),"f"(u));\n return v;\n}\ntemplate<int N,int CL,bool FIRST>__device__ __forceinline__ void consumer(unsigned char*sm,Sync*s,Args a,int job,int rank){\n constexpr int NT=FIRST?64:32;\n const volatile int*meta=a.jobs+4*(job/NT);\n int row=meta[0],valid=meta[1],e=meta[2],nt=job%NT,wg=0;\n constexpr int TN=N,R=TN/2;int lane=threadIdx.x&127;float acc[2][R]={};\n unsigned bank[2][4][4]={};\n #pragma unroll 2\n for(int k=0;k<64;k+=2){\n  step<N,CL,0>(sm,s,k,wg,lane,acc,bank);\n  step<N,CL,1>(sm,s,k+1,wg,lane,acc,bank);\n }\n asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n release<CL>(sa(s->empty+(Depth<N>::ST-1)),lane);\n if((lane&31)==0)arrive(sa(&s->done));\n \n\n float gs=a.gs[e]*2251799813685248.f;\n constexpr int BN=FIRST?128/2:128;\n #pragma unroll\n for(int h=0;h<2;h++){\n #pragma unroll\n for(int i=0;i<R;i++){\n  int rr=(lane/32)*16+(lane%32)/4+((i%4)/2)*8;\n  int cc=(lane%4)*2+(i%2)+(i/4)*8;\n  if constexpr(FIRST){\n   if(i%4<2){\n    unsigned gu;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(gu):"f"(acc[h][i+2]*gs),"f"(acc[h][i]*gs));\n    float g=__uint_as_float(gu<<16);\n    float u=__uint_as_float(gu&0xffff0000u);\n    float v=pf_silu(g,u);\n    int col=nt*BN+h*32+(lane/32)*8+(lane%32)/4;\n    float adjacent=__shfl_xor_sync(0xffffffffu,v,4);\n    unsigned packed;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(packed):"f"(adjacent),"f"(v));\n    if((lane&4)==0 && cc<valid)\n     *reinterpret_cast<unsigned*>(a.out+size_t(row+cc)*4096+col)=packed;\n   }\n  }else{\n    float v=acc[h][i]*gs;\n    int col=nt*BN+h*64+rr;\n    float adjacent=__shfl_xor_sync(0xffffffffu,v,4);\n    unsigned packed;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(packed):"f"(adjacent),"f"(v));\n    if((lane&4)==0 && cc<valid)\n     *reinterpret_cast<unsigned*>(a.out+size_t(row+cc)*4096+col)=packed;\n  }\n }\n\n }\n\n}\nstruct Maps {CUtensorMap m[9];};\nstruct BothMaps {Maps gate,down;};\nstruct Inputs {Args gate,down;};\nstruct Mail {u64 ready,empty;int ticket;};\nstatic_assert(sizeof(Sync)<=512&&512+sizeof(Mail)<=1024,"sync block");\n__device__ __forceinline__ int receive(Mail*mail,int seq){\n wait(sa(&mail->ready),seq&1);\n int ticket=*reinterpret_cast<const volatile int*>(&mail->ticket);\n asm volatile("bar.sync 2,128;":::"memory");\n if(threadIdx.x==0)arrive(sa(&mail->empty));\n return ticket;\n}\n__device__ __forceinline__ void publish_gate(Args a,int job){\n // Every writer makes its BF16 intermediate visible to the async proxy.\n asm volatile("fence.proxy.async.global;bar.sync 2,128;":::"memory");\n if(threadIdx.x==0){\n  unsigned old;\n  asm volatile("atom.release.gpu.global.add.u32 %0,[%1],1;":"=r"(old):"l"(a.count+4+job/64):"memory");\n }\n}\n__global__ __launch_bounds__(256,2) void hot(const __grid_constant__ BothMaps allmaps,Inputs inputs){\n extern __shared__ __align__(1024) unsigned char sm[];\n auto*s=reinterpret_cast<Sync*>(sm+Layout<144>::SYNC);\n auto*mail=reinterpret_cast<Mail*>(sm+Layout<144>::SYNC+512);\n if(threadIdx.x<MAXST){init(sa(s->ready+threadIdx.x),1);init(sa(s->empty+threadIdx.x),4);}\n if(threadIdx.x<MAXRAW/2)init(sa(s->raw+threadIdx.x),1);\n if(threadIdx.x==0){init(sa(&s->done),4);init(sa(&mail->ready),1);init(sa(&mail->empty),1);}\n asm volatile("fence.mbarrier_init.release.cluster;barrier.cta.sync 0;":::"memory");\n int panels=*reinterpret_cast<const volatile int*>(inputs.gate.count);\n int gate_total=panels*64,total=panels*96;\n if(threadIdx.x>=128){\n  asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");\n  if(threadIdx.x==128){\n   int seq=0;\n   for(;;){\n    if(seq)wait(sa(&mail->empty),(seq-1)&1);\n    int ticket=atomicAdd(const_cast<int*>(inputs.gate.count)+1,1);\n    mail->ticket=ticket;\n    arrive(sa(&mail->ready));\n    if(ticket>=total)break;\n    bool first=ticket<gate_total;\n    int job=first?ticket:ticket-gate_total;\n    int NT=first?64:32,NS=first?32:16,tile=job/NT,nt=job%NT;\n    Args a=first?inputs.gate:inputs.down;\n    const Maps&maps=first?allmaps.gate:allmaps.down;\n    int row=a.jobs[tile*4],e=a.jobs[tile*4+2],width=a.jobs[tile*4+3];\n    if(!first){\n     unsigned ready;\n     do{\n      asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(ready):"l"(a.count+4+tile):"memory");\n      if(ready<64)__nanosleep(32);\n     }while(ready<64);\n     asm volatile("fence.proxy.async.global;":::"memory");\n    }\n    switch(width){case 16:producer<16,1>(sm,s,&maps.m[0],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 32:producer<32,1>(sm,s,&maps.m[1],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 48:producer<48,1>(sm,s,&maps.m[2],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 64:producer<64,1>(sm,s,&maps.m[3],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 80:producer<80,1>(sm,s,&maps.m[4],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 96:producer<96,1>(sm,s,&maps.m[5],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 112:producer<112,1>(sm,s,&maps.m[6],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 128:producer<128,1>(sm,s,&maps.m[7],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 144:producer<144,1>(sm,s,&maps.m[8],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\n}\n    ++seq;\n   }\n  }\n }else{\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;":::"memory");\n  int seq=0,ticket=receive(mail,seq++);\n  {Args a=inputs.gate;\n   int job=ticket;\n   int width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   while(width==144){\n    consumer<144,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==128){\n    consumer<128,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==112){\n    consumer<112,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==96){\n    consumer<96,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==80){\n    consumer<80,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==64){\n    consumer<64,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==48){\n    consumer<48,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==32){\n    consumer<32,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==16){\n    consumer<16,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n  }\n  {Args a=inputs.down;\n   int job=ticket-gate_total;\n   int width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   while(width==144){\n    consumer<144,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==128){\n    consumer<128,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==112){\n    consumer<112,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==96){\n    consumer<96,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==80){\n    consumer<80,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==64){\n    consumer<64,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==48){\n    consumer<48,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==32){\n    consumer<32,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==16){\n    consumer<16,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n  }\n\n }\n}\ninline void ck(cudaError_t x){if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));}\nCUtensorMap map2(uint64_t ptr,int rows,int box){CUtensorMap m;uint64_t d[2]={4096,uint64_t(rows)},st[1]={8192};uint32_t b[2]={64,uint32_t(box)},el[2]={1,1};\n auto rc=cuTensorMapEncodeTiled(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,d,st,b,el,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);if(rc!=CUDA_SUCCESS)throw std::runtime_error("activation tensor map");return m;}\n\nvoid launch(uint64_t x,uint64_t c13,uint64_t s13,uint64_t g13,\n            uint64_t c2,uint64_t s2,uint64_t g2,uint64_t jobs,uint64_t count,\n            uint64_t mid,uint64_t out,int rows,int grid,uint64_t stream){\n BothMaps maps;\n for(int i=0;i<9;i++){maps.gate.m[i]=map2(x,rows,16*(i+1));maps.down.m[i]=map2(mid,rows,16*(i+1));}\n Inputs args={\n  {(const int*)jobs,(const int*)count,(const float*)g13,(bf*)mid,(const unsigned*)c13,(const unsigned short*)s13},\n  {(const int*)jobs,(const int*)count,(const float*)g2,(bf*)out,(const unsigned*)c2,(const unsigned short*)s2}};\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributeMaxDynamicSharedMemorySize,Layout<144>::BYTES));\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributePreferredSharedMemoryCarveout,100));\n cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(256);\n cfg.dynamicSmemBytes=Layout<144>::BYTES;cfg.stream=(cudaStream_t)stream;\n ck(cudaLaunchKernelEx(&cfg,hot,maps,args));\n}\nstd::vector<int> info(){\n cudaFuncAttributes a{};ck(cudaFuncGetAttributes(&a,hot));\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributeMaxDynamicSharedMemorySize,Layout<144>::BYTES));\n int blocks=0,dev=0,sms=0;\n ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,hot,256,Layout<144>::BYTES));\n ck(cudaGetDevice(&dev));ck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));\n return {a.numRegs,int(a.sharedSizeBytes),int(a.localSizeBytes),Layout<144>::BYTES,blocks,blocks*sms,sms};\n}\n}\n\n\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cstdint>\n#include <vector>\n#include <stdexcept>\nnamespace pf1341sync {\nusing u64=unsigned long long;\nusing bf=__nv_bfloat16;\nconstexpr int WB=0,RB=4608,MAXST=16,MAXRAW=16;\n// Ring depths per job width: narrow jobs keep more K64 groups in flight in the same 110,592-byte ring budget.\ntemplate<int N>struct Depth{static constexpr int ST=N<=32?16:(N<=64?8:4),RAW=N<=16?16:8;};\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned p,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}\n__device__ __forceinline__ void arrive(unsigned p){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(p):"memory");}\n__device__ __forceinline__ void expect(unsigned p,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(bytes):"memory");}\n__device__ __forceinline__ void wait(unsigned p,int ph){asm volatile("{.reg .pred q; again: mbarrier.try_wait.parity.shared::cta.b64 q,[%0],%1; @!q bra.uni again;}"::"r"(p),"r"(ph):"memory");}\n__device__ __forceinline__ void csync(){asm volatile("barrier.cluster.arrive.release.aligned;barrier.cluster.wait.acquire.aligned;":::"memory");}\n__device__ __forceinline__ unsigned sw(int r,int c){return unsigned(r*128+c*2)^unsigned((r&7)*16);}\n__device__ __forceinline__ u64 desc(unsigned p){return u64((p&0x3ffff)>>4)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void copy3(unsigned dst,const CUtensorMap*map,int x,int y,int z,unsigned bar){\n asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3,%4}],[%5];"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(z),"r"(bar):"memory");}\ntemplate<int CL>__device__ __forceinline__ void copya(unsigned dst,const CUtensorMap*map,int x,int y,unsigned bar){\n if constexpr(CL>1)asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0],[%1,{%2,%3}],[%4],%5;"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar),"h"((unsigned short)((1<<CL)-1)):"memory");\n else asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar):"memory");}\ntemplate<int HALF>__device__ __forceinline__ void decode_select(unsigned w,unsigned sf,unsigned(&v)[4]){\n asm volatile("{.reg .b32 s,sl,sh,a0,a1,a2,a3,t0,t1;.reg .b16 l,h;"\n "prmt.b32 s,%5,0,%6;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,3;and.b32 a1,a1,0x81c081c0;shf.r.wrap.b32 a2,%4,%4,6;and.b32 a2,a2,0x81c081c0;"\n "and.b32 t0,%4,0x001b001b;mul.lo.u32 a3,t0,4228;and.b32 a3,a3,0x81c081c0;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(w),"r"(sf),"n"(HALF?0x4342:0x4140));}\n// pq01 quad-shared scale prep: lane p of each quad builds scale pair p of this half-step, SHFL distributes the four.\n__constant__ unsigned pq_k16=16;\n__device__ __forceinline__ void decode_pair(unsigned w,unsigned x,unsigned(&v)[4]){\n asm volatile("{.reg .b32 sl,sh,a0,a1,a2,a3,t0,t1;.reg .b16 l,h;"\n "mov.b32 {l,h},%5;mov.b32 sl,{l,l};mov.b32 sh,{h,h};"\n "and.b32 a0,%4,0x81c081c0;shf.r.wrap.b32 a1,%4,%4,3;and.b32 a1,a1,0x81c081c0;shf.r.wrap.b32 a2,%4,%4,6;and.b32 a2,a2,0x81c081c0;"\n "and.b32 t0,%4,0x001b001b;mul.lo.u32 a3,t0,4228;and.b32 a3,a3,0x81c081c0;"\n "mul.rn.bf16x2 %0,a0,sl;mul.rn.bf16x2 %1,a1,sh;mul.rn.bf16x2 %2,a2,sl;mul.rn.bf16x2 %3,a3,sh;}"\n :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(w),"r"(x));}\n__device__ __forceinline__ void quad_decode(unsigned rp,int h,int lane,const unsigned(&words)[4],unsigned(&b)[4][4]){\n unsigned sfw;\n asm volatile("ld.shared.b32 %0,[%1];":"=r"(sfw):"r"(rp+4096+h*256+(lane/4)*8+((lane>>1)&1)*4):"memory");\n const unsigned sel=(lane&1)?0x4342u:0x4140u;\n unsigned x;asm("prmt.b32 %0,%1,0,%2;":"=r"(x):"r"(sfw),"r"(sel));\n x=x*pq_k16+0x60006000u;\n unsigned xs[4];\n #pragma unroll\n for(int j=0;j<4;j++)xs[j]=__shfl_sync(0xffffffffu,x,(lane&28)|j);\n decode_pair(words[0],xs[0],b[0]);decode_pair(words[1],xs[1],b[1]);decode_pair(words[2],xs[2],b[2]);decode_pair(words[3],xs[3],b[3]);\n}\nstruct Args {const int*jobs;const int*count;const float*gs;bf*out;const unsigned*codes;const unsigned short*scales;};\nstruct Sync {u64 ready[MAXST],empty[MAXST],raw[MAXRAW/2],done;};\ntemplate<int N>struct Layout {static constexpr int AB=N*128,STEP=AB+WB,RAWBASE=Depth<N>::ST*STEP,SYNC=(RAWBASE+Depth<N>::RAW*RB+1023)/1024*1024,BYTES=SYNC+1024;};\ntemplate<int N>constexpr bool depth_ok(){constexpr int S=Depth<N>::ST,R=Depth<N>::RAW;\n return S%2==0&&64%S==0&&(64/S)%2==0&&S<=MAXST&&R%2==0&&64%R==0&&(64/R)%2==0&&R<=MAXRAW\n  &&Layout<N>::RAWBASE+R*RB<=Layout<144>::SYNC;}\nstatic_assert(depth_ok<16>()&&depth_ok<32>()&&depth_ok<48>()&&depth_ok<64>()&&depth_ok<80>()&&depth_ok<96>()\n &&depth_ok<112>()&&depth_ok<128>()&&depth_ok<144>()&&Layout<144>::BYTES==111616,"ring depths");\ntemplate<int CL>__device__ __forceinline__ void release(unsigned bar,int lane){\n if((lane&31)<CL){unsigned remote=bar;if constexpr(CL>1){asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(remote):"r"(bar),"r"(lane&31));asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];"::"r"(remote):"memory");}else arrive(remote);}}\n\n\n__device__ __forceinline__ void bulk(unsigned dst,const void*src,int bytes,unsigned bar){\n asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");\n}\ntemplate<int N>__device__ __forceinline__ void raw(unsigned char*sm,Sync*s,const unsigned*cd,const unsigned short*sd,int k,int slab,int quarter){\n constexpr int RAW=Depth<N>::RAW;\n unsigned base=sa(sm+Layout<N>::RAWBASE+(k%RAW)*RB),bar=sa(s->raw+(k%RAW)/2);\n expect(bar,2*RB);\n // Immutable packet: 4096 code bytes followed by 512 scale bytes.\n const unsigned char*packet=reinterpret_cast<const unsigned char*>(cd);\n bulk(base,packet+((size_t(slab)*2+quarter/2)*64+k)*RB,2*RB,bar);\n}\n__device__ __forceinline__ void group128(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("{.reg .b64 d0,d1;mov.b64 d0,%72;add.u64 d1,d0,2;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},d1,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b):"memory");\n}\n\n__device__ __forceinline__ void group256(float*d,const unsigned(&a)[2][4],u64 b){\n asm volatile("{.reg .b64 d0,d1;mov.b64 d0,%136;add.u64 d1,d0,2;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%132,%133,%134,%135},d1,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(b):"memory");\n}\n\n__device__ __forceinline__ void retain(const unsigned(&a)[2][4]){\n asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),\n                  "r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]):"memory");\n}\n\ntemplate<int N,int CL>__device__ __forceinline__ void producer(unsigned char*sm,Sync*s,const CUtensorMap*ad,const unsigned*cd,const unsigned short*sd,int row,int slab,int quarter,int rank,int seq){\n constexpr int ST=Depth<N>::ST,RAW=Depth<N>::RAW;\n if((threadIdx.x&127)!=0)return;\n // The previous job\'s consumer has retired every group (raw and activation rings free).\n if(seq>0)wait(sa(&s->done),(seq-1)&1);\n for(int k=0;k<RAW;k+=2)raw<N>(sm,s,cd,sd,k,slab,quarter);\n for(int k=0;k<64;k++){\n  int slot=k%ST,ph=(k/ST)&1;\n  if(k>=ST||seq>0)wait(sa(s->empty+slot),ph^1);\n  // All four consumer warps retired the complete K64 group before raw refill.\n  if(k>=ST && (k&1)==0){\n   int next=k-ST+RAW;\n   if(next<64){\n    // Credit for k-ST proves every consumer warp has already decoded\n    // k-ST+1. WGMMA holds register weights, so both raw slots are reusable.\n    raw<N>(sm,s,cd,sd,next,slab,quarter);\n   }\n  }\n  unsigned base=sa(sm+slot*Layout<N>::STEP);\n  expect(sa(s->ready+slot),Layout<N>::AB);\n  if constexpr(N/CL<=256)copya<CL>(base+rank*(Layout<N>::AB/CL),ad,k*64,row+rank*(N/CL),sa(s->ready+slot));\n  else {copya<CL>(base,ad,k*64,row,sa(s->ready+slot));copya<CL>(base+32768,ad,k*64,row+256,sa(s->ready+slot));}\n }\n // ST > RAW: raw pairs k-ST+RAW for k in [64, 64+ST-RAW) still need the credit for group k-ST.\n for(int k=64;k<64+ST-RAW;k+=2){\n  wait(sa(s->empty+k%ST),((k/ST)&1)^1);\n  raw<N>(sm,s,cd,sd,k-ST+RAW,slab,quarter);\n }\n}\ntemplate<int N>__device__ __forceinline__ void single(float(&)[N/2],const unsigned(&)[4][4],u64);\ntemplate<>__device__ __forceinline__ void single<16>(float(&acc)[8],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%24;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%12,%13,%14,%15},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<32>(float(&acc)[16],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%32;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%20,%21,%22,%23},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%24,%25,%26,%27},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%28,%29,%30,%31},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<48>(float(&acc)[24],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%40;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%24,%25,%26,%27},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%28,%29,%30,%31},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%32,%33,%34,%35},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%36,%37,%38,%39},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<64>(float(&acc)[32],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%48;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%36,%37,%38,%39},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%40,%41,%42,%43},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%44,%45,%46,%47},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<80>(float(&acc)[40],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%56;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%40,%41,%42,%43},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%44,%45,%46,%47},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%48,%49,%50,%51},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},{%52,%53,%54,%55},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<96>(float(&acc)[48],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%64;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%48,%49,%50,%51},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%52,%53,%54,%55},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%56,%57,%58,%59},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%60,%61,%62,%63},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<112>(float(&acc)[56],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%72;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%56,%57,%58,%59},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%60,%61,%62,%63},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%64,%65,%66,%67},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},{%68,%69,%70,%71},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<128>(float(&acc)[64],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%80;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%68,%69,%70,%71},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%72,%73,%74,%75},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%76,%77,%78,%79},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]),"+f"(acc[56]),"+f"(acc[57]),"+f"(acc[58]),"+f"(acc[59]),"+f"(acc[60]),"+f"(acc[61]),"+f"(acc[62]),"+f"(acc[63]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\ntemplate<>__device__ __forceinline__ void single<144>(float(&acc)[72],const unsigned(&a)[4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%88;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},{%72,%73,%74,%75},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},{%76,%77,%78,%79},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},{%80,%81,%82,%83},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},{%84,%85,%86,%87},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]),"+f"(acc[56]),"+f"(acc[57]),"+f"(acc[58]),"+f"(acc[59]),"+f"(acc[60]),"+f"(acc[61]),"+f"(acc[62]),"+f"(acc[63]),"+f"(acc[64]),"+f"(acc[65]),"+f"(acc[66]),"+f"(acc[67]),"+f"(acc[68]),"+f"(acc[69]),"+f"(acc[70]),"+f"(acc[71]):"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),"l"(b):"memory");\n}\n__device__ __forceinline__ void retain4(const unsigned(&a)[4][4]){\n asm volatile(""::"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),\n "r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),\n "r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),\n "r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]):"memory");\n}\ntemplate<int N,int CL,int P>__device__ __forceinline__ void step(unsigned char*sm,Sync*s,int k,int wg,int lane,float(&acc)[2][N/2],unsigned(&bank)[2][4][4]){\n constexpr int ST=Depth<N>::ST,RAW=Depth<N>::RAW;\n int slot=k%ST;\n // The first K64 in each pair acquires both contiguous raw packets.\n if((k&1)==0)wait(sa(s->raw+(k%RAW)/2),(k/RAW)&1);\n unsigned rp=sa(sm+Layout<N>::RAWBASE+(k%RAW)*RB);\n #pragma unroll\n for(int h=0;h<2;h++){\n  unsigned words[4],sf[2];\n  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(words[0]),"=r"(words[1]),"=r"(words[2]),"=r"(words[3]):"r"(rp+h*2048+lane*16):"memory");\n  if constexpr(N<=48)quad_decode(rp,h,lane,words,bank[h]);\n  else{\n  asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(sf[0]),"=r"(sf[1]):"r"(rp+4096+h*256+(lane/4)*8):"memory");\n  decode_select<0>(words[0],sf[0],bank[h][0]);decode_select<1>(words[1],sf[0],bank[h][1]);decode_select<0>(words[2],sf[1],bank[h][2]);decode_select<1>(words[3],sf[1],bank[h][3]);\n  }\n  if(h==0)wait(sa(s->ready+slot),(k/ST)&1);\n  single<N>(acc[h],bank[h],desc(sa(sm+slot*Layout<N>::STEP)));\n  // The other half remains live until the new group retires it.\n  retain4(bank[h^1]);\n }\n if(k>0)release<CL>(sa(s->empty+(k-1)%ST),lane);\n}\n\n__device__ __forceinline__ float pf_silu(float g,float u){\n float v;\n asm("{.reg .f32 t,e,d,q;mul.f32 t,%1,0fBFB8AA3B;"\n     "ex2.approx.ftz.f32 e,t;add.f32 d,e,0f3F800000;"\n     "div.full.f32 q,%1,d;mul.f32 %0,q,%2;}"\n     :"=f"(v):"f"(g),"f"(u));\n return v;\n}\ntemplate<int N>__device__ __forceinline__ void grouped(float(&)[2][N/2],const unsigned(&)[2][4][4],u64);\ntemplate<>__device__ __forceinline__ void grouped<16>(float(&acc)[2][8],const unsigned(&a)[2][4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%48;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17,%18,%19},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%20,%21,%22,%23},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%24,%25,%26,%27},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},{%28,%29,%30,%31},d3,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15},{%32,%33,%34,%35},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15},{%36,%37,%38,%39},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15},{%40,%41,%42,%43},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15},{%44,%45,%46,%47},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[0][4]),"+f"(acc[0][5]),"+f"(acc[0][6]),"+f"(acc[0][7]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[1][4]),"+f"(acc[1][5]),"+f"(acc[1][6]),"+f"(acc[1][7]):"r"(a[0][0][0]),"r"(a[0][0][1]),"r"(a[0][0][2]),"r"(a[0][0][3]),"r"(a[0][1][0]),"r"(a[0][1][1]),"r"(a[0][1][2]),"r"(a[0][1][3]),"r"(a[0][2][0]),"r"(a[0][2][1]),"r"(a[0][2][2]),"r"(a[0][2][3]),"r"(a[0][3][0]),"r"(a[0][3][1]),"r"(a[0][3][2]),"r"(a[0][3][3]),"r"(a[1][0][0]),"r"(a[1][0][1]),"r"(a[1][0][2]),"r"(a[1][0][3]),"r"(a[1][1][0]),"r"(a[1][1][1]),"r"(a[1][1][2]),"r"(a[1][1][3]),"r"(a[1][2][0]),"r"(a[1][2][1]),"r"(a[1][2][2]),"r"(a[1][2][3]),"r"(a[1][3][0]),"r"(a[1][3][1]),"r"(a[1][3][2]),"r"(a[1][3][3]),"l"(b):"memory");\n}\n\ntemplate<>__device__ __forceinline__ void grouped<32>(float(&acc)[2][16],const unsigned(&a)[2][4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%64;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%32,%33,%34,%35},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%36,%37,%38,%39},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%40,%41,%42,%43},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%44,%45,%46,%47},d3,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%48,%49,%50,%51},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%52,%53,%54,%55},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%56,%57,%58,%59},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%60,%61,%62,%63},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[0][4]),"+f"(acc[0][5]),"+f"(acc[0][6]),"+f"(acc[0][7]),"+f"(acc[0][8]),"+f"(acc[0][9]),"+f"(acc[0][10]),"+f"(acc[0][11]),"+f"(acc[0][12]),"+f"(acc[0][13]),"+f"(acc[0][14]),"+f"(acc[0][15]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[1][4]),"+f"(acc[1][5]),"+f"(acc[1][6]),"+f"(acc[1][7]),"+f"(acc[1][8]),"+f"(acc[1][9]),"+f"(acc[1][10]),"+f"(acc[1][11]),"+f"(acc[1][12]),"+f"(acc[1][13]),"+f"(acc[1][14]),"+f"(acc[1][15]):"r"(a[0][0][0]),"r"(a[0][0][1]),"r"(a[0][0][2]),"r"(a[0][0][3]),"r"(a[0][1][0]),"r"(a[0][1][1]),"r"(a[0][1][2]),"r"(a[0][1][3]),"r"(a[0][2][0]),"r"(a[0][2][1]),"r"(a[0][2][2]),"r"(a[0][2][3]),"r"(a[0][3][0]),"r"(a[0][3][1]),"r"(a[0][3][2]),"r"(a[0][3][3]),"r"(a[1][0][0]),"r"(a[1][0][1]),"r"(a[1][0][2]),"r"(a[1][0][3]),"r"(a[1][1][0]),"r"(a[1][1][1]),"r"(a[1][1][2]),"r"(a[1][1][3]),"r"(a[1][2][0]),"r"(a[1][2][1]),"r"(a[1][2][2]),"r"(a[1][2][3]),"r"(a[1][3][0]),"r"(a[1][3][1]),"r"(a[1][3][2]),"r"(a[1][3][3]),"l"(b):"memory");\n}\n\ntemplate<>__device__ __forceinline__ void grouped<48>(float(&acc)[2][24],const unsigned(&a)[2][4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%80;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%48,%49,%50,%51},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%52,%53,%54,%55},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%56,%57,%58,%59},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},{%60,%61,%62,%63},d3,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%64,%65,%66,%67},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%68,%69,%70,%71},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%72,%73,%74,%75},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},{%76,%77,%78,%79},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[0][4]),"+f"(acc[0][5]),"+f"(acc[0][6]),"+f"(acc[0][7]),"+f"(acc[0][8]),"+f"(acc[0][9]),"+f"(acc[0][10]),"+f"(acc[0][11]),"+f"(acc[0][12]),"+f"(acc[0][13]),"+f"(acc[0][14]),"+f"(acc[0][15]),"+f"(acc[0][16]),"+f"(acc[0][17]),"+f"(acc[0][18]),"+f"(acc[0][19]),"+f"(acc[0][20]),"+f"(acc[0][21]),"+f"(acc[0][22]),"+f"(acc[0][23]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[1][4]),"+f"(acc[1][5]),"+f"(acc[1][6]),"+f"(acc[1][7]),"+f"(acc[1][8]),"+f"(acc[1][9]),"+f"(acc[1][10]),"+f"(acc[1][11]),"+f"(acc[1][12]),"+f"(acc[1][13]),"+f"(acc[1][14]),"+f"(acc[1][15]),"+f"(acc[1][16]),"+f"(acc[1][17]),"+f"(acc[1][18]),"+f"(acc[1][19]),"+f"(acc[1][20]),"+f"(acc[1][21]),"+f"(acc[1][22]),"+f"(acc[1][23]):"r"(a[0][0][0]),"r"(a[0][0][1]),"r"(a[0][0][2]),"r"(a[0][0][3]),"r"(a[0][1][0]),"r"(a[0][1][1]),"r"(a[0][1][2]),"r"(a[0][1][3]),"r"(a[0][2][0]),"r"(a[0][2][1]),"r"(a[0][2][2]),"r"(a[0][2][3]),"r"(a[0][3][0]),"r"(a[0][3][1]),"r"(a[0][3][2]),"r"(a[0][3][3]),"r"(a[1][0][0]),"r"(a[1][0][1]),"r"(a[1][0][2]),"r"(a[1][0][3]),"r"(a[1][1][0]),"r"(a[1][1][1]),"r"(a[1][1][2]),"r"(a[1][1][3]),"r"(a[1][2][0]),"r"(a[1][2][1]),"r"(a[1][2][2]),"r"(a[1][2][3]),"r"(a[1][3][0]),"r"(a[1][3][1]),"r"(a[1][3][2]),"r"(a[1][3][3]),"l"(b):"memory");\n}\n\ntemplate<>__device__ __forceinline__ void grouped<64>(float(&acc)[2][32],const unsigned(&a)[2][4][4],u64 b){\n asm volatile("{.reg .b64 d0,d1,d2,d3;mov.b64 d0,%96;add.u64 d1,d0,2;add.u64 d2,d0,4;add.u64 d3,d0,6;wgmma.fence.sync.aligned;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%64,%65,%66,%67},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%68,%69,%70,%71},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%72,%73,%74,%75},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%76,%77,%78,%79},d3,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%80,%81,%82,%83},d0,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%84,%85,%86,%87},d1,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%88,%89,%90,%91},d2,1,1,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%92,%93,%94,%95},d3,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[0][4]),"+f"(acc[0][5]),"+f"(acc[0][6]),"+f"(acc[0][7]),"+f"(acc[0][8]),"+f"(acc[0][9]),"+f"(acc[0][10]),"+f"(acc[0][11]),"+f"(acc[0][12]),"+f"(acc[0][13]),"+f"(acc[0][14]),"+f"(acc[0][15]),"+f"(acc[0][16]),"+f"(acc[0][17]),"+f"(acc[0][18]),"+f"(acc[0][19]),"+f"(acc[0][20]),"+f"(acc[0][21]),"+f"(acc[0][22]),"+f"(acc[0][23]),"+f"(acc[0][24]),"+f"(acc[0][25]),"+f"(acc[0][26]),"+f"(acc[0][27]),"+f"(acc[0][28]),"+f"(acc[0][29]),"+f"(acc[0][30]),"+f"(acc[0][31]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[1][4]),"+f"(acc[1][5]),"+f"(acc[1][6]),"+f"(acc[1][7]),"+f"(acc[1][8]),"+f"(acc[1][9]),"+f"(acc[1][10]),"+f"(acc[1][11]),"+f"(acc[1][12]),"+f"(acc[1][13]),"+f"(acc[1][14]),"+f"(acc[1][15]),"+f"(acc[1][16]),"+f"(acc[1][17]),"+f"(acc[1][18]),"+f"(acc[1][19]),"+f"(acc[1][20]),"+f"(acc[1][21]),"+f"(acc[1][22]),"+f"(acc[1][23]),"+f"(acc[1][24]),"+f"(acc[1][25]),"+f"(acc[1][26]),"+f"(acc[1][27]),"+f"(acc[1][28]),"+f"(acc[1][29]),"+f"(acc[1][30]),"+f"(acc[1][31]):"r"(a[0][0][0]),"r"(a[0][0][1]),"r"(a[0][0][2]),"r"(a[0][0][3]),"r"(a[0][1][0]),"r"(a[0][1][1]),"r"(a[0][1][2]),"r"(a[0][1][3]),"r"(a[0][2][0]),"r"(a[0][2][1]),"r"(a[0][2][2]),"r"(a[0][2][3]),"r"(a[0][3][0]),"r"(a[0][3][1]),"r"(a[0][3][2]),"r"(a[0][3][3]),"r"(a[1][0][0]),"r"(a[1][0][1]),"r"(a[1][0][2]),"r"(a[1][0][3]),"r"(a[1][1][0]),"r"(a[1][1][1]),"r"(a[1][1][2]),"r"(a[1][1][3]),"r"(a[1][2][0]),"r"(a[1][2][1]),"r"(a[1][2][2]),"r"(a[1][2][3]),"r"(a[1][3][0]),"r"(a[1][3][1]),"r"(a[1][3][2]),"r"(a[1][3][3]),"l"(b):"memory");\n}\n\n\ntemplate<int N,int CL,int P>__device__ __forceinline__ void grouped_step(unsigned char*sm,Sync*s,int k,int lane,float(&acc)[2][N/2],unsigned(&bank)[2][2][4][4]){\n constexpr int ST=Depth<N>::ST,RAW=Depth<N>::RAW;\n int slot=k%ST;\n if((k&1)==0)wait(sa(s->raw+(k%RAW)/2),(k/RAW)&1);\n unsigned rp=sa(sm+Layout<N>::RAWBASE+(k%RAW)*RB);\n #pragma unroll\n for(int h=0;h<2;h++){\n  unsigned words[4],sf[2];\n  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(words[0]),"=r"(words[1]),"=r"(words[2]),"=r"(words[3]):"r"(rp+h*2048+lane*16):"memory");\n  if constexpr(N<=48)quad_decode(rp,h,lane,words,bank[P][h]);\n  else{\n  asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(sf[0]),"=r"(sf[1]):"r"(rp+4096+h*256+(lane/4)*8):"memory");\n  decode_select<0>(words[0],sf[0],bank[P][h][0]);decode_select<1>(words[1],sf[0],bank[P][h][1]);\n  decode_select<0>(words[2],sf[1],bank[P][h][2]);decode_select<1>(words[3],sf[1],bank[P][h][3]);\n  }\n }\n wait(sa(s->ready+slot),(k/ST)&1);\n grouped<N>(acc,bank[P],desc(sa(sm+slot*Layout<N>::STEP)));\n // Keep the preceding K64 bank live through retirement, preventing early reuse.\n retain4(bank[P^1][0]);retain4(bank[P^1][1]);\n if(k>0)release<CL>(sa(s->empty+(k-1)%ST),lane);\n}\n\ntemplate<int N,int CL,bool FIRST>__device__ __forceinline__ void consumer(unsigned char*sm,Sync*s,Args a,int job,int rank){\n constexpr int NT=FIRST?64:32;\n const volatile int*meta=a.jobs+4*(job/NT);\n int row=meta[0],valid=meta[1],e=meta[2],nt=job%NT,wg=0;\n constexpr int TN=N,R=TN/2;int lane=threadIdx.x&127;float acc[2][R]={};\n if constexpr(N<=64){\n  unsigned bank[2][2][4][4]={};\n  #pragma unroll 2\n  for(int k=0;k<64;k+=2){\n   grouped_step<N,CL,0>(sm,s,k,lane,acc,bank);\n   grouped_step<N,CL,1>(sm,s,k+1,lane,acc,bank);\n  }\n }else{\n unsigned bank[2][4][4]={};\n #pragma unroll 2\n for(int k=0;k<64;k+=2){\n  step<N,CL,0>(sm,s,k,wg,lane,acc,bank);\n  step<N,CL,1>(sm,s,k+1,wg,lane,acc,bank);\n }\n }\n asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n release<CL>(sa(s->empty+(Depth<N>::ST-1)),lane);\n if((lane&31)==0)arrive(sa(&s->done));\n \n\n float gs=a.gs[e]*2251799813685248.f;\n constexpr int BN=FIRST?128/2:128;\n #pragma unroll\n for(int h=0;h<2;h++){\n #pragma unroll\n for(int i=0;i<R;i++){\n  int rr=(lane/32)*16+(lane%32)/4+((i%4)/2)*8;\n  int cc=(lane%4)*2+(i%2)+(i/4)*8;\n  if constexpr(FIRST){\n   if(i%4<2){\n    unsigned gu;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(gu):"f"(acc[h][i+2]*gs),"f"(acc[h][i]*gs));\n    float g=__uint_as_float(gu<<16);\n    float u=__uint_as_float(gu&0xffff0000u);\n    float v=pf_silu(g,u);\n    int col=nt*BN+h*32+(lane/32)*8+(lane%32)/4;\n    float adjacent=__shfl_xor_sync(0xffffffffu,v,4);\n    unsigned packed;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(packed):"f"(adjacent),"f"(v));\n    if((lane&4)==0 && cc<valid)\n     *reinterpret_cast<unsigned*>(a.out+size_t(row+cc)*4096+col)=packed;\n   }\n  }else{\n    float v=acc[h][i]*gs;\n    int col=nt*BN+h*64+rr;\n    float adjacent=__shfl_xor_sync(0xffffffffu,v,4);\n    unsigned packed;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(packed):"f"(adjacent),"f"(v));\n    if((lane&4)==0 && cc<valid)\n     *reinterpret_cast<unsigned*>(a.out+size_t(row+cc)*4096+col)=packed;\n  }\n }\n\n }\n\n}\nstruct Maps {CUtensorMap m[9];};\nstruct BothMaps {Maps gate,down;};\nstruct Inputs {Args gate,down;};\nstruct Mail {u64 ready,empty;int ticket;};\nstatic_assert(sizeof(Sync)<=512&&512+sizeof(Mail)<=1024,"sync block");\n__device__ __forceinline__ int receive(Mail*mail,int seq){\n wait(sa(&mail->ready),seq&1);\n int ticket=*reinterpret_cast<const volatile int*>(&mail->ticket);\n asm volatile("bar.sync 2,128;":::"memory");\n if(threadIdx.x==0)arrive(sa(&mail->empty));\n return ticket;\n}\n__device__ __forceinline__ void publish_gate(Args a,int job){\n // Every writer makes its BF16 intermediate visible to the async proxy.\n asm volatile("fence.proxy.async.global;bar.sync 2,128;":::"memory");\n if(threadIdx.x==0){\n  unsigned old;\n  asm volatile("atom.release.gpu.global.add.u32 %0,[%1],1;":"=r"(old):"l"(a.count+4+job/64):"memory");\n }\n}\n__global__ __launch_bounds__(256,2) void hot(const __grid_constant__ BothMaps allmaps,Inputs inputs){\n extern __shared__ __align__(1024) unsigned char sm[];\n auto*s=reinterpret_cast<Sync*>(sm+Layout<144>::SYNC);\n auto*mail=reinterpret_cast<Mail*>(sm+Layout<144>::SYNC+512);\n if(threadIdx.x<MAXST){init(sa(s->ready+threadIdx.x),1);init(sa(s->empty+threadIdx.x),4);}\n if(threadIdx.x<MAXRAW/2)init(sa(s->raw+threadIdx.x),1);\n if(threadIdx.x==0){init(sa(&s->done),4);init(sa(&mail->ready),1);init(sa(&mail->empty),1);}\n asm volatile("fence.mbarrier_init.release.cluster;barrier.cta.sync 0;":::"memory");\n int panels=*reinterpret_cast<const volatile int*>(inputs.gate.count);\n int gate_total=panels*64,total=panels*96;\n if(threadIdx.x>=128){\n  asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");\n  if(threadIdx.x==128){\n   int seq=0;\n   // Queues WG, NG, WD, ND; narrow SMs (smid < X) draw NG then ND, the others WG, NG, WD, ND.\n   int*cnt=const_cast<int*>(inputs.gate.count);\n   const int pwx=*reinterpret_cast<const volatile int*>(cnt+2),xoff=*reinterpret_cast<const volatile int*>(cnt+3);\n   const int PW=pwx&0xffff,X=pwx>>16,PN=panels-PW;\n   unsigned smid;asm volatile("mov.u32 %0,%%smid;":"=r"(smid));\n   const int slot=atomicAdd(cnt+3+xoff+5+int(smid),1);\n   const bool narrow=(slot&1)&&int(smid)<X;\n   int stage=narrow?1:0;\n   for(;;){\n    if(seq)wait(sa(&mail->empty),(seq-1)&1);\n    int ticket=total;\n    while(stage<4){\n     if(narrow&&stage==2){stage=3;continue;}\n     const int n=stage==0?PW*64:stage==1?PN*64:stage==2?PW*32:PN*32;\n     if(n>0){\n      const int c=atomicAdd(stage==0?cnt+1:cnt+3+xoff+stage,1);\n      if(c<n){ticket=stage==0?c:stage==1?PW*64+c:stage==2?gate_total+c:gate_total+PW*32+c;break;}\n     }\n     ++stage;\n    }\n    mail->ticket=ticket;\n    arrive(sa(&mail->ready));\n    if(ticket>=total)break;\n    bool first=ticket<gate_total;\n    int job=first?ticket:ticket-gate_total;\n    int NT=first?64:32,NS=first?32:16,tile=job/NT,nt=job%NT;\n    Args a=first?inputs.gate:inputs.down;\n    const Maps&maps=first?allmaps.gate:allmaps.down;\n    int row=a.jobs[tile*4],e=a.jobs[tile*4+2],width=a.jobs[tile*4+3];\n    if(!first){\n     unsigned ready;\n     do{\n      asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(ready):"l"(a.count+4+tile):"memory");\n      if(ready<64)__nanosleep(32);\n     }while(ready<64);\n     asm volatile("fence.proxy.async.global;":::"memory");\n    }\n    switch(width){case 16:producer<16,1>(sm,s,&maps.m[0],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 32:producer<32,1>(sm,s,&maps.m[1],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 48:producer<48,1>(sm,s,&maps.m[2],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 64:producer<64,1>(sm,s,&maps.m[3],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 80:producer<80,1>(sm,s,&maps.m[4],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 96:producer<96,1>(sm,s,&maps.m[5],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 112:producer<112,1>(sm,s,&maps.m[6],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 128:producer<128,1>(sm,s,&maps.m[7],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 144:producer<144,1>(sm,s,&maps.m[8],a.codes,a.scales,row,e*NS+nt/2,2*(nt%2),0,seq);break;\n}\n    ++seq;\n   }\n  }\n }else{\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;":::"memory");\n  int seq=0,ticket=receive(mail,seq++);\n  {Args a=inputs.gate;\n   int job=ticket;\n   int width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   while(width==144){\n    consumer<144,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==128){\n    consumer<128,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==112){\n    consumer<112,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==96){\n    consumer<96,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==80){\n    consumer<80,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==64){\n    consumer<64,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==48){\n    consumer<48,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==32){\n    consumer<32,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n   while(width==16){\n    consumer<16,1,true>(sm,s,a,job,0);\n    publish_gate(a,job);\n    ticket=receive(mail,seq++);\n    job=ticket;\n    width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   }\n  }\n  {Args a=inputs.down;\n   int job=ticket-gate_total;\n   int width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   while(width==144){\n    consumer<144,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==128){\n    consumer<128,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==112){\n    consumer<112,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==96){\n    consumer<96,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==80){\n    consumer<80,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==64){\n    consumer<64,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==48){\n    consumer<48,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==32){\n    consumer<32,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n   while(width==16){\n    consumer<16,1,false>(sm,s,a,job,0);\n    ticket=receive(mail,seq++);\n    job=ticket-gate_total;\n    width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   }\n  }\n\n }\n}\ninline void ck(cudaError_t x){if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));}\nCUtensorMap map2(uint64_t ptr,int rows,int box){CUtensorMap m;uint64_t d[2]={4096,uint64_t(rows)},st[1]={8192};uint32_t b[2]={64,uint32_t(box)},el[2]={1,1};\n auto rc=cuTensorMapEncodeTiled(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,d,st,b,el,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);if(rc!=CUDA_SUCCESS)throw std::runtime_error("activation tensor map");return m;}\n\nvoid launch(uint64_t x,uint64_t c13,uint64_t s13,uint64_t g13,\n            uint64_t c2,uint64_t s2,uint64_t g2,uint64_t jobs,uint64_t count,\n            uint64_t mid,uint64_t out,int rows,int grid,uint64_t stream){\n BothMaps maps;\n for(int i=0;i<9;i++){maps.gate.m[i]=map2(x,rows,16*(i+1));maps.down.m[i]=map2(mid,rows,16*(i+1));}\n Inputs args={\n  {(const int*)jobs,(const int*)count,(const float*)g13,(bf*)mid,(const unsigned*)c13,(const unsigned short*)s13},\n  {(const int*)jobs,(const int*)count,(const float*)g2,(bf*)out,(const unsigned*)c2,(const unsigned short*)s2}};\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributeMaxDynamicSharedMemorySize,Layout<144>::BYTES));\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributePreferredSharedMemoryCarveout,100));\n cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(256);\n cfg.dynamicSmemBytes=Layout<144>::BYTES;cfg.stream=(cudaStream_t)stream;\n ck(cudaLaunchKernelEx(&cfg,hot,maps,args));\n}\nstd::vector<int> info(){\n cudaFuncAttributes a{};ck(cudaFuncGetAttributes(&a,hot));\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributeMaxDynamicSharedMemorySize,Layout<144>::BYTES));\n int blocks=0,dev=0,sms=0;\n ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,hot,256,Layout<144>::BYTES));\n ck(cudaGetDevice(&dev));ck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));\n return {a.numRegs,int(a.sharedSizeBytes),int(a.localSizeBytes),Layout<144>::BYTES,blocks,blocks*sms,sms};\n}\n}\n\nvoid pf1341sync_fused(uint64_t x,uint64_t c13,uint64_t s13,uint64_t g13,uint64_t c2,uint64_t s2,uint64_t g2,uint64_t j,uint64_t count,uint64_t mid,uint64_t y,int rows,int grid,uint64_t stream){\n if(grid<0)pf872_medium::launch(x,c13,s13,g13,c2,s2,g2,j,count,mid,y,rows,-grid,stream);\n else pf1341sync::launch(x,c13,s13,g13,c2,s2,g2,j,count,mid,y,rows,grid,stream);\n}\nstd::vector<int> pf1341sync_info(int n,int cl,int first){return n==0?pf872_medium::info():pf1341sync::info();}\n\n'
_PF525_ENGINE = '#if !PF_SHARE_ACTIVATION\n#define PF_FIXED_BASE(B) unsigned char*sm=arena+B;auto*s=reinterpret_cast<Sync*>(sm+Layout<144>::SYNC);auto*mail=reinterpret_cast<Mail*>(sm+Layout<144>::SYNC+512);\n#define PF_WIDE(CALL) if(WORKER==0){PF_FIXED_BASE(0) CALL(176)}else{PF_FIXED_BASE(Layout<144>::BYTES) CALL(176)}\n#else\n#define PF_WIDE(CALL) CALL(176)\n#endif\n#if PF_SHARE_ACTIVATION\n#define PF_NEXT_TICKET (receive(mail,seq++)+WORKER)\n#else\n#define PF_NEXT_TICKET receive(mail,seq++)\n#endif\n#define PF_WIDTH_OK(W) __all_sync(0xffffffffu,width==W)\n#define PF_GATE_WIDTH(WIDTH) while(PF_WIDTH_OK(WIDTH)){     consumer<WIDTH,1,true>(sm,s,a,job,0);     publish_gate(a,job);     ticket=PF_NEXT_TICKET;     job=ticket;     width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;    }\n#define PF_DOWN_WIDTH(WIDTH) while(PF_WIDTH_OK(WIDTH)){     consumer<WIDTH,1,false>(sm,s,a,job,0);     ticket=PF_NEXT_TICKET;     job=ticket-gate_total;     width=ticket<total?a.jobs[(job/32)*4+3]:0;    }\nnamespace PF_ACT_NAMESPACE {\nusing u64=unsigned long long;\nusing bf=__nv_bfloat16;\n__device__ __forceinline__ void worker_barrier(){\n unsigned id=2+(threadIdx.x>>7);\n asm volatile("bar.sync %0,128;"::"r"(id):"memory");\n}\nconstexpr int WB=0,RB=4608,MAXST=16,MAXRAW=16;\n#if PF_SHARE_ACTIVATION\ntemplate<int N>struct Depth{static constexpr int ST=N>144?8:(N<=32?16:(N<=64?8:4)),RAW=N>144?4:(N<=16?16:8);};\n#else\ntemplate<int N>struct Depth{static constexpr int ST=N==192?3:(N<=32?16:(N<=64?8:4)),RAW=N>=192?8:(N>=160?4:(N<=16?16:8));};\n#endif\n__device__ __forceinline__ unsigned sa(const void*p){return unsigned(__cvta_generic_to_shared(p));}\n__device__ __forceinline__ void init(unsigned p,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}\n__device__ __forceinline__ void arrive(unsigned p){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(p):"memory");}\n__device__ __forceinline__ void expect(unsigned p,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(bytes):"memory");}\n__device__ __forceinline__ void wait(unsigned p,int ph){asm volatile("{.reg .pred q; again: mbarrier.try_wait.parity.shared::cta.b64 q,[%0],%1; @!q bra.uni again;}"::"r"(p),"r"(ph):"memory");}\n__device__ __forceinline__ void csync(){asm volatile("barrier.cluster.arrive.release.aligned;barrier.cluster.wait.acquire.aligned;":::"memory");}\n__device__ __forceinline__ unsigned sw(int r,int c){return unsigned(r*128+c*2)^unsigned((r&7)*16);}\n__device__ __forceinline__ u64 desc(unsigned p){return u64((p&0x3ffff)>>4)|(u64(64)<<32)|(u64(1)<<62);}\n__device__ __forceinline__ void copy3(unsigned dst,const CUtensorMap*map,int x,int y,int z,unsigned bar){\n asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3,%4}],[%5];"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(z),"r"(bar):"memory");}\ntemplate<int CL>__device__ __forceinline__ void copya(unsigned dst,const CUtensorMap*map,int x,int y,unsigned bar){\n if constexpr(CL>1)asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0],[%1,{%2,%3}],[%4],%5;"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar),"h"((unsigned short)((1<<CL)-1)):"memory");\n else asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar):"memory");}\nusing pf872_medium::decode_select;\nstruct Args {const int*jobs;const int*count;const float*gs;bf*out;const unsigned*codes;const unsigned*alternate;};\n#if PF_SHARE_ACTIVATION\nstruct Sync {u64 ready[MAXST],empty[MAXST],raw[2][MAXRAW/2],done;};\ntemplate<int N>struct Layout {static constexpr int AB=N*128,STEP=AB+WB,RAWBASE=Depth<N>::ST*STEP,SYNC=217088,BYTES=SYNC+1024;};\n#else\nstruct Sync {u64 ready[MAXST],empty[MAXST],raw[MAXRAW/2],done;};\ntemplate<int N>struct Layout {static constexpr int AB=N*128,STEP=AB+WB,RAWBASE=Depth<N>::ST*STEP,SYNC=(RAWBASE+Depth<N>::RAW*RB+1023)/1024*1024,BYTES=SYNC+1024;};\n#endif\ntemplate<int N>constexpr bool depth_ok(){constexpr int S=Depth<N>::ST,R=Depth<N>::RAW;\n#if PF_SHARE_ACTIVATION\n return (S%2==0&&64%S==0&&(64/S)%2==0)&&S<=MAXST&&R%2==0&&64%R==0&&(64/R)%2==0&&R<=MAXRAW\n  &&Layout<N>::RAWBASE+2*R*RB<=Layout<144>::SYNC;}\n#else\n return (S==3||(S%2==0&&64%S==0&&(64/S)%2==0))&&S<=MAXST&&R%2==0&&64%R==0&&(64/R)%2==0&&R<=MAXRAW\n  &&Layout<N>::RAWBASE+R*RB<=Layout<144>::SYNC;}\n#endif\nstatic_assert(depth_ok<16>()&&depth_ok<32>()&&depth_ok<48>()&&depth_ok<64>()&&depth_ok<80>()&&depth_ok<96>()\n#if PF_SHARE_ACTIVATION\n &&depth_ok<112>()&&depth_ok<128>()&&depth_ok<144>()&&depth_ok<160>()&&depth_ok<176>()&&Layout<144>::BYTES==218112,"ring depths");\n#else\n &&depth_ok<112>()&&depth_ok<128>()&&depth_ok<144>()&&depth_ok<160>()&&depth_ok<176>()&&depth_ok<192>()&&Layout<144>::BYTES==111616,"ring depths");\n#endif\ntemplate<int CL>__device__ __forceinline__ void release(unsigned bar,int lane){\n if((lane&31)<CL){unsigned remote=bar;if constexpr(CL>1){asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(remote):"r"(bar),"r"(lane&31));asm volatile("mbarrier.arrive.shared::cluster.b64 _,[%0];"::"r"(remote):"memory");}else arrive(remote);}}\n__device__ __forceinline__ void bulk(unsigned dst,const void*src,int bytes,unsigned bar){\n asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");\n}\ntemplate<int N>__device__ __forceinline__ void raw(unsigned char*sm,Sync*s,const unsigned*cd,const unsigned*alternate,int k,int slab,int quarter){\n constexpr int RAW=Depth<N>::RAW;\n#if PF_SHARE_ACTIVATION\n int worker=(threadIdx.x-256)>>5;\n unsigned base=sa(sm+Layout<N>::RAWBASE+(worker*RAW+k%RAW)*RB),bar=sa(s->raw[worker]+(k%RAW)/2);\n#else\n unsigned base=sa(sm+Layout<N>::RAWBASE+(k%RAW)*RB),bar=sa(s->raw+(k%RAW)/2);\n#endif\n expect(bar,2*RB);\n // Immutable packet: 4096 code bytes followed by 512 scale bytes.\n const unsigned char*packet=reinterpret_cast<const unsigned char*>(N>144?alternate:cd);\n bulk(base,packet+((size_t(slab)*2+quarter/2)*64+k)*RB,2*RB,bar);\n}\ntemplate<int N,int CL>__device__ __forceinline__ void producer(unsigned char*sm,Sync*s,const CUtensorMap*ad,const unsigned*cd,const unsigned*alternate,int row,int slab,int quarter,int rank,int seq){\n constexpr int ST=Depth<N>::ST,RAW=Depth<N>::RAW;\n if((threadIdx.x&31)!=0)return;\n // The previous job\'s consumer has retired every group (raw and activation rings free).\n if(seq>0)wait(sa(&s->done),(seq-1)&1);\n for(int k=0;k<RAW;k+=2)raw<N>(sm,s,cd,alternate,k,slab,quarter);\n for(int k=0;k<64;k++){\n  int slot=k%ST,ph=(k/ST)&1;\n  if(k>=ST||seq>0)wait(sa(s->empty+slot),ph^1);\n#if PF_SHARE_ACTIVATION\n  // All eight consumer warps retired the shared activation before raw refill.\n#else\n  // All four consumer warps retired the complete K64 group before raw refill.\n#endif\n  if(k>=ST && ((k-ST)&1)==0){\n   int next=k-ST+RAW;\n   if(next<64){\n    // Credit for k-ST proves every consumer warp has already decoded\n    // k-ST+1. WGMMA holds register weights, so both raw slots are reusable.\n    raw<N>(sm,s,cd,alternate,next,slab,quarter);\n   }\n  }\n#if PF_SHARE_ACTIVATION\n  if(threadIdx.x==256){\n#else\n#endif\n  unsigned base=sa(sm+slot*Layout<N>::STEP);\n  expect(sa(s->ready+slot),Layout<N>::AB);\n  if constexpr(N/CL<=256)copya<CL>(base+rank*(Layout<N>::AB/CL),ad,k*64,row+rank*(N/CL),sa(s->ready+slot));\n  else {copya<CL>(base,ad,k*64,row,sa(s->ready+slot));copya<CL>(base+32768,ad,k*64,row+256,sa(s->ready+slot));}\n#if PF_SHARE_ACTIVATION\n  }\n#else\n#endif\n }\n // ST > RAW: raw pairs k-ST+RAW for k in [64, 64+ST-RAW) still need the credit for group k-ST.\n for(int k=64;k<64+ST-RAW;k+=2){\n  wait(sa(s->empty+k%ST),((k/ST)&1)^1);\n  raw<N>(sm,s,cd,alternate,k-ST+RAW,slab,quarter);\n }\n}\nusing pf872_medium::single;\nusing pf872_medium::retain4;\ntemplate<int N,int CL,int P>__device__ __forceinline__ void step(unsigned char*sm,Sync*s,int k,int wg,int lane,float(&acc)[2][N/2],unsigned(&bank)[2][4][4]){\n constexpr int ST=Depth<N>::ST,RAW=Depth<N>::RAW;\n int slot=k%ST;\n#if PF_SHARE_ACTIVATION\n if((k&1)==0)wait(sa(s->raw[threadIdx.x>>7]+(k%RAW)/2),(k/RAW)&1);\n unsigned rp=sa(sm+Layout<N>::RAWBASE+((threadIdx.x>>7)*RAW+k%RAW)*RB);\n#else\n if((k&1)==0)wait(sa(s->raw+(k%RAW)/2),(k/RAW)&1);\n unsigned rp=sa(sm+Layout<N>::RAWBASE+(k%RAW)*RB);\n#endif\n #pragma unroll\n for(int h=0;h<2;h++){\n  unsigned words[4],sf[2];\n  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(words[0]),"=r"(words[1]),"=r"(words[2]),"=r"(words[3]):"r"(rp+h*2048+lane*16):"memory");\n  asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(sf[0]),"=r"(sf[1]):"r"(rp+4096+h*256+(lane/4)*8):"memory");\n  decode_select<0>(words[0],sf[0],bank[h][0]);decode_select<1>(words[1],sf[0],bank[h][1]);decode_select<0>(words[2],sf[1],bank[h][2]);decode_select<1>(words[3],sf[1],bank[h][3]);\n  if(h==0)wait(sa(s->ready+slot),(k/ST)&1);\n  single<N>(acc[h],bank[h],desc(sa(sm+slot*Layout<N>::STEP)));\n  retain4(bank[h^1]);\n }\n if(k>0)release<CL>(sa(s->empty+(k-1)%ST),lane);\n}\ntemplate<int N>__device__ __forceinline__ void wide(float(&)[2][N/2],unsigned(&)[4][2][4],u64,unsigned,unsigned);\ntemplate<>__device__ __forceinline__ void wide<176>(float(&acc)[2][88],unsigned(&bank)[4][2][4],u64 b,unsigned rp,unsigned sf){\n asm volatile("{.reg .b64 d;.reg .b32 w,w1,s,s0,s1,sl,sh;.reg .b16 l,h;ld.shared.v2.b32 {w,w1},[%209+0];ld.shared.v2.b32 {s0,s1},[%210+0];prmt.b32 s,s0,0,16704;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};and.b32 %176,w,0x81c081c0;shf.r.wrap.b32 %177,w,w,3;and.b32 %177,%177,0x81c081c0;shf.r.wrap.b32 %178,w,w,6;and.b32 %178,%178,0x81c081c0;and.b32 %179,w,0x001b001b;mul.lo.u32 %179,%179,4228;and.b32 %179,%179,0x81c081c0;mul.rn.bf16x2 %176,%176,sl;mul.rn.bf16x2 %177,%177,sh;mul.rn.bf16x2 %178,%178,sl;mul.rn.bf16x2 %179,%179,sh;mov.b32 w,w1;prmt.b32 s,s1,0,16704;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};and.b32 %180,w,0x81c081c0;shf.r.wrap.b32 %181,w,w,3;and.b32 %181,%181,0x81c081c0;shf.r.wrap.b32 %182,w,w,6;and.b32 %182,%182,0x81c081c0;and.b32 %183,w,0x001b001b;mul.lo.u32 %183,%183,4228;and.b32 %183,%183,0x81c081c0;mul.rn.bf16x2 %180,%180,sl;mul.rn.bf16x2 %181,%181,sh;mul.rn.bf16x2 %182,%182,sl;mul.rn.bf16x2 %183,%183,sh;ld.shared.v2.b32 {w,w1},[%209+1024];prmt.b32 s,s0,0,17218;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};and.b32 %184,w,0x81c081c0;shf.r.wrap.b32 %185,w,w,3;and.b32 %185,%185,0x81c081c0;shf.r.wrap.b32 %186,w,w,6;and.b32 %186,%186,0x81c081c0;and.b32 %187,w,0x001b001b;mul.lo.u32 %187,%187,4228;and.b32 %187,%187,0x81c081c0;mul.rn.bf16x2 %184,%184,sl;mul.rn.bf16x2 %185,%185,sh;mul.rn.bf16x2 %186,%186,sl;mul.rn.bf16x2 %187,%187,sh;mov.b32 w,w1;prmt.b32 s,s1,0,17218;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};and.b32 %188,w,0x81c081c0;shf.r.wrap.b32 %189,w,w,3;and.b32 %189,%189,0x81c081c0;shf.r.wrap.b32 %190,w,w,6;and.b32 %190,%190,0x81c081c0;and.b32 %191,w,0x001b001b;mul.lo.u32 %191,%191,4228;and.b32 %191,%191,0x81c081c0;mul.rn.bf16x2 %188,%188,sl;mul.rn.bf16x2 %189,%189,sh;mul.rn.bf16x2 %190,%190,sl;mul.rn.bf16x2 %191,%191,sh;wgmma.fence.sync.aligned;add.u64 d,%208,0;wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87},{%176,%177,%178,%179},d,1,1,1,0;wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127,%128,%129,%130,%131,%132,%133,%134,%135,%136,%137,%138,%139,%140,%141,%142,%143,%144,%145,%146,%147,%148,%149,%150,%151,%152,%153,%154,%155,%156,%157,%158,%159,%160,%161,%162,%163,%164,%165,%166,%167,%168,%169,%170,%171,%172,%173,%174,%175},{%180,%181,%182,%183},d,1,1,1,0;add.u64 d,%208,2;wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87},{%184,%185,%186,%187},d,1,1,1,0;wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127,%128,%129,%130,%131,%132,%133,%134,%135,%136,%137,%138,%139,%140,%141,%142,%143,%144,%145,%146,%147,%148,%149,%150,%151,%152,%153,%154,%155,%156,%157,%158,%159,%160,%161,%162,%163,%164,%165,%166,%167,%168,%169,%170,%171,%172,%173,%174,%175},{%188,%189,%190,%191},d,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;ld.shared.v2.b32 {w,w1},[%209+2048];ld.shared.v2.b32 {s0,s1},[%210+256];prmt.b32 s,s0,0,16704;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};and.b32 %192,w,0x81c081c0;shf.r.wrap.b32 %193,w,w,3;and.b32 %193,%193,0x81c081c0;shf.r.wrap.b32 %194,w,w,6;and.b32 %194,%194,0x81c081c0;and.b32 %195,w,0x001b001b;mul.lo.u32 %195,%195,4228;and.b32 %195,%195,0x81c081c0;mul.rn.bf16x2 %192,%192,sl;mul.rn.bf16x2 %193,%193,sh;mul.rn.bf16x2 %194,%194,sl;mul.rn.bf16x2 %195,%195,sh;mov.b32 w,w1;prmt.b32 s,s1,0,16704;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};and.b32 %196,w,0x81c081c0;shf.r.wrap.b32 %197,w,w,3;and.b32 %197,%197,0x81c081c0;shf.r.wrap.b32 %198,w,w,6;and.b32 %198,%198,0x81c081c0;and.b32 %199,w,0x001b001b;mul.lo.u32 %199,%199,4228;and.b32 %199,%199,0x81c081c0;mul.rn.bf16x2 %196,%196,sl;mul.rn.bf16x2 %197,%197,sh;mul.rn.bf16x2 %198,%198,sl;mul.rn.bf16x2 %199,%199,sh;ld.shared.v2.b32 {w,w1},[%209+3072];prmt.b32 s,s0,0,17218;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};and.b32 %200,w,0x81c081c0;shf.r.wrap.b32 %201,w,w,3;and.b32 %201,%201,0x81c081c0;shf.r.wrap.b32 %202,w,w,6;and.b32 %202,%202,0x81c081c0;and.b32 %203,w,0x001b001b;mul.lo.u32 %203,%203,4228;and.b32 %203,%203,0x81c081c0;mul.rn.bf16x2 %200,%200,sl;mul.rn.bf16x2 %201,%201,sh;mul.rn.bf16x2 %202,%202,sl;mul.rn.bf16x2 %203,%203,sh;mov.b32 w,w1;prmt.b32 s,s1,0,17218;mad.lo.u32 s,s,16,0x60006000;mov.b32 {l,h},s;mov.b32 sl,{l,l};mov.b32 sh,{h,h};and.b32 %204,w,0x81c081c0;shf.r.wrap.b32 %205,w,w,3;and.b32 %205,%205,0x81c081c0;shf.r.wrap.b32 %206,w,w,6;and.b32 %206,%206,0x81c081c0;and.b32 %207,w,0x001b001b;mul.lo.u32 %207,%207,4228;and.b32 %207,%207,0x81c081c0;mul.rn.bf16x2 %204,%204,sl;mul.rn.bf16x2 %205,%205,sh;mul.rn.bf16x2 %206,%206,sl;mul.rn.bf16x2 %207,%207,sh;wgmma.fence.sync.aligned;add.u64 d,%208,4;wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87},{%192,%193,%194,%195},d,1,1,1,0;wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127,%128,%129,%130,%131,%132,%133,%134,%135,%136,%137,%138,%139,%140,%141,%142,%143,%144,%145,%146,%147,%148,%149,%150,%151,%152,%153,%154,%155,%156,%157,%158,%159,%160,%161,%162,%163,%164,%165,%166,%167,%168,%169,%170,%171,%172,%173,%174,%175},{%196,%197,%198,%199},d,1,1,1,0;add.u64 d,%208,6;wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87},{%200,%201,%202,%203},d,1,1,1,0;wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127,%128,%129,%130,%131,%132,%133,%134,%135,%136,%137,%138,%139,%140,%141,%142,%143,%144,%145,%146,%147,%148,%149,%150,%151,%152,%153,%154,%155,%156,%157,%158,%159,%160,%161,%162,%163,%164,%165,%166,%167,%168,%169,%170,%171,%172,%173,%174,%175},{%204,%205,%206,%207},d,1,1,1,0;wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;}":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[0][4]),"+f"(acc[0][5]),"+f"(acc[0][6]),"+f"(acc[0][7]),"+f"(acc[0][8]),"+f"(acc[0][9]),"+f"(acc[0][10]),"+f"(acc[0][11]),"+f"(acc[0][12]),"+f"(acc[0][13]),"+f"(acc[0][14]),"+f"(acc[0][15]),"+f"(acc[0][16]),"+f"(acc[0][17]),"+f"(acc[0][18]),"+f"(acc[0][19]),"+f"(acc[0][20]),"+f"(acc[0][21]),"+f"(acc[0][22]),"+f"(acc[0][23]),"+f"(acc[0][24]),"+f"(acc[0][25]),"+f"(acc[0][26]),"+f"(acc[0][27]),"+f"(acc[0][28]),"+f"(acc[0][29]),"+f"(acc[0][30]),"+f"(acc[0][31]),"+f"(acc[0][32]),"+f"(acc[0][33]),"+f"(acc[0][34]),"+f"(acc[0][35]),"+f"(acc[0][36]),"+f"(acc[0][37]),"+f"(acc[0][38]),"+f"(acc[0][39]),"+f"(acc[0][40]),"+f"(acc[0][41]),"+f"(acc[0][42]),"+f"(acc[0][43]),"+f"(acc[0][44]),"+f"(acc[0][45]),"+f"(acc[0][46]),"+f"(acc[0][47]),"+f"(acc[0][48]),"+f"(acc[0][49]),"+f"(acc[0][50]),"+f"(acc[0][51]),"+f"(acc[0][52]),"+f"(acc[0][53]),"+f"(acc[0][54]),"+f"(acc[0][55]),"+f"(acc[0][56]),"+f"(acc[0][57]),"+f"(acc[0][58]),"+f"(acc[0][59]),"+f"(acc[0][60]),"+f"(acc[0][61]),"+f"(acc[0][62]),"+f"(acc[0][63]),"+f"(acc[0][64]),"+f"(acc[0][65]),"+f"(acc[0][66]),"+f"(acc[0][67]),"+f"(acc[0][68]),"+f"(acc[0][69]),"+f"(acc[0][70]),"+f"(acc[0][71]),"+f"(acc[0][72]),"+f"(acc[0][73]),"+f"(acc[0][74]),"+f"(acc[0][75]),"+f"(acc[0][76]),"+f"(acc[0][77]),"+f"(acc[0][78]),"+f"(acc[0][79]),"+f"(acc[0][80]),"+f"(acc[0][81]),"+f"(acc[0][82]),"+f"(acc[0][83]),"+f"(acc[0][84]),"+f"(acc[0][85]),"+f"(acc[0][86]),"+f"(acc[0][87]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[1][4]),"+f"(acc[1][5]),"+f"(acc[1][6]),"+f"(acc[1][7]),"+f"(acc[1][8]),"+f"(acc[1][9]),"+f"(acc[1][10]),"+f"(acc[1][11]),"+f"(acc[1][12]),"+f"(acc[1][13]),"+f"(acc[1][14]),"+f"(acc[1][15]),"+f"(acc[1][16]),"+f"(acc[1][17]),"+f"(acc[1][18]),"+f"(acc[1][19]),"+f"(acc[1][20]),"+f"(acc[1][21]),"+f"(acc[1][22]),"+f"(acc[1][23]),"+f"(acc[1][24]),"+f"(acc[1][25]),"+f"(acc[1][26]),"+f"(acc[1][27]),"+f"(acc[1][28]),"+f"(acc[1][29]),"+f"(acc[1][30]),"+f"(acc[1][31]),"+f"(acc[1][32]),"+f"(acc[1][33]),"+f"(acc[1][34]),"+f"(acc[1][35]),"+f"(acc[1][36]),"+f"(acc[1][37]),"+f"(acc[1][38]),"+f"(acc[1][39]),"+f"(acc[1][40]),"+f"(acc[1][41]),"+f"(acc[1][42]),"+f"(acc[1][43]),"+f"(acc[1][44]),"+f"(acc[1][45]),"+f"(acc[1][46]),"+f"(acc[1][47]),"+f"(acc[1][48]),"+f"(acc[1][49]),"+f"(acc[1][50]),"+f"(acc[1][51]),"+f"(acc[1][52]),"+f"(acc[1][53]),"+f"(acc[1][54]),"+f"(acc[1][55]),"+f"(acc[1][56]),"+f"(acc[1][57]),"+f"(acc[1][58]),"+f"(acc[1][59]),"+f"(acc[1][60]),"+f"(acc[1][61]),"+f"(acc[1][62]),"+f"(acc[1][63]),"+f"(acc[1][64]),"+f"(acc[1][65]),"+f"(acc[1][66]),"+f"(acc[1][67]),"+f"(acc[1][68]),"+f"(acc[1][69]),"+f"(acc[1][70]),"+f"(acc[1][71]),"+f"(acc[1][72]),"+f"(acc[1][73]),"+f"(acc[1][74]),"+f"(acc[1][75]),"+f"(acc[1][76]),"+f"(acc[1][77]),"+f"(acc[1][78]),"+f"(acc[1][79]),"+f"(acc[1][80]),"+f"(acc[1][81]),"+f"(acc[1][82]),"+f"(acc[1][83]),"+f"(acc[1][84]),"+f"(acc[1][85]),"+f"(acc[1][86]),"+f"(acc[1][87]),"+r"(bank[0][0][0]),"+r"(bank[0][0][1]),"+r"(bank[0][0][2]),"+r"(bank[0][0][3]),"+r"(bank[0][1][0]),"+r"(bank[0][1][1]),"+r"(bank[0][1][2]),"+r"(bank[0][1][3]),"+r"(bank[1][0][0]),"+r"(bank[1][0][1]),"+r"(bank[1][0][2]),"+r"(bank[1][0][3]),"+r"(bank[1][1][0]),"+r"(bank[1][1][1]),"+r"(bank[1][1][2]),"+r"(bank[1][1][3]),"+r"(bank[2][0][0]),"+r"(bank[2][0][1]),"+r"(bank[2][0][2]),"+r"(bank[2][0][3]),"+r"(bank[2][1][0]),"+r"(bank[2][1][1]),"+r"(bank[2][1][2]),"+r"(bank[2][1][3]),"+r"(bank[3][0][0]),"+r"(bank[3][0][1]),"+r"(bank[3][0][2]),"+r"(bank[3][0][3]),"+r"(bank[3][1][0]),"+r"(bank[3][1][1]),"+r"(bank[3][1][2]),"+r"(bank[3][1][3]):"l"(b),"r"(rp),"r"(sf):"memory");\n}\ntemplate<int N,int CL>__device__ __forceinline__ void step_wide(unsigned char*sm,Sync*s,int k,int lane,float(&acc)[2][N/2],unsigned(&bank)[4][2][4]){\n constexpr int ST=Depth<N>::ST,RAW=Depth<N>::RAW;\n#if PF_SHARE_ACTIVATION\n if((k&1)==0)wait(sa(s->raw[threadIdx.x>>7]+(k%RAW)/2),(k/RAW)&1);\n unsigned rp=sa(sm+Layout<N>::RAWBASE+((threadIdx.x>>7)*RAW+k%RAW)*RB);\n#else\n if((k&1)==0)wait(sa(s->raw+(k%RAW)/2),(k/RAW)&1);\n unsigned rp=sa(sm+Layout<N>::RAWBASE+(k%RAW)*RB);\n#endif\n wait(sa(s->ready+k%ST),(k/ST)&1);\n wide<N>(acc,bank,desc(sa(sm+(k%ST)*Layout<N>::STEP)),rp+lane*8,rp+4096+(lane/4)*8);\n if(k>0)release<CL>(sa(s->empty+(k-1)%ST),lane);\n}\n__device__ __forceinline__ float pf_silu(float g,float u){\n float v;\n asm("{.reg .f32 t,e,d,q;mul.f32 t,%1,0fBFB8AA3B;"\n     "ex2.approx.ftz.f32 e,t;add.f32 d,e,0f3F800000;"\n     "div.full.f32 q,%1,d;mul.f32 %0,q,%2;}"\n     :"=f"(v):"f"(g),"f"(u));\n return v;\n}\ntemplate<int N,int CL,bool FIRST>__device__ __forceinline__ void consumer(unsigned char*sm,Sync*s,Args a,int job,int rank){\n constexpr int NT=FIRST?64:32;\n constexpr int wg=0;\n constexpr int TN=N,R=TN/2;int lane=threadIdx.x&127;float acc[2][R]={};\n if constexpr(N>144){\n  unsigned compact[4][2][4]={};\n  #pragma unroll 2\n  for(int k=0;k<64;k+=2){step_wide<N,CL>(sm,s,k,lane,acc,compact);step_wide<N,CL>(sm,s,k+1,lane,acc,compact);}\n  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n }else{\n unsigned bank[2][4][4]={};\n #pragma unroll 2\n for(int k=0;k<64;k+=2){\n  step<N,CL,0>(sm,s,k,wg,lane,acc,bank);\n  step<N,CL,1>(sm,s,k+1,wg,lane,acc,bank);\n }\n asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");\n }\n release<CL>(sa(s->empty+(63%Depth<N>::ST)),lane);\n#if PF_SHARE_ACTIVATION\n#else\n if constexpr(Depth<N>::ST==3){\n  // All activation transfers and register MMAs have retired. Slots 1/2\n  // received 21 fills; restore their initial phase before another width runs.\n  worker_barrier();\n  if(lane==0){\n   // The retired barriers must be invalidated before reinitialization.\n   asm volatile("mbarrier.inval.shared::cta.b64 [%0];mbarrier.inval.shared::cta.b64 [%1];"\n                "mbarrier.inval.shared::cta.b64 [%2];mbarrier.inval.shared::cta.b64 [%3];"\n                ::"r"(sa(s->ready+1)),"r"(sa(s->empty+1)),"r"(sa(s->ready+2)),"r"(sa(s->empty+2)):"memory");\n   init(sa(s->ready+1),1);init(sa(s->empty+1),4);\n   init(sa(s->ready+2),1);init(sa(s->empty+2),4);\n   asm volatile("fence.mbarrier_init.release.cluster;":::"memory");\n  }\n  worker_barrier();\n }\n#endif\n if((lane&31)==0)arrive(sa(&s->done));\n const volatile int*meta=a.jobs+4*(job/NT);\n int row=meta[0],valid=meta[1],e=meta[2],nt=job%NT;\n // Depend on the post-MMA row mask: early lane-coordinate hoisting spills\n // at the wide accumulator limit. Empty jobs perform no stores.\n int out_lane=valid>0?lane:0;\n float gs=a.gs[e]*2251799813685248.f;\n constexpr int BN=FIRST?128/2:128;\n #pragma unroll\n for(int h=0;h<2;h++){\n #pragma unroll\n for(int i=0;i<R;i++){\n  int rr=(out_lane/32)*16+(out_lane%32)/4+((i%4)/2)*8;\n  int cc=(out_lane%4)*2+(i%2)+(i/4)*8;\n  if constexpr(FIRST){\n   if(i%4<2){\n    unsigned gu;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(gu):"f"(acc[h][i+2]*gs),"f"(acc[h][i]*gs));\n    float g=__uint_as_float(gu<<16);\n    float u=__uint_as_float(gu&0xffff0000u);\n    float v=pf_silu(g,u);\n    int col=nt*BN+h*32+(out_lane/32)*8+(out_lane%32)/4;\n    float adjacent=__shfl_xor_sync(0xffffffffu,v,4);\n    unsigned packed;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(packed):"f"(adjacent),"f"(v));\n    if((out_lane&4)==0 && cc<valid)\n     *reinterpret_cast<unsigned*>(a.out+size_t(row+cc)*4096+col)=packed;\n   }\n  }else{\n    float v=acc[h][i]*gs;\n    int col=nt*BN+h*64+rr;\n    float adjacent=__shfl_xor_sync(0xffffffffu,v,4);\n    unsigned packed;\n    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(packed):"f"(adjacent),"f"(v));\n    if((out_lane&4)==0 && cc<valid)\n     *reinterpret_cast<unsigned*>(a.out+size_t(row+cc)*4096+col)=packed;\n  }\n }\n }\n}\nstruct Maps {CUtensorMap m[12];};\nstruct BothMaps {Maps gate,down;};\nstruct Inputs {Args gate,down;};\nstruct Mail {u64 ready,empty;int ticket;};\nstatic_assert(sizeof(Sync)<=512&&512+sizeof(Mail)<=1024,"sync block");\n__device__ __forceinline__ int receive(Mail*mail,int seq){\n wait(sa(&mail->ready),seq&1);\n int ticket=*reinterpret_cast<const volatile int*>(&mail->ticket);\n worker_barrier();\n if((threadIdx.x&127)==0)arrive(sa(&mail->empty));\n return ticket;\n}\n__device__ __forceinline__ void publish_gate(Args a,int job){\n // Every writer makes its BF16 intermediate visible to the async proxy.\n asm volatile("fence.proxy.async.global;":::"memory");worker_barrier();\n if((threadIdx.x&127)==0){\n  unsigned old;\n  asm volatile("atom.release.gpu.global.add.u32 %0,[%1],1;":"=r"(old):"l"(a.count+4+job/64):"memory");\n }\n}\n__device__ __forceinline__ void consume_worker(Inputs inputs){\n#if PF_SHARE_ACTIVATION\n const unsigned WORKER=threadIdx.x>>7;\n#else\n const unsigned WORKER=__all_sync(0xffffffffu,threadIdx.x>=128);\n#endif\n extern __shared__ __align__(1024) unsigned char arena[];\n#if PF_SHARE_ACTIVATION\n unsigned char*sm=arena;\n#else\n unsigned char*sm=arena+WORKER*Layout<144>::BYTES;\n#endif\n auto*s=reinterpret_cast<Sync*>(sm+Layout<144>::SYNC);\n auto*mail=reinterpret_cast<Mail*>(sm+Layout<144>::SYNC+512);\n int panels=*reinterpret_cast<const volatile int*>(inputs.gate.count);\n int gate_total=panels*64,total=panels*96;\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;":::"memory");\n  int seq=0,ticket=PF_NEXT_TICKET;\n  {Args a=inputs.gate;\n   int job=ticket;\n   int width=ticket<gate_total?a.jobs[(job/64)*4+3]:0;\n   PF_WIDE(PF_GATE_WIDTH)\n   PF_GATE_WIDTH(144)\n   PF_GATE_WIDTH(128)\n   PF_GATE_WIDTH(112)\n   PF_GATE_WIDTH(96)\n   PF_GATE_WIDTH(80)\n   PF_GATE_WIDTH(64)\n   PF_GATE_WIDTH(48)\n   PF_GATE_WIDTH(32)\n   PF_GATE_WIDTH(16)\n  }\n  {Args a=inputs.down;\n   int job=ticket-gate_total;\n   int width=ticket<total?a.jobs[(job/32)*4+3]:0;\n   PF_WIDE(PF_DOWN_WIDTH)\n   PF_DOWN_WIDTH(144)\n   PF_DOWN_WIDTH(128)\n   PF_DOWN_WIDTH(112)\n   PF_DOWN_WIDTH(96)\n   PF_DOWN_WIDTH(80)\n   PF_DOWN_WIDTH(64)\n   PF_DOWN_WIDTH(48)\n   PF_DOWN_WIDTH(32)\n   PF_DOWN_WIDTH(16)\n  }\n}\n__global__ __launch_bounds__(384,1) void hot(const __grid_constant__ BothMaps allmaps,Inputs inputs){\n extern __shared__ __align__(1024) unsigned char arena[];\n unsigned worker=threadIdx.x<256?(threadIdx.x>>7):((threadIdx.x-256)>>5)&1;\n#if PF_SHARE_ACTIVATION\n unsigned char*sm=arena;\n#else\n unsigned char*sm=arena+worker*Layout<144>::BYTES;\n#endif\n auto*s=reinterpret_cast<Sync*>(sm+Layout<144>::SYNC);\n auto*mail=reinterpret_cast<Mail*>(sm+Layout<144>::SYNC+512);\n unsigned lane=threadIdx.x&127;\n#if PF_SHARE_ACTIVATION\n if(threadIdx.x<128){\n  if(lane<MAXST){init(sa(s->ready+lane),1);init(sa(s->empty+lane),8);}\n  if(lane<MAXRAW/2){init(sa(s->raw[0]+lane),1);init(sa(s->raw[1]+lane),1);}\n  if(lane==0){init(sa(&s->done),8);init(sa(&mail->ready),1);init(sa(&mail->empty),3);\n#else\n if(threadIdx.x<256){\n  if(lane<MAXST){init(sa(s->ready+lane),1);init(sa(s->empty+lane),4);}\n  if(lane<MAXRAW/2)init(sa(s->raw+lane),1);\n  if(lane==0){init(sa(&s->done),4);init(sa(&mail->ready),1);init(sa(&mail->empty),1);\n#endif\n   *reinterpret_cast<u64*>(sm+Layout<144>::SYNC+768)=u64(inputs.gate.count+1);\n   *reinterpret_cast<int*>(sm+Layout<144>::SYNC+776)=0;\n#if PF_SHARE_ACTIVATION\n   *reinterpret_cast<int*>(sm+Layout<144>::SYNC+780)=0;\n#else\n#endif\n  }\n }\n asm volatile("fence.mbarrier_init.release.cluster;barrier.cta.sync 0;":::"memory");\n int panels=*reinterpret_cast<const volatile int*>(inputs.gate.count);\n int gate_total=panels*64,total=panels*96;\n if(threadIdx.x>=256){\n  asm volatile("setmaxnreg.dec.sync.aligned.u32 24;":::"memory");\n  if(threadIdx.x==256||threadIdx.x==288){\n   for(;;){\n#if PF_SHARE_ACTIVATION\n    int seq=*reinterpret_cast<volatile int*>(sm+Layout<144>::SYNC+776+4*worker);\n    int ticket;\n    if(worker==0){\n     if(seq)wait(sa(&mail->empty),(seq-1)&1);\n     u64 counter;\n     asm volatile("ld.shared.u64 %0,[%1];":"=l"(counter):"r"(sa(sm+Layout<144>::SYNC+768)):"memory");\n     ticket=atomicAdd(reinterpret_cast<int*>(counter),2);\n     mail->ticket=ticket;arrive(sa(&mail->ready));\n    }else{\n     wait(sa(&mail->ready),seq&1);\n     ticket=*reinterpret_cast<const volatile int*>(&mail->ticket)+1;\n     arrive(sa(&mail->empty));\n    }\n    *reinterpret_cast<volatile int*>(sm+Layout<144>::SYNC+776+4*worker)=seq+1;\n#else\n    int seq=*reinterpret_cast<volatile int*>(sm+Layout<144>::SYNC+776);\n    if(seq)wait(sa(&mail->empty),(seq-1)&1);\n    u64 counter;\n    asm volatile("ld.shared.u64 %0,[%1];":"=l"(counter):"r"(sa(sm+Layout<144>::SYNC+768)):"memory");\n    int ticket=atomicAdd(reinterpret_cast<int*>(counter),1);\n    // Preserve the next epoch before entering the inlined producer pipeline.\n    // Only this producer lane reads/writes this word after CTA initialization.\n    *reinterpret_cast<volatile int*>(sm+Layout<144>::SYNC+776)=seq+1;\n    mail->ticket=ticket;\n    arrive(sa(&mail->ready));\n#endif\n    if(ticket>=total)break;\n    bool first=ticket<gate_total;\n    int job=first?ticket:ticket-gate_total;\n    int NT=first?64:32,NS=first?32:16,tile=job/NT,nt=job%NT;\n    Args a=first?inputs.gate:inputs.down;\n    const Maps&maps=first?allmaps.gate:allmaps.down;\n    int row=a.jobs[tile*4],e=a.jobs[tile*4+2],width=a.jobs[tile*4+3];\n    if(!first){\n     unsigned ready;\n     do{\n      asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(ready):"l"(a.count+4+tile):"memory");\n      if(ready<64)__nanosleep(32);\n     }while(ready<64);\n     asm volatile("fence.proxy.async.global;":::"memory");\n    }\n    switch(width){case 176:producer<176,1>(sm,s,&maps.m[10],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 16:producer<16,1>(sm,s,&maps.m[0],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 32:producer<32,1>(sm,s,&maps.m[1],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 48:producer<48,1>(sm,s,&maps.m[2],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 64:producer<64,1>(sm,s,&maps.m[3],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 80:producer<80,1>(sm,s,&maps.m[4],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 96:producer<96,1>(sm,s,&maps.m[5],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 112:producer<112,1>(sm,s,&maps.m[6],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 128:producer<128,1>(sm,s,&maps.m[7],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\ncase 144:producer<144,1>(sm,s,&maps.m[8],a.codes,a.alternate,row,e*NS+nt/2,2*(nt%2),0,seq);break;\n}\n   }\n  }\n }else{\n  consume_worker(inputs);\n }\n}\ninline void ck(cudaError_t x){if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));}\nCUtensorMap map2(uint64_t ptr,int rows,int box){CUtensorMap m;uint64_t d[2]={4096,uint64_t(rows)},st[1]={8192};uint32_t b[2]={64,uint32_t(box)},el[2]={1,1};\n auto rc=cuTensorMapEncodeTiled(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,d,st,b,el,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);if(rc!=CUDA_SUCCESS)throw std::runtime_error("activation tensor map");return m;}\nvoid launch(uint64_t x,uint64_t c13,uint64_t s13,uint64_t g13,\n            uint64_t c2,uint64_t s2,uint64_t g2,uint64_t jobs,uint64_t count,\n            uint64_t mid,uint64_t out,int rows,int grid,uint64_t stream){\n BothMaps maps;\n for(int i=0;i<12;i++){maps.gate.m[i]=map2(x,rows,16*(i+1));maps.down.m[i]=map2(mid,rows,16*(i+1));}\n Inputs args={\n  {(const int*)jobs,(const int*)count,(const float*)g13,(bf*)mid,(const unsigned*)c13,(const unsigned*)s13},\n  {(const int*)jobs,(const int*)count,(const float*)g2,(bf*)out,(const unsigned*)c2,(const unsigned*)s2}};\n#if PF_SHARE_ACTIVATION\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributeMaxDynamicSharedMemorySize,Layout<144>::BYTES));\n#else\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributeMaxDynamicSharedMemorySize,(2*Layout<144>::BYTES)));\n#endif\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributePreferredSharedMemoryCarveout,100));\n cudaLaunchConfig_t cfg{};cfg.gridDim=dim3((grid+1)/2);cfg.blockDim=dim3(384);\n#if PF_SHARE_ACTIVATION\n cfg.dynamicSmemBytes=Layout<144>::BYTES;cfg.stream=(cudaStream_t)stream;\n#else\n cfg.dynamicSmemBytes=(2*Layout<144>::BYTES);cfg.stream=(cudaStream_t)stream;\n#endif\n ck(cudaLaunchKernelEx(&cfg,hot,maps,args));\n}\nstd::vector<int> info(){\n cudaFuncAttributes a{};ck(cudaFuncGetAttributes(&a,hot));\n#if PF_SHARE_ACTIVATION\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributeMaxDynamicSharedMemorySize,Layout<144>::BYTES));\n#else\n ck(cudaFuncSetAttribute(hot,cudaFuncAttributeMaxDynamicSharedMemorySize,(2*Layout<144>::BYTES)));\n#endif\n int blocks=0,dev=0,sms=0;\n#if PF_SHARE_ACTIVATION\n ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,hot,384,Layout<144>::BYTES));\n#else\n ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,hot,384,(2*Layout<144>::BYTES)));\n#endif\n ck(cudaGetDevice(&dev));ck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));\n#if PF_SHARE_ACTIVATION\n return {a.numRegs,int(a.sharedSizeBytes),int(a.localSizeBytes),Layout<144>::BYTES,blocks,blocks*sms,sms};\n#else\n return {a.numRegs,int(a.sharedSizeBytes),int(a.localSizeBytes),(2*Layout<144>::BYTES),blocks,blocks*sms,sms};\n#endif\n}\n}\nvoid PF_ACT_EXPORT(uint64_t x,uint64_t c13,uint64_t s13,uint64_t g13,uint64_t c2,uint64_t s2,uint64_t g2,uint64_t jobs,uint64_t count,uint64_t mid,uint64_t out,int rows,int grid,uint64_t stream){PF_ACT_NAMESPACE::launch(x,c13,s13,g13,c2,s2,g2,jobs,count,mid,out,rows,grid<0?-grid:grid,stream);}\n#undef PF_NEXT_TICKET\n#undef PF_GATE_WIDTH\n#undef PF_DOWN_WIDTH\n#undef PF_WIDTH_OK\n\n#undef PF_FIXED_BASE\n#undef PF_WIDE\n'
_PF525_SOURCE = (_PF525_PREFIX +
    '#define PF_SHARE_ACTIVATION 0\n#define PF_ACT_NAMESPACE pf2180_wide\n#define PF_ACT_EXPORT pf2180_fused\n' +
    _PF525_ENGINE +
    '#undef PF_SHARE_ACTIVATION\n#undef PF_ACT_NAMESPACE\n#undef PF_ACT_EXPORT\n' +
    '#define PF_SHARE_ACTIVATION 1\n#define PF_ACT_NAMESPACE pf2730_pair\n#define PF_ACT_EXPORT pf2730_fused\n' +
    _PF525_ENGINE +
    '#undef PF_SHARE_ACTIVATION\n#undef PF_ACT_NAMESPACE\n#undef PF_ACT_EXPORT\n')
_PF525_LIBRARY = None
def _pf525_module():
    global _PF525_LIBRARY
    if _PF525_LIBRARY is None:
        import hashlib
        from pathlib import Path
        from torch.utils.cpp_extension import load, get_default_build_root
        code=_pfe_parent_code(_PF525_SOURCE)
        tag=hashlib.sha256(code.encode()).hexdigest()[:16]
        root=Path(_sctx_extension_root())/('pf1341sync_'+tag)
        root.mkdir(parents=True,exist_ok=True)
        cpp=r'''#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <vector>
void pf1341sync_fused(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,int,int,uint64_t);
std::vector<int> pf1341sync_info(int,int,int);
void pf2180_fused(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,int,int,uint64_t);
void pf2730_fused(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,int,int,uint64_t);
void pf_set_arm(int);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("set_arm",&pf_set_arm);m.def("fused",&pf1341sync_fused);m.def("fused_n192",&pf2180_fused);m.def("fused_shared",&pf2730_fused);m.def("info",&pf1341sync_info);}
'''
        for name,text in [('module.cu',code),('binding.cpp',cpp)]:
            path=root/name
            if not path.exists()or path.read_text()!=text:path.write_text(text)
        _PF525_LIBRARY=load(name=root.name,sources=[str(root/'module.cu'),str(root/'binding.cpp')],build_directory=str(root),
            extra_cuda_cflags=['-O3','-std=c++17','-gencode=arch=compute_90a,code=sm_90a'],
            extra_cflags=['-O3','-std=c++17'],extra_ldflags=['-lcuda'],verbose=False)
    return _PF525_LIBRARY

"""Source suffix for the PF-F shared-decode rebuild, using the existing bank."""





























































@tr.jit
def _pf_mx_words(P,Q,WORDS:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    p=tl.load(P+i,i<WORDS,other=0).to(tl.uint32)
    q=tl.full((BLOCK,),0,tl.uint32)
    q |= (p & 0x02000000) >> 20
    q |= (p & 0x40004000) >> 13
    q |= (p & 0x20002000) >> 10
    q |= (p & 0x00200020) >> 5
    q |= (p & 0x1c081c08) >> 1
    q |= (p & 0x81d081d0)
    q |= (p & 0x00070207) << 12
    tl.store(Q+i,q,i<WORDS)

_pf_previous_prepare = prepare
_pf_previous_experts = _experts

def prepare(weights):
    state = _pf_previous_prepare(weights)
    state['pf525_native'] = _pf525_module()
    state['pf549_grid'] = {(width, first): state['pf525_native'].info(width, 1, first)[5]
                           for width in (0, 256) for first in (0, 1)}
    assert all(grid > 0 for grid in state['pf549_grid'].values())
    # Reorder immutable FP4 codes and their original scale bits without conversion.
    for key in ('w13', 'w2'):
        code = state['bank']['native_' + key]
        # Recode only the native packet copy; original/fallback banks stay intact.
        mx = torch.empty_like(code)
        _pf_mx_words[(tr.cdiv(code.numel(),1024),)](code,mx,code.numel(),1024)
        code = mx
        scale = state['bank']['native_' + key + '_sf']
        shape = tuple(code.shape[:2])
        state['bank']['packet_' + key] = torch.cat((
            code.view(torch.uint8).reshape(*shape, 2, 4096),
            scale.view(torch.uint8).reshape(*shape, 2, 512)), dim=-1).permute(0, 2, 1, 3).contiguous()
    return state
























































































# First-turn register-operand experts. Reuse the exact native packet/math path;
# partial RMS is completed after its BF16 down-projection output.


















_cp1880_ready=_cp470_ready_prefix
_cp1880_base=_cp470_base_prefix





















































































@tr.jit
def _pf_plan_count(Ids, Counts, Rank, R: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    c = tl.program_id(1)
    r = c * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(Ids + r, r < R, other=-1)
    hit = (ids == e) & (r < R)
    prefix = tl.cumsum(hit.to(tl.int32), 0) - 1
    tl.store(Rank + r, prefix, hit)
    tl.store(Counts + e * C + c, tl.sum(hit.to(tl.int32), 0))


@tr.jit
def _pf_compact_plan(Counts, ChunkBase, Plan, HotMeta, C:tl.constexpr,
                     CB:tl.constexpr, HOT_CAP:tl.constexpr,
                     CLASS:tl.constexpr, SMS:tl.constexpr, HALF:tl.constexpr=144):
    e=tl.arange(0,32); cs=tl.arange(0,CB)
    counts=tl.load(Counts+e[:,None]*C+cs[None,:],(cs<C)[None,:],other=0)
    n=tl.sum(counts,1)
    tiles=tl.cdiv(n,2*HALF)
    start=(tl.cumsum(tiles,0)-tiles)*(2*HALF)
    chunk_before=tl.cumsum(counts,1)-counts
    tl.store(ChunkBase+e[:,None]*C+cs[None,:],start[:,None]+chunk_before,(cs<C)[None,:])
    tl.store(Plan+e,start);tl.store(Plan+32+e,n)
    if CLASS:
        units=tl.cdiv(n,16);panels=tl.cdiv(units,HALF//16)
        base=units//tl.maximum(panels,1);extra=units-base*panels
    else:
        base=n//HALF;extra=n%HALF
    tl.store(Plan+64+e,base);tl.store(Plan+96+e,extra)
    wi=tl.arange(0,16);width=HALF-16*wi
    if CLASS:
        wc=tl.where(width[:,None]==16*(base+1)[None,:],extra[None,:],0)
        wc+=tl.where(width[:,None]==16*base[None,:],(panels-extra)[None,:],0)
    else:
        wc=tl.where(width[:,None]==HALF,(base+(extra>tl.minimum(HALF-16,144)).to(tl.int32))[None,:],
                    ((extra>0)[None,:]&(extra<=tl.minimum(HALF-16,144))[None,:]&((tl.cdiv(extra,16)*16)[None,:]==width[:,None])).to(tl.int32))
    wc=tl.where((wi<HALF//16)[:,None],wc,0)
    total=tl.sum(wc,1)
    prior=tl.cumsum(total,0)-total
    rank=prior[:,None]+tl.cumsum(wc,1)-wc
    index=wi[:,None]*32+e[None,:]
    tl.store(Plan+128+index,rank,(wi<HALF//16)[:,None])
    tl.store(Plan+128+(HALF//16)*32+index,wc,(wi<HALF//16)[:,None])
    tl.store(HotMeta,tl.sum(total,0));tl.store(HotMeta+1,0)
    if CLASS:
        pw=tl.sum(tl.where(width>=64,total,0),0)
        wt=tl.sum(tl.where(width>=64,total*width,0),0)
        nt=tl.sum(tl.where((width>0)&(width<64),total*(width+36),0),0)
        x=(SMS*nt+(wt+nt)//2)//tl.maximum(wt+nt,1)
        x=tl.where(pw>0,tl.minimum(x,SMS-1),SMS)
        x=tl.where(pw>0,tl.minimum(2*x,SMS),SMS)
        tl.store(HotMeta+2,pw+65536*x);tl.store(HotMeta+3,HOT_CAP)
        tl.store(HotMeta+4+HOT_CAP+tl.arange(0,4),tl.zeros((4,),tl.int32))
        tl.store(HotMeta+8+HOT_CAP+tl.arange(0,256),tl.zeros((256,),tl.int32))


@tr.jit
def _pf_plan_scatter(Ids, ChunkBase, Rank, Reverse, X, GX, Norm, Plan, Hot, HotMeta, XS: tl.constexpr, R: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, PB: tl.constexpr, CLASS: tl.constexpr, NORMALIZE: tl.constexpr, HALF: tl.constexpr=144):
    Z: tl.constexpr = HALF - 144 if HALF > 144 else 16
    block = tl.program_id(0)
    if block < R // 8:
        slots = tl.arange(0, 8)
        route = block * 8 + slots
        eid = tl.load(Ids + route)
        local = (eid >= 0) & (eid < 32)
        chunk = block * 8 // BLOCK
        before = tl.load(ChunkBase + eid * C + chunk, local, other=0)
        rank = tl.load(Rank + route, local, other=0)
        dst = before + rank
        tl.store(Reverse + route, tl.where(local, dst, -1))
        live = tl.sum(tl.where(local, 1 << slots, 0), 0).to(tl.uint32)
        if live != 0:
            h = tl.arange(0, 4096)
            x = tl.load(X + block * XS + h)
            if NORMALIZE:
                xf = x.to(tl.float32)
                gain = (1.0 + tl.load(Norm + h).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                x = (xf * tl.rsqrt(tl.sum(xf * xf, 0) / 4096.0 + 1e-05) * gain).to(tl.bfloat16)
            while live != 0:
                j = tl.inline_asm_elementwise('bfind.u32 $0, $1;', constraints='=r,r', args=[live], dtype=tl.int32, is_pure=True, pack=1)
                d = tl.sum(tl.gather(dst, tl.full((1,), 0, tl.int32) + j, axis=0), 0)
                tl.store(GX + d * 4096 + h, x)
                live = live ^ (1 << j).to(tl.uint32)
    elif block < R // 8 + 32 * Z:
        work = block - R // 8
        e = work // Z
        lane = work % Z
        start = tl.load(Plan + e)
        n = tl.load(Plan + 32 + e)
        row = start + n + lane
        padded = tl.where((HALF > 144) & (n % HALF > 144), tl.cdiv(n, HALF) * HALF, tl.cdiv(n, 16) * 16)
        if row < start + padded:
            h = tl.arange(0, 4096)
            tl.store(GX + row * 4096 + h, tl.full((4096,), 0, tl.bfloat16))
    else:
        work = block - R // 8 - 32 * Z
        e = work % 32
        wi = work // 32
        width = HALF - wi * 16
        count = tl.load(Plan + 128 + HALF // 16 * 32 + work)
        if count > 0:
            rank = tl.load(Plan + 128 + work)
            start = tl.load(Plan + e)
            n = tl.load(Plan + 32 + e)
            base = tl.load(Plan + 64 + e)
            extra = tl.load(Plan + 96 + e)
            j = tl.arange(0, PB)
            if CLASS:
                part = tl.where(width == 16 * (base + 1), j, extra + j)
                offset = 16 * (part * base + tl.minimum(part, extra))
            else:
                part = tl.where(width == HALF, j, base)
                offset = part * HALF
            row = start + offset
            valid = tl.minimum(n - offset, width)
            f = tl.arange(0, 4)
            value = tl.where(f[None, :] == 0, row[:, None], tl.where(f[None, :] == 1, valid[:, None], tl.where(f[None, :] == 2, e, width)))
            tl.store(Hot + (rank + j)[:, None] * 4 + f[None, :], value, (j < count)[:, None])
            tl.store(HotMeta + 4 + rank + j, 0, j < count)


def _pf_plan_experts(x, weights, ids, state, tile=None, normalize_input=False, tuning=None):
    if x.shape[0] < 256 or x.shape[0] >= 8192 or tile is not None or (torch.cuda.get_device_capability(x.device)[0] != 9):
        return _pf_previous_experts(x, weights, ids, state, tile, normalize_input, tuning)
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language import NVMMASharedLayout as Layout
    tuning = _config(x.shape[0]) if tuning is None else tuning
    m = x.shape[0]
    half = 176 if m >= 1024 else 144
    bm, r = 2 * half, m * 8
    block = tuning.get('route_block', 1024)
    c = tr.cdiv(r, block)
    max_tiles = tr.cdiv(r, bm) + 32
    cap = max_tiles * bm
    counts = torch.empty((32, c), device=x.device, dtype=torch.int32)
    reverse = torch.empty(r, device=x.device, dtype=torch.int32)
    gx = torch.empty((cap, 4096), device=x.device, dtype=torch.bfloat16)
    mid, y = (torch.empty_like(gx), torch.empty_like(gx))
    out = torch.empty((m, 4096), device=x.device, dtype=torch.bfloat16)
    hot = torch.empty((2, 2 * max_tiles, 4), device=x.device, dtype=torch.int32)
    hotmeta = torch.empty((2 * max_tiles + 268,), device=x.device, dtype=torch.int32)
    rank = torch.empty(r, device=x.device, dtype=torch.int32)
    chunkbase = torch.empty((32, c), device=x.device, dtype=torch.int32)
    plan = torch.empty(128 + 4 * half, device=x.device, dtype=torch.int32)
    _pf_plan_count[32, c](ids, counts, rank, r, c, block, num_warps=tuning.get('route_warps', 4))
    _pf_compact_plan[1,](counts, chunkbase, plan, hotmeta, c, tr.next_power_of_2(c), 2 * max_tiles, CLASS=m < 1024, HALF=half, SMS=torch.cuda.get_device_properties(x.device).multi_processor_count, num_warps=max(4, tr.next_power_of_2(c) // 16))
    _pf_plan_scatter[m + 32 * (half - 144 if half > 144 else 16) + 2 * half,](ids, chunkbase, rank, reverse, x, gx, state.get('pre_expert_raw_w', state['post_expert_w']), plan, hot[0], hotmeta, x.stride(0), r, c, block, tr.next_power_of_2(tr.cdiv(m, half)), CLASS=m < 1024, HALF=half, NORMALIZE=normalize_input, num_warps=tuning.get('scatter_warps', 4))
    bank = state['bank']
    native = state['pf525_native'].fused_n192 if m >= 1024 else state['pf525_native'].fused
    w13_aux = bank['packet_w13_wide'] if m >= 1024 else bank['native_w13_sf']
    w2_aux = bank['packet_w2_wide'] if m >= 1024 else bank['native_w2_sf']
    native(gx.data_ptr(), bank['packet_w13'].data_ptr(), w13_aux.data_ptr(), bank['w13_gs'].data_ptr(), bank['packet_w2'].data_ptr(), w2_aux.data_ptr(), bank['w2_gs'].data_ptr(), hot[0].data_ptr(), hotmeta.data_ptr(), mid.data_ptr(), y.data_ptr(), gx.shape[0], state['pf549_grid'][256, 1] if m < 1024 else -state['pf549_grid'][0, 1], torch.cuda.current_stream().cuda_stream)
    _finalize[m,](y, reverse, weights, state['post_expert_w'], out, 4096, num_warps=tuning.get('final_warps', 8))
    return out

def _pf_plan_prefix(x, weights, ids, state, tile=None, normalize_input=False, tuning=None, row_map=None, row_count=None):
    m = x.shape[0]
    tuning = _config(m) if tuning is None else tuning
    previous = _cp1880_ready if tuning.get('ready_tails', False) else _cp1880_base
    if not 8192 <= m <= 32768 or tile is not None or torch.cuda.get_device_capability(x.device)[0] != 9:
        return previous(x, weights, ids, state, tile, normalize_input, tuning, row_map, row_count)
    bm = 352
    r = m * 8
    block = tuning.get('route_block', 1024)
    c = tr.cdiv(r, block)
    max_tiles = tr.cdiv(r, bm) + 32
    cap = max_tiles * bm
    counts = torch.empty((32, c), device=x.device, dtype=torch.int32)
    reverse = torch.empty(r, device=x.device, dtype=torch.int32)
    gx = torch.empty((cap, 4096), device=x.device, dtype=torch.bfloat16)
    mid, y = (torch.empty_like(gx), torch.empty_like(gx))
    out = torch.empty_like(x)
    hot = torch.empty((2, 2 * max_tiles, 4), device=x.device, dtype=torch.int32)
    hotmeta = torch.empty(2 * max_tiles + 4, device=x.device, dtype=torch.int32)
    rank = torch.empty(r, device=x.device, dtype=torch.int32)
    chunkbase = torch.empty((32, c), device=x.device, dtype=torch.int32)
    plan = torch.empty(832, device=x.device, dtype=torch.int32)
    _pf_plan_count[32, c](ids, counts, rank, r, c, block, num_warps=tuning.get('route_warps', 4))
    _pf_compact_plan[1,](counts, chunkbase, plan, hotmeta, c, tr.next_power_of_2(c), 2 * max_tiles, CLASS=m < 1024, SMS=torch.cuda.get_device_properties(x.device).multi_processor_count, HALF=176, num_warps=max(4, tr.next_power_of_2(c) // 16))
    _pf_plan_scatter[m + 1376,](ids, chunkbase, rank, reverse, x, gx, state.get('pre_expert_raw_w', state['post_expert_w']), plan, hot[0], hotmeta, 4096, r, c, block, tr.next_power_of_2(tr.cdiv(m, 176)), CLASS=m < 1024, NORMALIZE=normalize_input, HALF=176, num_warps=tuning.get('scatter_warps', 4))
    bank = state['bank']
    state['pf525_native'].fused_shared(gx.data_ptr(), bank['packet_w13'].data_ptr(), bank['packet_w13_wide'].data_ptr(), bank['w13_gs'].data_ptr(), bank['packet_w2'].data_ptr(), bank['packet_w2_wide'].data_ptr(), bank['w2_gs'].data_ptr(), hot[0].data_ptr(), hotmeta.data_ptr(), mid.data_ptr(), y.data_ptr(), cap, -state['pf549_grid'][0, 1], torch.cuda.current_stream().cuda_stream)
    return (y, reverse, weights, None, out)
_pf_experts=_pf_plan_experts
_experts=_pf_plan_experts
_cp1880_prefix=_pf_plan_prefix
_cp470_ready_prefix=_pf_plan_prefix
_cp470_base_prefix=_pf_plan_prefix


# PFF01 (pf_first): first-turn post-expert gain + RMS partials folded into the finalize; _cp1880_post deleted.
@tr.jit
def _pff_finalize(Y,Reverse,Weights,Norm,Out,Map,Total,COMPACT:tl.constexpr,BLOCK:tl.constexpr):
    
    
    
    t=tl.program_id(0);h=tl.arange(0,BLOCK)
    if COMPACT:
        dst=tl.load(Map+t)
    else:
        dst=t
    if dst>=0:
        _pf_prefetch_finalize_rows(Y, Reverse, t)
        gain=tl.load(Norm+h[None,:]).to(tl.float32)
        acc=tl.full((1,BLOCK),0,tl.float32)
        for slot in range(8):
            row=tl.load(Reverse+t*8+slot)
            if row>=0:
                v=tl.load(Y+row*4096+h[None,:]).to(tl.float32)
                f=(v*gain).to(tl.bfloat16).to(tl.float32)
                ss=tl.sum((f*f).reshape((1,32,128)),2)
                l=tl.sum(ss.reshape((1,2,16)),1)
                l=tl.sum(l.reshape((1,2,8)),1)
                l=tl.sum(l.reshape((1,2,4)),1)
                l=tl.sum(l.reshape((1,2,2)),1)
                tot=tl.sum(l,1)
                inv=tl.rsqrt(tot/4096+1.e-8)
                w=tl.load(Weights+t*8+slot)
                acc+=w*inv[:,None]*f
        tl.store(Out+dst*4096+h[None,:],acc.to(tl.bfloat16))
    if COMPACT:
        
        if t>=tl.load(Total):tl.store(Out+t*4096+h,tl.full((BLOCK,),0,tl.bfloat16))
_pff_previous_footer=_cp470_footer
def _cp470_footer(pending,row_map,inverse,total,state,tune,stream):
    if pending[3] is not None:
        return _pff_previous_footer(pending,row_map,inverse,total,state,tune,stream)
    y,reverse,weights,partial,x=pending
    m=x.shape[0];k=4096;n=8192;caps=_cp470_capacities(m);name='unpooler'
    w=state['dense'][name];f=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
    out=torch.empty_like(f);ns=torch.empty_like(stream)
    config=_DENSE_LT_PLANS['large'][name];plans=state['dense_lt_plans']
    for cap in caps:
        key=(name,cap)
        if key not in plans:
            swap,transposed,algo=config
            try:plans[key]=_dense_lt_module().Plan(cap,n,k,swap,transposed,False,64*1024*1024,0,list(algo))
            except RuntimeError:plans[key]=None
    workspace=torch.empty(64*1024*1024,device=x.device,dtype=torch.uint8)
    weight=state['dense_lt_transposed'][name] if config[1] else w
    op=state['ffn_boundary'];op._ensure_cached_weights(torch.bfloat16)
    standard=_boundary_module(tune.get('ffn_threads',512),tune.get('ffn_prefetch',False),tune.get('ffn_pdl',True))
    norm=state['post_expert_w']
    def product(cap):
        if cap==m:
            _pff_finalize[(m,)](y,reverse,weights,norm,x,row_map,total,False,4096,num_warps=8)
        elif cap:
            _pff_finalize[(m,)](y,reverse,weights,norm,x,row_map,total,True,4096,num_warps=8)
        if cap:
            plan=plans[(name,cap)]
            if plan is None:f[:cap].copy_(_gemm(x[:cap],w))
            else:plan.run(weight,x[:cap],f[:cap],workspace,0,0.)
        if cap==0:
            _cp470_zero_tail[(tr.cdiv(m*8192,4096),)](f,m,0,4096,num_warps=4)
        if cap==m or cap==0:
            standard.run_scale(f,stream,out,ns,None,op._cc_post_weight,op._cc_pre_weight,
                op._cc_alpha,op._cc_beta,op._post_norm.eps,op._pre_norm.eps,False)
        else:
            vals=(f,stream,out,ns,op._cc_post_weight,op._cc_pre_weight,op._cc_alpha,op._cc_beta)
            code=_cp470_bound_module().run(*[v.data_ptr() for v in vals],m,512,0,1,m,
                op._post_norm.eps,op._pre_norm.eps,torch.cuda.current_stream().cuda_stream,
                inverse.data_ptr(),total.data_ptr())
            if code:raise RuntimeError('CP470 boundary launch error '+str(code))
    _cp470_cond_module().capture(total,caps,torch.cuda.current_stream(),state['cp470_stream'],product)
    return out,ns


def _pf2180_word_packets(packet):
    src=packet.view(-1,4608)
    dst=torch.empty_like(src)
    # Each K16 pair keeps both output halves adjacent for 64-bit shared loads.
    dst[:,:4096].view(-1,4,128,2,4).copy_(src[:,:4096].view(-1,2,128,4,4).permute(0,3,2,1,4))
    dst[:,4096:].view(-1,2,32,2,4).copy_(src[:,4096:].view(-1,2,32,2,4).permute(0,3,2,1,4))
    return dst.view_as(packet)

_pf2480_prepare=prepare
def prepare(weights):
    state=_pf2480_prepare(weights)
    for key in ('packet_w13','packet_w2'):
        state['bank'][key+'_wide']=_pf2180_word_packets(state['bank'][key])
    return state


@tr.jit
def _pf_prefetch_finalize_rows(Y, Reverse, token):
    slots = tl.arange(0, 8)
    lines = tl.arange(0, 64)
    rows = tl.load(Reverse + token * 8 + slots, cache_modifier=".ca")
    addresses = Y + tl.maximum(rows, 0).to(tl.int64)[:, None] * 4096 + lines[None, :] * 64
    tl.inline_asm_elementwise(
        "{ .reg .pred live; setp.ne.u32 live, $2, 0; @live prefetch.global.L1 [$1]; mov.u32 $0, 0; }",
        constraints="=r,l,r", args=[addresses, (rows[:, None] >= 0).to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1)


def _sctx_packed_engine(engine):
    consumer = engine.index('template<int N,int CL,bool FIRST>__device__ __forceinline__ void consumer(')
    start = engine.index(' #pragma unroll\n for(int h=0;h<2;h++){', consumer)
    stop = engine.index('\n}\nstruct Maps', start)
    original = engine[start:stop]
    scalar = original
    shuffle = 'float adjacent=__shfl_xor_sync(0xffffffffu,v,4);'
    store = '*reinterpret_cast<unsigned*>(a.out+size_t(row+cc)*4096+col)=packed;'
    assert scalar.count(shuffle) == scalar.count(store) == 2
    for _ in range(2):
        a = scalar.index(shuffle)
        b = scalar.index(store, a) + len(store)
        scalar = scalar[:a] + 'if(cc<valid)a.out[size_t(row+cc)*4096+col]=__float2bfloat16_rn(v);' + scalar[b:]
    return (engine[:start] + '\n if(__ldcg(a.gs+32)!=0.f){\n' + scalar +
            '\n }else{\n' + original + '\n }\n' + engine[stop:])

_SCTX_PACKED_MODULE=None
def _sctx_packed_source():
    return _PF525_SOURCE.replace(_PF525_ENGINE,_sctx_packed_engine(_PF525_ENGINE))
def _sctx_packed_module():
    global _SCTX_PACKED_MODULE
    if _SCTX_PACKED_MODULE is None:
        from pathlib import Path
        from torch.utils.cpp_extension import load,get_default_build_root
        root=Path(_sctx_extension_root())/'sctx_packed_single_v1'
        root.mkdir(parents=True,exist_ok=True)
        code=_sctx_packed_source()
        for filename,text in (('module.cu',code),('binding.cpp','#include <pybind11/pybind11.h>\n#include <cstdint>\nvoid pf2180_fused(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,int,int,uint64_t);\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&pf2180_fused);}\n')):
            path=root/filename
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        _SCTX_PACKED_MODULE=load(name='sctx_packed_single_v1',sources=[str(root/'module.cu'),str(root/'binding.cpp')],build_directory=str(root),extra_cuda_cflags=['-O3','-std=c++17','-gencode=arch=compute_90a,code=sm_90a'],extra_cflags=['-O3','-std=c++17'],extra_ldflags=['-lcuda'],verbose=False)
    return _SCTX_PACKED_MODULE
class _SctxPackedNative:
    def __init__(self,parent,module,g13,g2):
        self.parent,self.module,self.g13,self.g2=parent,module,g13,g2
        self.enabled=True
    def __getattr__(self,key):return getattr(self.parent,key)
    def fused_n192(self,*args):
        if not self.enabled:return self.parent.fused_n192(*args)
        values=list(args);values[3]=self.g13.data_ptr();values[6]=self.g2.data_ptr()
        return self.module.run(*values)
_sctx_packed_prepare_parent=prepare
def prepare(weights):
    state=_sctx_packed_prepare_parent(weights)
    device=weights['qkv_gate'].device
    gs=[torch.cat((state['bank'][name].reshape(-1),torch.zeros(1,device=device,dtype=torch.float32))) for name in ('w13_gs','w2_gs')]
    state['pf525_native']=_SctxPackedNative(state['pf525_native'],_sctx_packed_module(),*gs)
    return state


def _sctx_extension_root():
    import os
    from torch.utils.cpp_extension import get_default_build_root
    return os.environ.get('TORCH_EXTENSIONS_DIR') or get_default_build_root()

def _b2_gate_build():
    _patched_fa3_module()
    _r23_native_module()
    _dense_lt_module()
    _cp453_module()
    _cp470_bound_module()
    _cp470_cond_module()
    _pa75_native_module()
    _pf525_module()
    _sctx_packed_module()

_sctx_setup_prepare_parent=prepare
def prepare(weights):
    import os
    from concurrent.futures import ThreadPoolExecutor
    os.environ['MAX_JOBS']='8'
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda build:build(), (_patched_fa3_module,_r23_native_module,_dense_lt_module,_cp453_module,_cp470_bound_module,_cp470_cond_module,_pa75_native_module,_pf525_module,_sctx_packed_module,)))
    return _sctx_setup_prepare_parent(weights)

_PFE_ELECT=r'''__device__ __forceinline__ bool pf_issue_one(){
 unsigned chosen;
 asm volatile("{.reg .pred p;elect.sync _|p,0xffffffff;selp.u32 %0,1,0,p;}":"=r"(chosen));
 return chosen!=0;
}
'''
def _pfe_once(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90])
    return s.replace(a, b, 1)
def _pfe_short_prefix(s):
    start = s.index('namespace pf1341sync {')
    pre = s[:start]
    s = s[start:]
    s = _pfe_once(s, 'namespace pf1341sync {', 'namespace pf1341sync {\n' + _PFE_ELECT)
    s = _pfe_once(s, ' if((threadIdx.x&127)!=0)return;', '')
    s = _pfe_once(s, '__global__ __launch_bounds__(256,2) void hot(', 'template<bool E> __global__ __launch_bounds__(256,2) void hot(')
    s = _pfe_once(s, '  if(threadIdx.x==128){', '  if(threadIdx.x<160 && (E?pf_issue_one():threadIdx.x==128)){')
    x = s.index('\nvoid launch(')
    head = s[:x]
    tail = s[x:]
    tail = tail.replace(' BothMaps maps;', ' if(pf_elect_arm==2)return;\n auto selected=pf_elect_arm?hot<true>:hot<false>;\n BothMaps maps;', 1)
    a, b = tail.split('std::vector<int> info()', 1)
    a = a.replace('(hot,', '(selected,').replace(',hot,', ',selected,')
    b = b.replace('&a,hot)', '&a,hot<true>)').replace('(hot,', '(hot<true>,').replace(',hot,', ',hot<true>,')
    return pre + head + a + 'std::vector<int> info()' + b

def _pfe_parent_code(code):
    marker='#define PF_SHARE_ACTIVATION 0\n#define PF_ACT_NAMESPACE pf2180_wide'
    assert code.count(marker)==1
    cut=code.index(marker)
    prefix=_pfe_short_prefix(code[:cut])
    return 'static thread_local int pf_elect_arm=1;\nvoid pf_set_arm(int n){pf_elect_arm=n;}\n'+prefix+code[cut:]
