# okc: problem=muse_prefill_layer
"""SGLang's decoder layer for Muse Spark Open, as one H200 runs it under TP8/EP8, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f (MuseSpark1xDecoderLayer.forward), with the same modules:

  qkv_gate projection              bf16_gemm_dispatch (cuBLAS on H200)
  FusedQKNorm (Triton)             per-head RMSNorm of q and k, read from the fused projection,
                                   with the interleaved RoPE fused in on sliding layers
  cache store, q to FP8            as FlashAttentionBackend and set_kv_buffer do for an FP8 cache
                                   (cast, then the store_cache JIT kernel at the step's rows)
  flash_attn_with_kvcache (FA3)    paged, causal, window (2047, 0) on sliding layers
  FusedRMSNormGate (JIT)           per-head output norm x sigmoid(gate)
  o projection                     bf16_gemm_dispatch; then the all-reduce (identity here)
  FusedPostNormResidualPreNorm     post-attention norm + residual gate + pre-FFN norm (JIT);
                                   it also writes the FP32 router input up to 8 tokens
  router                           FP32 F.linear up to 8 tokens, above that two BF16 GEMMs
                                   on a hi/lo split of the weight (MuseSpark1xRouter); on a
                                   side stream, overlapping the pooler
  FusedMuseSparkRouting (JIT)      sigmoid, biased top-8, renormalize (on the side stream)
  pooler                           bf16_gemm_dispatch, replicated on every GPU
  pre-expert norm                  MuseSpark1xRMSNorm (F.rms_norm)
  experts                          moe_align_block_size, two moe_wna16_marlin_gemm (W4A16),
                                   silu_and_mul, Triton post-expert norm weighted sum
                                   (MuseSpark1xFp4Experts._forward_marlin); then the
                                   all-reduce (identity here)
  unpooler                         up to 8 tokens, this GPU's 1/8 slice of the weight, then
                                   the all-gather (identity here: zeros in the other columns);
                                   above that, the whole weight (bf16_gemm_dispatch)
  FusedPostNormResidualPreNorm     post-FFN norm + residual gate + the next layer's pre-attention
                                   norm (JIT)

Differs from SGLang:
  * The step's positions, cache rows, FA3 lengths and FA3 scheduler metadata come in with the
    inputs; SGLang builds them once per step for all layers.
  * All-reduces are the identity; the all-gather is a zero pad of the unpooler's output."""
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
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import fused_post_expert_norm_weighted_sum
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import MuseSpark1xNormPreservingResidualConnection, MuseSpark1xRMSNorm, MuseSpark1xRMSNormWithInputScale
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor

class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int

class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    config: Config
HIDDEN = 8192
RMS_EPS = 1e-05
POST_NORM_EPS = 1e-08
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_FP32_MAX_TOKENS = 8
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500000.0

def _gemm(x, w):
    return _layer_dense(x, w)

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
    device = weights['w13'].device
    layer = types.SimpleNamespace(quant_config=types.SimpleNamespace(group_size=16), moe_runner_config=types.SimpleNamespace(is_gated=True), intermediate_size_per_partition=weights['w13'].shape[1] // 2, params_dtype=torch.bfloat16, w13_weight=weights['w13'].contiguous(), w2_weight=weights['w2'].contiguous(), w13_weight_scale=weights['w13_sf'].contiguous(), w2_weight_scale=weights['w2_sf'].contiguous(), w13_weight_scale_2=weights['w13_gs'].contiguous(), w2_weight_scale_2=weights['w2_gs'].contiguous())
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {'w13': layer.w13_weight.data, 'w13_s': layer.w13_weight_scale.data, 'w13_gs': layer.w13_weight_scale_2.data, 'w2': layer.w2_weight.data, 'w2_s': layer.w2_weight_scale.data, 'w2_gs': layer.w2_weight_scale_2.data, 'expert_map': expert_map, 'size_n': layer.intermediate_size_per_partition, 'workspace': marlin_make_workspace(device, max_blocks_per_sm=4)}

def _sglang_prepare(weights):
    device = weights['qkv_gate'].device
    router = weights['router']
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights['pre_ffn_norm'], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights['next_pre_attn_norm'], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights['post_ffn_norm'], HIDDEN, POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights['post_expert_norm'], D_EXPERT, POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=2)
    state = {'dense': {name: weights[name].contiguous() for name in ('qkv_gate', 'o', 'pooler', 'unpooler')}, 'router': router.contiguous(), 'router_hi_t': hi.t().contiguous(), 'router_lo_t': lo.t().contiguous(), 'routing': FusedMuseSparkRouting(expert_bias=weights['router_bias'].float().contiguous(), route_scale=1.0, router_output_multiplier=0.1767766952966369, router_score_division_eps=1e-15), 'qk_norm': FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS), 'o_norm_gate': FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64), 'attn_boundary': FusedPostNormResidualPreNorm(post_attn, _residual(weights['attn_residual_gate']), pre_ffn), 'ffn_boundary': FusedPostNormResidualPreNorm(post_ffn, _residual(weights['ffn_residual_gate']), next_pre_attn), 'pre_expert_norm': _norm(MuseSpark1xRMSNorm, weights['pre_expert_norm'], D_EXPERT, RMS_EPS), 'post_expert_w': post_expert._get_effective_weight().detach().to(torch.bfloat16), 'bank': _marlin_bank(weights), 'side_stream': torch.cuda.Stream(device), '_modules': (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert)}
    torch.cuda.synchronize()
    return state

def _marlin_layer_experts(x, topk_weights, topk_ids, state):
    """MuseSpark1xFp4Experts._marlin_expert_outputs and its post-expert-norm finalize."""
    bank = state['bank']
    num_tokens, size_k = x.shape
    size_n = bank['size_n']
    gemm1_n = 2 * size_n
    local_ids = bank['expert_map'][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[:num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[:num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False)
    ws = bank['workspace']
    cache1 = moe_wna16_marlin_gemm(x, cache1, bank['w13'], None, bank['w13_s'], bank['w13_gs'], None, None, None, ws, sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K, size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(cache2, cache3, bank['w2'], None, bank['w2_s'], bank['w2_gs'], None, None, None, ws, sorted_ids, block_experts, n_padded, topk_weights, top_k=1, size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(y, topk_weights, norm_weight=state['post_expert_w'], eps=POST_NORM_EPS, weight_first=True, slot_expert_ids=local_ids)

def kernel_fn(data, state):
    cfg = data['config']
    batch, length, tokens = (cfg['batch'], cfg['q_len'], cfg['tokens'])
    hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    dense = state['dense']
    use_att = not cfg['window'] or cfg['tokens'] >= ATT_SLIDING_MIN
    if use_att:
        state['att'].fork(data)
    qkv = _gemm(data['attn_input'], dense['qkv_gate'])
    if use_att:
        state['att'].pre(data)
    o = state['att'](data, qkv) if not cfg['window'] or tokens >= ATT_SLIDING_MIN else optimized_attention(data, qkv, custom_window=CUSTOM_WINDOW).reshape(tokens, hq * d)
    attn_output = _gemm(o, dense['o'])
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = state['attn_boundary'](data['stream'], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    main_stream, side_stream = (torch.cuda.current_stream(), state['side_stream'])
    side_stream.wait_stream(main_stream)
    expert_input = _gemm(ffn_input, dense['pooler'])
    with torch.cuda.stream(side_stream):
        if split_router:
            logits = _layer_router(ffn_input, state)
        else:
            logits = F.linear(router_input, state['router'])
        topk_weights, topk_ids = state['routing'](None, logits, TOP_K, True)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    local_ids = (topk_ids - data['local_start']) % N_EXPERTS
    expert_output = _experts(state['pre_expert_norm'](expert_input), topk_weights, local_ids, state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense['unpooler'][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))
    else:
        ffn_output = _gemm(expert_output, dense['unpooler'])
    next_attn_input, stream, _ = state['ffn_boundary'](stream, ffn_output, branch_dtype=torch.bfloat16)
    return (next_attn_input, stream, topk_ids)
import torch
import triton
import triton.language as tl

@triton.jit
def _projection_gemv(X, W, Y, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Stream contiguous weight rows, reusing each input tile across rows."""
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for start in range(0, tl.cdiv(K, BLOCK_K)):
        kk = start * BLOCK_K + cols
        x = tl.load(X + kk, mask=kk < K, other=0).to(tl.float32)
        w = tl.load(W + rows[:, None] * K + kk[None, :], mask=(rows[:, None] < N) & (kk[None, :] < K), other=0).to(tl.float32)
        acc += w * x[None, :]
    out = tl.sum(acc, axis=1)
    tl.store(Y + rows, out, mask=rows < N)

@triton.jit
def _router_partials(X, HI, LO, PART, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, STRIDE_XM: tl.constexpr, STRIDE_XK: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Two BF16 dot products in one launch, sharing activations and addressing."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    part = tl.program_id(2)
    kk = part * BLOCK_K + tl.arange(0, BLOCK_K)
    acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
        x = tl.load(X + rows[:, None] * STRIDE_XM + kk[None, :] * STRIDE_XK, mask=(rows[:, None] < M) & (kk[None, :] < K), other=0)
        hi = tl.load(HI + kk[:, None] * N + cols[None, :], mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        lo = tl.load(LO + kk[:, None] * N + cols[None, :], mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        acc_hi = tl.dot(x, hi, acc_hi)
        acc_lo = tl.dot(x, lo, acc_lo)
        kk += BLOCK_K * SPLIT_K
    tl.store(PART + part * M * N + rows[:, None] * N + cols[None, :], acc_hi + acc_lo, mask=(rows[:, None] < M) & (cols[None, :] < N))

@triton.jit
def _router_reduce(PART, Y, SIZE: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT_K)
    partials = tl.load(PART + splits[:, None] * SIZE + indices[None, :], mask=indices[None, :] < SIZE, other=0)
    tl.store(Y + indices, tl.sum(partials, axis=0), mask=indices < SIZE)
'Metadata-selected split-K BF16 GEMM, for small token batches.'
import torch
import triton
import triton.language as tl

@triton.jit
def _dense_partials(X, W, PART, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, SXM: tl.constexpr, SXK: tl.constexpr, SPLIT_K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    kk = part * BK + tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(0, tl.cdiv(K, BK * SPLIT_K)):
        a = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK, mask=(rows[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(W + cols[None, :] * K + kk[:, None], mask=(cols[None, :] < N) & (kk[:, None] < K), other=0)
        acc = tl.dot(a, b, acc)
        kk += BK * SPLIT_K
    tl.store(PART + part * M * N + rows[:, None] * N + cols[None, :], acc, mask=(rows[:, None] < M) & (cols[None, :] < N))

def splitk_dense(x, weight, *, block_n=64):
    m, k = x.shape
    n = weight.shape[0]
    split = 8 if k >= 4096 else 4
    part = torch.empty((split, m, n), dtype=torch.float32, device=x.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _dense_partials[triton.cdiv(m, 16), triton.cdiv(n, block_n), split](x, weight, part, m, n, k, x.stride(0), x.stride(1), split, 16, block_n, 64, num_warps=4, num_stages=2)
    _router_reduce[triton.cdiv(m * n, 256),](part, out, m * n, split, 256, num_warps=4)
    return out
'Attention building blocks embedded into each standalone submission.'
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _fused_qkv_cache(QKV, POS, LOC, KC, VC, KS, VS, Q, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr, THETA: tl.constexpr, QUERY_FACTOR: tl.constexpr, QUERY_FP8: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.arange(0, D)
    is_query = head < HQ
    source_head = tl.where(is_query, head, head - HQ)
    start = tl.where(is_query, source_head * D, HQ * D + source_head * D)
    x = tl.load(QKV + token * STRIDE + start + dim).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + 1e-05)
    x = x * inv
    if THETA != 0:
        partner = tl.load(QKV + token * STRIDE + start + (dim ^ 1)).to(tl.float32) * inv
        position = tl.load(POS + token).to(tl.float32)
        angle = position * tl.exp(-tl.log(THETA) * (dim // 2 * 2).to(tl.float32) / D)
        x = x * libdevice.cos(angle) + tl.where(dim & 1 == 0, -partner, partner) * libdevice.sin(angle)
    if is_query:
        if not QUERY_FP8:
            x *= QUERY_FACTOR
        tl.store(Q + (token * HQ + head) * D + dim, x)
    else:
        slot = tl.load(LOC + token)
        k_scale = tl.load(KS)
        v_scale = tl.load(VS)
        x = x.to(tl.bfloat16).to(tl.float32)
        v = tl.load(QKV + token * STRIDE + (HQ + HK) * D + source_head * D + dim).to(tl.float32)
        tl.store(KC + (slot * HK + source_head) * D + dim, x / k_scale)
        tl.store(VC + (slot * HK + source_head) * D + dim, v / v_scale)

@triton.jit
def _fused_qkv_cache_grouped(QKV, POS, LOC, KC, VC, KS, VS, Q, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr, THETA: tl.constexpr, QUERY_FACTOR: tl.constexpr, QUERY_FP8: tl.constexpr, BLOCK_H: tl.constexpr):
    token = tl.program_id(0)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    dims = tl.arange(0, D)
    valid = heads < HQ + HK
    x = tl.load(QKV + token * STRIDE + heads[:, None] * D + dims[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + 1e-05)
    x *= inv[:, None]
    if THETA != 0:
        partner = tl.load(QKV + token * STRIDE + heads[:, None] * D + (dims[None, :] ^ 1), mask=valid[:, None], other=0.0).to(tl.float32) * inv[:, None]
        position = tl.load(POS + token).to(tl.float32)
        angle = position * tl.exp(-tl.log(THETA) * (dims // 2 * 2).to(tl.float32) / D)
        x = x * libdevice.cos(angle)[None, :] + tl.where(dims[None, :] & 1 == 0, -partner, partner) * libdevice.sin(angle)[None, :]
    query = x
    if not QUERY_FP8:
        query *= QUERY_FACTOR
    tl.store(Q + (token * HQ + heads[:, None]) * D + dims[None, :], query, mask=heads[:, None] < HQ)
    kv_head = heads - HQ
    valid_kv = valid & (heads >= HQ)
    slot = tl.load(LOC + token)
    k_scale, v_scale = (tl.load(KS), tl.load(VS))
    key = x.to(tl.bfloat16).to(tl.float32)
    value = tl.load(QKV + token * STRIDE + (HQ + HK) * D + kv_head[:, None] * D + dims[None, :], mask=valid_kv[:, None], other=0.0).to(tl.float32)
    tl.store(KC + (slot * HK + kv_head[:, None]) * D + dims[None, :], key / k_scale, mask=valid_kv[:, None])
    tl.store(VC + (slot * HK + kv_head[:, None]) * D + dims[None, :], value / v_scale, mask=valid_kv[:, None])

@triton.jit
def _attention_norm_gate(A, QKV, OUT, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr):
    head_row = tl.program_id(0)
    token = head_row // HQ
    head = head_row % HQ
    dim = tl.arange(0, D)
    x = tl.load(A + head_row * D + dim).to(tl.float32)
    gate = tl.load(QKV + token * STRIDE + (HQ + 2 * HK) * D + head * D + dim).to(tl.float32)
    x *= tl.rsqrt(tl.sum(x * x, 0) / D + 1e-05)
    tl.store(OUT + head_row * D + dim, x / (1.0 + tl.exp(-gate)))

@triton.jit
def _attention_norm_gate_grouped(A, QKV, OUT, TOKENS: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr, BLOCK_H: tl.constexpr):
    heads = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    dims = tl.arange(0, D)
    valid = heads < TOKENS * HQ
    x = tl.load(A + heads[:, None] * D + dims[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    gate = tl.load(QKV + heads[:, None] // HQ * STRIDE + (HQ + 2 * HK) * D + heads[:, None] % HQ * D + dims[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    x *= tl.rsqrt(tl.sum(x * x, 1) / D + 1e-05)[:, None]
    tl.store(OUT + heads[:, None] * D + dims[None, :], x / (1.0 + tl.exp(-gate)), mask=valid[:, None])

@triton.jit
def _paged_window_partials(Q, KC, VC, KS, VS, TABLE, POS, PART, LSE, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, LENGTH: tl.constexpr, PAGE: tl.constexpr, TABLE_STRIDE: tl.constexpr, WINDOW: tl.constexpr, SM_SCALE: tl.constexpr, SPLITS: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_Q: tl.constexpr):
    batch = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    group: tl.constexpr = HQ // HK
    rows = tl.arange(0, BLOCK_Q)
    q_token = rows // group
    q_head = kv_head * group + rows % group
    dims = tl.arange(0, D)
    first_pos = tl.load(POS + batch * LENGTH)
    positions = first_pos + q_token
    start = tl.maximum(0, first_pos - WINDOW + 1)
    extent: tl.constexpr = WINDOW + LENGTH - 1
    split_width: tl.constexpr = triton.cdiv(extent, SPLITS * BLOCK_S) * BLOCK_S
    q = tl.load(Q + ((batch * LENGTH + q_token[:, None]) * HQ + q_head[:, None]) * D + dims[None, :], mask=q_token[:, None] < LENGTH, other=0.0)
    k_scale = tl.load(KS)
    v_scale = tl.load(VS)
    maximum = tl.full((BLOCK_Q,), float('-inf'), tl.float32)
    denominator = tl.zeros((BLOCK_Q,), tl.float32)
    accumulator = tl.zeros((BLOCK_Q, D), tl.float32)
    for offset in range(0, split_width, BLOCK_S):
        logical = start + split * split_width + offset + tl.arange(0, BLOCK_S)
        valid_key = logical <= first_pos + LENGTH - 1
        pages = tl.load(TABLE + batch * TABLE_STRIDE + logical // PAGE, mask=valid_key, other=-1)
        valid_key &= pages >= 0
        slots = tl.maximum(pages, 0) * PAGE + logical % PAGE
        key = tl.load(KC + (slots[None, :] * HK + kv_head) * D + dims[:, None], mask=valid_key[None, :], other=0.0).to(tl.bfloat16)
        value = tl.load(VC + (slots[:, None] * HK + kv_head) * D + dims[None, :], mask=valid_key[:, None], other=0.0).to(tl.bfloat16)
        scores = tl.dot(q, key).to(tl.float32) * (SM_SCALE * k_scale)
        visible = valid_key[None, :] & (logical[None, :] <= positions[:, None])
        visible &= logical[None, :] > positions[:, None] - WINDOW
        visible &= q_token[:, None] < LENGTH
        scores = tl.where(visible, scores, float('-inf'))
        next_max = tl.maximum(maximum, tl.max(scores, 1))
        finite_max = tl.where(next_max == float('-inf'), 0.0, next_max)
        alpha = tl.exp(maximum - finite_max)
        probabilities = tl.exp(scores - finite_max[:, None])
        denominator = denominator * alpha + tl.sum(probabilities, 1)
        accumulator = accumulator * alpha[:, None] + tl.dot(probabilities.to(tl.bfloat16), value)
        maximum = next_max
    norm = tl.where(denominator > 0, denominator, 1.0)
    result = accumulator * (v_scale / norm[:, None])
    base = (batch * HK + kv_head) * SPLITS + split
    tl.store(PART + (base * BLOCK_Q + rows[:, None]) * D + dims[None, :], result, mask=q_token[:, None] < LENGTH)
    logsum = tl.where(denominator > 0, maximum + tl.log(denominator), float('-inf'))
    tl.store(LSE + base * BLOCK_Q + rows, logsum, mask=q_token < LENGTH)

@triton.jit
def _window_reduce_gate(PART, LSE, QKV, OUT, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, LENGTH: tl.constexpr, STRIDE: tl.constexpr, SPLITS: tl.constexpr, BLOCK_Q: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    b = token // LENGTH
    q_token = token % LENGTH
    group: tl.constexpr = HQ // HK
    kv_head = head // group
    row = q_token * group + head % group
    split = tl.arange(0, SPLITS)
    dims = tl.arange(0, D)
    base = (b * HK + kv_head) * SPLITS + split
    logsum = tl.load(LSE + base * BLOCK_Q + row)
    weights = tl.exp(logsum - tl.max(logsum, 0))
    part = tl.load(PART + (base[:, None] * BLOCK_Q + row) * D + dims[None, :])
    x = tl.sum(weights[:, None] * part, 0) / tl.sum(weights, 0)
    x = x.to(tl.bfloat16).to(tl.float32)
    x *= tl.rsqrt(tl.sum(x * x, 0) / D + 1e-05)
    gate = tl.load(QKV + token * STRIDE + (HQ + 2 * HK) * D + head * D + dims).to(tl.float32)
    tl.store(OUT + (token * HQ + head) * D + dims, x / (1.0 + tl.exp(-gate)))

def optimized_attention(data, qkv, *, custom_window=False):
    cfg = data['config']
    batch, length = (cfg['batch'], cfg['q_len'])
    hq, hk, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    tokens = batch * length
    qkv = qkv.reshape(tokens, -1)
    use_window = custom_window and cfg['window'] > 0 and (length <= 8)
    query_dtype = torch.bfloat16 if use_window else torch.float8_e4m3fn
    q = torch.empty((tokens, hq, d), device=qkv.device, dtype=query_dtype)
    preprocess = _fused_qkv_cache_grouped if tokens >= 32 else _fused_qkv_cache
    preprocess_grid = (tokens, triton.cdiv(hq + hk, 32)) if tokens >= 32 else (tokens, hq + hk)
    preprocess_extra = {'BLOCK_H': 32} if tokens >= 32 else {}
    preprocess[preprocess_grid](qkv, data['positions'], data['cache_loc'], data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], q, hq, hk, d, qkv.stride(0), cfg['rope_theta'], cfg['qk_scale_factor'], not use_window, **preprocess_extra, num_warps=4)
    result = torch.empty((tokens, hq, d), device=qkv.device, dtype=torch.bfloat16)
    if use_window:
        splits = 8 if batch <= 4 else 4
        block_q = max(16, triton.next_power_of_2(length * (hq // hk)))
        partials = torch.empty((batch, hk, splits, block_q, d), device=qkv.device, dtype=torch.float32)
        lse = torch.empty((batch, hk, splits, block_q), device=qkv.device, dtype=torch.float32)
        _paged_window_partials[batch, hk, splits](q, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], data['page_table'], data['positions'], partials, lse, hq, hk, d, length, cfg['page_size'], data['page_table'].stride(0), cfg['window'], cfg['sm_scale'], splits, 64, block_q, num_warps=4 if block_q <= 32 else 8, num_stages=2)
        _window_reduce_gate[tokens, hq](partials, lse, qkv, result, hq, hk, d, length, qkv.stride(0), splits, block_q, num_warps=4)
    else:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
        descale = {}
        if cfg['kv_scale'] != 1.0:
            descale = dict(k_descale=data['k_scale'].reshape(1, 1).expand(batch, hk), v_descale=data['v_scale'].reshape(1, 1).expand(batch, hk))
        window = cfg['window']
        a = flash_attn_with_kvcache(q=q, k_cache=data['k_cache'], v_cache=data['v_cache'], page_table=data['page_table'], cache_seqlens=data['cache_seqlens'], cu_seqlens_q=data['cu_seqlens_q'], max_seqlen_q=length, softmax_scale=cfg['sm_scale'] * cfg['qk_scale_factor'], causal=True, window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data['scheduler_metadata'], **descale)
        if isinstance(a, tuple):
            a = a[0]
        if tokens >= 32:
            _attention_norm_gate_grouped[triton.cdiv(tokens * hq, 16),](a, qkv, result, tokens, hq, hk, d, qkv.stride(0), 16, num_warps=4)
        else:
            _attention_norm_gate[tokens * hq,](a, qkv, result, hq, hk, d, qkv.stride(0), num_warps=4)
    return result.reshape(batch, length, hq * d)
'NVFP4 expert kernels. Original packed weights and scales stay unchanged.'
import torch
import triton
import triton.language as tl

@triton.jit
def _e2m1(code):
    mag = code & 7
    value = tl.where(mag < 4, mag.to(tl.float32) * 0.5, tl.where(mag == 4, 2.0, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0))))
    return tl.where(code & 8 != 0, -value, value)

@triton.jit
def _small_expert_gate_up(X, IDS, W, SF, GS, H, WIDTH: tl.constexpr, INNER: tl.constexpr, TOPK: tl.constexpr, LOCAL_COUNT: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    route = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    expert = tl.load(IDS + route)
    if (expert >= 0) & (expert < LOCAL_COUNT):
        cols = tl.arange(0, BLOCK_K)
        ag = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
        au = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
        for offset in range(0, tl.cdiv(WIDTH, BLOCK_K)):
            kk = offset * BLOCK_K + cols
            x = tl.load(X + route // TOPK * WIDTH + kk, mask=kk < WIDTH, other=0.0).to(tl.float32)
            base = expert * (2 * INNER) * (WIDTH // 2)
            gate = tl.load(W + base + rows[:, None] * (WIDTH // 2) + kk[None, :] // 2, mask=(rows[:, None] < INNER) & (kk[None, :] < WIDTH), other=0.0)
            up = tl.load(W + base + (rows[:, None] + INNER) * (WIDTH // 2) + kk[None, :] // 2, mask=(rows[:, None] < INNER) & (kk[None, :] < WIDTH), other=0.0)
            shift = (kk[None, :] & 1) * 4
            sg = tl.load(SF + expert * (2 * INNER) * (WIDTH // 16) + rows[:, None] * (WIDTH // 16) + kk[None, :] // 16, mask=(rows[:, None] < INNER) & (kk[None, :] < WIDTH), other=0.0).to(tl.float32)
            su = tl.load(SF + expert * (2 * INNER) * (WIDTH // 16) + (rows[:, None] + INNER) * (WIDTH // 16) + kk[None, :] // 16, mask=(rows[:, None] < INNER) & (kk[None, :] < WIDTH), other=0.0).to(tl.float32)
            ag += _e2m1(gate >> shift & 15) * sg * x[None, :]
            au += _e2m1(up >> shift & 15) * su * x[None, :]
        scale = tl.load(GS + expert)
        gate_value = (tl.sum(ag, 1) * scale).to(tl.bfloat16).to(tl.float32)
        up_value = (tl.sum(au, 1) * scale).to(tl.bfloat16).to(tl.float32)
        result = gate_value / (1.0 + tl.exp(-gate_value)) * up_value
        tl.store(H + route * INNER + rows, result, mask=rows < INNER)
    else:
        tl.store(H + route * INNER + rows, 0.0, mask=rows < INNER)

@triton.jit
def _small_expert_down(H, IDS, W, SF, GS, Y, WIDTH: tl.constexpr, INNER: tl.constexpr, LOCAL_COUNT: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    route = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    expert = tl.load(IDS + route)
    if (expert >= 0) & (expert < LOCAL_COUNT):
        cols = tl.arange(0, BLOCK_K)
        accumulator = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
        for offset in range(0, tl.cdiv(INNER, BLOCK_K)):
            kk = offset * BLOCK_K + cols
            x = tl.load(H + route * INNER + kk, mask=kk < INNER, other=0.0).to(tl.float32)
            packed = tl.load(W + expert * WIDTH * (INNER // 2) + rows[:, None] * (INNER // 2) + kk[None, :] // 2, mask=(rows[:, None] < WIDTH) & (kk[None, :] < INNER), other=0.0)
            sf = tl.load(SF + expert * WIDTH * (INNER // 16) + rows[:, None] * (INNER // 16) + kk[None, :] // 16, mask=(rows[:, None] < WIDTH) & (kk[None, :] < INNER), other=0.0).to(tl.float32)
            code = packed >> (kk[None, :] & 1) * 4 & 15
            accumulator += _e2m1(code) * sf * x[None, :]
        result = tl.sum(accumulator, 1) * tl.load(GS + expert)
        tl.store(Y + route * WIDTH + rows, result, mask=rows < WIDTH)
    else:
        tl.store(Y + route * WIDTH + rows, 0.0, mask=rows < WIDTH)

@triton.jit
def _expert_norm_scales(Y, IDS, NW, SCALES, WIDTH: tl.constexpr, LOCAL_COUNT: tl.constexpr, BLOCK: tl.constexpr):
    route = tl.program_id(0)
    expert = tl.load(IDS + route)
    dims = tl.arange(0, BLOCK)
    valid = (expert >= 0) & (expert < LOCAL_COUNT)
    y = tl.load(Y + route * WIDTH + dims, mask=(dims < WIDTH) & valid, other=0.0).to(tl.float32)
    weight = tl.load(NW + dims, mask=dims < WIDTH, other=0.0).to(tl.float32)
    y = y * weight
    y = y.to(tl.bfloat16).to(tl.float32)
    scale = tl.rsqrt(tl.sum(y * y, 0) / WIDTH + 1e-08)
    tl.store(SCALES + route, tl.where(valid, scale, 0.0))

@triton.jit
def _expert_weighted_sum(Y, IDS, RW, NW, SCALES, OUT, WIDTH: tl.constexpr, TOPK: tl.constexpr, LOCAL_COUNT: tl.constexpr, BLOCK: tl.constexpr, ROUTE_BLOCK: tl.constexpr):
    token = tl.program_id(0)
    dims = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slots = tl.arange(0, ROUTE_BLOCK)
    route = token * TOPK + slots
    expert = tl.load(IDS + route, mask=slots < TOPK, other=-1)
    valid = (slots < TOPK) & (expert >= 0) & (expert < LOCAL_COUNT)
    y = tl.load(Y + route[:, None] * WIDTH + dims[None, :], mask=valid[:, None] & (dims[None, :] < WIDTH), other=0.0).to(tl.float32)
    nw = tl.load(NW + dims, mask=dims < WIDTH, other=0.0).to(tl.float32)
    y = (y * nw[None, :]).to(tl.bfloat16).to(tl.float32)
    scale = tl.load(SCALES + route, mask=valid, other=0.0)
    weight = tl.load(RW + route, mask=valid, other=0.0)
    value = tl.sum(y * (scale * weight)[:, None], 0)
    tl.store(OUT + token * WIDTH + dims, value, mask=dims < WIDTH)

def small_experts(x, local_ids, route_weights, packed, norm_weight, *, block_n=4, block_k=512):
    m, width = x.shape
    topk = local_ids.shape[1]
    inner = packed['w2'].shape[2] * 2
    local_count = packed['w2'].shape[0]
    h = torch.empty((m * topk, inner), device=x.device, dtype=torch.bfloat16)
    y = torch.empty((m * topk, width), device=x.device, dtype=torch.bfloat16)
    _small_expert_gate_up[m * topk, triton.cdiv(inner, block_n)](x, local_ids, packed['w13'], packed['w13_sf'], packed['w13_gs'], h, width, inner, topk, local_count, block_n, block_k, num_warps=4)
    _small_expert_down[m * topk, triton.cdiv(width, block_n)](h, local_ids, packed['w2'], packed['w2_sf'], packed['w2_gs'], y, width, inner, local_count, block_n, block_k, num_warps=4)
    return finish_experts(y, local_ids, route_weights, norm_weight, local_count)

def finish_experts(y, local_ids, route_weights, norm_weight, local_count):
    m, topk = local_ids.shape
    width = y.shape[-1]
    scales = torch.empty((m, topk), device=y.device, dtype=torch.float32)
    out = torch.empty((m, width), device=y.device, dtype=torch.bfloat16)
    _expert_norm_scales[m * topk,](y, local_ids, norm_weight, scales, width, local_count, triton.next_power_of_2(width), num_warps=4)
    _expert_weighted_sum[m, triton.cdiv(width, 256)](y, local_ids, route_weights, norm_weight, scales, out, width, topk, local_count, 256, triton.next_power_of_2(topk), num_warps=4)
    return out

@triton.jit
def _grouped_gate_up(X, SORTED, EXPERTS, PADDED, W, SF, GS, H, M: tl.constexpr, WIDTH: tl.constexpr, INNER: tl.constexpr, TOPK: tl.constexpr, LOCAL_COUNT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    block = tl.program_id(0)
    expert = tl.load(EXPERTS + block)
    if (block * BLOCK_M < tl.load(PADDED)) & (expert >= 0) & (expert < LOCAL_COUNT):
        slots = tl.load(SORTED + block * BLOCK_M + tl.arange(0, BLOCK_M))
        rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        kk = tl.arange(0, BLOCK_K)
        gate_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        up_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for offset in range(0, tl.cdiv(WIDTH, BLOCK_K)):
            cols = offset * BLOCK_K + kk
            x = tl.load(X + slots[:, None] // TOPK * WIDTH + cols[None, :], mask=(slots[:, None] < M * TOPK) & (cols[None, :] < WIDTH), other=0.0)
            base = expert * (2 * INNER) * (WIDTH // 2)
            pg = tl.load(W + base + rows[None, :] * (WIDTH // 2) + cols[:, None] // 2, mask=(rows[None, :] < INNER) & (cols[:, None] < WIDTH), other=0.0)
            pu = tl.load(W + base + (rows[None, :] + INNER) * (WIDTH // 2) + cols[:, None] // 2, mask=(rows[None, :] < INNER) & (cols[:, None] < WIDTH), other=0.0)
            scale_base = expert * (2 * INNER) * (WIDTH // 16)
            sg = tl.load(SF + scale_base + rows[None, :] * (WIDTH // 16) + cols[:, None] // 16, mask=(rows[None, :] < INNER) & (cols[:, None] < WIDTH), other=0.0).to(tl.float32)
            su = tl.load(SF + scale_base + (rows[None, :] + INNER) * (WIDTH // 16) + cols[:, None] // 16, mask=(rows[None, :] < INNER) & (cols[:, None] < WIDTH), other=0.0).to(tl.float32)
            shift = (cols[:, None] & 1) * 4
            wg = (_e2m1(pg >> shift & 15) * sg).to(tl.bfloat16)
            wu = (_e2m1(pu >> shift & 15) * su).to(tl.bfloat16)
            gate_acc = tl.dot(x, wg, gate_acc)
            up_acc = tl.dot(x, wu, up_acc)
        scale = tl.load(GS + expert)
        gate = (gate_acc * scale).to(tl.bfloat16).to(tl.float32)
        up = (up_acc * scale).to(tl.bfloat16).to(tl.float32)
        value = gate / (1.0 + tl.exp(-gate)) * up
        tl.store(H + slots[:, None] * INNER + rows[None, :], value, mask=(slots[:, None] < M * TOPK) & (rows[None, :] < INNER))

@triton.jit
def _grouped_down(H, SORTED, EXPERTS, PADDED, W, SF, GS, Y, M: tl.constexpr, WIDTH: tl.constexpr, INNER: tl.constexpr, TOPK: tl.constexpr, LOCAL_COUNT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    block = tl.program_id(0)
    expert = tl.load(EXPERTS + block)
    if (block * BLOCK_M < tl.load(PADDED)) & (expert >= 0) & (expert < LOCAL_COUNT):
        slots = tl.load(SORTED + block * BLOCK_M + tl.arange(0, BLOCK_M))
        rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        kk = tl.arange(0, BLOCK_K)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for offset in range(0, tl.cdiv(INNER, BLOCK_K)):
            cols = offset * BLOCK_K + kk
            h = tl.load(H + slots[:, None] * INNER + cols[None, :], mask=(slots[:, None] < M * TOPK) & (cols[None, :] < INNER), other=0.0)
            p = tl.load(W + expert * WIDTH * (INNER // 2) + rows[None, :] * (INNER // 2) + cols[:, None] // 2, mask=(rows[None, :] < WIDTH) & (cols[:, None] < INNER), other=0.0)
            sf = tl.load(SF + expert * WIDTH * (INNER // 16) + rows[None, :] * (INNER // 16) + cols[:, None] // 16, mask=(rows[None, :] < WIDTH) & (cols[:, None] < INNER), other=0.0).to(tl.float32)
            w = (_e2m1(p >> (cols[:, None] & 1) * 4 & 15) * sf).to(tl.bfloat16)
            accumulator = tl.dot(h, w, accumulator)
        value = accumulator * tl.load(GS + expert)
        tl.store(Y + slots[:, None] * WIDTH + rows[None, :], value, mask=(slots[:, None] < M * TOPK) & (rows[None, :] < WIDTH))

def grouped_experts(x, local_ids, route_weights, packed, norm_weight, *, block_m=32, block_n=64, block_k=64):
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    m, width = x.shape
    topk = local_ids.shape[1]
    inner = packed['w2'].shape[2] * 2
    local_count = packed['w2'].shape[0]
    local_ids = torch.where((local_ids >= 0) & (local_ids < local_count), local_ids, -1).to(torch.int32)
    sorted_ids, block_experts, padded = moe_align_block_size(local_ids, block_m, 256)
    h = torch.empty((m * topk, inner), device=x.device, dtype=torch.bfloat16)
    y = torch.empty((m * topk, width), device=x.device, dtype=torch.bfloat16)
    blocks = block_experts.numel()
    options = dict(num_warps=4, num_stages=2)
    _grouped_gate_up[blocks, triton.cdiv(inner, block_n)](x, sorted_ids, block_experts, padded, packed['w13'], packed['w13_sf'], packed['w13_gs'], h, m, width, inner, topk, local_count, block_m, block_n, block_k, **options)
    _grouped_down[blocks, triton.cdiv(width, block_n)](h, sorted_ids, block_experts, padded, packed['w2'], packed['w2_sf'], packed['w2_gs'], y, m, width, inner, topk, local_count, block_m, block_n, block_k, **options)
    return finish_experts(y, local_ids, route_weights, norm_weight, local_count)

def _fused_layer_prepare(weights):
    packed = {name: weights[name].clone() for name in ('w13', 'w13_sf', 'w13_gs', 'w2', 'w2_sf', 'w2_gs')}
    state = _sglang_prepare(weights)
    state['packed'] = packed
    return state

def _native_layer_dense_without_lt(x, w):
    m, k = x.shape
    n = w.shape[0]
    if m == 1 and x.stride(1) == 1:
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        _projection_gemv[triton.cdiv(n, 4),](x, w, out, n, k, 4, 1024, num_warps=4)
        return out
    if DENSE_SPLITK and 1 < m <= 32:
        return splitk_dense(x, w)
    return _bf16_gemm_dispatch_impl(x, w, None)

def _layer_router(x, state):
    m, k = x.shape
    n = state['router'].shape[0]
    if m > 256:
        acc = torch.mm(x, state['router_hi_t'], out_dtype=torch.float32)
        return acc + torch.mm(x, state['router_lo_t'], out_dtype=torch.float32)
    split = 16 if m <= 32 else 4 if m <= 128 else 2
    part = torch.empty((split, m, n), device=x.device, dtype=torch.float32)
    out = torch.empty((m, n), device=x.device, dtype=torch.float32)
    _router_partials[triton.cdiv(m, 16), triton.cdiv(n, 32), split](x, state['router_hi_t'], state['router_lo_t'], part, m, n, k, x.stride(0), x.stride(1), split, 16, 32, 64, num_warps=4, num_stages=2)
    _router_reduce[triton.cdiv(m * n, 256),](part, out, m * n, split, 256, num_warps=4)
    return out

def _fallback_layer_experts(x, topk_weights, topk_ids, state):
    if x.shape[0] <= 8:
        local_ids = state['bank']['expert_map'][topk_ids].contiguous()
        return small_experts(x, local_ids, topk_weights, state['packed'], state['post_expert_w'])
    if GROUPED_EXPERTS and x.shape[0] >= 128:
        local_ids = state['bank']['expert_map'][topk_ids].contiguous()
        return grouped_experts(x, local_ids, topk_weights, state['packed'], state['post_expert_w'], block_m=GROUPED_M)
    return _marlin_layer_experts(x, topk_weights, topk_ids, state)
CUSTOM_WINDOW = False
DENSE_SPLITK = False
GROUPED_EXPERTS = False
GROUPED_M = 32
"Routed NVFP4 experts on Hopper in one persistent CUDA kernel (compiled in-process with NVRTC).\n\nprepare() permutes each local expert's packed E2M1 codes and E4M3 block scales into the order the\nkernel's TMA stages and mma.sync fragments read them: a lossless bit and byte permutation, the\nsame NVFP4 values in the same number of bytes. Nothing is dequantized ahead of time.\n\nOne launch per call, one CTA per SM:\n  routing   every CTA builds the same per-expert pair lists and token tiles (largest experts\n            first) in shared memory from topk_ids, deterministically.\n  experts   a dynamic queue of items: (token tile, block of weight rows, k-split) of the gate/up\n            GEMM, then of the down GEMM. A producer warp streams an item's weights, scales and\n            activation rows into a shared-memory ring with cp.async.bulk; eight consumer warps\n            unpack E2M1 to BF16 in registers (exact: E2M1 x E4M3 fits BF16), run mma.sync\n            m16n8k16 with FP32 accumulation and apply the FP32 global scale after. Gate/up items\n            end with SwiGLU and write the BF16 intermediate; a down item streams its weights,\n            waits for its tile's gate/up items, then writes FP32 partial outputs.\n  combine   once every down item is done: per token, each local expert output's RMSNorm\n            (scaled by 1 + w first), weighted by its routing weight and summed, in BF16.\nWork counters live in a small workspace that the last CTA to finish resets for the next call.\n"
import ctypes
from typing import TypedDict
import torch
import triton
import triton.language as tl

class NativeExpertWeights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor

class NativeExpertConfig(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str

class NativeExpertInputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: NativeExpertConfig
H = 4096
I = 4096
TOPK = 8
NLOCAL = 32
MAX_M = 16384
ONE_TOKEN = True
NS_MAX = 4
CTR_WORDS = 131072
SMEM_MAX = 232448
CUDA_SRC = '\n#define MOE_STSM\n\n#ifndef MOE_NO_XPIPE_DEFAULT\n#define MOE_XPIPE\n#endif\n#ifndef MOE_SPLW\n#define MOE_SPLW 0.5f\n#endif\n#ifndef MOE_NEW_GATHER\n#define MOE_OLD_GATHER\n#endif\n#ifndef MOE_NO_TANH_SILU\n#define MOE_TANH_SILU\n#endif\n#ifndef MOE_NO_WG2_PF\n#define MOE_WG2_PF\n#endif\n#ifndef MOE_NO_REPI\n#define MOE_REPI\n#endif\n#ifndef MOE_NO_GEARLY2\n#define MOE_GEARLY2\n#endif\n#ifndef MOE_KSX8\n#define MOE_KSX8 2\n#endif\n#ifndef MOE_COMBINE_IN\n#define MOE_NO_COMBINE\n#endif\n\n#ifndef MOE_TMAP_MAIN\n#define MOE_NO_TMAP\n#endif\ntypedef unsigned int u32;\ntypedef unsigned short u16;\ntypedef unsigned long long u64;\n#define DEVI __device__ __forceinline__\n//@@PG_SRC@@\n\nstruct __align__(16) StageInfo { int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1; };\n\nDEVI u32 smem_addr(const void* p) {\n  u32 r;\n  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));\n  return r;\n}\nDEVI float u2f(u32 x) { float f; asm("mov.b32 %0, %1;" : "=f"(f) : "r"(x)); return f; }\nDEVI void mbar_init(u32 bar, u32 count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");\n}\nDEVI void mbar_arrive_tx(u32 bar, u32 bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");\n}\nDEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }\nDEVI bool mbar_try(u32 bar, u32 parity) {\n  u32 ok;\n  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"\n               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  return ok != 0;\n}\n#ifndef MOE_SUSPEND\n#define MOE_SUSPEND 1000000\n#endif\nDEVI bool mbar_try_s(u32 bar, u32 parity) {\n  u32 ok;\n  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"\n               : "=r"(ok) : "r"(bar), "r"(parity), "n"(MOE_SUSPEND) : "memory");\n  return ok != 0;\n}\n#ifdef MOE_SUSPEND_ALL\nDEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try_s(bar, parity)) {} }\n#else\nDEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try(bar, parity)) {} }\n#endif\nDEVI void mbar_sleep(u32 bar, u32 parity) {\n#ifdef MOE_NO_SUSPEND_PS\n  while (!mbar_try(bar, parity)) {}\n#else\n  while (!mbar_try_s(bar, parity)) {}\n#endif\n}\nDEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {\n#ifdef MOE_NO_HINT\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n#else\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");\n#endif\n}\nDEVI void tma_4d(u32 dst, u64 tmap, int c0, int c1, int c2, int c3, u32 bar, u64 pol) {\n  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"\n               " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"\n               :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar), "l"(pol) : "memory");\n}\nDEVI void tma_3d(u32 dst, u64 tmap, int c0, int c1, int c2, u32 bar, u64 pol) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"\n               " [%0], [%1, {%2, %3, %4}], [%5], %6;"\n               :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory");\n}\nDEVI void prefetch_l2(const void* src, u32 bytes) {\n  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");\n}\nDEVI u64 policy_evict_first() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }\nDEVI u64 policy_evict_last() { u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }\nDEVI int ld_acquire(const int* p) {\n  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;\n}\nDEVI void red_release_add(int* p, int v) {\n  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");\n}\nDEVI u32 gtimer() { u32 t; asm volatile("mov.u32 %0, %globaltimer_lo;" : "=r"(t)); return t; }\n#ifdef MOE_TRACE\n__shared__ int tr_n[2];  // events so far per half (shared memory: no global round trip per event)\nDEVI void trace_ev(int* ctr, int half, int code, int item) {\n  int* b = ctr + 32768 + blockIdx.x * 512 + half * 256;\n  const int n = code == 0 ? 0 : tr_n[half];\n  if (code == 0) tr_n[1] = 0;\n  if (n < (half ? 95 : 127)) { b[1 + 2 * n] = (code << 24) | (item & 0xFFFFFF); b[2 + 2 * n] = (int)gtimer(); b[0] = n + 1; tr_n[half] = n + 1; }\n}\n#define MOE_TR(half, code, item) trace_ev(P.ctr, half, code, item)\n#else\n#define MOE_TR(half, code, item)\n#endif\nDEVI u32 ctimer() { u64 t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return (u32)(t >> 4); }\nDEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }\nDEVI void group_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }\n#ifdef MOE_HMUL_NONE\nDEVI u32 bmul2(u32 a, u32 b) { return a; }\n#elif defined(MOE_NO_HMUL)\nDEVI u32 bmul2(u32 a, u32 b) { return a ^ b; }\n#elif defined(MOE_BFMA)\n__constant__ u32 c_nz2 = 0x80008000u;\nDEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c_nz2)); return d; }\n#else\nDEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }\n#endif\nDEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }\nDEVI float silu_mul(float g, float u) {\n#ifdef MOE_TANH_SILU\n  float t;\n  const float h = 0.5f * g;\n  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));\n  return fmaf(h, t, h) * u;\n#else\n  return __fdividef(g, 1.f + __expf(-g)) * u;\n#endif\n}\nDEVI void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n\n__constant__ u32 c_s16 = 16u;\n#ifdef MOE_FAST_SCALES\ntemplate <int K, bool IM = false> DEVI u32 scale_of(u32 w) {\n#ifdef MOE_NO_SCALE\n  return w + K;\n#endif\n  u32 x;\n  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | (K << 8) | K));\n  return x * (IM ? c_s16 : 16u) + 0x77007700u;\n}\n#else\nDEVI u32 scale_pair(u32 b);\ntemplate <int K, bool IM = false> DEVI u32 scale_of(u32 w) { return scale_pair((w >> (8 * K)) & 0xFF); }\n#endif\nDEVI u32 scale_pair(u32 b) {\n#ifdef MOE_NO_DEQ\n  return b * 0x00100010u;\n#endif\n  float f = u2f(((b & 0x80u) << 24) | ((b & 0x7Fu) << 20));  // s * 2^-120\n  f = f * 6.6461399789245794e35f;                             // * 2^119\n  f = f * 6.6461399789245794e35f;                             // * 2^119\n  u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(f)); return r;\n}\n\n#define M_BF 0x81C081C0u\nDEVI u32 rotl(u32 x, u32 r) { u32 d; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r)); return d; }\n#ifndef MOE_DEQ_IM\n#define MOE_DEQ_IM 2\n#endif\n__constant__ u32 c_shl[2] = {16u, 64u};\nDEVI void dequant(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {\n#ifdef MOE_NO_DEQ\n  a0 = q; a1 = q ^ sg; a2 = q + sg8; a3 = q; return;\n#endif\n  u32 o0 = q & M_BF;\n#if MOE_DEQ_IM >= 1\n  u32 o1 = (q * c_shl[0]) & M_BF;\n#else\n  u32 o1 = rotl(q, 4) & M_BF;\n#endif\n  u32 o2 = rotl(q, 10) & M_BF;\n#if MOE_DEQ_IM >= 2\n  u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);\n#else\n  u32 o3 = (rotl(q, 6) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);\n#endif\n  a0 = bmul2(o0, sg);\n  a1 = bmul2(o1, sg8);\n  a2 = bmul2(o2, sg);\n  a3 = bmul2(o3, sg8);\n}\n\n\ntemplate <int K> DEVI u32 mopt_scale_two(u32 w) {\n#ifdef MOE_FAST_SCALES\n  u32 x;\n  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | ((K + 1) << 8) | K));\n  return x * c_s16 + 0x77007700u;\n#else\n  const u32 l = scale_pair((w >> (8 * K)) & 255u);\n  const u32 h = scale_pair((w >> (8 * (K + 1))) & 255u);\n  return (l & 65535u) | (h << 16);\n#endif\n}\nDEVI u32 mopt_bmul_lo(u32 a, u32 s) {\n  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d;\n}\nDEVI u32 mopt_bmul_hi(u32 a, u32 s) {\n  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d;\n}\nDEVI void mopt_dequant_pair(u32 q, u32 sp, u32& a0, u32& a1, u32& a2, u32& a3) {\n  const u32 r10 = rotl(q, 10);\n  const u32 o0 = q & M_BF;\n  const u32 o1 = (q * c_shl[0]) & M_BF;\n  const u32 o2 = r10 & M_BF;\n  const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | ((r10 * c_shl[0]) & 0x01000100u);\n  a0 = mopt_bmul_lo(o0, sp); a1 = mopt_bmul_hi(o1, sp);\n  a2 = mopt_bmul_lo(o2, sp); a3 = mopt_bmul_hi(o3, sp);\n}\n\nDEVI u64 wg_desc(u32 saddr) {\n  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);\n}\nDEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\nDEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\ntemplate <int NT> DEVI void wgmma_n8(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n16(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n24(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n32(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n40(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n48(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n56(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n64(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n72(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]), "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n80(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]), "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3]), "+f"(acc[9][0]), "+f"(acc[9][1]), "+f"(acc[9][2]), "+f"(acc[9][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n88(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, {%44,%45,%46,%47}, %48, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]), "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3]), "+f"(acc[9][0]), "+f"(acc[9][1]), "+f"(acc[9][2]), "+f"(acc[9][3]), "+f"(acc[10][0]), "+f"(acc[10][1]), "+f"(acc[10][2]), "+f"(acc[10][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n96(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]), "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3]), "+f"(acc[9][0]), "+f"(acc[9][1]), "+f"(acc[9][2]), "+f"(acc[9][3]), "+f"(acc[10][0]), "+f"(acc[10][1]), "+f"(acc[10][2]), "+f"(acc[10][3]), "+f"(acc[11][0]), "+f"(acc[11][1]), "+f"(acc[11][2]), "+f"(acc[11][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n104(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, {%52,%53,%54,%55}, %56, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]), "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3]), "+f"(acc[9][0]), "+f"(acc[9][1]), "+f"(acc[9][2]), "+f"(acc[9][3]), "+f"(acc[10][0]), "+f"(acc[10][1]), "+f"(acc[10][2]), "+f"(acc[10][3]), "+f"(acc[11][0]), "+f"(acc[11][1]), "+f"(acc[11][2]), "+f"(acc[11][3]), "+f"(acc[12][0]), "+f"(acc[12][1]), "+f"(acc[12][2]), "+f"(acc[12][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n112(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%56,%57,%58,%59}, %60, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]), "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3]), "+f"(acc[9][0]), "+f"(acc[9][1]), "+f"(acc[9][2]), "+f"(acc[9][3]), "+f"(acc[10][0]), "+f"(acc[10][1]), "+f"(acc[10][2]), "+f"(acc[10][3]), "+f"(acc[11][0]), "+f"(acc[11][1]), "+f"(acc[11][2]), "+f"(acc[11][3]), "+f"(acc[12][0]), "+f"(acc[12][1]), "+f"(acc[12][2]), "+f"(acc[12][3]), "+f"(acc[13][0]), "+f"(acc[13][1]), "+f"(acc[13][2]), "+f"(acc[13][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n120(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59}, {%60,%61,%62,%63}, %64, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]), "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3]), "+f"(acc[9][0]), "+f"(acc[9][1]), "+f"(acc[9][2]), "+f"(acc[9][3]), "+f"(acc[10][0]), "+f"(acc[10][1]), "+f"(acc[10][2]), "+f"(acc[10][3]), "+f"(acc[11][0]), "+f"(acc[11][1]), "+f"(acc[11][2]), "+f"(acc[11][3]), "+f"(acc[12][0]), "+f"(acc[12][1]), "+f"(acc[12][2]), "+f"(acc[12][3]), "+f"(acc[13][0]), "+f"(acc[13][1]), "+f"(acc[13][2]), "+f"(acc[13][3]), "+f"(acc[14][0]), "+f"(acc[14][1]), "+f"(acc[14][2]), "+f"(acc[14][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void wgmma_n128(float (&acc)[NT][4], const u32* a, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0; }"\n               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]), "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3]), "+f"(acc[9][0]), "+f"(acc[9][1]), "+f"(acc[9][2]), "+f"(acc[9][3]), "+f"(acc[10][0]), "+f"(acc[10][1]), "+f"(acc[10][2]), "+f"(acc[10][3]), "+f"(acc[11][0]), "+f"(acc[11][1]), "+f"(acc[11][2]), "+f"(acc[11][3]), "+f"(acc[12][0]), "+f"(acc[12][1]), "+f"(acc[12][2]), "+f"(acc[12][3]), "+f"(acc[13][0]), "+f"(acc[13][1]), "+f"(acc[13][2]), "+f"(acc[13][3]), "+f"(acc[14][0]), "+f"(acc[14][1]), "+f"(acc[14][2]), "+f"(acc[14][3]), "+f"(acc[15][0]), "+f"(acc[15][1]), "+f"(acc[15][2]), "+f"(acc[15][3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\ntemplate <int NT> DEVI void pin_acc(float (&acc)[2][NT][4]) {\n#pragma unroll\n  for (int a = 0; a < 2; ++a)\n#pragma unroll\n    for (int b = 0; b < NT; ++b)\n#pragma unroll\n      for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[a][b][c]) :: "memory");\n}\n\nDEVI int kperm_pos(int k) {\n  const int tg = k >> 4, jj = (k >> 2) & 3, r = k & 3;\n  return 16 * jj + 2 * tg + (r & 1) + ((r >> 1) << 3);\n}\nDEVI int wg_xoff(int i, int k, int T) {\n  const int q = kperm_pos(k & 63);\n  const int pc = (q >> 3) ^ (i & 7);\n  return ((k >> 6) * T + i) * 64 + pc * 8 + (q & 7);\n}\n\nDEVI void pin_a(u32 (&a)[2][4][4]) {\n#pragma unroll\n  for (int i = 0; i < 2; ++i)\n#pragma unroll\n    for (int j = 0; j < 4; ++j)\n#pragma unroll\n      for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(a[i][j][k]) :: "memory");\n}\ntemplate <int NT, int NTL>\nDEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,\n                           u32 xaddr, int T, u32 rel_bar, bool last, u32 (&A)[2][2][4][4]) {\n#ifndef MOE_WG_QPERKK\n  uint4 qw[2][4];\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk) {\n    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);\n    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);\n  }\n#else\n  uint4 qn0 = *reinterpret_cast<const uint4*>(wbase), qn1 = *reinterpret_cast<const uint4*>(wbase + 2048);\n#endif\n  const uint2 sv0 = *reinterpret_cast<const uint2*>(sclb);\n  const uint2 sv1 = *reinterpret_cast<const uint2*>(sclb + 256);\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk) {\n#ifndef MOE_WG_QPERKK\n    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];\n#else\n#ifdef MOE_WG_PF\n    const uint4 q0 = qn0, q1 = qn1;\n    if (kk < 3) {\n      qn0 = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * 512);\n      qn1 = *reinterpret_cast<const uint4*>(wbase + 2048 + (kk + 1) * 512);\n    }\n#else\n    const uint4 q0 = kk ? *reinterpret_cast<const uint4*>(wbase + kk * 512) : qn0;\n    const uint4 q1 = kk ? *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512) : qn1;\n#endif\n#endif\n    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;\n    constexpr bool SIM = NTL == 1;\n    const u32 sg0 = (kk & 1) ? scale_of<2, SIM>(sw0) : scale_of<0, SIM>(sw0);\n    const u32 sg80 = (kk & 1) ? scale_of<3, SIM>(sw0) : scale_of<1, SIM>(sw0);\n    const u32 sg1 = (kk & 1) ? scale_of<2, SIM>(sw1) : scale_of<0, SIM>(sw1);\n    const u32 sg81 = (kk & 1) ? scale_of<3, SIM>(sw1) : scale_of<1, SIM>(sw1);\n    u32 (&Ab)[2][4][4] = A[kk & 1];\n    dequant(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);\n    dequant(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);\n    dequant(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);\n    dequant(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);\n    dequant(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);\n    dequant(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);\n    dequant(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);\n    dequant(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);\n    wg_fence();\n    const u64 d0 = wg_desc(xaddr + kk * T * 128);\n#pragma unroll\n    for (int jj = 0; jj < 4; ++jj) {\n#pragma unroll\n      for (int r = 0; r < 2; ++r) {\n        if constexpr (NTL == 1) wgmma_n8<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 2) wgmma_n16<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 3) wgmma_n24<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 4) wgmma_n32<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 5) wgmma_n40<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 6) wgmma_n48<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 7) wgmma_n56<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 8) wgmma_n64<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 9) wgmma_n72<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 10) wgmma_n80<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 11) wgmma_n88<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 12) wgmma_n96<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 13) wgmma_n104<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 14) wgmma_n112<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else if constexpr (NTL == 15) wgmma_n120<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n        else wgmma_n128<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);\n      }\n    }\n    wg_commit();\n    wg_wait<1>();\n#ifdef MOE_XPIPE\n    pin_a(A[(kk + 1) & 1]);  // the group that read these registers has retired\n#endif\n#ifdef MOE_XPIPE\n    if (kk == 0 && rel_bar) {  // the previous stage\'s last group has retired: release its slot\n      __syncwarp();\n      if ((threadIdx.x & 31) == 0) mbar_arrive(rel_bar);\n    }\n#endif\n  }\n#ifdef MOE_XPIPE\n  if (!rel_bar && !last) return;  // pipelined stage: the caller retires the last group\n  if (!last) return;\n#endif\n  wg_wait<0>();\n  pin_acc<NT>(acc);\n}\n\ntemplate <int NT, int NTL>\nDEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,\n                           u32 xaddr, int T) {\n  u32 A[2][2][4][4];\n  stage_compute_wg<NT, NTL>(acc, wbase, sclb, xaddr, T, 0u, true, A);\n}\n\ntemplate <int NT, int NTL>\nDEVI void wg_issue4(float (&acc)[NT][4], const u32 (&Ab)[4][4], u64 d0) {\n#pragma unroll\n  for (int jj = 0; jj < 4; ++jj) {\n    if constexpr (NTL == 3) wgmma_n24<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 4) wgmma_n32<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 5) wgmma_n40<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 6) wgmma_n48<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 7) wgmma_n56<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 8) wgmma_n64<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 9) wgmma_n72<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 10) wgmma_n80<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 11) wgmma_n88<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 12) wgmma_n96<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 13) wgmma_n104<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 14) wgmma_n112<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else if constexpr (NTL == 15) wgmma_n120<NT>(acc, Ab[jj], d0 + 2 * jj);\n    else wgmma_n128<NT>(acc, Ab[jj], d0 + 2 * jj);\n  }\n}\nDEVI void pin_a4(u32 (&a)[4][4]) {\n#pragma unroll\n  for (int j = 0; j < 4; ++j)\n#pragma unroll\n    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(a[j][k]) :: "memory");\n}\ntemplate <int NT, int NTL, bool DRAIN>\nDEVI void stage_compute_wg2(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,\n                            u32 xaddr, int T, u32 rel_bar, u32 (&A)[2][4][4]) {\n  xaddr = __shfl_sync(0xffffffffu, xaddr, 0);\n  const uint2 sv0 = *reinterpret_cast<const uint2*>(sclb);\n  const uint2 sv1 = *reinterpret_cast<const uint2*>(sclb + 256);\n#ifdef MOE_WG2_PF\n  uint4 qn = *reinterpret_cast<const uint4*>(wbase);\n#endif\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk) {\n    const u64 d0 = wg_desc(xaddr + kk * T * 128);\n#pragma unroll\n    for (int r = 0; r < 2; ++r) {\n#ifdef MOE_WG2_PF\n      const uint4 q = qn;  // the next group\'s words load under this group\'s dequant\n      if (kk * 2 + r < 7) qn = *reinterpret_cast<const uint4*>(wbase + (r ^ 1) * 2048 + (kk + r) * 512);\n#else\n      const uint4 q = *reinterpret_cast<const uint4*>(wbase + r * 2048 + kk * 512);\n#endif\n      const u32 sw = r ? (kk < 2 ? sv1.x : sv1.y) : (kk < 2 ? sv0.x : sv0.y);\n      constexpr bool SIM = NTL == 1;\n      const u32 sg = (kk & 1) ? scale_of<2, SIM>(sw) : scale_of<0, SIM>(sw);\n      const u32 sg8 = (kk & 1) ? scale_of<3, SIM>(sw) : scale_of<1, SIM>(sw);\n      u32 (&Ab)[4][4] = A[r];\n      dequant(q.x, sg, sg8, Ab[0][0], Ab[0][1], Ab[0][2], Ab[0][3]);\n      dequant(q.y, sg, sg8, Ab[1][0], Ab[1][1], Ab[1][2], Ab[1][3]);\n      dequant(q.z, sg, sg8, Ab[2][0], Ab[2][1], Ab[2][2], Ab[2][3]);\n      dequant(q.w, sg, sg8, Ab[3][0], Ab[3][1], Ab[3][2], Ab[3][3]);\n      wg_fence();\n      wg_issue4<NT, NTL>(acc[r], Ab, d0);\n      wg_commit();\n      wg_wait<1>();\n      pin_a4(A[r ^ 1]);  // its group has retired\n      if (kk == 0 && r == 0 && rel_bar) {\n        __syncwarp();\n        if ((threadIdx.x & 31) == 0) mbar_arrive(rel_bar);\n      }\n    }\n  }\n  if constexpr (DRAIN) {\n    wg_wait<0>();\n    pin_acc<NT>(acc);\n    pin_a4(A[0]);\n    pin_a4(A[1]);\n  }\n}\n\ntemplate <int NT, int NTL, int GOFF, bool DRAIN>\nDEVI void stage_compute_wg3(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,\n                            u32 xaddr, int T, u32 rel_bar, u32 (&A)[3][4][4]) {\n  xaddr = __shfl_sync(0xffffffffu, xaddr, 0);  // warp-uniform: descriptors in uniform registers\n  const uint2 sv0 = *reinterpret_cast<const uint2*>(sclb);\n  const uint2 sv1 = *reinterpret_cast<const uint2*>(sclb + 256);\n  uint4 qn = *reinterpret_cast<const uint4*>(wbase);\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk) {\n    const u64 d0 = wg_desc(xaddr + kk * T * 128);\n#pragma unroll\n    for (int r = 0; r < 2; ++r) {\n      const int n = GOFF + 2 * kk + r;\n      const uint4 q = qn;\n      if (kk * 2 + r < 7) qn = *reinterpret_cast<const uint4*>(wbase + (r ^ 1) * 2048 + (kk + r) * 512);\n      const u32 sw = r ? (kk < 2 ? sv1.x : sv1.y) : (kk < 2 ? sv0.x : sv0.y);\n      constexpr bool SIM = NTL == 1;\n      const u32 sg = (kk & 1) ? scale_of<2, SIM>(sw) : scale_of<0, SIM>(sw);\n      const u32 sg8 = (kk & 1) ? scale_of<3, SIM>(sw) : scale_of<1, SIM>(sw);\n      u32 (&Ab)[4][4] = A[n % 3];\n      dequant(q.x, sg, sg8, Ab[0][0], Ab[0][1], Ab[0][2], Ab[0][3]);\n      dequant(q.y, sg, sg8, Ab[1][0], Ab[1][1], Ab[1][2], Ab[1][3]);\n      dequant(q.z, sg, sg8, Ab[2][0], Ab[2][1], Ab[2][2], Ab[2][3]);\n      dequant(q.w, sg, sg8, Ab[3][0], Ab[3][1], Ab[3][2], Ab[3][3]);\n      wg_fence();\n      wg_issue4<NT, NTL>(acc[r], Ab, d0);\n      wg_commit();\n      wg_wait<2>();\n      pin_a4(A[(n + 1) % 3]);  // group n - 2 has retired: its buffer is the next group\'s\n      if (kk == 0 && r == 1 && rel_bar) {\n        __syncwarp();\n        if ((threadIdx.x & 31) == 0) mbar_arrive(rel_bar);\n      }\n    }\n  }\n  if constexpr (DRAIN) {\n    wg_wait<0>();\n    pin_acc<NT>(acc);\n    pin_a4(A[0]);\n    pin_a4(A[1]);\n    pin_a4(A[2]);\n  }\n}\n\ntemplate <int NT, int NTL>\nDEVI void stage_compute(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,\n                        const unsigned char* xbase, int XP) {\n  uint4 qw[2][4];\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk) {\n    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);\n    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);\n  }\n  const uint2 sv0 = *reinterpret_cast<const uint2*>(sclb);\n  const uint2 sv1 = *reinterpret_cast<const uint2*>(sclb + 256);\n  uint4 bx[2][NTL][2];\n#pragma unroll\n  for (int nt = 0; nt < NTL; ++nt) {\n    const unsigned char* xp = xbase + nt * 8 * XP;\n#ifdef MOE_NO_BLDS\n    bx[0][nt][0] = qw[0][nt & 3]; bx[0][nt][1] = qw[1][nt & 3];\n#else\n    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);\n    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);\n#endif\n  }\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk) {\n    if (kk < 3) {\n#pragma unroll\n      for (int nt = 0; nt < NTL; ++nt) {\n        const unsigned char* xp = xbase + nt * 8 * XP + (kk + 1) * 128;\n#ifdef MOE_NO_BLDS\n        bx[(kk + 1) & 1][nt][0] = qw[1][(kk + nt) & 3]; bx[(kk + 1) & 1][nt][1] = qw[0][(kk + nt) & 3];\n#else\n        bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);\n        bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);\n#endif\n      }\n    }\n    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];\n    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;\n    constexpr bool SIM = NTL == 1;\n    const u32 sp0 = (kk & 1) ? mopt_scale_two<2>(sw0) : mopt_scale_two<0>(sw0);\n    const u32 sp1 = (kk & 1) ? mopt_scale_two<2>(sw1) : mopt_scale_two<0>(sw1);\n    u32 A[2][4][4];\n    mopt_dequant_pair(q0.x, sp0, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);\n    mopt_dequant_pair(q0.y, sp0, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);\n    mopt_dequant_pair(q0.z, sp0, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);\n    mopt_dequant_pair(q0.w, sp0, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);\n    mopt_dequant_pair(q1.x, sp1, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);\n    mopt_dequant_pair(q1.y, sp1, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);\n    mopt_dequant_pair(q1.z, sp1, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);\n    mopt_dequant_pair(q1.w, sp1, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);\n#pragma unroll\n    for (int nt = 0; nt < NTL; ++nt) {\n      const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];\n      const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n#pragma unroll\n      for (int jj = 0; jj < 4; ++jj)\n#pragma unroll\n        for (int r = 0; r < 2; ++r)\n#ifdef MOE_MMA_SINK\n          asm volatile("" :: "r"(A[r][jj][0]), "r"(A[r][jj][1]), "r"(A[r][jj][2]), "r"(A[r][jj][3]), "r"(B[2 * jj]), "r"(B[2 * jj + 1]));\n#elif defined(MOE_NO_MMA)\n          acc[r][nt][jj] += u2f(A[r][jj][0] ^ A[r][jj][1] ^ A[r][jj][2] ^ A[r][jj][3] ^ B[2 * jj] ^ B[2 * jj + 1]);\n#else\n#ifdef MOE_SPLITACC\n          if (jj & 1) mma16816(acc2[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);\n          else\n#endif\n          mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);\n#endif\n    }\n  }\n}\n\nDEVI void ldsm_x4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));\n}\ntemplate <int NT, int NTL>\nDEVI void stage_compute_lm(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,\n                           u32 xaddr, int T) {\n  uint4 qw[2][4];\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk) {\n    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);\n    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);\n  }\n  const uint2 sv0 = *reinterpret_cast<const uint2*>(sclb);\n  const uint2 sv1 = *reinterpret_cast<const uint2*>(sclb + 256);\n  const int l = threadIdx.x & 31, l7 = l & 7, grp = l >> 3;\n  const u32 xl = xaddr + l7 * 128, o0 = (u32)((grp ^ l7) << 4), o1 = (u32)(((grp + 4) ^ l7) << 4);\n  u32 bx[2][NTL][8];\n#pragma unroll\n  for (int nt = 0; nt < NTL; ++nt) {\n    ldsm_x4(xl + nt * 1024 + o0, bx[0][nt][0], bx[0][nt][1], bx[0][nt][2], bx[0][nt][3]);\n    ldsm_x4(xl + nt * 1024 + o1, bx[0][nt][4], bx[0][nt][5], bx[0][nt][6], bx[0][nt][7]);\n  }\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk) {\n    if (kk < 3) {\n#pragma unroll\n      for (int nt = 0; nt < NTL; ++nt) {\n        const u32 a = xl + (kk + 1) * T * 128 + nt * 1024;\n        u32 (&b)[8] = bx[(kk + 1) & 1][nt];\n        ldsm_x4(a + o0, b[0], b[1], b[2], b[3]);\n        ldsm_x4(a + o1, b[4], b[5], b[6], b[7]);\n      }\n    }\n    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];\n    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;\n    constexpr bool SIM = NTL == 1;\n    const u32 sp0 = (kk & 1) ? mopt_scale_two<2>(sw0) : mopt_scale_two<0>(sw0);\n    const u32 sp1 = (kk & 1) ? mopt_scale_two<2>(sw1) : mopt_scale_two<0>(sw1);\n    u32 A[2][4][4];\n    mopt_dequant_pair(q0.x, sp0, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);\n    mopt_dequant_pair(q0.y, sp0, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);\n    mopt_dequant_pair(q0.z, sp0, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);\n    mopt_dequant_pair(q0.w, sp0, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);\n    mopt_dequant_pair(q1.x, sp1, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);\n    mopt_dequant_pair(q1.y, sp1, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);\n    mopt_dequant_pair(q1.z, sp1, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);\n    mopt_dequant_pair(q1.w, sp1, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);\n#pragma unroll\n    for (int nt = 0; nt < NTL; ++nt) {\n      const u32 (&B)[8] = bx[kk & 1][nt];\n#pragma unroll\n      for (int jj = 0; jj < 4; ++jj)\n#pragma unroll\n        for (int r = 0; r < 2; ++r)\n          mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);\n    }\n  }\n}\n\nDEVI void decode_item(int item, int ntiles, int B1, int B2, int& phase, int& tile, int& idx) {\n  const int n1 = ntiles * B1;\n  if (item < n1) { phase = 1; tile = item / B1; idx = item - tile * B1; }\n  else { phase = 2; tile = (item - n1) / B2; idx = item - n1 - tile * B2; }\n}\nDEVI void decode_item2(int item, int ntiles, int tsplit, int NRB1, int NRB2, int KS2, int KSX,\n                       int& phase, int& tile, int& rb, int& ks, int& kss) {\n  const int n1 = ntiles * NRB1;\n  if (item < n1) { phase = 1; tile = item / NRB1; rb = item - tile * NRB1; ks = 0; kss = 1; return; }\n  phase = 2;\n  int j = item - n1;\n  const int na = tsplit * NRB2 * KS2;\n  if (j < na) { kss = KS2; tile = j / (NRB2 * KS2); j -= tile * NRB2 * KS2; }\n  else { kss = KSX; j -= na; const int t2 = j / (NRB2 * KSX); j -= t2 * NRB2 * KSX; tile = tsplit + t2; }\n  rb = j / kss; ks = j - rb * kss;\n}\n\nstruct Params {\n  const u16* x; const int* ids; const float* topk_w; int M; int local_start;\n  const u32* w13; const unsigned char* s13; const float* gs13;\n  const u32* w2; const unsigned char* s2; const float* gs2; const float* nw1;\n  u16* inter; float* ypart; u16* out; int* ctr; int pmax;\n  u16* xs;  // NT >= 2: the gate/up activations gathered per tile, stage-major like the intermediate\n  float* ssq;  // [pmax][64]: per pair and 64-row slot, the sum of squares of y * (1 + w), full-k items\n  const unsigned char* tmap;\n  u16* yh;  // BF16 down output, unchanged arithmetic boundary\n  unsigned char* routes; int route_sms;\n  const u16* prenorm;  // non-null: x is the raw pooler output; gathers apply rmsnorm(row) * prenorm\n  int* cur; u16* bkt; int* spos;\n  int* tslot; int* nslot; int kmax; int pg;\n  const unsigned char* xmap;  // pg: tensor maps of the slots\' rows, boxes of 32 / 64 / 128 rows x 64 k\n};\nDEVI void pdl_wait() {\n#ifdef MOE_PDL\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n#endif\n}\nDEVI void pdl_launch() {\n#ifdef MOE_PDL\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n}\ntemplate <int RW, int NT, int KS2>\nDEVI void bucket_tables(const Params& P, int lane, int* scal, int* ftile, int* off, int* rt) {\n  constexpr int KW=8/RW, RB=32*RW, T=8*NT;\n  constexpr int NRB1=8192/RB, NRB2=4096/RB;\n  constexpr int KSX=KW==1 ? (NT >= 8 ? MOE_KSX8 : 4) : KS2;\n  const int c = __ldcg(P.cur + lane);\n  int rank = lane;\n#ifndef MOE_NOSORT\n  if constexpr (NT > 1) {\n    rank = 0;\n    for (int j = 0; j < 32; ++j) {\n      const int cj = __shfl_sync(0xffffffffu, c, j);\n      rank += (cj > c) || (cj == c && j < lane);\n    }\n  }\n#endif\n  int* rex = rt; int* rcnt = rt + 33; int* rft = rt + 66; int* roff = rt + 99;\n  rex[rank] = lane; rcnt[rank] = c;\n  __syncwarp();\n  const int cq = rcnt[lane], ntq = (cq + T - 1) / T;\n  int sc = cq, st = ntq;\n#pragma unroll\n  for (int d = 1; d < 32; d <<= 1) {\n    const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);\n    if (lane >= d) { sc += a; st += b; }\n  }\n  rft[lane] = st - ntq; roff[lane] = sc - cq;\n  if (lane == 31) { rex[32] = 32; rcnt[32] = 0; rft[32] = st; roff[32] = sc; }\n  __syncwarp();\n  ftile[lane] = rft[rank]; off[lane] = roff[rank];\n  const int tot_t = rft[32], tot_p = roff[32];\n  if (lane == 0) {\n#ifndef MOE_SPLW\n#define MOE_SPLW 1.0f\n#endif\n    const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf(MOE_SPLW * P.route_sms / (NRB2 * KS2))) : 0;\n    const int tsplit = tot_t - nspl;\n    int psplit = tot_p;\n    if (nspl > 0) {  // first pair of tile tsplit\n      int r = 0;\n      while (r < 31 && rft[r + 1] <= tsplit) ++r;\n      psplit = roff[r] + (tsplit - rft[r]) * T;\n    }\n    scal[0] = tot_t;\n    scal[1] = NRB1 * tot_t;\n    scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;\n    scal[3] = tot_p;\n    scal[4] = tsplit;\n    scal[5] = psplit;  // first pair with KSX partials\n  }\n  __syncwarp();\n}\nDEVI int rank_of(const int* v, int x) {\n  int lo = 0, hi = 32;\n#pragma unroll\n  for (int i = 0; i < 5; ++i) { const int mid = (lo + hi) >> 1; if (v[mid] <= x) lo = mid; else hi = mid; }\n  return lo;\n}\ntemplate <int T>\nDEVI int4 tile_of(const int* rt, int t, int M) {\n  const int r = rank_of(rt + 66, t), k = t - rt[66 + r], e = rt[r];\n  return make_int4(e, rt[99 + r] + k * T, min(T, rt[33 + r] - k * T), e * M + k * T);\n}\ntemplate <int T>\nDEVI void pair_of(const int* rt, const u16* bkt, int p, int M, int& tile, int& ri, int& n, int& tok) {\n  const int r = rank_of(rt + 99, p), i = p - rt[99 + r], k = i / T;\n  tile = rt[66 + r] + k; ri = i - k * T; n = min(T, rt[33 + r] - k * T);\n  tok = bkt[rt[r] * M + i];\n}\nDEVI void st_bf4(u16* p, float4 v) {\n  const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);\n  *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);\n}\nDEVI float4 ld_bf4(const u16* p) {\n  const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));\n  return make_float4(u2f(u.x << 16), u2f(u.x & 0xFFFF0000u), u2f(u.y << 16), u2f(u.y & 0xFFFF0000u));\n}\nDEVI float4 bf_round4(float4 v) {  // v as stored in BF16\n  return make_float4(u2f((u32)f2bf(v.x) << 16), u2f((u32)f2bf(v.y) << 16), u2f((u32)f2bf(v.z) << 16), u2f((u32)f2bf(v.w) << 16));\n}\n\n#ifndef MOE_PREG\n#define MOE_PREG 40\n#endif\n#ifndef MOE_CREG\n#define MOE_CREG 232\n#endif\n#define MOE_STR2(x) #x\n#define MOE_STR(x) MOE_STR2(x)\n#ifndef MOE_WGMIN\n#define MOE_WGMIN 4  // (v29: 4-group tiles on wgmma: their mma.sync was HMMA-throughput bound)\n#endif\n#ifdef MOE_NO_COMPUTE\n#define MOE_NOC true\n#else\n#define MOE_NOC false\n#endif\n\ntemplate <int RW, int NT, int KS2, int MW>\n__device__ __forceinline__ void global_route_body(const Params& P) {\n  constexpr int KW=8/RW, RB=32*RW, T=8*NT;\n  constexpr int NRB1=8192/RB, NRB2=4096/RB;\n  constexpr int KSX=KW==1 ? (NT >= 8 ? MOE_KSX8 : 4) : KS2;\n  constexpr int MAXP=MW*32*8, MAXT=32+MAXP/T;\n  constexpr bool EARLY=false;\n  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, M=P.M;\n  int* scal=reinterpret_cast<int*>(P.routes);\n  int* ftile=scal+16;\n  int* off=scal+48;\n  u32* bm=reinterpret_cast<u32*>(P.routes+512);\n  int* wpre=reinterpret_cast<int*>(bm+32*MW);\n  int4* tiles=reinterpret_cast<int4*>(wpre+32*MW);\n  u16* pair_tok=reinterpret_cast<u16*>(tiles+MAXT);\n  signed char* lid=reinterpret_cast<signed char*>(pair_tok+MAXP);\n  if (tid<16) scal[tid]=0;\n  for (int t0 = warp * 32; t0 < MW * 32; t0 += (EARLY ? 8 : 12) * 32) {\n    const int t = t0 + lane;\n    u32 em = 0;\n    if (t < M) {\n      const int4 v0 = reinterpret_cast<const int4*>(P.ids)[t * 2], v1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1];\n      const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};\n#pragma unroll\n      for (int j = 0; j < 8; ++j) {\n        const int e = ev[j] - P.local_start;\n        const bool loc = (unsigned)e < 32u;\n        lid[t * 8 + j] = loc ? (signed char)e : (signed char)-1;\n        em |= loc ? 1u << e : 0u;\n      }\n    }\n    u32 mine = 0;\n#pragma unroll\n    for (int e = 0; e < 32; ++e) {\n      const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);\n      if (lane == e) mine = b;\n    }\n    bm[lane * MW + (t0 >> 5)] = mine;\n  }\n  if constexpr (EARLY) consumer_sync(); else __syncthreads();\n  if (tid == 0) MOE_TR(0, 10, 0);\n#ifdef MOE_TIMING\n  if (tid == 0) reinterpret_cast<u32*>(P.ctr)[14420 + blockIdx.x * 4 + 2] = gtimer();\n#endif\n  if (warp == 0) {\n    int c = 0;\n    for (int w = 0; w < MW; ++w) {\n      wpre[lane * MW + w] = c;\n      c += __popc(bm[lane * MW + w]);\n    }\n    const int nt = (c + T - 1) / T;\n    int rank = lane;\n#ifndef MOE_NOSORT\n    if constexpr (NT > 1) {\n      rank = 0;\n      for (int j = 0; j < 32; ++j) {\n        const int cj = __shfl_sync(0xffffffffu, c, j);\n        rank += (cj > c) || (cj == c && j < lane);\n      }\n#ifdef MOE_INTERLEAVE\n      {\n        const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));\n        if (c > 0) rank = rank < (nz + 1) / 2 ? 2 * rank : 2 * (nz - 1 - rank) + 1;\n      }\n#endif\n    }\n#endif\n    int2* rk = reinterpret_cast<int2*>(tiles);  // tiles[] (>= 32 entries) is written only after this\n    rk[rank] = make_int2(c, nt);\n    __syncwarp();\n    const int2 mine = rk[lane];  // lane = rank here\n    int sc = mine.x, st = mine.y;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);\n      if (lane >= d) { sc += a; st += b; }\n    }\n    __syncwarp();\n    rk[lane] = make_int2(sc - mine.x, st - mine.y);\n    __syncwarp();\n    const int2 ex = rk[rank];\n    const int o = ex.x, to = ex.y;\n    __syncwarp();\n    ftile[lane] = to;\n    off[lane] = o;\n#ifdef MOE_BAL\n    { const int tsz = nt ? (((c + nt - 1) / nt + 7) & ~7) : T;\n      for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * tsz, min(tsz, c - k * tsz), 0); }\n#else\n    for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), 0);\n#endif\n    int tot_t = nt, tot_p = c;\n    for (int s = 16; s > 0; s >>= 1) {\n      tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);\n      tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);\n    }\n    __syncwarp();\n    if (lane == 0) {\n#ifndef MOE_SPLW\n#define MOE_SPLW 1.0f\n#endif\n      const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf(MOE_SPLW * P.route_sms / (NRB2 * KS2))) : 0;\n      const int tsplit = tot_t - nspl;\n      scal[0] = tot_t;\n      scal[1] = NRB1 * tot_t;\n      scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;\n      scal[3] = tot_p;\n      scal[4] = tsplit;\n      scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;  // first pair with KSX partials\n    }\n  }\n  if constexpr (EARLY) consumer_sync(); else __syncthreads();\n    for (int i = tid; i < M * 8; i += blockDim.x) {\n      const int e = lid[i];\n      if (e >= 0) {\n        const int t = i >> 3;\n        const u32 word = bm[e * MW + (t >> 5)];\n        const int p = off[e] + wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));\n        pair_tok[p] = (u16)t;\n      }\n    }\n\n}\n\n\ntemplate <int NT, int MW>\n__device__ __forceinline__ void parallel_route_count(const Params& P) {\n  constexpr int MAXP=MW*32*8, MAXT=32+MAXP/(8*NT);\n  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, expert=blockIdx.x;\n  u32* bm=reinterpret_cast<u32*>(P.routes+512);\n  int* prefix=reinterpret_cast<int*>(bm+32*MW);\n  int4* tiles=reinterpret_cast<int4*>(prefix+32*MW);\n  u16* pairs=reinterpret_cast<u16*>(tiles+MAXT);\n  signed char* lid=reinterpret_cast<signed char*>(pairs+MAXP);\n  for (int i=blockIdx.x*256+tid;i<P.M*8;i+=32*256) {\n    int e=P.ids[i]-P.local_start;\n    lid[i]=(unsigned)e<32u ? (signed char)e : (signed char)-1;\n  }\n  for (int word=warp;word<MW;word+=8) {\n    const int token=word*32+lane;\n    bool hit=false;\n    if (token<P.M) {\n      const int4 a=reinterpret_cast<const int4*>(P.ids)[token*2];\n      const int4 b=reinterpret_cast<const int4*>(P.ids)[token*2+1];\n      const int e=expert+P.local_start;\n      hit=a.x==e||a.y==e||a.z==e||a.w==e||b.x==e||b.y==e||b.z==e||b.w==e;\n    }\n    u32 bits=__ballot_sync(0xffffffffu,hit);\n    if (lane==0) bm[expert*MW+word]=bits;\n  }\n  __shared__ int warp_sum[8], carry;\n  if (tid==0) carry=0;\n  __syncthreads();\n  for (int first=0;first<MW;first+=256) {\n    const int previous=carry, word=first+tid;\n    const int count=word<MW ? __popc(bm[expert*MW+word]) : 0;\n    int scan=count;\n#pragma unroll\n    for (int delta=1;delta<32;delta<<=1) {\n      int add=__shfl_up_sync(0xffffffffu,scan,delta);\n      if (lane>=delta) scan+=add;\n    }\n    if (lane==31) warp_sum[warp]=scan;\n    __syncthreads();\n    if (warp==0) {\n      const int count_w=lane<8 ? warp_sum[lane] : 0;\n      int total=count_w;\n#pragma unroll\n      for (int delta=1;delta<8;delta<<=1) {\n        int add=__shfl_up_sync(0xffffffffu,total,delta);\n        if (lane>=delta) total+=add;\n      }\n      if (lane<8) warp_sum[lane]=total-count_w;\n      if (lane==7) carry=previous+total;\n    }\n    __syncthreads();\n    if (word<MW) prefix[expert*MW+word]=previous+warp_sum[warp]+scan-count;\n    __syncthreads();\n  }\n  if (tid==0) reinterpret_cast<int*>(P.routes)[80+expert]=carry;\n}\n\ntemplate <int NT, int MW>\n__device__ __forceinline__ void parallel_route_pairs(const Params& P) {\n  constexpr int MAXP=MW*32*8, MAXT=32+MAXP/(8*NT);\n  const int* off=reinterpret_cast<const int*>(P.routes)+48;\n  const u32* bm=reinterpret_cast<const u32*>(P.routes+512);\n  const int* prefix=reinterpret_cast<const int*>(bm+32*MW);\n  const int4* tiles=reinterpret_cast<const int4*>(prefix+32*MW);\n  u16* pairs=reinterpret_cast<u16*>(const_cast<int4*>(tiles)+MAXT);\n  const signed char* lid=reinterpret_cast<const signed char*>(pairs+MAXP);\n  for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<P.M*8;i+=gridDim.x*blockDim.x) {\n    int e=lid[i];\n    if (e>=0) {\n      int t=i>>3;\n      u32 word=bm[e*MW+(t>>5)];\n      int p=off[e]+prefix[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));\n      pairs[p]=(u16)t;\n    }\n  }\n}\n\ntemplate <int RW, int NT, int KS2, int MW>\n__device__ __forceinline__ void parallel_route_finalize(const Params& P) {\n  constexpr int KW=8/RW, RB=32*RW, T=8*NT;\n  constexpr int NRB1=8192/RB, NRB2=4096/RB;\n  constexpr int KSX=KW==1 ? (NT >= 8 ? MOE_KSX8 : 4) : KS2;\n  constexpr int MAXP=MW*32*8, MAXT=32+MAXP/T;\n  constexpr bool EARLY=false;\n  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, M=P.M;\n  int* scal=reinterpret_cast<int*>(P.routes);\n  int* ftile=scal+16;\n  int* off=scal+48;\n  u32* bm=reinterpret_cast<u32*>(P.routes+512);\n  int* wpre=reinterpret_cast<int*>(bm+32*MW);\n  int4* tiles=reinterpret_cast<int4*>(wpre+32*MW);\n  u16* pair_tok=reinterpret_cast<u16*>(tiles+MAXT);\n  signed char* lid=reinterpret_cast<signed char*>(pair_tok+MAXP);\n  if (tid<16) scal[tid]=0;\n  if (warp == 0) {\n    const int c = reinterpret_cast<const int*>(P.routes)[80+lane];\n    const int nt = (c + T - 1) / T;\n    int rank = lane;\n#ifndef MOE_NOSORT\n    if constexpr (NT > 1) {\n      rank = 0;\n      for (int j = 0; j < 32; ++j) {\n        const int cj = __shfl_sync(0xffffffffu, c, j);\n        rank += (cj > c) || (cj == c && j < lane);\n      }\n#ifdef MOE_INTERLEAVE\n      {\n        const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));\n        if (c > 0) rank = rank < (nz + 1) / 2 ? 2 * rank : 2 * (nz - 1 - rank) + 1;\n      }\n#endif\n    }\n#endif\n    int2* rk = reinterpret_cast<int2*>(tiles);  // tiles[] (>= 32 entries) is written only after this\n    rk[rank] = make_int2(c, nt);\n    __syncwarp();\n    const int2 mine = rk[lane];  // lane = rank here\n    int sc = mine.x, st = mine.y;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);\n      if (lane >= d) { sc += a; st += b; }\n    }\n    __syncwarp();\n    rk[lane] = make_int2(sc - mine.x, st - mine.y);\n    __syncwarp();\n    const int2 ex = rk[rank];\n    const int o = ex.x, to = ex.y;\n    __syncwarp();\n    ftile[lane] = to;\n    off[lane] = o;\n#ifdef MOE_BAL\n    { const int tsz = nt ? (((c + nt - 1) / nt + 7) & ~7) : T;\n      for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * tsz, min(tsz, c - k * tsz), 0); }\n#else\n    for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), 0);\n#endif\n    int tot_t = nt, tot_p = c;\n    for (int s = 16; s > 0; s >>= 1) {\n      tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);\n      tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);\n    }\n    __syncwarp();\n    if (lane == 0) {\n#ifndef MOE_SPLW\n#define MOE_SPLW 1.0f\n#endif\n      const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf(MOE_SPLW * P.route_sms / (NRB2 * KS2))) : 0;\n      const int tsplit = tot_t - nspl;\n      scal[0] = tot_t;\n      scal[1] = NRB1 * tot_t;\n      scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;\n      scal[3] = tot_p;\n      scal[4] = tsplit;\n      scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;  // first pair with KSX partials\n    }\n  }\n}\n\n\nstruct FinParams {\n  const int* ids; const float* tw; const float* nw; const unsigned char* routes;\n  const u16* yh; const float* ypart; u16* out;\n  int M, mw, pmax, ks2, ksx, local_start;\n  const int* spos;\n};\nDEVI void ld_row8(const FinParams& F, int pair, int parts, int col, float (&v)[8]) {\n  if (parts == 1) {\n    const uint4 u = __ldg(reinterpret_cast<const uint4*>(F.yh + (size_t)pair * 4096 + col));\n    const u32 w[4] = {u.x, u.y, u.z, u.w};\n#pragma unroll\n    for (int i = 0; i < 4; ++i) { v[2 * i] = u2f(w[i] << 16); v[2 * i + 1] = u2f(w[i] & 0xFFFF0000u); }\n  } else {\n#pragma unroll\n    for (int i = 0; i < 8; ++i) v[i] = 0.f;\n    for (int part = 0; part < parts; ++part) {\n      const float* src = F.ypart + ((size_t)part * F.pmax + pair) * 4096 + col;\n      const float4 a = __ldg(reinterpret_cast<const float4*>(src)), b = __ldg(reinterpret_cast<const float4*>(src + 4));\n      v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w; v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;\n    }\n  }\n}\nextern "C" __global__ void __launch_bounds__(128) moe_finish(FinParams F) {\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  __shared__ float red[4][8];\n#ifdef MOE_PDL\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n#endif\n  const int* scal = reinterpret_cast<const int*>(F.routes);\n  const int psplit = scal[5];\n  const int* off = scal + 48;\n  const int4 i0 = reinterpret_cast<const int4*>(F.ids)[t * 2], i1 = reinterpret_cast<const int4*>(F.ids)[t * 2 + 1];\n  const int ev[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};\n  int pr[8], pt[8];\n  float ss[8];\n#pragma unroll\n  for (int slot = 0; slot < 8; ++slot) {\n    const int e = ev[slot] - F.local_start;\n    pr[slot] = -1; pt[slot] = 1; ss[slot] = 0.f;\n    if ((unsigned)e < 32u) {\n      pr[slot] = off[e] + F.spos[t * 8 + slot];\n      pt[slot] = pr[slot] >= psplit ? F.ksx : F.ks2;\n    }\n  }\n  float nn[4][8];\n#pragma unroll\n  for (int c = 0; c < 4; ++c) {\n    const int col = c * 1024 + tid * 8;\n    const float4 n0 = __ldg(reinterpret_cast<const float4*>(F.nw + col)), n1 = __ldg(reinterpret_cast<const float4*>(F.nw + col + 4));\n    nn[c][0] = n0.x; nn[c][1] = n0.y; nn[c][2] = n0.z; nn[c][3] = n0.w; nn[c][4] = n1.x; nn[c][5] = n1.y; nn[c][6] = n1.z; nn[c][7] = n1.w;\n  }\n#pragma unroll\n  for (int slot = 0; slot < 8; ++slot) {\n    if (pr[slot] >= 0) {\n#pragma unroll\n      for (int c = 0; c < 4; ++c) {\n        float v[8];\n        ld_row8(F, pr[slot], pt[slot], c * 1024 + tid * 8, v);\n#pragma unroll\n        for (int i = 0; i < 8; ++i) { const float q = v[i] * nn[c][i]; ss[slot] += q * q; }\n      }\n    }\n  }\n#pragma unroll\n  for (int slot = 0; slot < 8; ++slot) {\n#pragma unroll\n    for (int o = 16; o; o >>= 1) ss[slot] += __shfl_xor_sync(0xffffffffu, ss[slot], o);\n  }\n  if (lane < 8) {\n    float v = ss[0];\n#pragma unroll\n    for (int slot = 1; slot < 8; ++slot) v = lane == slot ? ss[slot] : v;\n    red[warp][lane] = v;\n  }\n  __syncthreads();\n  float sc[8];\n#pragma unroll\n  for (int slot = 0; slot < 8; ++slot)\n    sc[slot] = pr[slot] >= 0 ? rsqrtf((red[0][slot] + red[1][slot] + red[2][slot] + red[3][slot]) * (1.f / 4096.f) + 1e-8f) * F.tw[t * 8 + slot] : 0.f;\n#pragma unroll\n  for (int c = 0; c < 4; ++c) {\n    const int col = c * 1024 + tid * 8;\n    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int slot = 0; slot < 8; ++slot) {\n      if (pr[slot] >= 0) {\n        float v[8];\n        ld_row8(F, pr[slot], pt[slot], col, v);\n#pragma unroll\n        for (int i = 0; i < 8; ++i) acc[i] += (v[i] * nn[c][i]) * sc[slot];\n      }\n    }\n    uint4 o;\n    o.x = (u32)f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16);\n    o.y = (u32)f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16);\n    o.z = (u32)f2bf(acc[4]) | ((u32)f2bf(acc[5]) << 16);\n    o.w = (u32)f2bf(acc[6]) | ((u32)f2bf(acc[7]) << 16);\n    *reinterpret_cast<uint4*>(F.out + (size_t)t * 4096 + col) = o;\n  }\n}\n\ntemplate <int GR, typename SYNC>\nDEVI void gather_prenorm4(const Params& P, uint4 (&val)[GR][2], const bool (&wg)[GR], const int (&ri)[GR],\n                          const bool (&live)[GR], float* red, SYNC sync) {\n  const int tid = threadIdx.x & 255, lane = tid & 31, warp = tid >> 5;\n  float ss[GR];\n#pragma unroll\n  for (int r = 0; r < GR; ++r) {\n    ss[r] = 0.f;\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const u32 w4[4] = {val[r][h].x, val[r][h].y, val[r][h].z, val[r][h].w};\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        const float a = u2f(w4[i] << 16), b = u2f(w4[i] & 0xFFFF0000u);\n        ss[r] += a * a + b * b;\n      }\n    }\n#pragma unroll\n    for (int o = 16; o; o >>= 1) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], o);\n  }\n  sync();  // the previous group\'s readers of red are done\n  if (lane == 0) {\n#pragma unroll\n    for (int r = 0; r < GR; ++r) red[warp * GR + r] = ss[r];\n  }\n  sync();\n#pragma unroll\n  for (int r = 0; r < GR; ++r) {\n    if (!live[r]) continue;\n    float t = 0.f;\n#pragma unroll\n    for (int wv = 0; wv < 8; ++wv) t += red[wv * GR + r];\n    const float rstd = rsqrtf(t * (1.f / 4096.f) + 1e-5f);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int ch = tid + 256 * h;\n      u32 w4[4];\n      if (wg[r]) {\n        const int c64 = ch >> 3, lc = (ch & 7) ^ (ri[r] & 7);\n#pragma unroll\n        for (int e = 0; e < 4; ++e) w4[e] = __ldg(reinterpret_cast<const unsigned int*>(P.prenorm + c64 * 64 + 16 * e + 2 * lc));\n      } else {\n        const uint4 q = __ldg(reinterpret_cast<const uint4*>(P.prenorm) + ch);\n        w4[0] = q.x; w4[1] = q.y; w4[2] = q.z; w4[3] = q.w;\n      }\n      u32 x4[4] = {val[r][h].x, val[r][h].y, val[r][h].z, val[r][h].w};\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        const float lo = (u2f(x4[i] << 16) * rstd) * u2f(w4[i] << 16);\n        const float hi = (u2f(x4[i] & 0xFFFF0000u) * rstd) * u2f(w4[i] & 0xFFFF0000u);\n        x4[i] = (u32)f2bf(lo) | ((u32)f2bf(hi) << 16);\n      }\n      val[r][h] = make_uint4(x4[0], x4[1], x4[2], x4[3]);\n    }\n  }\n}\n\ntemplate <int RW, int NT, int MW>\n__device__ __forceinline__ void external_gather(const Params& P) {\n  constexpr int KW=8/RW, KST=256*KW, T=8*NT, XP=KST*2+16;\n  constexpr int WGMIN=(KW==1&&NT>=8) ? MOE_WGMIN : 99;\n  constexpr bool HASWG=WGMIN<99;\n#ifndef MOE_NO_LMX\n  constexpr bool LMX = HASWG;\n#else\n  constexpr bool LMX = false;\n#endif\n  constexpr int MAXP=MW*32*8, MAXT=32+MAXP/T;\n  const int tid=threadIdx.x;\n  __shared__ int scal[16], ftile[32], off[32], rt[4 * 33];\n  if (tid < 32) bucket_tables<RW, NT, 1>(P, tid, scal, ftile, off, rt);\n  __syncthreads();\n      const int np_all = scal[3];\n      const int pb = (int)((long long)np_all * blockIdx.x / gridDim.x);\n      const int pe = (int)((long long)np_all * (blockIdx.x + 1) / gridDim.x);\n      for (int pg = pb; pg < pe; pg += 4) {\n        uint4 val[4][2];\n        int tl[4], ri[4];\n        bool wg[4];\n#pragma unroll\n        for (int r = 0; r < 4; ++r) {\n          const int p = pg + r;\n          tl[r] = 0; ri[r] = 0; wg[r] = false;\n          if (p < pe) {\n            int nn, tok;\n            pair_of<T>(rt, P.bkt, p, P.M, tl[r], ri[r], nn, tok);\n            wg[r] = HASWG && (LMX || (nn + 7) / 8 >= WGMIN);\n            const u16* srow = P.x + (size_t)tok * 4096;\n#pragma unroll\n            for (int h = 0; h < 2; ++h) {\n              const int ch = tid + 256 * h;\n              if (wg[r]) {\n                const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri[r] & 7);\n                u32 v[4];\n#pragma unroll\n                for (int e2 = 0; e2 < 4; ++e2) {\n                  const int qp = lc * 8 + e2 * 2;\n                  const int jj = qp >> 4, pp = qp & 15;\n                  const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);\n                  v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + k));\n                }\n                val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);\n              } else {\n                val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);\n              }\n            }\n          }\n        }\n        if (P.prenorm) {\n          __shared__ float gred[32];\n          const bool live[4] = {pg < pe, pg + 1 < pe, pg + 2 < pe, pg + 3 < pe};\n          gather_prenorm4<4>(P, val, wg, ri, live, gred, [] { __syncthreads(); });\n        }\n#pragma unroll\n        for (int r = 0; r < 4; ++r) {\n          if (pg + r < pe) {\n#pragma unroll\n            for (int h = 0; h < 2; ++h) {\n              const int ch = tid + 256 * h;\n              if (wg[r]) {\n                const int c64 = ch >> 3, pc = ch & 7;\n                u16* dtile = P.xs + (size_t)tl[r] * (16 / KW) * T * XP / 2;\n                *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = val[r][h];\n              } else {\n                unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * (16 / KW) * T + ri[r]) * XP;\n                const int st = ch / (KST / 8), w = ch - st * (KST / 8);\n                *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = val[r][h];\n              }\n            }\n          }\n        }\n      }\n}\n\ntemplate <int RW, int NT, int KS2, int NS, int MW>\n__device__ __forceinline__ void moe_body(const Params& P) {\n  constexpr int KW = 8 / RW;\n  constexpr int RB = 32 * RW;\n  constexpr int RGS = RB / 16;\n  constexpr int KST = 256 * KW;\n  constexpr int T = 8 * NT;\n  constexpr int XP = KST * 2 + 16;\n  constexpr int WB = RGS * 2048 * KW;\n  constexpr int SB = RGS * 256 * KW;\n  constexpr int WGMIN = (KW == 1 && NT >= 8) ? MOE_WGMIN : 99;\n  constexpr bool HASWG = WGMIN < 99;\n#ifndef MOE_NO_LMX\n  constexpr bool LMX = HASWG;\n#else\n  constexpr bool LMX = false;\n#endif\n  static_assert(!HASWG || (WGMIN >= 3 && WGMIN <= 5), "token groups 5..8 need wgmma");\n  constexpr int XB = HASWG ? (T * XP > T * 512 ? T * XP : T * 512) : T * XP;\n  constexpr int EPI_T = T > 64 ? 64 : T;\n  constexpr int EPI_BYTES = KW * EPI_T * (RB + 4) * 4;\n  constexpr int STAGE_RAW0 = WB + SB + XB > EPI_BYTES ? WB + SB + XB : EPI_BYTES;\n#ifndef MOE_NO_SDK\n  constexpr bool SDKC = HASWG && KW == 1;\n#else\n  constexpr bool SDKC = false;\n#endif\n  constexpr int SDK_BYTES = 2 * (WB + SB) + 8 * 32 * 128;\n  constexpr int STAGE_RAW = SDKC && SDK_BYTES > STAGE_RAW0 ? SDK_BYTES : STAGE_RAW0;\n  constexpr int STAGE = HASWG ? (STAGE_RAW + 1023) / 1024 * 1024 : (STAGE_RAW + 127) / 128 * 128;\n  constexpr int RED = (KW - 1) * RW * 1024 * NT;\n  constexpr int NRB1 = 8192 / RB, NRB2 = 4096 / RB;\n  constexpr int ST1 = 16 / KW;\n  constexpr int ST2 = 16 / (KW * KS2);\n  constexpr int MAXP = MW * 32 * 8;\n  constexpr int MAXT = 32 + MAXP / T;\n  constexpr int WP = RGS * 2048 / 4096 > 0 ? RGS * 2048 / 4096 : 1;  // 4 KB weight pieces per k chunk\n  constexpr int WPB = RGS * 2048 / WP;\n  static_assert(ST2 >= 1, "k split");\n  constexpr int KSX = KW == 1 ? (NT >= 8 ? MOE_KSX8 : 4) : KS2;\n  constexpr int KSM = KSX > KS2 ? KSX : KS2;  // partial buffers\n  constexpr bool TILEDONE = KW <= 2;\n#ifndef MOE_NO_SSQ\n  constexpr bool SSQ = NT == 1;\n#else\n  constexpr bool SSQ = false;\n#endif\n\n  constexpr int NSIG = 4;\n  extern __shared__ __align__(128) unsigned char smem[];\n  static_assert(NS <= 5, "the header holds at most 5 ring stages");\n  u64* epi = reinterpret_cast<u64*>(smem);                      // [NSIG] item outputs stored\n  u64* sfree = reinterpret_cast<u64*>(smem + 32);               // [NSIG] signal slot free\n  int2* sinfo = reinterpret_cast<int2*>(smem + 64);             // [NSIG] (phase, tile)\n  u64* rdy = reinterpret_cast<u64*>(smem + 96);                 // pair list (and gather) done\n  u64* rtd = reinterpret_cast<u64*>(smem + 104);                // routing tables (tiles, scal) done\n  int* scal = reinterpret_cast<int*>(smem + 128);               // [16] ntiles, n1, total, P\n  int* ftile = reinterpret_cast<int*>(smem + 192);              // [32] first tile of each expert\n  int* off = reinterpret_cast<int*>(smem + 320);                // [32]\n  float* gsm = reinterpret_cast<float*>(smem + 448);            // [64] gate/up then down global scales x 2^8\n  u64* bars = reinterpret_cast<u64*>(smem + 704);               // full[NS], empty[NS]\n  StageInfo* info = reinterpret_cast<StageInfo*>(smem + 704 + 16 * NS);  // [NS]\n  u32* bm = reinterpret_cast<u32*>(P.routes + 512);                // [32][MW] token bitmaps per expert\n  int* wpre = reinterpret_cast<int*>(bm + 32 * MW);             // [32][MW] exclusive popcount prefix\n  int4* tiles = reinterpret_cast<int4*>(wpre + 32 * MW);        // [MAXT] (expert, first pair, tokens, -)\n  u16* pair_tok = reinterpret_cast<u16*>(tiles + MAXT);         // [MAXP]\n  signed char* lid = reinterpret_cast<signed char*>(pair_tok + MAXP);  // [MAXP] local expert of (t, slot)\n  constexpr int ROUTE_BYTES = (32 * MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128;\n  unsigned char* stages = smem + 1024;\n  int* rt = reinterpret_cast<int*>(smem + 1024 + NS * STAGE);  // [4][33] routing tables by rank\n\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int M = P.M;\n  if (tid == 0) MOE_TR(0, 0, 0);\n#ifdef MOE_TIMING\n  u32* tdbg = reinterpret_cast<u32*>(P.ctr) + 12288 + blockIdx.x * 16;\n  if (tid == 0) { tdbg[0] = gtimer(); for (int k = 0; k < 8; ++k) tdbg[4 + k] = 0; tdbg[11] = ctimer(); }\n#endif\n\n#ifdef MOE_NO_ROUTE\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(smem_addr(&bars[s]), 1); mbar_init(smem_addr(&bars[NS + s]), 8); }\n    scal[0] = 0; scal[1] = 0; scal[2] = 0; scal[3] = 0; scal[4] = 0; scal[5] = 0;\n  }\n  __syncthreads();\n  if (M > 0) goto route_done;\n#endif\n  if (tid < 64) gsm[tid] = tid < 32 ? P.gs13[tid] * 256.f : P.gs2[tid - 32] * 256.f;\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) {\n      mbar_init(smem_addr(&bars[s]), 1);\n      mbar_init(smem_addr(&bars[NS + s]), 8);\n    }\n    for (int s = 0; s < NSIG; ++s) {\n      mbar_init(smem_addr(&epi[s]), 8);\n      mbar_init(smem_addr(&sfree[s]), 1);\n    }\n    mbar_init(smem_addr(rdy), 1);\n    mbar_init(smem_addr(rtd), 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n  }\n  __syncthreads();\n#ifndef MOE_NO_EARLY_ALL\n  constexpr bool EARLY = NT == 1 && MW == 1;\n#else\n  constexpr bool EARLY = NT == 1 && KW == 4 && MW == 1;\n#endif\n  if (warp < 8 || !EARLY) {\n  pdl_wait();  // the router\'s bucketed routes (and the external gather)\n  if (warp == 0) {\n    bucket_tables<RW, NT, KS2>(P, lane, scal, ftile, off, rt);\n    if (blockIdx.x == 0) {  // for the finish\n      int* g = reinterpret_cast<int*>(P.routes);\n      if (lane < 16) g[lane] = scal[lane];\n      g[48 + lane] = off[lane];\n    }\n  }\n  if constexpr (EARLY) consumer_sync(); else __syncthreads();\n  if (tid == 0) mbar_arrive(smem_addr(rtd));  // the producer reads the tables after this\n  }\n  if (tid == 0) MOE_TR(0, 11, 0);\n#ifdef MOE_TIMING\n  if (tid == 0) reinterpret_cast<u32*>(P.ctr)[14420 + blockIdx.x * 4 + 0] = gtimer();\n#endif\n#ifndef MOE_GATHER_MIN\n#define MOE_GATHER_MIN 4\n#endif\n  constexpr bool GATHER = NT >= MOE_GATHER_MIN;  // gate/up activations gathered tile-major first\n  if (warp < 8) {\n    consumer_sync();\n    if (tid == 0) MOE_TR(0, 12, 0);\n#ifdef MOE_TIMING\n    if (tid == 0) reinterpret_cast<u32*>(P.ctr)[14420 + blockIdx.x * 4 + 3] = gtimer();\n#endif\n    bool rdy_done = false;  // (the two-pass gather releases rdy after its first pass)\n    if constexpr (GATHER && MW < 128) if (!P.pg) {  // (pg: the router gathered the rows)\n#ifndef MOE_IGR\n#define MOE_IGR 4\n#endif\n      constexpr int IGR = MOE_IGR;  // rows per group: all of a group\'s loads go out before its stores\n      const int np_all = scal[3];\n      const int tA = min(scal[0], ((int)gridDim.x + NRB1 - 1) / NRB1);\n      const int pA = tA < scal[0] ? tile_of<T>(rt, tA, M).y : np_all;\n      auto gather_rows = [&](int pb, int pe) {\n      for (int pg = pb; pg < pe; pg += IGR) {\n        uint4 val[IGR][2];\n        int tl[IGR], ri[IGR];\n        bool wg[IGR];\n#pragma unroll\n        for (int r = 0; r < IGR; ++r) {\n          const int p = pg + r;\n          tl[r] = 0; ri[r] = 0; wg[r] = false;\n          if (p < pe) {\n            int nn, tok;\n            pair_of<T>(rt, P.bkt, p, M, tl[r], ri[r], nn, tok);\n            wg[r] = HASWG && (LMX || (nn + 7) / 8 >= WGMIN);\n            const u16* srow = P.x + (size_t)tok * 4096;\n#pragma unroll\n            for (int h = 0; h < 2; ++h) {\n              const int ch = tid + 256 * h;\n              if (wg[r]) {\n                const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri[r] & 7);\n                u32 v[4];\n#pragma unroll\n                for (int e2 = 0; e2 < 4; ++e2) {\n                  const int qp = lc * 8 + e2 * 2;\n                  const int jj = qp >> 4, pp = qp & 15;\n                  const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);\n                  v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + k));\n                }\n                val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);\n              } else {\n                val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);\n              }\n            }\n          }\n        }\n        if (P.prenorm) {\n          bool live[IGR];\n#pragma unroll\n          for (int r = 0; r < IGR; ++r) live[r] = pg + r < pe;\n          gather_prenorm4<IGR>(P, val, wg, ri, live, reinterpret_cast<float*>(stages), [] { consumer_sync(); });\n        }\n#pragma unroll\n        for (int r = 0; r < IGR; ++r) {\n          if (pg + r < pe) {\n#pragma unroll\n            for (int h = 0; h < 2; ++h) {\n              const int ch = tid + 256 * h;\n              if (wg[r]) {\n                const int c64 = ch >> 3, pc = ch & 7;\n                u16* dtile = P.xs + (size_t)tl[r] * (16 / KW) * T * XP / 2;\n                *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = val[r][h];\n              } else {\n                unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * (16 / KW) * T + ri[r]) * XP;\n                const int st = ch / (KST / 8), w = ch - st * (KST / 8);\n                *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = val[r][h];\n              }\n            }\n          }\n        }\n      }\n      };\n      for (int pass = 0; pass < 2; ++pass) {\n        const int lo = pass ? pA : 0, hi = pass ? np_all : pA;\n        gather_rows(lo + (int)((long long)(hi - lo) * blockIdx.x / gridDim.x),\n                    lo + (int)((long long)(hi - lo) * (blockIdx.x + 1) / gridDim.x));\n        consumer_sync();\n        if (tid == 0) red_release_add(P.ctr + (pass ? 6 : 3), 1);\n        if (pass == 0 && tid == 0) mbar_arrive(smem_addr(rdy));\n      }\n      rdy_done = true;\n    }\n    if (!rdy_done && tid == 0) mbar_arrive(smem_addr(rdy));\n  }\n#ifdef MOE_NO_ROUTE\nroute_done:\n#endif\n#if defined(MOE_NO_WORK)\n  const int ntiles = scal[0], n1 = 0, total = 0, tsplit = scal[4], psplit = scal[5];\n#elif defined(MOE_ONLY_G1)\n  const int ntiles = scal[0], n1 = scal[1], total = scal[1], tsplit = scal[4], psplit = scal[5];\n#else\n  int ntiles = 0, n1 = 0, total = 0, tsplit = 0, psplit = 0;\n  if (warp < 8 || !EARLY) { ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5]; }\n#endif\n#ifdef MOE_TIMING\n  if (tid == 0) tdbg[1] = gtimer();\n#endif\n  int* head = P.ctr;\n  int* done2 = P.ctr + 1;\n  int* cnt1 = P.ctr + 8;\n  int* cnt2 = P.ctr + 65536;  // bounded away from all large-prefill gate counters\n\n  if (warp >= 8) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 " MOE_STR(MOE_PREG) ";" ::: "memory");\n#ifdef MOE_TRACE\n    u32 pst[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n    const u32 pgt = gtimer();\n    pst[0] = (u32)clock64();\n#endif\n    if (warp >= 10) return;\n  if (warp == 8) {\n    const u64 pol_w = policy_evict_first();\n    const u64 pol_x = policy_evict_last();\n    const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);\n#ifndef MOE_NO_TMAP\n    const u64 tmap0 = reinterpret_cast<u64>(P.tmap) + (lane & 1) * 128;\n    if (lane < 4) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<u64>(P.tmap) + lane * 128) : "memory");\n#endif\n#ifdef MOE_TRACE\n    pst[1] = (u32)clock64();\n#endif\n    int it = 0;\n    int item = 0;\n#ifdef MOE_TIMING\n    u32 p_empty = 0, p_dep = 0, p_claim = 0, p_poll = 0;\n    const u32 p_t0 = ctimer();\n#endif\n    bool gathered = GATHER && (MW >= 128 || P.pg), routed = false;\n    bool gathered2 = gathered;  // (two-pass in-kernel gather) the second pass\'s rows too\n    const int tA_ = MW < 128 ? min(ntiles, ((int)gridDim.x + NRB1 - 1) / NRB1) : (1 << 30);\n    auto xs_tile = [&](int tile, int4 tl) -> size_t {\n      return P.pg ? (size_t)__ldcg(P.tslot + tl.x * P.kmax + (tl.w - tl.x * M) / T) : (size_t)tile;\n    };\n    auto pg_rows = [&](int n) -> int { return n <= 32 ? 32 : n <= 64 ? 64 : 128; };\n    auto pg_load = [&](u32 dst, int sl, int n, int chunk0, u32 bar) {\n      if (lane < 4) {\n        const int rr = pg_rows(n);\n        const u64 map = reinterpret_cast<u64>(P.xmap) + (rr == 32 ? 0 : rr == 64 ? 128 : 256);\n        tma_3d(dst + lane * T * 128, map, 0, sl * 128, chunk0 + lane, bar, pol_x);\n      }\n    };\n    item = blockIdx.x;\n    int early = 0;\n#ifdef MOE_TRACE\n    u32 est[16];\n    for (int k = 0; k < 16; ++k) est[k] = 0;\n    est[12] = gtimer();\n#endif\n#ifndef MOE_NO_EARLY\n#ifdef MOE_GEARLY2\n    if constexpr (GATHER) {\n      if (item < n1) {\n        if (lane == 0) mbar_sleep(smem_addr(rdy), 0);\n        __syncwarp();\n        routed = true;\n        const int tile = item / NRB1, rb = item - tile * NRB1;\n        const int4 tl = tile_of<T>(rt, tile, M);\n        early = (SDKC && (tl.z + 7) / 8 < WGMIN) ? 0 : NS < ST1 ? NS : ST1;  // (SDK items: the loop issues all)\n        const bool wgt = HASWG && (LMX || (tl.z + 7) / 8 >= WGMIN);\n        const unsigned char* esrc = reinterpret_cast<const unsigned char*>(P.w13 + (size_t)tl.x * (8192 * 512));\n        const unsigned char* essrc = P.s13 + (size_t)tl.x * (8192 * 256);\n        for (int st = 0; st < early; ++st) {\n          const u32 full = bars0 + st * 8;\n          if (lane == 0) {\n            int4* fi = reinterpret_cast<int4*>(&info[st]);\n            fi[0] = make_int4(item, 1, tile, rb);\n            fi[1] = make_int4(0, st, st == ST1 - 1, tl.z);\n            fi[2] = make_int4(tl.y, tl.x, 0, 0);\n            mbar_arrive_tx(full, WB + SB + (P.pg ? 4 * pg_rows(tl.z) * 128 : wgt ? 4 * ((tl.z + 7) & ~7) * 128 : tl.z * XP));\n          }\n          __syncwarp();\n          if (lane < KW * 2) {\n            const int kw = lane >> 1;\n            const size_t blk = (size_t)(st * KW + kw) * 512 + rb * RGS;\n            if (lane & 1) bulk_g2s(stage0 + st * STAGE + WB + kw * RGS * 256, essrc + blk * 256, RGS * 256, full, pol_w);\n            else bulk_g2s(stage0 + st * STAGE + kw * RGS * 2048, esrc + blk * 2048, RGS * 2048, full, pol_w);\n          }\n        }\n      }\n    }\n#endif\n    if constexpr (false && EARLY && !GATHER && !HASWG) {  // (token-order rows: not with bucketed routes)\n      u32 em = 0;\n      if (lane < M) {\n        const int4 v0 = reinterpret_cast<const int4*>(P.ids)[lane * 2], v1 = reinterpret_cast<const int4*>(P.ids)[lane * 2 + 1];\n        const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};\n#pragma unroll\n        for (int j = 0; j < 8; ++j) {\n          const int e = ev[j] - P.local_start;\n          em |= (unsigned)e < 32u ? 1u << e : 0u;\n        }\n      }\n      u32 mybm = 0;\n#pragma unroll\n      for (int e = 0; e < 32; ++e) {\n        const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);\n        if (lane == e) mybm = b;\n      }\n      const int c = __popc(mybm), ntl = (c + T - 1) / T;\n      int sc = c, stt = ntl;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, stt, d);\n        if (lane >= d) { sc += a; stt += b; }\n      }\n      const int tot_t = __shfl_sync(0xffffffffu, stt, 31);\n      const int ft_e = stt - ntl, off_e = sc - c;\n      if (item < NRB1 * tot_t) {\n        const int tile = item / NRB1, rb = item - tile * NRB1;\n        const u32 own = __ballot_sync(0xffffffffu, ntl > 0 && ft_e <= tile && tile < ft_e + ntl);\n        const int e = __ffs(own) - 1;\n        const int c_e = __shfl_sync(0xffffffffu, c, e), ft = __shfl_sync(0xffffffffu, ft_e, e);\n        const int p0 = __shfl_sync(0xffffffffu, off_e, e) + (tile - ft) * T;\n        const u32 bme = __shfl_sync(0xffffffffu, mybm, e);\n        const int kt = tile - ft, n = min(T, c_e - kt * T);\n        const int r = (lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) - kt * T : -1;\n        early = NS < ST1 ? NS : ST1;\n        const unsigned char* esrc = reinterpret_cast<const unsigned char*>(P.w13 + (size_t)e * (8192 * 512));\n        const unsigned char* essrc = P.s13 + (size_t)e * (8192 * 256);\n        for (int st = 0; st < early; ++st) {\n          const u32 full = bars0 + st * 8;\n          if (lane == 0) {\n            int4* fi = reinterpret_cast<int4*>(&info[st]);\n            fi[0] = make_int4(item, 1, tile, rb);\n            fi[1] = make_int4(0, st, st == ST1 - 1, n);\n            fi[2] = make_int4(p0, e, 0, 0);\n            mbar_arrive_tx(full, WB + SB + n * KST * 2);\n          }\n          __syncwarp();\n#ifdef MOE_TRACE\n          __syncwarp();\n          if (st < 4) est[st * 3] = gtimer();\n#endif\n#ifndef MOE_NO_TMAP\n          if (lane < 2) tma_4d(stage0 + st * STAGE + (lane ? WB : 0), tmap0, 0, rb * RGS, st * KW, e, full, pol_w);\n#else\n          if (lane < KW * 2) {\n            const int kw = lane >> 1;\n            const size_t blk = (size_t)(st * KW + kw) * 512 + rb * RGS;\n            if (lane & 1) bulk_g2s(stage0 + st * STAGE + WB + kw * RGS * 256, essrc + blk * 256, RGS * 256, full, pol_w);\n            else bulk_g2s(stage0 + st * STAGE + kw * RGS * 2048, esrc + blk * 2048, RGS * 2048, full, pol_w);\n          }\n#endif\n#ifdef MOE_TRACE\n          __syncwarp();\n          if (st < 4) est[st * 3 + 1] = gtimer();\n#endif\n          if (r >= 0 && r < n)\n            bulk_g2s(stage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, pol_x);\n#ifdef MOE_TRACE\n          __syncwarp();\n          if (st < 4) est[st * 3 + 2] = gtimer();\n#endif\n        }\n      }\n    }\n#endif\n    if constexpr (EARLY) {\n#ifdef MOE_TRACE\n      est[13] = gtimer();\n#endif\n      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);\n      __syncwarp();\n#ifdef MOE_TRACE\n      est[14] = gtimer();\n#endif\n      ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5];\n    }\n#ifndef MOE_PD\n#define MOE_PD 0\n#endif\n    auto item_src = [&](int itm, const unsigned char*& w, const unsigned char*& sc, int& nrg, int& rbo, int& kc, int& ns) {\n      int ph2, tl2, ks2, kss2;\n      decode_item2(itm, ntiles, tsplit, NRB1, NRB2, KS2, KSX, ph2, tl2, rbo, ks2, kss2);\n      if (ph2 == 1) { kc = 0; ns = ST1; }\n      else { kc = ks2 * (16 / kss2); ns = 16 / (KW * kss2); }\n      const int e2 = tile_of<T>(rt, tl2, M).x;\n      nrg = ph2 == 1 ? 512 : 256;\n      w = reinterpret_cast<const unsigned char*>(ph2 == 1 ? P.w13 + (size_t)e2 * (8192 * 512) : P.w2 + (size_t)e2 * (4096 * 512));\n      sc = ph2 == 1 ? P.s13 + (size_t)e2 * (8192 * 256) : P.s2 + (size_t)e2 * (4096 * 256);\n    };\n    auto prefetch_stage = [&](const unsigned char* w, const unsigned char* sc, int nrg, int rbo, int kc0) {\n      for (int pc = lane; pc < KW * 2; pc += 32) {\n        const int kw = pc >> 1;\n        const size_t blk = (size_t)(kc0 + kw) * nrg + rbo * RGS;\n        if (pc & 1) prefetch_l2(sc + blk * 256, RGS * 256);\n        else prefetch_l2(w + blk * 2048, RGS * 2048);\n      }\n    };\n    for (;;) {\n      if (item >= total) {\n        pdl_launch();  // this CTA\'s queue is empty: the finish may launch\n        const int s = it % NS;\n        const u32 ph = (it / NS) & 1;\n        if (lane == 0) {\n          mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);\n          info[s].item = -1;\n          mbar_arrive(smem_addr(&bars[s]));\n        }\n        break;\n      }\n      int next;\n#ifdef MOE_TRACE\n      if (it == 0) pst[2] = (u32)clock64();\n      if (lane == 0) MOE_TR(1, 4, item);\n#endif\n      asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"\n                   : "=r"(next) : "r"(lane), "l"(head) : "memory");\n#ifdef MOE_TRACE\n      if (it == 0) pst[3] = (u32)clock64();\n#endif\n      int phase, tile, rb, ks, kss;\n      if constexpr (KSX == KS2) {\n        int idx;\n        decode_item(item, ntiles, NRB1, NRB2 * KS2, phase, tile, idx);\n        if (phase == 1) { rb = idx; ks = 0; kss = 1; } else { rb = idx / KS2; ks = idx - rb * KS2; kss = KS2; }\n      } else {\n        decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, KSX, phase, tile, rb, ks, kss);\n      }\n#ifdef MOE_TRACE\n      if (it == 0) pst[4] = (u32)clock64();\n#endif\n      const int4 tl = tile_of<T>(rt, tile, M);\n      const int e = tl.x, p0 = tl.y, n = tl.z;\n      const bool sdk = SDKC && (n + 7) / 8 < WGMIN;  // two 256-k chunks per stage\n      const int nst = (phase == 1 ? ST1 : 16 / (KW * kss)) / (sdk ? 2 : 1);\n      const int sdk_xr = (P.pg && phase == 1) ? pg_rows(n) : (n + 7) & ~7;\n      const int nrg_tot = phase == 1 ? 512 : 256;\n      const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(\n          phase == 1 ? P.w13 + (size_t)e * (8192 * 512) : P.w2 + (size_t)e * (4096 * 512));\n      const unsigned char* ssrc = phase == 1 ? P.s13 + (size_t)e * (8192 * 256) : P.s2 + (size_t)e * (4096 * 256);\n      const int kc_item = phase == 1 ? 0 : ks * (16 / kss);\n      const u16* xrow0 = nullptr;  // set at the item\'s first stage, once the pair list is ready\n      const u16* xrow1 = nullptr;\n      bool nx_known = false;\n      const unsigned char* nw = nullptr;\n      const unsigned char* nsc = nullptr;\n      int nnrg = 0, nrbo = 0, nkc = 0, nns = 0;\n      u32 rmask = 0;\n      const int pkw = lane >> 1;\n      const bool pscl = lane & 1;\n      const unsigned char* csrc = pscl ? ssrc + ((size_t)(kc_item + pkw) * nrg_tot + rb * RGS) * 256\n                                       : wsrc + ((size_t)(kc_item + pkw) * nrg_tot + rb * RGS) * 2048;\n      const size_t cstep = (size_t)KW * nrg_tot * (pscl ? 256 : 2048);\n      const u32 cdst = sdk ? (pscl ? 2 * WB + pkw * SB : pkw * WB) : pscl ? WB + pkw * RGS * 256 : pkw * RGS * 2048;\n      const u32 cbytes = pscl ? RGS * 256 : RGS * 2048;\n      const bool pact = sdk ? lane < 4 : lane < KW * 2;  // this lane copies weights or scales\n      const size_t cstep2 = sdk ? 2 * cstep : cstep;\n      for (int st = 0; st < nst; ++st, ++it) {\n        if (it < early) {  // weights issued before the routing tables (or the gather) were ready\n          if constexpr (GATHER) {\n            if (!gathered || (!gathered2 && tile >= tA_)) {\n              const int* gc = P.ctr + (MW < 128 && tile >= tA_ ? 6 : 3);\n              if (lane == 0) {\n                while (ld_acquire(gc) < (int)gridDim.x) {}\n                asm volatile("fence.proxy.async.global;" ::: "memory");\n              }\n              __syncwarp();\n              gathered = true;\n              if (MW >= 128 || tile >= tA_) gathered2 = true;\n            }\n            const int se = it % NS;\n            const u32 fulle = bars0 + se * 8, sbe = stage0 + se * STAGE;\n            const unsigned char* xre = reinterpret_cast<const unsigned char*>(P.xs) + xs_tile(tile, tl) * (16 / KW) * T * XP;\n            if (HASWG && P.pg) {\n              pg_load(sbe + WB + SB, (int)xs_tile(tile, tl), n, st * KW * 4, fulle);\n            } else if (HASWG && (LMX || (n + 7) / 8 >= WGMIN)) {\n              if (lane < 4)\n                bulk_g2s(sbe + WB + SB + lane * T * 128, xre + ((size_t)(st * KW * 4 + lane) * T) * 128, ((n + 7) & ~7) * 128, fulle, pol_x);\n            } else if (lane == 0) {\n              bulk_g2s(sbe + WB + SB, xre + (size_t)st * T * XP, n * XP, fulle, pol_x);\n            }\n          }\n          csrc += cstep2;\n          continue;\n        }\n        const int s = it % NS;\n        const u32 ph = (it / NS) & 1;\n        unsigned char* sbase = stages + s * STAGE;\n        const u32 full = bars0 + s * 8;\n        const int kc0 = kc_item + st * KW * (sdk ? 2 : 1);  // first 256-k chunk of the stage\n#if MOE_PD > 0\n        if (st == 0 && item < total) {\n        }\n        {\n          const int sp = st + MOE_PD;\n          if (sp < nst) {\n            prefetch_stage(wsrc, ssrc, nrg_tot, rb, kc_item + sp * KW);\n          } else {\n            if (!nx_known) {\n              const int nxt = (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);\n              nx_known = true;\n              if (nxt < total) item_src(nxt, nw, nsc, nnrg, nrbo, nkc, nns);\n              else nns = 0;\n            }\n            if (sp - nst < nns) prefetch_stage(nw, nsc, nnrg, nrbo, nkc + (sp - nst) * KW);\n          }\n        }\n#endif\n        if (lane == 0) {\n#ifdef MOE_TIMING\n          const u32 tp0 = ctimer();\n#endif\n          mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);\n#ifdef MOE_TIMING\n          p_empty += ctimer() - tp0;\n#endif\n#ifdef MOE_TRACE\n          if (it == 0) pst[5] = (u32)clock64();\n          MOE_TR(1, 5, item * 16 + st);\n#endif\n          int4* fi = reinterpret_cast<int4*>(&info[s]);\n          fi[0] = make_int4(item, phase, tile, rb);\n          fi[1] = make_int4(ks, st, st == nst - 1, n);\n          fi[2] = make_int4(p0, e, 0, 0);\n#ifdef MOE_NO_LOAD\n          mbar_arrive(full);\n#else\n#ifdef MOE_NO_X\n          mbar_arrive_tx(full, WB + SB);\n#else\n          const bool wgt = HASWG && (LMX || (n + 7) / 8 >= WGMIN);\n          mbar_arrive_tx(full, sdk ? 2 * (WB + SB) + 8 * sdk_xr * 128\n                                   : WB + SB + (P.pg && phase == 1 ? 4 * pg_rows(n) * 128 : wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || GATHER ? n * XP : n * KST * 2)));\n#endif\n#endif\n        }\n        __syncwarp();\n#ifdef MOE_NO_LOAD\n        continue;\n#endif\n#ifndef MOE_NO_TMAP\n        if (lane < 2) tma_4d(stage0 + s * STAGE + (lane ? WB : 0), tmap0 + (phase == 2 ? 256 : 0), 0, rb * RGS, kc0, e, full, pol_w);\n#else\n        if (pact) bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);\n        csrc += cstep2;\n#endif\n#ifdef MOE_TRACE\n        __syncwarp();\n        if (lane == 0) MOE_TR(1, 24, item * 16 + st);\n#endif\n#ifdef MOE_TRACE\n        if (it == 0) pst[6] = (u32)clock64();\n#endif\n        if (phase == 2) {\n          const int kwn = sdk ? 2 : KW;  // 256-k chunks of the intermediate this stage reads\n          u32 need = ((1u << kwn) - 1u) << kc0;\n          if ((rmask & need) != need) {\n#ifdef MOE_TIMING\n            const u32 tq0 = ctimer();\n#endif\n            const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= 512 / RB;\n            rmask = __ballot_sync(0xffffffffu, ok);\n#ifdef MOE_TIMING\n            p_poll += ctimer() - tq0;\n#endif\n            if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");\n          }\n          if (lane == 0 && (rmask & need) != need) {\n#ifdef MOE_TIMING\n            const u32 td0 = ctimer();\n#endif\n            MOE_TR(1, 6, item);\n            for (int kw = 0; kw < kwn; ++kw)\n              while (ld_acquire(&cnt1[tile * 16 + kc0 + kw]) < 512 / RB) {}\n            MOE_TR(1, 7, item);\n#ifdef MOE_TIMING\n            p_dep += ctimer() - td0;\n#endif\n            asm volatile("fence.proxy.async.global;" ::: "memory");\n          }\n          __syncwarp();\n        }\n#ifndef MOE_NO_X\n        if (phase == 2 || GATHER) {\n          if (phase == 1 && (!gathered || (!gathered2 && tile >= tA_))) {\n            const int* gc = P.ctr + (MW < 128 && tile >= tA_ ? 6 : 3);\n            if (lane == 0) {\n              while (ld_acquire(gc) < (int)gridDim.x) {}\n              asm volatile("fence.proxy.async.global;" ::: "memory");\n            }\n            __syncwarp();\n            gathered = true;\n            if (MW >= 128 || tile >= tA_) gathered2 = true;\n          }\n          const unsigned char* xreg = phase == 2 ? reinterpret_cast<const unsigned char*>(P.inter) + (size_t)tile * (16 / KW) * T * XP\n                                                 : reinterpret_cast<const unsigned char*>(P.xs) + xs_tile(tile, tl) * (16 / KW) * T * XP;\n          if (sdk) {\n            const u32 xb = smem_addr(sbase + 2 * (WB + SB));\n            if (P.pg && phase == 1) {\n              if (lane < 8) {\n                const u64 map = reinterpret_cast<u64>(P.xmap) + (sdk_xr == 32 ? 0 : sdk_xr == 64 ? 128 : 256);\n                tma_3d(xb + lane * sdk_xr * 128, map, 0, (int)xs_tile(tile, tl) * 128, kc0 * 4 + lane, full, pol_x);\n              }\n            } else if (lane < 8) {\n              bulk_g2s(xb + lane * sdk_xr * 128, xreg + ((size_t)(kc0 * 4 + lane) * T) * 128, sdk_xr * 128, full, pol_x);\n            }\n          } else if (HASWG && P.pg && phase == 1) {\n            pg_load(smem_addr(sbase + WB + SB), (int)xs_tile(tile, tl), n, kc0 * 4, full);\n          } else if (HASWG && (LMX || (n + 7) / 8 >= WGMIN)) {\n            if (lane < 4)  // chunk lane of this stage\'s 4 x 64 k\n              bulk_g2s(smem_addr(sbase + WB + SB + lane * T * 128), xreg + ((size_t)(kc0 * 4 + lane) * T) * 128,\n                       ((n + 7) & ~7) * 128, full, pol_x);\n          } else if (lane == 0) {\n            bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)(kc0 / KW) * T * XP, n * XP, full, pol_x);\n          }\n        } else {\n          if (st == 0 || (early > 0 && it == early)) {\n            if (!routed) {\n              if (lane == 0) mbar_sleep(smem_addr(rdy), 0);\n              __syncwarp();\n              routed = true;\n            }\n            if (lane < n) xrow0 = P.x + (size_t)P.bkt[tl.w + lane] * 4096;\n            if (lane + 32 < n) xrow1 = P.x + (size_t)P.bkt[tl.w + lane + 32] * 4096;\n          }\n          if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);\n          if (xrow1) bulk_g2s(smem_addr(sbase + WB + SB + (lane + 32) * XP), xrow1 + kc0 * 256, KST * 2, full, pol_x);\n        }\n#endif\n      }\n#ifdef MOE_TIMING\n      const u32 tn0 = ctimer();\n#endif\n      item = (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);\n#ifdef MOE_TIMING\n      if (item >= 0) p_claim += ctimer() - tn0;\n#endif\n    }\n#ifdef MOE_TRACE\n    if (lane == 0) {\n      int* eb = P.ctr + 32768 + 160 * 512 + 160 * 192 + 160 * 80 + blockIdx.x * 16;\n      for (int k = 0; k < 15; ++k) eb[k] = (int)est[k];\n    }\n    if (lane == 0) {\n      int* b = P.ctr + 32768 + blockIdx.x * 512 + 256 + 192;\n      b[0] = (int)pgt;\n      for (int k = 1; k < 7; ++k) b[k] = (int)(pst[k] - pst[0]);\n    }\n#endif\n#ifdef MOE_TIMING\n    if (lane == 0) {\n      tdbg[7] = p_empty; tdbg[8] = p_dep;\n      u32* pt = reinterpret_cast<u32*>(P.ctr) + 14420 + blockIdx.x * 4;\n      pt[1] = p_poll;\n    }\n#endif\n    return;\n  }\n\n  if (warp == 9) {\n    if (lane == 0) {\n      for (int q = 0;; ++q) {\n        const int j = q % NSIG;\n        mbar_sleep(smem_addr(&epi[j]), (q / NSIG) & 1);\n        const int2 si = sinfo[j];\n        mbar_arrive(smem_addr(&sfree[j]));\n        if (si.x < 0) break;\n#ifdef MOE_SIGFENCE\n        asm volatile("fence.acq_rel.gpu;" ::: "memory");\n#endif\n        red_release_add(si.x == 1 ? &cnt1[si.y] : (TILEDONE ? &cnt2[si.y] : done2), 1);\n      }\n    }\n    return;\n  }\n  return;\n  }\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 " MOE_STR(MOE_CREG) ";" ::: "memory");\n  if (tid == 0) MOE_TR(0, 15, 0);\n\n#ifndef MOE_XPU4_MW\n#define MOE_XPU4_MW 1024\n#endif\n#ifndef MOE_XPU\n#define MOE_XPU 1\n#endif\n#ifndef MOE_XPU2_MW\n#define MOE_XPU2_MW 512\n#endif\n  constexpr int XPUV = MW >= MOE_XPU4_MW ? 4 : MW >= MOE_XPU2_MW ? 2 : MOE_XPU;\n  const int kw = warp % KW, rw = warp / KW;\n  int q_item = 0;\n  auto post_signal = [&](int phase, int tile, int rb) {\n    const int j = q_item % NSIG;\n    if (warp == 0 && lane == 0) {\n      mbar_wait(smem_addr(&sfree[j]), ((q_item / NSIG) & 1) ^ 1);\n      sinfo[j] = make_int2(phase, phase == 1 ? tile * 16 + rb * RB / 512 : tile);\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(smem_addr(&epi[j]));\n    ++q_item;\n  };\n  const int g = lane >> 2, tig = lane & 3;\n#ifdef MOE_TIMING\n  u32 c_wait = 0, c_epi = 0, c_items = 0, c_comp = 0, c_stages = 0, c_red = 0, c_store = 0, c_sig = 0, wcomp = 0;\n#endif\n  float acc[2][NT][4], acc2[2][NT][4];\n#pragma unroll\n  for (int a = 0; a < 2; ++a)\n#pragma unroll\n    for (int b = 0; b < NT; ++b)\n#pragma unroll\n      for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }\n  int it = 0;\n  for (;;) {\n    int s, ntl;\n    u32 ph;\n    StageInfo f;\n#ifdef MOE_TIMING\n    u32 tw0;\n#endif\n    if constexpr (true) {\n    s = it % NS;\n    ph = (it / NS) & 1;\n#ifdef MOE_TIMING\n    tw0 = ctimer();\n#endif\n    mbar_wait(smem_addr(&bars[s]), ph);\n#ifdef MOE_TIMING\n    c_wait += ctimer() - tw0;\n    if (it == 0 && tid == 0) tdbg[15] = gtimer();  // first stage\'s data in shared memory\n#endif\n    f = info[s];\n    if (f.item < 0) {\n      post_signal(-1, 0, 0);\n      break;\n    }\n    if (tid == 0) MOE_TR(0, 1, f.item);\n    ntl = (f.n + 7) >> 3;\n    const int nst = (f.phase == 1 ? ST1 : 16 / (KW * (f.tile >= tsplit ? KSX : KS2))) / (SDKC && ntl < WGMIN ? 2 : 1);\n#ifdef MOE_PI_MARK\n    if (tid == 0) atomicAdd(P.ctr + 13000, 1);\n#endif\n#ifdef MOE_TIMING\n#define MOE_T(x) x\n#else\n#define MOE_T(x)\n#endif\n#ifndef MOE_XPIPE\n#define MOE_RUN_ITEM(K)                                                                                  \\\n    if constexpr (NT == 1) { MOE_RUN_ITEM_BOT(K) } else { MOE_RUN_ITEM_TOP(K) }\n#else\n#define MOE_RUN_ITEM(K)                                                                                  \\\n    if constexpr (NT == 1) { MOE_RUN_ITEM_BOT(K) } else if constexpr ((K) >= 100) { MOE_RUN_ITEM_WGP(K) } else { MOE_RUN_ITEM_TOP(K) }\n#endif\n#ifdef MOE_XPIPE2\n#define MOE_RUN_ITEM_WGP(K)                                                                              \\\n    u32 Awg[2][4][4];                                                                                    \\\n    for (int st = 0; st < nst; ++st) {                                                                   \\\n      u32 rel = 0;                                                                                       \\\n      if (st > 0) {                                                                                      \\\n        rel = smem_addr(&bars[NS + s]);                                                                  \\\n        if (++s == NS) { s = 0; ph ^= 1; }                                                               \\\n        mbar_wait(smem_addr(&bars[s]), ph);                                                              \\\n      }                                                                                                  \\\n      const unsigned char* sbase = stages + s * STAGE;                                                   \\\n      const unsigned char* wbase = sbase + (kw * RGS + rw * 2) * 2048 + lane * 16;                       \\\n      const unsigned char* sclb = sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8;                     \\\n      if constexpr (MOE_NOC) { if (rel && lane == 0) mbar_arrive(rel); }                                 \\\n      else if constexpr (HASWG)                                                                          \\\n        stage_compute_wg2<NT, (K) - 100, false>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T, rel, Awg); \\\n      __syncwarp();                                                                                      \\\n    }                                                                                                    \\\n    if constexpr (!MOE_NOC) { wg_wait<0>(); pin_acc<NT>(acc); pin_a4(Awg[0]); pin_a4(Awg[1]); }\n#else\n#ifndef MOE_XPU\n#define MOE_XPU 2\n#endif\n#ifdef MOE_A3\n#define MOE_RUN_ITEM_WGP(K)                                                                              \\\n    u32 Awg[3][4][4];                                                                                    \\\n    for (int st = 0; st < nst; st += 2) {                                                                \\\n      if (st > 0) {                                                                                      \\\n        if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));                                            \\\n        if (++s == NS) { s = 0; ph ^= 1; }                                                               \\\n        MOE_T(tw0 = ctimer();)                                                                           \\\n        mbar_wait(smem_addr(&bars[s]), ph);                                                              \\\n        MOE_T(c_wait += ctimer() - tw0;)                                                                 \\\n      }                                                                                                  \\\n      {                                                                                                  \\\n        const unsigned char* sbase = stages + s * STAGE;                                                 \\\n        if constexpr (!MOE_NOC && HASWG)                                                                 \\\n          stage_compute_wg3<NT, (K) - 100, 0, false>(acc, sbase + (kw * RGS + rw * 2) * 2048 + lane * 16, \\\n              sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8, smem_addr(sbase + WB + SB), T, 0u, Awg); \\\n      }                                                                                                  \\\n      __syncwarp();                                                                                      \\\n      const u32 rel = smem_addr(&bars[NS + s]);                                                          \\\n      if (++s == NS) { s = 0; ph ^= 1; }                                                                 \\\n      MOE_T(tw0 = ctimer();)                                                                             \\\n      mbar_wait(smem_addr(&bars[s]), ph);                                                                \\\n      MOE_T(c_wait += ctimer() - tw0;)                                                                   \\\n      {                                                                                                  \\\n        const unsigned char* sbase = stages + s * STAGE;                                                 \\\n        if constexpr (MOE_NOC) { if (lane == 0) mbar_arrive(rel); }                                      \\\n        else if constexpr (HASWG)                                                                        \\\n          stage_compute_wg3<NT, (K) - 100, 8, true>(acc, sbase + (kw * RGS + rw * 2) * 2048 + lane * 16, \\\n              sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8, smem_addr(sbase + WB + SB), T, rel, Awg); \\\n      }                                                                                                  \\\n      __syncwarp();                                                                                      \\\n      MOE_T(c_stages += 2;)                                                                              \\\n    }\n#else\n#define MOE_RUN_ITEM_WGP(K)                                                                              \\\n    u32 Awg[2][4][4];                                                                                    \\\n    for (int st = 0; st < nst; st += XPUV) {                                                          \\\n      if (st > 0) {                                                                                      \\\n        if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));                                            \\\n        if (++s == NS) { s = 0; ph ^= 1; }                                                               \\\n        MOE_T(tw0 = ctimer();)                                                                           \\\n        mbar_wait(smem_addr(&bars[s]), ph);                                                              \\\n        MOE_T(c_wait += ctimer() - tw0;)                                                                 \\\n      }                                                                                                  \\\n      _Pragma("unroll")                                                                                  \\\n      for (int u = 0; u < XPUV; ++u) {                                                                \\\n        u32 rel = 0;                                                                                     \\\n        if (u > 0) {                                                                                     \\\n          rel = smem_addr(&bars[NS + s]);                                                                \\\n          if (++s == NS) { s = 0; ph ^= 1; }                                                             \\\n          MOE_T(tw0 = ctimer();)                                                                         \\\n          mbar_wait(smem_addr(&bars[s]), ph);                                                            \\\n          MOE_T(c_wait += ctimer() - tw0;)                                                               \\\n        }                                                                                                \\\n        const unsigned char* sbase = stages + s * STAGE;                                                 \\\n        const unsigned char* wbase = sbase + (kw * RGS + rw * 2) * 2048 + lane * 16;                     \\\n        const unsigned char* sclb = sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8;                   \\\n        if constexpr (MOE_NOC) { if (rel && lane == 0) mbar_arrive(rel); }                               \\\n        else if constexpr (HASWG)                                                                        \\\n          stage_compute_wg2<NT, (K) - 100, false>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T, rel, Awg); \\\n        __syncwarp();                                                                                    \\\n      }                                                                                                  \\\n      if constexpr (!MOE_NOC) { wg_wait<0>(); pin_acc<NT>(acc); pin_a4(Awg[0]); pin_a4(Awg[1]); }       \\\n      MOE_T(c_stages += XPUV;)                                                                        \\\n    }\n#endif\n#endif\n#define MOE_RUN_ITEM_BOT(K)                                                                              \\\n    for (int st = 0;;) {                                                                                 \\\n      MOE_T(const u32 tc0 = ctimer();)                                                                   \\\n      const unsigned char* sbase = stages + s * STAGE;                                                   \\\n      const unsigned char* wbase = sbase + (kw * RGS + rw * 2) * 2048 + lane * 16;                       \\\n      const unsigned char* sclb = sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8;                     \\\n      if constexpr (MOE_NOC) {                                                                           \\\n      } else if constexpr ((K) >= 100) {                                                                 \\\n        if constexpr (HASWG) stage_compute_wg<NT, (K) - 100>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \\\n      } else {                                                                                           \\\n        stage_compute<NT, (K)>(acc, acc2, wbase, sclb, sbase + WB + SB + g * XP + kw * 512 + tig * 32, XP); \\\n      }                                                                                                  \\\n      __syncwarp();                                                                                      \\\n      MOE_T(c_comp += ctimer() - tc0; c_stages += 1; if (lane == 0) wcomp += ctimer() - tc0;)            \\\n      if (++st == nst) break;                                                                            \\\n      if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));                                              \\\n      if (++s == NS) { s = 0; ph ^= 1; }                                                                 \\\n      MOE_T(tw0 = ctimer();)                                                                             \\\n      mbar_wait(smem_addr(&bars[s]), ph);                                                                \\\n      MOE_T(c_wait += ctimer() - tw0;)                                                                   \\\n    }\n#define MOE_RUN_ITEM_TOP(K)                                                                              \\\n    for (int st = 0; st < nst; ++st) {                                                                   \\\n      if (st > 0) {  /* the previous stage\'s release and this stage\'s wait */                           \\\n        if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));                                            \\\n        if (++s == NS) { s = 0; ph ^= 1; }                                                               \\\n        MOE_T(tw0 = ctimer();)                                                                           \\\n        mbar_wait(smem_addr(&bars[s]), ph);                                                              \\\n        MOE_T(c_wait += ctimer() - tw0;)                                                                 \\\n      }                                                                                                  \\\n      MOE_T(const u32 tc0 = ctimer();)                                                                   \\\n      const unsigned char* sbase = stages + s * STAGE;                                                   \\\n      const unsigned char* wbase = sbase + (kw * RGS + rw * 2) * 2048 + lane * 16;                       \\\n      const unsigned char* sclb = sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8;                     \\\n      if constexpr (MOE_NOC) {                                                                           \\\n      } else if constexpr ((K) >= 100) {                                                                 \\\n        if constexpr (HASWG) stage_compute_wg<NT, (K) - 100>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \\\n      } else if constexpr (LMX && SDKC) {                                                                \\\n        /* double stage: chunk a, then chunk b (weights WB apart, scales SB apart, 4 chunks of x) */     \\\n        const int xr = (P.pg && f.phase == 1) ? (f.n <= 32 ? 32 : f.n <= 64 ? 64 : 128) : (f.n + 7) & ~7; \\\n        const unsigned char* sb2 = sbase + 2 * WB + (kw * RGS + rw * 2) * 256 + lane * 8;              \\\n        const u32 xb = smem_addr(sbase + 2 * (WB + SB));                                                 \\\n        stage_compute_lm<NT, (K)>(acc, wbase, sb2, xb, xr);                                              \\\n        stage_compute_lm<NT, (K)>(acc, wbase + WB, sb2 + SB, xb + 4 * xr * 128, xr);                     \\\n      } else if constexpr (LMX) {                                                                        \\\n        stage_compute_lm<NT, (K)>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T);                      \\\n      } else {                                                                                           \\\n        stage_compute<NT, (K)>(acc, acc2, wbase, sclb, sbase + WB + SB + g * XP + kw * 512 + tig * 32, XP); \\\n      }                                                                                                  \\\n      __syncwarp();                                                                                      \\\n      MOE_T(c_comp += ctimer() - tc0; c_stages += 1; if (lane == 0) wcomp += ctimer() - tc0;)            \\\n    }\n    if (HASWG && ntl >= WGMIN) {\n      if constexpr (HASWG) {\n#ifdef MOE_NTLPAD\n        switch (ntl) {\n          case 3: case 4: case 5: case 6: if constexpr (NT >= 6) { MOE_RUN_ITEM(106) } break;\n          case 7: case 8: if constexpr (NT >= 8) { MOE_RUN_ITEM(108) } break;\n          case 9: case 10: case 11: case 12: if constexpr (NT >= 12) { MOE_RUN_ITEM(112) } break;\n          default: if constexpr (NT >= 16) { MOE_RUN_ITEM(116) } break;\n        }\n#else\n        switch (ntl) {\n          case 3: MOE_RUN_ITEM(103) break;\n          case 4: MOE_RUN_ITEM(104) break;\n          case 5: if constexpr (NT >= 5) { MOE_RUN_ITEM(105) } break;\n          case 6: if constexpr (NT >= 6) { MOE_RUN_ITEM(106) } break;\n          case 7: if constexpr (NT >= 7) { MOE_RUN_ITEM(107) } break;\n          case 8: if constexpr (NT >= 8) { MOE_RUN_ITEM(108) } break;\n          case 9: if constexpr (NT >= 9) { MOE_RUN_ITEM(109) } break;\n          case 10: if constexpr (NT >= 10) { MOE_RUN_ITEM(110) } break;\n          case 11: if constexpr (NT >= 11) { MOE_RUN_ITEM(111) } break;\n          case 12: if constexpr (NT >= 12) { MOE_RUN_ITEM(112) } break;\n          case 13: if constexpr (NT >= 13) { MOE_RUN_ITEM(113) } break;\n          case 14: if constexpr (NT >= 14) { MOE_RUN_ITEM(114) } break;\n          case 15: if constexpr (NT >= 15) { MOE_RUN_ITEM(115) } break;\n          default: if constexpr (NT >= 16) { MOE_RUN_ITEM(116) } break;\n        }\n#endif\n      }\n    } else {\n      switch (ntl) {\n        case 1: MOE_RUN_ITEM(1) break;\n        case 2: if constexpr (NT >= 2) { MOE_RUN_ITEM(2) } break;\n        case 3: if constexpr (NT >= 3) { MOE_RUN_ITEM(3) } break;\n        default: if constexpr (NT >= 4) { MOE_RUN_ITEM((NT < 4 ? NT : 4)) } break;\n      }\n    }\n#undef MOE_RUN_ITEM\n#undef MOE_RUN_ITEM_BOT\n#undef MOE_RUN_ITEM_TOP\n#undef MOE_RUN_ITEM_WGP\n    it += nst;\n    } else {\n    s = it % NS;\n    ph = (it / NS) & 1;\n#ifdef MOE_TIMING\n    tw0 = ctimer();\n#endif\n    mbar_wait(smem_addr(&bars[s]), ph);\n#ifdef MOE_TIMING\n    c_wait += ctimer() - tw0;\n    if (it == 0 && tid == 0) tdbg[15] = gtimer();  // first stage\'s data in shared memory\n#endif\n    f = info[s];\n    if (f.item < 0) {\n      post_signal(-1, 0, 0);\n      break;\n    }\n    if (tid == 0 && f.st == 0) MOE_TR(0, 1, f.item);\n    ntl = (f.n + 7) >> 3;\n#ifdef MOE_TIMING\n    const u32 tc0 = ctimer();\n#endif\n    const unsigned char* sbase = stages + s * STAGE;\n    const unsigned char* wbase = sbase + (kw * RGS + rw * 2) * 2048 + lane * 16;\n    const unsigned char* sclb = sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8;\n    const unsigned char* xbase = sbase + WB + SB + g * XP + kw * 512 + tig * 32;\n    if (MOE_NOC) {\n    } else if (HASWG && ntl >= WGMIN) {\n      if constexpr (HASWG) {\n        const u32 xaddr = smem_addr(sbase + WB + SB);\n        switch (ntl) {\n          case 3: stage_compute_wg<NT, 3>(acc, wbase, sclb, xaddr, T); break;\n          case 4: stage_compute_wg<NT, 4>(acc, wbase, sclb, xaddr, T); break;\n          case 5: if constexpr (NT >= 5) stage_compute_wg<NT, 5>(acc, wbase, sclb, xaddr, T); break;\n          case 6: if constexpr (NT >= 6) stage_compute_wg<NT, 6>(acc, wbase, sclb, xaddr, T); break;\n          case 7: if constexpr (NT >= 7) stage_compute_wg<NT, 7>(acc, wbase, sclb, xaddr, T); break;\n          case 8: if constexpr (NT >= 8) stage_compute_wg<NT, 8>(acc, wbase, sclb, xaddr, T); break;\n          case 9: if constexpr (NT >= 9) stage_compute_wg<NT, 9>(acc, wbase, sclb, xaddr, T); break;\n          case 10: if constexpr (NT >= 10) stage_compute_wg<NT, 10>(acc, wbase, sclb, xaddr, T); break;\n          case 11: if constexpr (NT >= 11) stage_compute_wg<NT, 11>(acc, wbase, sclb, xaddr, T); break;\n          case 12: if constexpr (NT >= 12) stage_compute_wg<NT, 12>(acc, wbase, sclb, xaddr, T); break;\n          case 13: if constexpr (NT >= 13) stage_compute_wg<NT, 13>(acc, wbase, sclb, xaddr, T); break;\n          case 14: if constexpr (NT >= 14) stage_compute_wg<NT, 14>(acc, wbase, sclb, xaddr, T); break;\n          case 15: if constexpr (NT >= 15) stage_compute_wg<NT, 15>(acc, wbase, sclb, xaddr, T); break;\n          default: if constexpr (NT >= 16) stage_compute_wg<NT, 16>(acc, wbase, sclb, xaddr, T); break;\n        }\n      }\n    } else {\n      switch (ntl) {\n        case 1: stage_compute<NT, 1>(acc, acc2, wbase, sclb, xbase, XP); break;\n        case 2: if constexpr (NT >= 2) stage_compute<NT, 2>(acc, acc2, wbase, sclb, xbase, XP); break;\n        case 3: if constexpr (NT >= 3) stage_compute<NT, 3>(acc, acc2, wbase, sclb, xbase, XP); break;\n        default: if constexpr (NT >= 4) stage_compute<NT, (NT < 4 ? NT : 4)>(acc, acc2, wbase, sclb, xbase, XP); break;\n      }\n    }\n    __syncwarp();\n#ifdef MOE_TIMING\n    c_comp += ctimer() - tc0; c_stages += 1;\n    if (lane == 0) wcomp += ctimer() - tc0;\n#endif\n    if (lane == 0 && !f.last) mbar_arrive(smem_addr(&bars[NS + s]));\n    ++it;\n    if (!f.last) continue;\n    }\n\n#ifdef MOE_SPLITACC\n#pragma unroll\n    for (int a = 0; a < 2; ++a)\n#pragma unroll\n      for (int b = 0; b < NT; ++b)\n#pragma unroll\n        for (int c = 0; c < 4; ++c) { acc[a][b][c] += acc2[a][b][c]; acc2[a][b][c] = 0.f; }\n#endif\n#ifdef MOE_TIMING\n    const u32 te0 = ctimer();\n#endif\n    if (tid == 0) MOE_TR(0, 2, f.item);\n#ifdef MOE_NO_EPI\n    if (true) {}  // (ablation: no epilogue stores; outputs are garbage)\n    else\n#endif\n#ifdef MOE_REPI\n    if (HASWG && T == 128 && KW == 1 && f.phase == 1 && (ntl >= WGMIN || (MW <= 32 && LMX))) {\n      if constexpr (HASWG && T == 128 && KW == 1) {\n        u16* stg16 = reinterpret_cast<u16*>(stages + s * STAGE);\n        const float gsc = gsm[f.e];\n        consumer_sync();  // every warp is done reading the slot\n#ifdef MOE_STSM1\n        {\n          const u32 sb16 = smem_addr(stg16);\n          const int mi = lane >> 3, mr = lane & 7;\n          const int c64l = rw >> 2;\n          const int qa = 2 * (rw & 3) + (mi >> 1);\n#pragma unroll\n          for (int b = 0; b < NT; b += 2) {\n            if (MW <= 32 && b >= ntl) break;\n            u32 r[4];\n#pragma unroll\n            for (int m = 0; m < 4; ++m) {\n              const int a = m >> 1, bb = b + (m & 1);\n              const float g0 = acc[a][bb][0] * gsc, u0 = acc[a][bb][2] * gsc;\n              const float g1 = acc[a][bb][1] * gsc, u1 = acc[a][bb][3] * gsc;\n              asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r[m]) : "f"(silu_mul(g1, u1)), "f"(silu_mul(g0, u0)));\n            }\n            const int tok = 8 * (b + (mi & 1)) + mr;\n            const u32 addr = sb16 + (u32)(((c64l * T + tok) * 64 + ((qa ^ mr) << 3)) * 2);\n            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                         :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n          }\n        }\n#else\n#pragma unroll\n        for (int a = 0; a < 2; ++a) {\n          const int j = 2 * rw + a;\n          const int c64l = j >> 3;\n          const int pos = 2 * (rw & 3) + (g & 1);\n#pragma unroll\n          for (int b = 0; b < NT; ++b)\n#pragma unroll\n            for (int e = 0; e < 2; ++e) {\n              const int tok = 8 * b + 2 * tig + e;\n              const float gt = acc[a][b][e] * gsc, up = acc[a][b][e + 2] * gsc;\n              const int pc = (4 * a + (g >> 1)) ^ (tok & 7);\n              stg16[(c64l * T + tok) * 64 + pc * 8 + pos] = f2bf(silu_mul(gt, up));\n            }\n        }\n#endif\n        consumer_sync();\n        u16* dt = P.inter + (size_t)f.tile * 16 * T * XP / 2;\n        const int nrow = (f.n + 7) & ~7;  // the down GEMM reads whole 8-token groups\n#pragma unroll\n        for (int c64l = 0; c64l < 2; ++c64l) {\n          const uint4* src = reinterpret_cast<const uint4*>(stg16 + c64l * T * 64);\n          uint4* dst = reinterpret_cast<uint4*>(dt + ((size_t)(2 * f.rb + c64l) * T) * 64);\n          for (int o = tid; o < nrow * 8; o += 256) dst[o] = src[o];\n        }\n      }\n    } else if (HASWG && T == 128 && KW == 1 && f.phase == 2 && (ntl >= WGMIN || (MW <= 32 && LMX)) && (f.tile >= tsplit ? KSX : KS2) == 1) {\n      if constexpr (HASWG && T == 128 && KW == 1) {\n        constexpr int YS = 264;\n        u16* stg16 = reinterpret_cast<u16*>(stages + s * STAGE);\n        const float gsc = gsm[32 + f.e];\n        consumer_sync();\n#ifdef MOE_STSM\n        {\n          const u32 sb16 = smem_addr(stg16);\n          const int mi = lane >> 3, mr = lane & 7;\n#pragma unroll\n          for (int a = 0; a < 2; ++a) {\n            const int J = 2 * rw + a;\n#pragma unroll\n            for (int b = 0; b < NT; b += 2) {\n              if (MW <= 32 && b >= ntl) break;\n              u32 r0, r1, r2, r3;\n              asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r0) : "f"(acc[a][b][1] * gsc), "f"(acc[a][b][0] * gsc));\n              asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r1) : "f"(acc[a][b][3] * gsc), "f"(acc[a][b][2] * gsc));\n              asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r2) : "f"(acc[a][b + 1][1] * gsc), "f"(acc[a][b + 1][0] * gsc));\n              asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r3) : "f"(acc[a][b + 1][3] * gsc), "f"(acc[a][b + 1][2] * gsc));\n              const u32 addr = sb16 + (u32)(((8 * (b + (mi >> 1)) + mr) * YS + 16 * J + 8 * (mi & 1)) * 2);\n              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"\n                           :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n            }\n          }\n        }\n#else\n#pragma unroll\n        for (int a = 0; a < 2; ++a)\n#pragma unroll\n          for (int b = 0; b < NT; ++b)\n#pragma unroll\n            for (int c = 0; c < 4; ++c)\n              stg16[(8 * b + 2 * tig + (c & 1)) * YS + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = f2bf(acc[a][b][c] * gsc);\n#endif\n        consumer_sync();\n        for (int o = tid; o < f.n * 32; o += 256) {\n          const int tok = o >> 5, c16 = o & 31;\n          *reinterpret_cast<uint4*>(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + c16 * 8) =\n              *reinterpret_cast<const uint4*>(stg16 + tok * YS + c16 * 8);\n        }\n      }\n    } else\n#endif\n    {\n      constexpr int EPI_NT = EPI_T / 8;\n      static_assert(T % EPI_T == 0, "whole epilogue slices");\n#pragma unroll\n      for (int tilepart = 0; tilepart < T / EPI_T; ++tilepart) {\n      const int token_base = tilepart * EPI_T;\n      if (MW <= 32 && token_base >= f.n) break;\n      constexpr int SP = RB + 4;  // floats per staged token row; the +4 keeps fragment stores conflict-free\n      static_assert(KW * EPI_T * SP * 4 <= STAGE, "epilogue staging must fit in one stage slot");\n      float* stg = reinterpret_cast<float*>(stages + s * STAGE);\n      consumer_sync();  // every warp is done reading the slot\n#pragma unroll\n      for (int a = 0; a < 2; ++a)\n#pragma unroll\n        for (int b = 0; b < NT; ++b)\n#pragma unroll\n          for (int c = 0; c < 4; ++c)\n            if (b / EPI_NT == tilepart && (MW > 32 || b < ntl)) stg[(kw * EPI_T + (b % EPI_NT) * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];\n      consumer_sync();\n#ifdef MOE_TIMING\n      const u32 te2 = ctimer();\n      c_red += te2 - te0;\n#endif\n      const int nn = max(0, min(EPI_T, f.n - token_base));\n      if (f.phase == 1) {\n        const float gsc = gsm[f.e];\n        auto swiglu2 = [&](int tok, int row) -> u32 {  // rows row, row + 1 (gate) and +8 (up)\n          float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;\n#pragma unroll\n          for (int k2 = 0; k2 < KW; ++k2) {\n            const float* r = stg + (k2 * EPI_T + tok) * SP + row;\n            const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);\n            g0 += gv.x; g1 += gv.y; u0 += uv.x; u1 += uv.y;\n          }\n          g0 *= gsc; g1 *= gsc; u0 *= gsc; u1 *= gsc;\n          return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);\n        };\n        if (HASWG && (LMX || ntl >= WGMIN)) {\n          u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;\n          for (int o = tid; o < nn * (RB / 16); o += 256) {\n            const int pc = o & 7, rest = o >> 3;\n            const int c64l = rest / nn, tok = rest - c64l * nn;\n            const int lc = pc ^ (tok & 7);\n            u32 h[4];\n#pragma unroll\n            for (int e2 = 0; e2 < 4; ++e2) {\n#ifdef MOE_STSM1\n              const int il = 64 * c64l + 8 * lc + 2 * e2;\n#else\n              const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);\n#endif\n              h[e2] = swiglu2(tok, 16 * (il >> 3) + (il & 7));\n            }\n            const int c64g = (RB / 128) * f.rb + c64l;\n            *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok + token_base) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);\n          }\n        } else {\n          for (int o = tid; o < nn * (RB / 16); o += 256) {\n            const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);\n            u32 h[4];\n#pragma unroll\n            for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);\n            const int ig = (RB / 2) * f.rb + 8 * j8;\n            *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +\n                (((size_t)f.tile * (16 / KW) + ig / KST) * T + tok + token_base) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);\n          }\n        }\n      } else {\n        const float gsc = gsm[32 + f.e];\n        float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)(f.p0 + token_base) * 4096 + f.rb * RB;\nif constexpr (SSQ) {\n        const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;\n        const int lim = nn * (RB / 4);\n        for (int o0 = 0; o0 < lim; o0 += 256) {\n          const int o = o0 + tid;\n          const bool live = o < lim;\n          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);\n          float sq = 0.f;\n          if (live) {\n            float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);\n#pragma unroll\n            for (int k2 = 1; k2 < KW; ++k2) {\n              const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * EPI_T + tok) * SP + 4 * r4);\n              v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;\n            }\n            v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;\n            if (full_k) {\n              v = bf_round4(v);\n              st_bf4(P.yh + (size_t)(f.p0 + tok + token_base) * 4096 + f.rb * RB + 4 * r4, v);\n            } else {\n              *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;\n            }\n            if (full_k) {\n              const float4 w = *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);\n              const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;\n              sq = a * a + b * b + c * c + d * d;\n            }\n          }\n          if (full_k) {\n#pragma unroll\n            for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);\n            if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok + token_base) * 64 + (f.rb * RB + 4 * r4) / 64] = sq;\n          }\n        }\n} else {\n        const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;\n        for (int o = tid; o < nn * (RB / 4); o += 256) {\n          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);\n          float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);\n#pragma unroll\n          for (int k2 = 1; k2 < KW; ++k2) {\n            const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * EPI_T + tok) * SP + 4 * r4);\n            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;\n          }\n          v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;\n          if (full_k) st_bf4(P.yh + (size_t)(f.p0 + tok + token_base) * 4096 + f.rb * RB + 4 * r4, v);\n          else *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;\n        }\n}\n      }\n#ifdef MOE_TIMING\n      c_store += ctimer() - te2;\n#endif\n    }\n      }  // epilogue token slices\n\n    __syncwarp();\n    if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));  // staging read: the slot is free\n#ifdef MOE_TIMING\n    const u32 te3 = ctimer();\n#endif\n    post_signal(f.phase, f.tile, f.rb);\n#ifdef MOE_TIMING\n    c_sig += ctimer() - te3;\n#endif\n#pragma unroll\n    for (int a = 0; a < 2; ++a)\n#pragma unroll\n      for (int b = 0; b < NT; ++b)\n#pragma unroll\n        for (int c = 0; c < 4; ++c) {\n#ifdef MOE_NTLPAD\n          acc[a][b][c] = 0.f;\n#else\n          if (MW > 32 || b < ntl) acc[a][b][c] = 0.f;\n#endif\n        }\n#ifdef MOE_TIMING\n    c_epi += ctimer() - te0; c_items += 1;\n#endif\n    if (tid == 0) MOE_TR(0, 3, f.item);\n  }\n\n#ifdef MOE_TIMING\n  if (tid == 0) {\n    tdbg[2] = gtimer(); tdbg[11] = ctimer() - tdbg[11];\n    tdbg[4] = c_wait; tdbg[5] = c_epi; tdbg[6] = c_items; tdbg[9] = c_comp; tdbg[10] = c_stages;\n    tdbg[12] = c_red; tdbg[13] = c_store; tdbg[14] = c_sig;\n  }\n  if (lane == 0) {\n    reinterpret_cast<u32*>(P.ctr)[15000 + blockIdx.x * 8 + warp] = wcomp;\n  }\n#endif\n#ifdef MOE_NO_COMBINE\n  goto done_combine;\n#endif\n  {\n  float* rbuf = reinterpret_cast<float*>(stages);  // [2][4][8] partial sums\n  if (tid == 0) MOE_TR(0, 8, 0);\n  if constexpr (!TILEDONE) {\n#ifndef MOE_NO_WORK\n    if (tid == 0) {\n      while (ld_acquire(done2) < total - n1) {}\n    }\n#endif\n    consumer_sync();\n    if (tid == 0) MOE_TR(0, 20, 0);\n  }\n  auto token_fast = [&](int t) -> bool {\n    bool fast = true;\n#pragma unroll\n    for (int sl = 0; sl < 8; ++sl) {\n      const int e = lid[t * 8 + sl];\n      if (e >= 0) {\n        const u32 word = bm[e * MW + (t >> 5)];\n        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));\n        const int tl = ftile[e] + pr / T;\n        fast = fast && (tl >= tsplit ? KSX : KS2) == 1;\n      }\n    }\n    return fast;\n  };\n#ifndef MOE_NO_DYNCOMB\n  constexpr bool DYN = !SSQ;\n#else\n  constexpr bool DYN = false;\n#endif\n  auto claim = [&](int* ctr_word, int static_first, int static_step, int& prev) -> int {\n    if constexpr (!DYN) { prev = prev < 0 ? static_first : prev + static_step; return prev; }\n    if (tid == 0) scal[8] = atomicAdd(ctr_word, 1);\n    consumer_sync();\n    const int v = scal[8];\n    consumer_sync();\n    return v;\n  };\n  int tprev = -1;\n  for (int t = SSQ ? blockIdx.x : claim(P.ctr + 4, blockIdx.x, gridDim.x, tprev); t < M;\n       t = SSQ ? t + (int)gridDim.x : claim(P.ctr + 4, blockIdx.x, gridDim.x, tprev)) {\n    if constexpr (SSQ) { if (token_fast(t)) continue; }\n    int plist[8];\n    float wl[8];\n    int np = 0;\n#pragma unroll\n    for (int sl = 0; sl < 8; ++sl) {\n      const int e = lid[t * 8 + sl];\n      plist[sl] = 0;\n      wl[sl] = 0.f;\n      if (e >= 0) {\n        const u32 word = bm[e * MW + (t >> 5)];\n        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));  // rank in the expert\n        plist[np] = off[e] + pr;\n        wl[np] = P.topk_w[t * 8 + sl];\n        if (TILEDONE && tid == np * 32) {  // one warp per pair: the polls run side by side\n          const int tl = ftile[e] + pr / T;\n          const int want = NRB2 * (tl >= tsplit ? KSX : KS2);\n#ifndef MOE_NO_WORK\n          while (ld_acquire(&cnt2[tl]) < want) {}\n#endif\n        }\n        ++np;\n      }\n    }\n    if constexpr (TILEDONE) consumer_sync();\n    float accv[16];\n#pragma unroll\n    for (int k = 0; k < 16; ++k) accv[k] = 0.f;\n    if constexpr (KW > 1 || KS2 == 1) {\n    constexpr int CG = (KSM > 2 || KW == 1) ? 2 : 4;\n    int rnd = 0;\n    for (int q0 = 0; q0 < np; q0 += CG, ++rnd) {\n      float v[CG][16];\n      float ss[CG];\n#pragma unroll\n      for (int gq = 0; gq < CG; ++gq) {\n        ss[gq] = 0.f;\n        int p = 0;\n#pragma unroll\n        for (int j = 0; j < 8; ++j) if (j == q0 + gq) p = plist[j];\n        const bool live = q0 + gq < np;\n        const int kp = p >= psplit ? KSX : KS2;\n#pragma unroll\n        for (int k = 0; k < 4; ++k) {\n          const int n = (tid + 256 * k) * 4;\n          float4 y = make_float4(0.f, 0.f, 0.f, 0.f);\n          if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);\n#pragma unroll\n          for (int k2 = 0; k2 < KSM; ++k2)\n            if (live && kp > 1 && k2 < kp) {\n              const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));\n              y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;\n            }\n          const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);\n          v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;\n          ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +\n                    v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];\n        }\n      }\n#pragma unroll\n      for (int s2 = 16; s2 > 0; s2 >>= 1)\n#pragma unroll\n        for (int gq = 0; gq < CG; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);\n      if (lane == 0)\n#pragma unroll\n        for (int gq = 0; gq < CG; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];\n      consumer_sync();\n#pragma unroll\n      for (int gq = 0; gq < CG; ++gq) {\n        if (q0 + gq < np) {\n          float tot = 0.f;\n#pragma unroll\n          for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];\n          float gw = 0.f;\n#pragma unroll\n          for (int j = 0; j < 8; ++j) if (j == q0 + gq) gw = wl[j];\n          const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;\n#pragma unroll\n          for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];\n        }\n      }\n    }\n    } else {\n    float4 cur[4 * KSM];\n    auto load_pair = [&](int p, float4* dst) {\n      const int kp = p >= psplit ? KSX : KS2;  // partials of this pair\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        const int n = (tid + 256 * k) * 4;\n#pragma unroll\n        for (int k2 = 0; k2 < KSM; ++k2)\n          dst[k * KSM + k2] = kp == 1 ? (k2 == 0 ? ld_bf4(P.yh + (size_t)p * 4096 + n) : make_float4(0.f, 0.f, 0.f, 0.f))\n                              : k2 < kp ? __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n))\n                                        : make_float4(0.f, 0.f, 0.f, 0.f);\n      }\n    };\n    if (np > 0) load_pair(plist[0], cur);\n    for (int q = 0; q < np; ++q) {\n      float v[16];\n      float ss = 0.f;\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        float4 y = cur[k * KSM];\n#pragma unroll\n        for (int k2 = 1; k2 < KSM; ++k2) {\n          const float4 u = cur[k * KSM + k2];\n          y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;\n        }\n        const float4 w = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);\n        v[4 * k + 0] = y.x * w.x; v[4 * k + 1] = y.y * w.y; v[4 * k + 2] = y.z * w.z; v[4 * k + 3] = y.w * w.w;\n        ss += v[4 * k] * v[4 * k] + v[4 * k + 1] * v[4 * k + 1] + v[4 * k + 2] * v[4 * k + 2] + v[4 * k + 3] * v[4 * k + 3];\n      }\n      int pn = 0;\n#pragma unroll\n      for (int j = 0; j < 8; ++j) if (j == q + 1) pn = plist[j];\n      if (q + 1 < np) load_pair(pn, cur);  // next pair\'s loads fly during this pair\'s reduction\n#pragma unroll\n      for (int s2 = 16; s2 > 0; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);\n      if (lane == 0) rbuf[(q & 1) * 8 + warp] = ss;\n      consumer_sync();\n      float tot = 0.f;\n#pragma unroll\n      for (int w = 0; w < 8; ++w) tot += rbuf[(q & 1) * 8 + w];\n      float gw = 0.f;\n#pragma unroll\n      for (int j = 0; j < 8; ++j) if (j == q) gw = wl[j];\n      const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;\n#pragma unroll\n      for (int k = 0; k < 16; ++k) accv[k] += r * v[k];\n    }\n    }\n#pragma unroll\n    for (int k = 0; k < 4; ++k) {\n      const int n = (tid + 256 * k) * 4;\n      const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);\n      const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);\n      *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);\n    }\n  }\n  if constexpr (SSQ) {\n  int uprev = -1;\n  for (int u = claim(P.ctr + 5, blockIdx.x, gridDim.x, uprev); u < M * 4; u = claim(P.ctr + 5, blockIdx.x, gridDim.x, uprev)) {\n    const int t = u >> 2, c = u & 3;\n    if (!token_fast(t)) continue;\n    int plist[8];\n    float wl[8];\n    int np = 0;\n#pragma unroll\n    for (int sl = 0; sl < 8; ++sl) {\n      const int e = lid[t * 8 + sl];\n      plist[sl] = 0;\n      wl[sl] = 0.f;\n      if (e >= 0) {\n        const u32 word = bm[e * MW + (t >> 5)];\n        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));\n        plist[np] = off[e] + pr;\n        wl[np] = P.topk_w[t * 8 + sl];\n        if (TILEDONE && tid == np * 32) {\n          const int tl = ftile[e] + pr / T;\n          const int want = NRB2 * (tl >= tsplit ? KSX : KS2);\n#ifndef MOE_NO_WORK\n          while (ld_acquire(&cnt2[tl]) < want) {}\n#endif\n        }\n        ++np;\n      }\n    }\n    if constexpr (TILEDONE) consumer_sync();\n    const int n = c * 1024 + tid * 4;\n    float4 yv[8];\n    float sv[8][2];\n#pragma unroll\n    for (int q = 0; q < 8; ++q) {\n      if (q < np) {\n        yv[q] = ld_bf4(P.yh + (size_t)plist[q] * 4096 + n);\n        sv[q][0] = __ldcg(P.ssq + (size_t)plist[q] * 64 + lane);\n        sv[q][1] = __ldcg(P.ssq + (size_t)plist[q] * 64 + 32 + lane);\n      }\n    }\n    const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);\n    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int q = 0; q < 8; ++q) {\n      if (q < np) {\n        float ss = sv[q][0] + sv[q][1];\n#pragma unroll\n        for (int s2 = 16; s2 > 0; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);\n        const float r = rsqrtf(ss * (1.f / 4096.f) + 1e-8f) * wl[q];\n        a.x += r * (yv[q].x * w.x); a.y += r * (yv[q].y * w.y); a.z += r * (yv[q].z * w.z); a.w += r * (yv[q].w * w.w);\n      }\n    }\n    const u32 lo = (u32)f2bf(a.x) | ((u32)f2bf(a.y) << 16);\n    const u32 hi = (u32)f2bf(a.z) | ((u32)f2bf(a.w) << 16);\n    *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);\n  }\n  }\n  }\n#ifdef MOE_NO_COMBINE\ndone_combine:\n#endif\n  if (tid == 0) MOE_TR(0, 9, 0);\n#ifdef MOE_TIMING\n  if (tid == 0) tdbg[3] = gtimer();\n#endif\n  if (tid == 0) {\n    int prev;\n    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(P.ctr + 2) : "memory");\n    scal[9] = prev == (int)gridDim.x - 1;\n  }\n  consumer_sync();\n  if (scal[9]) {\n    for (int i = tid; i < ntiles * 16; i += 256) cnt1[i] = 0;\n    for (int i = tid; i < ntiles; i += 256) cnt2[i] = 0;\n    if (tid < 7) P.ctr[tid] = 0;  // queue head, down items done, CTAs done, gathered, combine claims, gathered 2\n    if (tid < 32) P.cur[tid] = 0;  // bucket counts (every CTA read them at its start)\n    if (P.pg) {  // the router\'s tile slots\n      for (int i = tid; i < ntiles; i += 256) {\n        const int4 tl = tile_of<T>(rt, i, M);\n        P.tslot[tl.x * P.kmax + (tl.w - tl.x * M) / T] = -1;\n      }\n      if (tid == 0) *P.nslot = 0;\n    }\n  }\n}\n\nstruct Params1 {\n  const u16* x; const int* ids; const float* topk_w;\n  const float* gs13; const float* gs2; const float* nw1;\n  const unsigned char* w2f; const unsigned char* s2f;\n  u16* out; int* ctr; float* yacc; const unsigned char* tmap;\n  int local_start;\n  int* trc;  // MOE_TRACE1: per CTA 16 globaltimer stamps\n  const unsigned char* w13; const unsigned char* s13;\n};\n#ifdef MOE_TRACE1\n#define TR1(k) do { if (tid == 0) P.trc[blockIdx.x * 16 + (k)] = (int)gtimer(); } while (0)\n#else\n#define TR1(k)\n#endif\nDEVI void red_v4(float* p, float4 v) {\n#ifdef MOE_NO_RED  // timing only: the down partials are dropped\n  if (v.x == 1.2345f) *p = v.y;\n#else\n  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"\n               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n#endif\n}\n#ifndef MOE_YR\n#define MOE_YR 1\n#endif\ntemplate <int NS>\n__device__ __forceinline__ void moe1_body(const Params1& P) {\n  constexpr int YR = MOE_YR;  // yacc replicas: fewer adds queue on any one line\n  constexpr int STAGE = 36864, WB = 32768;\n  extern __shared__ __align__(128) unsigned char smem[];\n  u64* bars = reinterpret_cast<u64*>(smem);            // full[8], empty[8], x\n  float* red = reinterpret_cast<float*>(smem + 256);   // [4 k-warps][64 rows] gate/up partials\n  u32* inter = reinterpret_cast<u32*>(smem + 1280);    // [16] the unit\'s 32 intermediate values (bf16 pairs)\n  int* flag = reinterpret_cast<int*>(smem + 1344);\n  float* rsum = reinterpret_cast<float*>(smem + 1536); // [2][8][4] combine sums of squares\n  float* cw = reinterpret_cast<float*>(smem + 1792);   // [8] per local expert: top-k weight, [8] down scale\n  float* ystg = reinterpret_cast<float*>(smem + 2048); // [8 warps][256] down rows of a stage\n  unsigned char* xres = smem + 10240;                  // the token\'s row\n  unsigned char* stages = smem + 18432;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int4 v0 = reinterpret_cast<const int4*>(P.ids)[0], v1 = reinterpret_cast<const int4*>(P.ids)[1];\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(smem_addr(&bars[s]), 1); mbar_init(smem_addr(&bars[8 + s]), 8); }\n    mbar_init(smem_addr(&bars[16]), 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  u64 elist = 0;   // 5 bits per local expert, in slot order\n  u32 slist = 0;   // 3 bits per local expert: its top-k slot\n  int ne = 0;\n  {\n    const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};\n#pragma unroll\n    for (int j = 0; j < 8; ++j) {\n      const int e = ev[j] - P.local_start;\n      if ((unsigned)e < 32u) { elist |= (u64)e << (5 * ne); slist |= (u32)j << (3 * ne); ++ne; }\n    }\n  }\n  const int nu = ne * 128;\n  TR1(0);\n  if (warp == 8) {\n    const u64 pol_w = policy_evict_first();\n    const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);\n    const u64 tmap0 = reinterpret_cast<u64>(P.tmap) + (lane & 1) * 128;\n    if (lane == 0) {\n      mbar_arrive_tx(smem_addr(&bars[16]), 8192);\n      bulk_g2s(smem_addr(xres), P.x, 8192, smem_addr(&bars[16]), policy_evict_last());\n    }\n    int it = 0;\n    for (int u = blockIdx.x; u < nu; u += gridDim.x) {\n      const int q = u >> 7, j = u & 127;\n      const int e = (int)((elist >> (5 * q)) & 31);\n      const unsigned char* w2u = P.w2f + (size_t)(e * 128 + j) * 65536;\n      const unsigned char* s2u = P.s2f + (size_t)(e * 128 + j) * 8192;\n      for (int st = 0; st < 6; ++st, ++it) {\n        const int s = it % NS;\n        const u32 ph = (it / NS) & 1;\n        const u32 full = bars0 + s * 8;\n        if (lane == 0) {\n          mbar_sleep(bars0 + (8 + s) * 8, ph ^ 1);\n          mbar_arrive_tx(full, STAGE);\n        }\n        __syncwarp();\n        const u32 dst = stage0 + s * STAGE;\n        if (st < 4) {\n#ifndef MOE_FUSED_TMAP\n          if (lane < 8) {\n            const int kc = st * 4 + (lane >> 1);\n            const size_t blk = (size_t)kc * 512 + j * 4;\n            if (lane & 1) bulk_g2s(dst + WB + (lane >> 1) * 1024, P.s13 + (size_t)e * (8192 * 256) + blk * 256, 1024, full, pol_w);\n            else bulk_g2s(dst + (lane >> 1) * 8192, P.w13 + (size_t)e * (8192 * 2048) + blk * 2048, 8192, full, pol_w);\n          }\n#else\n          if (lane < 2) tma_4d(dst + (lane ? WB : 0), tmap0, 0, j * 4, st * 4, e, full, pol_w);\n#endif\n        } else if (lane == 0) {\n          bulk_g2s(dst, w2u + (st - 4) * 32768, 32768, full, pol_w);\n        } else if (lane == 1) {\n          bulk_g2s(dst + WB, s2u + (st - 4) * 4096, 4096, full, pol_w);\n        }\n      }\n    }\n    return;\n  }\n  if (warp > 8) return;\n  const int kw = warp & 3, rw = warp >> 2;\n  const int g = lane >> 2, tig = lane & 3;\n\n  mbar_wait(smem_addr(&bars[16]), 0);\n  TR1(1);\n  int it = 0;\n  int un = 0;\n  for (int u = blockIdx.x; u < nu; u += gridDim.x, ++un) {\n    const int q = u >> 7;\n    const int e = (int)((elist >> (5 * q)) & 31);\n    const float gs1 = P.gs13[e] * 256.f;\n    float acc[2][1][4], acc2[2][1][4];\n#pragma unroll\n    for (int a = 0; a < 2; ++a)\n#pragma unroll\n      for (int c = 0; c < 4; ++c) { acc[a][0][c] = 0.f; acc2[a][0][c] = 0.f; }\n#pragma unroll 1\n    for (int st = 0; st < 4; ++st, ++it) {\n      const int s = it % NS;\n      mbar_wait(smem_addr(&bars[s]), (it / NS) & 1);\n      const unsigned char* sbase = stages + s * STAGE;\n      stage_compute<1, 1>(acc, acc2, sbase + (kw * 4 + rw * 2) * 2048 + lane * 16, sbase + WB + (kw * 4 + rw * 2) * 256 + lane * 8,\n                          xres + (st * 4 + kw) * 512 + tig * 32, 0);\n      __syncwarp();\n      if (lane == 0) mbar_arrive(smem_addr(&bars[8 + s]));\n    }\n    if (un < 4) TR1(2 + 3 * un);\n    if (tig == 0) {\n#pragma unroll\n      for (int a = 0; a < 2; ++a) {\n        red[kw * 64 + 16 * (2 * rw + a) + g] = acc[a][0][0];\n        red[kw * 64 + 16 * (2 * rw + a) + g + 8] = acc[a][0][2];\n      }\n    }\n    consumer_sync();\n    if (tid < 16) {\n      u32 h2[2];\n#pragma unroll\n      for (int k = 0; k < 2; ++k) {\n        const int v = 2 * tid + k, rg = 16 * (v >> 3) + (v & 7);\n        float gt = 0.f, up = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < 4; ++k2) { gt += red[k2 * 64 + rg]; up += red[k2 * 64 + rg + 8]; }\n        gt *= gs1; up *= gs1;\n        h2[k] = f2bf(__fdividef(gt, 1.f + __expf(-gt)) * up);\n      }\n      inter[tid] = h2[0] | (h2[1] << 16);\n    }\n    consumer_sync();\n    if (un < 4) TR1(3 + 3 * un);\n    const u32 b00 = inter[tig], b01 = inter[tig + 4], b10 = inter[8 + tig], b11 = inter[12 + tig];\n#pragma unroll 1\n    for (int h = 0; h < 2; ++h, ++it) {\n      const int s = it % NS;\n      mbar_wait(smem_addr(&bars[s]), (it / NS) & 1);\n      const unsigned char* sbase = stages + s * STAGE;\n      float* yw = ystg + warp * 256;\n#pragma unroll\n      for (int rp = 0; rp < 8; ++rp) {\n        const uint4 qv = *reinterpret_cast<const uint4*>(sbase + (warp * 8 + rp) * 512 + lane * 16);\n        const uint2 sv = *reinterpret_cast<const uint2*>(sbase + WB + (warp * 8 + rp) * 64 + g * 8);\n#pragma unroll\n        for (int r2 = 0; r2 < 2; ++r2) {\n          const u32 sw = r2 ? sv.y : sv.x;\n          const u32 w0 = r2 ? qv.z : qv.x, w1 = r2 ? qv.w : qv.y;\n          float c[4] = {0.f, 0.f, 0.f, 0.f};\n          u32 a0, a1, a2, a3;\n          dequant(w0, scale_of<0, true>(sw), scale_of<1, true>(sw), a0, a1, a2, a3);\n          mma16816(c, a0, a1, a2, a3, b00, b01);\n          dequant(w1, scale_of<2, true>(sw), scale_of<3, true>(sw), a0, a1, a2, a3);\n          mma16816(c, a0, a1, a2, a3, b10, b11);\n          if (tig == 0) { yw[(rp * 2 + r2) * 16 + g] = c[0]; yw[(rp * 2 + r2) * 16 + g + 8] = c[2]; }\n        }\n      }\n      __syncwarp();\n      if (lane == 0) mbar_arrive(smem_addr(&bars[8 + s]));\n      float* ya = P.yacc + (q * YR + (blockIdx.x & (YR - 1))) * 4096 + h * 2048 + warp * 256;\n      red_v4(ya + lane * 4, *reinterpret_cast<const float4*>(yw + lane * 4));\n      red_v4(ya + 128 + lane * 4, *reinterpret_cast<const float4*>(yw + 128 + lane * 4));\n      __syncwarp();\n    }\n    if (un < 4) TR1(4 + 3 * un);\n  }\n  float4 wv[4];\n#pragma unroll\n  for (int k = 0; k < 4; ++k) wv[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);\n  if (tid < ne) {\n    cw[tid] = P.topk_w[(slist >> (3 * tid)) & 7];\n    cw[8 + tid] = P.gs2[(int)((elist >> (5 * tid)) & 31)] * 256.f;\n  }\n  consumer_sync();  // the CTA\'s adds before thread 0\'s release (cumulative)\n  if (tid == 0) {\n    int prev;\n    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(P.ctr) : "memory");\n    *flag = prev == (int)gridDim.x - 1;\n  }\n  TR1(14);\n  consumer_sync();\n  if (!*flag) return;\n  TR1(10);\n  float accv[16];\n#pragma unroll\n  for (int k = 0; k < 16; ++k) accv[k] = 0.f;\n  for (int q0 = 0, rnd = 0; q0 < ne; q0 += 4, ++rnd) {\n    float v[4][16], ss[4];\n#pragma unroll\n    for (int gq = 0; gq < 4; ++gq) {\n      const int q = q0 + gq;\n      ss[gq] = 0.f;\n      const bool live = q < ne;\n      const float gsc = live ? cw[8 + q] : 0.f;\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        float4 y = make_float4(0.f, 0.f, 0.f, 0.f);\n        if (live) {\n#pragma unroll\n          for (int r = 0; r < YR; ++r) {\n            const float4 u = __ldcg(reinterpret_cast<const float4*>(P.yacc + (q * YR + r) * 4096 + (tid + 256 * k) * 4));\n            y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;\n          }\n        }\n        v[gq][4 * k] = y.x * gsc * wv[k].x; v[gq][4 * k + 1] = y.y * gsc * wv[k].y;\n        v[gq][4 * k + 2] = y.z * gsc * wv[k].z; v[gq][4 * k + 3] = y.w * gsc * wv[k].w;\n#pragma unroll\n        for (int i = 0; i < 4; ++i) ss[gq] += v[gq][4 * k + i] * v[gq][4 * k + i];\n      }\n    }\n    if (rnd == 0) TR1(11);\n#pragma unroll\n    for (int gq = 0; gq < 4; ++gq)\n      if (q0 + gq < ne)\n#pragma unroll\n        for (int r = 0; r < YR; ++r)\n#pragma unroll\n          for (int k = 0; k < 4; ++k)\n            __stcg(reinterpret_cast<float4*>(P.yacc + ((q0 + gq) * YR + r) * 4096 + (tid + 256 * k) * 4), make_float4(0.f, 0.f, 0.f, 0.f));\n#pragma unroll\n    for (int s2 = 16; s2 > 0; s2 >>= 1)\n#pragma unroll\n      for (int gq = 0; gq < 4; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);\n    if (lane == 0)\n#pragma unroll\n      for (int gq = 0; gq < 4; ++gq) rsum[(rnd & 1) * 32 + warp * 4 + gq] = ss[gq];\n    consumer_sync();\n    if (rnd == 0) TR1(12);\n#pragma unroll\n    for (int gq = 0; gq < 4; ++gq) {\n      const int q = q0 + gq;\n      if (q < ne) {\n        float tot = 0.f;\n#pragma unroll\n        for (int w = 0; w < 8; ++w) tot += rsum[(rnd & 1) * 32 + w * 4 + gq];\n        const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * cw[q];\n#pragma unroll\n        for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];\n      }\n    }\n  }\n#pragma unroll\n  for (int k = 0; k < 4; ++k) {\n    const int n = (tid + 256 * k) * 4;\n    const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);\n    const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);\n    *reinterpret_cast<uint2*>(P.out + n) = make_uint2(lo, hi);\n  }\n  if (tid == 0) *P.ctr = 0;  // for the next call (ordered before it by the kernel boundary)\n  TR1(15);\n}\nextern "C" __global__ void __launch_bounds__(288, 1) moe1_3(Params1 p) { moe1_body<3>(p); }\nextern "C" __global__ void __launch_bounds__(288, 1) moe1_4(Params1 p) { moe1_body<4>(p); }\nextern "C" __global__ void __launch_bounds__(288, 1) moe1_5(Params1 p) { moe1_body<5>(p); }\n\nextern "C" __global__ void __launch_bounds__(256) moe_bucket(Params P) {\n  __shared__ int hist[32], base[32];\n  pdl_wait();\n  pdl_launch();\n  const int tid = threadIdx.x, t = blockIdx.x * 256 + tid;\n  if (tid < 32) hist[tid] = 0;\n  __syncthreads();\n  int ev[8], lp[8];\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    ev[j] = -1; lp[j] = 0;\n    if (t < P.M) {\n      const int e = P.ids[t * 8 + j] - P.local_start;\n      if ((unsigned)e < 32u) { ev[j] = e; lp[j] = atomicAdd(&hist[e], 1); }\n    }\n  }\n  __syncthreads();\n  if (tid < 32 && hist[tid] > 0) base[tid] = atomicAdd(P.cur + tid, hist[tid]);\n  __syncthreads();\n  if (t < P.M) {\n#pragma unroll\n    for (int j = 0; j < 8; ++j) {\n      int pos = -1;\n      if (ev[j] >= 0) { pos = base[ev[j]] + lp[j]; P.bkt[ev[j] * P.M + pos] = (u16)t; }\n      P.spos[t * 8 + j] = pos;\n    }\n  }\n}\n\nextern "C" __global__ void __launch_bounds__(256) moe_bucket_pg(Params P) {\n  __shared__ __align__(16) u16 srow[4096];\n  __shared__ int sh_slot[8], sh_ri[8];\n  pdl_wait();\n  pdl_launch();\n  const int t = blockIdx.x, tid = threadIdx.x;\n  const uint4* xr = reinterpret_cast<const uint4*>(P.x + (size_t)t * 4096);\n  reinterpret_cast<uint4*>(srow)[tid] = xr[tid];\n  reinterpret_cast<uint4*>(srow)[tid + 256] = xr[tid + 256];\n  if (tid < 8) {\n    const int e = P.ids[t * 8 + tid] - P.local_start;\n    int pos = -1, sl = -1;\n    if ((unsigned)e < 32u) {\n      pos = atomicAdd(P.cur + e, 1);\n      P.bkt[e * P.M + pos] = (u16)t;\n      sl = pg_slot(P.tslot, P.nslot, e, pos, P.kmax);\n    }\n    P.spos[t * 8 + tid] = pos;\n    sh_slot[tid] = sl; sh_ri[tid] = pos & 127;\n  }\n  __syncthreads();\n#pragma unroll 1\n  for (int j = 0; j < 8; ++j)\n    if (sh_slot[j] >= 0) pg_store_row(srow, reinterpret_cast<unsigned char*>(P.xs) + (size_t)sh_slot[j] * PG_SLOT_BYTES, sh_ri[j], tid);\n}\n\nDEVI void pdl_entry() {\n#ifdef MOE_PDL\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n}\n#define INST(RW, NT, KS2, NS, MW) \\\n  extern "C" __global__ void __launch_bounds__(256, 3) gather_##RW##_##NT##_##KS2##_##NS##_##MW(Params p) { pdl_entry(); external_gather<RW, NT, MW>(p); } \\\n  extern "C" __global__ void __launch_bounds__(384, 1) moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p) { \\\n    moe_body<RW, NT, KS2, NS, MW>(p); \\\n  }\n\n'

def _has_wg(rw, nt):
    return rw == 8 and nt >= 8

def _stage_bytes(rw, nt):
    kw = 8 // rw
    rgs = 2 * rw
    wb, sb = (rgs * 2048 * kw, rgs * 256 * kw)
    xb = 8 * nt * (256 * kw * 2 + 16)
    if _has_wg(rw, nt):
        sdk = 2 * (wb + sb) + 8 * 32 * 128 if kw == 1 else 0
        return (max(wb + sb + max(xb, 8 * nt * 512), kw * min(8 * nt, 64) * (32 * rw + 4) * 4, sdk) + 1023) // 1024 * 1024
    return (wb + sb + xb + 127) // 128 * 128

def _smem_bytes(rw, nt, ns, mw):
    kw = 8 // rw
    t = 8 * nt
    maxp = mw * 32 * 8
    maxt = 32 + maxp // t
    route = (32 * mw * 8 + maxt * 16 + maxp * 3 + 127) // 128 * 128
    red = (kw - 1) * rw * 1024 * nt
    return 2048 + ns * _stage_bytes(rw, nt)
BUCKETS = [(1, (2, 1, 1)), (16, (4, 1, 1)), (32, (8, 4, 2)), (128, (8, 4, 1)), (MAX_M, (8, 16, 1))]

def _mw(M):
    m = 1 << (max(1, (M + 31) // 32) - 1).bit_length()
    if M > 128:
        m = 32 if m <= 32 else 128 if m <= 128 else 512
    return m

def _kernel_cfg(M):
    for bound, (rw, nt, ks2) in BUCKETS:
        if M <= bound:
            break
    mw = _mw(M)
    ns = NS_MAX
    while ns > 2 and _smem_bytes(rw, nt, ns, mw) > SMEM_MAX:
        ns -= 1
    return (rw, nt, ks2, ns, mw)

def _all_cfgs():
    out = set()
    for M in (1, 8, 16, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193, MAX_M):
        out.add(_kernel_cfg(M))
    return sorted(out)

class _Cuda:
    """NVRTC-compiled module and driver-API launches on torch's current stream."""

    def __init__(self, src):
        from cuda.bindings import driver, nvrtc
        self.driver = driver
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b'moe.cu', 0, [], [])
        self._check(err, 'nvrtcCreateProgram')
        major, minor = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=sm_{major}{minor}{('a' if major >= 9 else '')}".encode()
        opts = [arch, b'-std=c++17']
        err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b' ' * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError('NVRTC failed:\n' + log.decode(errors='replace'))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        self._check(err, 'nvrtcGetCUBINSize')
        cubin = b' ' * size
        err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
        self._check(err, 'nvrtcGetCUBIN')
        err, self.module = driver.cuModuleLoadData(cubin)
        self._check(err, 'cuModuleLoadData')
        self.funcs = {}

    @staticmethod
    def _check(err, what):
        if int(err) != 0:
            raise RuntimeError(f'{what} failed: {err}')

    def func(self, name, smem=0):
        if name not in self.funcs:
            d = self.driver
            err, f = d.cuModuleGetFunction(self.module, name.encode())
            self._check(err, f'cuModuleGetFunction({name})')
            if smem > 48 * 1024:
                err, = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                self._check(err, 'cuFuncSetAttribute')
            self.funcs[name] = f
        return self.funcs[name]

    def launch(self, name, grid, block, smem, params, pdl=False):
        f = self.func(name, smem)
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        if pdl and PDL:
            d = self.driver
            cfg = d.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
            cfg.sharedMemBytes = smem
            cfg.hStream = stream
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            at.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [at]
            cfg.numAttrs = 1
            err, = d.cuLaunchKernelEx(cfg, f, ctypes.addressof(argv), 0)
        else:
            err, = self.driver.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
        self._check(err, f'launch {name}')

class _ParamsC(ctypes.Structure):
    _fields_ = [('x', ctypes.c_void_p), ('ids', ctypes.c_void_p), ('topk_w', ctypes.c_void_p), ('M', ctypes.c_int), ('local_start', ctypes.c_int), ('w13', ctypes.c_void_p), ('s13', ctypes.c_void_p), ('gs13', ctypes.c_void_p), ('w2', ctypes.c_void_p), ('s2', ctypes.c_void_p), ('gs2', ctypes.c_void_p), ('nw1', ctypes.c_void_p), ('inter', ctypes.c_void_p), ('ypart', ctypes.c_void_p), ('out', ctypes.c_void_p), ('ctr', ctypes.c_void_p), ('pmax', ctypes.c_int), ('xs', ctypes.c_void_p), ('ssq', ctypes.c_void_p), ('tmap', ctypes.c_void_p), ('yh', ctypes.c_void_p), ('routes', ctypes.c_void_p), ('route_sms', ctypes.c_int), ('prenorm', ctypes.c_void_p), ('cur', ctypes.c_void_p), ('bkt', ctypes.c_void_p), ('spos', ctypes.c_void_p), ('tslot', ctypes.c_void_p), ('nslot', ctypes.c_void_p), ('kmax', ctypes.c_int), ('pg', ctypes.c_int), ('xmap', ctypes.c_void_p)]
NATIVE_FINISH_CUDA = False
GATHER_MIN_NT = 4
PDL = True
PG = True
COMBINE_IN = False
KSX8 = 1

def _ksx(rw, nt, ks2):
    return (KSX8 if nt >= 8 else 4) if rw == 8 else ks2

class _FinParamsC(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ('ids', 'tw', 'nw', 'routes', 'yh', 'ypart', 'out')] + [(n, ctypes.c_int) for n in ('M', 'mw', 'pmax', 'ks2', 'ksx', 'local_start')] + [('spos', ctypes.c_void_p)]

class _Params1C(ctypes.Structure):
    _fields_ = [('x', ctypes.c_void_p), ('ids', ctypes.c_void_p), ('topk_w', ctypes.c_void_p), ('gs13', ctypes.c_void_p), ('gs2', ctypes.c_void_p), ('nw1', ctypes.c_void_p), ('w2f', ctypes.c_void_p), ('s2f', ctypes.c_void_p), ('out', ctypes.c_void_p), ('ctr', ctypes.c_void_p), ('yacc', ctypes.c_void_p), ('tmap', ctypes.c_void_p), ('local_start', ctypes.c_int), ('trc', ctypes.c_void_p), ('w13', ctypes.c_void_p), ('s13', ctypes.c_void_p)]
NS1 = 5
SMEM1 = 18432 + NS1 * 36864
_POS = [[(15, 8, 7, 6), (31, 24, 23, 22)], [(11, 4, 3, 2), (27, 20, 19, 18)], [(5, 30, 29, 28), (21, 14, 13, 12)], [(9, 26, 1, 0), (25, 10, 17, 16)]]
STSM1 = True

def _gate_up_rows_b(device):
    """MOE_STSM1 row order: repacked row 256 rb + 16 j + r computes intermediate I = 128 rb + mu(8 j + (r % 8)),
    mu(8 j + g) = 64 (j >> 3) + 16 (g >> 1) + 2 (j & 7) + (g & 1); gate rows for r < 8, up rows (4096 + I) after."""
    jg = torch.arange(512, device=device).view(512, 1)
    r = torch.arange(16, device=device).view(1, 16)
    rb, j, g = (jg >> 4, jg & 15, r & 7)
    inter = 128 * rb + 64 * (j >> 3) + 16 * (g >> 1) + 2 * (j & 7) + (g & 1)
    return torch.where(r < 8, inter, 4096 + inter).flatten()

def _gate_up_rows(device):
    """Row order of the repacked w13: group j = gate rows 8j..8j+7, then up rows 8j..8j+7."""
    j = torch.arange(512, device=device).view(512, 1)
    r = torch.arange(16, device=device).view(1, 16)
    return torch.where(r < 8, 8 * j + r, 4096 + 8 * j + (r - 8)).flatten()

def _repack(packed, sf, rows=None):
    """packed uint8 [R, 2048], sf fp8 [R, 256] -> (words int32 [R*512], scales uint8 [R*256])."""
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    if rows is not None:
        codes, sb = (codes[rows], sb[rows])
    c = codes.view(R // 16, 2, 8, 16, 4, 4, 4, 2, 2).permute(3, 0, 4, 2, 5, 6, 7, 1, 8)
    c = c.reshape(-1, 8).to(torch.int64)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        o, h = (v // 2, v % 2)
        sgn, m2, m1, m0 = _POS[o][h]
        cv = c[:, v]
        q |= (cv >> 3 & 1) << sgn
        q |= (cv >> 2 & 1) << m2
        q |= (cv >> 1 & 1) << m1
        q |= (cv & 1) << m0
    words = q.view(torch.int32).view(-1, 2)[:, 0].contiguous()
    s = sb.reshape(R // 16, 2, 8, 16, 4, 4).permute(3, 0, 2, 5, 4, 1).contiguous().flatten()
    return (words, s)

def _codes_to_words(c):
    """c int64 [..., 8] codes in (pairsel, rowhalf, h) order -> int32 words (bit positions _POS)."""
    c = c.reshape(-1, 8)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        o, h = (v // 2, v % 2)
        sgn, m2, m1, m0 = _POS[o][h]
        cv = c[:, v]
        q |= (cv >> 3 & 1) << sgn
        q |= (cv >> 2 & 1) << m2
        q |= (cv >> 1 & 1) << m1
        q |= (cv & 1) << m0
    return q.view(torch.int32).view(-1, 2)[:, 0].contiguous()

def _repack_w2_slices(packed, sf):
    """w2 of one expert for the one-token kernel: per 32-column slice j of the intermediate,
    [row-group pair rp 128][lane 32][rg % 2][k16 step 2] words in the mma's natural k order
    (k = 32 j + 16 s + 8 pairsel + 2 tig + h), and scales [rp][g][rg % 2][s][rowhalf]."""
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    c = codes.view(128, 2, 2, 8, 128, 2, 2, 4, 2).permute(4, 0, 3, 7, 1, 5, 6, 2, 8).to(torch.int64)
    words = _codes_to_words(c)
    sc = sb.reshape(128, 2, 2, 8, 128, 2).permute(4, 0, 3, 1, 5, 2).contiguous().flatten()
    return (words, sc)
_MOD = None
_FAST = False
PG_SRC = '\n#define PG_SLOT_BYTES 1048576  // one tile\'s block: 128 rows x 8 KB\n__device__ __forceinline__ int pg_slot(int* tslot, int* nslot, int e, int pos, int kmax) {\n  int* ts = tslot + e * kmax + (pos >> 7);\n  int sl;\n  if ((pos & 127) == 0) {\n    sl = atomicAdd(nslot, 1);\n    asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(ts), "r"(sl) : "memory");\n  } else {\n    do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(sl) : "l"(ts) : "memory"); } while (sl < 0);\n  }\n  return sl;\n}\ntemplate <int NTH = 256>\n__device__ __forceinline__ void pg_store_row(const unsigned short* srow, unsigned char* dtile, int ri, int tid) {\n  unsigned char* drow = dtile + (size_t)ri * 8192;\n#pragma unroll\n  for (int h = 0; h < 512 / NTH; ++h) {\n    const int ch = tid + NTH * h, c64 = ch >> 3, pc = ch & 7, lc = pc;\n    unsigned int v[4];\n#pragma unroll\n    for (int e2 = 0; e2 < 4; ++e2) {\n      const int qp = lc * 8 + e2 * 2, jj = qp >> 4, pp = qp & 15;\n      const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);\n      v[e2] = *reinterpret_cast<const unsigned int*>(srow + k);\n    }\n    *reinterpret_cast<uint4*>(drow + c64 * 128 + pc * 16) = make_uint4(v[0], v[1], v[2], v[3]);\n  }\n}\n\n#define PPG_SLOT_BYTES 2097152\n__device__ __forceinline__ int ppg_slot(int* table,int* nslot,int e,int pos,int kmax) {\n  int* p=table+e*kmax+(pos>>8); int slot;\n  if ((pos&255)==0) {\n    slot=atomicAdd(nslot,1);\n    asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p),"r"(slot) : "memory");\n  } else {\n    do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(slot) : "l"(p) : "memory"); } while(slot<0);\n  }\n  return slot;\n}\ntemplate<int NTH=256>\n__device__ __forceinline__ void ppg_store_route(const unsigned short* row,unsigned char* slots,\n                                              int slot,int ri,int tid,int kmax) {\n  if(kmax>=0) {\n    pg_store_row<NTH>(row,slots+(size_t)slot*PG_SLOT_BYTES,ri,tid);\n    return;\n  }\n  unsigned char* base=slots+(size_t)slot*PPG_SLOT_BYTES;\n#pragma unroll\n  for(int j=tid;j<512;j+=NTH) {\n    const int k64=j>>3,ch=j&7;\n    *reinterpret_cast<uint4*>(base+((size_t)k64*256+ri)*128+((ch^(ri&7))<<4))=\n        *reinterpret_cast<const uint4*>(row+k64*64+ch*8);\n  }\n}\n'
PG_KMAX = (MAX_M + 127) // 128

def _pg_cfg(M):
    """Large prefill (the T = 128 wgmma build past the fused-router range) takes pre-gathered
    activations: there the gather kernel's traffic costs more than the router's slot writes. (At
    753 / 3012 the in-kernel or external gather overlaps the first weight streams and wins.)"""
    rw, nt, ks2, ns, mw = _kernel_cfg(M)
    return PG and PG_MIN_M < M <= MAX_M and (rw == 8) and (nt == 16)
PG_SLOTS = NLOCAL + (MAX_M * TOPK + 127) // 128
PG_MIN_M = 2048

def _pg_maps(xs):
    """Tensor maps over the slots' rows ([slot * 128 + row][4096] BF16, 64-k chunks): boxes of 64 k x
    32 / 64 / 128 rows, 128B-swizzled into the wgmma activation layout."""
    from cuda.bindings import driver as d
    import struct
    maps = []
    for rows in (32, 64, 128):
        err, tm = d.cuTensorMapEncodeTiled(d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, d.cuuint32_t(3), xs.data_ptr(), [d.cuuint64_t(v) for v in (64, PG_SLOTS * 128, 64)], [d.cuuint64_t(v) for v in (8192, 128)], [d.cuuint32_t(v) for v in (64, rows, 1)], [d.cuuint32_t(1)] * 3, d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, d.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B, d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        if int(err) != 0:
            raise RuntimeError(f'cuTensorMapEncodeTiled (pg) failed: {err}')
        maps.append(b''.join((struct.pack('<Q', int(v)) for v in tm.opaque)))
    return torch.frombuffer(bytearray(b''.join(maps)), dtype=torch.uint8).to(xs.device)

def _module(fast_scales=False):
    global _MOD
    if _MOD is None:
        src = ('#define MOE_STSM\n#define MOE_STSM1\n' if STSM1 else '') + ('#define MOE_FAST_SCALES\n' if fast_scales else '') + f'#define MOE_KSX8 {KSX8}\n' + ('#define MOE_PDL\n' if PDL else '') + ('#define MOE_COMBINE_IN\n' if COMBINE_IN else '') + CUDA_SRC
        src += ''.join((f'INST({rw}, {nt}, {ks2}, {ns}, {mw})\n' for rw, nt, ks2, ns, mw in _all_cfgs()))
        _MOD = _Cuda(src.replace('//@@PG_SRC@@', PG_SRC))
    return _MOD

def _fast_scales_ok(*scales):
    """True when every scale byte is 0 or a positive normal E4M3 below NaN (0x08..0x7E)."""
    for sc in scales:
        b = sc.view(torch.uint8)
        if not bool(((b >= 8) & (b <= 126) | (b == 0)).all()):
            return False
    return True

def _tensor_maps(w13, s13, w2, s2):
    """Per row-warp count RW: tiled tensor maps (w13, s13, w2, s2) whose box is one stage's weights
    (RGS = 2 RW row groups x KW = 8 / RW k chunks of 2 KB) or scales (256 B blocks), [4][128] bytes."""
    from cuda.bindings import driver as d
    import struct
    out = {}
    for rw in (2, 4, 8):
        rgs, kw = (2 * rw, 8 // rw)
        maps = []
        for t, nrg, blk in ((w13, 512, 2048), (s13, 512, 256), (w2, 256, 2048), (s2, 256, 256)):
            err, tm = d.cuTensorMapEncodeTiled(d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64, d.cuuint32_t(4), t.data_ptr(), [d.cuuint64_t(v) for v in (blk // 8, nrg, 16, t.shape[0])], [d.cuuint64_t(v) for v in (blk, nrg * blk, 16 * nrg * blk)], [d.cuuint32_t(v) for v in (blk // 8, rgs, kw, 1)], [d.cuuint32_t(1)] * 4, d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE, d.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B, d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
            if int(err) != 0:
                raise RuntimeError(f'cuTensorMapEncodeTiled failed: {err}')
            maps.append(b''.join((struct.pack('<Q', int(v)) for v in tm.opaque)))
        out[rw] = b''.join(maps)
    order = sorted(out)
    buf = torch.frombuffer(bytearray(b''.join((out[rw] for rw in order))), dtype=torch.uint8).to(w13.device)
    return (buf, {rw: i * 512 for i, rw in enumerate(order)})

def _name(cfg):
    return 'moe_' + '_'.join((str(v) for v in cfg))

def _native_expert_prepare(weights):
    dev = weights['w13'].device
    start, count = (0, NLOCAL)
    rows13 = _gate_up_rows(dev)
    w13p = torch.empty((count, 8192 * 512), dtype=torch.int32, device=dev)
    s13p = torch.empty((count, 8192 * 256), dtype=torch.uint8, device=dev)
    w2p = torch.empty((count, 4096 * 512), dtype=torch.int32, device=dev)
    s2p = torch.empty((count, 4096 * 256), dtype=torch.uint8, device=dev)
    for e in range(count):
        w13p[e], s13p[e] = _repack(weights['w13'][start + e], weights['w13_sf'][start + e], rows13)
        w2p[e], s2p[e] = _repack(weights['w2'][start + e], weights['w2_sf'][start + e])
    w13b = s13b = None
    if STSM1:
        rows13b = _gate_up_rows_b(dev)
        w13b = torch.empty_like(w13p)
        s13b = torch.empty_like(s13p)
        for e in range(count):
            w13b[e], s13b[e] = _repack(weights['w13'][start + e], weights['w13_sf'][start + e], rows13b)
    tmaps, tmap_off = _tensor_maps(w13p, s13p, w2p, s2p)
    tmaps_b = _tensor_maps(w13b, s13b, w2p, s2p)[0] if STSM1 else None
    w2f = torch.empty((count, 4096 * 512), dtype=torch.int32, device=dev)
    s2f = torch.empty((count, 4096 * 256), dtype=torch.uint8, device=dev)
    for e in range(count):
        w2f[e], s2f[e] = _repack_w2_slices(weights['w2'][start + e], weights['w2_sf'][start + e])
    fast = _fast_scales_ok(s13p, s2p)
    global _FAST
    _FAST = fast
    mod = _module(fast)
    for cfg in _all_cfgs():
        mod.func(_name(cfg), _smem_bytes(*cfg[:2], cfg[3], cfg[4]))
        if cfg[4] >= 128:
            mod.func(_name(cfg).replace('moe_', 'gather_', 1))
    mod.func('moe_bucket')
    mod.func('moe_bucket_pg')
    mod.func('moe_finish')
    mod.func(f'moe1_{NS1}', 18432 + NS1 * 36864)
    torch.cuda.synchronize()
    xs_pg = torch.empty((PG_SLOTS * 128, 4096), dtype=torch.bfloat16, device=dev) if PG else None
    return {'start': start, 'count': count, 'sms': torch.cuda.get_device_properties(dev).multi_processor_count, 'tmaps_b': tmaps_b, 'w13b': w13b, 's13b': s13b, 'w13': w13p, 's13': s13p, 'gs13': weights['w13_gs'][start:start + count].float().contiguous(), 'w2': w2p, 's2': s2p, 'gs2': weights['w2_gs'][start:start + count].float().contiguous(), 'nw1': (1.0 + weights['post_norm_w'].float()).contiguous(), 'ctr': torch.zeros(CTR_WORDS, dtype=torch.int32, device=dev), 'cur': torch.zeros(32, dtype=torch.int32, device=dev), 'bkt': torch.empty(32 * MAX_M, dtype=torch.int16, device=dev), 'spos': torch.empty(MAX_M * TOPK, dtype=torch.int32, device=dev), 'tslot': torch.full((32 * PG_KMAX,), -1, dtype=torch.int32, device=dev), 'nslot': torch.zeros(4, dtype=torch.int32, device=dev), 'xs_pg': xs_pg, 'xmap': _pg_maps(xs_pg) if xs_pg is not None else None, 'tmaps': tmaps, 'tmap_off': tmap_off, 'w2f': w2f, 's2f': s2f, 'yacc': torch.zeros(8 * 8 * 4096, dtype=torch.float32, device=dev), 'ctr1': torch.zeros(4, dtype=torch.int32, device=dev), 'trc': torch.zeros(160 * 16, dtype=torch.int32, device=dev), 'raw': weights, 'prenorm': (weights['pre_norm_w'] + 1.0).contiguous() if 'pre_norm_w' in weights else None}

def _torch_path(data, state):
    """Batches past MAX_M: the computation in plain PyTorch, one expert at a time."""
    from nvfp4 import dequantize
    w = state['raw']
    x = data['hidden_states']
    ids = data['topk_ids'].long() - state['start']
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    nw1 = state['nw1']
    for e in range(state['count']):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        ge = state['start'] + e
        h = x[tok].float() @ dequantize(w['w13'][ge], w['w13_sf'][ge], w['w13_gs'][ge]).T
        inter = (torch.nn.functional.silu(h[:, :I]) * h[:, I:]).to(torch.bfloat16).float()
        y = inter @ dequantize(w['w2'][ge], w['w2_sf'][ge], w['w2_gs'][ge]).T * nw1
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-08)
        out.index_add_(0, tok, y * data['topk_weights'][tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)
try:
    from triton.language.extra.cuda import gdc_wait as _gdc_wait
except Exception:
    _gdc_wait = None

@triton.jit
def _native_finish(IDS, TW, NW, ROUTES, YH, YPART, OUT, SPOS, MW: tl.constexpr, PMAX: tl.constexpr, KS2: tl.constexpr, KSX: tl.constexpr, LOCAL_START: tl.constexpr, PDLW: tl.constexpr):
    if PDLW:
        _gdc_wait()
    token = tl.program_id(0)
    dims = tl.arange(0, 4096)
    norm_weight = tl.load(NW + dims)
    psplit = tl.load(ROUTES.to(tl.pointer_type(tl.int32)) + 5)
    acc = tl.full((4096,), 0, tl.float32)
    for slot in range(8):
        expert = tl.load(IDS + token * 8 + slot) - LOCAL_START
        if (expert >= 0) & (expert < 32):
            offset = tl.load((ROUTES + 192).to(tl.pointer_type(tl.int32)) + expert)
            pair = offset + tl.load(SPOS + token * 8 + slot)
            parts = tl.where(pair >= psplit, KSX, KS2)
            if parts == 1:
                y = tl.load(YH + pair * 4096 + dims).to(tl.float32)
            else:
                y = tl.full((4096,), 0, tl.float32)
                for part in range(max(KS2, KSX)):
                    if part < parts:
                        y += tl.load(YPART + (part * PMAX + pair) * 4096 + dims)
            value = y * norm_weight
            inv = tl.rsqrt(tl.sum(value * value, 0) * (1.0 / 4096) + 1e-08)
            weight = tl.load(TW + token * 8 + slot)
            acc += value * (inv * weight)
    tl.store(OUT + token * 4096 + dims, acc)

@triton.jit
def _native_finish_v(IDS, TW, NW, ROUTES, YH, OUT, SPOS, LOCAL_START: tl.constexpr, PDLW: tl.constexpr):
    """The finish for whole-k down outputs: a token's 8 slots at once (every local route's row
    loads in parallel), the post-expert norm of each, weighted and summed."""
    if PDLW:
        _gdc_wait()
    token = tl.program_id(0)
    sl = tl.arange(0, 8)
    e = tl.load(IDS + token * 8 + sl) - LOCAL_START
    loc = (e >= 0) & (e < 32)
    off = tl.load((ROUTES + 192).to(tl.pointer_type(tl.int32)) + tl.where(loc, e, 0), mask=loc, other=0)
    pair = (off + tl.load(SPOS + token * 8 + sl, mask=loc, other=0)).to(tl.int64)
    w = tl.load(TW + token * 8 + sl, mask=loc, other=0.0)
    dims = tl.arange(0, 4096)
    y = tl.load(YH + pair[:, None] * 4096 + dims[None, :], mask=loc[:, None], other=0.0).to(tl.float32)
    v = y * tl.load(NW + dims)[None, :]
    inv = tl.rsqrt(tl.sum(v * v, 1) * (1.0 / 4096) + 1e-08) * w
    tl.store(OUT + token * 4096 + dims, tl.sum(v * inv[:, None], 0))
FINISH_V = False
FINISH_V_WARPS = 16

def _native_expert_kernel(data, state):
    cfg = data['config']
    x = data['hidden_states'].contiguous()
    M = x.shape[0]
    prenorm = None
    if data.get('prenorm'):
        if state['prenorm'] is not None and M <= MAX_M and (M > 1) and (_kernel_cfg(M)[1] >= GATHER_MIN_NT):
            prenorm = state['prenorm']
        else:
            x = F.rms_norm(x, (x.shape[1],), state['prenorm'], 1e-05).to(x.dtype)
            data = dict(data, hidden_states=x)
    if M > MAX_M or cfg['local_start'] != state['start'] or cfg['local_count'] != state['count']:
        if data.get('bucketed'):
            state['cur'].zero_()
            state['tslot'].fill_(-1)
            state['nslot'].zero_()
        return _torch_path(data, state)
    ids = data['topk_ids'].to(torch.int32).contiguous()
    tw = data['topk_weights'].to(torch.float32).contiguous()
    if M == 1 and ONE_TOKEN:
        if data.get('bucketed'):
            state['cur'].zero_()
            state['tslot'].fill_(-1)
            state['nslot'].zero_()
        out = torch.empty((1, H), dtype=torch.bfloat16, device=x.device)
        p1 = _Params1C(x.data_ptr(), ids.data_ptr(), tw.data_ptr(), state['gs13'].data_ptr(), state['gs2'].data_ptr(), state['nw1'].data_ptr(), state['w2f'].data_ptr(), state['s2f'].data_ptr(), out.data_ptr(), state['ctr1'].data_ptr(), state['yacc'].data_ptr(), state['tmaps'].data_ptr() + state['tmap_off'][2], state['start'], state['trc'].data_ptr(), state['w13'].data_ptr(), state['s13'].data_ptr())
        _module().launch(f'moe1_{NS1}', state['sms'], 288, 18432 + NS1 * 36864, p1)
        return out
    kc = _kernel_cfg(M)
    rw, nt, ks2, ns, mw = kc
    pmax = M * TOPK
    dev = x.device
    T = 8 * nt
    xp = 256 * (8 // rw) * 2 + 16
    tiles_max = NLOCAL + (pmax + T - 1) // T
    inter = torch.empty(tiles_max * (16 // (8 // rw)) * T * xp // 2, dtype=torch.bfloat16, device=dev)
    pg = _pg_cfg(M) and (not prenorm) and (not data.get('bucketed') or data.get('pg_xs') is not None)
    if pg:
        assert 16 // (8 // rw) * T * xp == 1081344
        xs = state['xs_pg']
    else:
        xs = torch.empty_like(inter) if nt >= 4 else inter
    ypart = torch.empty((max(ks2, _ksx(rw, nt, ks2)), pmax, H), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    ssq = torch.empty(pmax * 64, dtype=torch.float32, device=dev)
    yh = torch.empty((pmax, H), dtype=torch.bfloat16, device=dev)
    routes = torch.empty(512, dtype=torch.uint8, device=dev)
    p = _ParamsC(x.data_ptr(), ids.data_ptr(), tw.data_ptr(), M, state['start'], (state['w13b'] if STSM1 and _has_wg(rw, nt) else state['w13']).data_ptr(), (state['s13b'] if STSM1 and _has_wg(rw, nt) else state['s13']).data_ptr(), state['gs13'].data_ptr(), state['w2'].data_ptr(), state['s2'].data_ptr(), state['gs2'].data_ptr(), state['nw1'].data_ptr(), inter.data_ptr(), ypart.data_ptr(), out.data_ptr(), state['ctr'].data_ptr(), pmax, xs.data_ptr(), ssq.data_ptr(), (state['tmaps_b'] if STSM1 and _has_wg(rw, nt) else state['tmaps']).data_ptr() + state['tmap_off'][rw], yh.data_ptr(), routes.data_ptr(), state['sms'], prenorm.data_ptr() if prenorm is not None else None, state['cur'].data_ptr(), state['bkt'].data_ptr(), state['spos'].data_ptr(), state['tslot'].data_ptr(), state['nslot'].data_ptr(), PG_KMAX, int(pg), state['xmap'].data_ptr() if state.get('xmap') is not None else 0)
    if not data.get('bucketed'):
        if pg:
            _module().launch('moe_bucket_pg', M, 256, 0, p, pdl=True)
        else:
            _module().launch('moe_bucket', (M + 255) // 256, 256, 0, p, pdl=True)
    if nt >= 4 and mw >= 128 and (not pg):
        _module().launch(_name(kc).replace('moe_', 'gather_', 1), state['sms'] * 4, 256, 0, p, pdl=True)
    _module().launch(_name(kc), state['sms'], 384, _smem_bytes(rw, nt, ns, mw), p, pdl=True)
    if COMBINE_IN:
        return out
    if NATIVE_FINISH_CUDA:
        fp = _FinParamsC(ids.data_ptr(), tw.data_ptr(), state['nw1'].data_ptr(), routes.data_ptr(), yh.data_ptr(), ypart.data_ptr(), out.data_ptr(), M, mw, pmax, ks2, _ksx(rw, nt, ks2), state['start'], state['spos'].data_ptr())
        _module().launch('moe_finish', M, 128, 0, fp, pdl=True)
    else:
        pdlf = PDL and _gdc_wait is not None
        if FINISH_V and ks2 == 1 and (_ksx(rw, nt, ks2) == 1):
            _native_finish_v[M,](ids, tw, state['nw1'], routes, yh, out, state['spos'], state['start'], pdlf, num_warps=FINISH_V_WARPS, **{'launch_pdl': True} if pdlf else {})
            return out
        _native_finish[M,](ids, tw, state['nw1'], routes, yh, ypart, out, state['spos'], mw, pmax, ks2, _ksx(rw, nt, ks2), state['start'], pdlf, num_warps=8, **{'launch_pdl': True} if pdlf else {})
    return out
'Native packed experts with per-call global routing and up to 16384 tokens per chunk.'

def _native_prepare_without_lt(weights):
    native_weights = {name: weights[name].clone() for name in ('w13', 'w13_sf', 'w13_gs', 'w2', 'w2_sf', 'w2_gs')}
    native_weights['post_norm_w'] = weights['post_expert_norm'].clone()
    native_weights['pre_norm_w'] = weights['pre_expert_norm'].clone()
    native = _native_expert_prepare(native_weights)
    state = _sglang_prepare(weights)
    state['native_experts'] = native
    return state

def _experts(x, topk_weights, topk_ids, state, prenorm=False, bucketed=False, pg_xs=None):
    """prenorm: x is the raw pooler output; the pre-expert norm runs inside the expert path.
    bucketed: the router kernel already bucketed the local routes (one chunk)."""
    outputs = []
    for first in range(0, x.shape[0], MAX_M):
        end = min(first + MAX_M, x.shape[0])
        data = {'hidden_states': x[first:end], 'topk_ids': topk_ids[first:end], 'topk_weights': topk_weights[first:end], 'prenorm': prenorm, 'bucketed': bucketed, 'pg_xs': pg_xs, 'config': {'local_start': 0, 'local_count': 32}}
        outputs.append(_native_expert_kernel(data, state['native_experts']))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
'cuBLASLt BF16 GEMM plans with FP32 computation and explicit algorithm selection.\n\nPlans contain shape metadata only. Algorithm bytes are obtained from the loaded\nlibrary; they are never transferred between cuBLAS versions.\n'
import ctypes as ct
import torch

class LtAlgo(ct.Structure):
    _fields_ = [('data', ct.c_uint64 * 8)]

class LtHeuristic(ct.Structure):
    _fields_ = [('algo', LtAlgo), ('workspaceSize', ct.c_size_t), ('state', ct.c_int), ('wavesCount', ct.c_float), ('reserved', ct.c_int * 4)]

class LtLibrary:

    def __init__(self):
        self.lib = None
        for name in ('libcublasLt.so.13', 'libcublasLt.so.12'):
            try:
                self.lib = ct.CDLL(name)
                break
            except OSError:
                continue
        if self.lib is None:
            raise RuntimeError('No loaded CUDA 12/13 cuBLASLt library found')
        v, i, s = (ct.c_void_p, ct.c_int, ct.c_size_t)
        signatures = {'cublasLtCreate': [v], 'cublasLtGetVersion': [], 'cublasLtMatmulDescCreate': [v, i, i], 'cublasLtMatmulDescSetAttribute': [v, i, v, s], 'cublasLtMatrixLayoutCreate': [v, i, ct.c_uint64, ct.c_uint64, ct.c_int64], 'cublasLtMatmulPreferenceCreate': [v], 'cublasLtMatmulPreferenceSetAttribute': [v, i, v, s], 'cublasLtMatmulAlgoGetHeuristic': [v, v, v, v, v, v, v, i, v, v], 'cublasLtMatmulAlgoConfigGetAttribute': [v, i, v, s, v], 'cublasLtMatmul': [v] * 14 + [s, v]}
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = s if name == 'cublasLtGetVersion' else i
        self.handle = v()
        self.check(self.lib.cublasLtCreate(ct.byref(self.handle)), 'create')
        self.version = self.lib.cublasLtGetVersion()

    @staticmethod
    def check(status, operation):
        if status != 0:
            raise RuntimeError(f'cuBLASLt {operation}: status {status}')

class LtMatmul:

    def __init__(self, library, m, n, k, workspace, *, weight_transposed=False, count=32):
        self.library, self.workspace = (library, workspace)
        self.m, self.n, self.k = (m, n, k)
        self.weight_transposed = weight_transposed
        lib, check = (library.lib, library.check)
        self.desc, self.a, self.b, self.c, self.pref = [ct.c_void_p() for _ in range(5)]
        check(lib.cublasLtMatmulDescCreate(ct.byref(self.desc), 68, 0), 'descriptor')
        trans_a = ct.c_int(0 if weight_transposed else 1)
        check(lib.cublasLtMatmulDescSetAttribute(self.desc, 3, ct.byref(trans_a), ct.sizeof(trans_a)), 'transpose A')
        ar, ac = (n, k) if weight_transposed else (k, n)
        check(lib.cublasLtMatrixLayoutCreate(ct.byref(self.a), 14, ar, ac, ar), 'A layout')
        check(lib.cublasLtMatrixLayoutCreate(ct.byref(self.b), 14, k, m, k), 'B layout')
        check(lib.cublasLtMatrixLayoutCreate(ct.byref(self.c), 14, n, m, n), 'C layout')
        check(lib.cublasLtMatmulPreferenceCreate(ct.byref(self.pref)), 'preference')
        size = ct.c_size_t(workspace.numel())
        check(lib.cublasLtMatmulPreferenceSetAttribute(self.pref, 1, ct.byref(size), ct.sizeof(size)), 'workspace preference')
        reduction_mask = ct.c_uint32(2)
        check(lib.cublasLtMatmulPreferenceSetAttribute(self.pref, 3, ct.byref(reduction_mask), ct.sizeof(reduction_mask)), 'reduction precision')
        results = (LtHeuristic * count)()
        returned = ct.c_int()
        check(lib.cublasLtMatmulAlgoGetHeuristic(library.handle, self.desc, self.a, self.b, self.c, self.c, self.pref, count, results, ct.byref(returned)), 'heuristics')
        self.algorithms = []
        self.info = []
        for j in range(returned.value):
            result = results[j]
            if result.state != 0 or result.workspaceSize > workspace.numel():
                continue
            algo = LtAlgo.from_buffer_copy(result.algo)
            attrs = {}
            for key, attr in [('id', 0), ('tile', 1), ('split_k', 2), ('reduction', 3), ('swizzle', 4), ('custom', 5), ('stages', 6)]:
                value, written = (ct.c_int(), ct.c_size_t())
                status = lib.cublasLtMatmulAlgoConfigGetAttribute(ct.byref(algo), attr, ct.byref(value), ct.sizeof(value), ct.byref(written))
                attrs[key] = value.value if status == 0 else None
            if attrs['reduction'] not in (0, 2):
                continue
            self.algorithms.append(algo)
            self.info.append(dict(heuristic_index=j, workspace_bytes=result.workspaceSize, waves=result.wavesCount, **attrs))
        if not self.algorithms:
            raise RuntimeError('No supported cuBLASLt algorithms')
        self.alpha, self.beta = (ct.c_float(1.0), ct.c_float(0.0))

    def run(self, x, weight, index=0):
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise TypeError('BF16 operands required')
        if not x.is_contiguous() or not weight.is_contiguous():
            raise ValueError('Contiguous operands required')
        out = torch.empty((self.m, self.n), device=x.device, dtype=torch.bfloat16)
        status = self.library.lib.cublasLtMatmul(self.library.handle, self.desc, ct.byref(self.alpha), weight.data_ptr(), self.a, x.data_ptr(), self.b, ct.byref(self.beta), out.data_ptr(), self.c, out.data_ptr(), self.c, ct.byref(self.algorithms[index]), self.workspace.data_ptr(), self.workspace.numel(), torch.cuda.current_stream(x.device).cuda_stream)
        self.library.check(status, 'matmul')
        return out
'Measured large-prefill cuBLASLt choices, using algorithms from the loaded library.'
_PREFILL_LT_PLANS = {}

def prepare(weights):
    state = _native_prepare_without_lt(weights)
    library = LtLibrary()
    workspace = torch.empty(64 * 1024 * 1024, device=weights['pooler'].device, dtype=torch.uint8)
    plans = {}
    for name, tile, custom in (('pooler', 23, 4), ('unpooler', 201, 2)):
        weight = state['dense'][name]
        n, k = weight.shape
        plan = LtMatmul(library, 16384, n, k, workspace, count=32)
        matches = [i for i, info in enumerate(plan.info) if info['id'] == 66 and info['tile'] == tile and (info['custom'] == custom) and (info['split_k'] == 1) and (info['reduction'] == 0) and (info['swizzle'] == 0) and (info['stages'] == 35)]
        if matches:
            plans[16384, n, k, weight.data_ptr()] = (plan, matches[0])
    _PREFILL_LT_PLANS.update(plans)
    state['prefill_lt_plans'] = plans
    state['prefill_lt_library'] = library
    state['prefill_lt_workspace'] = workspace
    return state

def _layer_dense(x, w):
    selected = _PREFILL_LT_PLANS.get((x.shape[0], w.shape[0], x.shape[1], w.data_ptr()))
    if selected is not None and x.is_contiguous() and w.is_contiguous():
        plan, index = selected
        return plan.run(x, w, index)
    return _native_layer_dense_without_lt(x, w)
"Dense path: measured cuBLASLt algorithms per scored shape, and for up to 4096 tokens the router\nfolded into the pooler GEMM (one FP32-output GEMM over [pooler; router_hi; router_lo]) with the\npre-expert RMSNorm and the router's hi + lo sum in one pass over its output."
import ctypes as _ct

class _DAlgo(_ct.Structure):
    _fields_ = [('data', _ct.c_uint64 * 8)]

class _DHeur(_ct.Structure):
    _fields_ = [('algo', _DAlgo), ('ws', _ct.c_size_t), ('state', _ct.c_int), ('waves', _ct.c_float), ('r', _ct.c_int * 4)]

class DenseLt:
    """out[m, n] (+)= x[m, k] @ W^T (W [n, k] BF16), FP32 accumulation, BF16 or FP32 output."""

    def __init__(self, library, m, n, k, workspace, out32=False, beta=0.0, count=64, sm_count=0):
        lib = library.lib
        self.library, self.ws, self.m, self.n, self.k, self.out32 = (library, workspace, m, n, k, out32)
        self.desc, self.a, self.b, self.c, self.pref = [_ct.c_void_p() for _ in range(5)]
        library.check(lib.cublasLtMatmulDescCreate(_ct.byref(self.desc), 68, 0), 'descriptor')
        if sm_count:
            smc = _ct.c_int(sm_count)
            lib.cublasLtMatmulDescSetAttribute(self.desc, 15, _ct.byref(smc), _ct.sizeof(smc))
        ta = _ct.c_int(1)
        lib.cublasLtMatmulDescSetAttribute(self.desc, 3, _ct.byref(ta), _ct.sizeof(ta))
        library.check(lib.cublasLtMatrixLayoutCreate(_ct.byref(self.a), 14, k, n, k), 'A layout')
        library.check(lib.cublasLtMatrixLayoutCreate(_ct.byref(self.b), 14, k, m, k), 'B layout')
        library.check(lib.cublasLtMatrixLayoutCreate(_ct.byref(self.c), 0 if out32 else 14, n, m, n), 'C layout')
        lib.cublasLtMatmulPreferenceCreate(_ct.byref(self.pref))
        size = _ct.c_size_t(workspace.numel())
        lib.cublasLtMatmulPreferenceSetAttribute(self.pref, 1, _ct.byref(size), _ct.sizeof(size))
        red = _ct.c_uint32(2)
        lib.cublasLtMatmulPreferenceSetAttribute(self.pref, 3, _ct.byref(red), _ct.sizeof(red))
        res = (_DHeur * count)()
        got = _ct.c_int()
        library.check(lib.cublasLtMatmulAlgoGetHeuristic(library.handle, self.desc, self.a, self.b, self.c, self.c, self.pref, count, res, _ct.byref(got)), 'heuristics')
        self.algorithms, self.info = ([], [])
        for j in range(got.value):
            r = res[j]
            if r.state != 0 or r.ws > workspace.numel():
                continue
            algo = _DAlgo.from_buffer_copy(r.algo)
            attrs = {}
            for key, attr in [('id', 0), ('tile', 1), ('split_k', 2), ('reduction', 3), ('swizzle', 4), ('custom', 5), ('stages', 6)]:
                v, w_ = (_ct.c_int(), _ct.c_size_t())
                st = lib.cublasLtMatmulAlgoConfigGetAttribute(_ct.byref(algo), attr, _ct.byref(v), _ct.sizeof(v), _ct.byref(w_))
                attrs[key] = v.value if st == 0 else None
            if attrs['reduction'] not in (0, 2):
                continue
            self.algorithms.append(algo)
            self.info.append(attrs)
        if not self.algorithms:
            raise RuntimeError('no cuBLASLt algorithm')
        self.alpha, self.beta = (_ct.c_float(1.0), _ct.c_float(beta))

    def find(self, tile, custom):
        for i, a in enumerate(self.info):
            if a['id'] == 66 and a['tile'] == tile and (a['custom'] == custom) and (a['split_k'] == 1):
                return i
        return None

    def run(self, x, weight, index=0, out=None):
        if out is None:
            out = torch.empty((self.m, self.n), device=x.device, dtype=torch.float32 if self.out32 else torch.bfloat16)
        st = self.library.lib.cublasLtMatmul(self.library.handle, self.desc, _ct.byref(self.alpha), weight.data_ptr(), self.a, x.data_ptr(), self.b, _ct.byref(self.beta), out.data_ptr(), self.c, out.data_ptr(), self.c, _ct.byref(self.algorithms[index]), self.ws.data_ptr(), self.ws.numel(), torch.cuda.current_stream(x.device).cuda_stream)
        self.library.check(st, 'matmul')
        return out

@triton.jit
def _pooled_norm_route(Y, W, P, LOG, NP: tl.constexpr, NR: tl.constexpr, LD: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    """Per row of Y [M, NP + 2 NR] FP32 (pooler | router hi | router lo): P = rmsnorm(Y[:, :NP]) * W
    in BF16 and LOG = hi + lo."""
    row = tl.program_id(0).to(tl.int64)
    base = Y + row * LD
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(0, NP, BLOCK):
        y = tl.load(base + c + offs)
        acc += y * y
    r = tl.rsqrt(tl.sum(acc, 0) / NP + EPS)
    for c in range(0, NP, BLOCK):
        y = tl.load(base + c + offs)
        w = tl.load(W + c + offs)
        tl.store(P + row * NP + c + offs, (y * r * w).to(tl.bfloat16))
    ro = tl.arange(0, NR)
    tl.store(LOG + row * NR + ro, tl.load(base + NP + ro) + tl.load(base + NP + NR + ro))
DENSE_ALGOS = {(16384, 'o'): (201, 2), (16384, 'qkv_gate'): (24, 7), (3012, 'qkv_gate'): (496, 7)}
FUSED_ROUTER_MAX = 4096
FUSED_ALGOS = {753: (497, 5), 3012: (500, 7)}
ROUTER_ALGOS = {16384: (23, 4)}
ROUTER512_ALGOS = {16384: (24, 7)}
_codex_prepare = prepare

def prepare(weights):
    state = _codex_prepare(weights)
    library, workspace = (state['prefill_lt_library'], state['prefill_lt_workspace'])
    dense = state['dense']
    for (m, name), (tile, custom) in DENSE_ALGOS.items():
        w = dense[name]
        n, k = w.shape
        plan = DenseLt(library, m, n, k, workspace)
        i = plan.find(tile, custom)
        if i is not None:
            _PREFILL_LT_PLANS[m, n, k, w.data_ptr()] = (plan, i)
    router = weights['router']
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state['router_hi'], state['router_lo'] = (hi.contiguous(), lo.contiguous())
    state['pool_route_w'] = torch.cat([dense['pooler'], hi, lo], 0).contiguous()
    state['pre_expert_w32'] = (1.0 + weights['pre_expert_norm'].float()).contiguous()
    state['fused_plans'] = {}
    state['router_plans'] = {}
    state['router_hilo'] = torch.cat([hi, lo], 0).contiguous()
    state['router512_plans'] = {}
    for m, (tile, custom) in ROUTER512_ALGOS.items():
        plan = DenseLt(library, m, 512, HIDDEN, workspace, out32=True)
        i = plan.find(tile, custom)
        if i is not None:
            state['router512_plans'][m] = (plan, i)
    for m, (tile, custom) in ROUTER_ALGOS.items():
        p1 = DenseLt(library, m, 256, HIDDEN, workspace, out32=True)
        p2 = DenseLt(library, m, 256, HIDDEN, workspace, out32=True, beta=1.0)
        i1, i2 = (p1.find(tile, custom), p2.find(tile, custom))
        if i1 is not None and i2 is not None:
            state['router_plans'][m] = (p1, i1, p2, i2)
    for m in FUSED_ALGOS:
        _fused_plan(state, m)
    y = torch.zeros((2, D_EXPERT + 512), dtype=torch.float32, device=router.device)
    pn = torch.empty((2, D_EXPERT), dtype=torch.bfloat16, device=router.device)
    lg = torch.empty((2, 256), dtype=torch.float32, device=router.device)
    _pooled_norm_route[2,](y, state['pre_expert_w32'], pn, lg, D_EXPERT, 256, D_EXPERT + 512, RMS_EPS, 1024, num_warps=8)
    torch.cuda.synchronize()
    return state

def _fused_plan(state, m):
    if m not in state['fused_plans']:
        plan = DenseLt(state['prefill_lt_library'], m, D_EXPERT + 512, HIDDEN, state['prefill_lt_workspace'], out32=True)
        i = plan.find(*FUSED_ALGOS[m]) if m in FUSED_ALGOS else None
        state['fused_plans'][m] = (plan, 0 if i is None else i)
    return state['fused_plans'][m]

def kernel_fn(data, state):
    cfg = data['config']
    batch, length, tokens = (cfg['batch'], cfg['q_len'], cfg['tokens'])
    hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    dense = state['dense']
    use_att = not cfg['window'] or cfg['tokens'] >= ATT_SLIDING_MIN
    if use_att:
        state['att'].fork(data)
    qkv = _gemm(data['attn_input'], dense['qkv_gate'])
    if use_att:
        state['att'].pre(data)
    o = state['att'](data, qkv) if not cfg['window'] or tokens >= ATT_SLIDING_MIN else optimized_attention(data, qkv, custom_window=CUSTOM_WINDOW).reshape(tokens, hq * d)
    attn_output = _gemm(o, dense['o'])
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = state['attn_boundary'](data['stream'], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    if split_router and tokens <= FUSED_ROUTER_MAX:
        plan, index = _fused_plan(state, tokens)
        y = plan.run(ffn_input.contiguous(), state['pool_route_w'], index)
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=y.device)
        logits = torch.empty((tokens, 256), dtype=torch.float32, device=y.device)
        _pooled_norm_route[tokens,](y, state['pre_expert_w32'], expert_input, logits, D_EXPERT, 256, D_EXPERT + 512, RMS_EPS, 1024, num_warps=8)
        topk_weights, topk_ids = state['routing'](None, logits, TOP_K, True)
    else:
        expert_input = _gemm(ffn_input, dense['pooler'])
        if split_router and tokens in state['router_plans']:
            p1, i1, p2, i2 = state['router_plans'][tokens]
            x = ffn_input.contiguous()
            logits = p2.run(x, state['router_lo'], i2, p1.run(x, state['router_hi'], i1))
        elif split_router:
            logits = _layer_router(ffn_input, state)
        else:
            logits = F.linear(router_input, state['router'])
        topk_weights, topk_ids = state['routing'](None, logits, TOP_K, True)
        expert_input = state['pre_expert_norm'](expert_input)
    local_ids = (topk_ids - data['local_start']) % N_EXPERTS
    expert_output = _experts(expert_input, topk_weights, local_ids, state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense['unpooler'][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))
    else:
        ffn_output = _gemm(expert_output, dense['unpooler'])
    next_attn_input, stream, _ = state['ffn_boundary'](stream, ffn_output, branch_dtype=torch.bfloat16)
    return (next_attn_input, stream, topk_ids)
"dense2:\n* residual boundaries without the intermediate stream: boundary 1 writes only the FFN input h; boundary 2\n  recomputes stream1 = al1 * s + be1 * bf16(rms(a)) from s and a (fewer bytes than storing and reloading it),\n  adds the FFN branch, s2 = (al2 al1) s + (al2 be1) bf16(rms(a)) + be2 bf16(rms(bf16(f (1 + w)))), and applies\n  the next pre-attention norm. One CTA of 512 threads per row, contiguous warp accesses, streaming loads\n  that skip L1 and per-channel vectors kept in L1. Rounding points are FusedPostNormResidualPreNorm's, with\n  the (1 + w) weights in FP32.\n* up to 4096 tokens, the pre-expert norm of the fused pooler GEMM's output and the routing (sigmoid,\n  biased top 8, renormalization: FusedMuseSparkRouting's math) with the local expert ids in one kernel."
BND3_SRC = '\ntypedef unsigned int u32;\n#define DEVI __device__ __forceinline__\nDEVI float bf_lo(u32 x) { return __int_as_float(x << 16); }\nDEVI float bf_hi(u32 x) { return __int_as_float(x & 0xFFFF0000u); }\nDEVI u32 pack_bf(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }\nDEVI float rbf(float x) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x)); return __int_as_float(r << 16); }\n\nstruct Bnd3P {\n  const float* s; const u32* a; const u32* f;\n  float* sout; u32* hout;\n  const float* v0; const float* v1; const float* v2;   // b1: al1, be1;  b2: A, Bv, C;  s2: al2, be2\n  const u32* w0; const u32* w1;                         // b1: wpre;  b2/s2: wpost, wnext (BF16 w)\n  const float* v3; const float* v4;                     // b2 only: al1 (unused), be1 (unused)\n};\n\nDEVI uint4 ld_stream(const void* p) {\n  uint4 r;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\nDEVI uint4 ld_keep(const void* p) {\n  uint4 r;\n  asm volatile("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\nDEVI void st_stream(void* p, uint4 v) {\n  asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\nDEVI void unpack8(uint4 x, float* v) {\n  v[0] = bf_lo(x.x); v[1] = bf_hi(x.x); v[2] = bf_lo(x.y); v[3] = bf_hi(x.y);\n  v[4] = bf_lo(x.z); v[5] = bf_hi(x.z); v[6] = bf_lo(x.w); v[7] = bf_hi(x.w);\n}\nDEVI uint2 ld_stream8(const void* p) {\n  uint2 r;\n  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));\n  return r;\n}\nDEVI uint2 ld_keep8(const void* p) {\n  uint2 r;\n  asm volatile("ld.global.nc.L1::evict_last.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));\n  return r;\n}\nDEVI void st_stream8(void* p, uint2 v) {\n  asm volatile("st.global.L1::no_allocate.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");\n}\nDEVI void ldf16(const float* p, int t, float* v, bool keep) {\n#pragma unroll\n  for (int k = 0; k < 4; ++k) {\n    const uint4 x = keep ? ld_keep(p + 2048 * k + 4 * t) : ld_stream(p + 2048 * k + 4 * t);\n    v[4 * k] = __int_as_float(x.x); v[4 * k + 1] = __int_as_float(x.y); v[4 * k + 2] = __int_as_float(x.z); v[4 * k + 3] = __int_as_float(x.w);\n  }\n}\nDEVI void ldb16(const u32* p, int t, float* v, bool keep) {\n#pragma unroll\n  for (int k = 0; k < 4; ++k) {\n    const uint2 x = keep ? ld_keep8(p + 1024 * k + 2 * t) : ld_stream8(p + 1024 * k + 2 * t);\n    v[4 * k] = bf_lo(x.x); v[4 * k + 1] = bf_hi(x.x); v[4 * k + 2] = bf_lo(x.y); v[4 * k + 3] = bf_hi(x.y);\n  }\n}\nDEVI void stf16(float* p, int t, const float* v) {\n#pragma unroll\n  for (int k = 0; k < 4; ++k)\n    st_stream(p + 2048 * k + 4 * t, make_uint4(__float_as_int(v[4 * k]), __float_as_int(v[4 * k + 1]), __float_as_int(v[4 * k + 2]), __float_as_int(v[4 * k + 3])));\n}\nDEVI void stb16(u32* p, int t, const float* v) {\n#pragma unroll\n  for (int k = 0; k < 4; ++k)\n    st_stream8(p + 1024 * k + 2 * t, make_uint2(pack_bf(v[4 * k], v[4 * k + 1]), pack_bf(v[4 * k + 2], v[4 * k + 3])));\n}\nDEVI float2 csum2(float x, float y, float2* red) {\n#pragma unroll\n  for (int o = 16; o; o >>= 1) { x += __shfl_xor_sync(0xffffffff, x, o); y += __shfl_xor_sync(0xffffffff, y, o); }\n  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n  if (l == 0) red[w] = make_float2(x, y);\n  __syncthreads();\n  float2 v = l < 16 ? red[l] : make_float2(0.f, 0.f);\n#pragma unroll\n  for (int o = 16; o; o >>= 1) { v.x += __shfl_xor_sync(0xffffffff, v.x, o); v.y += __shfl_xor_sync(0xffffffff, v.y, o); }\n  return v;\n}\n\n\nDEVI float csum_cached_ra(float y, float2* red) {\n#pragma unroll\n  for (int o = 16; o; o >>= 1) y += __shfl_xor_sync(0xffffffff, y, o);\n  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n  if (l == 0) red[w].y = y;\n  __syncthreads();\n  float v = l < 16 ? red[l].y : 0.f;\n#pragma unroll\n  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);\n  return v;\n}\n\ntemplate <int MODE>\nDEVI void body(const Bnd3P& p) {\n  asm volatile("griddepcontrol.wait;" ::: "memory");  // PDL: the previous grid is complete\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  __shared__ float2 red[2][16];\n  const int t = threadIdx.x;\n  const size_t row = blockIdx.x;\n  float s[16], a[16], f[16];\n  ldf16(p.s + row * 8192, t, s, false);\n  if (MODE != 3) ldb16(p.a + row * 4096, t, a, false);\n  if (MODE == 1 || MODE == 3) ldb16(p.f + row * 4096, t, f, false);\n  float y[16];\n  float q = 0.f, qf = 0.f;\n  constexpr bool reuse_ra = MODE == 1;\n  if (MODE != 3 && !reuse_ra) {\n#pragma unroll\n    for (int i = 0; i < 16; ++i) q += a[i] * a[i];\n  }\n  if (MODE == 1 || MODE == 3) {\n    float w[16];\n    ldb16(p.w0, t, w, true);\n#pragma unroll\n    for (int i = 0; i < 16; ++i) { f[i] = rbf(f[i] * (1.f + w[i])); qf += f[i] * f[i]; }\n  }\n  const float2 tot = reuse_ra ? make_float2(0.f, csum_cached_ra(qf, red[0])) : csum2(q, qf, red[0]);\n  const float ra = reuse_ra ? __ldg(p.v3 + row) : rsqrtf(tot.x * (1.f / 8192.f) + 1e-8f);\n  const float rf = rsqrtf(tot.y * (1.f / 8192.f) + 1e-8f);\n  if (MODE == 0 && p.v3 != nullptr && t == 0) const_cast<float*>(p.v3)[row] = ra;   // for the fused boundary\n  {\n    float v0[16], v1[16];\n    ldf16(p.v0, t, v0, true);\n    ldf16(p.v1, t, v1, true);\n    if (MODE == 0 || MODE == 2) {\n#pragma unroll\n      for (int i = 0; i < 16; ++i) y[i] = v0[i] * s[i] + v1[i] * rbf(a[i] * ra);\n    } else if (MODE == 1) {\n      float v2[16];\n      ldf16(p.v2, t, v2, true);\n#pragma unroll\n      for (int i = 0; i < 16; ++i) y[i] = v0[i] * s[i] + v1[i] * rbf(a[i] * ra) + v2[i] * rbf(f[i] * rf);\n    } else {\n#pragma unroll\n      for (int i = 0; i < 16; ++i) y[i] = v0[i] * s[i] + v1[i] * rbf(f[i] * rf);\n    }\n  }\n  if (MODE != 0) stf16(p.sout + row * 8192, t, y);\n  float q2 = 0.f;\n#pragma unroll\n  for (int i = 0; i < 16; ++i) q2 += y[i] * y[i];\n  const float r2 = rsqrtf(csum2(q2, 0.f, red[1]).x * (1.f / 8192.f) + 1e-5f);\n  float w[16];\n  ldb16(MODE == 0 || MODE == 2 ? p.w0 : p.w1, t, w, true);\n#pragma unroll\n  for (int i = 0; i < 16; ++i) y[i] = y[i] * r2 * (1.f + w[i]);\n  stb16(p.hout + row * 4096, t, y);\n}\n\nextern "C" __global__ void __launch_bounds__(512, 2) bnd3_b1(Bnd3P p) { body<0>(p); }\nextern "C" __global__ void __launch_bounds__(512, 2) bnd3_b2(Bnd3P p) { body<1>(p); }\nextern "C" __global__ void __launch_bounds__(512, 2) bnd3_s1(Bnd3P p) { body<2>(p); }\nextern "C" __global__ void __launch_bounds__(512, 2) bnd3_s2(Bnd3P p) { body<3>(p); }\n\nstruct Bnd4P { Bnd3P b; int rows; };\nDEVI unsigned smem_u32b(const void* q) { return (unsigned)__cvta_generic_to_shared(q); }\nDEVI void mbar_wait_b(unsigned bar, unsigned ph) {\n  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" :: "r"(bar), "r"(ph) : "memory");\n}\ntemplate <int MODE>\nDEVI void body4(const Bnd4P& P) {\n  const Bnd3P& p = P.b;\n  extern __shared__ __align__(128) unsigned char sm[];\n  constexpr unsigned SB = 32768 + 16384 + (MODE == 1 ? 16384 : 0);\n  __shared__ __align__(8) unsigned long long bar[2];\n  __shared__ float2 red[2][16];\n  const int t = threadIdx.x, G = gridDim.x, rows = P.rows;\n  const unsigned sb = smem_u32b(sm), bb = smem_u32b(bar);\n  float v0[16], v1[16], v2[16];\n  ldf16(p.v0, t, v0, true);\n  ldf16(p.v1, t, v1, true);\n  if constexpr (MODE == 1) ldf16(p.v2, t, v2, true);\n  if (t == 0) {\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bb) : "memory");\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bb + 8) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  auto issue = [&](int r, int st) {\n    const unsigned dst = sb + st * SB, b = bb + 8 * st;\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(SB) : "memory");\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n                 :: "r"(dst), "l"(p.s + (size_t)r * 8192), "r"(32768u), "r"(b) : "memory");\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n                 :: "r"(dst + 32768), "l"(p.a + (size_t)r * 4096), "r"(16384u), "r"(b) : "memory");\n    if (MODE == 1)\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n                   :: "r"(dst + 49152), "l"(p.f + (size_t)r * 4096), "r"(16384u), "r"(b) : "memory");\n  };\n  const int r0 = blockIdx.x;\n  if (t == 0) {\n    if (r0 < rows) issue(r0, 0);\n    if (r0 + G < rows) issue(r0 + G, 1);\n  }\n  int it = 0;\n  for (int r = r0; r < rows; r += G, ++it) {\n    const int st = it & 1;\n    mbar_wait_b(bb + 8 * st, (it >> 1) & 1);\n    const float* ss = reinterpret_cast<const float*>(sm + st * SB);\n    const u32* sa = reinterpret_cast<const u32*>(sm + st * SB + 32768);\n    const u32* sf = reinterpret_cast<const u32*>(sm + st * SB + 49152);\n    float s_[16], a[16], f[16];\n#pragma unroll\n    for (int k = 0; k < 4; ++k) {\n      const float4 x = *reinterpret_cast<const float4*>(ss + 2048 * k + 4 * t);\n      s_[4 * k] = x.x; s_[4 * k + 1] = x.y; s_[4 * k + 2] = x.z; s_[4 * k + 3] = x.w;\n      const uint2 y = *reinterpret_cast<const uint2*>(sa + 1024 * k + 2 * t);\n      a[4 * k] = bf_lo(y.x); a[4 * k + 1] = bf_hi(y.x); a[4 * k + 2] = bf_lo(y.y); a[4 * k + 3] = bf_hi(y.y);\n      if (MODE == 1) {\n        const uint2 z = *reinterpret_cast<const uint2*>(sf + 1024 * k + 2 * t);\n        f[4 * k] = bf_lo(z.x); f[4 * k + 1] = bf_hi(z.x); f[4 * k + 2] = bf_lo(z.y); f[4 * k + 3] = bf_hi(z.y);\n      }\n    }\n    float y[16];\n    float q = 0.f, qf = 0.f;\n    constexpr bool reuse_ra = MODE == 1;\n    if (!reuse_ra) {\n#pragma unroll\n      for (int i = 0; i < 16; ++i) q += a[i] * a[i];\n    }\n    if (MODE == 1) {\n      float w[16];\n      ldb16(p.w0, t, w, true);\n#pragma unroll\n      for (int i = 0; i < 16; ++i) { f[i] = rbf(f[i] * (1.f + w[i])); qf += f[i] * f[i]; }\n    }\n    const float2 tot = reuse_ra ? make_float2(0.f, csum_cached_ra(qf, red[0])) : csum2(q, qf, red[0]);   // either barrier: every thread is done with the stage\n    if (t == 0 && r + 2 * G < rows) issue(r + 2 * G, st);\n    const float ra = reuse_ra ? __ldg(p.v3 + r) : rsqrtf(tot.x * (1.f / 8192.f) + 1e-8f);\n    const float rf = rsqrtf(tot.y * (1.f / 8192.f) + 1e-8f);\n    if (MODE == 0 && p.v3 != nullptr && t == 0) const_cast<float*>(p.v3)[r] = ra;   // for the fused boundary\n    {\n      if (MODE == 0) {\n#pragma unroll\n        for (int i = 0; i < 16; ++i) y[i] = v0[i] * s_[i] + v1[i] * rbf(a[i] * ra);\n      } else {\n#pragma unroll\n        for (int i = 0; i < 16; ++i) y[i] = v0[i] * s_[i] + v1[i] * rbf(a[i] * ra) + v2[i] * rbf(f[i] * rf);\n      }\n    }\n    if (MODE == 1) stf16(p.sout + (size_t)r * 8192, t, y);\n    float q2 = 0.f;\n#pragma unroll\n    for (int i = 0; i < 16; ++i) q2 += y[i] * y[i];\n    const float r2 = rsqrtf(csum2(q2, 0.f, red[1]).x * (1.f / 8192.f) + 1e-5f);\n    float w[16];\n    ldb16(MODE == 0 ? p.w0 : p.w1, t, w, true);\n#pragma unroll\n    for (int i = 0; i < 16; ++i) y[i] = y[i] * r2 * (1.f + w[i]);\n    stb16(p.hout + (size_t)r * 4096, t, y);\n  }\n}\nextern "C" __global__ void __launch_bounds__(512, 1) bnd4_b1(Bnd4P p) { body4<0>(p); }\nextern "C" __global__ void __launch_bounds__(512, 1) bnd4_b2(Bnd4P p) { body4<1>(p); }\n'
ROUTE_SRC = '\n\nstruct RouteP {\n  const float* y; int ld;               // pnr: fused GEMM output (ld = 4608); route: logits (ld = 256)\n  const float* w;                       // pnr: pre-expert (1 + w) FP32 [4096]\n  unsigned short* p;                    // pnr: normalized expert input BF16 [T, 4096]\n  const float* bias;                    // [256]\n  float* tw; int* ti; int* li;          // [T, 8]\n  const int* local_start;\n  float mult, eps;\n  int rows;\n  int* cur; unsigned short* bkt; int* spos;  // non-null: bucket the local routes (expert kernel input)\n  const unsigned short* xb;             // pnr2: pooled BF16 rows [T, 4096] (y: the hi | lo logits, ld = 512)\n  int* tslot; int* nslot; unsigned char* xs; int kmax;  // xs non-null: write the rows into tile slots\n};\n\n\nDEVI void route_sort_pair(float& a, float& b, float& wa, float& wb, int& ia, int& ib) {\n  const bool swap = b > a || (b == a && ib < ia);\n  const float aa = a, aw = wa;\n  const int ai = ia;\n  a = swap ? b : a; wa = swap ? wb : wa; ia = swap ? ib : ia;\n  b = swap ? aa : b; wb = swap ? aw : wb; ib = swap ? ai : ib;\n}\n\ntemplate <bool PG = false, bool FAST = false>  // PG: the large-prefill router\'s tile slots (pnr2)\nDEVI void topk8(const RouteP& p, size_t row, const float (&lg)[8], int lane, int* sh_slot = nullptr) {\n  if constexpr (PG) {\n  float sc[8], st[8];\n  int si[8];\n  const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.bias + 8 * lane)), b1 = __ldg(reinterpret_cast<const float4*>(p.bias + 8 * lane + 4));\n  const int lstart = __ldg(p.local_start);\n  const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n#pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    sc[i] = __fdividef(1.f, 1.f + __expf(-lg[i] * p.mult));\n    st[i] = sc[i] + bb[i];\n    const bool valid = st[i] > __int_as_float(0xff800000u);\n    si[i] = valid ? 8 * lane + i : 1 << 30;\n    st[i] = valid ? st[i] : __int_as_float(0xff800000u);\n    sc[i] = valid ? sc[i] : 0.f;\n  }\n  route_sort_pair(st[0],st[2],sc[0],sc[2],si[0],si[2]);\n  route_sort_pair(st[1],st[3],sc[1],sc[3],si[1],si[3]);\n  route_sort_pair(st[4],st[6],sc[4],sc[6],si[4],si[6]);\n  route_sort_pair(st[5],st[7],sc[5],sc[7],si[5],si[7]);\n  route_sort_pair(st[0],st[4],sc[0],sc[4],si[0],si[4]);\n  route_sort_pair(st[1],st[5],sc[1],sc[5],si[1],si[5]);\n  route_sort_pair(st[2],st[6],sc[2],sc[6],si[2],si[6]);\n  route_sort_pair(st[3],st[7],sc[3],sc[7],si[3],si[7]);\n  route_sort_pair(st[0],st[1],sc[0],sc[1],si[0],si[1]);\n  route_sort_pair(st[2],st[3],sc[2],sc[3],si[2],si[3]);\n  route_sort_pair(st[4],st[5],sc[4],sc[5],si[4],si[5]);\n  route_sort_pair(st[6],st[7],sc[6],sc[7],si[6],si[7]);\n  route_sort_pair(st[2],st[4],sc[2],sc[4],si[2],si[4]);\n  route_sort_pair(st[3],st[5],sc[3],sc[5],si[3],si[5]);\n  route_sort_pair(st[1],st[4],sc[1],sc[4],si[1],si[4]);\n  route_sort_pair(st[3],st[6],sc[3],sc[6],si[3],si[6]);\n  route_sort_pair(st[1],st[2],sc[1],sc[2],si[1],si[2]);\n  route_sort_pair(st[3],st[4],sc[3],sc[4],si[3],si[4]);\n  route_sort_pair(st[5],st[6],sc[5],sc[6],si[5],si[6]);\n  int my_id = 0;\n  float my_w = 0.f;\n  float sum = 0.f;\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    float bv = st[0];\n    int bi = si[0];\n    if constexpr (FAST) {\n      const u32 ub = __float_as_uint(bv);\n      const u32 key = (ub & 0x80000000u) ? ~ub : (ub | 0x80000000u);  // float order as unsigned order\n      const u32 m = __reduce_max_sync(0xffffffffu, key);\n      const int wl = __ffs(__ballot_sync(0xffffffffu, key == m)) - 1;\n      bi = __shfl_sync(0xffffffffu, bi, wl);\n    } else {\n#pragma unroll\n    for (int o = 16; o; o >>= 1) {\n      const float ov = __shfl_xor_sync(0xffffffff, bv, o);\n      const int oi = __shfl_xor_sync(0xffffffff, bi, o);\n      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n    }\n    }\n    float w = 0.f;\n    if ((bi >> 3) == lane) {\n      w = sc[0];\n#pragma unroll\n      for (int i = 0; i < 7; ++i) { st[i] = st[i+1]; sc[i] = sc[i+1]; si[i] = si[i+1]; }\n      st[7] = __int_as_float(0xff800000u); sc[7] = 0.f; si[7] = 1 << 30;\n    }\n    w = __shfl_sync(0xffffffff, w, bi >> 3);\n    sum += w;\n    if (lane == j) { my_id = bi; my_w = w; }\n  }\n  if (lane < 8) {\n    const float inv = __fdividef(1.f, sum + 1e-15f);\n    p.tw[row * 8 + lane] = my_w * inv;\n    p.ti[row * 8 + lane] = my_id;\n    p.li[row * 8 + lane] = (my_id - lstart) & 255;\n    if (p.cur) {\n      const int e = my_id - lstart;\n      int pos = -1;\n      int sl = -1;\n      if ((unsigned)e < 32u) {\n        pos = atomicAdd(p.cur + e, 1);\n        p.bkt[(size_t)e * p.rows + pos] = (unsigned short)row;\n        if (PG && p.xs) sl = p.kmax < 0 ? ppg_slot(p.tslot,p.nslot,e,pos,-p.kmax) : pg_slot(p.tslot,p.nslot,e,pos,p.kmax);\n      }\n      p.spos[row * 8 + lane] = pos;\n      if (PG && sh_slot) { sh_slot[lane] = sl; sh_slot[8 + lane] = pos & (p.kmax < 0 ? 255 : 127); }\n    }\n  }\n\n  } else {\n  float sc[8], st[8];\n  const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.bias + 8 * lane)), b1 = __ldg(reinterpret_cast<const float4*>(p.bias + 8 * lane + 4));\n  const int lstart = __ldg(p.local_start);\n  const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n#pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    sc[i] = __fdividef(1.f, 1.f + __expf(-lg[i] * p.mult));\n    st[i] = sc[i] + bb[i];\n  }\n  u32 taken = 0;\n  int my_id = 0;\n  float my_w = 0.f;\n  float sum = 0.f;\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    float bv = __int_as_float(0xff800000u);\n    int bi = 1 << 30;\n#pragma unroll\n    for (int i = 0; i < 8; ++i)\n      if (!((taken >> i) & 1) && st[i] > bv) { bv = st[i]; bi = 8 * lane + i; }\n    if constexpr (FAST) {\n      const u32 ub = __float_as_uint(bv);\n      const u32 key = (ub & 0x80000000u) ? ~ub : (ub | 0x80000000u);  // float order as unsigned order\n      const u32 m = __reduce_max_sync(0xffffffffu, key);\n      const int wl = __ffs(__ballot_sync(0xffffffffu, key == m)) - 1;\n      bi = __shfl_sync(0xffffffffu, bi, wl);\n    } else {\n#pragma unroll\n    for (int o = 16; o; o >>= 1) {\n      const float ov = __shfl_xor_sync(0xffffffff, bv, o);\n      const int oi = __shfl_xor_sync(0xffffffff, bi, o);\n      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n    }\n    }\n    float w = 0.f;\n    if ((bi >> 3) == lane) {\n      const int k = bi & 7;\n      taken |= 1u << k;\n#pragma unroll\n      for (int i = 0; i < 8; ++i) if (i == k) w = sc[i];\n    }\n    w = __shfl_sync(0xffffffff, w, bi >> 3);\n    sum += w;\n    if (lane == j) { my_id = bi; my_w = w; }\n  }\n  if (lane < 8) {\n    const float inv = __fdividef(1.f, sum + 1e-15f);\n    p.tw[row * 8 + lane] = my_w * inv;\n    p.ti[row * 8 + lane] = my_id;\n    p.li[row * 8 + lane] = (my_id - lstart) & 255;\n    if (p.cur) {\n      const int e = my_id - lstart;\n      int pos = -1;\n      int sl = -1;\n      if ((unsigned)e < 32u) {\n        pos = atomicAdd(p.cur + e, 1);\n        p.bkt[(size_t)e * p.rows + pos] = (unsigned short)row;\n        if (PG && p.xs) sl = p.kmax < 0 ? ppg_slot(p.tslot,p.nslot,e,pos,-p.kmax) : pg_slot(p.tslot,p.nslot,e,pos,p.kmax);\n      }\n      p.spos[row * 8 + lane] = pos;\n      if (PG && sh_slot) { sh_slot[lane] = sl; sh_slot[8 + lane] = pos & (p.kmax < 0 ? 255 : 127); }\n    }\n  }\n\n  }\n}\n\nextern "C" __global__ void __launch_bounds__(160) pnr5(RouteP p) {\n  __shared__ float red[4];\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  const size_t row = blockIdx.x;\n  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;\n  const float* y = p.y + row * p.ld;\n  if (wp == 4) {\n    float lg[8];\n    const float4 h0 = *reinterpret_cast<const float4*>(y + 4096 + 8 * lane), h1 = *reinterpret_cast<const float4*>(y + 4096 + 8 * lane + 4);\n    const float4 l0 = *reinterpret_cast<const float4*>(y + 4352 + 8 * lane), l1 = *reinterpret_cast<const float4*>(y + 4352 + 8 * lane + 4);\n    lg[0] = h0.x + l0.x; lg[1] = h0.y + l0.y; lg[2] = h0.z + l0.z; lg[3] = h0.w + l0.w;\n    lg[4] = h1.x + l1.x; lg[5] = h1.y + l1.y; lg[6] = h1.z + l1.z; lg[7] = h1.w + l1.w;\n    topk8<false, true>(p, row, lg, lane);\n    return;\n  }\n  float4 v[8];\n  float q = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    v[k] = *reinterpret_cast<const float4*>(y + 512 * k + 4 * t);\n    q += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;\n  }\n#pragma unroll\n  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffff, q, o);\n  if (lane == 0) red[wp] = q;\n  asm volatile("bar.sync 1, 128;" ::: "memory");\n  q = red[0] + red[1] + red[2] + red[3];\n  const float r = rsqrtf(q * (1.f / 4096.f) + p.eps);\n  u32* out = reinterpret_cast<u32*>(p.p + row * 4096);\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const float4 w = *reinterpret_cast<const float4*>(p.w + 512 * k + 4 * t);\n    *reinterpret_cast<uint2*>(out + 256 * k + 2 * t) =\n        make_uint2(pack_bf(v[k].x * r * w.x, v[k].y * r * w.y), pack_bf(v[k].z * r * w.z, v[k].w * r * w.w));\n  }\n}\n\nextern "C" __global__ void __launch_bounds__(160) pnr2y(RouteP p) {\n  __shared__ float red[4];\n  __shared__ __align__(16) unsigned short srow[4096];\n  __shared__ int sh_slot[16];\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  const size_t row = blockIdx.x;\n  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;\n  if (wp == 4) {\n    float lg[8];\n    const float* y = p.y + row * p.ld;\n    const float4 h0 = *reinterpret_cast<const float4*>(y + 8 * lane), h1 = *reinterpret_cast<const float4*>(y + 8 * lane + 4);\n    const float4 l0 = *reinterpret_cast<const float4*>(y + 256 + 8 * lane), l1 = *reinterpret_cast<const float4*>(y + 256 + 8 * lane + 4);\n    lg[0] = h0.x + l0.x; lg[1] = h0.y + l0.y; lg[2] = h0.z + l0.z; lg[3] = h0.w + l0.w;\n    lg[4] = h1.x + l1.x; lg[5] = h1.y + l1.y; lg[6] = h1.z + l1.z; lg[7] = h1.w + l1.w;\n    topk8<true, true>(p, row, lg, lane, p.xs ? sh_slot : nullptr);\n  } else {\n    const unsigned short* xr = p.xb + row * 4096;\n    float v[32];\n    float q = 0.f;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      const uint2 u = *reinterpret_cast<const uint2*>(xr + 512 * k + 4 * t);\n      v[4 * k] = __uint_as_float(u.x << 16); v[4 * k + 1] = __uint_as_float(u.x & 0xFFFF0000u);\n      v[4 * k + 2] = __uint_as_float(u.y << 16); v[4 * k + 3] = __uint_as_float(u.y & 0xFFFF0000u);\n#pragma unroll\n      for (int i = 0; i < 4; ++i) q += v[4 * k + i] * v[4 * k + i];\n    }\n#pragma unroll\n    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffff, q, o);\n    if (lane == 0) red[wp] = q;\n    asm volatile("bar.sync 1, 128;" ::: "memory");\n    q = red[0] + red[1] + red[2] + red[3];\n    const float r = rsqrtf(q * (1.f / 4096.f) + p.eps);\n    u32* out = reinterpret_cast<u32*>(p.xs ? srow : p.p + row * 4096);\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      const float4 w = *reinterpret_cast<const float4*>(p.w + 512 * k + 4 * t);\n      *reinterpret_cast<uint2*>(out + 256 * k + 2 * t) =\n          make_uint2(pack_bf(v[4 * k] * r * w.x, v[4 * k + 1] * r * w.y), pack_bf(v[4 * k + 2] * r * w.z, v[4 * k + 3] * r * w.w));\n    }\n  }\n  if (p.xs) {\n    __syncthreads();\n    if (t < 128) {\n#pragma unroll 1\n      for (int j = 0; j < 8; ++j)\n        if (sh_slot[j] >= 0) ppg_store_route<128>(srow,p.xs,sh_slot[j],sh_slot[8+j],t,p.kmax);\n    }\n  }\n}\n\n'

class _Bnd3P(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ('s', 'a', 'f', 'sout', 'hout', 'v0', 'v1', 'v2', 'w0', 'w1', 'v3', 'v4')]

class _RouteP(ctypes.Structure):
    _fields_ = [('y', ctypes.c_void_p), ('ld', ctypes.c_int), ('w', ctypes.c_void_p), ('p', ctypes.c_void_p), ('bias', ctypes.c_void_p), ('tw', ctypes.c_void_p), ('ti', ctypes.c_void_p), ('li', ctypes.c_void_p), ('local_start', ctypes.c_void_p), ('mult', ctypes.c_float), ('eps', ctypes.c_float), ('rows', ctypes.c_int), ('cur', ctypes.c_void_p), ('bkt', ctypes.c_void_p), ('spos', ctypes.c_void_p), ('xb', ctypes.c_void_p), ('tslot', ctypes.c_void_p), ('nslot', ctypes.c_void_p), ('xs', ctypes.c_void_p), ('kmax', ctypes.c_int)]
ROUTER_MULT = 0.1767766952966369
PNR9 = True
_dense1_prepare = prepare

def prepare(weights):
    state = _dense1_prepare(weights)

    def coeff(g):
        w = g.float() / 0.3
        beta = torch.sigmoid(w)
        return (torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=0.001)).contiguous(), beta.contiguous())
    al1, be1 = coeff(weights['attn_residual_gate'])
    al2, be2 = coeff(weights['ffn_residual_gate'])
    state['bnd'] = dict(al1=al1, be1=be1, A=(al2 * al1).contiguous(), Bv=(al2 * be1).contiguous(), C=be2, wpre=weights['pre_ffn_norm'].contiguous(), wpost=weights['post_ffn_norm'].contiguous(), wnext=weights['next_pre_attn_norm'].contiguous())
    state['bnd_mod'] = _Cuda(BND3_SRC + PG_SRC + ROUTE_SRC)
    state['router_bias32'] = weights['router_bias'].float().contiguous()
    return state

class _Bnd4P(ctypes.Structure):
    _fields_ = [('b', _Bnd3P), ('rows', ctypes.c_int)]
BND4_MIN_ROWS = 2048

def _bnd_launch(state, name, prm, rows):
    if rows >= BND4_MIN_ROWS:
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        smem = 2 * (49152 + (16384 if name.endswith('b2') else 0))
        state['bnd_mod'].launch(name.replace('bnd3_', 'bnd4_'), min(rows, sms), 512, smem, _Bnd4P(prm, rows), pdl=True)
    else:
        state['bnd_mod'].launch(name, rows, 512, 0, prm, pdl=True)

def _bnd1(state, s, a, ra=None):
    bv = state['bnd']
    h = torch.empty(a.shape, dtype=torch.bfloat16, device=a.device)
    prm = _Bnd3P(s.data_ptr(), a.data_ptr(), 0, 0, h.data_ptr(), bv['al1'].data_ptr(), bv['be1'].data_ptr(), 0, bv['wpre'].data_ptr(), bv['wpre'].data_ptr(), ra.data_ptr() if ra is not None else 0, 0)
    _bnd_launch(state, 'bnd3_b1', prm, a.shape[0])
    return h

def _bnd2(state, s, a, f, ra):
    bv = state['bnd']
    out = torch.empty(a.shape, dtype=torch.bfloat16, device=a.device)
    s2 = torch.empty(s.shape, dtype=torch.float32, device=a.device)
    prm = _Bnd3P(s.data_ptr(), a.data_ptr(), f.data_ptr(), s2.data_ptr(), out.data_ptr(), bv['A'].data_ptr(), bv['Bv'].data_ptr(), bv['C'].data_ptr(), bv['wpost'].data_ptr(), bv['wnext'].data_ptr(), ra.data_ptr(), 0)
    _bnd_launch(state, 'bnd3_b2', prm, a.shape[0])
    return (out, s2)
ATT_HD, ATT_HQ, ATT_HKV, ATT_GRP = (64, 16, 2, 8)
ATT_QKV_N = 2 * ATT_HQ * ATT_HD + 2 * ATT_HKV * ATT_HD
ATT_KT = 128
ATT_QB_DEF = 16
ATT_NS_DEF = 8
ATT_LOG2E = 1.4426950408889634
ATT_CUDA_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\ntypedef unsigned long long u64;\ntypedef unsigned char u8;\n#define DEVI __device__ __forceinline__\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n\n#ifndef ATT_NS\n#define ATT_NS 8\n#endif\n#ifndef ATT_POLY\n#define ATT_POLY 1\n#endif\n#ifndef ATT_CW\n#define ATT_CW 2            // consumer warpgroups: 8 tokens (64 rows) each\n#endif\n#define ATT_QB (8 * ATT_CW)  // tokens per CTA block\n#ifndef ATT_INCOMB\n#define ATT_INCOMB 0        // ATT_COMB 3: the last part of a split block to arrive finishes it in attn_fwd (no attn_comb grid)\n#endif\n#ifndef ATT_UNIT_ONLY\n#define ATT_UNIT_ONLY 0     // split-unit-only build (sliding layers): no stream-K combine paths\n#endif\n#ifndef ATT_SK_ONLY\n#define ATT_SK_ONLY 0       // stream-K-only build (full layers): no split-unit handoff, no atomic combine\n#endif\n#ifndef ATT_EARLYKV\n#define ATT_EARLYKV 0       // the producer streams cached-key tiles before the PDL wait for qkv_post2\n#endif\n#ifndef ATT_USHIFT\n#define ATT_USHIFT 0        // split sliding units: tiles moved from the handing-over half to the merging half\n#endif\n#ifndef ATT_COMB\n#define ATT_COMB 1          // 2: stream-K partials through per-CTA slots instead of global atomics\n#endif\n#ifndef ATT_PP\n#define ATT_PP 0            // ping-pong: consumer warpgroups issue their wgmmas in turn\n#endif\n#ifndef ATT_F16S\n#define ATT_F16S 0          // QK accumulates in f16 (32 registers per S tile); softmax on f16x2 pairs\n#endif\n#ifndef ATT_POLYH\n#define ATT_POLYH 0         // with ATT_F16S: n8 blocks (of 16) whose exp2 runs as an f16x2 polynomial\n#endif\n#ifndef ATT_EXPQ\n#define ATT_EXPQ 0          // with ATT_F16S: P\'s FP8 code straight from the f16 score (Schraudolph:\n                            // code = round(8 (S - m) + 56), linear mantissa), no MUFU\n#endif\n#ifndef ATT_LAZY\n#define ATT_LAZY 0          // exp with the previous max at once; the tile max (from P) only gates a rare rescale\n#endif\n#ifndef ATT_SPLIT\n#define ATT_SPLIT 0         // QK in two 64-key halves: the first half\'s softmax runs under the second\'s QK\n#endif\n#ifndef ATT_BIAS\n#define ATT_BIAS 0          // subtract the running max on the tensor core (a third QK k-step)\n#endif\n#if ATT_CW == 2\n#define ATT_CREG 240\n#elif ATT_CW == 4\n#define ATT_CREG 112        // 640 threads launch at 96 registers: 4 x 128 x 112 + 128 x 24 fits that pool\n#else\n#define ATT_CREG 160\n#endif\n\nDEVI u32 smem_addr(const void* p) {\n  u32 r;\n  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));\n  return r;\n}\nDEVI void mbar_init(u32 bar, u32 count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");\n}\nDEVI void mbar_arrive_tx(u32 bar, u32 bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");\n}\nDEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }\nDEVI bool mbar_try(u32 bar, u32 parity) {\n  u32 ok;\n  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"\n               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  return ok != 0;\n}\n// the spin loop lives inside the asm: no divergent control flow around the wgmmas\nDEVI void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{ .reg .pred P1; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; bra WAIT_%=; DONE_%=: }"\n               :: "r"(bar), "r"(parity) : "memory");\n}\n// arrive by one thread of the warpgroup, without a branch\nDEVI void mbar_arrive_if(u32 bar, int pred) {\n  asm volatile("{ .reg .pred P1; setp.ne.b32 P1, %1, 0; @P1 mbarrier.arrive.shared::cta.b64 _, [%0]; }"\n               :: "r"(bar), "r"(pred) : "memory");\n}\nDEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\nDEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\nDEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\nDEVI void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }\n\n// K tile: [128 keys][64 B], 64-byte swizzle (16 B chunk c of row r at c ^ ((r >> 1) & 3)), 8-row groups 512 B apart\nDEVI u64 desc_k(u32 saddr) {\n  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(512 >> 4) << 32) | ((u64)2 << 62);\n}\n// V^T tile: [72 rows (64 d + 8 ones)][128 B = 128 keys, permuted], 128-byte swizzle, 8-row groups 1024 B apart\n// bias B tile: [128 keys][32 B], bytes 0, 1 = 1.0, 32-byte swizzle, 8-row groups 256 B apart\nDEVI u64 desc_one(u32 saddr) {\n  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(256 >> 4) << 32) | ((u64)3 << 62);\n}\nDEVI u64 desc_v(u32 saddr) {\n  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);\n}\n\n#define ACC16(a) "+f"(a[0][0]), "+f"(a[0][1]), "+f"(a[0][2]), "+f"(a[0][3])\n// S[16][4] += Q (64 x 32 FP8, registers) * K^T (32 x 128, shared)\nDEVI void wgmma_qk(float (&s)[16][4], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, int accumulate) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, %68, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"\n               "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"\n               " {%64,%65,%66,%67}, %69, p, 1, 1; }"\n               : "+f"(s[0][0]), "+f"(s[0][1]), "+f"(s[0][2]), "+f"(s[0][3]), "+f"(s[1][0]), "+f"(s[1][1]), "+f"(s[1][2]), "+f"(s[1][3]),\n                 "+f"(s[2][0]), "+f"(s[2][1]), "+f"(s[2][2]), "+f"(s[2][3]), "+f"(s[3][0]), "+f"(s[3][1]), "+f"(s[3][2]), "+f"(s[3][3]),\n                 "+f"(s[4][0]), "+f"(s[4][1]), "+f"(s[4][2]), "+f"(s[4][3]), "+f"(s[5][0]), "+f"(s[5][1]), "+f"(s[5][2]), "+f"(s[5][3]),\n                 "+f"(s[6][0]), "+f"(s[6][1]), "+f"(s[6][2]), "+f"(s[6][3]), "+f"(s[7][0]), "+f"(s[7][1]), "+f"(s[7][2]), "+f"(s[7][3]),\n                 "+f"(s[8][0]), "+f"(s[8][1]), "+f"(s[8][2]), "+f"(s[8][3]), "+f"(s[9][0]), "+f"(s[9][1]), "+f"(s[9][2]), "+f"(s[9][3]),\n                 "+f"(s[10][0]), "+f"(s[10][1]), "+f"(s[10][2]), "+f"(s[10][3]), "+f"(s[11][0]), "+f"(s[11][1]), "+f"(s[11][2]), "+f"(s[11][3]),\n                 "+f"(s[12][0]), "+f"(s[12][1]), "+f"(s[12][2]), "+f"(s[12][3]), "+f"(s[13][0]), "+f"(s[13][1]), "+f"(s[13][2]), "+f"(s[13][3]),\n                 "+f"(s[14][0]), "+f"(s[14][1]), "+f"(s[14][2]), "+f"(s[14][3]), "+f"(s[15][0]), "+f"(s[15][1]), "+f"(s[15][2]), "+f"(s[15][3])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(accumulate), "l"(desc));\n}\n// S[8][4] (one 64-key half) = Q (64 x 32 FP8, registers) * K^T (32 x 64, shared)\nDEVI void wgmma_qk64(float* s, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, int accumulate) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, %36, 0; wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"\n               " {%32,%33,%34,%35}, %37, p, 1, 1; }"\n               : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]),\n                 "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]),\n                 "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]),\n                 "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(accumulate), "l"(desc));\n}\n// S16[16][2] (+)= Q * K^T with f16 accumulators: [n8][0] = row g (cols 2tq, 2tq+1), [n8][1] = row g+8\nDEVI void wgmma_qk_h(u32 (&h)[16][2], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, int accumulate) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, %36, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"\n               " {%32,%33,%34,%35}, %37, p, 1, 1; }"\n               : "+r"(h[0][0]), "+r"(h[0][1]), "+r"(h[1][0]), "+r"(h[1][1]), "+r"(h[2][0]), "+r"(h[2][1]), "+r"(h[3][0]), "+r"(h[3][1]),\n                 "+r"(h[4][0]), "+r"(h[4][1]), "+r"(h[5][0]), "+r"(h[5][1]), "+r"(h[6][0]), "+r"(h[6][1]), "+r"(h[7][0]), "+r"(h[7][1]),\n                 "+r"(h[8][0]), "+r"(h[8][1]), "+r"(h[9][0]), "+r"(h[9][1]), "+r"(h[10][0]), "+r"(h[10][1]), "+r"(h[11][0]), "+r"(h[11][1]),\n                 "+r"(h[12][0]), "+r"(h[12][1]), "+r"(h[13][0]), "+r"(h[13][1]), "+r"(h[14][0]), "+r"(h[14][1]), "+r"(h[15][0]), "+r"(h[15][1])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(accumulate), "l"(desc));\n}\nDEVI u32 h2max(u32 a, u32 b) { u32 r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }\nDEVI u32 h2sub(u32 a, u32 b) { u32 r; asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }\nDEVI u32 h2ex2(u32 a) { u32 r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }\nDEVI u32 h2mul(u32 a, u32 b) { u32 r; asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }\nDEVI float bf_lo_f(u32 x) { return __uint_as_float(x << 16); }\nDEVI float bf_hi_f(u32 x) { return __uint_as_float(x & 0xFFFF0000u); }\nDEVI u32 prmt_b(u32 a, u32 b, u32 sel) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }\nDEVI u32 h2fma_relu(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }\nDEVI u32 h2add(u32 a, u32 b) { u32 r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }\nDEVI u32 h2fma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }\n// 2^x for f16x2 x <= 8 on the FMA pipe: n = round(x) through the 1551 magic (its low 6 bits hold\n// 15 + n), 2^f on [-0.5, 0.5] by a degree-2 minimax fit (f16 error 0.3%), 2^n built in the exponent.\n// x is clamped at -14 (2^-14 rounds to 0 in FP8 E4M3).\nDEVI u32 h2exp_poly(u32 x) {\n  x = h2max(x, 0xCB00CB00u);\n  const u32 y = h2add(x, 0x660F660Fu);\n  const u32 f = h2sub(x, h2sub(y, 0x660F660Fu));\n  const u32 pp = h2fma(h2fma(f, 0x33A133A1u, 0x39A139A1u), f, 0x3C003C00u);\n  return h2mul(pp, (y << 10) & 0x7C007C00u);\n}\nDEVI u16 h2_to_e4m3x2(u32 a) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return r; }\nDEVI u32 f2_to_h2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }\nDEVI float h2_hi_f(u32 a) { return __half2float(__ushort_as_half((u16)(a >> 16))); }\nDEVI float h2_lo_f(u32 a) { return __half2float(__ushort_as_half((u16)(a & 0xFFFF))); }\n// O[9][4] += P (64 x 32 FP8, registers) * V (32 keys x 72: 64 d + 8 ones rows, shared, K-major V^T)\nDEVI void wgmma_pv(float (&o)[9][4], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"\n               " {%36,%37,%38,%39}, %40, p, 1, 1; }"\n               : "+f"(o[0][0]), "+f"(o[0][1]), "+f"(o[0][2]), "+f"(o[0][3]), "+f"(o[1][0]), "+f"(o[1][1]), "+f"(o[1][2]), "+f"(o[1][3]),\n                 "+f"(o[2][0]), "+f"(o[2][1]), "+f"(o[2][2]), "+f"(o[2][3]), "+f"(o[3][0]), "+f"(o[3][1]), "+f"(o[3][2]), "+f"(o[3][3]),\n                 "+f"(o[4][0]), "+f"(o[4][1]), "+f"(o[4][2]), "+f"(o[4][3]), "+f"(o[5][0]), "+f"(o[5][1]), "+f"(o[5][2]), "+f"(o[5][3]),\n                 "+f"(o[6][0]), "+f"(o[6][1]), "+f"(o[6][2]), "+f"(o[6][3]), "+f"(o[7][0]), "+f"(o[7][1]), "+f"(o[7][2]), "+f"(o[7][3]),\n                 "+f"(o[8][0]), "+f"(o[8][1]), "+f"(o[8][2]), "+f"(o[8][3])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n}\nDEVI u32 pack_e4m3x4(float a, float b, float c, float d) {  // bytes a, b, c, d (low to high)\n  u16 lo, hi;\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));\n  u32 r;\n  asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi));\n  return r;\n}\ntemplate <int NA> DEVI void pin(float (&a)[NA][4]) {\n#pragma unroll\n  for (int i = 0; i < NA; ++i)\n#pragma unroll\n    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(a[i][j]) :: "memory");\n}\n\n#ifdef ATT_NOEXP\nDEVI float ex2_mufu(float x) { return x; }   // ablation only: no exp (wrong results)\n#else\nDEVI float ex2_mufu(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }\n#endif\n// 2^x on the FMA pipe: round-to-nearest split, degree-3 minimax for 2^f on [-0.5, 0.5], exponent add\nDEVI float ex2_poly(float x) {\n  const float t = x + 12582912.f;\n  const float f = x - (t - 12582912.f);\n  float p = fmaf(fmaf(fmaf(f, 0.0555041086648216f, 0.2402264923172690f), f, 0.6931471805599453f), f, 1.0f);\n  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));\n}\n// 2^x for x <= 9 feeding an FP8 P: the FMA pipe does the split and the polynomial, IMAD the exponent\n// add (no ALU work); x is floored at -32 by an FFMA-free trick: inputs below give a tiny positive value.\nDEVI float ex2_poly8(float x) {\n  x = fmaxf(x, -32.f);\n  const float t = x + 12582912.f;\n  const float f = x - (t - 12582912.f);\n  const float p = fmaf(fmaf(fmaf(f, 0.0555041086648216f, 0.2402264923172690f), f, 0.6931471805599453f), f, 1.0f);\n  int r;\n  asm("mad.lo.s32 %0, %1, 8388608, %2;" : "=r"(r) : "r"(__float_as_int(t)), "r"(__float_as_int(p)));\n  return __int_as_float(r);\n}\nDEVI u32 pack_bf16(float lo, float hi) {\n  u32 r;\n  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));\n  return r;\n}\nDEVI u16 f2_to_e4m3x2(float lo, float hi) {\n  u16 r;\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));\n  return r;\n}\nDEVI float e4m3_to_f(u8 b) {\n  u16 in = b;\n  u32 r;\n  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(in));\n  return __half2float(__ushort_as_half((u16)(r & 0xFFFF)));\n}\n// -m as two E4M3 bytes (hi, lo) for the bias k-step: returns the byte pair and sets m to the\n// value the pair represents, so the offset actually applied is known exactly\nDEVI u32 bias_pair(float& m) {\n  const u16 h = f2_to_e4m3x2(-m, 0.f) & 0xFF;\n  const float hv = e4m3_to_f((u8)h);\n  const u16 l = f2_to_e4m3x2(-m - hv, 0.f) & 0xFF;\n  m = -(hv + e4m3_to_f((u8)l));\n  return (u32)h | ((u32)l << 8);\n}\n\nstruct Params {\n  const __nv_bfloat16* qkv;    // [T][2304]\n  u8* q8;                      // [T][16][64] FP8, pre-scaled\n  u8* k_cache;                 // flat rows [rows][2][64]\n  u8* v_cache;\n  const long long* cache_loc;  // [T]\n  const int* page_table;       // [B][max_pages]\n  const int* seq_lens;         // [B] cached tokens per request\n  const float* k_scale;\n  const float* v_scale;\n  const float* inv_freq;       // [32]\n  u8* kp;                      // [B][2][NTA][128][64] FP8 swizzled\n  u8* vp;                      // [B][2][NTA][64 d][128 keys] FP8 V^T, keys permuted per 16, 128B-swizzled\n  int* ctab;                   // [B][NQB + 1] tile prefix per request\n  __nv_bfloat16* out;          // [T][1024]\n  float* oacc;                 // [T][16][64]\n  float* lacc;                 // [T][16]\n  int* cnt;                    // [B][2][NQB][ATT_CW]\n  int B, L, window, rope, page, max_pages, nta, nqb;\n  float qscale;\n  int part;                    // kv_pack: 0 every tile, 1 tiles of cached keys only (+ ctab), 2 the rest\n  const float* rope_tab;       // [npos][32] (cos, sin)\n  int npos;\n  int unit;                    // attn_fwd: whole-unit scheduling (see for_segments)\n  int direct_new;              // qkv_post2 also writes the new keys into kp / vp (kv_pack part 3 does the rest)                // sm_scale * qk_scale_factor * log2(e)\n  float* hacc; float* hl;      // split-unit handoff scratch [2048][16][64], [2048][16] (never needs zeroing)\n  float* pslot;                // ATT_COMB 2: stream-K partials [B][G][first|last][CW][128 thr x 34] (null: atomics)\n  int agrid; int* sktab;       // ATT_COMB 3: attn_fwd\'s grid (attn_comb finds a block\'s parts from it); cost-aware split tables\n};\n\n// ---------------------------------------------------------------------------------------------\n// qkv_post: one block per token, one warp per head vector (16 q, 2 k, 2 v), two elements per lane.\nextern "C" __global__ void __launch_bounds__(640) qkv_post(Params p) {\n  const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;\n  const int b = t / p.L, i = t % p.L;\n  const int pos = p.seq_lens[b] + i;\n  const __nv_bfloat16* row = p.qkv + (size_t)t * 2304;\n  int col;\n  if (w < 16) col = w * 64;\n  else if (w < 18) col = 1024 + (w - 16) * 64;\n  else col = 1152 + (w - 18) * 64;\n  __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(row + col + 2 * lane);\n  float x0 = __low2float(xv), x1 = __high2float(xv);\n  if (w < 18) {\n    float ss = x0 * x0 + x1 * x1;\n#pragma unroll\n    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);\n    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);\n    x0 *= r; x1 *= r;\n    if (p.rope) {\n      const float ang = (float)pos * p.inv_freq[lane];\n      float sn, cs;\n      sincosf(ang, &sn, &cs);\n      const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;\n      x0 = y0; x1 = y1;\n    }\n  }\n  if (w < 16) {\n    const float c = p.qscale * p.k_scale[0];\n    u16 q = f2_to_e4m3x2(x0 * c, x1 * c);\n    *reinterpret_cast<u16*>(p.q8 + (size_t)t * 1024 + w * 64 + 2 * lane) = q;\n  } else {\n    const long long rowi = p.cache_loc[t];\n    const int h = (w < 18) ? (w - 16) : (w - 18);\n    const float inv = 1.f / ((w < 18) ? p.k_scale[0] : p.v_scale[0]);\n    u16 q = f2_to_e4m3x2(x0 * inv, x1 * inv);\n    u8* dst = ((w < 18) ? p.k_cache : p.v_cache) + rowi * 128 + h * 64 + 2 * lane;\n    *reinterpret_cast<u16*>(dst) = q;\n  }\n}\n\nDEVI int base_tile(const struct Params& p, int L0);\n// qkv_post2: one warp per token. Pass ps (0..4) covers head vectors 4 ps .. 4 ps + 3 (16 q, then 2 k,\n// 2 v: columns hv * 64), 8 lanes per vector and 8 elements per lane (16-byte loads). RoPE takes\n// cos/sin from a table built like SGLang\'s (FP32 pos * inv_freq), sincosf past its end.\nextern "C" __global__ void __launch_bounds__(256) qkv_post2(Params p) {\n  // PDL: the projection (previous grid) must be complete; attn_fwd may launch now (its prologue\n  // overlaps this grid; it waits for us before reading q8 / the packed tiles)\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;\n  if (t >= p.B * p.L) return;\n  const int b = t / p.L, i = t % p.L;\n  const int pos = p.seq_lens[b] + i;\n  const int sub = lane & 7, hvl = lane >> 3;\n  float cs[4], sn[4];\n  if (p.rope) {\n    if (pos < p.npos) {\n      const float4* tb = reinterpret_cast<const float4*>(p.rope_tab + ((size_t)pos * 32 + 4 * sub) * 2);\n      const float4 a = tb[0], c = tb[1];   // (cos, sin) pairs for freqs 4 sub .. 4 sub + 3\n      cs[0] = a.x; sn[0] = a.y; cs[1] = a.z; sn[1] = a.w; cs[2] = c.x; sn[2] = c.y; cs[3] = c.z; sn[3] = c.w;\n    } else {\n#pragma unroll\n      for (int k = 0; k < 4; ++k) sincosf((float)pos * p.inv_freq[4 * sub + k], &sn[k], &cs[k]);\n    }\n  }\n  const long long rowi = p.cache_loc[t];\n  const float cq = p.qscale * p.k_scale[0], ik = 1.f / p.k_scale[0], iv = 1.f / p.v_scale[0];\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n  const __nv_bfloat16* row = p.qkv + (size_t)t * 2304;\n  uint4 raw[5];\n#pragma unroll\n  for (int ps = 0; ps < 5; ++ps) raw[ps] = *reinterpret_cast<const uint4*>(row + (4 * ps + hvl) * 64 + 8 * sub);\n#pragma unroll\n  for (int ps = 0; ps < 5; ++ps) {\n    const int hv = 4 * ps + hvl;\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw[ps]);\n    float x[8];\n#pragma unroll\n    for (int k = 0; k < 4; ++k) { x[2 * k] = __low2float(h2[k]); x[2 * k + 1] = __high2float(h2[k]); }\n    if (hv < 18) {\n      float ss = 0.f;\n#pragma unroll\n      for (int k = 0; k < 8; ++k) ss += x[k] * x[k];\n      ss += __shfl_xor_sync(0xffffffff, ss, 1);\n      ss += __shfl_xor_sync(0xffffffff, ss, 2);\n      ss += __shfl_xor_sync(0xffffffff, ss, 4);\n      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);\n#pragma unroll\n      for (int k = 0; k < 8; ++k) x[k] *= r;\n      if (p.rope) {\n#pragma unroll\n        for (int k = 0; k < 4; ++k) {\n          const float y0 = x[2 * k] * cs[k] - x[2 * k + 1] * sn[k], y1 = x[2 * k] * sn[k] + x[2 * k + 1] * cs[k];\n          x[2 * k] = y0; x[2 * k + 1] = y1;\n        }\n      }\n    }\n    const float sc = hv < 16 ? cq : (hv < 18 ? ik : iv);\n    u32 lo = (u32)f2_to_e4m3x2(x[0] * sc, x[1] * sc) | ((u32)f2_to_e4m3x2(x[2] * sc, x[3] * sc) << 16);\n    u32 hi = (u32)f2_to_e4m3x2(x[4] * sc, x[5] * sc) | ((u32)f2_to_e4m3x2(x[6] * sc, x[7] * sc) << 16);\n    u8* dst;\n    if (hv < 16) dst = p.q8 + (size_t)t * 1024 + hv * 64 + 8 * sub;\n    else if (hv < 18) dst = p.k_cache + rowi * 128 + (hv - 16) * 64 + 8 * sub;\n    else dst = p.v_cache + rowi * 128 + (hv - 18) * 64 + 8 * sub;\n    *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);\n    if (p.direct_new && hv >= 16) {\n      // the packed tiles too: tile and row of this key, relative to the request\'s first tile\n      const int L0 = p.seq_lens[b];\n      const int tl = pos / 128 - base_tile(p, L0), kk = pos & 127;\n      const size_t tix = (size_t)(b * 2 + ((hv - 16) & 1)) * p.nta + tl;\n      if (hv < 18) {\n        *reinterpret_cast<uint2*>(p.kp + tix * 8192 + kk * 64 + ((((sub >> 1) ^ ((kk >> 1) & 3))) << 4) + 8 * (sub & 1)) =\n            make_uint2(lo, hi);\n      } else {\n        // V^T byte of each d: tile position 16 un + e carries key 16 un + pi(e); e = pi^-1(kk & 15)\n        const int un = kk >> 4, kr = kk & 15;\n        const int e = 4 * ((kr & 7) >> 1) + 2 * (kr >> 3) + (kr & 1);\n        u8* vb = p.vp + tix * 8192 + e;\n        const u32 wv[2] = {lo, hi};\n#pragma unroll\n        for (int q = 0; q < 8; ++q) {\n          const int d = 8 * sub + q;\n          vb[d * 128 + ((un ^ (d & 7)) << 4)] = (u8)(wv[q >> 2] >> (8 * (q & 3)));\n        }\n      }\n    }\n  }\n}\n\n// Visible key range [lo, hi) of query block qb of request b (absolute positions), and the\n// request\'s first packed tile.\nDEVI void qb_range(const Params& p, int L0, int qb, int& lo, int& hi) {\n  const int i0 = qb * ATT_QB, i1 = min(qb * ATT_QB + ATT_QB, p.L);\n  hi = L0 + i1;\n  lo = p.window ? max(0, L0 + i0 - (p.window - 1)) : 0;\n}\nDEVI int base_tile(const Params& p, int L0) { return p.window ? max(0, L0 - (p.window - 1)) / 128 : 0; }\n// Work order of query blocks: short and long causal blocks alternate (0, n-1, 1, n-2, ...), so every\n// CTA\'s even share of tiles holds about as many blocks (and per-block costs) as any other.\nDEVI int qb_of(int i, int nqb) { return (i & 1) ? nqb - 1 - (i >> 1) : (i >> 1); }\n\n// ---------------------------------------------------------------------------------------------\n// kv_pack: blocks [0, B*2*nta) pack one (request, head, tile); the last B blocks build ctab.\n#ifndef KVP_ILP\n#define KVP_ILP 0           // 1: page-table reads, cache reads and stores in three batches\n#endif\n#ifndef KVP_OLD\n#define KVP_OLD 0           // 1: the byte-gather V transpose (8-way bank conflicts)\n#endif\n// staged V: 128 key rows of 16 words at a 17-word stride; the transpose reads word w of 16 keys\n// per thread (lanes: 16 w x 2 units, conflict-free) and turns 4 x 4 byte blocks with PRMT\nDEVI u32 prmt(u32 a, u32 b, u32 sel) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }\nextern "C" __global__ void __launch_bounds__(256) kv_pack(Params p) {\n  __shared__ u32 vsw[128 * 17];\n  u8 (&vs)[128][68] = *reinterpret_cast<u8 (*)[128][68]>(vsw);\n  const int nblk = p.B * 2 * p.nta;\n  const int tid = threadIdx.x;\n  if ((int)blockIdx.x < p.B) {   // the ctab / split-table blocks come first\n    if (p.part == 2) return;\n    const int b = blockIdx.x; (void)nblk;\n    const int L0 = p.seq_lens[b];\n    const int bt = base_tile(p, L0);\n    // prefix over query blocks (sequential per 256-wide chunk with a block scan)\n    __shared__ int part[256];\n    int carry = 0;\n    for (int q0 = 0; q0 < p.nqb; q0 += 256) {\n      const int qi = q0 + tid;\n      int n = 0;\n      if (qi < p.nqb) {\n        int lo, hi;\n        qb_range(p, L0, qb_of(qi, p.nqb), lo, hi);\n        n = (hi + 127) / 128 - lo / 128;\n      }\n      part[tid] = n;\n      __syncthreads();\n      for (int o = 1; o < 256; o <<= 1) {\n        int v = tid >= o ? part[tid - o] : 0;\n        __syncthreads();\n        part[tid] += v;\n        __syncthreads();\n      }\n      if (qi < p.nqb) { p.ctab[b * (p.nqb + 1) + qi + 1] = carry + part[tid]; if (qi + 1 < 128 * 17) vsw[qi + 1] = (u32)(carry + part[tid]); }\n      carry += part[255];\n      __syncthreads();\n    }\n    if (tid == 0) p.ctab[b * (p.nqb + 1)] = 0;\n    (void)bt; if (p.sktab && !p.window) { if (tid == 0) vsw[0] = 0u; __syncthreads(); const int G = p.agrid, nq = p.nqb; const int* cs = reinterpret_cast<const int*>(vsw); const int wh = cs[nq]; const long long C = 2LL * wh + (long long)ATT_SK_BETA * 2 * nq; int* tb = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb); for (int k = tid; k <= G; k += 256) { int s = 0; if (k >= G) s = 2 * wh; else if (k > 0) { const long long T = (C * k + G - 1) / G; int lo = 0, hi = 2 * nq - 1; while (lo < hi) { const int mid = (lo + hi) >> 1; const int mh = mid >= nq; const int X1 = mh * wh + cs[mid - mh * nq + 1]; if ((long long)X1 - 1 + (long long)ATT_SK_BETA * mid >= T) hi = mid; else lo = mid + 1; } const int lh = lo >= nq; const int X0 = lh * wh + cs[lo - lh * nq]; s = (int)min((long long)(2 * wh), max((long long)X0, T - (long long)ATT_SK_BETA * lo)); } tb[k] = s; } for (int u = tid; u < 2 * nq; u += 256) { const int hh = u >= nq, qq = u - hh * nq; const int X0 = hh * wh + cs[qq], X1 = hh * wh + cs[qq + 1]; const int c0 = (int)(((long long)X0 + (long long)ATT_SK_BETA * u) * G / C), c1 = (int)(((long long)X1 - 1 + (long long)ATT_SK_BETA * u) * G / C); const int fl = (X0 > 0 && (int)(((long long)X0 - 1 + (long long)ATT_SK_BETA * (u - 1)) * G / C) == c0) ? 1 : 0; tb[G + 1 + 3 * u] = c0; tb[G + 1 + 3 * u + 1] = c1; tb[G + 1 + 3 * u + 2] = fl; } }\n    return;\n  }\n  const int bx_ = (int)blockIdx.x - p.B; const int tile = bx_ % p.nta, h = (bx_ / p.nta) & 1, b = bx_ / (2 * p.nta);\n  const int L0 = p.seq_lens[b];\n  const int total = L0 + p.L;\n  const int lo_req = p.window ? max(0, L0 - (p.window - 1)) : 0;\n  const int k0 = (base_tile(p, L0) + tile) * 128;\n  u8* kd = p.kp + ((size_t)(b * 2 + h) * p.nta + tile) * 8192;\n  u8* vd = p.vp + ((size_t)(b * 2 + h) * p.nta + tile) * 8192;\n  if (k0 >= total) return;\n  // part 1 runs beside the QKV projection: only tiles of keys already in the cache\n  if ((p.part == 1 && k0 + 128 > L0) || (p.part == 2 && k0 + 128 <= L0)) return;\n  if (p.part == 3 && k0 >= L0 && k0 + 128 <= total) return;   // all new keys: qkv_post2 packs them\n  const bool mixed = p.part == 3 && k0 + 128 > L0;            // some keys here are new: skip their bytes\n  // K: 128 keys x 4 chunks of 16 B; V into shared memory\n#if KVP_ILP\n  // both units\' page-table reads, then all four cache reads, then the stores: two dependent\n  // round trips per thread instead of four (the compiler cannot move loads above the stores)\n  {\n    int pg[2];\n    bool ok[2];\n#pragma unroll\n    for (int r = 0; r < 2; ++r) {\n      const int pos = k0 + ((tid + 256 * r) >> 2);\n      ok[r] = pos < total && pos >= lo_req;\n      pg[r] = ok[r] ? __ldg(p.page_table + b * p.max_pages + pos / p.page) : 0;\n    }\n    uint4 kv[2], vv[2];\n#pragma unroll\n    for (int r = 0; r < 2; ++r) {\n      const int u = tid + 256 * r, kk = u >> 2, c = u & 3, pos = k0 + kk;\n      kv[r] = vv[r] = make_uint4(0, 0, 0, 0);\n      if (ok[r]) {\n        const long long rowi = (long long)pg[r] * p.page + pos % p.page;\n        kv[r] = __ldg(reinterpret_cast<const uint4*>(p.k_cache + rowi * 128 + h * 64 + c * 16));\n        vv[r] = __ldg(reinterpret_cast<const uint4*>(p.v_cache + rowi * 128 + h * 64 + c * 16));\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < 2; ++r) {\n      const int u = tid + 256 * r, kk = u >> 2, c = u & 3, pos = k0 + kk;\n      if (!(mixed && pos >= L0 && pos < total)) *reinterpret_cast<uint4*>(kd + kk * 64 + ((c ^ ((kk >> 1) & 3)) << 4)) = kv[r];\n      u32* vrow = vsw + kk * 17 + c * 4;\n      vrow[0] = vv[r].x; vrow[1] = vv[r].y; vrow[2] = vv[r].z; vrow[3] = vv[r].w;\n    }\n  }\n#else\n  for (int u = tid; u < 512; u += 256) {\n    const int kk = u >> 2, c = u & 3, pos = k0 + kk;\n    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);\n    if (pos < total && pos >= lo_req) {\n      const long long rowi = (long long)p.page_table[b * p.max_pages + pos / p.page] * p.page + pos % p.page;\n      kv = *reinterpret_cast<const uint4*>(p.k_cache + rowi * 128 + h * 64 + c * 16);\n      vv = *reinterpret_cast<const uint4*>(p.v_cache + rowi * 128 + h * 64 + c * 16);\n    }\n    if (!(mixed && pos >= L0 && pos < total)) *reinterpret_cast<uint4*>(kd + kk * 64 + ((c ^ ((kk >> 1) & 3)) << 4)) = kv;\n    u32* vrow = vsw + kk * 17 + c * 4;\n    vrow[0] = vv.x; vrow[1] = vv.y; vrow[2] = vv.z; vrow[3] = vv.w;\n  }\n#endif\n  __syncthreads();\n#if !KVP_OLD\n  if (tid < 128) {\n    const int w = tid & 15, un = tid >> 4;\n    u32 x[16];\n#pragma unroll\n    for (int e = 0; e < 16; ++e) x[e] = vsw[(16 * un + e) * 17 + w];\n    // out row d = 4 w + j, word q: bytes j of keys 2q, 2q+1, 2q+8, 2q+9 (pi of e = 4 q + 0..3)\n    u32 o[4][4];\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      const u32 t0 = prmt(x[2 * q], x[2 * q + 1], 0x5140), t1 = prmt(x[2 * q], x[2 * q + 1], 0x7362);\n      const u32 t2 = prmt(x[2 * q + 8], x[2 * q + 9], 0x5140), t3 = prmt(x[2 * q + 8], x[2 * q + 9], 0x7362);\n      o[0][q] = prmt(t0, t2, 0x5410); o[1][q] = prmt(t0, t2, 0x7632);\n      o[2][q] = prmt(t1, t3, 0x5410); o[3][q] = prmt(t1, t3, 0x7632);\n    }\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      const int d = 4 * w + j;\n      u8* dst = vd + d * 128 + ((un ^ (d & 7)) << 4);\n      if (!mixed) {\n        *reinterpret_cast<uint4*>(dst) = make_uint4(o[j][0], o[j][1], o[j][2], o[j][3]);\n      } else {\n#pragma unroll\n        for (int e = 0; e < 16; ++e) {\n          const int pos = k0 + 16 * un + 2 * (e >> 2) + (e & 1) + 8 * ((e >> 1) & 1);\n          if (!(pos >= L0 && pos < total)) dst[e] = (u8)(o[j][e >> 2] >> (8 * (e & 3)));\n        }\n      }\n    }\n  }\n  return;\n#endif\n  // V^T: row d, 16-byte unit un holds tile positions 16 un + e, e = 0..15, which carry key\n  // 16 un + pi(e), pi(e) = 2 (e >> 2) + (e & 1) + 8 ((e >> 1) & 1): the order a thread\'s FP8 P\n  // fragment takes the S accumulator\'s columns in. Unit un sits at (un ^ (d & 7)) (128B swizzle).\n  for (int u = tid; u < 512; u += 256) {\n    const int d = u >> 3, un = u & 7;\n    u32 w[4];\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      u32 x = 0;\n#pragma unroll\n      for (int e2 = 0; e2 < 4; ++e2) {\n        const int e = q * 4 + e2;\n        const int key = 16 * un + 2 * (e >> 2) + (e & 1) + 8 * ((e >> 1) & 1);\n        x |= (u32)vs[key][d] << (8 * e2);\n      }\n      w[q] = x;\n    }\n    u8* dst = vd + d * 128 + ((un ^ (d & 7)) << 4);\n    if (!mixed) {\n      *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);\n    } else {\n#pragma unroll\n      for (int e = 0; e < 16; ++e) {\n        const int pos = k0 + 16 * un + 2 * (e >> 2) + (e & 1) + 8 * ((e >> 1) & 1);\n        if (!(pos >= L0 && pos < total)) dst[e] = (u8)(w[e >> 2] >> (8 * (e & 3)));\n      }\n    }\n  }\n}\n\n// ---------------------------------------------------------------------------------------------\n// attn_fwd\nstruct Seg { int b, h, qb, qi, t0, n, full; };\n\n// The CTA\'s work in request b: tiles [s, e) of the request\'s (head-major, block, tile) order.\nDEVI bool seg_at(const Params& p, int b, int x, int e, Seg& sg) {\n  const int* ct = p.ctab + b * (p.nqb + 1);\n  const int wh = ct[p.nqb];\n  sg.b = b;\n  sg.h = x >= wh;\n  const int xr = x - sg.h * wh;\n  // binary search: last qb with ct[qb] <= xr\n  int lo = 0, hi = p.nqb;\n  while (hi - lo > 1) {\n    const int mid = (lo + hi) >> 1;\n    if (ct[mid] <= xr) lo = mid; else hi = mid;\n  }\n  sg.qb = qb_of(lo, p.nqb);\n  sg.qi = lo;\n  const int u = xr - ct[lo], nt = ct[lo + 1] - ct[lo];\n  sg.t0 = u;\n  sg.n = min(e - x, nt - u);\n  sg.full = (u == 0 && sg.n == nt);\n  return true;\n}\n\nDEVI void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }\n\n// The CTA\'s segments, in order. Stream-K (default): each request\'s tiles split evenly over the CTAs.\n// Unit mode (p.unit): whole (request, kv head, query block) units dealt round-robin, no partial\n// sums, for short blocks of equal length (sliding layers).\ntemplate <class F> DEVI void for_segments(const Params& p, int cta, int G, F&& f) {\n  if (p.unit) {\n    // p.unit = S: each unit\'s tiles split into S near-equal parts (partial sums when S > 1)\n    const int S = p.unit, U = p.B * 2 * p.nqb * S;\n    for (int us = cta; us < U; us += G) {\n      Seg sg;\n      const int u = us / S, part = us % S;\n      const int b = u / (2 * p.nqb), r = u % (2 * p.nqb);\n      const int* ct = p.ctab + b * (p.nqb + 1);\n      sg.b = b; sg.h = r / p.nqb; sg.qi = r % p.nqb; sg.qb = qb_of(sg.qi, p.nqb);\n      const int nt = ct[sg.qi + 1] - ct[sg.qi];\n      if (S == 2 && ATT_USHIFT > 0) {\n        // the first half (which hands over) gets ATT_USHIFT fewer tiles: it finishes before the second\n        // half wants its partial, so the second half\'s merge does not wait\n        const int mid = max(1, (nt - ATT_USHIFT) / 2);\n        sg.t0 = part ? mid : 0; sg.n = part ? nt - mid : mid;\n      } else {\n        sg.t0 = nt * part / S; sg.n = nt * (part + 1) / S - sg.t0;\n      }\n      sg.full = sg.n == nt;\n      if (sg.n > 0) f(sg);\n    }\n    return;\n  }\n  for (int b = 0; b < p.B; ++b) {\n    const int W = 2 * p.ctab[b * (p.nqb + 1) + p.nqb];\n    const int* tb_ = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb); const int s = p.sktab ? tb_[cta] : (int)((long long)W * cta / G), e = p.sktab ? tb_[cta + 1] : (int)((long long)W * (cta + 1) / G);\n    for (int x = s; x < e;) {\n      Seg sg;\n      seg_at(p, b, x, e, sg);\n      x += sg.n;\n      f(sg);\n    }\n  }\n}\n\n#ifdef ATT_TRACE\nDEVI unsigned long long gtimer_ns() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }\n#define ATR(k) do { if (threadIdx.x == 128) reinterpret_cast<unsigned long long*>(p.hacc + 2048 * 16 * 64 - 8192)[blockIdx.x * 8 + (k)] = gtimer_ns(); } while (0)\n#else\n#define ATR(k) do {} while (0)\n#endif\n#if ATT_COMB == 3\n// A split block\'s combine and epilogue: the sum of its parts\' slots (CTAs c0..c1 of the stream-K\n// partition), then attn_fwd\'s epilogue. Out of line: in attn_fwd it runs on the last part to arrive\n// and must not touch the tile loop\'s register allocation.\n__device__ __noinline__ void comb_block(const float* __restrict__ pslot, const int* __restrict__ ctab,\n    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out, float vsc, int G, int nqb, int L,\n    int b, int h, int qi, int c, int c0, int c1, int X0, int W) {\n  const int lt = threadIdx.x & 127, warp = lt >> 5, lane = lt & 31, g = lane >> 2, tq = lane & 3;\n  float o[8][4], la = 0.f, lb = 0.f;\n#pragma unroll\n  for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;\n  for (int k = c0; k <= c1; ++k) {\n    const int kind = W < 0 ? ((k == c0 && X0) ? 1 : 0) : ((int)((long long)W * k / G) >= X0 ? 0 : 1);   // W < 0: X0 is the table\'s first-part flag\n    const float* sk = pslot + ((((size_t)b * G + k) * 2 + kind) * ATT_CW + c) * (128 * 34);\n#pragma unroll\n    for (int j = 0; j < 8; ++j) {\n      const float4 v = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);\n      o[j][0] += v.x; o[j][1] += v.y; o[j][2] += v.z; o[j][3] += v.w;\n    }\n    const float2 l2 = __ldcg(reinterpret_cast<const float2*>(sk + 8 * 128 * 4) + lt);\n    la += l2.x; lb += l2.y;\n  }\n  const int qb = qb_of(qi, nqb);\n  const int tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;\n  const int ia = qb * ATT_QB + tok_a, ib = qb * ATT_QB + tok_b;\n  const bool va = ia < L, vb = ib < L;\n  const int hg = h * 8 + g;\n  const size_t ta = (size_t)(b * L + ia), tb = (size_t)(b * L + ib);\n  const float ra = la / vsc, rb = lb / vsc;\n  float sa = 0.f, sb = 0.f;\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    // Move normalization scale into epsilon, retaining its full value.\n    sa += o[j][0] * o[j][0] + o[j][1] * o[j][1];\n    sb += o[j][2] * o[j][2] + o[j][3] * o[j][3];\n  }\n  sa += __shfl_xor_sync(0xffffffff, sa, 1); sa += __shfl_xor_sync(0xffffffff, sa, 2);\n  sb += __shfl_xor_sync(0xffffffff, sb, 1); sb += __shfl_xor_sync(0xffffffff, sb, 2);\n  const float na = copysignf(rsqrtf(sa * (1.f / 64.f) + 1e-5f * ra * ra), ra), nb = copysignf(rsqrtf(sb * (1.f / 64.f) + 1e-5f * rb * rb), rb);\n  const __nv_bfloat16* gra = qkv + ta * 2304 + 1280 + hg * 64;\n  const __nv_bfloat16* grb = qkv + tb * 2304 + 1280 + hg * 64;\n  __nv_bfloat16* oua = out + ta * 1024 + hg * 64;\n  __nv_bfloat16* oub = out + tb * 1024 + hg * 64;\n  u32 gva[8], gvb[8];\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    const int d = j * 8 + 2 * tq;\n    gva[j] = va ? __ldg(reinterpret_cast<const unsigned int*>(gra + d)) : 0u;\n    gvb[j] = vb ? __ldg(reinterpret_cast<const unsigned int*>(grb + d)) : 0u;\n  }\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    const int d = j * 8 + 2 * tq;\n    if (va) {\n      const float g0 = __fdividef(1.f, 1.f + __expf(-bf_lo_f(gva[j]))), g1 = __fdividef(1.f, 1.f + __expf(-bf_hi_f(gva[j])));\n      *reinterpret_cast<__nv_bfloat162*>(oua + d) = __floats2bfloat162_rn(o[j][0] * na * g0, o[j][1] * na * g1);\n    }\n    if (vb) {\n      const float g0 = __fdividef(1.f, 1.f + __expf(-bf_lo_f(gvb[j]))), g1 = __fdividef(1.f, 1.f + __expf(-bf_hi_f(gvb[j])));\n      *reinterpret_cast<__nv_bfloat162*>(oub + d) = __floats2bfloat162_rn(o[j][2] * nb * g0, o[j][3] * nb * g1);\n    }\n  }\n}\n#endif\n\nextern "C" __global__ void __launch_bounds__(128 * (1 + ATT_CW), 1) attn_fwd(Params p) {\n  ATR(0);\n  extern __shared__ __align__(1024) u8 smem[];\n  // layout: stages [NS][K 8 KB | V^T 8 KB + 1 KB of ones rows] at 1024-aligned offsets, then barriers\n  const u32 sbase = smem_addr(smem);\n  const u32 bars = sbase + ATT_NS * 18432;\n  volatile int* flag = reinterpret_cast<volatile int*>(smem + ATT_NS * 18432 + 16 * ATT_NS);\n  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;\n  if (tid == 0) {\n    for (int s = 0; s < ATT_NS; ++s) {\n      mbar_init(bars + 16 * s, 1);\n      mbar_init(bars + 16 * s + 8, ATT_CW);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  // the ones rows (V^T rows 64..71) of every stage: FP8 1.0 = 0x38\n  for (int i = tid; i < ATT_NS * 256; i += blockDim.x)\n    reinterpret_cast<u32*>(smem + (i >> 8) * 18432 + 16384)[i & 255] = 0x38383838u;\n#if ATT_BIAS\n  // bias tile: row r holds 1.0, 1.0 at k = 0, 1; 32B swizzle moves rows 4..7 of each group to chunk 1\n  const u32 ones_off = (ATT_NS * 18432 + 16 * ATT_NS + 64 + 1023) & ~1023u;\n  for (int i = tid; i < 1024; i += blockDim.x) {\n    const int r = i >> 3, w = i & 7;   // 8 words per 32-byte row\n    reinterpret_cast<u32*>(smem + ones_off)[i] = (w == 4 * ((r >> 2) & 1)) ? 0x3838u : 0u;\n  }\n#endif\n  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n  __syncthreads();\n#if !ATT_EARLYKV\n  asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: qkv_post2\'s q8 / packed keys complete\n  { unsigned nsm; asm("mov.u32 %0, %%nsmid;" : "=r"(nsm));   // sk2: the o_proj GEMM may launch\n    if (p.window == 0 || gridDim.x >= nsm) asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\n#endif\n  ATR(1);\n  const int G = gridDim.x, cta = blockIdx.x;\n\n  if (wg == 0) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");\n    if (tid != 0) return;\n    int it = 0;\n#if ATT_EARLYKV\n    // PDL: tiles of cached keys only (packed by kv_pack, a full dependency of this grid) stream into the\n    // fresh ring before the wait for qkv_post2; the first tile holding new keys, or a reused slot, waits\n    bool waited = false;\n#endif\n    for_segments(p, cta, G, [&](const Seg& sg) {\n      const int b = sg.b;\n      const int L0 = p.seq_lens[b];\n        int lo, hi;\n        qb_range(p, L0, sg.qb, lo, hi);\n        const int bt0 = base_tile(p, L0);\n        const int tfirst = lo / 128 - bt0 + sg.t0;\n        for (int j = 0; j < sg.n; ++j, ++it) {\n          const int st = it % ATT_NS;\n#if ATT_EARLYKV\n          if (!waited && (it >= ATT_NS || (bt0 + tfirst + j) * 128 + 128 > L0)) {\n            asm volatile("griddepcontrol.wait;" ::: "memory");\n            waited = true;\n          }\n#endif\n          mbar_wait(bars + 16 * st + 8, ((it / ATT_NS) & 1) ^ 1);\n          const u32 full = bars + 16 * st;\n          mbar_arrive_tx(full, 16384);\n          const size_t tix = (size_t)(b * 2 + sg.h) * p.nta + tfirst + j;\n          bulk_g2s(sbase + st * 18432, p.kp + tix * 8192, 8192, full);\n          bulk_g2s(sbase + st * 18432 + 8192, p.vp + tix * 8192, 8192, full);\n        }\n    });\n    return;\n  }\n\n  // consumers: warpgroup c = wg - 1 handles tokens qb*16 + c*8 + (0..7); thread rows g, g+8\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(ATT_CREG) : "memory");\n#if ATT_EARLYKV\n  asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: qkv_post2\'s q8 (and its packed keys) complete\n#endif\n  const int c = wg - 1, warp = lt >> 5, lane = lt & 31;\n  if (ATT_PP && c == ATT_CW - 1) named_arrive(8, 256);\n  const int g = lane >> 2, tq = lane & 3;\n  // stage 0 descriptors; a stage\'s are these plus its offset (18432 B = 1152 descriptor units)\n  const u64 dk0 = desc_k(sbase), dv0 = desc_v(sbase + 8192);\n#if ATT_BIAS\n  const u64 d_one = desc_one(sbase + ((ATT_NS * 18432 + 16 * ATT_NS + 64 + 1023) & ~1023u));\n#endif\n  const int tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;   // tokens of rows g and g+8 (within the block)\n  const int head = g;                                      // head within the KV group\n  int it = 0;\n  for_segments(p, cta, G, [&](const Seg& sg) {\n      const int b = sg.b;\n      const int L0 = p.seq_lens[b];\n      int lo, hi;\n      qb_range(p, L0, sg.qb, lo, hi);\n      const int bt = base_tile(p, L0);\n      const int ia = sg.qb * ATT_QB + tok_a, ib = sg.qb * ATT_QB + tok_b;   // token index in the request\n      const bool va = ia < p.L, vb = ib < p.L;\n      const int pa = L0 + ia, pb = L0 + ib;                          // query positions\n      const int hg = sg.h * 8 + head; const int* kp_ = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb) + G + 1 + 3 * (sg.h * p.nqb + sg.qi); const int kpf_ = p.sktab ? ((cta == kp_[0] && kp_[2]) ? 1 : 0) : 0;   // global q head; slot kind from the split table\n      // Q fragments: rows (tok_a, head), (tok_b, head); k = 32 ks + {4tq..4tq+3, 16+4tq..}\n      u32 qa[2][4];\n      {\n        const u8* ra = p.q8 + ((size_t)(b * p.L + ia) * 16 + hg) * 64;\n        const u8* rb = p.q8 + ((size_t)(b * p.L + ib) * 16 + hg) * 64;\n#pragma unroll\n        for (int ks = 0; ks < 2; ++ks) {\n          qa[ks][0] = va ? *reinterpret_cast<const u32*>(ra + 32 * ks + 4 * tq) : 0u;\n          qa[ks][1] = vb ? *reinterpret_cast<const u32*>(rb + 32 * ks + 4 * tq) : 0u;\n          qa[ks][2] = va ? *reinterpret_cast<const u32*>(ra + 32 * ks + 16 + 4 * tq) : 0u;\n          qa[ks][3] = vb ? *reinterpret_cast<const u32*>(rb + 32 * ks + 16 + 4 * tq) : 0u;\n        }\n      }\n      ATR(2);\n      float o[9][4];\n#pragma unroll\n      for (int j = 0; j < 9; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;\n      float la = 0.f, lb = 0.f;\n#if ATT_BIAS\n      // S arrives as S - m (the bias k-step); m starts at 0 and is set from the first finite max\n      float ma = 0.f, mb = 0.f;\n      bool seta = false, setb = false;\n      u32 bia = 0u, bib = 0u;              // A fragment of -m (tq == 0 lanes only)\n#else\n      float ma = -1e30f, mb = -1e30f;     // P = 2^(S - m): m trails the running row max by 8\n#endif\n      float sca = 1.f, scb = 1.f;         // O rescale owed for the latest max change\n      bool resc = false;\n      const int tfirst = lo / 128 - bt + sg.t0;\n      // rows\' visible key windows (absolute positions)\n      const int wa_lo = p.window ? pa - (p.window - 1) : 0, wb_lo = p.window ? pb - (p.window - 1) : 0;\n      const int it0 = it, n = sg.n;\n      it += n;\n      const int pmin = L0 + sg.qb * ATT_QB, pmax = L0 + min(sg.qb * ATT_QB + ATT_QB - 1, p.L - 1);\n      u32 pf[4][4];\n      auto issue_qk = [&](float (&sacc)[16][4], int jt) {\n        const u32 itj = (u32)(it0 + jt), st = itj % ATT_NS;\n        mbar_wait(bars + 16 * st, (itj / ATT_NS) & 1);\n        const u64 dk = dk0 + (u64)(st * (18432 >> 4));\n        wg_fence();\n        wgmma_qk(sacc, qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk, 0);\n        wgmma_qk(sacc, qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + 2, 1);\n#if ATT_BIAS\n        wgmma_qk(sacc, bia, bib, 0u, 0u, d_one, 1);\n#endif\n        wg_commit();\n      };\n      auto issue_pv = [&](int jt) {\n        const u64 dv = dv0 + (u64)(((u32)(it0 + jt) % ATT_NS) * (18432 >> 4));\n#pragma unroll\n        for (int kc = 0; kc < 4; ++kc)\n          wgmma_pv(o, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);\n        wg_commit();\n      };\n      // split QK: half A (keys 0..63), half B (keys 64..127), one commit group each\n      auto issue_qk2 = [&](float (&sacc)[16][4], int jt) {\n        const u32 itj = (u32)(it0 + jt), st = itj % ATT_NS;\n        mbar_wait(bars + 16 * st, (itj / ATT_NS) & 1);\n        const u64 dk = dk0 + (u64)(st * (18432 >> 4));\n        wg_fence();\n        wgmma_qk64(&sacc[0][0], qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk, 0);\n        wgmma_qk64(&sacc[0][0], qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + 2, 1);\n        wg_commit();\n        wgmma_qk64(&sacc[8][0], qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk + 256, 0);\n        wgmma_qk64(&sacc[8][0], qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + 258, 1);\n        wg_commit();\n      };\n      // one 64-key half: mask, max, running-max update (rescaling half A\'s P if half B moves it), exp\n      auto softmax_half = [&](float (&sacc)[16][4], int jt, const int hf) {\n        const int k0 = (bt + tfirst + jt) * 128 + 64 * hf;\n        const bool masked = (k0 + 63 > pmin) || (p.window && k0 < pmax - (p.window - 1));\n        if (hf == 0) { sca = 1.f; scb = 1.f; }\n        if (masked) {\n#pragma unroll\n          for (int i = 0; i < 8; ++i) {\n            const int n8 = 8 * hf + i, kc = k0 + i * 8 + 2 * tq;\n            if (!(kc <= pa && kc >= wa_lo)) sacc[n8][0] = -__int_as_float(0x7f800000);\n            if (!(kc + 1 <= pa && kc + 1 >= wa_lo)) sacc[n8][1] = -__int_as_float(0x7f800000);\n            if (!(kc <= pb && kc >= wb_lo)) sacc[n8][2] = -__int_as_float(0x7f800000);\n            if (!(kc + 1 <= pb && kc + 1 >= wb_lo)) sacc[n8][3] = -__int_as_float(0x7f800000);\n          }\n        }\n        float ma2c[2], mb2c[2];\n#pragma unroll\n        for (int k = 0; k < 2; ++k) {\n          ma2c[k] = fmaxf(sacc[8 * hf + k][0], sacc[8 * hf + k][1]);\n          mb2c[k] = fmaxf(sacc[8 * hf + k][2], sacc[8 * hf + k][3]);\n        }\n#pragma unroll\n        for (int i = 2; i < 8; ++i) {\n          ma2c[i & 1] = fmaxf(ma2c[i & 1], fmaxf(sacc[8 * hf + i][0], sacc[8 * hf + i][1]));\n          mb2c[i & 1] = fmaxf(mb2c[i & 1], fmaxf(sacc[8 * hf + i][2], sacc[8 * hf + i][3]));\n        }\n        float ta = fmaxf(ma2c[0], ma2c[1]), tb = fmaxf(mb2c[0], mb2c[1]);\n        ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 1)); ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 2));\n        tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 1)); tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 2));\n        const bool na = ta > ma + 8.f, nb = tb > mb + 8.f;\n        if (__any_sync(0xffffffff, na || nb)) {\n          const float ma2 = na ? ta - 8.f : ma, mb2 = nb ? tb - 8.f : mb;\n          const float fa = ex2_mufu(ma - ma2), fb = ex2_mufu(mb - mb2);\n          if (hf == 1) {\n#pragma unroll\n            for (int i = 0; i < 8; ++i) { sacc[i][0] *= fa; sacc[i][1] *= fa; sacc[i][2] *= fb; sacc[i][3] *= fb; }\n          }\n          sca *= fa; scb *= fb;\n          ma = ma2; mb = mb2;\n          resc = true;\n        }\n#pragma unroll\n        for (int i = 0; i < 8; ++i) {\n          const int n8 = 8 * hf + i;\n          sacc[n8][0] = ex2_mufu(sacc[n8][0] - ma); sacc[n8][1] = ex2_mufu(sacc[n8][1] - ma);\n          sacc[n8][2] = ex2_mufu(sacc[n8][2] - mb); sacc[n8][3] = ex2_mufu(sacc[n8][3] - mb);\n        }\n      };\n      // ---- f16 scores (ATT_F16S): S accumulates in f16 pairs; max, subtract, exp and the FP8 cast run on pairs\n      auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {\n        const u32 itj = (u32)(it0 + jt), st = itj % ATT_NS;\n        mbar_wait(bars + 16 * st, (itj / ATT_NS) & 1);\n        const u64 dk = dk0 + (u64)(st * (18432 >> 4));\n        wg_fence();\n        wgmma_qk_h(hs, qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk, 0);\n        wgmma_qk_h(hs, qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + 2, 1);\n        wg_commit();\n      };\n      auto softmax_h = [&](u32 (&hs)[16][2], int jt) {\n        const int k0 = (bt + tfirst + jt) * 128;\n        const bool masked = (k0 + 127 > pmin) || (p.window && k0 < pmax - (p.window - 1));\n        if (masked) {\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) {\n            const int kc = k0 + n8 * 8 + 2 * tq;\n            const u32 m0 = ((kc <= pa && kc >= wa_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pa && kc + 1 >= wa_lo) ? 0xFFFF0000u : 0u);\n            const u32 m1 = ((kc <= pb && kc >= wb_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pb && kc + 1 >= wb_lo) ? 0xFFFF0000u : 0u);\n            hs[n8][0] = (hs[n8][0] & m0) | (0xFC00FC00u & ~m0);\n            hs[n8][1] = (hs[n8][1] & m1) | (0xFC00FC00u & ~m1);\n          }\n        }\n#ifdef ATT_NOMAXH\n        // ablation only (timing; wrong results when a later tile\'s max grows): no max after tile 0\n        if (jt > 0) { resc = false; } else\n#endif\n        {\n        u32 xa[4], xb[4];\n#pragma unroll\n        for (int k = 0; k < 4; ++k) { xa[k] = hs[k][0]; xb[k] = hs[k][1]; }\n#pragma unroll\n        for (int n8 = 4; n8 < 16; ++n8) { xa[n8 & 3] = h2max(xa[n8 & 3], hs[n8][0]); xb[n8 & 3] = h2max(xb[n8 & 3], hs[n8][1]); }\n        const u32 pa2 = h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])), pb2 = h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3]));\n        float ta = fmaxf(h2_lo_f(pa2), h2_hi_f(pa2)), tb = fmaxf(h2_lo_f(pb2), h2_hi_f(pb2));\n#ifdef ATT_VOTEMAX\n        resc = __any_sync(0xffffffff, ta > ma + (8.f + ATT_RESC_TRIG) || tb > mb + (8.f + ATT_RESC_TRIG));\n        if (resc) {\n          ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 1)); ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 2));\n          tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 1)); tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 2));\n          const bool na = ta > ma + (8.f + ATT_RESC_TRIG), nb = tb > mb + (8.f + ATT_RESC_TRIG);\n          float ma2 = na ? ta - (8.f - ATT_HEADROOM) : ma, mb2 = nb ? tb - (8.f - ATT_HEADROOM) : mb;\n#else\n        ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 1)); ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 2));\n        tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 1)); tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 2));\n        const bool na = ta > ma + (8.f + ATT_RESC_TRIG), nb = tb > mb + (8.f + ATT_RESC_TRIG);\n        resc = __any_sync(0xffffffff, na || nb);\n        if (resc) {\n          float ma2 = na ? ta - (8.f - ATT_HEADROOM) : ma, mb2 = nb ? tb - (8.f - ATT_HEADROOM) : mb;\n#endif\n#if ATT_EXPQ\n          ma2 = rintf(ma2 * 8.f) * 0.125f; mb2 = rintf(mb2 * 8.f) * 0.125f;   // 8 m integer: the code offset is exact\n#endif\n          sca = ex2_mufu(ma - ma2); scb = ex2_mufu(mb - mb2);\n          ma = ma2; mb = mb2;\n        }\n        }\n#if ATT_EXPQ\n        {\n          // y = 8 S + (1080 - 8 m) lands in [1024, 2048) (ulp 1) for kept scores: its low byte is the\n          // E4M3 code of 2^(S - m) with a linear mantissa; below 1024 (S - m < -7, masked) -> code 0\n#if ATT_EXPQ == 2\n          // clamp on the FMA pipe: relu(8 (S - m) + 56) + 1024 (the ALU pipe is the busier one)\n          const float ca = 56.f - 8.f * fminf(fmaxf(ma, -1000.f), 1000.f), cb = 56.f - 8.f * fminf(fmaxf(mb, -1000.f), 1000.f);\n          const u32 cha = f2_to_h2(ca, ca), chb = f2_to_h2(cb, cb);\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) {\n            hs[n8][0] = h2add(h2fma_relu(hs[n8][0], 0x48004800u, cha), 0x64006400u);\n            hs[n8][1] = h2add(h2fma_relu(hs[n8][1], 0x48004800u, chb), 0x64006400u);\n          }\n#else\n          const float ca = 1080.f - 8.f * fminf(fmaxf(ma, -1000.f), 1000.f), cb = 1080.f - 8.f * fminf(fmaxf(mb, -1000.f), 1000.f);\n          const u32 cha = f2_to_h2(ca, ca), chb = f2_to_h2(cb, cb);\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) {\n            hs[n8][0] = h2max(h2fma(hs[n8][0], 0x48004800u, cha), 0x64006400u);\n            hs[n8][1] = h2max(h2fma(hs[n8][1], 0x48004800u, chb), 0x64006400u);\n          }\n#endif\n        }\n        if (false) {\n#endif\n        const float mca = fmaxf(ma, -60000.f), mcb = fmaxf(mb, -60000.f);\n        const u32 mha = f2_to_h2(mca, mca), mhb = f2_to_h2(mcb, mcb);\n#pragma unroll\n        for (int n8 = 0; n8 < 16; ++n8) {\n          const u32 x0 = h2sub(hs[n8][0], mha), x1 = h2sub(hs[n8][1], mhb);\n          if ((n8 * ATT_POLYH) % 16 < ATT_POLYH) { hs[n8][0] = h2exp_poly(x0); hs[n8][1] = h2exp_poly(x1); }\n          else { hs[n8][0] = h2ex2(x0); hs[n8][1] = h2ex2(x1); }\n        }\n#if ATT_EXPQ\n        }\n#endif\n      };\n      auto to_p_h = [&](u32 (&hs)[16][2]) {\n#if ATT_EXPQ\n#pragma unroll\n        for (int kc = 0; kc < 4; ++kc) {   // the codes are the low bytes of each f16 half\n          pf[kc][0] = prmt_b(hs[4 * kc][0], hs[4 * kc + 1][0], 0x6420);\n          pf[kc][1] = prmt_b(hs[4 * kc][1], hs[4 * kc + 1][1], 0x6420);\n          pf[kc][2] = prmt_b(hs[4 * kc + 2][0], hs[4 * kc + 3][0], 0x6420);\n          pf[kc][3] = prmt_b(hs[4 * kc + 2][1], hs[4 * kc + 3][1], 0x6420);\n        }\n        return;\n#endif\n#pragma unroll\n        for (int kc = 0; kc < 4; ++kc) {\n          pf[kc][0] = (u32)h2_to_e4m3x2(hs[4 * kc][0]) | ((u32)h2_to_e4m3x2(hs[4 * kc + 1][0]) << 16);\n          pf[kc][1] = (u32)h2_to_e4m3x2(hs[4 * kc][1]) | ((u32)h2_to_e4m3x2(hs[4 * kc + 1][1]) << 16);\n          pf[kc][2] = (u32)h2_to_e4m3x2(hs[4 * kc + 2][0]) | ((u32)h2_to_e4m3x2(hs[4 * kc + 3][0]) << 16);\n          pf[kc][3] = (u32)h2_to_e4m3x2(hs[4 * kc + 2][1]) | ((u32)h2_to_e4m3x2(hs[4 * kc + 3][1]) << 16);\n        }\n      };\n      auto pin_h = [&](u32 (&hs)[16][2]) {\n#pragma unroll\n        for (int i = 0; i < 16; ++i) { asm volatile("" : "+r"(hs[i][0]) :: "memory"); asm volatile("" : "+r"(hs[i][1]) :: "memory"); }\n      };\n      // lazy form (tiles after the first): P = 2^(S - m) with the current m straight away, then the\n      // tile max of P; if a row\'s max passed 2^8 its P and O move to m\' = m + log2(max P) - 8\n      auto softmax_lazy = [&](float (&sacc)[16][4], int jt) {\n        const int k0 = (bt + tfirst + jt) * 128;\n        const bool masked = (k0 + 127 > pmin) || (p.window && k0 < pmax - (p.window - 1));\n        if (masked) {\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) {\n            const int kc = k0 + n8 * 8 + 2 * tq;\n            if (!(kc <= pa && kc >= wa_lo)) sacc[n8][0] = -__int_as_float(0x7f800000);\n            if (!(kc + 1 <= pa && kc + 1 >= wa_lo)) sacc[n8][1] = -__int_as_float(0x7f800000);\n            if (!(kc <= pb && kc >= wb_lo)) sacc[n8][2] = -__int_as_float(0x7f800000);\n            if (!(kc + 1 <= pb && kc + 1 >= wb_lo)) sacc[n8][3] = -__int_as_float(0x7f800000);\n          }\n        }\n        float ma4[4], mb4[4];\n#pragma unroll\n        for (int n8 = 0; n8 < 16; ++n8) {\n          sacc[n8][0] = ex2_mufu(sacc[n8][0] - ma); sacc[n8][1] = ex2_mufu(sacc[n8][1] - ma);\n          sacc[n8][2] = ex2_mufu(sacc[n8][2] - mb); sacc[n8][3] = ex2_mufu(sacc[n8][3] - mb);\n          const float xa = fmaxf(sacc[n8][0], sacc[n8][1]), xb = fmaxf(sacc[n8][2], sacc[n8][3]);\n          if (n8 < 4) { ma4[n8] = xa; mb4[n8] = xb; }\n          else { ma4[n8 & 3] = fmaxf(ma4[n8 & 3], xa); mb4[n8 & 3] = fmaxf(mb4[n8 & 3], xb); }\n        }\n        float ta = fmaxf(fmaxf(ma4[0], ma4[1]), fmaxf(ma4[2], ma4[3]));\n        float tb = fmaxf(fmaxf(mb4[0], mb4[1]), fmaxf(mb4[2], mb4[3]));\n        ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 1)); ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 2));\n        tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 1)); tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 2));\n        const bool na = ta > 256.f, nb = tb > 256.f;\n        if (__any_sync(0xffffffff, na || nb)) {\n          float lga, lgb;\n          asm("lg2.approx.f32 %0, %1;" : "=f"(lga) : "f"(ta));\n          asm("lg2.approx.f32 %0, %1;" : "=f"(lgb) : "f"(tb));\n          const float ma2 = na ? ma + lga - 8.f : ma, mb2 = nb ? mb + lgb - 8.f : mb;\n          const float fa = ex2_mufu(ma - ma2), fb = ex2_mufu(mb - mb2);\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) { sacc[n8][0] *= fa; sacc[n8][1] *= fa; sacc[n8][2] *= fb; sacc[n8][3] *= fb; }\n          sca = fa; scb = fb;\n          ma = ma2; mb = mb2;\n          resc = true;\n        }\n      };\n      // S -> P = 2^(S - m) in place (masked to 0), with the running max update\n      auto softmax = [&](float (&sacc)[16][4], int jt) {\n        const int k0 = (bt + tfirst + jt) * 128;\n        const bool masked = (k0 + 127 > pmin) || (p.window && k0 < pmax - (p.window - 1));\n        if (masked) {\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) {\n            const int kc = k0 + n8 * 8 + 2 * tq;\n            if (!(kc <= pa && kc >= wa_lo)) sacc[n8][0] = -__int_as_float(0x7f800000);\n            if (!(kc + 1 <= pa && kc + 1 >= wa_lo)) sacc[n8][1] = -__int_as_float(0x7f800000);\n            if (!(kc <= pb && kc >= wb_lo)) sacc[n8][2] = -__int_as_float(0x7f800000);\n            if (!(kc + 1 <= pb && kc + 1 >= wb_lo)) sacc[n8][3] = -__int_as_float(0x7f800000);\n          }\n        }\n#ifdef ATT_NOMAX\n        // ablation only (wrong results): a fixed offset instead of the running max\n        if (jt == 0 && ma < -1e29f) { ma = 0.f; mb = 0.f; }\n        if (false)\n#endif\n        {\n        // row maxima: 4 independent chains per row (a single chain was 32 dependent FMNMX)\n        float ma4[4], mb4[4];\n#pragma unroll\n        for (int k = 0; k < 4; ++k) {\n          ma4[k] = fmaxf(sacc[k][0], sacc[k][1]);\n          mb4[k] = fmaxf(sacc[k][2], sacc[k][3]);\n        }\n#pragma unroll\n        for (int n8 = 4; n8 < 16; ++n8) {\n          ma4[n8 & 3] = fmaxf(ma4[n8 & 3], fmaxf(sacc[n8][0], sacc[n8][1]));\n          mb4[n8 & 3] = fmaxf(mb4[n8 & 3], fmaxf(sacc[n8][2], sacc[n8][3]));\n        }\n        float ta = fmaxf(fmaxf(ma4[0], ma4[1]), fmaxf(ma4[2], ma4[3]));\n        float tb = fmaxf(fmaxf(mb4[0], mb4[1]), fmaxf(mb4[2], mb4[3]));\n        ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 1)); ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 2));\n        tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 1)); tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 2));\n#if ATT_BIAS\n        // ta, tb are maxima of S - m. Move m when the max passes 8, or first sees a finite value.\n        const bool na = (ta > 8.f) || (!seta && ta > -1e30f), nb = (tb > 8.f) || (!setb && tb > -1e30f);\n        resc = __any_sync(0xffffffff, na || nb);\n        if (resc) {\n          float ma2 = ma + (na ? ta - 8.f : 0.f), mb2 = mb + (nb ? tb - 8.f : 0.f);\n          const u32 pa2 = bias_pair(ma2), pb2 = bias_pair(mb2);\n          const float da = ma2 - ma, db = mb2 - mb;   // exact: both are representable offsets\n          sca = ex2_mufu(-da); scb = ex2_mufu(-db);\n          ma = ma2; mb = mb2;\n          seta = seta || na; setb = setb || nb;\n          bia = tq == 0 ? pa2 : 0u; bib = tq == 0 ? pb2 : 0u;\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) { sacc[n8][0] -= da; sacc[n8][1] -= da; sacc[n8][2] -= db; sacc[n8][3] -= db; }\n        }\n#else\n        const bool na = ta > ma + 8.f, nb = tb > mb + 8.f;\n        resc = __any_sync(0xffffffff, na || nb);\n        if (resc) {\n          const float ma2 = na ? ta - 8.f : ma, mb2 = nb ? tb - 8.f : mb;\n          sca = ex2_mufu(ma - ma2); scb = ex2_mufu(mb - mb2);\n          ma = ma2; mb = mb2;\n        }\n#endif\n        }\n#if ATT_BIAS\n        const float ea = 0.f, eb = 0.f;    // already offset\n#else\n        const float ea = ma, eb = mb;\n#endif\n        if (masked || !ATT_POLY) {\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) {\n            sacc[n8][0] = ex2_mufu(sacc[n8][0] - ea); sacc[n8][1] = ex2_mufu(sacc[n8][1] - ea);\n            sacc[n8][2] = ex2_mufu(sacc[n8][2] - eb); sacc[n8][3] = ex2_mufu(sacc[n8][3] - eb);\n          }\n        } else {\n#pragma unroll\n          for (int n8 = 0; n8 < 16; ++n8) {\n            if (ATT_POLY == 2 ? (n8 & 7) == 7 : ATT_POLY == 3 ? (n8 % 3) == 2 : (n8 & 3) == 3) {\n              sacc[n8][0] = ex2_poly8(sacc[n8][0] - ma); sacc[n8][1] = ex2_poly8(sacc[n8][1] - ma);\n              sacc[n8][2] = ex2_poly8(sacc[n8][2] - mb); sacc[n8][3] = ex2_poly8(sacc[n8][3] - mb);\n            } else {\n              sacc[n8][0] = ex2_mufu(sacc[n8][0] - ma); sacc[n8][1] = ex2_mufu(sacc[n8][1] - ma);\n              sacc[n8][2] = ex2_mufu(sacc[n8][2] - mb); sacc[n8][3] = ex2_mufu(sacc[n8][3] - mb);\n            }\n          }\n        }\n      };\n      // O was accumulated at the previous max: rescale once its PV has retired\n      auto rescale_o = [&]() {\n        if (resc) {\n#pragma unroll\n          for (int j = 0; j < 9; ++j) { o[j][0] *= sca; o[j][1] *= sca; o[j][2] *= scb; o[j][3] *= scb; }\n          resc = false;\n        }\n      };\n      // FP8 A fragment of k32 chunk kc: tile positions 32 kc + {4tq..4tq+3} -> columns {2tq, 2tq+1, 8+2tq, 9+2tq}\n      auto to_p = [&](float (&sacc)[16][4]) {\n#pragma unroll\n        for (int kc = 0; kc < 4; ++kc) {\n          pf[kc][0] = pack_e4m3x4(sacc[4 * kc][0], sacc[4 * kc][1], sacc[4 * kc + 1][0], sacc[4 * kc + 1][1]);\n          pf[kc][1] = pack_e4m3x4(sacc[4 * kc][2], sacc[4 * kc][3], sacc[4 * kc + 1][2], sacc[4 * kc + 1][3]);\n          pf[kc][2] = pack_e4m3x4(sacc[4 * kc + 2][0], sacc[4 * kc + 2][1], sacc[4 * kc + 3][0], sacc[4 * kc + 3][1]);\n          pf[kc][3] = pack_e4m3x4(sacc[4 * kc + 2][2], sacc[4 * kc + 2][3], sacc[4 * kc + 3][2], sacc[4 * kc + 3][3]);\n        }\n      };\n      auto pin_p = [&]() {\n#pragma unroll\n        for (int i = 0; i < 4; ++i)\n#pragma unroll\n          for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(pf[i][k]) :: "memory");\n      };\n#ifdef ATT_NOCOMP\n      for (int j = 0; j < n; ++j) {\n        mbar_wait(bars + 16 * ((it0 + j) % ATT_NS), ((it0 + j) / ATT_NS) & 1);\n        mbar_arrive_if(bars + 16 * ((it0 + j) % ATT_NS) + 8, lt == 0);\n      }\n      la = lb = 1.f;\n      if (false)\n#endif\n      // ping-pong: warpgroup c issues after c-1 (round robin over ATT_CW), named barriers 8 + c\n      auto turn_begin = [&]() { if (ATT_PP) named_sync(8 + c, 256); };\n      auto turn_end = [&]() { if (ATT_PP) named_arrive(8 + (c + 1) % ATT_CW, 256); };\n      {\n#if ATT_F16S == 2\n        // double-buffered f16 scores: QK(j + 1) runs during softmax(j). Every step issues one QK\n        // (static wgmma groups, no C7516): steps past the last tile run a dummy on tile n - 1\'s\n        // stage, fully masked (P = 0). All the segment\'s PVs happen here; the common tail is skipped.\n        u32 h0[16][2], h1[16][2];\n        const int N2 = n + (n & 1);\n        auto issue_qk_t = [&](u32 (&hs)[16][2], int t) { issue_qk_h(hs, t < n ? t : n - 1); };\n        auto soft_t = [&](u32 (&hs)[16][2], int t) {\n          if (t >= n) {\n#pragma unroll\n            for (int i = 0; i < 16; ++i) { hs[i][0] = 0xFC00FC00u; hs[i][1] = 0xFC00FC00u; }\n          }\n          softmax_h(hs, t < n ? t : n - 1);\n        };\n        // step j: nxt holds S(j + 1) (complete), cur is free, pf holds P(j). PV(j) and QK(j + 2) run\n        // under softmax(j + 1); one wait at the end leaves nothing in flight across the back edge (C7514)\n        auto step = [&](u32 (&cur)[16][2], u32 (&nxt)[16][2], int j) {\n          wg_fence();\n          issue_pv(j < n ? j : n - 1);\n          turn_begin();\n          issue_qk_t(cur, j + 2);\n          turn_end();\n          soft_t(nxt, j + 1);\n          wg_wait<0>();\n          pin(o);\n          pin_p();\n          pin_h(cur);\n          if (j < n - 1) mbar_arrive_if(bars + 16 * ((u32)(it0 + j) % ATT_NS) + 8, lt == 0);\n          rescale_o();\n          to_p_h(nxt);\n        };\n        turn_begin();\n        issue_qk_t(h0, 0);\n        turn_end();\n        turn_begin();\n        issue_qk_t(h1, 1);\n        turn_end();\n        wg_wait<0>();\n        pin_h(h0);\n        pin_h(h1);\n        soft_t(h0, 0);\n        rescale_o();\n        to_p_h(h0);\n        for (int j = 0; j < N2; j += 2) {\n          step(h0, h1, j);\n          step(h1, h0, j + 1);\n        }\n        mbar_arrive_if(bars + 16 * ((u32)(it0 + n - 1) % ATT_NS) + 8, lt == 0);\n        if (false) {\n#elif ATT_F16S\n        u32 hs[16][2];\n        turn_begin();\n        issue_qk_h(hs, 0);\n        turn_end();\n        wg_wait<0>();\n        pin_h(hs);\n        softmax_h(hs, 0);\n        rescale_o();\n        to_p_h(hs);\n        for (int j = 1; j < n; ++j) {\n          turn_begin();\n          issue_qk_h(hs, j);\n          if (ATT_PP == 2) turn_end();\n          wg_fence();\n          issue_pv(j - 1);\n          if (ATT_PP != 2) turn_end();\n          wg_wait<1>();\n          pin_h(hs);\n          softmax_h(hs, j);\n          wg_wait<0>();\n          pin(o);\n          pin_p();\n          mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % ATT_NS) + 8, lt == 0);\n          rescale_o();\n          to_p_h(hs);\n        }\n        if (false) {\n#endif\n        float sacc[16][4];\n#if ATT_SPLIT\n        // tile 0\n        turn_begin();\n        issue_qk2(sacc, 0);\n        turn_end();\n        wg_wait<1>();\n        pin(sacc);\n        softmax_half(sacc, 0, 0);\n        wg_wait<0>();\n        pin(sacc);\n        softmax_half(sacc, 0, 1);\n        rescale_o();\n        to_p(sacc);\n        // tile j: QK(j) halves | PV(j-1) | softmax(j, A) under QK(j, B) | softmax(j, B) | P(j)\n        for (int j = 1; j < n; ++j) {\n          turn_begin();\n          issue_qk2(sacc, j);\n          if (ATT_PP == 2) turn_end();\n          wg_fence();\n          issue_pv(j - 1);\n          if (ATT_PP != 2) turn_end();\n          wg_wait<2>();\n          pin(sacc);\n          softmax_half(sacc, j, 0);\n          wg_wait<1>();\n          pin(sacc);\n          softmax_half(sacc, j, 1);\n          wg_wait<0>();\n          pin(o);\n          pin_p();\n          mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % ATT_NS) + 8, lt == 0);\n          rescale_o();\n          to_p(sacc);\n        }\n#else\n        // tile 0\n        turn_begin();\n        issue_qk(sacc, 0);\n        turn_end();\n        wg_wait<0>();\n        pin(sacc);\n        softmax(sacc, 0);\n        rescale_o();\n        to_p(sacc);\n        // tile j: QK(j) | PV(j-1) on P(j-1) | softmax(j) under PV(j-1) | P(j)\n        for (int j = 1; j < n; ++j) {\n          turn_begin();\n          issue_qk(sacc, j);\n          if (ATT_PP == 2) turn_end();   // PP 2: the turn covers only the QK issue\n          wg_fence();\n          issue_pv(j - 1);\n          if (ATT_PP != 2) turn_end();\n          wg_wait<1>();\n          pin(sacc);\n#if ATT_LAZY\n          if (ma > -1e29f && mb > -1e29f) softmax_lazy(sacc, j); else softmax(sacc, j);\n#else\n          softmax(sacc, j);\n#endif\n          wg_wait<0>();\n          pin(o);\n          pin_p();\n          mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % ATT_NS) + 8, lt == 0);\n          rescale_o();\n          to_p(sacc);\n        }\n#endif\n#if ATT_F16S\n        }\n#endif\n#if ATT_F16S != 2\n        if (ATT_PP != 2) turn_begin();\n        wg_fence();\n        issue_pv(n - 1);\n        if (ATT_PP != 2) turn_end();\n        wg_wait<0>();\n        pin(o);\n        pin_p();\n        mbar_arrive_if(bars + 16 * ((u32)(it0 + n - 1) % ATT_NS) + 8, lt == 0);\n#endif\n      }\n      ATR(3);\n      // row sums: the ones rows (columns 64..71 of O)\n      la = o[8][0]; lb = o[8][2];\n      const size_t ta = (size_t)(b * p.L + ia), tb = (size_t)(b * p.L + ib);\n#ifdef ATT_ALLSLOT\n      // ablation (timing only, output wrong): the post-loop code is a single slot store, no branches\n      {\n        const float fa = ex2_mufu(ma), fb = ex2_mufu(mb);\n        float* sl = p.pslot + ((size_t)(blockIdx.x * 2 + (sg.t0 > 0)) * ATT_CW + c) * (128 * 34);\n#pragma unroll\n        for (int j = 0; j < 8; ++j) __stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(o[j][0] * fa, o[j][1] * fa, o[j][2] * fb, o[j][3] * fb));\n        __stcg(reinterpret_cast<float2*>(sl + 8 * 128 * 4) + lt, make_float2(la * fa, lb * fb));\n      }\n      if (false) {\n#endif\n      bool fin = sg.full != 0;\n#ifdef ATT_NOCOMB\n      fin = true;   // ablation: partial units write their own output, no combine (wrong output)\n#endif\n#ifdef ATT_NOCOMB_RT\n      fin = fin || p.agrid >= 0;   // ablation: as ATT_NOCOMB, but only at run time (the combine code is kept)\n#endif\n      if (!ATT_SK_ONLY && !fin && p.unit == 2) {\n        // split unit (every half has its own resident CTA): the low half hands its 2^m-scaled O and\n        // row sums over with plain stores and a flag; the high half adds them and finishes\n        const float fa = ex2_mufu(ma), fb = ex2_mufu(mb);\n#pragma unroll\n        for (int j = 0; j < 8; ++j) { o[j][0] *= fa; o[j][1] *= fa; o[j][2] *= fb; o[j][3] *= fb; }\n        la *= fa; lb *= fb;\n        float* oa = p.hacc + (ta * 16 + hg) * 64;\n        float* ob = p.hacc + (tb * 16 + hg) * 64;\n        int* cn = p.cnt + ((b * 2 + sg.h) * p.nqb + sg.qb) * ATT_CW + c;\n        if (sg.t0 == 0) {\n#pragma unroll\n          for (int j = 0; j < 8; ++j) {\n            const int d = j * 8 + 2 * tq;\n            if (va) __stcg(reinterpret_cast<float2*>(oa + d), make_float2(o[j][0], o[j][1]));\n            if (vb) __stcg(reinterpret_cast<float2*>(ob + d), make_float2(o[j][2], o[j][3]));\n          }\n          if (tq == 0) {\n            if (va) __stcg(p.hl + ta * 16 + hg, la);\n            if (vb) __stcg(p.hl + tb * 16 + hg, lb);\n          }\n          __threadfence();\n          named_sync(1 + c, 128);\n          if (lt == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(cn), "r"(1) : "memory");\n        } else {\n          if (lt == 0) {\n            int v = 0;\n            do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cn) : "memory"); } while (v == 0);\n            *cn = 0;\n          }\n          named_sync(1 + c, 128);\n#pragma unroll\n          for (int j = 0; j < 8; ++j) {\n            const int d = j * 8 + 2 * tq;\n            if (va) { const float2 v = __ldcg(reinterpret_cast<const float2*>(oa + d)); o[j][0] += v.x; o[j][1] += v.y; }\n            if (vb) { const float2 v = __ldcg(reinterpret_cast<const float2*>(ob + d)); o[j][2] += v.x; o[j][3] += v.y; }\n          }\n          // every lane of a row group reads the row sums (tq == 0 wrote them)\n          if (va) la += __ldcg(p.hl + ta * 16 + hg);\n          if (vb) lb += __ldcg(p.hl + tb * 16 + hg);\n          fin = true;\n        }\n      } else if (!ATT_UNIT_ONLY && !fin && ATT_COMB == 3 && p.pslot) {\n        // deferred combine: the partial (at the absolute scale 2^m) goes to this CTA\'s slot for the block\n        // and the CTA moves on; attn_comb (the next grid) sums every split block\'s slots and finishes it\n        const float fa = ex2_mufu(ma), fb = ex2_mufu(mb);\n#pragma unroll\n        for (int j = 0; j < 8; ++j) { o[j][0] *= fa; o[j][1] *= fa; o[j][2] *= fb; o[j][3] *= fb; }\n        la *= fa; lb *= fb;\n        const int G = gridDim.x;\n        const int* ctb = p.ctab + b * (p.nqb + 1);\n        const int wh = ctb[p.nqb], W = 2 * wh;\n        const int X0 = sg.h * wh + ctb[sg.qi];\n        const int kind = p.sktab ? kpf_ : ((int)((long long)W * blockIdx.x / G) >= X0 ? 0 : 1);\n        float* sl = p.pslot + ((((size_t)b * G + blockIdx.x) * 2 + kind) * ATT_CW + c) * (128 * 34);\n#pragma unroll\n        for (int j = 0; j < 8; ++j) __stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(o[j][0], o[j][1], o[j][2], o[j][3]));\n        __stcg(reinterpret_cast<float2*>(sl + 8 * 128 * 4) + lt, make_float2(la, lb));\n        if (ATT_INCOMB) {\n          // the block\'s last part to arrive sums the slots and finishes it\n          const int X1 = X0 + ctb[sg.qi + 1] - ctb[sg.qi];\n          const int c0 = (int)(((long long)(X0 + 1) * G + W - 1) / W) - 1;\n          const int c1 = (int)(((long long)X1 * G + W - 1) / W) - 1;\n          __threadfence();\n          named_sync(1 + c, 128);\n          if (lt == 0) {\n            int* cn = p.cnt + ((b * 2 + sg.h) * p.nqb + sg.qb) * ATT_CW + c;\n            const int old = atomicAdd(cn, 1);\n            const int last = old == c1 - c0;\n            if (last) *cn = 0;\n            flag[c] = last;\n          }\n          named_sync(1 + c, 128);\n#if ATT_COMB == 3\n          if (flag[c]) {\n            __threadfence();\n            comb_block(p.pslot, p.ctab, p.qkv, p.out, p.v_scale[0], G, p.nqb, p.L, b, sg.h, sg.qi, c, c0, c1, X0, W);\n          }\n#endif\n        }\n      } else if (!ATT_SK_ONLY && !ATT_UNIT_ONLY && !fin && ATT_COMB == 2 && p.pslot) {\n        // stream-K partials meet at an absolute scale, 2^m: every part stores its own slot (plain,\n        // coalesced; no atomics, nothing to zero), the last part to arrive adds the others\' slots.\n        // The CTAs holding a block\'s parts follow from the even split: CTA k owns [W k / G, W (k+1) / G).\n        const float fa = ex2_mufu(ma), fb = ex2_mufu(mb);\n#pragma unroll\n        for (int j = 0; j < 8; ++j) { o[j][0] *= fa; o[j][1] *= fa; o[j][2] *= fb; o[j][3] *= fb; }\n        la *= fa; lb *= fb;\n        const int G = gridDim.x;\n        const int* ctb = p.ctab + b * (p.nqb + 1);\n        const int wh = ctb[p.nqb], W = 2 * wh;\n        const int X0 = sg.h * wh + ctb[sg.qi], nt = ctb[sg.qi + 1] - ctb[sg.qi], X1 = X0 + nt;\n        auto slot = [&](int k) -> float* {\n          const int kind = (int)((long long)W * k / G) >= X0 ? 0 : 1;   // the block\'s segment: k\'s first or last\n          return p.pslot + ((((size_t)b * G + k) * 2 + kind) * ATT_CW + c) * (128 * 34);\n        };\n        {\n          float* sl = slot(blockIdx.x);\n#pragma unroll\n          for (int j = 0; j < 8; ++j) __stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(o[j][0], o[j][1], o[j][2], o[j][3]));\n          __stcg(reinterpret_cast<float2*>(sl + 8 * 128 * 4) + lt, make_float2(la, lb));\n        }\n        asm volatile("fence.acq_rel.gpu;" ::: "memory");\n        named_sync(1 + c, 128);\n        if (lt == 0) {\n          int* cn = p.cnt + ((b * 2 + sg.h) * p.nqb + sg.qb) * ATT_CW + c;\n          const int old = atomicAdd(cn, sg.n);\n          const int last = (old + sg.n == nt);\n          if (last) *cn = 0;\n          flag[c] = last;\n        }\n        named_sync(1 + c, 128);\n        fin = flag[c] != 0;\n        if (fin) {\n          asm volatile("fence.acq_rel.gpu;" ::: "memory");\n          const int c0 = (int)(((long long)(X0 + 1) * G + W - 1) / W) - 1;\n          const int c1 = (int)(((long long)X1 * G + W - 1) / W) - 1;\n          for (int k = c0; k <= c1; ++k) {\n            if (k == (int)blockIdx.x) continue;\n            const float* sk = slot(k);\n#pragma unroll\n            for (int j = 0; j < 8; ++j) {\n              const float4 v = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);\n              o[j][0] += v.x; o[j][1] += v.y; o[j][2] += v.z; o[j][3] += v.w;\n            }\n            const float2 l2 = __ldcg(reinterpret_cast<const float2*>(sk + 8 * 128 * 4) + lt);\n            la += l2.x; lb += l2.y;\n          }\n        }\n      } else if (!ATT_SK_ONLY && !ATT_UNIT_ONLY && !fin) {\n        // partial sums meet at an absolute scale, 2^m (QK-norm keeps |S| far below 2^7)\n        const float fa = ex2_mufu(ma), fb = ex2_mufu(mb);\n#pragma unroll\n        for (int j = 0; j < 8; ++j) { o[j][0] *= fa; o[j][1] *= fa; o[j][2] *= fb; o[j][3] *= fb; }\n        la *= fa; lb *= fb;\n        float* oa = p.oacc + (ta * 16 + hg) * 64;\n        float* ob = p.oacc + (tb * 16 + hg) * 64;\n#pragma unroll\n        for (int j = 0; j < 8; ++j) {\n          const int d = j * 8 + 2 * tq;\n          if (va) asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(oa + d), "f"(o[j][0]), "f"(o[j][1]) : "memory");\n          if (vb) asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(ob + d), "f"(o[j][2]), "f"(o[j][3]) : "memory");\n        }\n        if (tq == 0) {\n          if (va) atomicAdd(p.lacc + ta * 16 + hg, la);\n          if (vb) atomicAdd(p.lacc + tb * 16 + hg, lb);\n        }\n        __threadfence();\n        named_sync(1 + c, 128);\n        if (lt == 0) {\n          int* cn = p.cnt + ((b * 2 + sg.h) * p.nqb + sg.qb) * ATT_CW + c;\n          const int nt = p.ctab[b * (p.nqb + 1) + sg.qi + 1] - p.ctab[b * (p.nqb + 1) + sg.qi];\n          const int old = atomicAdd(cn, sg.n);\n          const int last = (old + sg.n == nt);\n          if (last) *cn = 0;\n          flag[c] = last;\n        }\n        named_sync(1 + c, 128);\n        fin = flag[c] != 0;\n        if (fin) {\n          __threadfence();\n#pragma unroll\n          for (int j = 0; j < 8; ++j) {\n            const int d = j * 8 + 2 * tq;\n            if (va) {\n              float2 v = __ldcg(reinterpret_cast<const float2*>(oa + d));\n              o[j][0] = v.x; o[j][1] = v.y;\n              *reinterpret_cast<float2*>(oa + d) = make_float2(0.f, 0.f);\n            }\n            if (vb) {\n              float2 v = __ldcg(reinterpret_cast<const float2*>(ob + d));\n              o[j][2] = v.x; o[j][3] = v.y;\n              *reinterpret_cast<float2*>(ob + d) = make_float2(0.f, 0.f);\n            }\n          }\n          if (va) la = __ldcg(p.lacc + ta * 16 + hg);\n          if (vb) lb = __ldcg(p.lacc + tb * 16 + hg);\n          __syncwarp();\n          if (tq == 0) {\n            if (va) p.lacc[ta * 16 + hg] = 0.f;\n            if (vb) p.lacc[tb * 16 + hg] = 0.f;\n          }\n        }\n      }\n      ATR(4);\n      if (fin) {\n        const float vsc = p.v_scale[0];\n        const float ra = la / vsc, rb = lb / vsc;\n        float sa = 0.f, sb = 0.f;\n#pragma unroll\n        for (int j = 0; j < 8; ++j) {\n          // Move normalization scale into epsilon, retaining its full value.\n          sa += o[j][0] * o[j][0] + o[j][1] * o[j][1];\n          sb += o[j][2] * o[j][2] + o[j][3] * o[j][3];\n        }\n        sa += __shfl_xor_sync(0xffffffff, sa, 1); sa += __shfl_xor_sync(0xffffffff, sa, 2);\n        sb += __shfl_xor_sync(0xffffffff, sb, 1); sb += __shfl_xor_sync(0xffffffff, sb, 2);\n        const float na = copysignf(rsqrtf(sa * (1.f / 64.f) + 1e-5f * ra * ra), ra), nb = copysignf(rsqrtf(sb * (1.f / 64.f) + 1e-5f * rb * rb), rb);\n        const __nv_bfloat16* gra = p.qkv + ta * 2304 + 1280 + hg * 64;\n        const __nv_bfloat16* grb = p.qkv + tb * 2304 + 1280 + hg * 64;\n        __nv_bfloat16* oua = p.out + ta * 1024 + hg * 64;\n        __nv_bfloat16* oub = p.out + tb * 1024 + hg * 64;\n        // all 16 gate loads go out before any store (the compiler cannot reorder loads past the\n        // output stores it cannot prove apart: a serial chain of L2 round trips otherwise)\n        u32 gva[8], gvb[8];\n#pragma unroll\n        for (int j = 0; j < 8; ++j) {\n          const int d = j * 8 + 2 * tq;\n          gva[j] = va ? __ldg(reinterpret_cast<const unsigned int*>(gra + d)) : 0u;\n          gvb[j] = vb ? __ldg(reinterpret_cast<const unsigned int*>(grb + d)) : 0u;\n        }\n#pragma unroll\n        for (int j = 0; j < 8; ++j) {\n          const int d = j * 8 + 2 * tq;\n          if (va) {\n            const float g0 = __fdividef(1.f, 1.f + __expf(-bf_lo_f(gva[j]))), g1 = __fdividef(1.f, 1.f + __expf(-bf_hi_f(gva[j])));\n            *reinterpret_cast<__nv_bfloat162*>(oua + d) = __floats2bfloat162_rn(o[j][0] * na * g0, o[j][1] * na * g1);\n          }\n          if (vb) {\n            const float g0 = __fdividef(1.f, 1.f + __expf(-bf_lo_f(gvb[j]))), g1 = __fdividef(1.f, 1.f + __expf(-bf_hi_f(gvb[j])));\n            *reinterpret_cast<__nv_bfloat162*>(oub + d) = __floats2bfloat162_rn(o[j][2] * nb * g0, o[j][3] * nb * g1);\n          }\n        }\n      }\n#ifdef ATT_ALLSLOT\n      }\n#endif\n      ATR(5);\n    });\n}\n\n#if ATT_COMB == 3\n// attn_comb: one 128-thread block per (request, kv head, query block, consumer warpgroup); a block split\n// over CTAs c0..c1 of attn_fwd\'s stream-K partition sums their slots, then the epilogue as attn_fwd\'s\nextern "C" __global__ void __launch_bounds__(128) attn_comb(Params p) {\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  const int c = blockIdx.x % ATT_CW, r = blockIdx.x / ATT_CW;\n  const int qi = r % p.nqb, h = (r / p.nqb) & 1, b = r / (2 * p.nqb);\n  if (b >= p.B) return;\n  const int G = p.agrid;\n  const int* ctb = p.ctab + b * (p.nqb + 1);\n  const int wh = ctb[p.nqb], W = 2 * wh;\n  const int X0 = h * wh + ctb[qi], X1 = X0 + ctb[qi + 1] - ctb[qi];\n  if (X1 <= X0) return;\n  const int* tu_ = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb) + G + 1 + 3 * (h * p.nqb + qi); const int c0 = p.sktab ? tu_[0] : (int)(((long long)(X0 + 1) * G + W - 1) / W) - 1;\n  const int c1 = p.sktab ? tu_[1] : (int)(((long long)X1 * G + W - 1) / W) - 1;\n  if (c0 == c1) return;   // whole in one CTA: attn_fwd finished it\n  asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: attn_fwd\'s slots\n#if 1\n  comb_block(p.pslot, p.ctab, p.qkv, p.out, p.v_scale[0], G, p.nqb, p.L, b, h, qi, c, c0, c1, p.sktab ? tu_[2] : X0, p.sktab ? -1 : W);\n}\n#else\n  const int lt = threadIdx.x, warp = lt >> 5, lane = lt & 31, g = lane >> 2, tq = lane & 3;\n  float o[8][4], la = 0.f, lb = 0.f;\n#pragma unroll\n  for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;\n  for (int k = c0; k <= c1; ++k) {\n    const int kind = (int)((long long)W * k / G) >= X0 ? 0 : 1;\n    const float* sk = p.pslot + ((((size_t)b * G + k) * 2 + kind) * ATT_CW + c) * (128 * 34);\n#pragma unroll\n    for (int j = 0; j < 8; ++j) {\n      const float4 v = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);\n      o[j][0] += v.x; o[j][1] += v.y; o[j][2] += v.z; o[j][3] += v.w;\n    }\n    const float2 l2 = __ldcg(reinterpret_cast<const float2*>(sk + 8 * 128 * 4) + lt);\n    la += l2.x; lb += l2.y;\n  }\n  const int qb = qb_of(qi, p.nqb);\n  const int tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;\n  const int ia = qb * ATT_QB + tok_a, ib = qb * ATT_QB + tok_b;\n  const bool va = ia < p.L, vb = ib < p.L;\n  const int hg = h * 8 + g;\n  const size_t ta = (size_t)(b * p.L + ia), tb = (size_t)(b * p.L + ib);\n  const float vsc = p.v_scale[0];\n  const float ra = la / vsc, rb = lb / vsc;\n  float sa = 0.f, sb = 0.f;\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    // Move normalization scale into epsilon, retaining its full value.\n    sa += o[j][0] * o[j][0] + o[j][1] * o[j][1];\n    sb += o[j][2] * o[j][2] + o[j][3] * o[j][3];\n  }\n  sa += __shfl_xor_sync(0xffffffff, sa, 1); sa += __shfl_xor_sync(0xffffffff, sa, 2);\n  sb += __shfl_xor_sync(0xffffffff, sb, 1); sb += __shfl_xor_sync(0xffffffff, sb, 2);\n  const float na = copysignf(rsqrtf(sa * (1.f / 64.f) + 1e-5f * ra * ra), ra), nb = copysignf(rsqrtf(sb * (1.f / 64.f) + 1e-5f * rb * rb), rb);\n  const __nv_bfloat16* gra = p.qkv + ta * 2304 + 1280 + hg * 64;\n  const __nv_bfloat16* grb = p.qkv + tb * 2304 + 1280 + hg * 64;\n  __nv_bfloat16* oua = p.out + ta * 1024 + hg * 64;\n  __nv_bfloat16* oub = p.out + tb * 1024 + hg * 64;\n  u32 gva[8], gvb[8];\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    const int d = j * 8 + 2 * tq;\n    gva[j] = va ? __ldg(reinterpret_cast<const unsigned int*>(gra + d)) : 0u;\n    gvb[j] = vb ? __ldg(reinterpret_cast<const unsigned int*>(grb + d)) : 0u;\n  }\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    const int d = j * 8 + 2 * tq;\n    if (va) {\n      const float g0 = __fdividef(1.f, 1.f + __expf(-bf_lo_f(gva[j]))), g1 = __fdividef(1.f, 1.f + __expf(-bf_hi_f(gva[j])));\n      *reinterpret_cast<__nv_bfloat162*>(oua + d) = __floats2bfloat162_rn(o[j][0] * na * g0, o[j][1] * na * g1);\n    }\n    if (vb) {\n      const float g0 = __fdividef(1.f, 1.f + __expf(-bf_lo_f(gvb[j]))), g1 = __fdividef(1.f, 1.f + __expf(-bf_hi_f(gvb[j])));\n      *reinterpret_cast<__nv_bfloat162*>(oub + d) = __floats2bfloat162_rn(o[j][2] * nb * g0, o[j][3] * nb * g1);\n    }\n  }\n}\n#endif\n#endif\n'
def _att_derive(base, parts):
    """A variant of an attention source: base's lines [i, j) for each (i, j) in parts, literal text otherwise."""
    lines = base.splitlines(keepends=True)
    return "".join("".join(lines[p[0]:p[1]]) if isinstance(p, tuple) else p for p in parts)
ATT_EXPQ_CACHE_CUDA_SRC = _att_derive(ATT_CUDA_SRC, ['#if ATT_EXPQ != 1 || ATT_F16S != 1 || ATT_BIAS\n#error Cached EXPQ bias requires the existing F16S1/EXPQ1 unbiased path\n#endif\n', (0, 857), "      // The running maxima change only in softmax_h's existing rescale branch.\n      u32 expq_bias_a,expq_bias_b;\n      float rescale_threshold_a,rescale_threshold_b;\n      auto refresh_expq_bias = [&]() {\n          const float ca = 1080.f - 8.f * fminf(fmaxf(ma, -1000.f), 1000.f), cb = 1080.f - 8.f * fminf(fmaxf(mb, -1000.f), 1000.f);\n          const u32 cha = f2_to_h2(ca, ca), chb = f2_to_h2(cb, cb);\n        expq_bias_a=cha; expq_bias_b=chb;\n        rescale_threshold_a=ma+(8.f+ATT_RESC_TRIG); rescale_threshold_b=mb+(8.f+ATT_RESC_TRIG);\n      };\n      refresh_expq_bias();\n", (857, 956), '      auto softmax_h = [&](u32 (&hs)[16][2], int jt, const bool first_zero = false) {\n', (957, 982), '        resc = __any_sync(0xffffffff, ta > rescale_threshold_a || tb > rescale_threshold_b);\n', (983, 986), '          const bool na = ta > rescale_threshold_a, nb = tb > rescale_threshold_b;\n', (987, 991), '        const bool na = ta > rescale_threshold_a, nb = tb > rescale_threshold_b;\n', (992, 999), '          if (!first_zero) { sca = ex2_mufu(ma - ma2); scb = ex2_mufu(mb - mb2); }\n', (1000, 1001), '          refresh_expq_bias();\n', (1001, 1017), '          const u32 cha=expq_bias_a,chb=expq_bias_b;\n', (1019, 1282), '        softmax_h(hs, 0, true);\n        // No PV has issued: O is +0, and the first rescale factors are 0 or 1.\n        resc = false;\n', (1284, 1719)])
ATT_EMPTY_EXPQ_CACHE_CUDA_SRC = _att_derive(ATT_CUDA_SRC, ['#if ATT_EXPQ != 1 || ATT_F16S != 1 || ATT_BIAS\n#error Cached EXPQ bias requires the existing F16S1/EXPQ1 unbiased path\n#endif\n', (0, 735), '  p.window=0; p.unit=0; // Guaranteed by the full-only module dispatch.\n\n', (735, 857), "      // The running maxima change only in softmax_h's existing rescale branch.\n      u32 expq_bias_a,expq_bias_b;\n#ifdef ATT_VOTEMAX\n      float rescale_threshold_a,rescale_threshold_b;\n#endif\n      auto refresh_expq_bias = [&]() {\n          const float ca = 1080.f - 8.f * fminf(fmaxf(ma, -1000.f), 1000.f), cb = 1080.f - 8.f * fminf(fmaxf(mb, -1000.f), 1000.f);\n          const u32 cha = f2_to_h2(ca, ca), chb = f2_to_h2(cb, cb);\n        expq_bias_a=cha; expq_bias_b=chb;\n#ifdef ATT_VOTEMAX\n        rescale_threshold_a=ma+(8.f+ATT_RESC_TRIG); rescale_threshold_b=mb+(8.f+ATT_RESC_TRIG);\n#endif\n      };\n      refresh_expq_bias();\n", (857, 956), '      auto softmax_h = [&](u32 (&hs)[16][2], int jt, const bool first_zero = false) {\n', (957, 960), '          // Full-only causal tail: these signed integer differences are small\n          // and exactly representable in FP16. Each packed compare yields the\n          // identical 0xffff/0 halfword mask used by the integer path.\n          const float da=float(pa-k0-2*tq),db=float(pb-k0-2*tq);\n          const u32 dha=f2_to_h2(da,da-1.f),dhb=f2_to_h2(db,db-1.f);\n', (960, 961), '          for (int n8=0;n8<16;++n8) {\n            const u32 offset=f2_to_h2(float(8*n8),float(8*n8));\n            u32 m0,m1;\n            asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(m0) : "r"(dha), "r"(offset));\n            asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(m1) : "r"(dhb), "r"(offset));\n            hs[n8][0]=(hs[n8][0]&m0)|(0xFC00FC00u&~m0);\n            hs[n8][1]=(hs[n8][1]&m1)|(0xFC00FC00u&~m1);\n', (967, 982), '        resc = __any_sync(0xffffffff, ta > rescale_threshold_a || tb > rescale_threshold_b);\n', (983, 986), '          const bool na = ta > rescale_threshold_a, nb = tb > rescale_threshold_b;\n', (987, 999), '          if (!first_zero) { sca = ex2_mufu(ma - ma2); scb = ex2_mufu(mb - mb2); }\n', (1000, 1001), '          refresh_expq_bias();\n', (1001, 1017), '          const u32 cha=expq_bias_a,chb=expq_bias_b;\n', (1019, 1282), '        softmax_h(hs, 0, true);\n        // No PV has issued: O is +0, and the first rescale factors are 0 or 1.\n        resc = false;\n', (1284, 1643), '  p.window=0; p.unit=0; // Guaranteed by the full-only module dispatch.\n\n', (1643, 1719)])

class _AttCuda:
    """NVRTC-compiled module and driver-API launches on torch's current stream."""

    def __init__(self, src, defines=()):
        from cuda.bindings import driver, nvrtc
        self.driver = driver
        defines = list(defines) + [x + ' 0.0f' for x in ('ATT_RESC_TRIG', 'ATT_HEADROOM') if not any((d.startswith(x + ' ') for d in defines))]
        src = ''.join((f'#define {d}\n' for d in defines)) + src
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b'attn.cu', 0, [], [])
        major, minor = torch.cuda.get_device_capability()
        import os
        inc = [f'-I{p}'.encode() for p in ('/usr/local/cuda/include',) if os.path.isdir(p)]
        opts = [f"--gpu-architecture=sm_{major}{minor}{('a' if major >= 9 else '')}".encode(), b'-std=c++17', b'-default-device'] + inc
        err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b' ' * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError('NVRTC failed:\n' + log.decode(errors='replace'))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b' ' * size
        err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
        self.cubin = cubin
        err, self.module = driver.cuModuleLoadData(cubin)
        if int(err):
            raise RuntimeError(f'cuModuleLoadData failed: {err}')
        self.funcs = {}

    def func(self, name, smem=0):
        if name not in self.funcs:
            d = self.driver
            err, f = d.cuModuleGetFunction(self.module, name.encode())
            if smem > 48 * 1024:
                d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
            self.funcs[name] = f
        return self.funcs[name]

    def launch(self, name, grid, block, smem, params, pdl=False):
        f = self.func(name, smem)
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        if pdl and PDL:
            d = self.driver
            cfg = d.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
            cfg.sharedMemBytes = smem
            cfg.hStream = stream
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            at.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [at]
            cfg.numAttrs = 1
            err, = d.cuLaunchKernelEx(cfg, f, ctypes.addressof(argv), 0)
        else:
            err, = self.driver.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
        if int(err):
            raise RuntimeError(f'launch {name} failed: {err}')

class _AttP(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ('qkv', 'q8', 'k_cache', 'v_cache', 'cache_loc', 'page_table', 'seq_lens', 'k_scale', 'v_scale', 'inv_freq', 'kp', 'vp', 'ctab', 'out', 'oacc', 'lacc', 'cnt')] + [(n, ctypes.c_int) for n in ('B', 'L', 'window', 'rope', 'page', 'max_pages', 'nta', 'nqb')] + [('qscale', ctypes.c_float), ('part', ctypes.c_int), ('rope_tab', ctypes.c_void_p), ('npos', ctypes.c_int), ('unit', ctypes.c_int), ('direct_new', ctypes.c_int), ('hacc', ctypes.c_void_p), ('hl', ctypes.c_void_p), ('pslot', ctypes.c_void_p), ('agrid', ctypes.c_int), ('sktab', ctypes.c_void_p)]
ATT_MAX_T = 16384
QKV_POST2 = True
UNIT_SLIDING = True
PDL = True
PSLOT_MAX_B = 8
PSLOT_MAX_T = 4096
COMB2 = True
COMB3 = False
SK_MODULE = True
INCOMB = False
UNIT_SPLIT_MAX = 2
DIRECT_NEW = True
DIRECT_NEW_MAX = 1024
INLINE_PACK_MIN = 0
INLINE_PACK_MAX_T = 4096

class PrefillAttention:
    """State for the prefill attention path (built once in prepare)."""

    def __init__(self, device, defines=(), grid=None):
        self.mod_sk_empty = None
        self.mod = _AttCuda(ATT_CUDA_SRC, defines)
        explicit = any((d.startswith('ATT_COMB') or d.startswith('ATT_SK_ONLY') for d in defines))
        self.mod_c2 = self.mod_sk = None
        self.mod_sk_vote = None
        self.mod_full, self.defines = (None, list(defines))
        if SK_MODULE and (not explicit):
            self.mod_sk = _AttCuda(ATT_EXPQ_CACHE_CUDA_SRC, list(defines) + ['ATT_COMB 3', 'ATT_SK_ONLY 1'] + (['ATT_INCOMB 1'] if INCOMB else []))
            self.mod_sk.comb3 = True
            self.mod_sk.incomb = INCOMB
            self.mod_sk_vote = _AttCuda(ATT_EXPQ_CACHE_CUDA_SRC, list(defines) + ['ATT_COMB 3', 'ATT_SK_ONLY 1', 'ATT_VOTEMAX 1', 'ATT_RESC_TRIG 0.7500f', 'ATT_HEADROOM 0.0000f'] + (['ATT_INCOMB 1'] if INCOMB else []))
            self.mod_sk_vote.comb3 = True
            self.mod_sk_vote.incomb = INCOMB
            self.mod_sk_empty = _AttCuda(ATT_EMPTY_EXPQ_CACHE_CUDA_SRC, list(defines) + ['ATT_COMB 3', 'ATT_SK_ONLY 1', 'ATT_VOTEMAX 1', 'ATT_RESC_TRIG 0.7500f', 'ATT_HEADROOM 0.0000f'] + (['ATT_INCOMB 1'] if INCOMB else []))
            self.mod_sk_empty.comb3 = True
            self.mod_sk_empty.incomb = INCOMB
            self.mod = _AttCuda(ATT_CUDA_SRC, list(defines) + ['ATT_UNIT_ONLY 1'])
        elif COMB3 and (not explicit):
            self.mod = _AttCuda(ATT_CUDA_SRC, list(defines) + ['ATT_COMB 3'])
            self.mod.comb3 = True
        elif COMB2 and (not explicit):
            self.mod_c2 = _AttCuda(ATT_CUDA_SRC, list(defines) + ['ATT_COMB 2'])
        if any((d.strip() == 'ATT_COMB 3' for d in defines)):
            self.mod.comb3 = True
        self.ns = ATT_NS_DEF
        self.cw = 2
        for d in defines:
            if d.startswith('ATT_NS '):
                self.ns = int(d.split()[1])
            if d.startswith('ATT_CW '):
                self.cw = int(d.split()[1])
        self.qb = 8 * self.cw
        self.smem = self.ns * 18432 + 16 * self.ns + 64 + 1024 + 4096
        self.grid = grid or torch.cuda.get_device_properties(device).multi_processor_count
        self.oacc = torch.zeros((ATT_MAX_T, ATT_HQ, ATT_HD), dtype=torch.float32, device=device)
        self.lacc = torch.zeros((ATT_MAX_T, ATT_HQ), dtype=torch.float32, device=device)
        self.sktab = torch.zeros((1 << 16,), dtype=torch.int32, device=device)
        self.cnt = torch.zeros((4 * 2 * 1024 * 4,), dtype=torch.int32, device=device)
        self.hacc = torch.empty((2048, ATT_HQ, ATT_HD), dtype=torch.float32, device=device)
        self.hl = torch.empty((2048, ATT_HQ), dtype=torch.float32, device=device)
        self.pslot = torch.empty((PSLOT_MAX_B * self.grid * 2 * self.cw * 128 * 34,), dtype=torch.float32, device=device)
        theta = 500000.0
        self.inv_freq = (1.0 / theta ** (torch.arange(0, ATT_HD, 2, device=device).float() / ATT_HD)).contiguous()
        self.npos = 1 << 17
        freqs = torch.arange(self.npos, device=device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        self.rope_tab = torch.stack((freqs.cos(), freqs.sin()), -1).contiguous()
        del freqs
        self.bufs = {}

    def _bufs(self, cfg, max_pages, page, device):
        B, L = (cfg['batch'], cfg['q_len'])
        window = cfg['window']
        if window:
            nta = (window - 1 + L + 127) // 128 + 1
        else:
            nta = (max_pages * page + 127) // 128 + 1
        key = (B, L, window, nta)
        if key not in self.bufs:
            T = B * L
            nqb = (L + self.qb - 1) // self.qb
            self.bufs[key] = dict(q8=torch.empty((T, ATT_HQ, ATT_HD), dtype=torch.uint8, device=device), kp=torch.empty((B, ATT_HKV, nta, ATT_KT, ATT_HD), dtype=torch.uint8, device=device), vp=torch.empty((B, ATT_HKV, nta, ATT_HD, ATT_KT), dtype=torch.uint8, device=device), ctab=torch.empty((B, nqb + 1), dtype=torch.int32, device=device), out=torch.empty((T, ATT_HQ * ATT_HD), dtype=torch.bfloat16, device=device), nta=nta, nqb=nqb)
        return self.bufs[key]

    def _direct(self, B, L):
        return DIRECT_NEW and B * L <= DIRECT_NEW_MAX

    def fork(self, data=None):
        """Mark the point the cached-key packing may start from (call before the QKV projection).
        Full layers with a long cached context pack right here instead, on the main stream: the
        projection leaves the side stream too few SMs, so its packing would end on the critical path."""
        self.inline = False
        if data is not None and INLINE_PACK_MIN > 0:
            cfg = data['config']
            if not cfg['window'] and cfg['batch'] * cfg['q_len'] <= INLINE_PACK_MAX_T:
                ctx = data['page_table'].shape[1] * cfg['page_size']
                if ctx >= INLINE_PACK_MIN:
                    prm, bf = self._params(data, None)
                    prm.part = 3 if self._direct(prm.B, prm.L) else 1
                    self.mod.launch('kv_pack', prm.B * 2 * bf['nta'] + prm.B, 256, 0, prm)
                    self.inline = True
                    self.fork_ev = None
                    return
        self.side = getattr(self, 'side', None) or torch.cuda.Stream()
        self.fork_ev = torch.cuda.Event()
        self.fork_ev.record(torch.cuda.current_stream())

    def pre(self, data):
        """Pack the cached keys' tiles on a side stream. Enqueued after the QKV projection but
        depending only on the fork point, so the projection's CTAs take the SMs first and the
        packing fills its tail."""
        if getattr(self, 'inline', False):
            self.pre_done = True
            return
        if getattr(self, 'fork_ev', None) is None:
            self.fork()
        self.side.wait_event(self.fork_ev)
        self.fork_ev = None
        with torch.cuda.stream(self.side):
            prm, bf = self._params(data, None)
            prm.part = 3 if self._direct(prm.B, prm.L) else 1
            self.mod.launch('kv_pack', prm.B * 2 * bf['nta'] + prm.B, 256, 0, prm)
        self.pre_done = True

    def __call__(self, data, qkv):
        """qkv [T, 2304] BF16 (the projection) -> gated attention output [T, 1024] BF16; writes the
        new cache rows. After pre(data), only the tiles holding new keys are packed here."""
        prm, bf = self._params(data, qkv)
        T = prm.B * prm.L
        split = getattr(self, 'pre_done', False)
        self.pre_done = False
        only = getattr(self, 'only', None)
        if getattr(self, 'only_attn', False):
            only = 'attn'
        direct = split and self._direct(prm.B, prm.L)
        prm.direct_new = 1 if direct else 0
        if only in (None, 'post'):
            if QKV_POST2:
                self.mod.launch('qkv_post2', (T + 7) // 8, 256, 0, prm, pdl=True)
            else:
                self.mod.launch('qkv_post', T, 640, 0, prm)
        if only in (None, 'pack') and (not direct):
            prm.part = 2 if split else 0
            self.mod.launch('kv_pack', prm.B * 2 * bf['nta'] + prm.B, 256, 0, prm)
        if split:
            if not getattr(self, 'inline', False):
                torch.cuda.current_stream().wait_stream(self.side)
            self.inline = False
        if only in (None, 'attn'):
            grid = min(self.grid, prm.B * 2 * bf['nqb'] * prm.unit) if prm.unit else self.grid
            use_sk = self.mod_sk is not None and prm.pslot and (prm.unit <= 1)
            mod = self.mod_sk if use_sk else self.mod_c2 if self.mod_c2 is not None and prm.pslot else self.mod
            if not prm.window and use_sk and (self.mod_sk_vote is not None):
                mod = self.mod_sk_vote
            if not prm.window and use_sk and (self.mod_sk_empty is not None) and (prm.max_pages * prm.page <= prm.L):
                mod = self.mod_sk_empty
            if self.mod_sk is not None and (not use_sk) and (prm.unit != 2):
                if self.mod_full is None:
                    self.mod_full = _AttCuda(ATT_CUDA_SRC, self.defines)
                mod = self.mod_full
            prm.agrid = grid
            mod.launch('attn_fwd', grid, 128 * (1 + self.cw), self.smem, prm, pdl=True)
            if getattr(mod, 'comb3', False) and (not getattr(mod, 'incomb', False)) and prm.pslot and (not prm.unit):
                mod.launch('attn_comb', prm.B * 2 * bf['nqb'] * self.cw, 128, 0, prm, pdl=True)
        return bf['out']

    def _params(self, data, qkv):
        cfg = data['config']
        B, L = (cfg['batch'], cfg['q_len'])
        T = B * L
        assert T <= ATT_MAX_T and B * 2 * ((L + self.qb - 1) // self.qb) * self.cw <= self.cnt.numel()
        page = cfg['page_size']
        pt = data['page_table']
        bf = self._bufs(cfg, pt.shape[1], page, data['k_cache'].device)
        prm = _AttP()
        prm.qkv, prm.q8 = (qkv.data_ptr() if qkv is not None else 0, bf['q8'].data_ptr())
        prm.k_cache, prm.v_cache = (data['k_cache'].data_ptr(), data['v_cache'].data_ptr())
        prm.cache_loc, prm.page_table = (data['cache_loc'].data_ptr(), pt.data_ptr())
        prm.seq_lens = data['seq_lens'].data_ptr()
        prm.k_scale, prm.v_scale = (data['k_scale'].data_ptr(), data['v_scale'].data_ptr())
        prm.inv_freq = self.inv_freq.data_ptr()
        prm.kp, prm.vp, prm.ctab, prm.out = (bf['kp'].data_ptr(), bf['vp'].data_ptr(), bf['ctab'].data_ptr(), bf['out'].data_ptr())
        prm.oacc, prm.lacc, prm.cnt = (self.oacc.data_ptr(), self.lacc.data_ptr(), self.cnt.data_ptr())
        prm.hacc, prm.hl = (self.hacc.data_ptr(), self.hl.data_ptr())
        comb3 = getattr(self.mod, 'comb3', False) or self.mod_sk is not None
        prm.pslot = self.pslot.data_ptr() if prm.B <= PSLOT_MAX_B and (comb3 or prm.B * prm.L <= PSLOT_MAX_T) else 0
        prm.B, prm.L, prm.window, prm.rope = (B, L, cfg['window'], 1 if cfg['rope_theta'] else 0)
        prm.page, prm.max_pages, prm.nta, prm.nqb = (page, pt.shape[1], bf['nta'], bf['nqb'])
        prm.qscale = float(cfg['sm_scale'] * cfg['qk_scale_factor'] * ATT_LOG2E)
        assert cfg['rope_theta'] in (0.0, 500000.0)
        prm.part = 0
        prm.rope_tab, prm.npos = (self.rope_tab.data_ptr(), self.npos)
        prm.unit = 0
        prm.agrid = self.grid
        prm.sktab = self.sktab.data_ptr() if (not cfg['window'] and B * (self.grid + 1 + 6 * bf['nqb']) <= self.sktab.numel() and bf['nqb'] < 128 * 17) else 0
        if cfg['window'] and UNIT_SLIDING:
            units = B * 2 * ((L + self.qb - 1) // self.qb)
            prm.unit = max(1, min(UNIT_SPLIT_MAX, self.grid // units)) if UNIT_SPLIT_MAX > 1 else 1
            if prm.unit > 1 and T > self.hacc.shape[0]:
                prm.unit = 1
        return (prm, bf)
ATT_DEFINES = ['ATT_SK_BETA 12', 'ATT_CW 3', 'ATT_POLY 0', 'ATT_PP 0', 'ATT_F16S 1', 'ATT_EXPQ 1', 'ATT_USHIFT 1', 'KVP_ILP 1']
ATT_SLIDING_MIN = 0
_att_base_prepare = prepare

def prepare(weights):
    state = _att_base_prepare(weights)
    state['att'] = PrefillAttention(weights['qkv_gate'].device, ATT_DEFINES)
    torch.cuda.synchronize()
    return state
import ctypes
import hashlib
import os
import struct
import ctypes
import hashlib
import os
import struct
import torch
_SK2_HDR = '\ntypedef unsigned int u32;\ntypedef unsigned long long u64;\n#define DEVI __device__ __forceinline__\n\nstruct __align__(64) TMap { u64 d[16]; };\nstruct __align__(64) Params {\n  TMap ta, tb;          // A = x [M][K], B = W [N][K] (BF16, K-major, 128B swizzle)\n  TMap to;              // output map (EPI 1)\n  void* out;            // [m_out][ldo] BF16 or FP32\n  const int4* seg;      // segments: {ta | tb << 16, k0 | k1 << 16, role | ncon << 8, slot}\n  const int2* rng;      // per CTA (cluster): first segment, count\n  float* ws;            // partial slots: [slot][CL][NWG][RM * BN / 8][128][4] floats\n  int* flags;           // [tiles][NWG]\n  unsigned long long* trace;\n  int ldo, m_out, n_out, ntb;\n  int pf;               // W k-blocks prefetched into L2 before the PDL wait (beyond the ring)\n  int npre;             // ring stages whose W load goes out before the PDL wait (the rest after, beside x)\n  int stagger;          // > 0: only this many stages go out before stage 0\'s data has landed (cold-start probe)\n  int dp_tiles;         // > 0: implicit data-parallel schedule (no table reads: two dependent cold loads before the\n  int dp_nta, dp_kb, dp_mfast;   // first TMA cost ~1 us): CTA c takes tiles c, c + ncl, ...; m-tiles fastest if dp_mfast\n};\n\nDEVI int4 get_seg(const Params& p, int i, int cid, int ncl) {\n  if (p.dp_tiles > 0) {\n    const int t = cid + i * ncl;\n    const int ta = p.dp_mfast ? t % p.dp_nta : t / p.ntb, tb = p.dp_mfast ? t / p.dp_nta : t % p.ntb;\n    return make_int4(ta | (tb << 16), p.dp_kb << 16, 0, 0);\n  }\n  return p.seg[i];\n}\n\nDEVI u32 smem_addr(const void* p) {\n  u32 r;\n  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));\n  return r;\n}\nDEVI void mbar_init(u32 bar, u32 count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }\nDEVI void mbar_arrive_tx(u32 bar, u32 bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");\n}\nDEVI void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{ .reg .pred P1; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; bra WAIT_%=; DONE_%=: }"\n               :: "r"(bar), "r"(parity) : "memory");\n}\nDEVI void mbar_arrive_if(u32 bar, bool pred) {\n  asm volatile("{ .reg .pred P1; setp.ne.b32 P1, %1, 0; @P1 mbarrier.arrive.shared::cta.b64 _, [%0]; }" :: "r"(bar), "r"((int)pred) : "memory");\n}\nDEVI void mbar_arrive_peer_if(u32 bar, u32 peer, bool pred) {\n  asm volatile("{ .reg .pred P1; .reg .b32 ra; setp.ne.b32 P1, %2, 0; mapa.shared::cluster.u32 ra, %0, %1;"\n               " @P1 mbarrier.arrive.shared::cluster.b64 _, [ra]; }" :: "r"(bar), "r"(peer), "r"((int)pred) : "memory");\n}\nDEVI void tma_2d(u32 dst, const TMap* tm, int c0, int c1, u32 bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory");\n}\nDEVI void tma_2d_mc(u32 dst, const TMap* tm, int c0, int c1, u32 bar, unsigned short mask) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"\n               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");\n}\nDEVI void tma_prefetch_2d(const TMap* tm, int c0, int c1) {\n  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"(tm), "r"(c0), "r"(c1) : "memory");\n}\nDEVI u32 cluster_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }\nDEVI u32 cluster_id_x() { u32 r; asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(r)); return r; }\nDEVI void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }\nDEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\nDEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\nDEVI u64 desc128(u32 saddr) {\n  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);\n}\nDEVI u32 pack_bf16(float lo, float hi) {\n  u32 r;\n  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));\n  return r;\n}\nDEVI void st_v4(void* p, u32 a, u32 b, u32 c, u32 d) {\n  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");\n}\nDEVI void st_v1(void* p, u32 a) { asm volatile("st.global.b32 [%0], %1;" :: "l"(p), "r"(a) : "memory"); }\nDEVI void st_f2(void* p, float a, float b) { asm volatile("st.global.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory"); }\nDEVI void st_cg_f4(float* p, float a, float b, float c, float d) {\n  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");\n}\nDEVI float4 ld_cg_f4(const float* p) {\n  float4 v;\n  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");\n  return v;\n}\nDEVI void flag_release_add(int* f) {\n  asm volatile("{ fence.acq_rel.gpu; red.relaxed.gpu.global.add.s32 [%0], 1; }" :: "l"(f) : "memory");\n}\nDEVI int flag_acquire(const int* f) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");\n  return v;\n}\nDEVI void flag_reset(int* f) { asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(f) : "memory"); }\nDEVI u64 globaltimer() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\nDEVI void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }\nDEVI void stsm4(u32 a, u32 x, u32 y, u32 z, u32 w) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");\n}\nDEVI void stsm2(u32 a, u32 x, u32 y) { asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};" :: "r"(a), "r"(x), "r"(y) : "memory"); }\nDEVI void sts_f2(u32 a, float x, float y) { asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }\nDEVI void tma_store_2d(const TMap* tm, u32 src, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" :: "l"(tm), "r"(src), "r"(c0), "r"(c1) : "memory");\n}\nDEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }\nDEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }\nDEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }\nDEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }\nDEVI void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\n'

def _sk2_wgmma_def(n):
    r = n // 2
    regs = ','.join((f'%{i}' for i in range(r)))
    cons = ', '.join((f'"+f"(d[{i}])' for i in range(r)))
    return f'template <> DEVI void wgmma<{n}>(float* d, u64 da, u64 db, int sc) {{\n  asm volatile("{{ .reg .pred p; setp.ne.b32 p, %{r + 2}, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{r}, %{r + 1}, p, 1, 1, 0, 0; }}" : {cons} : "l"(da), "l"(db), "r"(sc));\n}}\n'
_SK2_BODY = '\n// NWG consumer warpgroups x RM m64 blocks = BM rows (tokens); BN = NSUB x SUBN columns (W rows).\n// CL 2: a cluster pair runs the same segments on m-tiles 2 ta and 2 ta + 1 and multicasts the W tile\n// (each CTA loads half of its rows into both CTAs). O32: FP32 output. TRIG: when this grid lets its\n// dependents launch (0: at exit, 1: at start, 2: after its last mainloop).\n#define SK_TR_N 64\n// PP: pingpong - each of the two consumer warpgroups owns whole tiles (BM = 64 RM rows) of the CTA\'s list,\n// alternating; a warpgroup starts waiting on its tile\'s stages only after the other has passed all of its previous\n// tile\'s waits (an ordered handshake on named barriers 1/2), so mainloops follow each other on the tensor cores and\n// one warpgroup\'s epilogue runs under the other\'s mainloop.\ntemplate <int NWG, int RM, int BN, int SUBN, int NS, int CL, int O32, int TRIG, int EPI, int PP>\nDEVI void sk_body(const Params& p) {\n  static_assert(!PP || (NWG == 2 && EPI == 0 && CL == 1), "pingpong: two warpgroups, direct epilogue, no cluster");\n  constexpr int BM = 64 * RM * (PP ? 1 : NWG);\n  constexpr int A_BYTES = BM * 128, B_BYTES = BN * 128;\n  constexpr int STAGE = A_BYTES + B_BYTES;\n  constexpr int NSUB = BN / SUBN;\n  constexpr int B_LD = CL == 2 ? BN / 2 : BN;\n  constexpr int A_BOX = BM > 256 ? BM / 2 : BM;\n  constexpr int B_BOX = B_LD > 256 ? B_LD / 2 : B_LD;\n  constexpr int WSF = RM * 64 * BN;            // floats of one warpgroup\'s part of a partial tile\n  static_assert(BN % SUBN == 0 && SUBN % 8 == 0 && SUBN <= 256, "bad N");\n  static_assert(CL == 1 || (BN / 2) % 8 == 0, "multicast halves need whole 8-row swizzle atoms");\n  // EPI 1: the last segment\'s tile leaves through the drained ring: panels of 128-byte rows (64 BF16 / 32 FP32\n  // columns, 128B swizzle) [BN / PW][BM rows], then TMA stores (one per warpgroup and panel)\n  // EPI 2: every tile but the CTA\'s last leaves through a dedicated staging buffer (same panel layout) by TMA\n  // stores that drain while the next tile computes; the last tile is stored straight from registers\n  constexpr int PW = O32 ? 32 : 64;\n  static_assert(EPI == 0 || BN % PW == 0, "TMA-store epilogue needs whole 128-byte panels");\n  static_assert(EPI != 1 || (BN / PW) * BM * 128 <= NS * STAGE, "ring staging does not fit");\n  constexpr int STG = EPI == 2 ? (BN / PW) * BM * 128 : 0;\n\n  extern __shared__ __align__(1024) unsigned char smem[];\n  const u32 sbase = (smem_addr(smem) + 1023) & ~1023u;\n  const u32 bars = sbase + NS * STAGE + STG;     // full[NS], empty[NS]\n  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;\n#ifdef SK_TRACE\n  u64* trc = p.trace + ((size_t)blockIdx.x * (NWG + 1) + wg) * SK_TR_N;\n  if (lt == 0) { trc[0] = globaltimer(); trc[30] = clock64(); }\n#endif\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * NS + 8 * s, PP ? 1 : NWG * CL); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  if (tid == NWG * 128) {\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.ta) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.tb) : "memory");\n    if (EPI) asm volatile("prefetch.tensormap [%0];" :: "l"(&p.to) : "memory");\n  }\n  __syncthreads();\n  if (CL == 2) cluster_sync();\n  if (TRIG == 1) pdl_launch();\n  const u32 rank = CL == 2 ? cluster_rank() : 0;\n  const int cid = CL == 2 ? (int)cluster_id_x() : (int)blockIdx.x;\n  const int ncl = CL == 2 ? (int)(gridDim.x / 2) : (int)gridDim.x;\n  int2 rg;\n  if (p.dp_tiles > 0) { rg.x = 0; rg.y = cid < p.dp_tiles ? (p.dp_tiles - 1 - cid) / ncl + 1 : 0; }\n  else rg = p.rng[cid];\n\n  if (wg == NWG) {\n    // ------------------------------------------------------------------ producer\n    if (NWG == 3) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");\n    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");\n    if (lt == 0) {\n      auto load_b = [&](int st, int kb, int tb) {\n        const u32 sbb = sbase + st * STAGE + A_BYTES, full = bars + 8 * st;\n#pragma unroll\n        for (int h = 0; h < B_LD / B_BOX; ++h) {\n          const int off = (CL == 2 ? (int)rank * B_LD : 0) + h * B_BOX;\n          if (CL == 2) tma_2d_mc(sbb + off * 128, &p.tb, kb * 64, tb * BN + off, full, (unsigned short)3);\n          else tma_2d(sbb + off * 128, &p.tb, kb * 64, tb * BN + off, full);\n        }\n      };\n      auto load_a = [&](int st, int kb, int ta) {\n        const u32 sa = sbase + st * STAGE, full = bars + 8 * st;\n#pragma unroll\n        for (int h = 0; h < BM / A_BOX; ++h) tma_2d(sa + h * A_BOX * 128, &p.ta, kb * 64, ta * BM + h * A_BOX, full);\n      };\n      int st = 0, ph = 0;\n      bool first = true;\n      for (int i = rg.x; i < rg.x + rg.y; ++i) {\n        const int4 sg = get_seg(p, i, cid, ncl);\n        const int ta = CL == 2 ? 2 * (sg.x & 0xffff) + (int)rank : (sg.x & 0xffff), tb = sg.x >> 16;\n        const int k0 = sg.y & 0xffff, k1 = sg.y >> 16;\n        int kb = k0;\n        if (first) {\n          // the ring starts empty: the weights of the first stages (and an L2 prefetch of the next\n          // weight k-blocks) before waiting on the previous grid; the activations after it\n          const int n0 = min(NS, k1 - k0), npre = min(p.npre, n0);\n          for (int s = 0; s < npre; ++s) { mbar_arrive_tx(bars + 8 * s, STAGE); load_b(s, k0 + s, tb); }\n          // L2 prefetch of the next pf weight k-blocks of this CTA\'s list (past the ring\'s), before the wait\n          int left = p.pf;\n          for (int j = i; j < rg.x + rg.y && left > 0; ++j) {\n            const int4 s2 = j == i ? sg : get_seg(p, j, cid, ncl);\n            const int tb2 = s2.x >> 16, ke = s2.y >> 16;\n            for (int kq = j == i ? k0 + npre : (s2.y & 0xffff); kq < ke && left > 0; ++kq, --left)\n#pragma unroll\n              for (int h = 0; h < B_LD / B_BOX; ++h)\n                tma_prefetch_2d(&p.tb, kq * 64, tb2 * BN + (CL == 2 ? (int)rank * B_LD : 0) + h * B_BOX);\n          }\n          pdl_wait();\n          for (int s = 0; s < n0; ++s) {\n            if (p.stagger > 0 && s == p.stagger) mbar_wait(bars, 0);   // stage 0 landed: the rest of the ring\n            if (s >= npre) { mbar_arrive_tx(bars + 8 * s, STAGE); load_b(s, k0 + s, tb); }\n            load_a(s, k0 + s, ta);\n          }\n          kb = k0 + n0;\n          st = n0 % NS;\n          ph = (n0 == NS) ? 1 : 0;\n          first = false;\n        }\n        for (; kb < k1; ++kb) {\n          mbar_wait(bars + 8 * NS + 8 * st, ph ^ 1);\n          mbar_arrive_tx(bars + 8 * st, STAGE);\n          load_b(st, kb, tb);\n          load_a(st, kb, ta);\n          if (++st == NS) { st = 0; ph ^= 1; }\n        }\n      }\n      if (first) pdl_wait();\n    }\n    if (CL == 2) { __syncwarp(); cluster_sync(); }\n    return;\n  }\n\n  // -------------------------------------------------------------------- consumers\n  if (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");\n  const int warp = lt >> 5, lane = lt & 31, g = lane >> 2, tq = lane & 3;\n  const u32 peer = rank ^ 1;\n  float acc[RM][BN / 2];\n  int st = 0, ph = 0;\n  bool pend = false;     // EPI 2: this warpgroup\'s TMA stores from the staging buffer may still be reading it\n  const int cw = PP ? 0 : wg;   // this warpgroup\'s row block in the tile\n#ifdef SK_TRACE\n  int nseg = 0;\n#endif\n  int jt = 0;\n  for (int i = rg.x; i < rg.x + rg.y; ++i, ++jt) {\n    const int4 sg = get_seg(p, i, cid, ncl);\n    const int ta = CL == 2 ? 2 * (sg.x & 0xffff) + (int)rank : (sg.x & 0xffff), tb = sg.x >> 16;\n    const int k0 = sg.y & 0xffff, k1 = sg.y >> 16;\n    const int role = sg.z & 0xff, ncon = sg.z >> 8;\n    if (PP && (jt & 1) != wg) {\n      // the other warpgroup\'s tile: its k-blocks pass through the ring\n      const int n = k1 - k0;\n      st += n % NS; ph ^= (n / NS) & 1;\n      if (st >= NS) { st -= NS; ph ^= 1; }\n      continue;\n    }\n    if (PP && jt > 0) named_sync(1 + wg, 256);   // the other warpgroup has passed its previous tile\'s waits\n    // the first k-block is peeled so every wgmma\'s scale-d is a compile-time constant (a runtime\n    // predicate makes ptxas serialize the wgmmas: C7515)\n    int prev = st;\n    {\n      mbar_wait(bars + 8 * st, ph);\n#ifdef SK_TRACE\n      if (lt == 0 && i == rg.x) trc[1] = globaltimer();\n#endif\n      const u32 sa = sbase + st * STAGE + cw * RM * 64 * 128, sbb = sbase + st * STAGE + A_BYTES;\n      wg_fence();\n#pragma unroll\n      for (int k = 0; k < 4; ++k)\n#pragma unroll\n        for (int r = 0; r < RM; ++r)\n#pragma unroll\n          for (int s = 0; s < NSUB; ++s)\n            wgmma<SUBN>(&acc[r][s * SUBN / 2], desc128(sa + r * 8192) + 2 * k, desc128(sbb + s * SUBN * 128) + 2 * k, k > 0 ? 1 : 0);\n      wg_commit();\n      if (++st == NS) { st = 0; ph ^= 1; }\n    }\n    for (int kb = k0 + 1; kb < k1; ++kb) {\n      mbar_wait(bars + 8 * st, ph);\n      const u32 sa = sbase + st * STAGE + cw * RM * 64 * 128, sbb = sbase + st * STAGE + A_BYTES;\n      wg_fence();\n#pragma unroll\n      for (int k = 0; k < 4; ++k)\n#pragma unroll\n        for (int r = 0; r < RM; ++r)\n#pragma unroll\n          for (int s = 0; s < NSUB; ++s)\n            wgmma<SUBN>(&acc[r][s * SUBN / 2], desc128(sa + r * 8192) + 2 * k, desc128(sbb + s * SUBN * 128) + 2 * k, 1);\n      wg_commit();\n      wg_wait<1>();\n      mbar_arrive_if(bars + 8 * NS + 8 * prev, lt == 0);\n      if (CL == 2) mbar_arrive_peer_if(bars + 8 * NS + 8 * prev, peer, lt == 0);\n      prev = st;\n      if (++st == NS) { st = 0; ph ^= 1; }\n    }\n    if (PP && i + 1 < rg.x + rg.y) asm volatile("bar.arrive %0, 256;" :: "r"(2 - wg) : "memory");\n    wg_wait<0>();\n    mbar_arrive_if(bars + 8 * NS + 8 * prev, lt == 0);\n    if (CL == 2) mbar_arrive_peer_if(bars + 8 * NS + 8 * prev, peer, lt == 0);\n#ifdef SK_TRACE\n    if (lt == 0 && nseg < 12) trc[4 + 2 * nseg] = globaltimer();\n#endif\n    if (TRIG == 2 && i == rg.x + rg.y - 1) pdl_launch();\n    int* flag = p.flags + ((size_t)ta * p.ntb + tb) * NWG + wg;\n    if (role == 1) {\n      // ---- hand-off: this warpgroup\'s accumulators to the slot, in the fragment\'s own layout\n      float* wsl = p.ws + ((size_t)(sg.w * CL + (int)rank) * NWG + wg) * WSF;\n#pragma unroll\n      for (int r = 0; r < RM; ++r)\n#pragma unroll\n        for (int j = 0; j < BN / 8; ++j)\n          st_cg_f4(wsl + ((size_t)(r * (BN / 8) + j) * 128 + lt) * 4, acc[r][4 * j], acc[r][4 * j + 1], acc[r][4 * j + 2], acc[r][4 * j + 3]);\n      named_sync(1 + wg, 128);\n      if (lt == 0) flag_release_add(flag);\n#ifdef SK_TRACE\n      if (lt == 0 && nseg < 12) trc[5 + 2 * nseg] = globaltimer();\n      ++nseg;\n#endif\n      continue;\n    }\n    if (role == 2) {\n      // ---- owner: wait for every contributor\'s slot, add them\n      if (lt == 0) {\n        while (flag_acquire(flag) < ncon) { }\n        flag_reset(flag);\n      }\n      named_sync(1 + wg, 128);\n      for (int c = 0; c < ncon; ++c) {\n        const float* wsl = p.ws + ((size_t)((sg.w + c) * CL + (int)rank) * NWG + wg) * WSF;\n#pragma unroll\n        for (int r = 0; r < RM; ++r)\n#pragma unroll\n          for (int j = 0; j < BN / 8; ++j) {\n            const float4 v = ld_cg_f4(wsl + ((size_t)(r * (BN / 8) + j) * 128 + lt) * 4);\n            acc[r][4 * j] += v.x; acc[r][4 * j + 1] += v.y; acc[r][4 * j + 2] += v.z; acc[r][4 * j + 3] += v.w;\n          }\n      }\n    }\n    const bool last = i == rg.x + rg.y - 1;\n    if ((EPI == 1 && last) || (EPI == 2 && !last)) {\n      // ---- EPI 1, last tile: stage through the drained ring (every consumer warpgroup must be past its wgmma\n      // reads); EPI 2: through the staging buffer once this warpgroup\'s previous stores have read it.\n      // Then one TMA store per panel of this warpgroup\'s rows.\n      if (EPI == 1) {\n        named_sync(NWG + 1, NWG * 128);\n      } else if (pend) {\n        if (lt == 0) bulk_wait_read0();\n        named_sync(1 + wg, 128);\n      }\n      const u32 pb = EPI == 1 ? sbase : sbase + NS * STAGE;\n      if (!O32) {\n#pragma unroll\n        for (int r = 0; r < RM; ++r) {\n          const int q = lane >> 3;\n          const int row = (cw * RM + r) * 64 + 16 * warp + (lane & 7) + 8 * (q & 1);\n#pragma unroll\n          for (int j = 0; j < BN / 8; j += 2) {\n            const int cb = j + (q >> 1);\n            const u32 a = pb + (cb >> 3) * (BM * 128) + row * 128 + (((cb & 7) ^ (row & 7)) << 4);\n            stsm4(a, pack_bf16(acc[r][4 * j], acc[r][4 * j + 1]), pack_bf16(acc[r][4 * j + 2], acc[r][4 * j + 3]),\n                  pack_bf16(acc[r][4 * j + 4], acc[r][4 * j + 5]), pack_bf16(acc[r][4 * j + 6], acc[r][4 * j + 7]));\n          }\n        }\n      } else {\n#pragma unroll\n        for (int r = 0; r < RM; ++r)\n#pragma unroll\n          for (int hr = 0; hr < 2; ++hr) {\n            const int row = (cw * RM + r) * 64 + 16 * warp + g + 8 * hr;\n#pragma unroll\n            for (int j = 0; j < BN / 8; ++j) {\n              const int col = 8 * j + 2 * tq;\n              const u32 a = pb + (col >> 5) * (BM * 128) + row * 128 + ((((col & 31) >> 2) ^ (row & 7)) << 4) + (tq & 1) * 8;\n              sts_f2(a, acc[r][4 * j + 2 * hr], acc[r][4 * j + 2 * hr + 1]);\n            }\n          }\n      }\n      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n      named_sync(1 + wg, 128);\n      if (lt == 0) {\n#pragma unroll\n        for (int pp = 0; pp < BN / PW; ++pp)\n          tma_store_2d(&p.to, pb + pp * (BM * 128) + wg * RM * 64 * 128, tb * BN + pp * PW, ta * BM + wg * RM * 64);\n        bulk_commit();\n        if (EPI == 1) bulk_wait_read0();\n      }\n      pend = true;\n#ifdef SK_TRACE\n      if (lt == 0 && nseg < 12) trc[5 + 2 * nseg] = globaltimer();\n      ++nseg;\n#endif\n      continue;\n    }\n    // ------------------------------------------------------------------ epilogue (registers -> global)\n    // rows (tokens) ta*BM + (wg*RM + r)*64 + 16 warp + g (+8); cols tb*BN + 8 j + 2 tq (+1)\n#pragma unroll\n    for (int r = 0; r < RM; ++r) {\n#pragma unroll\n      for (int hr = 0; hr < 2; ++hr) {\n        const int row = ta * BM + (cw * RM + r) * 64 + 16 * warp + g + 8 * hr;\n        const bool ok = row < p.m_out;\n        if (O32) {\n          float* o = reinterpret_cast<float*>(p.out) + (size_t)row * p.ldo + tb * BN + 2 * tq;\n#pragma unroll\n          for (int j = 0; j < BN / 8; ++j)\n            if (ok && tb * BN + 8 * j < p.n_out) st_f2(o + 8 * j, acc[r][4 * j + 2 * hr], acc[r][4 * j + 2 * hr + 1]);\n        } else {\n          unsigned short* o = reinterpret_cast<unsigned short*>(p.out) + (size_t)row * p.ldo + tb * BN;\n          // groups of 4 n8 blocks: a 4 x 4 transpose across the quad gives each lane 8 consecutive columns\n#pragma unroll\n          for (int j4 = 0; j4 < BN / 32; ++j4) {\n            u32 v[4];\n#pragma unroll\n            for (int q = 0; q < 4; ++q) v[q] = pack_bf16(acc[r][4 * (4 * j4 + q) + 2 * hr], acc[r][4 * (4 * j4 + q) + 2 * hr + 1]);\n            {\n              const bool odd = tq & 1;\n              const u32 s0 = odd ? v[0] : v[1], s1 = odd ? v[2] : v[3];\n              const u32 r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);\n              if (odd) { v[0] = r0; v[2] = r1; } else { v[1] = r0; v[3] = r1; }\n            }\n            {\n              const bool hi = tq & 2;\n              const u32 s0 = hi ? v[0] : v[2], s1 = hi ? v[1] : v[3];\n              const u32 r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);\n              if (hi) { v[0] = r0; v[1] = r1; } else { v[2] = r0; v[3] = r1; }\n            }\n            const int col = 32 * j4 + 8 * tq;\n            if (ok && tb * BN + col < p.n_out) st_v4(o + col, v[0], v[1], v[2], v[3]);\n          }\n#pragma unroll\n          for (int j = (BN / 32) * 4; j < BN / 8; ++j) {\n            const u32 v = pack_bf16(acc[r][4 * j + 2 * hr], acc[r][4 * j + 2 * hr + 1]);\n            if (ok && tb * BN + 8 * j < p.n_out) st_v1(o + 8 * j + 2 * tq, v);\n          }\n        }\n      }\n    }\n#ifdef SK_TRACE\n    if (lt == 0 && nseg < 12) trc[5 + 2 * nseg] = globaltimer();\n    ++nseg;\n#endif\n  }\n  if (EPI && pend && lt == 0) bulk_wait0();\n#ifdef SK_TRACE\n  if (lt == 0) { trc[2] = globaltimer(); trc[3] = nseg; trc[31] = clock64(); }\n#endif\n  if (CL == 2) cluster_sync();\n}\n'

class Sk2Cfg:
    """One kernel instantiation: NWG consumer warpgroups x RM m64 blocks (BM = 64 RM NWG token rows), BN W rows
    per tile in wgmma instructions of SUBN, NS ring stages, CL cluster size (2: W multicast), O32 output,
    TRIG (0 exit, 1 start, 2 after the last mainloop), EPI (1: the last tile through the drained ring + TMA store)."""

    def __init__(self, nwg, rm, bn, subn=None, ns=4, cl=1, o32=0, trig=0, epi=0, pp=0):
        self.nwg, self.rm, self.bn = (nwg, rm, bn)
        self.subn = subn or bn
        self.ns, self.cl, self.o32, self.trig, self.epi, self.pp = (ns, cl, o32, trig, epi, pp)
        self.bm = 64 * rm * (1 if pp else nwg)
        assert not pp or (nwg == 2 and epi == 0 and (cl == 1))
        assert bn % self.subn == 0 and self.subn % 8 == 0 and (self.subn <= 256)
        assert rm * bn // 2 <= (128 if nwg == 3 else 192), 'accumulators do not fit'
        assert self.smem <= 232448, f'smem {self.smem}'
        if epi:
            pw = 32 if o32 else 64
            assert bn % pw == 0, 'TMA-store epilogue needs whole 128-byte panels'
            assert epi != 1 or bn // pw * self.bm * 128 <= ns * self.stage, 'ring staging does not fit'

    @property
    def name(self):
        return f'sk2_{self.nwg}_{self.rm}_{self.bn}_{self.subn}_{self.ns}_{self.cl}_{self.o32}_{self.trig}_{self.epi}_{self.pp}'

    @property
    def stage(self):
        return (self.bm + self.bn) * 128

    @property
    def stg(self):
        return self.bn // (32 if self.o32 else 64) * self.bm * 128 if self.epi == 2 else 0

    @property
    def smem(self):
        return 1024 + self.ns * self.stage + self.stg + 16 * self.ns

    @property
    def threads(self):
        return 128 * (self.nwg + 1)

    def a_box(self):
        return self.bm // 2 if self.bm > 256 else self.bm

    def b_box(self):
        b = self.bn // 2 if self.cl == 2 else self.bn
        return b // 2 if b > 256 else b

    def inst(self):
        return f'extern "C" __global__ void __launch_bounds__({self.threads}, 1) {self.name}(const __grid_constant__ Params p) {{ sk_body<{self.nwg}, {self.rm}, {self.bn}, {self.subn}, {self.ns}, {self.cl}, {self.o32}, {self.trig}, {self.epi}, {self.pp}>(p); }}\n'

    def __repr__(self):
        return f'Sk2Cfg(nwg={self.nwg}, rm={self.rm}, bn={self.bn}, subn={self.subn}, ns={self.ns}, cl={self.cl}, o32={self.o32}, trig={self.trig}, epi={self.epi}, pp={self.pp})'

def sk2_parse_cfg(s):
    """'nwg=3,rm=1,bn=256,subn=128,ns=4[,cl=2][,o32=1][,trig=2]' -> Cfg"""
    kv = {k: int(v) for k, v in (x.split('=') for x in s.split(',') if x)}
    return Sk2Cfg(kv.pop('nwg'), kv.pop('rm'), kv.pop('bn'), **kv)

def _sk2_build_source(cfgs, defines=()):
    subns = sorted({c.subn for c in cfgs})
    defs = ''.join((f"#define {d.replace('=', ' ')}\n" for d in defines if d))
    src = defs + _SK2_HDR + 'template <int N> DEVI void wgmma(float* d, u64 da, u64 db, int sc);\n'
    src += ''.join((_sk2_wgmma_def(n) for n in subns))
    src += _SK2_BODY
    src += ''.join((c.inst() for c in cfgs))
    return src

def sk2_schedule(n_ta, n_tb, kb, grid, kind='sk', order='m', split=1):
    """Per-CTA segment lists over the tile grid (n_ta m-tiles x n_tb n-tiles, kb k-blocks each).
    kind 'sk': stream-K, the n_tiles * kb iterations split evenly over `grid` CTAs in tile order;
    kind 'dp': whole tiles dealt round-robin; kind 'split': every tile cut into `split` equal k-ranges, the
    pieces dealt round-robin. order 'm': m-tiles fastest (CTAs on one W tile run together), 'n': n fastest.
    Returns (segs, rng, nslots): segs [ta, tb, k0, k1, role, ncon, slot]; role 0 FULL, 1 PART, 2 OWN."""
    tiles = [(ta, tb) for tb in range(n_tb) for ta in range(n_ta)] if order == 'm' else [(ta, tb) for ta in range(n_ta) for tb in range(n_tb)]
    per = [[] for _ in range(grid)]
    if kind == 'sk':
        tot = len(tiles) * kb
        bounds = [g * tot // grid for g in range(grid + 1)]
        for g in range(grid):
            a, b = (bounds[g], bounds[g + 1])
            while a < b:
                t, k0 = divmod(a, kb)
                k1 = min(kb, k0 + (b - a))
                per[g].append([t, k0, k1])
                a += k1 - k0
    elif kind == 'dp':
        for i, _ in enumerate(tiles):
            per[i % grid].append([i, 0, kb])
    elif kind == 'split':
        pieces = []
        for i, _ in enumerate(tiles):
            for s in range(split):
                pieces.append([i, s * kb // split, (s + 1) * kb // split])
        for j, pc in enumerate(pieces):
            per[j % grid].append(pc)
        for g in range(grid):
            per[g].sort(key=lambda s: (s[1] == 0, s[0]))
    else:
        raise ValueError(kind)
    by_tile = {}
    for g in range(grid):
        for j, s in enumerate(per[g]):
            by_tile.setdefault(s[0], []).append((g, j))
    nslots = 0
    out = [[None] * len(per[g]) for g in range(grid)]
    for t, lst in by_tile.items():
        ta, tb = tiles[t]
        if len(lst) == 1:
            g, j = lst[0]
            s = per[g][j]
            assert s[1] == 0 and s[2] == kb
            out[g][j] = [ta, tb, 0, kb, 0, 0, 0]
            continue
        own = [(g, j) for g, j in lst if per[g][j][1] == 0]
        assert len(own) == 1
        others = [(g, j) for g, j in lst if per[g][j][1] != 0]
        first = nslots
        for c, (g, j) in enumerate(others):
            s = per[g][j]
            out[g][j] = [ta, tb, s[1], s[2], 1, 0, first + c]
        g, j = own[0]
        s = per[g][j]
        out[g][j] = [ta, tb, s[1], s[2], 2, len(others), first]
        nslots += len(others)
    segs, rng = ([], [])
    for g in range(grid):
        rng.append((len(segs), len(out[g])))
        segs.extend(out[g])
    return (segs, rng, nslots)

def sk2_check_schedule(segs, rng, n_ta, n_tb, kb):
    """Every (tile, k-block) covered exactly once; a PART never follows an OWN in a CTA's list that waits
    on it (no cycles: PARTs never wait)."""
    cover = {}
    for s in segs:
        for k in range(s[2], s[3]):
            key = (s[0], s[1], k)
            assert key not in cover, key
            cover[key] = 1
    assert len(cover) == n_ta * n_tb * kb
_SK2_CACHE_DIR = os.environ.get('SK2_CACHE', '')

def _sk2_compile(src):
    from cuda.bindings import nvrtc
    major, minor = torch.cuda.get_device_capability()
    arch = f'sm_{major}{minor}a'
    key = hashlib.sha1((arch + src).encode()).hexdigest()[:20]
    path = os.path.join(_SK2_CACHE_DIR, f'{key}.cubin') if _SK2_CACHE_DIR else ''
    if path and os.path.exists(path):
        return open(path, 'rb').read()
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b'gemm_sk2.cu', 0, [], [])
    opts = [f'--gpu-architecture={arch}'.encode(), b'-std=c++17', b'-default-device']
    err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b' ' * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError('NVRTC failed:\n' + log.decode(errors='replace'))
    _, size = nvrtc.nvrtcGetCUBINSize(prog)
    cubin = b' ' * size
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    if path:
        try:
            os.makedirs(_SK2_CACHE_DIR, exist_ok=True)
            with open(path + '.tmp', 'wb') as f:
                f.write(cubin)
            os.replace(path + '.tmp', path)
        except OSError:
            pass
    return cubin

class Sk2Module:

    def __init__(self, cfgs, defines=()):
        from cuda.bindings import driver
        self.d = driver
        self.cfgs = {c.name: c for c in cfgs}
        self.defines = tuple(defines)
        cubin = _sk2_compile(_sk2_build_source(list(self.cfgs.values()), self.defines))
        err, self.module = driver.cuModuleLoadData(cubin)
        if int(err):
            raise RuntimeError(f'cuModuleLoadData: {err}')
        self.funcs = {}
        for name, c in self.cfgs.items():
            err, f = driver.cuModuleGetFunction(self.module, name.encode())
            if int(err):
                raise RuntimeError(f'cuModuleGetFunction({name}): {err}')
            err, = driver.cuFuncSetAttribute(f, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.smem)
            if int(err):
                raise RuntimeError(f'smem {c.smem} for {name}: {err}')
            if c.cl > 1:
                driver.cuFuncSetAttribute(f, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
            self.funcs[name] = f
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        self._maxcl = {}

    def max_clusters(self, c):
        if c.name not in self._maxcl:
            d = self.d
            cfg = d.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (self.sms, 1, 1)
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (c.threads, 1, 1)
            cfg.sharedMemBytes = c.smem
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = (c.cl, 1, 1)
            cfg.attrs = [at]
            cfg.numAttrs = 1
            err, n = d.cuOccupancyMaxActiveClusters(self.funcs[c.name], cfg)
            self._maxcl[c.name] = int(n) if int(err) == 0 else self.sms // c.cl
        return self._maxcl[c.name]

    def launch(self, c, grid, params, pdl=True):
        d = self.d
        cfg = d.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (c.threads, 1, 1)
        cfg.sharedMemBytes = c.smem
        cfg.hStream = d.CUstream(torch.cuda.current_stream().cuda_stream)
        attrs = []
        if pdl:
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            at.value.programmaticStreamSerializationAllowed = 1
            attrs.append(at)
        if c.cl > 1:
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = (c.cl, 1, 1)
            attrs.append(at)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        err, = d.cuLaunchKernelEx(cfg, self.funcs[c.name], ctypes.addressof(argv), 0)
        if int(err):
            raise RuntimeError(f'launch {c.name}: {err}')
_SK2_TMAPS = {}

def _sk2_tmap(t, box_rows):
    """2-D tiled map over a row-major BF16 [rows, cols] tensor: box 64 columns (128 B) x box_rows, 128B swizzle,
    OOB zero fill."""
    key = (t.data_ptr(), tuple(t.shape), t.stride(0), box_rows, t.dtype)
    m = _SK2_TMAPS.get(key)
    if m is not None:
        return m
    from cuda.bindings import driver as d
    rows, k = t.shape
    es = t.element_size()
    dt = d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32 if t.dtype == torch.float32 else d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
    err, tm = d.cuTensorMapEncodeTiled(dt, d.cuuint32_t(2), t.data_ptr(), [d.cuuint64_t(k), d.cuuint64_t(rows)], [d.cuuint64_t(t.stride(0) * es)], [d.cuuint32_t(128 // es), d.cuuint32_t(box_rows)], [d.cuuint32_t(1), d.cuuint32_t(1)], d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, d.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B, d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if int(err):
        raise RuntimeError(f'cuTensorMapEncodeTiled failed: {err}')
    m = b''.join((struct.pack('<Q', int(v)) for v in tm.opaque))
    if len(_SK2_TMAPS) > 4096:
        _SK2_TMAPS.clear()
    _SK2_TMAPS[key] = m
    return m
_SK2_PARAM_BYTES = 3 * 128 + 128
_SK2_TRACE_N = 64
_SK2_MODS = {}

def sk2_module(cfgs, defines=()):
    key = (tuple(sorted((c.name for c in cfgs))), tuple(defines))
    m = _SK2_MODS.get(key)
    if m is None:
        m = _SK2_MODS[key] = Sk2Module(cfgs, defines)
    return m

class Sk2Plan:
    """out[M, N] = x[M, K] @ w[N, K]^T with config c and a shape-only schedule (built here, once)."""

    def __init__(self, c, M, N, K, kind='sk', order='m', split=1, grid=None, pf=0, npre=None, mod=None, defines=(), trace=False, stagger=0):
        self.c, self.M, self.N, self.K = (c, M, N, K)
        self.mod = mod or sk2_module([c], defines)
        assert K % 64 == 0
        kb = K // 64
        n_ta = (M + c.bm - 1) // c.bm
        n_tb = (N + c.bn - 1) // c.bn
        if c.cl == 2:
            n_ta = (n_ta + 1) // 2
        maxc = self.mod.max_clusters(c) if c.cl > 1 else self.mod.sms
        G = grid or maxc
        G = min(G, maxc)
        segs, rng, nslots = sk2_schedule(n_ta, n_tb, kb, G, kind=kind, order=order, split=split)
        sk2_check_schedule(segs, rng, n_ta, n_tb, kb)
        while rng and rng[-1][1] == 0:
            rng.pop()
        self.grid = len(rng) * c.cl
        self.nseg = len(segs)
        self.nslots = nslots
        self.segs_host = segs
        self.rng_host = rng
        dev = torch.device('cuda')
        enc = []
        for ta, tb, k0, k1, role, ncon, slot in segs:
            enc.append([ta | tb << 16, k0 | k1 << 16, role | ncon << 8, slot])
        self.seg_t = torch.tensor(enc if enc else [[0, 0, 0, 0]], dtype=torch.int32, device=dev).contiguous()
        self.rng_t = torch.tensor(rng, dtype=torch.int32, device=dev).contiguous()
        real_ta = n_ta * c.cl
        self.ntb = n_tb
        self.flags = torch.zeros(max(1, real_ta * n_tb * c.nwg), dtype=torch.int32, device=dev)
        self.ws = torch.empty(max(1, nslots * c.cl * c.bm * c.bn), dtype=torch.float32, device=dev)
        self.pf = pf
        self.npre = c.ns if npre is None else npre
        self.stagger = stagger
        self.dp = (n_ta * n_tb, n_ta, kb, 1 if order == 'm' else 0) if kind == 'dp' else (0, 0, 0, 0)
        self.trace = torch.zeros(self.grid * (c.nwg + 1) * _SK2_TRACE_N, dtype=torch.int64, device=dev) if trace else None
        self.n_ta, self.n_tb, self.kb = (n_ta, n_tb, kb)
        self._bufs = {}

    def describe(self):
        segs, rng = (self.segs_host, self.rng_host)
        roles = [s[4] for s in segs]
        lens = [sum((s[3] - s[2] for s in segs[a:a + n])) for a, n in rng]
        return f'grid {self.grid} tiles {self.n_ta * self.c.cl}x{self.n_tb} kb {self.kb} segs {len(segs)} (full {roles.count(0)}, part {roles.count(1)}, own {roles.count(2)}) kb/CTA {min(lens)}-{max(lens)}'

    def params(self, x, w, out):
        c = self.c
        raw = bytearray(_SK2_PARAM_BYTES)
        raw[0:128] = _sk2_tmap(x, c.a_box())
        raw[128:256] = _sk2_tmap(w, c.b_box())
        if c.epi:
            raw[256:384] = _sk2_tmap(out, c.rm * 64)
        struct.pack_into('<QQQQQQiiiiiiiiiii', raw, 384, out.data_ptr(), self.seg_t.data_ptr(), self.rng_t.data_ptr(), self.ws.data_ptr(), self.flags.data_ptr(), self.trace.data_ptr() if self.trace is not None else 0, out.stride(0), self.M, self.N, self.ntb, self.pf, self.npre, self.stagger, *self.dp)
        return ctypes.create_string_buffer(bytes(raw), _SK2_PARAM_BYTES)

    def run(self, x, w, out=None, pdl=True):
        if out is None:
            out = torch.empty((self.M, self.N), dtype=torch.float32 if self.c.o32 else torch.bfloat16, device=x.device)
        key = (x.data_ptr(), w.data_ptr(), out.data_ptr(), x.stride(0), out.stride(0))
        buf = self._bufs.get(key)
        if buf is None:
            if len(self._bufs) > 64:
                self._bufs.clear()
            buf = self._bufs[key] = self.params(x, w, out)
        self.mod.launch(self.c, self.grid, buf, pdl=pdl)
        return out
SK2_ROUTE = {(753, 8192, 1024, False): 'nwg=3,rm=1,bn=128,ns=4,epi=2|dp|m|1|0|128', (3012, 8192, 1024, False): 'nwg=2,rm=1,bn=256,ns=3,epi=2|dp|m|1|0|128'}
SK2_PLANS = {}
SK2_LT0 = {(3012, 4608, 8192, True): (500, 7), (3012, 8192, 4096, False): (423, 5)}
SK2_LT0_PLANS = {}

def _sk2_variant(spec):
    f = spec.split('|')
    c = sk2_parse_cfg(f[0])
    g = lambda i, d: f[i] if len(f) > i and f[i] else d
    return (c, g(1, 'sk'), g(2, 'm'), int(g(3, 1)), int(g(4, 0)), int(f[5]) if len(f) > 5 and f[5] else None, int(f[6]) if len(f) > 6 and f[6] else None, int(g(7, 0)))

def _sk2_cfg(key):
    c, kind, order, split, pf, grid, npre, stagger = _sk2_variant(SK2_ROUTE[key])
    if c.o32 != int(key[3]):
        c = Sk2Cfg(c.nwg, c.rm, c.bn, subn=c.subn, ns=c.ns, cl=c.cl, o32=int(key[3]), trig=c.trig, epi=c.epi, pp=c.pp)
    return (c, kind, order, split, pf, grid, npre, stagger)

def _sk2_plan(M, N, K, out32, mod=None):
    key = (M, N, K, out32)
    p = SK2_PLANS.get(key)
    if p is None and key in SK2_ROUTE:
        c, kind, order, split, pf, grid, npre, stagger = _sk2_cfg(key)
        p = SK2_PLANS[key] = Sk2Plan(c, M, N, K, kind=kind, order=order, split=split, grid=grid, pf=pf, npre=npre, mod=mod, stagger=stagger, trace=bool(os.environ.get('SK2_TRACE')))
    return p

def _sk2_ok(x, w):
    return x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and (x.dim() == 2) and (x.stride(1) == 1) and w.is_contiguous() and (x.stride(0) % 8 == 0) and (x.data_ptr() % 16 == 0)
_sk2_base_layer_dense = _layer_dense

def _layer_dense(x, w):
    if x.dim() == 2 and (x.shape[0], w.shape[0], x.shape[1], False) in SK2_ROUTE and _sk2_ok(x, w):
        return _sk2_plan(x.shape[0], w.shape[0], x.shape[1], False).run(x, w)
    if x.dim() == 2 and (x.shape[0], w.shape[0], x.shape[1], False) in SK2_LT0_PLANS and x.is_contiguous() and w.is_contiguous():
        plan, i = SK2_LT0_PLANS[x.shape[0], w.shape[0], x.shape[1], False]
        return plan.run(x, w, i)
    return _sk2_base_layer_dense(x, w)

def _sk2_fused_run(plan, index, x, w):
    """The fused pool + router GEMM (FP32 out)."""
    if (x.shape[0], w.shape[0], x.shape[1], True) in SK2_ROUTE and _sk2_ok(x, w):
        return _sk2_plan(x.shape[0], w.shape[0], x.shape[1], True).run(x, w)
    if (x.shape[0], w.shape[0], x.shape[1], True) in SK2_LT0_PLANS:
        p0, i0 = SK2_LT0_PLANS[x.shape[0], w.shape[0], x.shape[1], True]
        return p0.run(x, w, i0)
    return plan.run(x, w, index)
_sk2_base_prepare = prepare

def prepare(weights):
    state = _sk2_base_prepare(weights)
    state['qkv_smt'] = {}
    for _m, _sms in QKV_SMT.items():
        _w = state['dense']['qkv_gate']
        _plan = DenseLt(state['prefill_lt_library'], _m, _w.shape[0], _w.shape[1], state['prefill_lt_workspace'], sm_count=_sms)
        state['qkv_smt'][_m] = (_plan, 0)
    if SK2_ROUTE:
        mod = sk2_module(list({c.name: c for c in (_sk2_cfg(k)[0] for k in SK2_ROUTE)}.values()), ['SK_TRACE'] if os.environ.get('SK2_TRACE') else [])
        for M, N, K, out32 in SK2_ROUTE:
            _sk2_plan(M, N, K, out32, mod=mod)
    if SK2_LT0:
        ws0 = torch.empty(0, dtype=torch.uint8, device=weights['qkv_gate'].device)
        for (M, N, K, out32), (tile, custom) in SK2_LT0.items():
            p0 = DenseLt(state['prefill_lt_library'], M, N, K, ws0, out32=out32)
            i0 = p0.find(tile, custom)
            SK2_LT0_PLANS[M, N, K, out32] = (p0, 0 if i0 is None else i0)
    torch.cuda.synchronize()
    return state
_UB_BODY = '\nstruct __align__(64) UParams {\n  TMap ta, tb;              // e [M][4096], W [8192][4096] (BF16, K-major, 128B swizzle)\n  const int* tiles;         // [ntiles] GEMM tiles ta | tb << 16, in groups of m-tiles (n-tiles outer)\n  int* rq;                  // [nta] m-tiles in completion order, + 1\n  int* ctr;                 // [0] tiles taken, [1] boundary tickets taken, [2] boundary items streaming, [3] boundary\n                            // items available, [4] m-tiles completed, [5] CTAs done (the last one zeroes ctr, mdone, rq)\n  unsigned short* f;        // [M][8192] f\'\n  float* ssq;               // unused\n  int* mdone;               // [nta] tiles done per m-tile\n  const float* s; const unsigned short* a; const float* ra;\n  const float* A; const float* Bv; const float* C;\n  const float* wp1; const float* wn1;   // 1 + wpost, 1 + wnext (FP32)\n  float* sout; unsigned short* xout;\n  int M, ntb, kb, ntiles, nta, bcap, ntiles_m;   // ntiles_m: m-tiles (nta is 0 for a GEMM-only plan)\n  unsigned long long* trace;   // UB_TRACE: [grid][UB_TRN][4]\n};\n#define UB_TRN 96\n\n#define UB_BND 0x40000000\n#ifndef UB_R\n#define UB_R 8\n#endif\n#define UB_NQ 4\n#define UB_NT 8\n\nDEVI float bf_lo(u32 x) { return __int_as_float(x << 16); }\nDEVI float bf_hi(u32 x) { return __int_as_float(x & 0xFFFF0000u); }\nDEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\nDEVI void red_add_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }\nDEVI void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }\nDEVI int atom_acqrel_add(int* p, int v) { int r; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory"); return r; }\nDEVI int atom_acquire_add(int* p, int v) { int r; asm volatile("atom.acquire.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory"); return r; }\nDEVI void st_release(int* p, int v) { asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }\nDEVI int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }\nDEVI int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }\nDEVI float ld_cg_f32(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }\nDEVI void st_f4(float* p, float a, float b, float c, float d) {\n  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");\n}\nDEVI void st_u2(void* p, u32 a, u32 b) { asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b) : "memory"); }\n\n// The next item: a boundary item if one is available (its m-tile complete) and fewer than bcap CTAs stream boundary\n// rows (no cap once the tiles are all taken); else a GEMM tile; else wait for the boundary; -1 when all is taken.\n// Boundary items are units: an m-tile\'s completion adds IPM of them, a claim takes one (no compare-and-swap loops),\n// then a ticket says which: ticket t is item t % IPM of the (t / IPM)-th m-tile to complete.\ntemplate <int BM>\nDEVI int ub_fetch(const UParams& p) {\n  constexpr int IPM = BM / UB_R;\n  for (;;) {\n    const bool gleft = ld_relaxed(p.ctr) < p.ntiles;\n    if ((!gleft || ld_relaxed(p.ctr + 2) < p.bcap) && ld_relaxed(p.ctr + 3) > 0) {\n      if (atom_acquire_add(p.ctr + 3, -1) > 0) {\n        const int t = atomicAdd(p.ctr + 1, 1);\n        atomicAdd(p.ctr + 2, 1);\n        int ta1;\n        while ((ta1 = ld_acquire(p.rq + t / IPM)) == 0) { }\n        const int row0 = (ta1 - 1) * BM + (t % IPM) * UB_R;\n        if (row0 < p.M) return UB_BND | row0;\n        atomicAdd(p.ctr + 2, -1);   // an empty item past the last row\n        continue;\n      }\n      atomicAdd(p.ctr + 3, 1);      // lost the race for the last one: give it back\n    }\n    if (gleft) {\n      const int g = atomicAdd(p.ctr, 1);\n      if (g < p.ntiles) return __ldg(p.tiles + g);\n    }\n    if (ld_relaxed(p.ctr + 1) >= p.nta * IPM) return -1;\n    __nanosleep(256);\n  }\n}\n\n// boundary S1: f\' = bf16(f (1 + wpost)) for this thread\'s columns (packed, into fq) and the row\'s sum of f\'^2: a warp\n// sum to redf[warp], then this warp\'s arrival on the row\'s reduction barrier (the sum is read after its wait)\nDEVI void ub_s1(const unsigned char* sb, const float4 (&cP)[8], uint2 (&fq)[8], float* redf, u32 barf, int lane, int tid) {\n  float qf = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const uint2 fv = *reinterpret_cast<const uint2*>(sb + 49152 + (1024 * k + 4 * tid) * 2);\n    fq[k] = make_uint2(pack_bf16(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y), pack_bf16(bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w));\n    const float h0 = bf_lo(fq[k].x), h1 = bf_hi(fq[k].x), h2 = bf_lo(fq[k].y), h3 = bf_hi(fq[k].y);\n    qf += h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3;\n  }\n#pragma unroll\n  for (int o = 16; o; o >>= 1) qf += __shfl_xor_sync(0xffffffffu, qf, o);\n  if (lane == 0) redf[tid >> 5] = qf;\n  mbar_arrive_if(barf, lane == 0);\n}\n\ntemplate <int RM, int BN, int NS>\nDEVI void ub_body(const UParams& p) {\n  constexpr int NWG = 2, BM = 64 * RM * NWG;\n  constexpr int A_BYTES = BM * 128, GSTAGE = (BM + BN) * 128;\n  constexpr int STAGE = GSTAGE > 65536 ? GSTAGE : 65536;   // a boundary row (s, a, f\') is 64 KB\n  constexpr int A_BOX = BM > 256 ? BM / 2 : BM, B_BOX = BN > 256 ? BN / 2 : BN;\n  constexpr int IPM = BM / UB_R;\n  extern __shared__ __align__(1024) unsigned char smem[];\n  const u32 s0 = smem_addr(smem);\n  const u32 sbase = (s0 + 1023) & ~1023u;\n  unsigned char* gbase = smem + (sbase - s0);\n  // full[NS], empty[NS]; the item queue\'s qfull[NQ], qempty[NQ]; the tile-done ring\'s tfull[NT], tempty[NT]\n  const u32 bars = sbase + NS * STAGE;\n  // then the boundary\'s split-phase reductions: rbar f[2], y[2] (by row parity)\n  const u32 qbar = bars + 16 * NS, tbar = qbar + 16 * UB_NQ, rbar = tbar + 16 * UB_NT;\n  volatile int* qbuf = reinterpret_cast<volatile int*>(gbase + NS * STAGE + 16 * NS + 16 * UB_NQ + 16 * UB_NT + 32);\n  volatile int* tbuf = qbuf + UB_NQ;\n  float* red = reinterpret_cast<float*>(gbase + NS * STAGE + 16 * NS + 16 * UB_NQ + 16 * UB_NT + 32 + 4 * UB_NQ + 4 * UB_NT);   // f[2][8], y[2][8]\n  const float* wsm = reinterpret_cast<const float*>(gbase + NS * STAGE + 2048);   // 1 + wnext (32 KB)\n  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * NS + 8 * s, NWG * 4); }   // empty: every consumer warp\n    for (int s = 0; s < 4; ++s) mbar_init(rbar + 8 * s, NWG * 4);\n    for (int s = 0; s < UB_NQ; ++s) { mbar_init(qbar + 8 * s, 1); mbar_init(qbar + 8 * UB_NQ + 8 * s, 1); }\n    for (int s = 0; s < UB_NT; ++s) { mbar_init(tbar + 8 * s, 1); mbar_init(tbar + 8 * UB_NT + 8 * s, 1); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  if (tid == NWG * 128) {\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.ta) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.tb) : "memory");\n  }\n  __syncthreads();\n\n  if (wg == NWG) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");\n    if (lt == 32) {\n      // -------------------------------------------------------------- publisher: tiles done -> m-tile counts\n      // (a consumer posts each finished tile here, so no consumer waits on a global atomic\'s return)\n      int ts = 0, tph = 0;\n      for (;;) {\n        mbar_wait(tbar + 8 * ts, tph);\n        const int ta = tbuf[ts];\n        mbar_arrive_if(tbar + 8 * UB_NT + 8 * ts, true);\n        if (++ts == UB_NT) { ts = 0; tph ^= 1; }\n        if (ta < 0) break;\n        if (atom_acqrel_add(p.mdone + ta, 1) == p.ntb - 1 && p.nta > 0) {\n          const int slot = atomicAdd(p.ctr + 4, 1);\n          st_release(p.rq + slot, ta + 1);\n          red_release_add(p.ctr + 3, IPM);\n        }\n      }\n      // this CTA is done with the counters (its producer before its consumers stopped, its consumers before this\n      // thread got their stop): the last CTA zeroes them for the next call\n      if (atom_acqrel_add(p.ctr + 5, 1) == (int)gridDim.x - 1) {\n        for (int i = 0; i < 8; ++i) p.ctr[i] = 0;\n        for (int i = 0; i < p.ntiles_m; ++i) { p.mdone[i] = 0; p.rq[i] = 0; }\n      }\n      return;\n    }\n    if (lt != 0) return;\n    // ---------------------------------------------------------------- producer: the queue, TMA, bulk copies\n    int st = 0, ph = 0, qs = 0, qph = 0;\n#ifdef UB_TRACE\n    int ntr = 0;\n#endif\n    pdl_wait();\n    for (;;) {\n#ifdef UB_TRACE\n      const u64 w0 = globaltimer();\n#endif\n      const int item = ub_fetch<BM>(p);\n#ifdef UB_TRACE\n      if (ntr < UB_TRN && item != -1) p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4 + 3] = globaltimer() - w0;\n#endif\n      mbar_wait(qbar + 8 * UB_NQ + 8 * qs, qph ^ 1);\n      qbuf[qs] = item;\n      mbar_arrive_if(qbar + 8 * qs, true);\n      if (++qs == UB_NQ) { qs = 0; qph ^= 1; }\n      if (item == -1) break;\n      if (!(item & UB_BND)) {\n        const int ta = item & 0xffff, tb = item >> 16;\n        for (int kb = 0; kb < p.kb; ++kb) {\n          mbar_wait(bars + 8 * NS + 8 * st, ph ^ 1);\n          const u32 sa = sbase + st * STAGE, sb = sa + A_BYTES, full = bars + 8 * st;\n          mbar_arrive_tx(full, GSTAGE);\n#pragma unroll\n          for (int h = 0; h < BN / B_BOX; ++h) tma_2d(sb + h * B_BOX * 128, &p.tb, kb * 64, tb * BN + h * B_BOX, full);\n#pragma unroll\n          for (int h = 0; h < BM / A_BOX; ++h) tma_2d(sa + h * A_BOX * 128, &p.ta, kb * 64, ta * BM + h * A_BOX, full);\n          if (++st == NS) { st = 0; ph ^= 1; }\n        }\n      } else {\n        const int row0 = item & (UB_BND - 1), nr = min(UB_R, p.M - row0);\n        asm volatile("fence.proxy.async.global;" ::: "memory");   // the m-tile\'s f\' (seen complete by ub_fetch)\n        for (int r = 0; r < nr; ++r) {\n          mbar_wait(bars + 8 * NS + 8 * st, ph ^ 1);\n          const u32 dst = sbase + st * STAGE, full = bars + 8 * st;\n#ifdef UB_BND_NOLOAD\n          (void)dst; mbar_arrive_if(full, true);   // ablation: no row data\n#else\n          mbar_arrive_tx(full, 65536);\n          const size_t o = (size_t)(row0 + r) * 8192;\n          bulk_g2s(dst, p.s + o, 32768, full);\n          bulk_g2s(dst + 32768, p.a + o, 16384, full);\n          bulk_g2s(dst + 49152, p.f + o, 16384, full);\n#endif\n          if (++st == NS) { st = 0; ph ^= 1; }\n        }\n        atomicAdd(p.ctr + 2, -1);\n      }\n#ifdef UB_TRACE\n      ++ntr;\n#endif\n    }\n    return;\n  }\n\n  // ---------------------------------------------------------------- consumers\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");\n  const int warp = lt >> 5, lane = lt & 31, g = lane >> 2, tq = lane & 3;\n  if (p.nta > 0) {   // 1 + wnext into shared memory, for the boundary\'s x out\n#pragma unroll\n    for (int k = 0; k < 8; ++k)\n      *reinterpret_cast<float4*>(gbase + NS * STAGE + 2048 + (1024 * k + 4 * tid) * 4) = __ldg(reinterpret_cast<const float4*>(p.wn1 + 1024 * k + 4 * tid));\n    named_sync(1, 256);\n  }\n  int st = 0, ph = 0, qs = 0, qph = 0, ts = 0, tph = 0, rcnt = 0;\n#ifdef UB_TRACE\n  int ntr = 0;\n#endif\n  for (;;) {\n    mbar_wait(qbar + 8 * qs, qph);\n    const int item = qbuf[qs];\n#ifdef UB_TRACE\n    if (tid == 0 && ntr < UB_TRN && item != -1) {\n      p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4] = (u64)(unsigned)item;\n      p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4 + 1] = globaltimer();\n    }\n#endif\n    const int qcur = qs;\n    if (++qs == UB_NQ) { qs = 0; qph ^= 1; }\n    if (item == -1) {\n      if (tid == 0) {   // stop the publisher\n        mbar_wait(tbar + 8 * UB_NT + 8 * ts, tph ^ 1);\n        tbuf[ts] = -1;\n        mbar_arrive_if(tbar + 8 * ts, true);\n      }\n      break;\n    }\n    if (!(item & UB_BND)) {\n      // ---------------------------------------------------------------- GEMM tile\n      const int ta = item & 0xffff, tb = item >> 16;\n      float acc[RM][BN / 2];\n#pragma unroll\n      for (int r = 0; r < RM; ++r)\n#pragma unroll\n        for (int i = 0; i < BN / 2; ++i) acc[r][i] = 0.f;\n      int prev = 0;\n      for (int kb = 0; kb < p.kb; ++kb) {\n        mbar_wait(bars + 8 * st, ph);\n        const u32 sa = sbase + st * STAGE + wg * RM * 8192, sbb = sbase + st * STAGE + A_BYTES;\n        wg_fence();\n#pragma unroll\n        for (int k = 0; k < 4; ++k)\n#pragma unroll\n          for (int r = 0; r < RM; ++r)\n            wgmma<BN>(&acc[r][0], desc128(sa + r * 8192) + 2 * k, desc128(sbb) + 2 * k, 1);\n        wg_commit();\n        if (kb > 0) {\n          wg_wait<1>();\n          mbar_arrive_if(bars + 8 * NS + 8 * prev, lane == 0);\n        }\n        prev = st;\n        if (++st == NS) { st = 0; ph ^= 1; }\n      }\n      wg_wait<0>();\n      mbar_arrive_if(bars + 8 * NS + 8 * prev, lane == 0);\n      // f = bf16(e W^T) stored (the boundary applies 1 + wpost)\n#pragma unroll\n      for (int r = 0; r < RM; ++r) {\n#pragma unroll\n        for (int hr = 0; hr < 2; ++hr) {\n          const int row = ta * BM + (wg * RM + r) * 64 + 16 * warp + g + 8 * hr;\n          const bool ok = row < p.M;\n          unsigned short* o = p.f + (size_t)row * 8192 + tb * BN;\n#pragma unroll\n          for (int j4 = 0; j4 < BN / 32; ++j4) {\n            u32 v[4];\n#pragma unroll\n            for (int qq = 0; qq < 4; ++qq) {\n              const int col = tb * BN + 8 * (4 * j4 + qq) + 2 * tq;\n              const bool cok = col < 8192;\n              (void)cok;\n              v[qq] = pack_bf16(acc[r][4 * (4 * j4 + qq) + 2 * hr], acc[r][4 * (4 * j4 + qq) + 2 * hr + 1]);\n            }\n            {\n              const bool odd = tq & 1;\n              const u32 s0_ = odd ? v[0] : v[1], s1_ = odd ? v[2] : v[3];\n              const u32 r0 = __shfl_xor_sync(0xffffffffu, s0_, 1), r1 = __shfl_xor_sync(0xffffffffu, s1_, 1);\n              if (odd) { v[0] = r0; v[2] = r1; } else { v[1] = r0; v[3] = r1; }\n            }\n            {\n              const bool hi = tq & 2;\n              const u32 s0_ = hi ? v[0] : v[2], s1_ = hi ? v[1] : v[3];\n              const u32 r0 = __shfl_xor_sync(0xffffffffu, s0_, 2), r1 = __shfl_xor_sync(0xffffffffu, s1_, 2);\n              if (hi) { v[0] = r0; v[1] = r1; } else { v[2] = r0; v[3] = r1; }\n            }\n            const int col = 32 * j4 + 8 * tq;\n            if (ok && tb * BN + col < 8192) st_v4(o + col, v[0], v[1], v[2], v[3]);\n          }\n        }\n      }\n      // the tile is out: its stores and partial sums, then the publisher counts it for its m-tile\n      asm volatile("fence.proxy.async.global;" ::: "memory");\n      named_sync(1, 256);\n      if (tid == 0) {\n        mbar_wait(tbar + 8 * UB_NT + 8 * ts, tph ^ 1);\n        tbuf[ts] = ta;\n        mbar_arrive_if(tbar + 8 * ts, true);\n        if (++ts == UB_NT) { ts = 0; tph ^= 1; }\n        mbar_arrive_if(qbar + 8 * UB_NQ + 8 * qcur, true);\n#ifdef UB_TRACE\n        if (ntr < UB_TRN) p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4 + 2] = globaltimer();\n#endif\n      }\n    } else {\n      // ---------------------------------------------------------------- boundary rows row0 .., a row per stage\n      // This thread\'s columns: 1024 k + 4 tid (+0..3), k 0..7. Rows run as a software pipeline: S1 (f\' and its sum of\n      // squares), S2 (s, a; then the stage is released), S3 (y, its sum of squares, the stream out), S4 (x out). The\n      // two block reductions are split-phase (an mbarrier per row parity), and the next row\'s S1 runs between S3 and S4.\n      const int row0 = item & (UB_BND - 1), nr = min(UB_R, p.M - row0);\n      float4 cA[8], cB[8], cC[8], cP[8];\n#pragma unroll\n      for (int k = 0; k < 8; ++k) {\n        const int c = 1024 * k + 4 * tid;\n        cA[k] = __ldg(reinterpret_cast<const float4*>(p.A + c));\n        cB[k] = __ldg(reinterpret_cast<const float4*>(p.Bv + c));\n        cC[k] = __ldg(reinterpret_cast<const float4*>(p.C + c));\n        cP[k] = __ldg(reinterpret_cast<const float4*>(p.wp1 + c));\n      }\n      float rar = __ldg(p.ra + row0);   // this row\'s (the next row\'s is loaded in its S1)\n      uint2 fq[8];\n      float y[32];\n      mbar_wait(bars + 8 * st, ph);\n      int scur = st;\n      if (++st == NS) { st = 0; ph ^= 1; }\n      ub_s1(gbase + scur * STAGE, cP, fq, red + 8 * (rcnt & 1), rbar + 8 * (rcnt & 1), lane, tid);\n#pragma unroll 1\n      for (int rr = 0; rr < nr; ++rr) {\n        const int row = row0 + rr, b = rcnt & 1;\n        const u32 rph = (rcnt >> 1) & 1;\n        const unsigned char* sb = gbase + scur * STAGE;\n        // S2: y = A s + Bv bf16(a ra); then this warp is done with the stage\n#pragma unroll\n        for (int k = 0; k < 8; ++k) {\n          const int c = 1024 * k + 4 * tid;\n          const float4 sv = *reinterpret_cast<const float4*>(sb + c * 4);\n          const uint2 av = *reinterpret_cast<const uint2*>(sb + 32768 + c * 2);\n          const u32 a0 = pack_bf16(bf_lo(av.x) * rar, bf_hi(av.x) * rar), a1 = pack_bf16(bf_lo(av.y) * rar, bf_hi(av.y) * rar);\n          float* yy = y + 4 * k;\n          yy[0] = cA[k].x * sv.x + cB[k].x * bf_lo(a0);\n          yy[1] = cA[k].y * sv.y + cB[k].y * bf_hi(a0);\n          yy[2] = cA[k].z * sv.z + cB[k].z * bf_lo(a1);\n          yy[3] = cA[k].w * sv.w + cB[k].w * bf_hi(a1);\n        }\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // W11V pf_fix\n        __syncwarp();\n        mbar_arrive_if(bars + 8 * NS + 8 * scur, lane == 0);\n        // S3: the row\'s sum of f\'^2 -> y += C bf16(f\' rf), its sum of squares (split-phase), the stream out\n        mbar_wait(rbar + 8 * b, rph);\n        float totf = 0.f;\n#pragma unroll\n        for (int w = 0; w < 8; ++w) totf += red[8 * b + w];\n        const float rf = rsqrtf(totf * (1.f / 8192.f) + 1e-8f);\n        float q = 0.f;\n#pragma unroll\n        for (int k = 0; k < 8; ++k) {\n          const u32 f0 = pack_bf16(bf_lo(fq[k].x) * rf, bf_hi(fq[k].x) * rf), f1 = pack_bf16(bf_lo(fq[k].y) * rf, bf_hi(fq[k].y) * rf);\n          float* yy = y + 4 * k;\n          yy[0] += cC[k].x * bf_lo(f0);\n          yy[1] += cC[k].y * bf_hi(f0);\n          yy[2] += cC[k].z * bf_lo(f1);\n          yy[3] += cC[k].w * bf_hi(f1);\n          q += yy[0] * yy[0] + yy[1] * yy[1] + yy[2] * yy[2] + yy[3] * yy[3];\n#ifndef UB_BND_NOSTORE\n          st_f4(p.sout + (size_t)row * 8192 + 1024 * k + 4 * tid, yy[0], yy[1], yy[2], yy[3]);\n#endif\n        }\n#pragma unroll\n        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);\n        if (lane == 0) red[16 + 8 * b + (tid >> 5)] = q;\n        mbar_arrive_if(rbar + 16 + 8 * b, lane == 0);\n        ++rcnt;\n        // the next row\'s S1\n        float rar1 = 0.f;\n        if (rr + 1 < nr) {\n          rar1 = __ldg(p.ra + row + 1);\n          mbar_wait(bars + 8 * st, ph);\n          scur = st;\n          if (++st == NS) { st = 0; ph ^= 1; }\n          ub_s1(gbase + scur * STAGE, cP, fq, red + 8 * (rcnt & 1), rbar + 8 * (rcnt & 1), lane, tid);\n        }\n        // S4: the row\'s sum of y^2 -> x out\n        mbar_wait(rbar + 16 + 8 * b, rph);\n        float tot = 0.f;\n#pragma unroll\n        for (int w = 0; w < 8; ++w) tot += red[16 + 8 * b + w];\n        const float r2 = rsqrtf(tot * (1.f / 8192.f) + 1e-5f);\n#pragma unroll\n        for (int k = 0; k < 8; ++k) {\n          const float* yy = y + 4 * k;\n          const float4 cw = *reinterpret_cast<const float4*>(wsm + 1024 * k + 4 * tid);\n#ifndef UB_BND_NOSTORE\n          st_u2(p.xout + (size_t)row * 8192 + 1024 * k + 4 * tid, pack_bf16(yy[0] * r2 * cw.x, yy[1] * r2 * cw.y),\n                pack_bf16(yy[2] * r2 * cw.z, yy[3] * r2 * cw.w));\n#else\n          if (yy[0] * r2 * cw.x == 1234.5f) red[0] = yy[1];   // keep the math\n#endif\n        }\n        rar = rar1;\n      }\n      if (tid == 0) {\n        mbar_arrive_if(qbar + 8 * UB_NQ + 8 * qcur, true);\n#ifdef UB_TRACE\n        if (ntr < UB_TRN) p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4 + 2] = globaltimer();\n#endif\n      }\n    }\n#ifdef UB_TRACE\n    ++ntr;\n#endif\n  }\n}\n'

class UbCfg:
    threads = 384

    def __init__(self, rm=2, bn=192, ns=3):
        self.rm, self.bn, self.ns = (rm, bn, ns)
        self.bm = 128 * rm
        assert self.smem <= 232448, f'smem {self.smem}'

    @property
    def name(self):
        return f'ub2_{self.rm}_{self.bn}_{self.ns}'

    @property
    def stage(self):
        return (self.bm + self.bn) * 128

    @property
    def smem(self):
        return 1024 + self.ns * max(self.stage, 65536) + 2048 + 32768

    def inst(self):
        return f'extern "C" __global__ void __launch_bounds__(384, 1) {self.name}(const __grid_constant__ UParams p) {{ ub_body<{self.rm}, {self.bn}, {self.ns}>(p); }}\n'

def _ub_build_source(cfgs, defines=()):
    defs = ''.join((f"#define {d.replace('=', ' ')}\n" for d in defines if d))
    src = defs + _SK2_HDR + 'template <int N> DEVI void wgmma(float* d, u64 da, u64 db, int sc);\n'
    src += ''.join((_sk2_wgmma_def(n) for n in sorted({c.bn for c in cfgs})))
    src += _UB_BODY + ''.join((c.inst() for c in cfgs))
    return src

class UbModule:

    def __init__(self, cfgs, defines=()):
        from cuda.bindings import driver
        self.d = driver
        cubin = _sk2_compile(_ub_build_source(cfgs, defines))
        err, self.module = driver.cuModuleLoadData(cubin)
        assert int(err) == 0, err
        self.funcs = {}
        for c in cfgs:
            err, f = driver.cuModuleGetFunction(self.module, c.name.encode())
            assert int(err) == 0, err
            err, = driver.cuFuncSetAttribute(f, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.smem)
            assert int(err) == 0, (c.smem, err)
            self.funcs[c.name] = f
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count

    def launch(self, c, grid, params, pdl=True):
        d = self.d
        cfg = d.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (c.threads, 1, 1)
        cfg.sharedMemBytes = c.smem
        cfg.hStream = d.CUstream(torch.cuda.current_stream().cuda_stream)
        attrs = []
        if pdl:
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            at.value.programmaticStreamSerializationAllowed = 1
            attrs.append(at)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        err, = d.cuLaunchKernelEx(cfg, self.funcs[c.name], ctypes.addressof(argv), 0)
        assert int(err) == 0, err
_UB_MODS = {}

def ub_module(cfgs, defines=()):
    key = (tuple((c.name for c in cfgs)), tuple(defines))
    if key not in _UB_MODS:
        _UB_MODS[key] = UbModule(cfgs, defines)
    return _UB_MODS[key]
_UB_PBYTES = 448
_UB_BND = 1073741824
_UB_TRN = 96

def ub_group_sizes(nta, G, tail=()):
    """m-tiles per group: G each, the last sum(tail) m-tiles as the groups in tail (smaller groups finish their rows
    sooner, so less of the boundary runs after the last tile)"""
    t = list(tail)
    while t and sum(t) > nta:
        t.pop(0)
    body = nta - sum(t)
    return [min(G, body - g) for g in range(0, body, G)] + t

def ub_build_tiles(M, bm, ntb, groups):
    tiles, ta0 = ([], 0)
    for gs in groups:
        tiles += [ta | tb << 16 for tb in range(ntb) for ta in range(ta0, ta0 + gs)]
        ta0 += gs
    return tiles

class UbPlan:
    """The fused unpooler + boundary for M tokens (shape-only state, built once)."""

    def __init__(self, M, cfg=None, G=4, R=8, bnd=True, defines=(), trace=False, tail=(), bcap=32):
        self.c = cfg or UbCfg()
        self.M, self.N, self.K = (M, 8192, 4096)
        self.R = R
        self.mod = ub_module([self.c], tuple(defines) + (f'UB_R={R}',) + (('UB_TRACE',) if trace else ()))
        self.nta = (M + self.c.bm - 1) // self.c.bm
        self.ntb = (self.N + self.c.bn - 1) // self.c.bn
        dev = torch.device('cuda')
        self.groups = ub_group_sizes(self.nta, G, tail)
        tiles = ub_build_tiles(M, self.c.bm, self.ntb, self.groups)
        self.tiles = torch.tensor(tiles, dtype=torch.int32, device=dev)
        self.nb = len(range(0, M, R)) if bnd else 0
        self.bcap = bcap
        self.grid = min(self.mod.sms, len(tiles))
        self.f = torch.empty((M, self.N), dtype=torch.bfloat16, device=dev)
        self.zero = torch.zeros(8 + 2 * self.nta, dtype=torch.int32, device=dev)
        self._vec1 = {}
        self.trace = torch.zeros(self.grid * _UB_TRN * 4 if trace else 1, dtype=torch.int64, device=dev)
        self._bufs = {}

    def params(self, e, w, s, a, ra, vecs, sout, xout):
        c = self.c
        A, Bv, C, wpost, wnext = vecs
        key = (wpost.data_ptr(), wnext.data_ptr())
        if key not in self._vec1:
            self._vec1[key] = ((1 + wpost.float()).contiguous(), (1 + wnext.float()).contiguous())
        wp1, wn1 = self._vec1[key]
        raw = bytearray(_UB_PBYTES)
        raw[0:128] = _sk2_tmap(e, c.bm // 2 if c.bm > 256 else c.bm)
        raw[128:256] = _sk2_tmap(w, c.bn // 2 if c.bn > 256 else c.bn)
        z = self.zero.data_ptr()
        mdone, rq, ssq = (z + 32, z + 32 + 4 * self.nta, 0)
        ptrs = [self.tiles.data_ptr(), rq, z, self.f.data_ptr(), ssq, mdone, s.data_ptr(), a.data_ptr(), ra.data_ptr(), A.data_ptr(), Bv.data_ptr(), C.data_ptr(), wp1.data_ptr(), wn1.data_ptr(), sout.data_ptr(), xout.data_ptr()]
        struct.pack_into('<' + 'Q' * len(ptrs) + 'iiiiiiiiQ', raw, 256, *ptrs, self.M, self.ntb, self.K // 64, self.tiles.numel(), self.nta if self.nb else 0, self.bcap, self.nta, 0, self.trace.data_ptr())
        return ctypes.create_string_buffer(bytes(raw), _UB_PBYTES)

    def run(self, e, w, s, a, ra, vecs, sout, xout, pdl=True):
        key = (e.data_ptr(), w.data_ptr(), s.data_ptr(), a.data_ptr(), ra.data_ptr(), sout.data_ptr(), xout.data_ptr())
        buf = self._bufs.get(key)
        if buf is None:
            buf = self._bufs[key] = self.params(e, w, s, a, ra, vecs, sout, xout)
        self.mod.launch(self.c, self.grid, buf, pdl=pdl)
        return (xout, sout)
_D6_BODY = '\nstruct __align__(64) UParams {\n  TMap ta, tb;              // e [M][4096], W [8192][4096] (BF16, K-major, 128B swizzle)\n  const int* tiles;         // [ntiles] GEMM tiles ta | tb << 16, in groups of m-tiles (n-tiles outer)\n  int* rq;                  // [nta] m-tiles in completion order, + 1\n  int* ctr;                 // [0] tiles taken, [1] boundary tickets taken, [2] boundary items streaming, [3] boundary\n                            // items available, [4] m-tiles completed, [5] CTAs done (the last one zeroes ctr, mdone, rq)\n  unsigned short* f;        // [M][8192] the GEMM\'s output g (BF16)\n  float* ssq;               // unused\n  int* mdone;               // [nta] tiles done per m-tile\n  // the boundary, by kind BK:  t = bf16(g wp1) (BK 1: t = g),  rt = rsqrt(mean(t^2) + 1e-8)\n  //   y = A s [+ Bv bf16(a ra), BK 2] + C bf16(t rt);  sout = y;  xout = bf16(y rsqrt(mean(y^2) + 1e-5) wn1)\n  // BK 1 (o_proj, post-attention): s = s0, A = al1, C = be1, wn1 = 1 + wpre: sout = s1, xout = h\n  // BK 2 (unpooler, recompute):   s = s0, A = al2 al1, Bv = al2 be1, C = be2, wp1 = 1 + wpost, wn1 = 1 + wnext\n  // BK 3 (unpooler, from s1):     s = s1, A = al2, C = be2, wp1 = 1 + wpost, wn1 = 1 + wnext\n  // BK 4 (o_proj, as BK 1 without s1): xout = h, and ra (written: rt of each row) for a BK 2 unpooler\n  const float* s; const unsigned short* a; const float* ra;\n  const float* A; const float* Bv; const float* C;\n  const float* wp1; const float* wn1;\n  float* sout; unsigned short* xout;\n  int M, ntb, kb, ntiles, nta, bcap, ntiles_m;   // ntiles_m: m-tiles (nta is 0 for a GEMM-only plan)\n  unsigned long long* trace;   // UB_TRACE: [grid][UB_TRN][4]\n};\n#define UB_TRN 96\n\n#define UB_BND 0x40000000\n#ifndef UB_R\n#define UB_R 8\n#endif\n#define UB_NQ 4\n#define UB_NT 8\n\nDEVI float bf_lo(u32 x) { return __int_as_float(x << 16); }\nDEVI float bf_hi(u32 x) { return __int_as_float(x & 0xFFFF0000u); }\nDEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\nDEVI void red_add_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }\nDEVI void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }\nDEVI int atom_acqrel_add(int* p, int v) { int r; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory"); return r; }\nDEVI int atom_acquire_add(int* p, int v) { int r; asm volatile("atom.acquire.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory"); return r; }\nDEVI void st_release(int* p, int v) { asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }\nDEVI int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }\nDEVI int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }\nDEVI float ld_cg_f32(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }\nDEVI void st_f4(float* p, float a, float b, float c, float d) {\n  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");\n}\n// the 8 warps\' partial sums at red8 (16-byte aligned): two vector loads and a tree\nDEVI float sum8(const float* red8) {\n  const float4 u = *reinterpret_cast<const float4*>(red8), v = *reinterpret_cast<const float4*>(red8 + 4);\n  return ((u.x + u.y) + (u.z + u.w)) + ((v.x + v.y) + (v.z + v.w));\n}\nDEVI void st_u2(void* p, u32 a, u32 b) { asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b) : "memory"); }\n\n// The next item: a boundary item if one is available (its m-tile complete) and fewer than bcap CTAs stream boundary\n// rows (no cap once the tiles are all taken); else a GEMM tile; else wait for the boundary; -1 when all is taken.\n// Boundary items are units: an m-tile\'s completion adds IPM of them, a claim takes one (no compare-and-swap loops),\n// then a ticket says which: ticket t is item t % IPM of the (t / IPM)-th m-tile to complete.\ntemplate <int BM>\nDEVI int ub_fetch(const UParams& p) {\n  constexpr int IPM = BM / UB_R;\n  for (;;) {\n    const bool gleft = ld_relaxed(p.ctr) < p.ntiles;\n    if ((!gleft || ld_relaxed(p.ctr + 2) < p.bcap) && ld_relaxed(p.ctr + 3) > 0) {\n      if (atom_acquire_add(p.ctr + 3, -1) > 0) {\n        const int t = atomicAdd(p.ctr + 1, 1);\n        atomicAdd(p.ctr + 2, 1);\n        int ta1;\n        while ((ta1 = ld_acquire(p.rq + t / IPM)) == 0) { }\n        const int row0 = (ta1 - 1) * BM + (t % IPM) * UB_R;\n        if (row0 < p.M) return UB_BND | row0;\n        atomicAdd(p.ctr + 2, -1);   // an empty item past the last row\n        continue;\n      }\n      atomicAdd(p.ctr + 3, 1);      // lost the race for the last one: give it back\n    }\n    if (gleft) {\n      const int g = atomicAdd(p.ctr, 1);\n      if (g < p.ntiles) return __ldg(p.tiles + g);\n    }\n    if (ld_relaxed(p.ctr + 1) >= p.nta * IPM) return -1;\n    __nanosleep(256);\n  }\n}\n\n// boundary S1: f\' = bf16(f (1 + wpost)) for this thread\'s columns (packed, into fq) and the row\'s sum of f\'^2: a warp\n// sum to redf[warp], then this warp\'s arrival on the row\'s reduction barrier (the sum is read after its wait)\ntemplate <int BK>\nDEVI void ub_s1(const unsigned char* sb, const float4 (&cP)[8], uint2 (&fq)[8], float* redf, u32 barf, int lane, int tid) {\n  constexpr int GOFF = BK == 2 ? 49152 : 32768;   // the GEMM output\'s place in the stage\n  float qa[4] = {0.f, 0.f, 0.f, 0.f};   // four independent chains\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const uint2 fv = *reinterpret_cast<const uint2*>(sb + GOFF + (1024 * k + 4 * tid) * 2);\n    if (BK == 1 || BK == 4) fq[k] = fv;\n    else fq[k] = make_uint2(pack_bf16(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y), pack_bf16(bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w));\n    const float h0 = bf_lo(fq[k].x), h1 = bf_hi(fq[k].x), h2 = bf_lo(fq[k].y), h3 = bf_hi(fq[k].y);\n    qa[0] = fmaf(h0, h0, qa[0]); qa[1] = fmaf(h1, h1, qa[1]); qa[2] = fmaf(h2, h2, qa[2]); qa[3] = fmaf(h3, h3, qa[3]);\n  }\n  float qf = (qa[0] + qa[1]) + (qa[2] + qa[3]);\n#pragma unroll\n  for (int o = 16; o; o >>= 1) qf += __shfl_xor_sync(0xffffffffu, qf, o);\n  if (lane == 0) redf[tid >> 5] = qf;\n  mbar_arrive_if(barf, lane == 0);\n}\n\ntemplate <int RM, int BN, int NS, int BK>\nDEVI void ub_body(const UParams& p) {\n  constexpr int NWG = 2, BM = 64 * RM * NWG;\n  constexpr int A_BYTES = BM * 128, GSTAGE = (BM + BN) * 128;\n  constexpr int SBYTES = BK == 2 ? 65536 : 49152;          // a boundary row: s (32 KB), [a (16 KB)], g (16 KB)\n  constexpr int STAGE = GSTAGE > SBYTES ? GSTAGE : SBYTES;\n  constexpr int A_BOX = BM > 256 ? BM / 2 : BM, B_BOX = BN > 256 ? BN / 2 : BN;\n  constexpr int IPM = BM / UB_R;\n  extern __shared__ __align__(1024) unsigned char smem[];\n  const u32 s0 = smem_addr(smem);\n  const u32 sbase = (s0 + 1023) & ~1023u;\n  unsigned char* gbase = smem + (sbase - s0);\n  // full[NS], empty[NS]; the item queue\'s qfull[NQ], qempty[NQ]; the tile-done ring\'s tfull[NT], tempty[NT]\n  const u32 bars = sbase + NS * STAGE;\n  // then the boundary\'s split-phase reductions: rbar f[2], y[2] (by row parity)\n  const u32 qbar = bars + 16 * NS, tbar = qbar + 16 * UB_NQ, rbar = tbar + 16 * UB_NT;\n  volatile int* qbuf = reinterpret_cast<volatile int*>(gbase + NS * STAGE + 16 * NS + 16 * UB_NQ + 16 * UB_NT + 32);\n  volatile int* tbuf = qbuf + UB_NQ;\n  float* red = reinterpret_cast<float*>(gbase + NS * STAGE + 16 * NS + 16 * UB_NQ + 16 * UB_NT + 32 + 4 * UB_NQ + 4 * UB_NT);   // f[2][8], y[2][8]\n  const float* wsm = reinterpret_cast<const float*>(gbase + NS * STAGE + 2048);   // 1 + wnext (32 KB)\n  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * NS + 8 * s, NWG * 4); }   // empty: every consumer warp\n    for (int s = 0; s < 4; ++s) mbar_init(rbar + 8 * s, NWG * 4);\n    for (int s = 0; s < UB_NQ; ++s) { mbar_init(qbar + 8 * s, 1); mbar_init(qbar + 8 * UB_NQ + 8 * s, 1); }\n    for (int s = 0; s < UB_NT; ++s) { mbar_init(tbar + 8 * s, 1); mbar_init(tbar + 8 * UB_NT + 8 * s, 1); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  if (tid == NWG * 128) {\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.ta) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.tb) : "memory");\n  }\n  __syncthreads();\n\n  if (wg == NWG) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");\n    if (lt == 32) {\n      // -------------------------------------------------------------- publisher: tiles done -> m-tile counts\n      // (a consumer posts each finished tile here, so no consumer waits on a global atomic\'s return)\n      int ts = 0, tph = 0;\n      for (;;) {\n        mbar_wait(tbar + 8 * ts, tph);\n        const int ta = tbuf[ts];\n        mbar_arrive_if(tbar + 8 * UB_NT + 8 * ts, true);\n        if (++ts == UB_NT) { ts = 0; tph ^= 1; }\n        if (ta < 0) break;\n        if (atom_acqrel_add(p.mdone + ta, 1) == p.ntb - 1 && p.nta > 0) {\n          const int slot = atomicAdd(p.ctr + 4, 1);\n          st_release(p.rq + slot, ta + 1);\n          red_release_add(p.ctr + 3, IPM);\n        }\n      }\n      // this CTA is done with the counters (its producer before its consumers stopped, its consumers before this\n      // thread got their stop): the last CTA zeroes them for the next call\n      if (atom_acqrel_add(p.ctr + 5, 1) == (int)gridDim.x - 1) {\n        for (int i = 0; i < 8; ++i) p.ctr[i] = 0;\n        for (int i = 0; i < p.ntiles_m; ++i) { p.mdone[i] = 0; p.rq[i] = 0; }\n      }\n      return;\n    }\n    if (lt != 0) return;\n    // ---------------------------------------------------------------- producer: the queue, TMA, bulk copies\n    int st = 0, ph = 0, qs = 0, qph = 0;\n#ifdef UB_TRACE\n    int ntr = 0;\n#endif\n    pdl_wait();\n    for (;;) {\n#ifdef UB_TRACE\n      const u64 w0 = globaltimer();\n#endif\n      const int item = ub_fetch<BM>(p);\n#ifdef UB_TRACE\n      if (ntr < UB_TRN && item != -1) p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4 + 3] = globaltimer() - w0;\n#endif\n      mbar_wait(qbar + 8 * UB_NQ + 8 * qs, qph ^ 1);\n      qbuf[qs] = item;\n      mbar_arrive_if(qbar + 8 * qs, true);\n      if (++qs == UB_NQ) { qs = 0; qph ^= 1; }\n      if (item == -1) break;\n      if (!(item & UB_BND)) {\n        const int ta = item & 0xffff, tb = item >> 16;\n#ifdef UB_BND_ONLY\n        for (int kb = 0; kb < 0; ++kb) {   // profiling the boundary: no tile work\n#else\n        for (int kb = 0; kb < p.kb; ++kb) {\n#endif\n          mbar_wait(bars + 8 * NS + 8 * st, ph ^ 1);\n          const u32 sa = sbase + st * STAGE, sb = sa + A_BYTES, full = bars + 8 * st;\n          mbar_arrive_tx(full, GSTAGE);\n#pragma unroll\n          for (int h = 0; h < BN / B_BOX; ++h) tma_2d(sb + h * B_BOX * 128, &p.tb, kb * 64, tb * BN + h * B_BOX, full);\n#pragma unroll\n          for (int h = 0; h < BM / A_BOX; ++h) tma_2d(sa + h * A_BOX * 128, &p.ta, kb * 64, ta * BM + h * A_BOX, full);\n          if (++st == NS) { st = 0; ph ^= 1; }\n        }\n      } else {\n        const int row0 = item & (UB_BND - 1), nr = min(UB_R, p.M - row0);\n        asm volatile("fence.proxy.async.global;" ::: "memory");   // the m-tile\'s f\' (seen complete by ub_fetch)\n        for (int r = 0; r < nr; ++r) {\n          mbar_wait(bars + 8 * NS + 8 * st, ph ^ 1);\n          const u32 dst = sbase + st * STAGE, full = bars + 8 * st;\n#ifdef UB_BND_NOLOAD\n          (void)dst; mbar_arrive_if(full, true);   // ablation: no row data\n#else\n          mbar_arrive_tx(full, SBYTES);\n          const size_t o = (size_t)(row0 + r) * 8192;\n          bulk_g2s(dst, p.s + o, 32768, full);\n          if (BK == 2) bulk_g2s(dst + 32768, p.a + o, 16384, full);\n          bulk_g2s(dst + SBYTES - 16384, p.f + o, 16384, full);\n#endif\n          if (++st == NS) { st = 0; ph ^= 1; }\n        }\n        atomicAdd(p.ctr + 2, -1);\n      }\n#ifdef UB_TRACE\n      ++ntr;\n#endif\n    }\n    return;\n  }\n\n  // ---------------------------------------------------------------- consumers\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");\n  const int warp = lt >> 5, lane = lt & 31, g = lane >> 2, tq = lane & 3;\n  if (BK == 2 && p.nta > 0) {   // 1 + wnext into shared memory, for the boundary\'s x out\n#pragma unroll\n    for (int k = 0; k < 8; ++k)\n      *reinterpret_cast<float4*>(gbase + NS * STAGE + 2048 + (1024 * k + 4 * tid) * 4) = __ldg(reinterpret_cast<const float4*>(p.wn1 + 1024 * k + 4 * tid));\n    named_sync(1, 256);\n  }\n  int st = 0, ph = 0, qs = 0, qph = 0, ts = 0, tph = 0, rcnt = 0;\n#ifdef UB_TRACE\n  int ntr = 0;\n#endif\n  for (;;) {\n    mbar_wait(qbar + 8 * qs, qph);\n    const int item = qbuf[qs];\n#ifdef UB_TRACE\n    if (tid == 0 && ntr < UB_TRN && item != -1) {\n      p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4] = (u64)(unsigned)item;\n      p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4 + 1] = globaltimer();\n    }\n#endif\n    const int qcur = qs;\n    if (++qs == UB_NQ) { qs = 0; qph ^= 1; }\n    if (item == -1) {\n      if (tid == 0) {   // stop the publisher\n        mbar_wait(tbar + 8 * UB_NT + 8 * ts, tph ^ 1);\n        tbuf[ts] = -1;\n        mbar_arrive_if(tbar + 8 * ts, true);\n      }\n      break;\n    }\n    if (!(item & UB_BND)) {\n      // ---------------------------------------------------------------- GEMM tile\n      const int ta = item & 0xffff, tb = item >> 16;\n      float acc[RM][BN / 2];\n#pragma unroll\n      for (int r = 0; r < RM; ++r)\n#pragma unroll\n        for (int i = 0; i < BN / 2; ++i) acc[r][i] = 0.f;\n      int prev = 0;\n#ifdef UB_BND_ONLY\n      if (false)\n#endif\n      for (int kb = 0; kb < p.kb; ++kb) {\n        mbar_wait(bars + 8 * st, ph);\n        const u32 sa = sbase + st * STAGE + wg * RM * 8192, sbb = sbase + st * STAGE + A_BYTES;\n        wg_fence();\n#pragma unroll\n        for (int k = 0; k < 4; ++k)\n#pragma unroll\n          for (int r = 0; r < RM; ++r)\n            wgmma<BN>(&acc[r][0], desc128(sa + r * 8192) + 2 * k, desc128(sbb) + 2 * k, 1);\n        wg_commit();\n        if (kb > 0) {\n          wg_wait<1>();\n          mbar_arrive_if(bars + 8 * NS + 8 * prev, lane == 0);\n        }\n        prev = st;\n        if (++st == NS) { st = 0; ph ^= 1; }\n      }\n#ifndef UB_BND_ONLY\n      wg_wait<0>();\n      mbar_arrive_if(bars + 8 * NS + 8 * prev, lane == 0);\n#else\n      (void)prev;\n#ifdef UB_FAKE_TILE_NS\n      if (lane == 0) {   // a tile\'s duration without its work (the boundary\'s concurrency stays realistic)\n        const u64 t0 = globaltimer();\n        while (globaltimer() - t0 < UB_FAKE_TILE_NS) __nanosleep(2000);\n      }\n      __syncwarp();\n#endif\n      if (false)\n#endif\n      // f = bf16(e W^T) stored (the boundary applies 1 + wpost)\n#pragma unroll\n      for (int r = 0; r < RM; ++r) {\n#pragma unroll\n        for (int hr = 0; hr < 2; ++hr) {\n          const int row = ta * BM + (wg * RM + r) * 64 + 16 * warp + g + 8 * hr;\n          const bool ok = row < p.M;\n          unsigned short* o = p.f + (size_t)row * 8192 + tb * BN;\n#pragma unroll\n          for (int j4 = 0; j4 < BN / 32; ++j4) {\n            u32 v[4];\n#pragma unroll\n            for (int qq = 0; qq < 4; ++qq) {\n              const int col = tb * BN + 8 * (4 * j4 + qq) + 2 * tq;\n              const bool cok = col < 8192;\n              (void)cok;\n              v[qq] = pack_bf16(acc[r][4 * (4 * j4 + qq) + 2 * hr], acc[r][4 * (4 * j4 + qq) + 2 * hr + 1]);\n            }\n            {\n              const bool odd = tq & 1;\n              const u32 s0_ = odd ? v[0] : v[1], s1_ = odd ? v[2] : v[3];\n              const u32 r0 = __shfl_xor_sync(0xffffffffu, s0_, 1), r1 = __shfl_xor_sync(0xffffffffu, s1_, 1);\n              if (odd) { v[0] = r0; v[2] = r1; } else { v[1] = r0; v[3] = r1; }\n            }\n            {\n              const bool hi = tq & 2;\n              const u32 s0_ = hi ? v[0] : v[2], s1_ = hi ? v[1] : v[3];\n              const u32 r0 = __shfl_xor_sync(0xffffffffu, s0_, 2), r1 = __shfl_xor_sync(0xffffffffu, s1_, 2);\n              if (hi) { v[0] = r0; v[1] = r1; } else { v[2] = r0; v[3] = r1; }\n            }\n            const int col = 32 * j4 + 8 * tq;\n            if (ok && tb * BN + col < 8192) st_v4(o + col, v[0], v[1], v[2], v[3]);\n          }\n        }\n      }\n      // the tile is out: its stores and partial sums, then the publisher counts it for its m-tile\n      asm volatile("fence.proxy.async.global;" ::: "memory");\n      named_sync(1, 256);\n      if (tid == 0) {\n        mbar_wait(tbar + 8 * UB_NT + 8 * ts, tph ^ 1);\n        tbuf[ts] = ta;\n        mbar_arrive_if(tbar + 8 * ts, true);\n        if (++ts == UB_NT) { ts = 0; tph ^= 1; }\n        mbar_arrive_if(qbar + 8 * UB_NQ + 8 * qcur, true);\n#ifdef UB_TRACE\n        if (ntr < UB_TRN) p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4 + 2] = globaltimer();\n#endif\n      }\n    } else {\n      // ---------------------------------------------------------------- boundary rows row0 .., a row per stage\n      // This thread\'s columns: 1024 k + 4 tid (+0..3), k 0..7. Rows run as a software pipeline: S1 (f\' and its sum of\n      // squares), S2 (s, a; then the stage is released), S3 (y, its sum of squares, the stream out), S4 (x out). The\n      // two block reductions are split-phase (an mbarrier per row parity), and the next row\'s S1 runs between S3 and S4.\n      const int row0 = item & (UB_BND - 1), nr = min(UB_R, p.M - row0);\n      float4 cA[8], cB[8], cC[8], cP[8];   // cB: Bv (BK 2) or 1 + wn (x out, BK 1 / 3); cP: 1 + wpost (BK 2 / 3)\n#pragma unroll\n      for (int k = 0; k < 8; ++k) {\n        const int c = 1024 * k + 4 * tid;\n        cA[k] = __ldg(reinterpret_cast<const float4*>(p.A + c));\n        cB[k] = __ldg(reinterpret_cast<const float4*>((BK == 2 ? p.Bv : p.wn1) + c));\n        cC[k] = __ldg(reinterpret_cast<const float4*>(p.C + c));\n        if (BK == 2 || BK == 3) cP[k] = __ldg(reinterpret_cast<const float4*>(p.wp1 + c));\n      }\n      float rar = BK == 2 ? __ldg(p.ra + row0) : 0.f;   // this row\'s (the next row\'s is loaded in its S1)\n      uint2 fq[8];\n      float y[32];\n      mbar_wait(bars + 8 * st, ph);\n      int scur = st;\n      if (++st == NS) { st = 0; ph ^= 1; }\n      ub_s1<BK>(gbase + scur * STAGE, cP, fq, red + 8 * (rcnt & 1), rbar + 8 * (rcnt & 1), lane, tid);\n#pragma unroll 1\n      for (int rr = 0; rr < nr; ++rr) {\n        const int row = row0 + rr, b = rcnt & 1;\n        const u32 rph = (rcnt >> 1) & 1;\n        const unsigned char* sb = gbase + scur * STAGE;\n        // S2: y = A s + Bv bf16(a ra); then this warp is done with the stage\n#pragma unroll\n        for (int k = 0; k < 8; ++k) {\n          const int c = 1024 * k + 4 * tid;\n          const float4 sv = *reinterpret_cast<const float4*>(sb + c * 4);\n          float* yy = y + 4 * k;\n          if (BK == 2) {\n            const uint2 av = *reinterpret_cast<const uint2*>(sb + 32768 + c * 2);\n            const u32 a0 = pack_bf16(bf_lo(av.x) * rar, bf_hi(av.x) * rar), a1 = pack_bf16(bf_lo(av.y) * rar, bf_hi(av.y) * rar);\n            yy[0] = cA[k].x * sv.x + cB[k].x * bf_lo(a0);\n            yy[1] = cA[k].y * sv.y + cB[k].y * bf_hi(a0);\n            yy[2] = cA[k].z * sv.z + cB[k].z * bf_lo(a1);\n            yy[3] = cA[k].w * sv.w + cB[k].w * bf_hi(a1);\n          } else {\n            yy[0] = cA[k].x * sv.x; yy[1] = cA[k].y * sv.y; yy[2] = cA[k].z * sv.z; yy[3] = cA[k].w * sv.w;\n          }\n        }\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // W11V pf_fix\n        __syncwarp();\n        mbar_arrive_if(bars + 8 * NS + 8 * scur, lane == 0);\n        // S3: the row\'s sum of f\'^2 -> y += C bf16(f\' rf), its sum of squares (split-phase), the stream out\n        mbar_wait(rbar + 8 * b, rph);\n        const float rf = rsqrtf(sum8(red + 8 * b) * (1.f / 8192.f) + 1e-8f);\n        if (BK == 4 && tid == 0) const_cast<float*>(p.ra)[row] = rf;   // the attention norm scale, for the unpooler\n        float qa[4] = {0.f, 0.f, 0.f, 0.f};   // four independent chains\n#pragma unroll\n        for (int k = 0; k < 8; ++k) {\n          const u32 f0 = pack_bf16(bf_lo(fq[k].x) * rf, bf_hi(fq[k].x) * rf), f1 = pack_bf16(bf_lo(fq[k].y) * rf, bf_hi(fq[k].y) * rf);\n          float* yy = y + 4 * k;\n          yy[0] += cC[k].x * bf_lo(f0);\n          yy[1] += cC[k].y * bf_hi(f0);\n          yy[2] += cC[k].z * bf_lo(f1);\n          yy[3] += cC[k].w * bf_hi(f1);\n          qa[0] = fmaf(yy[0], yy[0], qa[0]); qa[1] = fmaf(yy[1], yy[1], qa[1]);\n          qa[2] = fmaf(yy[2], yy[2], qa[2]); qa[3] = fmaf(yy[3], yy[3], qa[3]);\n#ifndef UB_BND_NOSTORE\n          if (BK != 4) st_f4(p.sout + (size_t)row * 8192 + 1024 * k + 4 * tid, yy[0], yy[1], yy[2], yy[3]);\n#endif\n        }\n        float q = (qa[0] + qa[1]) + (qa[2] + qa[3]);\n#pragma unroll\n        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);\n        if (lane == 0) red[16 + 8 * b + (tid >> 5)] = q;\n        mbar_arrive_if(rbar + 16 + 8 * b, lane == 0);\n        ++rcnt;\n        // the next row\'s S1\n        float rar1 = 0.f;\n        if (rr + 1 < nr) {\n          if (BK == 2) rar1 = __ldg(p.ra + row + 1);\n          mbar_wait(bars + 8 * st, ph);\n          scur = st;\n          if (++st == NS) { st = 0; ph ^= 1; }\n          ub_s1<BK>(gbase + scur * STAGE, cP, fq, red + 8 * (rcnt & 1), rbar + 8 * (rcnt & 1), lane, tid);\n        }\n        // S4: the row\'s sum of y^2 -> x out\n        mbar_wait(rbar + 16 + 8 * b, rph);\n        const float r2 = rsqrtf(sum8(red + 16 + 8 * b) * (1.f / 8192.f) + 1e-5f);\n#pragma unroll\n        for (int k = 0; k < 8; ++k) {\n          const float* yy = y + 4 * k;\n          const float4 cw = BK == 2 ? *reinterpret_cast<const float4*>(wsm + 1024 * k + 4 * tid) : cB[k];\n#ifndef UB_BND_NOSTORE\n          st_u2(p.xout + (size_t)row * 8192 + 1024 * k + 4 * tid, pack_bf16(yy[0] * r2 * cw.x, yy[1] * r2 * cw.y),\n                pack_bf16(yy[2] * r2 * cw.z, yy[3] * r2 * cw.w));\n#else\n          if (yy[0] * r2 * cw.x == 1234.5f) red[0] = yy[1];   // keep the math\n#endif\n        }\n        rar = rar1;\n      }\n      if (tid == 0) {\n        mbar_arrive_if(qbar + 8 * UB_NQ + 8 * qcur, true);\n#ifdef UB_TRACE\n        if (ntr < UB_TRN) p.trace[((size_t)blockIdx.x * UB_TRN + ntr) * 4 + 2] = globaltimer();\n#endif\n      }\n    }\n#ifdef UB_TRACE\n    ++ntr;\n#endif\n  }\n}\n'

class D6Cfg:
    threads = 384

    def __init__(self, rm=2, bn=192, ns=3, bk=2):
        self.rm, self.bn, self.ns, self.bk = (rm, bn, ns, bk)
        self.bm = 128 * rm
        assert self.smem <= 232448, f'smem {self.smem}'

    @property
    def name(self):
        return f'ub2_{self.rm}_{self.bn}_{self.ns}_{self.bk}'

    @property
    def stage(self):
        return (self.bm + self.bn) * 128

    @property
    def smem(self):
        return 1024 + self.ns * max(self.stage, 65536 if self.bk == 2 else 49152) + 2048 + (32768 if self.bk == 2 else 0)

    def inst(self):
        return f'extern "C" __global__ void __launch_bounds__(384, 1) {self.name}(const __grid_constant__ UParams p) {{ ub_body<{self.rm}, {self.bn}, {self.ns}, {self.bk}>(p); }}\n'

def _d6_build_source(cfgs, defines=()):
    defs = ''.join((f"#define {d.replace('=', ' ')}\n" for d in defines if d))
    src = defs + _SK2_HDR + 'template <int N> DEVI void wgmma(float* d, u64 da, u64 db, int sc);\n'
    src += ''.join((_sk2_wgmma_def(n) for n in sorted({c.bn for c in cfgs})))
    src += _D6_BODY + ''.join((c.inst() for c in cfgs))
    return src

class D6Module:

    def __init__(self, cfgs, defines=()):
        from cuda.bindings import driver
        self.d = driver
        cubin = _sk2_compile(_d6_build_source(cfgs, defines))
        err, self.module = driver.cuModuleLoadData(cubin)
        assert int(err) == 0, err
        self.funcs = {}
        for c in cfgs:
            err, f = driver.cuModuleGetFunction(self.module, c.name.encode())
            assert int(err) == 0, err
            err, = driver.cuFuncSetAttribute(f, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.smem)
            assert int(err) == 0, (c.smem, err)
            self.funcs[c.name] = f
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count

    def launch(self, c, grid, params, pdl=True):
        d = self.d
        cfg = d.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (c.threads, 1, 1)
        cfg.sharedMemBytes = c.smem
        cfg.hStream = d.CUstream(torch.cuda.current_stream().cuda_stream)
        attrs = []
        if pdl:
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            at.value.programmaticStreamSerializationAllowed = 1
            attrs.append(at)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        err, = d.cuLaunchKernelEx(cfg, self.funcs[c.name], ctypes.addressof(argv), 0)
        assert int(err) == 0, err
_D6_MODS = {}

def d6_module(cfgs, defines=()):
    key = (tuple((c.name for c in cfgs)), tuple(defines))
    if key not in _D6_MODS:
        _D6_MODS[key] = D6Module(cfgs, defines)
    return _D6_MODS[key]
_D6_PBYTES = 448
_D6_BND = 1073741824
_D6_TRN = 96

def d6_group_sizes(nta, G, tail=()):
    """m-tiles per group: G each, the last sum(tail) m-tiles as the groups in tail (smaller groups finish their rows
    sooner, so less of the boundary runs after the last tile)"""
    t = list(tail)
    while t and sum(t) > nta:
        t.pop(0)
    body = nta - sum(t)
    return [min(G, body - g) for g in range(0, body, G)] + t

def d6_build_tiles(M, bm, ntb, groups):
    tiles, ta0 = ([], 0)
    for gs in groups:
        tiles += [ta | tb << 16 for tb in range(ntb) for ta in range(ta0, ta0 + gs)]
        ta0 += gs
    return tiles

class D6Plan:
    """The fused GEMM + boundary of kind bk for M tokens (shape-only state, built once):
    bk 1 the o_proj GEMM (K 1024) + post-attention boundary, bk 2 / 3 the unpooler (K 4096) + post-FFN boundary
    (recomputing the post-attention stream / from it). run(e, w, s, a, ra, vecs, sout, xout) with vecs =
    (A, Bv, C, wp, wn): FP32 coefficient vectors and the BF16 norm weights (unused ones None; see UParams)."""

    def __init__(self, M, cfg=None, G=4, R=8, bnd=True, defines=(), trace=False, tail=(), bcap=32, K=None, bk=2, ns=None):
        self.c = cfg or D6Cfg(ns=ns or (3 if bk == 2 else 4), bk=bk)
        self.bk = self.c.bk
        self.M, self.N, self.K = (M, 8192, K or (1024 if self.bk in (1, 4) else 4096))
        self.R = R
        self.mod = d6_module([self.c], tuple(defines) + (f'UB_R={R}',) + (('UB_TRACE',) if trace else ()))
        self.nta = (M + self.c.bm - 1) // self.c.bm
        self.ntb = (self.N + self.c.bn - 1) // self.c.bn
        dev = torch.device('cuda')
        self.groups = d6_group_sizes(self.nta, G, tail)
        tiles = d6_build_tiles(M, self.c.bm, self.ntb, self.groups)
        self.tiles = torch.tensor(tiles, dtype=torch.int32, device=dev)
        self.nb = len(range(0, M, R)) if bnd else 0
        self.bcap = bcap
        self.grid = min(self.mod.sms, len(tiles))
        self.f = torch.empty((M, self.N), dtype=torch.bfloat16, device=dev)
        self.zero = torch.zeros(8 + 2 * self.nta, dtype=torch.int32, device=dev)
        self._vec1 = {}
        self.trace = torch.zeros(self.grid * _D6_TRN * 4 if trace else 1, dtype=torch.int64, device=dev)
        self._bufs = {}

    def _one_plus(self, w):
        if w is None:
            return 0
        if w.data_ptr() not in self._vec1:
            self._vec1[w.data_ptr()] = (1 + w.float()).contiguous()
        return self._vec1[w.data_ptr()].data_ptr()

    def params(self, e, w, s, a, ra, vecs, sout, xout):
        c = self.c
        A, Bv, C, wp, wn = vecs
        ptr = lambda t: t.data_ptr() if t is not None else 0
        raw = bytearray(_D6_PBYTES)
        raw[0:128] = _sk2_tmap(e, c.bm // 2 if c.bm > 256 else c.bm)
        raw[128:256] = _sk2_tmap(w, c.bn // 2 if c.bn > 256 else c.bn)
        z = self.zero.data_ptr()
        mdone, rq, ssq = (z + 32, z + 32 + 4 * self.nta, 0)
        ptrs = [self.tiles.data_ptr(), rq, z, self.f.data_ptr(), ssq, mdone, s.data_ptr(), ptr(a), ptr(ra), A.data_ptr(), ptr(Bv), C.data_ptr(), self._one_plus(wp), self._one_plus(wn), sout.data_ptr(), xout.data_ptr()]
        struct.pack_into('<' + 'Q' * len(ptrs) + 'iiiiiiiiQ', raw, 256, *ptrs, self.M, self.ntb, self.K // 64, self.tiles.numel(), self.nta if self.nb else 0, self.bcap, self.nta, 0, self.trace.data_ptr())
        return ctypes.create_string_buffer(bytes(raw), _D6_PBYTES)

    def run(self, e, w, s, a, ra, vecs, sout, xout, pdl=None):
        if pdl is None:
            pdl = not os.environ.get('UB_NOPDL')
        key = (e.data_ptr(), w.data_ptr(), s.data_ptr(), sout.data_ptr(), xout.data_ptr()) + tuple((t.data_ptr() if t is not None else 0 for t in (a, ra)))
        buf = self._bufs.get(key)
        if buf is None:
            if len(self._bufs) > 64:
                self._bufs.clear()
            buf = self._bufs[key] = self.params(e, w, s, a, ra, vecs, sout, xout)
        self.mod.launch(self.c, self.grid, buf, pdl=pdl)
        return (xout, sout)

def kernel_fn(data, state):
    cfg = data['config']
    batch, length, tokens = (cfg['batch'], cfg['q_len'], cfg['tokens'])
    hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    dense = state['dense']
    use_att = not cfg['window'] or cfg['tokens'] >= ATT_SLIDING_MIN
    if use_att:
        state['att'].fork(data)
    _smt = None if data['config']['window'] else state.get('qkv_smt', {}).get(data['attn_input'].shape[0])
    qkv = _smt[0].run(data['attn_input'], dense['qkv_gate'], _smt[1]) if _smt is not None and data['attn_input'].is_contiguous() else _gemm(data['attn_input'], dense['qkv_gate'])
    if use_att:
        state['att'].pre(data)
    o = state['att'](data, qkv) if not cfg['window'] or tokens >= ATT_SLIDING_MIN else optimized_attention(data, qkv, custom_window=CUSTOM_WINDOW).reshape(tokens, hq * d)
    d6 = state.get('d6_plans', {}).get(tokens) if o.is_contiguous() and data['stream'].is_contiguous() else None
    if d6 is not None:
        d6_h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=o.device)
        d6_ra = torch.empty(tokens, dtype=torch.float32, device=o.device)
        bv = state['bnd']
        d6.run(o, dense['o'], data['stream'], None, d6_ra, (bv['al1'], None, bv['be1'], None, bv['wpre']), state['d6_dummy'], d6_h, pdl=False)
        attn_output = d6.f
    else:
        attn_output = _gemm(o, dense['o'])
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    s0 = data['stream']
    fast_bnd = split_router and s0.is_contiguous() and attn_output.is_contiguous()
    ub = state.get('ub_plans', {}).get(tokens) if fast_bnd else None
    ra_buf = (d6_ra if d6 is not None else torch.empty(tokens, dtype=torch.float32, device=s0.device)) if fast_bnd else None
    if fast_bnd:
        ffn_input = d6_h if d6 is not None else _bnd1(state, s0, attn_output, ra_buf)
        stream = router_input = None
    else:
        ffn_input, stream, router_input = state['attn_boundary'](s0, attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    dev = ffn_input.device
    bucketed = False
    public_pg = 8192 <= tokens <= MAX_M and _pg_cfg(tokens)
    pg_xs = state['public_experts']['pg_xs'] if public_pg else state['native_experts']['xs_pg'] if _pg_cfg(tokens) and (not 512 <= tokens <= MAX_M) else None
    if split_router and tokens <= FUSED_ROUTER_MAX:
        plan, index = _fused_plan(state, tokens)
        y = _sk2_fused_run(plan, index, ffn_input.contiguous(), state['pool_route_w'])
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
        topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
        local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
        nx = state['native_experts']
        prm = _RouteP(y.data_ptr(), D_EXPERT + 512, state['pre_expert_w32'].data_ptr(), expert_input.data_ptr(), state['router_bias32'].data_ptr(), topk_weights.data_ptr(), topk_ids.data_ptr(), local_ids.data_ptr(), data['local_start'].data_ptr(), ROUTER_MULT, RMS_EPS, tokens, nx['cur'].data_ptr(), nx['bkt'].data_ptr(), nx['spos'].data_ptr(), 0, nx['tslot'].data_ptr(), nx['nslot'].data_ptr(), pg_xs.data_ptr() if pg_xs is not None else 0, -PG_KMAX if public_pg else PG_KMAX)
        if PNR9 and pg_xs is not None:
            state['bnd_mod'].launch('pnr5g', tokens, 160, 0, prm)
        elif PNR9:
            state['bnd_mod'].launch('pnr5', tokens, 160, 0, prm)
        else:
            state['bnd_mod'].launch('pnr', tokens, 256, 0, prm, pdl=True)
        bucketed = True
    elif split_router and tokens in state['router512_plans'] and (tokens <= MAX_M):
        pooled = _gemm(ffn_input, dense['pooler'])
        plan, index = state['router512_plans'][tokens]
        lg = plan.run(ffn_input.contiguous(), state['router_hilo'], index)
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
        topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
        local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
        nx = state['native_experts']
        prm = _RouteP(lg.data_ptr(), 512, state['pre_expert_w32'].data_ptr(), expert_input.data_ptr(), state['router_bias32'].data_ptr(), topk_weights.data_ptr(), topk_ids.data_ptr(), local_ids.data_ptr(), data['local_start'].data_ptr(), ROUTER_MULT, RMS_EPS, tokens, nx['cur'].data_ptr(), nx['bkt'].data_ptr(), nx['spos'].data_ptr(), pooled.data_ptr(), nx['tslot'].data_ptr(), nx['nslot'].data_ptr(), pg_xs.data_ptr() if pg_xs is not None else 0, -PG_KMAX if public_pg else PG_KMAX)
        if PNR9:
            state['bnd_mod'].launch('pnr2y', tokens, 160, 0, prm)
        else:
            state['bnd_mod'].launch('pnr2', tokens, 256, 0, prm)
        bucketed = True
    else:
        expert_input = _gemm(ffn_input, dense['pooler'])
        if split_router and tokens in state['router_plans']:
            p1, i1, p2, i2 = state['router_plans'][tokens]
            x = ffn_input.contiguous()
            logits = p2.run(x, state['router_lo'], i2, p1.run(x, state['router_hi'], i1))
        elif split_router:
            logits = _layer_router(ffn_input, state)
        else:
            logits = F.linear(router_input, state['router'])
        topk_weights, topk_ids = state['routing'](None, logits, TOP_K, True)
        local_ids = (topk_ids - data['local_start']) % N_EXPERTS
        expert_input = state['pre_expert_norm'](expert_input)
    expert_output = _experts(expert_input, topk_weights, local_ids, state, bucketed=bucketed, pg_xs=pg_xs if bucketed else None)
    if ub is not None and expert_output.is_contiguous() and dense['unpooler'].is_contiguous():
        bv = state['bnd']
        sout = torch.empty(s0.shape, dtype=torch.float32, device=s0.device)
        xout = torch.empty(attn_output.shape, dtype=torch.bfloat16, device=s0.device)
        ub.run(expert_output, dense['unpooler'], s0, attn_output, ra_buf, (bv['A'], bv['Bv'], bv['C'], bv['wpost'], bv['wnext']), sout, xout)
        return (xout, sout, topk_ids)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense['unpooler'][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))
    else:
        ffn_output = _gemm(expert_output, dense['unpooler'])
    if fast_bnd and ffn_output.is_contiguous():
        next_attn_input, stream = _bnd2(state, s0, attn_output, ffn_output, ra_buf)
    else:
        if stream is None:
            _, stream, _ = state['attn_boundary'](s0, attn_output, branch_dtype=torch.bfloat16, router_dtype=None)
        next_attn_input, stream, _ = state['ffn_boundary'](stream, ffn_output, branch_dtype=torch.bfloat16)
    return (next_attn_input, stream, topk_ids)
QKV_SMT = {3012: 108, 753: 112}
UB_ROUTE = {16384: {'G': 4, 'R': 16, 'tail': (2, 1, 1), 'bcap': 16}}
_ub_base_prepare = prepare

def prepare(weights):
    state = _ub_base_prepare(weights)
    state['ub_plans'] = {M: UbPlan(M, **kw) for M, kw in UB_ROUTE.items()}
    torch.cuda.synchronize()
    return state
_d6_prior_prepare = prepare

def prepare(weights):
    state = _d6_prior_prepare(weights)
    state['d6_plans'] = {16384: D6Plan(16384, bk=4, G=2, R=16, bcap=32, tail=(2, 1, 1))}
    state['d6_dummy'] = torch.empty((1, HIDDEN), dtype=torch.float32, device=weights['o'].device)
    state['d6_plans'][16384]._one_plus(state['bnd']['wpre'])
    return state
import hashlib
from torch.utils.cpp_extension import load_inline
_pm_D_EXPERT = 4096
_pm_TOP_K = 8
_pm_LOCAL_EXPERTS = 32
_pm_KS, _pm_WBLK = (64, 4608)
_pm_P_GEMM1 = 8
_pm_P_GEMM2 = 16
_pm_MOE_LARGE_T = 8192
_pm_MOE_MODE_SMALL = 'fused'
_pm_MOE_MODE_LARGE = 'fused'
_pm_MOE_ORDER_SMALL = 1
_pm_MOE_ORDER_LARGE = 1
_pm_MOE_FINE_ORDER_SHIFT = 8
_pm_MIN_TILE_ROWS = 32
_pm_MOE_TILE_SLACK = 64
_pm_MAX_PADDED_ROWS_PER_EXPERT = 256
_pm_FINE_MIN_T = 512
_pm_SKINNY_TEST = False
_pm_GATHER_PLAN = True
_pm_MOE_SMEM_SM90 = 227 * 1024
_pm_COMBINE_PW_EARLY = tl.constexpr(False)

@triton.jit
def _pm__combine_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, reset_ptr, pg_slot_ptr, pg_count_ptr, zero_scratch_ptr, H: tl.constexpr, PDL: tl.constexpr=False, PGK: tl.constexpr=0, ZERO_SIZE: tl.constexpr=0, ZERO_BLOCK: tl.constexpr=0, CACHE_HINT: tl.constexpr=False):
    if tl.program_id(0) == 0:
        tl.store(reset_ptr + tl.arange(0, 32), 0)
        if PGK:
            tl.store(pg_slot_ptr + tl.arange(0, 32 * PGK), -1)
            tl.store(pg_count_ptr, 0)
        if ZERO_SIZE:
            zi = tl.arange(0, ZERO_BLOCK)
            tl.store(zero_scratch_ptr + zi, 0, mask=zi < ZERO_SIZE)
    offs = tl.arange(0, H)
    if _pm_COMBINE_PW_EARLY:
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    t = tl.program_id(0)
    if not _pm_COMBINE_PW_EARLY:
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):
        lid = tl.load(lid_ptr + t * 8 + k, eviction_policy=("evict_last" if CACHE_HINT else ""))
        if (lid >= 0) & (lid < 32):
            row = tl.load(rrow_ptr + t * 8 + k, eviction_policy=("evict_last" if CACHE_HINT else ""))
            y = tl.load(y_ptr + row.to(tl.int64) * H + offs, eviction_policy=("evict_first" if CACHE_HINT else "")).to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * tl.load(w_ptr + t * 8 + k, eviction_policy=("evict_last" if CACHE_HINT else "")))
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))

def _pm__fast_scales_ok(weights):
    return all((bool(((weights[k].view(torch.uint8) >= 8) & (weights[k].view(torch.uint8) <= 126)).all()) for k in ('w13_sf', 'w2_sf')))

def _pm__codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)
_pm__CODE_POS = {3: (6, 7, 8, 15), 7: (22, 23, 24, 31), 2: (2, 3, 4, 11), 6: (18, 19, 20, 27), 1: (28, 29, 30, 5), 5: (12, 13, 14, 21), 0: (0, 1, 26, 9), 4: (16, 17, 10, 25)}

def _pm__repack(w, sf, gated):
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
    out = torch.empty((E, n_tiles, _pm_KS, _pm_WBLK), dtype=torch.uint8, device=dev)
    sf_u8 = sf.view(torch.uint8)
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)
    pos = torch.tensor([_pm__CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev)
    for e in range(E):
        c = _pm__codes(w[e][perm]).to(torch.int32)
        c = c.view(n_tiles, 2, 4, 2, 8, _pm_KS, 4, 2, 4, 2)
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(n_tiles, _pm_KS, 2, 4, 8, 4, 4, 8)
        cb = c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev) & 1
        words = (cb << pos).sum((-1, -2)) & 4294967295
        wbytes = torch.stack([words >> 8 * i & 255 for i in range(4)], dim=-1).to(torch.uint8)
        out[e, :, :, :4096] = wbytes.reshape(n_tiles, _pm_KS, 4096)
        s = sf_u8[e][perm].view(n_tiles, 2, 4, 2, 8, _pm_KS, 4)
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(n_tiles, _pm_KS, 512)
        out[e, :, :, 4096:] = s
    return out

def _pm__max_tiles(T):
    """Upper bound on the plan's tile count for T tokens (min-size tiles + slack)."""
    return T * _pm_TOP_K // _pm_MIN_TILE_ROWS + _pm_MOE_TILE_SLACK

def _pm__moe_forward(st, p, lid, pos, cnt, T, order=None, zb=None, cit=None, pg_xs=None, pg_slots=None):
    """Routed experts on the pooler output p [T, 4096]: returns per-route rows y [rows, 4096] (bf16) and rrow.
    With cit (dict: zc = [max tiles | 4] zeroed counters, tok = [2T + rows] ints, topw, out) the fused kernel
    also writes the combined output (combine in the tail) and the caller skips the combine kernel."""
    dev = p.device
    mod = st['mod']
    maxrows = T * _pm_TOP_K + _pm_LOCAL_EXPERTS * _pm_MAX_PADDED_ROWS_PER_EXPERT
    maxtiles = _pm__max_tiles(T)
    offsets = torch.empty((_pm_LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    rows = torch.empty((_pm_LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
    large = T >= _pm_MOE_LARGE_T
    mode = _pm_MOE_MODE_LARGE if large else _pm_MOE_MODE_SMALL
    if order is None:
        order = _pm_MOE_ORDER_LARGE if large else _pm_MOE_ORDER_SMALL
    fine = 1 if _pm_FINE_MIN_T and T >= _pm_FINE_MIN_T else 0
    order = order | (fine | (2 if 2048 <= T < 8192 else 0)) << _pm_MOE_FINE_ORDER_SHIFT  # m3k: re-split
    xt = pg_xs if pg_xs is not None else torch.empty((maxrows, _pm_D_EXPERT), dtype=torch.bfloat16, device=dev)
    rrow = torch.empty((T, _pm_TOP_K), dtype=torch.int32, device=dev)
    if cit is not None and (not _pm_GATHER_PLAN or mode != 'fused'):
        raise RuntimeError('CIT needs the fused kernel and the gather+plan launch')
    cz = cit['zc'] if cit is not None else st['no_zero']
    ctok = cit['tok'] if cit is not None else st['no_zero']
    if pg_xs is not None:
        assert cit is None and mode == 'fused'
        mod.moe_pg_metadata(cnt, lid, pos, offsets, tiles, ntiles, rows, rrow, order, pg_xs, pg_slots, PG_KMAX, st['pg_tail'])
    elif _pm_GATHER_PLAN:
        mod.moe_gather_plan(p, st['g_pre_expert_norm'], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, cz, ctok)
    else:
        mod.moe_plan(cnt, offsets, tiles, ntiles, rows, order)
        mod.moe_gather(p, st['g_pre_expert_norm'], lid, pos, offsets, cnt, xt, rrow)
    inter = torch.empty((maxrows, _pm_D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((maxrows, _pm_D_EXPERT), dtype=torch.bfloat16, device=dev)
    if mode == 'fused':
        if zb is None:
            zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
        if pg_xs is not None:
            mod.moe_fused_pg(st['w13r'], st['w2r'], xt, inter, y, tiles, ntiles, st['w13_gs'], st['w2_gs'], st['nsm'] * (2 if _pm_SKINNY_TEST else 1), st['smem'], zb[0:1], zb[1:1 + maxtiles], st['moe_dbg'], st['moe_flags'] | fine << _pm_MOE_FINE_ORDER_SHIFT, cz, ctok, rrow, lid, cit['topw'] if cit is not None else st['no_zero_f'], st['g_post_expert_norm'], cit['out'] if cit is not None else st['no_zero_b'], pg_slots, offsets, PG_KMAX, st['pg_tail'])
        else:
            mod.moe_fused(st['w13r'], st['w2r'], xt, inter, y, tiles, ntiles, st['w13_gs'], st['w2_gs'], st['nsm'] * (2 if _pm_SKINNY_TEST else 1), st['smem'], zb[0:1], zb[1:1 + maxtiles], st['moe_dbg'], st['moe_flags'] | fine << _pm_MOE_FINE_ORDER_SHIFT, cz, ctok, rrow, lid, cit['topw'] if cit is not None else st['no_zero_f'], st['g_post_expert_norm'], cit['out'] if cit is not None else st['no_zero_b'])
    elif mode == 'persist':
        ctr = torch.zeros((2,), dtype=torch.int32, device=dev)
        mod.moe_gemm_p(st['w13r'], xt, tiles, ntiles, st['w13_gs'], inter, 64, st['nsm'], True, st['smem'], ctr[0:1])
        mod.moe_gemm_p(st['w2r'], inter, tiles, ntiles, st['w2_gs'], y, 32, st['nsm'], False, st['smem'], ctr[1:2])
    else:
        mod.moe_gemm(st['w13r'], xt, tiles, ntiles, st['w13_gs'], inter, 64, _pm_P_GEMM1, True, st['smem'])
        mod.moe_gemm(st['w2r'], inter, tiles, ntiles, st['w2_gs'], y, 32, _pm_P_GEMM2, False, st['smem'])
    return dict(y=y, rrow=rrow, xt=xt, inter=inter, tiles=tiles, ntiles=ntiles, offsets=offsets, rows=rows, counters=zb)

def _pm__build(fast_scales=True):
    cap = torch.cuda.get_device_capability()
    arch = f'{cap[0]}{cap[1]}' + ('a' if cap[0] == 9 else '')
    src = ('' if fast_scales else '#define MOE_FAST_SCALE 0\n') + _pm__CUDA_SRC + _pm_GLUE
    name = 'okc_prefill_moe_' + hashlib.sha1((src + _pm_CPP + arch).encode()).hexdigest()[:16]
    return load_inline(name, cpp_sources=_pm_CPP, cuda_sources=src, functions=['moe_plan', 'moe_gather', 'moe_gather_plan', 'moe_gemm', 'moe_init', 'moe_gemm_p', 'moe_fused', 'moe_fused_pg', 'moe_pg_metadata'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}', '-std=c++20', '--use_fast_math'])
_pm_CPP = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <cuda_runtime_api.h>\nvoid k_moe_plan(const int* counts, int* offsets, int* tiles, int* ntiles, int* rows, int order, cudaStream_t st);\nvoid k_moe_gather(const void* p, const void* gw, const int* lid, const int* pos, const int* offsets, const int* counts,\n                  void* xt, int* rrow, int T, cudaStream_t st);\nvoid k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,\n                       int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,\n                       int* row_tok, int* cq, int* qtail);\nvoid k_moe_gemm(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out, int NT,\n                int P, bool gated, int smem, cudaStream_t st);\nvoid k_moe_gemm_p(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out, int NT,\n                  int nctas, bool gated, int smem, int* counter, cudaStream_t st);\nvoid k_moe_init(int smem);\nvoid k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,\n                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,\n                 cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,\n                 const int* lid, const float* topw, const void* pw, void* out, int T);\n\nstatic cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }\n\nvoid moe_plan(torch::Tensor counts, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor rows,\n              int64_t order) {\n  k_moe_plan(counts.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), rows.data_ptr<int>(),\n             (int)order, cur());\n}\nvoid moe_gather_plan(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts,\n                     torch::Tensor xt, torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,\n                     torch::Tensor rows, int64_t order, torch::Tensor cit, torch::Tensor tok) {\n  const bool on = cit.numel() > 0;\n  const int T = (int)p.size(0);\n  int* tk = on ? tok.data_ptr<int>() : nullptr;\n  k_moe_gather_plan(p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), xt.data_ptr(),\n                    rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), rows.data_ptr<int>(),\n                    (int)order, T, cur(), on ? tk + 2 * T : nullptr, on ? tk + T : nullptr,\n                    on ? cit.data_ptr<int>() + (cit.numel() - 3) : nullptr);\n}\nvoid moe_gather(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor offsets,\n                torch::Tensor counts, torch::Tensor xt, torch::Tensor rrow) {\n  k_moe_gather(p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), offsets.data_ptr<int>(),\n               counts.data_ptr<int>(), xt.data_ptr(), rrow.data_ptr<int>(), (int)p.size(0), cur());\n}\nvoid moe_gemm(torch::Tensor wrep, torch::Tensor xt, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor gscale,\n              torch::Tensor out, int64_t NT, int64_t P, bool gated, int64_t smem) {\n  k_moe_gemm(wrep.data_ptr(), xt.data_ptr(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), gscale.data_ptr<float>(), out.data_ptr(),\n             (int)NT, (int)P, gated, (int)smem, cur());\n}\nvoid moe_gemm_p(torch::Tensor wrep, torch::Tensor xt, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor gscale,\n                torch::Tensor out, int64_t NT, int64_t nctas, bool gated, int64_t smem, torch::Tensor counter) {\n  k_moe_gemm_p(wrep.data_ptr(), xt.data_ptr(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), gscale.data_ptr<float>(),\n               out.data_ptr(), (int)NT, (int)nctas, gated, (int)smem, counter.data_ptr<int>(), cur());\n}\nvoid moe_init(int64_t smem) { k_moe_init((int)smem); }\nvoid moe_fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,\n               torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,\n               torch::Tensor done, torch::Tensor dbg, int64_t flags, torch::Tensor cit, torch::Tensor tok, torch::Tensor rrow,\n               torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out) {\n  const bool on = cit.numel() > 0;\n  const int T = (int)rrow.size(0);\n  int* c = on ? cit.data_ptr<int>() : nullptr;\n  int* tk = on ? tok.data_ptr<int>() : nullptr;\n  k_moe_fused(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),\n              ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem, counter.data_ptr<int>(),\n              done.data_ptr<int>(), dbg.numel() ? dbg.data_ptr() : nullptr, (int)flags, cur(),\n              c, on ? c + (cit.numel() - 4) : nullptr, tk, on ? tk + T : nullptr, on ? tk + 2 * T : nullptr,\n              rrow.data_ptr<int>(), lid.data_ptr<int>(), topw.data_ptr<float>(), pw.data_ptr(), on ? out.data_ptr() : nullptr, T);\n}\n\nvoid k_moe_fused_pg(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,\n                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,\n                 cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,\n                 const int* lid, const float* topw, const void* pw, void* out, int T, const int* pg_slots, const int* pg_offsets, int pg_kmax, const void* pg_tail);\nvoid moe_fused_pg(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,\n               torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,\n               torch::Tensor done, torch::Tensor dbg, int64_t flags, torch::Tensor cit, torch::Tensor tok, torch::Tensor rrow,\n               torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out, torch::Tensor pg_slots, torch::Tensor pg_offsets, int64_t pg_kmax, torch::Tensor pg_tail) {\n  const bool on = cit.numel() > 0;\n  const int T = (int)rrow.size(0);\n  int* c = on ? cit.data_ptr<int>() : nullptr;\n  int* tk = on ? tok.data_ptr<int>() : nullptr;\n  k_moe_fused_pg(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),\n              ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem, counter.data_ptr<int>(),\n              done.data_ptr<int>(), dbg.numel() ? dbg.data_ptr() : nullptr, (int)flags, cur(),\n              c, on ? c + (cit.numel() - 4) : nullptr, tk, on ? tk + T : nullptr, on ? tk + 2 * T : nullptr,\n              rrow.data_ptr<int>(), lid.data_ptr<int>(), topw.data_ptr<float>(), pw.data_ptr(), on ? out.data_ptr() : nullptr, T, pg_slots.data_ptr<int>(), pg_offsets.data_ptr<int>(), (int)pg_kmax, pg_tail.data_ptr());\n}\nvoid k_moe_pg_metadata(const int*,const int*,const int*,int*,int*,int*,int*,int*,int,int,void*,const int*,int,void*,cudaStream_t);\nvoid moe_pg_metadata(torch::Tensor counts,torch::Tensor lid,torch::Tensor pos,torch::Tensor offsets,\n                     torch::Tensor tiles,torch::Tensor ntiles,torch::Tensor rows,torch::Tensor rrow,\n                     int64_t order,torch::Tensor pg,torch::Tensor slots,int64_t kmax,torch::Tensor tail) {\n  k_moe_pg_metadata(counts.data_ptr<int>(),lid.data_ptr<int>(),pos.data_ptr<int>(),offsets.data_ptr<int>(),\n                    tiles.data_ptr<int>(),ntiles.data_ptr<int>(),rows.data_ptr<int>(),rrow.data_ptr<int>(),\n                    (int)lid.size(0),(int)order,pg.data_ptr(),slots.data_ptr<int>(),(int)kmax,tail.data_ptr(),cur());\n}\n'
_pm_GLUE = '\n#include <cuda_runtime.h>\nusing namespace okc_moe;\n\ntemplate <typename... KArgs, typename... Args>\nstatic inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  at[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = at; cfg.numAttrs = 1;\n  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);\n}\nvoid k_moe_plan(const int* counts, int* offsets, int* tiles, int* ntiles, int* rows, int order, cudaStream_t st) {\n  okc_launch(moe_plan_kernel, dim3(1), dim3(32), 0, st, counts, offsets, (int4*)tiles, ntiles, rows, order);\n}\nvoid k_moe_gather(const void* p, const void* gw, const int* lid, const int* pos, const int* offsets, const int* counts,\n                  void* xt, int* rrow, int T, cudaStream_t st) {\n#define MOE_PADFILL 1\n  okc_launch(moe_gather_kernel<false>, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, offsets, counts, (uint8_t*)xt, rrow, T, (int*)nullptr, (int4*)nullptr, (int*)nullptr, (int*)nullptr, 0,\n             (int*)nullptr, (int*)nullptr, (int*)nullptr);\n}\nvoid k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,\n                       int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,\n                       int* row_tok, int* cq, int* qtail) {\n  okc_launch(moe_gather_kernel<true>, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, (const int*)nullptr, counts, (uint8_t*)xt, rrow, T,\n             offsets, (int4*)tiles, ntiles, rows, order, row_tok, cq, qtail);\n}\nstatic Args make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out,\n                      int NT, int smem, int* counter) {\n  Args a;\n  a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)xt; a.tiles = (const int4*)tiles; a.ntiles = ntiles;\n  a.gscale = gscale; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0; a.mul16 = 16u; a.mul64 = 64u;\n  return a;\n}\nvoid k_moe_gemm(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out, int NT,\n                int P, bool gated, int smem, cudaStream_t st) {\n  Args a = make_args(wrep, xt, tiles, ntiles, gscale, out, NT, smem, nullptr);\n  dim3 grid((unsigned)NT, (unsigned)P);\n  if (gated) moe_gemm_kernel<true><<<grid, 384, smem, st>>>(a);\n  else moe_gemm_kernel<false><<<grid, 384, smem, st>>>(a);\n}\nvoid k_moe_gemm_p(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out, int NT,\n                  int nctas, bool gated, int smem, int* counter, cudaStream_t st) {\n  Args a = make_args(wrep, xt, tiles, ntiles, gscale, out, NT, smem, counter);\n  if (gated) moe_gemm_persistent<true><<<(unsigned)nctas, 384, smem, st>>>(a);\n  else moe_gemm_persistent<false><<<(unsigned)nctas, 384, smem, st>>>(a);\n}\nvoid k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,\n                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,\n                 cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,\n                 const int* lid, const float* topw, const void* pw, void* out, int T) {\n  FusedArgs fa;\n  fa.cit = cit; fa.qctl = qctl; fa.tok_left = tok_left; fa.cq = cq; fa.row_tok = row_tok; fa.rrow = rrow; fa.lid = lid;\n  fa.topw = topw; fa.pw = (const __nv_bfloat16*)pw; fa.out = (__nv_bfloat16*)out; fa.T = T;\n  fa.dbg = (unsigned long long*)dbg;\n  fa.flags = flags;\n  fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, 64, smem, counter);\n  fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, 32, smem, counter);\n  fa.g1.flags = flags;\n  fa.g2.flags = flags;\n  fa.done = done;\n  fa.pg_slots=nullptr; fa.pg_offsets=nullptr; fa.pg_kmax=0; fa.pg_tail=nullptr;\n  if (T >= 512 && T < 8192) {\n    if (((fa.flags >> 8) & 1) && T < 2048) {  // m3k: y rows evict_last (y fits L2; the combine reads it there)\n      okc_launch(moe_fused_persistent<1,false,true,false,1,1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);\n      okc_launch(moe_fused_persistent<1,false,true,false,2,1>, dim3((unsigned)nctas), dim3(MOE_N_THREADS), (size_t)smem, st, fa);\n    } else if ((fa.flags >> 8) & 1) {\n      okc_launch(moe_fused_persistent<1,false,true,false,1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);\n      okc_launch(moe_fused_persistent<1,false,true,false,2>, dim3((unsigned)nctas), dim3(MOE_N_THREADS), (size_t)smem, st, fa);\n    } else {\n      okc_launch(moe_fused_persistent<0,false,true,false,1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);\n      okc_launch(moe_fused_persistent<0,false,true,false,2>, dim3((unsigned)nctas), dim3(MOE_N_THREADS), (size_t)smem, st, fa);\n    }\n    return;\n  }\n  if ((fa.flags >> 8) & 1)  // bit 8: fine remainder tiles (the plan used the same flag)\n    okc_launch(moe_fused_persistent<1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);\n  else\n    okc_launch(moe_fused_persistent<0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);\n}\nvoid k_moe_init(int smem) {\n  cudaFuncSetAttribute(moe_fused_persistent<0,false,true,false,1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<0,false,true,false,2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<1,false,true,false,1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<1,false,true,false,2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<1,false,true,false,1,1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<1,false,true,false,2,1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_gemm_persistent<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_gemm_persistent<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<0,true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<1,true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(moe_fused_persistent<1,true,false,true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n}\n#define ATTN_CR 2  // (token, head) rows per warp in the split merge (Oct 26 search: 2 +0.03..0.06% over 4)\nvoid k_moe_fused_pg(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,\n                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,\n                 cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,\n                 const int* lid, const float* topw, const void* pw, void* out, int T, const int* pg_slots, const int* pg_offsets, int pg_kmax, const void* pg_tail) {\n  FusedArgs fa;\n  fa.cit = cit; fa.qctl = qctl; fa.tok_left = tok_left; fa.cq = cq; fa.row_tok = row_tok; fa.rrow = rrow; fa.lid = lid;\n  fa.topw = topw; fa.pw = (const __nv_bfloat16*)pw; fa.out = (__nv_bfloat16*)out; fa.T = T;\n  fa.dbg = (unsigned long long*)dbg;\n  fa.flags = flags;\n  fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, 64, smem, counter);\n  fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, 32, smem, counter);\n  fa.g1.flags = flags;\n  fa.g2.flags = flags;\n  fa.done = done;\n  fa.pg_slots=pg_slots; fa.pg_offsets=pg_offsets; fa.pg_kmax=pg_kmax; fa.pg_tail=(const uint8_t*)pg_tail;\n  if (T >= 8192 && ((fa.flags >> 8) & 1))  // moe16: the 16K-only instantiation\n    okc_launch(moe_fused_persistent<1,true,false,true>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);\n  else if ((fa.flags >> 8) & 1)  // bit 8: fine remainder tiles (the plan used the same flag)\n    okc_launch(moe_fused_persistent<1,true>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);\n  else\n    okc_launch(moe_fused_persistent<0,true>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);\n}\nvoid k_moe_pg_metadata(const int* counts,const int* lid,const int* pos,int* offsets,int* tiles,\n                        int* ntiles,int* rows,int* rrow,int T,int order,void* pg,\n                        const int* slots,int kmax,void* tail,cudaStream_t stream) {\n  okc_launch(moe_pg_metadata_kernel,dim3((T*8+255)/256+32*MOE_METADATA_PARTS),dim3(256),0,stream,\n             counts,lid,pos,offsets,(int4*)tiles,ntiles,rows,rrow,T,order,(uint8_t*)pg,slots,kmax,(uint8_t*)tail);\n}\n'
_pm__CUDA_SRC = '#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\n#define DEVI __device__ __forceinline__\n\n__device__ __forceinline__ void pdl_enter() {\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n}\n#define MOE_ALLLANE_RELEASE 1  // v70: formally ordered slot release, measured free\n#define REL_LANES (MOE_ALLLANE_RELEASE ? 32 : 1)\n\nnamespace okc_moe {\n\nconstexpr int KS = 64;        // k-stages of 64 elements (K = 4096)\nconstexpr int WBLK = 4608;    // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes\nconstexpr int MAX_STAGES = 24;\n\nDEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }\n\nDEVI void mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\nDEVI void mbar_inval(uint32_t bar) { asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar) : "memory"); }\nDEVI float4 g1p4(const __nv_bfloat16* g) {\n  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));\n  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));\n  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));\n  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);\n}\nDEVI void mbar_wait(uint32_t bar, uint32_t parity) {\n  asm volatile(\n      "{\\n.reg .pred P1;\\nWAIT_%=:\\n"\n      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\\n"\n      "@!P1 bra WAIT_%=;\\n}\\n" ::"r"(bar),\n      "r"(parity)\n      : "memory");\n}\nDEVI void mbar_arrive(uint32_t bar) {\n  uint64_t state;\n  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");\n}\n\nDEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");\n}\n#define MOE_L2PF 1  // Oct 26: 1 + ALL = +0.29% (search r21, x24)\n#define MOE_L2PF_ALL 1  // 0: small token tiles only (2+ k-blocks per stage); 1: every item\nDEVI void prefetch_l2(const void* src, uint32_t bytes) {\n  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");\n}\nDEVI bool mq_mbar_test(uint32_t bar, uint32_t parity) {\n  uint32_t ok;\n  asm volatile("{\\n.reg .pred P1;\\nmbarrier.test_wait.parity.shared.b64 P1, [%1], %2;\\nselp.u32 %0, 1, 0, P1;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  return ok != 0;\n}\nDEVI void rel_sync() {\n}\nDEVI void slot_proxy_fence() {\n}\nDEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),\n               "l"(src), "r"(bytes), "r"(bar)\n               : "memory");\n}\nDEVI uint64_t pol_last() {\n  uint64_t pol;\n  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));\n  return pol;\n}\nDEVI void st_v4_last(void* a, uint4 v, uint64_t pol) {  // mq: policy hoisted, no memory clobber (loads may run ahead)\n  asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));\n}\nDEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");\n}\nDEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\nDEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N>\nDEVI void wg_wait() {\n  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");\n}\n\n\nDEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }\n\nDEVI float silu_fast(float x) {\n  float t;\n  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));\n  return 0.5f * x * (1.f + t);\n}\n\nDEVI uint64_t desc_sw128(uint32_t saddr) {\n  uint64_t d = 0;\n  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);\n  d |= (uint64_t)1 << 16;           // LBO (unused for swizzled K-major)\n  d |= (uint64_t)(1024 >> 4) << 32; // SBO: 8 rows x 128 B\n  d |= (uint64_t)1 << 62;           // SWIZZLE_128B\n  return d;\n}\n\ntemplate <int N>\nDEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);\ntemplate <> DEVI void wgmma_rs<8>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n    asm volatile("{ .reg .pred p; setp.ne.b32 p, %9, 0; "\n      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"\n      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])\n      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(scale_d));\n  }\ntemplate <> DEVI void wgmma_rs<16>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, %13, 0; "\n    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"\n    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])\n    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(scale_d));\n}\ntemplate <> DEVI void wgmma_rs<208>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, %109, 0; "\n      "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103}, {%104, %105, %106, %107}, %108, p, 1, 1, 0; }"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\ntemplate <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %21, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n\ntemplate <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %37, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n\ntemplate <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %69, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n\ntemplate <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %133, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n\ntemplate <> DEVI void wgmma_rs<96>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %53, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n\ntemplate <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %85, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n\ntemplate <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %101, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n\ntemplate <> DEVI void wgmma_rs<224>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %117, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n\n#define MOE_XPF256 0\n#define MX_CONC 0\n#define MX_WBIAS 2\n#define MX_RMAX 16\n#define MX_HMIN 256\n#define MX_STASH 2\n#define MX_RFIRST 1\n#define MX_RW 16\n#define MX_LDS1 0\n#define MX_ORD 0\n#ifndef PF4_RG\n#define PF4_RG 1  // PF4: the rider wgmma of a kernel-W combo in its own commit group\n#endif\nstatic_assert(PF4_RG == 0 || MX_ORD == 0, "PF4_RG needs MX_ORD 0");\n#define MX_PIPE 0\n#define MX_GK 1\n#define MX_ORDER 0\n#define MOE_XPFSMALL 0\n#define MOE_FINE_MASK 15  // extra widths: 1 = 96, 2 = 160, 4 = 192, 8 = 224 (3+ of them: ptxas C7512, wgmma serialized)\n\nDEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }\nDEVI void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "\n               "{%0, %1, %2, %3};\\n"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\nDEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\\n"\n               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));\n}\nDEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }\n\n#ifndef MOE_FAST_SCALE\n#define MOE_FAST_SCALE 1\n#endif\nDEVI uint32_t scale_pair(uint32_t s2) {\n#if MOE_FAST_SCALE\n  return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;  // [b0, 0, b1, 0] -> (b << 4) + 0x7780 per half\n#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  uint32_t h2;\n  asm("{\\n.reg .b16 t;\\ncvt.u16.u32 t, %1;\\ncvt.rn.f16x2.e4m3x2 %0, t;\\n}\\n" : "=r"(h2) : "r"(s2));\n  return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;\n#endif\n}\n\nDEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {\n#if MOE_FAST_SCALE\n  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;  // m16 opaque: IMAD on the FMA pipe\n#else\n  return scale_pair((w >> (16 * hi)) & 0xFFFF);\n#endif\n}\n\nDEVI uint32_t opaque_zero() {\n  uint32_t z;\n  asm volatile("mov.u32 %0, 0;" : "=r"(z));\n  return z;\n}\nDEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {\n  const __nv_bfloat162 s = u32_bf162(sb);\n  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);\n  constexpr uint32_t M = 0x81C081C0u;\n  const uint32_t r0 = q & M;\n  const uint32_t r1 = (q * m16) & M;\n  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;\n  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);\n  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));\n  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));\n  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));\n  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));\n}\nDEVI void convert8_reuse(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {\n  const __nv_bfloat162 s = u32_bf162(sb);\n  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);\n  constexpr uint32_t M = 0x81C081C0u;\n  const uint32_t r0 = q & M;\n  const uint32_t r1 = (q * m16) & M;\n  const uint32_t rotated = __funnelshift_l(q, q, 10);\n  const uint32_t r2 = rotated & M;\n  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | ((rotated * m16) & 0x01000100u);\n  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));\n  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));\n  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));\n  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));\n}\n\n\nstruct Args {\n  const uint8_t* wrep;   // [E][NT][KS][WBLK]\n  const uint8_t* xt;     // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)\n  const int4* tiles;     // (expert, row0, n, 0)\n  const int* ntiles;     // device scalar\n  const float* gscale;   // [E]\n  uint8_t* out;          // GATED: tile layout (bytes); else row-major bf16 [rows, 4096]\n  int NT;\n  int smem_bytes;\n  int* counter;          // persistent kernel work queue (zeroed before launch)\n  int flags;             // experiments only (0 in production): bit 2 = skip the NVFP4 conversion\n  uint32_t mul16, mul64;  // 16 and 64, from the host: multiplies by them stay IMAD (FMA-heavy pipe), since ptxas sees\n};\n#define MOE_OPAQUE_MUL 1\n\ntemplate <int N, bool GATED>\nDEVI void consumer_tile(const Args& p, uint8_t* ring, uint32_t bars, int stride, int nst, int e, int row0,\n                        int ntile, int* done = nullptr) {\n  const uint32_t zz_ = opaque_zero(), m16 = 16u + zz_, m64 = 64u + zz_;  // opaque multipliers (IMAD shifts)\n  const int ctid = threadIdx.x - 128;  // 0..255\n#define MOE_UNIFORM_WG 0  // measured: no change in the MoE spans\n  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;\n  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;\n  const int lane = ctid & 31;\n  const int g = lane >> 2, t = lane & 3;\n  float acc[128];\n#pragma unroll\n  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;\n  uint32_t afrag[2][4];\n  int s = 0, prev_s = 0;\n  uint32_t ph = 0;\n  for (int ks = 0; ks < KS; ++ks) {\n    mbar_wait(bars + 8 * s, ph);\n    uint8_t* st = ring + s * stride;\n    const uint4 wq = *reinterpret_cast<const uint4*>(st + N * 128 + ((wg * 4 + w) * 32 + lane) * 16);\n    const uint2 sc = *reinterpret_cast<const uint2*>(st + N * 128 + 4096 + ((wg * 4 + w) * 8 + g) * 8);\n    const uint64_t desc = desc_sw128(smem_u32(st));\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n      const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3\n      convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);\n      wg_fence();\n      wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);\n      wg_commit();\n      wg_wait<1>();\n    }\n    if (ks > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * prev_s); }\n    prev_s = s;\n    if (++s == nst) { s = 0; ph ^= 1; }\n  }\n  wg_wait<0>();\n  const float cs = p.gscale[e] * 128.f;  // weights were scaled by 2^-7\n  named_bar_sync(1, 256);               // every consumer is done reading the ring\n  uint8_t* stg = ring;\n  if constexpr (GATED) {\n    const int q = wg * 4 + w;\n#pragma unroll\n    for (int jj = 0; jj < N / 8; ++jj) {\n#pragma unroll\n      for (int b = 0; b < 2; ++b) {\n        const float gt = acc[4 * jj + b] * cs, up = acc[4 * jj + 2 + b] * cs;\n        const float h = silu_fast(gt) * up;\n        const int tok = 8 * jj + 2 * t + b;\n        *reinterpret_cast<__nv_bfloat16*>(stg + tok * 128 + ((q ^ (tok & 7)) << 4) + g * 2) = __float2bfloat16_rn(h);\n      }\n    }\n    named_bar_sync(1, 256);\n    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);\n    const uint4* src = reinterpret_cast<const uint4*>(stg);\n    for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];\n    if (done) {  // fused kernel: publish this n-tile of the tile\'s intermediate rows\n      __threadfence();\n      named_bar_sync(1, 256);\n      if (ctid == 0) atomicAdd(done, 1);\n    }\n  } else {\n    const int c0 = (wg * 4 + w) * 16 + g;\n#pragma unroll\n    for (int jj = 0; jj < N / 8; ++jj) {\n#pragma unroll\n      for (int b = 0; b < 2; ++b) {\n        const int tok = 8 * jj + 2 * t + b;\n        __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tok * 272);\n        r[c0] = __float2bfloat16_rn(acc[4 * jj + b] * cs);\n        r[c0 + 8] = __float2bfloat16_rn(acc[4 * jj + 2 + b] * cs);\n      }\n    }\n    named_bar_sync(1, 256);\n    for (int i = ctid; i < N * 16; i += 256) {\n      const int tok = i >> 4, c = i & 15;\n      *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tok) * 4096 + ntile * 128) * 2 + c * 16) =\n          *reinterpret_cast<const uint4*>(stg + tok * 272 + c * 16);\n    }\n  }\n}\n\ntemplate <bool GATED>\n__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(Args p) {\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  const uint32_t raw = smem_u32(smem_raw);\n  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;\n  uint8_t* base = smem_raw + pad;\n  const uint32_t bars = smem_u32(base);  // full[MAX_STAGES], empty[MAX_STAGES]\n  uint8_t* ring = base + 1024;\n  const int ring_bytes = p.smem_bytes - 1024 - (int)pad;\n  const int ntile = blockIdx.x;\n  const int ntiles = *p.ntiles;\n  if (threadIdx.x < 128) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");\n    for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {\n      const int4 ti = p.tiles[tile];\n      const int e = ti.x, row0 = ti.y, n = ti.z;\n      const int stride = (n * 128 + WBLK + 1023) & ~1023;\n      int nst = ring_bytes / stride;\n      nst = nst > MAX_STAGES ? MAX_STAGES : nst;\n      if (threadIdx.x == 0) {\n        for (int s = 0; s < nst; ++s) {\n          mbar_init(bars + 8 * s, 1);\n          mbar_init(bars + 8 * MAX_STAGES + 8 * s, 8 * REL_LANES);\n        }\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n      }\n      __syncthreads();\n      const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;\n      const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;\n      const uint32_t xbytes = n * 128;\n      if (threadIdx.x == 0) {\n        for (int ks = 0; ks < KS; ++ks) {\n          const int s = ks % nst;\n          const uint32_t ph = (ks / nst) & 1;\n          mbar_wait(bars + 8 * MAX_STAGES + 8 * s, ph ^ 1);\n          slot_proxy_fence();\n          const uint32_t full = bars + 8 * s;\n          mbar_expect_tx(full, xbytes + WBLK);\n          const uint32_t dst = smem_u32(ring + s * stride);\n          bulk_g2s(dst, xsrc + (size_t)ks * xbytes, xbytes, full);\n          bulk_g2s(dst + xbytes, wsrc + (size_t)ks * WBLK, WBLK, full);\n        }\n      }\n      __syncthreads();\n      if (threadIdx.x == 0) {\n        for (int s = 0; s < nst; ++s) {\n          mbar_inval(bars + 8 * s);\n          mbar_inval(bars + 8 * MAX_STAGES + 8 * s);\n        }\n      }\n      __syncthreads();\n    }\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");\n    for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {\n      const int4 ti = p.tiles[tile];\n      const int e = ti.x, row0 = ti.y, n = ti.z;\n      const int stride = (n * 128 + WBLK + 1023) & ~1023;\n      int nst = ring_bytes / stride;\n      nst = nst > MAX_STAGES ? MAX_STAGES : nst;\n      __syncthreads();\n      switch (n) {\n        case 208: consumer_tile<208, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;\n        case 32: consumer_tile<32, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;\n        case 64: consumer_tile<64, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;\n        case 128: consumer_tile<128, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;\n        case 160: consumer_tile<160, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;\n        case 192: consumer_tile<192, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;\n        default: consumer_tile<256, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;\n      }\n      __syncthreads();\n      __syncthreads();\n    }\n  }\n}\n\nconstexpr int SLOT = 46080;  // mx: host + rider stage (was 43008)     // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size\nconstexpr int NSLOT = 4;\nconstexpr int STG_BYTES = 45056; // epilogue staging\n\n#define MOE_KPS32 4\n#define MOE_KPS64 2\n#define MOE_KPS128 2\n#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)\nDEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }\nstatic_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");\nstatic_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");\nstatic_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");\nstatic_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");\n\nDEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {\n  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244\n  const int n = *cnt;\n  volatile long long* e = pubq + 4 * (n & 7);\n  e[0] = (long long)dst;\n  e[1] = (long long)done;\n  reinterpret_cast<volatile int*>(e)[4] = kind;\n  reinterpret_cast<volatile int*>(e)[5] = amount;\n  reinterpret_cast<volatile int*>(e)[6] = row0;   // CIT (GEMM2): the tile\'s first row and real row count\n  reinterpret_cast<volatile int*>(e)[7] = nreal;\n  *cnt = n + 1;\n  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");\n}\nDEVI void wait_staging_free(volatile long long* pubq) {\n  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);\n  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248\n  while (true) {\n    int f;\n    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");\n    if (f >= n) break;\n  }\n}\n\n#define MOE_CONS_FIRST 0  // fused kernel: consumers at threads 0..255, producer + publisher warps at 256..319 (320\n#define MOE_CB (MOE_CONS_FIRST ? 0 : 128)  // first consumer thread\n#define MOE_PB (MOE_CONS_FIRST ? 256 : 0)  // first producer thread\n#define MOE_FUSED_THREADS (MOE_CONS_FIRST ? 320 : 384)\nstruct NoPre { DEVI void operator()() const {} };\ntemplate <int N, int CB, bool EP_REMAT, bool MAT_SMALL, bool RIDER = false>\nDEVI void item_epilogue(const Args& p, float (&acc)[128], uint8_t* stg0, int soff, int e, int row0, int ntile,\n                        bool GATED, int* done, volatile long long* pubq, int nreal, unsigned long long* t_mid,\n                        int nrt = N) {  // nrt: the tile\'s real width (a rider computed as an N-wide wgmma)\n  uint8_t* stg = stg0 + soff;  // soff: staging offset (bytes, multiple of 1024), passed to the publisher in kind\n  const int ctid = threadIdx.x - CB;\n  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;\n  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;\n  const int lane = ctid & 31;\n  const int g = lane >> 2, t = lane & 3;\n  (void)t_mid; (void)g; (void)t;\n  const float cs = p.gscale[e] * 128.f;\n  if constexpr (!RIDER) {  // (a rider\'s region was freed by its host\'s wait)\n  if (pubq && ctid == 0) wait_staging_free(pubq);\n  named_bar_sync(1, 256);  // previous item\'s copy-out is done with the staging buffer\n  }\n  if (GATED) {\n    const int q = wg * 4 + w;\n#pragma unroll\n    for (int j4 = 0; j4 < N / 32; ++j4) {\n      uint32_t r[4];\n#pragma unroll\n      for (int u = 0; u < 4; ++u) {\n        const int jj = 4 * j4 + u;\n        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);\n        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);\n        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));\n      }\n      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;\n      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));\n      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n    }\n    if constexpr (N > 16 && N % 32 != 0) {\n      static_assert(N % 32 == 16);\n      uint32_t r[2];\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        constexpr int first = (N / 32) * 4;\n        const int jj = first + u;\n        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);\n        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);\n        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));\n      }\n      const int rr = lane & 7, tokr = (N / 32) * 32 + (lane & 15);\n      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));\n      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"\n                   :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");\n    }\n    if constexpr (N <= 16 && EP_REMAT && MAT_SMALL) {\n      uint32_t r[N / 8];\n#pragma unroll\n      for (int jj = 0; jj < N / 8; ++jj) {\n        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);\n        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);\n        r[jj] = bf162_u32(__floats2bfloat162_rn(h0, h1));\n      }\n      const int tok = lane & (N - 1);\n      const uint32_t addr = smem_u32(stg + tok * 128 + ((q ^ (tok & 7)) << 4));\n      if constexpr (N == 8)\n        asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};"\n                     :: "r"(addr), "r"(r[0]) : "memory");\n      else\n        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"\n                     :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");\n    }\n    if constexpr (N <= 16 && (!EP_REMAT || !MAT_SMALL)) {\n#pragma unroll\n      for(int jj=(N/32)*4;jj<N/8;++jj) {\n        const float h0=silu_fast(acc[4*jj]*cs)*(acc[4*jj+2]*cs);\n        const float h1=silu_fast(acc[4*jj+1]*cs)*(acc[4*jj+3]*cs);\n        const int tok0=8*jj+2*t,tok1=tok0+1;\n        *reinterpret_cast<__nv_bfloat16*>(stg+tok0*128+((q^(tok0&7))<<4)+g*2)=__float2bfloat16_rn(h0);\n        *reinterpret_cast<__nv_bfloat16*>(stg+tok1*128+((q^(tok1&7))<<4)+g*2)=__float2bfloat16_rn(h1);\n      }\n    }\n    if (pubq) {  // fused sm_90: the publisher warp copies the staged tile out (bulk copy) and then publishes `done`\n      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n      named_bar_sync(1, 256);\n      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * nrt * 128, done, 0 | ((soff >> 10) << 8), nrt * 128);\n    } else {\n      named_bar_sync(1, 256);\n      uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);\n      const uint4* src = reinterpret_cast<const uint4*>(stg);\n      for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];\n      if (done) {  // fused kernel: publish this n-tile of the tile\'s intermediate rows\n        __threadfence();\n        named_bar_sync(1, 256);\n        if (ctid == 0) atomicAdd(done, 1);\n      }\n    }\n  } else {\n    if constexpr (EP_REMAT) {\n    uint32_t ep_tid;\n    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid) :: "memory");\n    const int ep_ctid = (int)ep_tid - CB;\n    const int ep_q = ep_ctid >> 5;\n    const int ep_lane = ep_ctid & 31;\n    const int c0 = ep_q * 16 + (ep_lane >> 2);\n    auto gemm2_half = [&]<int half, int NJ>() {\n      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)\n      if constexpr (NJ >= 2) {\n#pragma unroll\n        for (int j2 = 0; j2 < NJ / 2; ++j2) {\n          uint32_t r[4];\n#pragma unroll\n          for (int u = 0; u < 2; ++u) {\n            const int ai = 4 * (2 * j2 + u + half * 16);\n            r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));\n            r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));\n          }\n          const int m = ep_lane >> 3, rr = ep_lane & 7;\n          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;\n          const uint32_t addr = smem_u32(stg + tl * 272 + (ep_q * 16 + 8 * (m & 1)) * 2);\n          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                       "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n        }\n      } else if constexpr (MAT_SMALL) {\n        static_assert(NJ == 1);\n        const int ai = 4 * half * 16;\n        const uint32_t r0 = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));\n        const uint32_t r1 = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));\n        const int rr = ep_lane & 7, m = (ep_lane >> 3) & 1;\n        const uint32_t addr = smem_u32(stg + rr * 272 + (ep_q * 16 + 8 * m) * 2);\n        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"\n                     :: "r"(addr), "r"(r0), "r"(r1) : "memory");\n      } else {\n#pragma unroll\n        for (int jj = 0; jj < NJ; ++jj) {\n#pragma unroll\n          for (int b = 0; b < 2; ++b) {\n            const int tl = 8 * jj + 2 * (ep_lane & 3) + b;\n            const int ai = 4 * (jj + half * 16) + b;\n            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);\n            r[c0] = __float2bfloat16_rn(acc[ai] * cs);\n            r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);\n          }\n        }\n      }\n      constexpr int ntok = 8 * NJ;\n      if (pubq && half == (N > 128 ? 1 : 0)) {\n        named_bar_sync(1, 256);\n        if (ctid == 0)\n          enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1 | ((soff >> 10) << 8), min(ntok, nrt), row0, nreal);\n      } else {\n        named_bar_sync(1, 256);\n        for (int i = ctid; i < ntok * 16; i += 256) {\n          const int tl = i >> 4, c = i & 15;\n          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =\n              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);\n        }\n      }\n    };\n    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();\n    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();\n    } else {\n    const int c0 = (wg * 4 + w) * 16 + g;\n    auto gemm2_half = [&]<int half, int NJ>() {\n      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)\n      if constexpr (NJ >= 2) {\n#pragma unroll\n        for (int j2 = 0; j2 < NJ / 2; ++j2) {\n          uint32_t r[4];\n#pragma unroll\n          for (int u = 0; u < 2; ++u) {\n            const int ai = 4 * (2 * j2 + u + half * 16);\n            r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));\n            r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));\n          }\n          const int m = lane >> 3, rr = lane & 7;\n          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;\n          const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);\n          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                       "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n        }\n      } else {\n#pragma unroll\n        for (int jj = 0; jj < NJ; ++jj) {\n#pragma unroll\n          for (int b = 0; b < 2; ++b) {\n            const int tl = 8 * jj + 2 * t + b;\n            const int ai = 4 * (jj + half * 16) + b;\n            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);\n            r[c0] = __float2bfloat16_rn(acc[ai] * cs);\n            r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);\n          }\n        }\n      }\n      constexpr int ntok = 8 * NJ;\n      if (pubq && half == (N > 128 ? 1 : 0)) {\n        named_bar_sync(1, 256);\n        if (ctid == 0)\n          enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1 | ((soff >> 10) << 8), min(ntok, nrt), row0, nreal);\n      } else {\n        named_bar_sync(1, 256);\n        for (int i = ctid; i < ntok * 16; i += 256) {\n          const int tl = i >> 4, c = i & 15;\n          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =\n              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);\n        }\n      }\n    };\n    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();\n    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();\n    }\n  }\n}\n\ntemplate <int N, int CB = 128, bool EP_REMAT = false, bool MAT_SMALL = false, bool BIG = false, class PRE = NoPre>\nDEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,\n                        int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,\n                        volatile long long* pubq = nullptr, int nreal = 256, const PRE& pre = PRE()) {\n#define MOE_IMAD_MAXN 64  // IMAD shifts only for small token tiles (N=128 measured 2-3% slower with them)\n  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;\n  const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;\n  const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;\n  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));\n  constexpr int XB = N * 128;  // X bytes per k-stage\n  const int ctid = threadIdx.x - CB;\n  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;\n  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;\n  const int lane = ctid & 31;\n  const int g = lane >> 2, t = lane & 3;\n#define MOE_G4_96 0  // 96-row tiles in the grouped path compile to wgmma serialization for the whole kernel (C7512)\n  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);\n#define MOE_NACC2 1\n#define MOE_NACC4 1\n#define MOE_NACC4_MAXN 32\n#define MOE_TRI 0  // 13:50: C7511 (wgmma serialized, register pressure in the fused kernel) -> 15.5 vs 12.2 us per N=32 item\n#define MOE_TRI_ARCH 1\n  constexpr bool TRI = MOE_TRI && MOE_TRI_ARCH && MOE_NACC2 && GROUP4 && N == 32 && KPS == 4;\n  constexpr int NACC = TRI ? 3 : ((GROUP4 && MOE_NACC2) ? ((MOE_NACC4 && N <= MOE_NACC4_MAXN) ? 4 : 2) : 1);\n  float acc[128];\n  float acc2[128];  // only the first N/2 are live (and only when NACC > 1)\n  float acc3[128], acc4[128];  // NACC == 4 only\n#pragma unroll\n  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;\n#define MOE_SMALL_WAIT 1\n  constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;\n#define MOE_MMA32 0  // N=32 tiles: mma.sync m16n8k16 per warp instead of wgmma, skipping the 8-token groups past the\n  constexpr bool MMA32 = MOE_MMA32 && GROUP4 && !DEEP && N == 32;\n  const int nblk = MMA32 ? min(4, max(1, (nreal + 7) >> 3)) : 4;\n  constexpr int AFB = DEEP ? 4 : 2;\n  uint32_t afrag[GROUP4 ? 4 : 2][4];\n  int prev = -1;\n  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;\n  mbar_wait(bars + 8 * slot, ph);\n  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);\n  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);\n  constexpr bool XPF = N >= 160 ? MOE_XPF256 : MOE_XPFSMALL;\n  if constexpr (MAT_SMALL && N <= 8) {\n    static_assert(NACC == 4);\n    const uint32_t bo0_ = (lane & 7) * 128 + ((((lane >> 3) & 3) ^ (lane & 7)) << 4);  // mq: ldmatrix rows (token lane & 7, chunk lane >> 3)\n    const uint32_t bo1_ = (lane & 7) * 128 + (((4 + ((lane >> 3) & 3)) ^ (lane & 7)) << 4);\n    for (int it = 0; it < KS / KPS; ++it) {\n      uint8_t* st = ring + slot * SLOT;\n      if (it > 0) {\n        mbar_wait(bars + 8 * slot, ph);\n        nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);\n        nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + soff);\n      }\n#pragma unroll\n      for (int kk = 0; kk < KPS; ++kk) {\n        const uint4 wq = nwq;\n        const uint2 sc = nsc;\n        if (kk + 1 < KPS) {\n          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);\n          nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * WBLK + soff);\n        }\n        const uint8_t* xs = st + kk * XB;\n        uint32_t bq_[2][4];\n        if constexpr (N == 8) { ldsm_x4(bq_[0], smem_u32(xs) + bo0_); ldsm_x4(bq_[1], smem_u32(xs) + bo1_); }\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n          const uint32_t sw = j < 2 ? sc.x : sc.y;\n          uint32_t a[4];\n          if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), a, m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), a, m16, m64);\n          float* d = (kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc);\n#pragma unroll\n          for (int nj = 0; nj < N / 8; ++nj) {\n            const int tok = 8 * nj + g;\n            const uint32_t b0 = N == 8 ? bq_[j >> 1][2 * (j & 1)] : *reinterpret_cast<const uint32_t*>(xs + tok * 128 + ((2 * j ^ (tok & 7)) << 4) + t * 4);\n            const uint32_t b1 = N == 8 ? bq_[j >> 1][2 * (j & 1) + 1] : *reinterpret_cast<const uint32_t*>(xs + tok * 128 + (((2 * j + 1) ^ (tok & 7)) << 4) + t * 4);\n            mma16816(d + 4 * nj, a, b0, b1);\n          }\n        }\n      }\n      rel_sync();\n      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // W11V pf_fix: MAT_SMALL current-slot release\n      if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * slot);\n      if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n    }\n  } else if constexpr (TRI) {\n    uint32_t af3[3][4][4];\n    auto stage = [&]<int P>(int it) {\n      uint8_t* st = ring + slot * SLOT;\n      if (it > 0) {\n        mbar_wait(bars + 8 * slot, ph);\n        nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);\n        nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + soff);\n      }\n#pragma unroll\n      for (int kk = 0; kk < 4; ++kk) {\n        const int b = (P + kk) % 3;\n        const uint4 wq = nwq;\n        const uint2 sc = nsc;\n        if (kk + 1 < 4) {\n          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);\n          nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * WBLK + soff);\n        }\n        const uint64_t desc = desc_sw128(smem_u32(st + kk * XB));\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n          const uint32_t sw = j < 2 ? sc.x : sc.y;\n          if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), af3[b][j], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), af3[b][j], m16, m64);  // buffer b\'s last group (3 k-blocks ago) is complete\n        }\n        wg_fence();\n#pragma unroll\n        for (int j = 0; j < 4; ++j) wgmma_rs<N>(b == 0 ? acc : (b == 1 ? acc2 : acc3), af3[b][j], desc + 2 * j, 1);\n        wg_commit();\n        wg_wait<2>();\n        if (kk == 1 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }\n      }\n      prev = slot;\n      if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n    };\n    for (int it = 0; it < KS / KPS; ++it) {\n      const int ph3 = (it * 4) % 3;\n      if (ph3 == 0) stage.template operator()<0>(it);\n      else if (ph3 == 1) stage.template operator()<1>(it);\n      else stage.template operator()<2>(it);\n    }\n    wg_wait<0>();\n    rel_sync();\n    if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);\n  } else {\n#define MOE_HOIST 1  // per-stage descriptor base and weight/scale base pointers (constant per-k-block offsets)\n  for (int it = 0; it < KS / KPS; ++it) {\n    uint8_t* st = ring + slot * SLOT;\n    const uint8_t* wbase = st + KPS * XB + woff;\n    const uint8_t* sbase = st + KPS * XB + soff;\n    const uint64_t dbase = desc_sw128(smem_u32(st));\n    if (!XPF && it > 0) {\n      mbar_wait(bars + 8 * slot, ph);\n      nwq = *reinterpret_cast<const uint4*>(wbase);\n      nsc = *reinterpret_cast<const uint2*>(sbase);\n    }\n#pragma unroll\n    for (int kk = 0; kk < KPS; ++kk) {\n      const uint4 wq = nwq;\n      const uint2 sc = nsc;\n      if (kk + 1 < KPS) {\n        if (MOE_HOIST) {\n          nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);\n          nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);\n        } else {\n          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);\n          nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * WBLK + soff);\n        }\n      } else if (XPF && it + 1 < KS / KPS) {\n        const int ns = slot + 1 == NSLOT ? 0 : slot + 1;\n        mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);\n        nwq = *reinterpret_cast<const uint4*>(ring + ns * SLOT + KPS * XB + woff);\n        nsc = *reinterpret_cast<const uint2*>(ring + ns * SLOT + KPS * XB + soff);\n      }\n\n      uint8_t* xs = st + kk * XB;\n      const uint64_t desc = MOE_HOIST ? dbase + (uint64_t)((kk * XB) >> 4) : desc_sw128(smem_u32(xs));\n      if constexpr (GROUP4) {\n        static_assert((NACC == 2 || NACC == 4) && !DEEP && !TRI && !MMA32, "Group2 pair pipeline assumptions");\n#pragma unroll\n        for (int pair = 0; pair < 2; ++pair) {\n#pragma unroll\n          for (int u = 0; u < 2; ++u) {\n            const int j = 2 * pair + u;\n            const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n            const uint32_t sw = j < 2 ? sc.x : sc.y;\n            if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j], m16, m64);\n          }\n          wg_fence();\n#pragma unroll\n          for (int u = 0; u < 2; ++u) {\n            const int j = 2 * pair + u;\n            wgmma_rs<N>(NACC == 4 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc)) : ((kk & 1) ? acc2 : acc), afrag[j], desc + 2 * j, 1);\n          }\n          wg_commit();\n          wg_wait<1>();\n          if (kk == 0 && pair == 0 && prev >= 0) {\n            rel_sync();\n            if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);\n          }\n        }\n      } else {\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3\n          if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);\n          wg_fence();\n          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);\n          wg_commit();\n          wg_wait<1>();\n          if (kk == 0 && j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }\n        }\n      }\n    }\n    prev = slot;\n    if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n  }\n  wg_wait<0>();\n  rel_sync();\n  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);\n  }  // !TRI\n  pre();  // moe16 (BIG): the next item\'s fetch, overlapping this item\'s epilogue\n  if (t_mid) {\n    unsigned long long t;\n    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n    *t_mid = t;\n  }\n  if constexpr (NACC > 3) {\n#pragma unroll\n    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);\n  } else if constexpr (NACC > 2) {\n#pragma unroll\n    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc2[i]) + acc3[i];\n  } else if constexpr (NACC > 1) {\n#pragma unroll\n    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];\n  }\n  item_epilogue<N, CB, EP_REMAT, MAT_SMALL>(p, acc, stg, 0, e, row0, ntile, GATED, done, pubq, nreal, t_mid);\n}\n\n#ifndef MX_RIDE\n#define MX_RIDE 1\n#endif\n#ifndef MX_RMAX\n#define MX_RMAX 32   // rider tiles: N <= MX_RMAX\n#endif\n#ifndef MX_HMIN\n#define MX_HMIN 256  // host tiles: N >= MX_HMIN (one k-block per stage)\n#endif\n#ifndef MX_RW\n#define MX_RW 32\n#endif\ntemplate <int N, int CB, bool EP_REMAT, bool MAT_SMALL>\nDEVI void consumer_combo(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,\n                         int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,\n                         volatile long long* pubq, int nreal, int re, int rrow0, int rntile, int* rdone, int rnreal,\n                         int rn) {\n  static_assert(N >= MX_HMIN, "combo shape");\n  constexpr int RN = MX_RW;\n  {\n    const int wq_ = (threadIdx.x - CB) >> 5;\n    volatile int* sx = reinterpret_cast<volatile int*>(ring - 1024 + 640 + 48 * wq_);\n    if ((threadIdx.x & 31) == 0) {\n      if (MX_STASH >= 1) {\n        sx[6] = re; sx[7] = rrow0; sx[8] = rntile; sx[9] = rnreal | (rn << 16);\n        sx[10] = (int)(reinterpret_cast<uintptr_t>(rdone) & 0xffffffffu); sx[11] = (int)(reinterpret_cast<uintptr_t>(rdone) >> 32);\n      }\n      if (MX_STASH >= 2) {\n        sx[0] = e; sx[1] = row0; sx[2] = ntile; sx[3] = nreal;\n        sx[4] = (int)(reinterpret_cast<uintptr_t>(done) & 0xffffffffu); sx[5] = (int)(reinterpret_cast<uintptr_t>(done) >> 32);\n      }\n    }\n    __syncwarp();\n  }\n  const uint32_t zz_ = 0u;\n  const uint32_t m16 = 16u + zz_, m64 = 64u + zz_;\n  const uint32_t rm16 = 16u, rm64 = 64u;  // rw: constants (the rider decode hides under the host anyway)\n  constexpr int XB = N * 128, RXB = RN * 128, WO = XB + RXB;\n  static_assert(WO + 2 * WBLK <= SLOT, "combo stage does not fit a ring slot");\n  const int ctid = threadIdx.x - CB;\n  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2;\n  float acc[128];\n  float racc[128];  // first RN / 2 live\n#pragma unroll\n  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < RN / 2; ++i) racc[i] = 0.f;\n  uint32_t afrag[2][4], rfrag[MX_ORD == 2 ? 4 : 2][4];\n  int prev = -1;\n  int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;\n  const int zx_ = (int)(p.mul16 ^ 16u);  // rw: a runtime zero (pins woff / soff in registers)\n#if MX_GK == 2\n  mbar_wait(bars + 8 * slot, ph);\n  if (t_mid) t_mid[1] = clock64();\n  uint32_t ag[2][2][4], rg[2][2][4];\n  for (int it = 0; it < KS; ++it) {\n    uint8_t* st = ring + slot * SLOT;\n    const uint8_t* wbase = st + WO + woff;\n    const uint8_t* sbase = st + WO + soff;\n    const uint64_t dbase = desc_sw128(smem_u32(st));\n    const uint64_t rdbase = dbase + (uint64_t)(XB >> 4);\n    if (it > 0) mbar_wait(bars + 8 * slot, ph);\n    const uint4 wq = *reinterpret_cast<const uint4*>(wbase);\n    const uint2 sc = *reinterpret_cast<const uint2*>(sbase);\n    const uint4 rwq = *reinterpret_cast<const uint4*>(wbase + WBLK);\n    const uint2 rsc = *reinterpret_cast<const uint2*>(sbase + WBLK);\n#pragma unroll\n    for (int pr = 0; pr < 2; ++pr) {\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        const int j = 2 * pr + u;\n        const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n        const uint32_t sw = pr == 0 ? sc.x : sc.y;\n        if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, u, m16), ag[pr][u], m16, m64); else convert8(q, scale_pair_sel(sw, u, m16), ag[pr][u], m16, m64);\n        const uint32_t rq = j == 0 ? rwq.x : j == 1 ? rwq.y : j == 2 ? rwq.z : rwq.w;\n        const uint32_t rsw = pr == 0 ? rsc.x : rsc.y;\n        convert8_reuse(rq, scale_pair_sel(rsw, u, rm16), rg[pr][u], rm16, rm64);\n      }\n      wg_fence();\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        const int j = 2 * pr + u;\n        wgmma_rs<N>(acc, ag[pr][u], dbase + 2 * j, 1);\n        wgmma_rs<RN>(racc, rg[pr][u], rdbase + 2 * j, 1);\n      }\n      wg_commit();\n      wg_wait<1>();\n      if (pr == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }\n    }\n    prev = slot;\n    if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n  }\n#elif MX_PIPE\n  mbar_wait(bars + 8 * slot, ph);\n  if (t_mid) t_mid[1] = clock64();\n  uint32_t cq, csw, crq, crsw;\n  {\n    const uint8_t* w0 = ring + slot * SLOT + WO + woff;\n    const uint8_t* s0 = ring + slot * SLOT + WO + soff;\n    cq = *reinterpret_cast<const uint32_t*>(w0);\n    csw = *reinterpret_cast<const uint32_t*>(s0);\n    crq = *reinterpret_cast<const uint32_t*>(w0 + WBLK);\n    crsw = *reinterpret_cast<const uint32_t*>(s0 + WBLK);\n  }\n  for (int it = 0; it < KS; ++it) {\n    uint8_t* st = ring + slot * SLOT;\n    const uint8_t* wbase = st + WO + woff;\n    const uint8_t* sbase = st + WO + soff;\n    const uint64_t dbase = desc_sw128(smem_u32(st));\n    const uint64_t rdbase = dbase + (uint64_t)(XB >> 4);\n    const int ns = slot + 1 == NSLOT ? 0 : slot + 1;\n    const uint32_t nph = slot + 1 == NSLOT ? ph ^ 1 : ph;\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(cq, scale_pair_sel(csw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(cq, scale_pair_sel(csw, j & 1, m16), afrag[j & 1], m16, m64);\n      convert8_reuse(crq, scale_pair_sel(crsw, j & 1, rm16), rfrag[j & 1], rm16, rm64);\n      wg_fence();\n      wgmma_rs<N>(acc, afrag[j & 1], dbase + 2 * j, 1);\n      wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, 1);\n      wg_commit();\n      if (j < 3) {\n        cq = *reinterpret_cast<const uint32_t*>(wbase + 4 * (j + 1));\n        csw = *reinterpret_cast<const uint32_t*>(sbase + 4 * ((j + 1) >> 1));\n        crq = *reinterpret_cast<const uint32_t*>(wbase + WBLK + 4 * (j + 1));\n        crsw = *reinterpret_cast<const uint32_t*>(sbase + WBLK + 4 * ((j + 1) >> 1));\n      } else if (it + 1 < KS) {\n        mbar_wait(bars + 8 * ns, nph);\n        const uint8_t* nw = ring + ns * SLOT + WO + woff;\n        const uint8_t* nsb = ring + ns * SLOT + WO + soff;\n        cq = *reinterpret_cast<const uint32_t*>(nw);\n        csw = *reinterpret_cast<const uint32_t*>(nsb);\n        crq = *reinterpret_cast<const uint32_t*>(nw + WBLK);\n        crsw = *reinterpret_cast<const uint32_t*>(nsb + WBLK);\n      }\n      wg_wait<1>();\n      if (j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }\n    }\n    prev = slot;\n    if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n  }\n#else\n  mbar_wait(bars + 8 * slot, ph);\n  if (t_mid) t_mid[1] = clock64();\n  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + WO + woff);\n  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + WO + soff);\n  for (int it = 0; it < KS; ++it) {\n    asm volatile("" : "+r"(woff), "+r"(soff));  // rw: pinned in registers\n    uint8_t* st = ring + slot * SLOT;\n    const uint8_t* wbase = st + WO + woff;\n    const uint8_t* sbase = st + WO + soff;\n    const uint64_t dbase = desc_sw128(smem_u32(st));\n    const uint64_t rdbase = dbase + (uint64_t)(XB >> 4);\n    if (it > 0) {\n      mbar_wait(bars + 8 * slot, ph);\n      if (MX_LDS1 < 2) {\n        nwq = *reinterpret_cast<const uint4*>(wbase);\n        nsc = *reinterpret_cast<const uint2*>(sbase);\n      }\n    }\n    const uint4 wq = nwq;\n    const uint2 sc = nsc;\n#if MX_LDS1 == 0\n    const uint4 rwq = *reinterpret_cast<const uint4*>(wbase + WBLK);\n    const uint2 rsc = *reinterpret_cast<const uint2*>(sbase + WBLK);\n#endif\n    auto rdec = [&](int j, uint32_t (&ra)[4]) {\n#if MX_LDS1 >= 1  // the rider\'s codes / scales one k16 at a time\n      const uint32_t rq = *reinterpret_cast<const uint32_t*>(wbase + WBLK + 4 * j);\n      const uint32_t rsw = *reinterpret_cast<const uint32_t*>(sbase + WBLK + 4 * (j >> 1));\n#else\n      const uint32_t rq = j == 0 ? rwq.x : j == 1 ? rwq.y : j == 2 ? rwq.z : rwq.w;\n      const uint32_t rsw = j < 2 ? rsc.x : rsc.y;\n#endif\n      convert8_reuse(rq, scale_pair_sel(rsw, j & 1, rm16), ra, rm16, rm64);\n    };\n    if constexpr (MX_ORD == 2) rdec(0, rfrag[0]);\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n#if MX_LDS1 >= 2  // the host\'s codes / scales one k16 at a time (fewer live registers)\n      const uint32_t q = *reinterpret_cast<const uint32_t*>(wbase + 4 * j);\n      const uint32_t sw = *reinterpret_cast<const uint32_t*>(sbase + 4 * (j >> 1));\n#else\n      const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n      const uint32_t sw = j < 2 ? sc.x : sc.y;\n#endif\n      if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);\n      if constexpr (MX_ORD == 0) {  // both decodes, then both wgmmas\n        rdec(j, rfrag[j & 1]);\n        wg_fence();\n        wgmma_rs<N>(acc, afrag[j & 1], dbase + 2 * j, 1);\n        wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, 1);\n      } else if constexpr (MX_ORD == 1) {  // the host\'s wgmma issues before the rider\'s decode\n        wg_fence();\n        wgmma_rs<N>(acc, afrag[j & 1], dbase + 2 * j, 1);\n        rdec(j, rfrag[j & 1]);\n        wg_fence();\n        wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, 1);\n      } else {  // the rider\'s A fragments were decoded one k16 ahead (4 buffers)\n        wg_fence();\n        wgmma_rs<N>(acc, afrag[j & 1], dbase + 2 * j, 1);\n        wgmma_rs<RN>(racc, rfrag[j], rdbase + 2 * j, 1);\n      }\n      wg_commit();\n      if constexpr (MX_ORD == 2) { if (j < 3) rdec(j + 1, rfrag[j + 1]); }\n      wg_wait<1>();\n      if (j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }\n    }\n    prev = slot;\n    if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n  }\n#endif\n  wg_wait<0>();\n  rel_sync();\n  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);\n  if (t_mid) t_mid[0] = clock64();\n  {\n    const int wq_ = (threadIdx.x - CB) >> 5;\n    const volatile int* sx = reinterpret_cast<const volatile int*>(ring - 1024 + 640 + 48 * wq_);\n    if (MX_STASH >= 1) {\n      re = sx[6]; rrow0 = sx[7]; rntile = sx[8]; rnreal = sx[9] & 0xffff; rn = sx[9] >> 16;\n      rdone = reinterpret_cast<int*>((uintptr_t)(uint32_t)sx[10] | ((uintptr_t)(uint32_t)sx[11] << 32));\n    }\n    if (MX_STASH >= 2) {\n      e = sx[0]; row0 = sx[1]; ntile = sx[2]; nreal = sx[3];\n      done = reinterpret_cast<int*>((uintptr_t)(uint32_t)sx[4] | ((uintptr_t)(uint32_t)sx[5] << 32));\n    }\n  }\n#if MX_RFIRST\n  item_epilogue<RN, CB, EP_REMAT, MAT_SMALL, false>(p, racc, stg, GATED ? 32768 : 34816, re, rrow0, rntile, GATED,\n                                                    rdone, pubq, rnreal, nullptr, rn);\n  item_epilogue<N, CB, EP_REMAT, MAT_SMALL, true>(p, acc, stg, 0, e, row0, ntile, GATED, done, pubq, nreal, t_mid);\n#else\n  item_epilogue<N, CB, EP_REMAT, MAT_SMALL>(p, acc, stg, 0, e, row0, ntile, GATED, done, pubq, nreal, t_mid);\n  item_epilogue<RN, CB, EP_REMAT, MAT_SMALL, true>(p, racc, stg, GATED ? 32768 : 34816, re, rrow0, rntile, GATED,\n                                                   rdone, pubq, rnreal, nullptr, rn);\n#endif\n}\n\ntemplate <bool GATED>\n__global__ void __launch_bounds__(384, 1) moe_gemm_persistent(Args p) {\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  const uint32_t raw = smem_u32(smem_raw);\n  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;\n  uint8_t* base = smem_raw + pad;\n  const uint32_t bars = smem_u32(base);  // full[NSLOT], empty[NSLOT], ifull[2], iempty[2]\n  const uint32_t ibar = bars + 16 * NSLOT;\n  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);\n  uint8_t* ring = base + 1024;\n  uint8_t* stg = ring + NSLOT * SLOT;\n  const int nitems = *p.ntiles * p.NT;\n  if (threadIdx.x == 0) {\n    for (int s = 0; s < NSLOT; ++s) {\n      mbar_init(bars + 8 * s, 1);\n      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);\n    }\n    for (int k = 0; k < 2; ++k) {\n      mbar_init(ibar + 8 * k, 1);\n      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  int slot = 0;\n  uint32_t ph = 0;\n  if (threadIdx.x < 128) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");\n    if (threadIdx.x == 0) {\n      int k = 0;\n      uint32_t iph = 0;\n      while (true) {\n        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);\n        const int item = atomicAdd(p.counter, 1);\n        iring[k] = item;\n        mbar_arrive(ibar + 8 * k);\n        if (item >= nitems) break;\n        const int tile = item / p.NT, ntile = item - tile * p.NT;\n        const int4 ti = p.tiles[tile];\n        const int e = ti.x, row0 = ti.y, n = ti.z;\n        const int kps = kps_for(n);\n        const uint32_t xb = n * 128;\n        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;\n        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;\n        for (int it = 0; it < KS / kps; ++it) {\n          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);\n          slot_proxy_fence();\n          const uint32_t full = bars + 8 * slot;\n          mbar_expect_tx(full, kps * (xb + WBLK));\n          const uint32_t dst = smem_u32(ring + slot * SLOT);\n          bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);\n          bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);\n          if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n        }\n        k ^= 1;\n        if (k == 0) iph ^= 1;\n      }\n    }\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");\n    int k = 0;\n    uint32_t iph = 0;\n    while (true) {\n      mbar_wait(ibar + 8 * k, iph);\n      const int item = iring[k];\n      named_bar_sync(1, 256);  // every consumer has read the item\n      if (MOE_ALLLANE_RELEASE || threadIdx.x == 128) mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read\n      if (item >= nitems) break;\n      k ^= 1;\n      if (k == 0) iph ^= 1;\n      const int tile = item / p.NT, ntile = item - tile * p.NT;\n      const int4 ti = p.tiles[tile];\n      const int e = ti.x, row0 = ti.y, n = ti.z;\n      switch (n) {\n        case 208: consumer_item<208>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;\n        case 32: consumer_item<32>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;\n        case 64: consumer_item<64>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;\n        case 128: consumer_item<128>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;\n        case 160: consumer_item<160>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;\n        case 192: consumer_item<192>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;\n        default: consumer_item<256>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;\n      }\n    }\n  }\n}\n\n#define WW_SCALE0 1\n#ifndef WW_BIGSTG\n#define WW_BIGSTG 0\n#endif\n\n#ifndef WW_XPF_MAX\n#define WW_XPF_MAX 0     // widths <= this load the next stage\'s weight codes one k-block ahead (cross-stage)\n#endif\n#ifndef WW_SLOT\n#define WW_SLOT SLOT     // kernel W\'s ring slot (wide stages only: 256 x 128 + 4608 <= 37888)\n#endif\ntemplate <int NN, bool CONV_REUSE>\nDEVI void ww_wide_loop(float (&acc)[128], uint8_t* ring, uint32_t bars, int& slot, uint32_t& ph, int woff, int soff, int lane,\n                       unsigned long long* t_mid, int zx = 0) {\n  constexpr int XB = NN * 128;\n  constexpr int RS_ = WW_SLOT;\n  constexpr bool XPF_ = NN <= WW_XPF_MAX;\n  static_assert(XB + WBLK <= WW_SLOT, "wide stage does not fit kernel W\'s slot");\n  const uint32_t m16 = 16u, m64 = 64u;\n#if !WW_SCALE0\n#pragma unroll\n  for (int i = 0; i < NN / 2; ++i) acc[i] = 0.f;\n#endif\n  uint32_t afrag[2][4];\n  int prev = -1;\n  mbar_wait(bars + 8 * slot, ph);\n  if (t_mid) t_mid[1] = clock64();\n  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * RS_ + XB + woff);\n  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * RS_ + XB + soff);\n  for (int it = 0; it < KS; ++it) {\n    asm volatile("" : "+r"(woff), "+r"(soff));  // rw: pinned in registers\n    uint8_t* st = ring + slot * RS_;\n    const uint8_t* wbase = st + XB + woff;\n    const uint8_t* sbase = st + XB + soff;\n    const uint64_t dbase = desc_sw128(smem_u32(st));\n    if (!XPF_ && it > 0) {\n      mbar_wait(bars + 8 * slot, ph);\n      nwq = *reinterpret_cast<const uint4*>(wbase);\n      nsc = *reinterpret_cast<const uint2*>(sbase);\n    }\n    const uint4 wq = nwq;\n    const uint2 sc = nsc;\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n      const uint32_t sw = j < 2 ? sc.x : sc.y;\n      if constexpr (CONV_REUSE) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);\n      wg_fence();\n      wgmma_rs<NN>(acc, afrag[j & 1], dbase + 2 * j, WW_SCALE0 ? (j > 0 || it > 0) : 1);\n      wg_commit();\n      if (XPF_ && j == 2 && it + 1 < KS) {  // ww xpf: the next stage\'s codes while k16 steps 1, 2 run (X and codes share\n        const int ns = slot + 1 == NSLOT ? 0 : slot + 1;  // one full barrier)\n        mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);\n        nwq = *reinterpret_cast<const uint4*>(ring + ns * RS_ + XB + woff);\n        nsc = *reinterpret_cast<const uint2*>(ring + ns * RS_ + XB + soff);\n      }\n      wg_wait<1>();\n      if (j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }\n    }\n    prev = slot;\n    if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n  }\n  wg_wait<0>();\n  rel_sync();\n  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);\n}\ntemplate <int CB, bool EP_REMAT, bool MAT_SMALL, int FINE>\nDEVI void consumer_item_wide(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,\n                             int e, int row0, int ntile, bool GATED, int N, int* done, unsigned long long* t_mid,\n                             volatile long long* pubq, int nreal) {\n  const int ctid = threadIdx.x - CB;\n  const int wg = ctid >> 7;\n  const int w = (ctid >> 5) & 3;\n  const int lane = ctid & 31;\n  const int g = lane >> 2;\n  float acc[128];\n  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;\n  constexpr bool CR = MAT_SMALL || EP_REMAT;\n  if (FINE == 0 || N == 256) ww_wide_loop<256, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid);\n  else if (N == 224) ww_wide_loop<224, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid);\n  else if (N == 208) ww_wide_loop<208, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid);\n  else if (N == 192) ww_wide_loop<192, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid);\n  else ww_wide_loop<160, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid);\n  if (t_mid) t_mid[0] = clock64();\n  const float cs = p.gscale[e] * 128.f;\n  if (ctid == 0) wait_staging_free(pubq);\n  named_bar_sync(1, 256);  // previous item\'s copy-out is done with the staging buffer\n  if (t_mid) t_mid[2] = clock64();\n  if (GATED) {\n    const int q = wg * 4 + w;\n    const int n32 = N >> 5;\n#pragma unroll\n    for (int j4 = 0; j4 < 8; ++j4) {\n      if (j4 < n32) {\n        uint32_t r[4];\n#pragma unroll\n        for (int u = 0; u < 4; ++u) {\n          const int jj = 4 * j4 + u;\n          const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);\n          const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);\n          r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));\n        }\n        const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;\n        const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n      }\n    }\n    if (FINE != 0 && N == 208) {  // 208 = 6 x 32 + 16: the last 16 tokens (accumulator groups 24, 25)\n      uint32_t r[2];\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        const int jj = 24 + u;\n        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);\n        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);\n        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));\n      }\n      const int rr = lane & 7, tokr = 192 + (lane & 15);\n      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));\n      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"\n                   :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");\n    }\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    named_bar_sync(1, 256);\n    if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);\n  } else {\n    uint32_t ep_tid;\n    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid) :: "memory");\n    const int ep_ctid = (int)ep_tid - CB;\n    const int ep_q = ep_ctid >> 5;\n    const int ep_lane = ep_ctid & 31;\n#pragma unroll\n    for (int j2 = 0; j2 < 8; ++j2) {\n      uint32_t r[4];\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        const int ai = 4 * (2 * j2 + u);\n        r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));\n        r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));\n      }\n      const int m = ep_lane >> 3, rr = ep_lane & 7;\n      const int tl = 8 * (2 * j2 + (m >> 1)) + rr;\n      const uint32_t addr = smem_u32(stg + tl * 272 + (ep_q * 16 + 8 * (m & 1)) * 2);\n      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n    }\n#if !WW_BIGSTG\n    named_bar_sync(1, 256);\n    for (int i = ctid; i < 128 * 16; i += 256) {\n      const int tl = i >> 4, c = i & 15;\n      *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tl) * 4096 + ntile * 128) * 2 + c * 16) =\n          *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);\n    }\n    named_bar_sync(1, 256);\n    constexpr int H1 = 0;  // half 1 reuses staging rows 0..\n#else\n    constexpr int H1 = 128;  // ww bigstg: half 1 in staging rows 128.. (the staging holds all 256 rows)\n#endif\n    const int nj2 = (N - 128) >> 4;  // half 1: 2, 4, 5, 6 or 8 groups of 16 tokens\n#pragma unroll\n    for (int j2 = 0; j2 < 8; ++j2) {\n      if (j2 < nj2) {\n        uint32_t r[4];\n#pragma unroll\n        for (int u = 0; u < 2; ++u) {\n          const int ai = 4 * (2 * j2 + u + 16);\n          r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));\n          r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));\n        }\n        const int m = ep_lane >> 3, rr = ep_lane & 7;\n        const int tl = H1 + 8 * (2 * j2 + (m >> 1)) + rr;\n        const uint32_t addr = smem_u32(stg + tl * 272 + (ep_q * 16 + 8 * (m & 1)) * 2);\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n      }\n    }\n    named_bar_sync(1, 256);\n    if (ctid == 0) {\n      if (H1) enqueue_out(pubq, p.out + ((size_t)row0 * 4096 + ntile * 128) * 2, done, 1, N, row0, nreal);\n      else enqueue_out(pubq, p.out + ((size_t)(row0 + 128) * 4096 + ntile * 128) * 2, done, 1, N - 128, row0, nreal);\n    }\n  }\n}\n\ntemplate <int CB, bool EP_REMAT, bool MAT_SMALL, int FINE, int YL = 0>\nDEVI void rw_consumer_w(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,\n                        int e, int row0, int ntile, bool GATED, int N, int* done, unsigned long long* t_mid,\n                        volatile long long* pubq, int nreal, bool RIDE_, int re, int rrow0, int rntile, int* rdone,\n                        int rnreal, int rn, uint32_t mq_bar = 0, uint32_t mq_par = 0, const volatile int* mq_ir = nullptr,\n                        int mq_nitems = 0) {\n  constexpr int RN = MX_RW;\n  constexpr bool CR = MAT_SMALL || EP_REMAT;\n  const int ctid = threadIdx.x - CB;\n  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2;\n  float acc[128];\n  if (RIDE_) {\n    {\n      const int wq_ = (threadIdx.x - CB) >> 5;\n      volatile int* sx = reinterpret_cast<volatile int*>(ring - 1024 + 640 + 48 * wq_);\n      if ((threadIdx.x & 31) == 0) {\n        if (MX_STASH >= 1) {\n          sx[6] = re; sx[7] = rrow0; sx[8] = rntile; sx[9] = rnreal | (rn << 16);\n          sx[10] = (int)(reinterpret_cast<uintptr_t>(rdone) & 0xffffffffu); sx[11] = (int)(reinterpret_cast<uintptr_t>(rdone) >> 32);\n        }\n        if (MX_STASH >= 2) {\n          sx[0] = e; sx[1] = row0; sx[2] = ntile; sx[3] = nreal;\n          sx[4] = (int)(reinterpret_cast<uintptr_t>(done) & 0xffffffffu); sx[5] = (int)(reinterpret_cast<uintptr_t>(done) >> 32);\n        }\n      }\n      __syncwarp();\n    }\n    const uint32_t zz_ = 0u;\n    const uint32_t m16 = 16u + zz_, m64 = 64u + zz_;\n    const uint32_t rm16 = 16u, rm64 = 64u;\n    constexpr int XB = 256 * 128, RXB = RN * 128, WO = XB + RXB;\n    static_assert(WO + 2 * WBLK <= SLOT, "combo stage does not fit a ring slot");\n    float racc[128];  // first RN / 2 live\n    uint32_t afrag[2][4], rfrag[2][4];\n    int prev = -1;\n    int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;\n    const int zx_ = (int)(p.mul16 ^ 16u);  // rw: a runtime zero (pins woff / soff in registers)\n    mbar_wait(bars + 8 * slot, ph);\n    if (t_mid) t_mid[1] = clock64();\n    uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + WO + woff);\n    uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + WO + soff);\n    for (int it = 0; it < KS; ++it) {\n      asm volatile("" : "+r"(woff), "+r"(soff));  // rw: pinned in registers\n      uint8_t* st = ring + slot * SLOT;\n      const uint8_t* wbase = st + WO + woff;\n      const uint8_t* sbase = st + WO + soff;\n      const uint64_t dbase = desc_sw128(smem_u32(st));\n      const uint64_t rdbase = dbase + (uint64_t)(XB >> 4);\n      if (it > 0) {\n        mbar_wait(bars + 8 * slot, ph);\n        if (MX_LDS1 < 2) {\n          nwq = *reinterpret_cast<const uint4*>(wbase);\n          nsc = *reinterpret_cast<const uint2*>(sbase);\n        }\n      }\n      const uint4 wq = nwq;\n      const uint2 sc = nsc;\n#if MX_LDS1 == 0\n      const uint4 rwq = *reinterpret_cast<const uint4*>(wbase + WBLK);\n      const uint2 rsc = *reinterpret_cast<const uint2*>(sbase + WBLK);\n#endif\n      auto rdec = [&](int j, uint32_t (&ra)[4]) {\n#if MX_LDS1 >= 1  // the rider\'s codes / scales one k16 at a time\n        const uint32_t rq = *reinterpret_cast<const uint32_t*>(wbase + WBLK + 4 * j);\n        const uint32_t rsw = *reinterpret_cast<const uint32_t*>(sbase + WBLK + 4 * (j >> 1));\n#else\n        const uint32_t rq = j == 0 ? rwq.x : j == 1 ? rwq.y : j == 2 ? rwq.z : rwq.w;\n        const uint32_t rsw = j < 2 ? rsc.x : rsc.y;\n#endif\n        convert8_reuse(rq, scale_pair_sel(rsw, j & 1, rm16), ra, rm16, rm64);\n      };\n      if constexpr (MX_ORD == 2) rdec(0, rfrag[0]);\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n#if MX_LDS1 >= 2  // the host\'s codes / scales one k16 at a time (fewer live registers)\n        const uint32_t q = *reinterpret_cast<const uint32_t*>(wbase + 4 * j);\n        const uint32_t sw = *reinterpret_cast<const uint32_t*>(sbase + 4 * (j >> 1));\n#else\n        const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;\n        const uint32_t sw = j < 2 ? sc.x : sc.y;\n#endif\n        if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);\n        if constexpr (MX_ORD == 0) {  // both decodes, then both wgmmas\n          rdec(j, rfrag[j & 1]);\n          wg_fence();\n          wgmma_rs<256>(acc, afrag[j & 1], dbase + 2 * j, (j > 0 || it > 0));\n          if constexpr (PF4_RG != 0) { wg_commit(); wg_fence(); }  // PF4_RG: the rider in its own group\n          wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, (j > 0 || it > 0));\n        } else if constexpr (MX_ORD == 1) {  // the host\'s wgmma issues before the rider\'s decode\n          wg_fence();\n          wgmma_rs<256>(acc, afrag[j & 1], dbase + 2 * j, (j > 0 || it > 0));\n          rdec(j, rfrag[j & 1]);\n          wg_fence();\n          wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, (j > 0 || it > 0));\n        } else {  // the rider\'s A fragments were decoded one k16 ahead (4 buffers)\n          wg_fence();\n          wgmma_rs<256>(acc, afrag[j & 1], dbase + 2 * j, (j > 0 || it > 0));\n          wgmma_rs<RN>(racc, rfrag[j], rdbase + 2 * j, (j > 0 || it > 0));\n        }\n        wg_commit();\n        if constexpr (MX_ORD == 2) { if (j < 3) rdec(j + 1, rfrag[j + 1]); }\n        wg_wait<PF4_RG != 0 ? 2 : 1>();\n        if (j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }\n      }\n      prev = slot;\n      if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n    }\n    wg_wait<0>();\n    rel_sync();\n    if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);\n    {\n      const int wq_ = (threadIdx.x - CB) >> 5;\n      const volatile int* sx = reinterpret_cast<const volatile int*>(ring - 1024 + 640 + 48 * wq_);\n      if (MX_STASH >= 1) {\n        re = sx[6]; rrow0 = sx[7]; rntile = sx[8]; rnreal = sx[9] & 0xffff; rn = sx[9] >> 16;\n        rdone = reinterpret_cast<int*>((uintptr_t)(uint32_t)sx[10] | ((uintptr_t)(uint32_t)sx[11] << 32));\n      }\n      if (MX_STASH >= 2) {\n        e = sx[0]; row0 = sx[1]; ntile = sx[2]; nreal = sx[3];\n        done = reinterpret_cast<int*>((uintptr_t)(uint32_t)sx[4] | ((uintptr_t)(uint32_t)sx[5] << 32));\n      }\n    }\n    item_epilogue<RN, CB, EP_REMAT, MAT_SMALL, false>(p, racc, stg, GATED ? 32768 : 34816, re, rrow0, rntile, GATED,\n                                                      rdone, pubq, rnreal, nullptr, rn);\n    N = 256;\n  } else {\n    const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;\n    const int zw_ = (int)(p.mul16 ^ 16u);\n    if (FINE == 0 || N == 256) ww_wide_loop<256, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);\n    else if (N == 224) ww_wide_loop<224, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);\n    else if (N == 208) ww_wide_loop<208, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);\n    else if (N == 192) ww_wide_loop<192, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);\n    else ww_wide_loop<160, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);\n    (void)zw_;\n  }\n  if (t_mid) t_mid[0] = clock64();\n  const float cs = p.gscale[e] * 128.f;\n  if (!RIDE_) {  // (a combo\'s rider epilogue already waited for the staging buffer)\n    if (ctid == 0) wait_staging_free(pubq);\n    named_bar_sync(1, 256);  // previous item\'s copy-out is done with the staging buffer\n  }\n  if (t_mid) t_mid[2] = clock64();\n  if (GATED) {\n    const int q = wg * 4 + w;\n    const int n32 = N >> 5;\n#pragma unroll\n    for (int j4 = 0; j4 < 8; ++j4) {\n      if (j4 < n32) {\n        uint32_t r[4];\n#pragma unroll\n        for (int u = 0; u < 4; ++u) {\n          const int jj = 4 * j4 + u;\n          const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);\n          const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);\n          r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));\n        }\n        const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;\n        const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n      }\n    }\n    if (FINE != 0 && N == 208) {  // 208 = 6 x 32 + 16: the last 16 tokens (accumulator groups 24, 25)\n      uint32_t r[2];\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        const int jj = 24 + u;\n        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);\n        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);\n        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));\n      }\n      const int rr = lane & 7, tokr = 192 + (lane & 15);\n      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));\n      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"\n                   :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");\n    }\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    named_bar_sync(1, 256);\n    if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);\n  } else {\n    uint32_t ep_tid;\n    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid) :: "memory");\n    const int ep_ctid = (int)ep_tid - CB;\n    const int ep_q = ep_ctid >> 5;\n    const int ep_lane = ep_ctid & 31;\n#pragma unroll\n    for (int j2 = 0; j2 < 8; ++j2) {\n      uint32_t r[4];\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        const int ai = 4 * (2 * j2 + u);\n        r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));\n        r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));\n      }\n      const int m = ep_lane >> 3, rr = ep_lane & 7;\n      const int tl = 8 * (2 * j2 + (m >> 1)) + rr;\n      const uint32_t addr = smem_u32(stg + tl * 272 + (ep_q * 16 + 8 * (m & 1)) * 2);\n      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n    }\n#if !WW_BIGSTG\n    named_bar_sync(1, 256);\n    const uint64_t pol_ = YL != 0 ? pol_last() : 0ull;\n#pragma unroll 4\n    for (int i = ctid; i < 128 * 16; i += 256) {\n      const int tl = i >> 4, c = i & 15;\n      if constexpr (YL != 0) st_v4_last(p.out + ((size_t)(row0 + tl) * 4096 + ntile * 128) * 2 + c * 16,\n          *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16), pol_);  // m3k: y stays in L2 for the combine\n      else *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tl) * 4096 + ntile * 128) * 2 + c * 16) =\n          *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);\n    }\n    named_bar_sync(1, 256);\n    constexpr int H1 = 0;  // half 1 reuses staging rows 0..\n#else\n    constexpr int H1 = 128;  // ww bigstg: half 1 in staging rows 128.. (the staging holds all 256 rows)\n#endif\n    const int nj2 = (N - 128) >> 4;  // half 1: 2, 4, 5, 6 or 8 groups of 16 tokens\n#pragma unroll\n    for (int j2 = 0; j2 < 8; ++j2) {\n      if (j2 < nj2) {\n        uint32_t r[4];\n#pragma unroll\n        for (int u = 0; u < 2; ++u) {\n          const int ai = 4 * (2 * j2 + u + 16);\n          r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));\n          r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));\n        }\n        const int m = ep_lane >> 3, rr = ep_lane & 7;\n        const int tl = H1 + 8 * (2 * j2 + (m >> 1)) + rr;\n        const uint32_t addr = smem_u32(stg + tl * 272 + (ep_q * 16 + 8 * (m & 1)) * 2);\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),\n                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n      }\n    }\n    volatile int* mq_flag = reinterpret_cast<volatile int*>(pubq) - 1;  // base + 252\n    if constexpr (YL != 0) {\n      if (ctid == 0) *mq_flag = (mq_ir != nullptr && mq_mbar_test(mq_bar, mq_par) && *mq_ir >= mq_nitems) ? 1 : 0;\n    }\n    named_bar_sync(1, 256);\n    if (YL != 0 && !H1 && *mq_flag) {  // mq: the CTA\'s last item: the consumers copy half 1 (no publisher drain before the CTA exits)\n      const uint64_t pol_ = YL != 0 ? pol_last() : 0ull;\n#pragma unroll 4\n      for (int i = ctid; i < (N - 128) * 16; i += 256) {\n        const int tl = i >> 4, c = i & 15;\n        if constexpr (YL != 0) st_v4_last(p.out + ((size_t)(row0 + 128 + tl) * 4096 + ntile * 128) * 2 + c * 16,\n            *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16), pol_);\n        else *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =\n            *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);\n      }\n    } else if (ctid == 0) {\n      if (H1) enqueue_out(pubq, p.out + ((size_t)row0 * 4096 + ntile * 128) * 2, done, 1, N, row0, nreal);\n      else enqueue_out(pubq, p.out + ((size_t)(row0 + 128) * 4096 + ntile * 128) * 2, done, 1, N - 128, row0, nreal);\n    }\n  }\n}\n\nstruct FusedArgs {\n  Args g1, g2;     // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)\n  int* done;       // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)\n  unsigned long long* dbg;  // optional per-item timeline: [item][start ns, end ns, smid, cta] (nullptr: off)\n  int flags;       // bit 8: fine remainder tiles (FINE instantiation); experiments: bit 0 = load X only for an item\'s first stage, bit 1 = same for W\n  int* cit;        // [max tiles] GEMM2 n-tiles finished per tile\n  int* qctl;       // [0] queue head (pops), [1] queue tail (pushes), [2] error flag (a spin limit hit)\n  int* tok_left;   // [T] local routes of each token not yet finished\n  int* cq;         // [T] combine queue: token + 1 (0: not yet written)\n  const int* row_tok;  // [rows] token of each routed row\n  const int* rrow; const int* lid; const float* topw; const __nv_bfloat16* pw;  // the combine\'s inputs\n  __nv_bfloat16* out;  // [T, 4096] combined expert output\n  int T;\n  const int* pg_slots; const int* pg_offsets; int pg_kmax; const uint8_t* pg_tail;\n};\n\n#define MOE_FINE_NOINLINE 0  // 1: the extra widths as separate functions -> ptxas C7510 (wgmma pipeline crossing a call): whole kernel serialized\ntemplate <int N>\n__noinline__ __device__ void consumer_item_ni(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,\n                                              int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,\n                                              volatile long long* pubq, int nreal = 256) {\n  consumer_item<N>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED, done, t_mid, pubq, nreal);\n}\n\n#define MOE_CIT 0  // combine in the tail (Oct 26: measured 2.5-3x slower than the combine kernel; TRICKS 5.16): compiled out\n#define CIT_BACKOFF_NS 500\n#define CIT_SPIN_NS 200000000ull  // 200 ms: a queue slot never written sets the error flag (fa.qctl[2]) instead of hanging\n__noinline__ __device__ void cit_release(const int* row_tok, int* tok_left, int* qctl, int* cq, int r0, int nreal, int lane) {\n  int t[8], prev[8];\n#pragma unroll\n  for (int u = 0; u < 8; ++u) {\n    const int lr = lane + 32 * u;\n    t[u] = lr < nreal ? row_tok[r0 + lr] : -1;\n  }\n#pragma unroll\n  for (int u = 0; u < 8; ++u) prev[u] = t[u] >= 0 ? atomicAdd(tok_left + t[u], -1) : 0;\n  bool any = false;\n#pragma unroll\n  for (int u = 0; u < 8; ++u) any |= prev[u] == 1;\n  if (any) {\n    asm volatile("fence.acq_rel.gpu;" ::: "memory");\n#pragma unroll\n    for (int u = 0; u < 8; ++u) {\n      if (prev[u] == 1) {\n        const int i = atomicAdd(qctl + 1, 1);\n        asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(t[u] + 1) : "memory");\n      }\n    }\n  }\n}\nDEVI void cit_combine(const FusedArgs& fa, int ctid, uint8_t* base) {\n  volatile int* slot = reinterpret_cast<volatile int*>(base + 768);  // [8]\n  const int lane = ctid & 31, warp = ctid >> 5;\n  if (lane == 0) slot[warp] = 0;\n  named_bar_sync(1, 256);\n  if (warp == 0) {\n    if (lane == 0) {\n      unsigned long long t0, now;\n      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));\n      bool done = false;\n      while (!done) {\n        bool idle = true;\n        for (int w = 1; w < 8 && !done; ++w) {\n          if (slot[w] != 0) continue;\n          int head, tail;\n          asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(head) : "l"(fa.qctl) : "memory");\n          if (head >= fa.T) { done = true; break; }\n          asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(tail) : "l"(fa.qctl + 1) : "memory");\n          if (tail <= head) break;\n          const int idx = atomicAdd(fa.qctl, 1);\n          if (idx >= fa.T) { done = true; break; }\n          int v;\n          while (true) {\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.cq + idx) : "memory");\n            if (v != 0) break;\n            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));\n            if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }\n            __nanosleep(100);\n          }\n          if (v != 0)  // release (CTA scope): the combining warp\'s acquire of the slot orders its row loads after ours\n            asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(slot + w))), "r"(v) : "memory");\n          idle = false;\n        }\n        if (done) break;\n        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));\n        if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }\n        if (idle) __nanosleep(CIT_BACKOFF_NS);\n      }\n      for (int w = 1; w < 8; ++w) {  // done: each warp gets -1 once its slot is free\n        while (slot[w] != 0) __nanosleep(64);\n        slot[w] = -1;\n      }\n    }\n    __syncwarp();\n    return;\n  }\n  while (true) {\n    int v = 0;\n    if (lane == 0) {\n      while (true) {\n        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32((const void*)(slot + warp))) : "memory");\n        if (v != 0) break;\n        __nanosleep(32);\n      }\n    }\n    v = __shfl_sync(0xffffffffu, v, 0);\n    if (v < 0) break;\n    __syncwarp();\n    const int tok = v - 1;\n    int rows[8], nl = 0;\n    float wts[8];\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      const int l = fa.lid[tok * 8 + k];\n      rows[k] = -1;\n      wts[k] = 0.f;\n      if (l >= 0) {\n        rows[k] = fa.rrow[tok * 8 + k];\n        wts[k] = fa.topw[tok * 8 + k];\n        ++nl;\n      }\n    }\n    float sc[8];\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      sc[k] = 0.f;\n      if (rows[k] >= 0) {\n        const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)rows[k] * 4096 + lane * 8;\n        uint4 q[16];\n#pragma unroll\n        for (int j = 0; j < 16; ++j) asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q[j].x), "=r"(q[j].y), "=r"(q[j].z), "=r"(q[j].w) : "l"(src + 256 * j) : "memory");\n        float ss = 0.f;\n#pragma unroll\n        for (int j = 0; j < 16; ++j) {\n          const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q[j]);\n          const float4 g0 = g1p4(fa.pw + lane * 8 + 256 * j), g1 = g1p4(fa.pw + lane * 8 + 256 * j + 4);\n          const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};\n#pragma unroll\n          for (int i = 0; i < 4; ++i) {\n            const float2 f = __bfloat1622float2(h[i]);\n            const float a = f.x * gv[2 * i], b = f.y * gv[2 * i + 1];\n            ss += a * a + b * b;\n          }\n        }\n#pragma unroll\n        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n        sc[k] = rsqrtf(ss / 4096.f + 1e-8f) * wts[k];\n      }\n    }\n    (void)nl;\n#pragma unroll 4\n    for (int j = 0; j < 16; ++j) {\n      const float4 g0 = g1p4(fa.pw + lane * 8 + 256 * j), g1 = g1p4(fa.pw + lane * 8 + 256 * j + 4);\n      const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};\n      float acc[8];\n#pragma unroll\n      for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n      for (int k = 0; k < 8; ++k) {\n        if (rows[k] >= 0) {\n          uint4 q;\n          asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)\n                       : "l"(reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)rows[k] * 4096 + lane * 8 + 256 * j) : "memory");\n          const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);\n#pragma unroll\n          for (int i = 0; i < 4; ++i) {\n            const float2 f = __bfloat1622float2(h[i]);\n            acc[2 * i] += (f.x * gv[2 * i]) * sc[k];\n            acc[2 * i + 1] += (f.y * gv[2 * i + 1]) * sc[k];\n          }\n        }\n      }\n      uint4 o;\n      __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&o);\n#pragma unroll\n      for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n      *reinterpret_cast<uint4*>(fa.out + (size_t)tok * 4096 + lane * 8 + 256 * j) = o;\n    }\n    __syncwarp();\n    if (lane == 0) slot[warp] = 0;\n  }\n}\n\n\nstruct RideInfo { int nW, rb, nRide, nH; };\nDEVI RideInfo ride_info(const int4* tiles, int nt, bool pre = false, int z0 = 0) {\n  int nW = 0, nE = 0, nH = 0;\n  const int lane = threadIdx.x & 31;\n  for (int b = 0; b < nt; b += 32) {\n    const int i = b + lane;\n    const int z = i < nt ? ((pre && b == 0) ? z0 : tiles[i].z) : 0;\n    nW += __popc(__ballot_sync(0xffffffffu, z >= 160));\n    nH += __popc(__ballot_sync(0xffffffffu, z >= MX_HMIN));\n    nE += __popc(__ballot_sync(0xffffffffu, z > 0 && z <= MX_RMAX));\n  }\n  RideInfo r;\n  r.nW = nW;\n  r.nH = nH;\n  r.nRide = min(nH, nE);\n  r.rb = nt - nE;\n  return r;\n}\n#if MX_ORDER == 1\nDEVI void unit_of(int u, int nt, const RideInfo& ri, bool& second, int& tile, int& ntile, int& rtile, int& rntile) {\n  const int nW = ri.nW, nS = nt - nW - ri.nRide;\n  int v = u, per = 64;\n  second = false;\n  if (u >= (nW + nS) * 64) { second = true; v = u - (nW + nS) * 64; per = 32; }\n  if (v < nW * per) {\n    if (!second && v < nW * 32) { tile = (v / 8) % nW; ntile = (v / (nW * 8)) * 8 + v % 8; }\n    else if (!second) { const int r = v - nW * 32; tile = r / 32; ntile = 32 + r % 32; }\n    else { tile = v / 32; ntile = v % 32; }\n  } else {\n    const int w = v - nW * per;\n    int s2;\n    if (!second && nS > 0 && w < nS * 32) { s2 = (w / 8) % nS; ntile = (w / (nS * 8)) * 8 + w % 8; }\n    else if (!second) { const int r = w - nS * 32; s2 = r / 32; ntile = 32 + r % 32; }\n    else { s2 = w / 32; ntile = w % 32; }\n    tile = s2 < ri.rb - nW ? nW + s2 : nW + s2 + ri.nRide;\n  }\n  rtile = tile < ri.nRide ? ri.rb + tile : -1;\n  rntile = ntile;\n}\n#else\nDEVI void unit_of(int u, int nt, const RideInfo& ri, bool& second, int& tile, int& ntile, int& rtile, int& rntile) {\n  const int nt2 = nt - ri.nRide;\n  int t2;\n  if (u < nt2 * 64) {\n    second = false;\n    if (u < nt2 * 32) { t2 = (u / 8) % nt2; ntile = (u / (nt2 * 8)) * 8 + u % 8; }\n    else { const int r = u - nt2 * 32; t2 = r / 32; ntile = 32 + r % 32; }\n  } else {\n    second = true;\n    const int v = u - nt2 * 64;\n    t2 = v / 32; ntile = v % 32;\n  }\n  tile = t2 < ri.rb ? t2 : t2 + ri.nRide;\n  rtile = tile < ri.nRide ? ri.rb + tile : -1;\n  rntile = ntile;\n}\n#endif\n\n#ifndef MOE_N_THREADS\n#define MOE_N_THREADS MOE_FUSED_THREADS  // kernel N\'s block size (mn: a 3-4 consumer-WG kernel N plugs in here)\n#endif\nDEVI int part_tiles(int PART_, int nt, const RideInfo& ri) {\n  return PART_ == 1 ? ri.nW : (PART_ == 2 ? nt - ri.nW - ri.nRide : nt - ri.nRide);\n}\n#ifndef MX_CONC\n#define MX_CONC 0\n#endif\n#ifndef MX_WBIAS\n#define MX_WBIAS 2     // extra W CTAs (W cannot grow later; N takes every SM a W CTA leaves)\n#endif\n#ifndef MX_COMBO_US\n#define MX_COMBO_US 11.f  // a rider\'s cost to its host (us), measured in W\n#endif\nDEVI float item_us(int z) {  // per-item SM time (us, gate / down average) at T~753, from s_b\'s item traces\n  if (z >= 160) return 0.155f * z + 1.5f;\n  return z <= 8 ? 10.2f : z <= 16 ? 10.9f : z <= 32 ? 12.0f : z <= 64 ? 16.6f : z <= 96 ? 19.7f : 22.5f;\n}\nDEVI int w_grid(const int4* tiles, int nt, const RideInfo& ri, int G) {\n  const int lane = threadIdx.x & 31;\n  float cw = 0.f, cn = 0.f;\n  for (int i = lane; i < nt; i += 32) {\n    const int z = tiles[i].z;\n    if (i < ri.nW) cw += item_us(z) + (i < ri.nRide ? MX_COMBO_US : 0.f);\n    else if (i < ri.rb || i >= ri.rb + ri.nRide) cn += item_us(z);\n  }\n#pragma unroll\n  for (int o = 16; o > 0; o >>= 1) {\n    cw += __shfl_xor_sync(0xffffffffu, cw, o);\n    cn += __shfl_xor_sync(0xffffffffu, cn, o);\n  }\n  if (cn <= 0.f) return G;\n  const int g = (int)ceilf((float)G * cw / (cw + cn)) + MX_WBIAS;\n  return g < 1 ? 1 : (g > G ? G : g);\n}\ntemplate <int PART_>\nDEVI void part_unit(int u, int nt, const RideInfo& ri, bool& second, int& tile, int& ntile, int& rtile, int& rntile) {\n  if constexpr (PART_ == 0) {\n    unit_of(u, nt, ri, second, tile, ntile, rtile, rntile);\n  } else {\n    const int m = part_tiles(PART_, nt, ri);\n    int t2;\n    if (u < m * 64) {\n      second = false;\n      if (PART_ != 0) { t2 = u >> 6; ntile = u & 63; }  // rw/ww: W (and N) tile-major (GEMM1 NT = 64)\n      else if (u < m * 32) { t2 = (u / 8) % m; ntile = (u / (m * 8)) * 8 + u % 8; }\n      else { const int r = u - m * 32; t2 = r / 32; ntile = 32 + r % 32; }\n    } else {\n      second = true;\n      const int v = u - m * 64;\n      t2 = v / 32; ntile = v % 32;\n    }\n    if constexpr (PART_ == 1) {\n      tile = t2;\n      rtile = tile < ri.nRide ? ri.rb + tile : -1;\n    } else {\n      tile = t2 < ri.rb - ri.nW ? ri.nW + t2 : ri.nW + t2 + ri.nRide;\n      rtile = -1;\n    }\n    rntile = ntile;\n  }\n}\n#define RW_WAITMODE 0\n\nDEVI bool rw_elect() {\n  uint32_t r;\n  asm volatile("{\\n.reg .pred P;\\nelect.sync _|P, 0xffffffff;\\nselp.u32 %0, 1, 0, P;\\n}\\n" : "=r"(r));\n  return r != 0;\n}\n#ifndef RW_WAITMODE\n#define RW_WAITMODE 0  // 0: every lane polls (vote exit); 1: + nanosleep between polls; 2: lane 0 waits, the warp syncs\n#endif\nDEVI void rw_wait_l0(uint32_t bar, uint32_t parity) {  // lane 0 waits (try_wait suspends), the warp re-converges\n  if ((threadIdx.x & 31) == 0) mbar_wait(bar, parity);\n  __syncwarp();\n}\nDEVI void rw_wait_all(uint32_t bar, uint32_t parity) {  // warp-uniform exit: the warp stays provably converged\n  if (RW_WAITMODE == 2) {\n    if ((threadIdx.x & 31) == 0) mbar_wait(bar, parity);\n    __syncwarp();\n    return;\n  }\n  while (true) {\n    uint32_t ok;\n    asm volatile("{\\n.reg .pred P1;\\nmbarrier.try_wait.parity.shared.b64 P1, [%1], %2;\\nselp.u32 %0, 1, 0, P1;\\n}\\n"\n                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n    if (__all_sync(0xffffffffu, ok != 0)) break;\n    if (RW_WAITMODE == 1) __nanosleep(32);\n  }\n}\nDEVI uint32_t rw_uni(uint32_t v) { return __reduce_max_sync(0xffffffffu, v); }\nDEVI const uint8_t* rw_unip(const uint8_t* p) {\n  const uint64_t x = reinterpret_cast<uint64_t>(p);\n  const uint32_t lo = rw_uni((uint32_t)x), hi = rw_uni((uint32_t)(x >> 32));\n  return reinterpret_cast<const uint8_t*>(((uint64_t)hi << 32) | lo);\n}\nDEVI int4 rw_bcast4(int4 v) {\n  v.x = __shfl_sync(0xffffffffu, v.x, 0); v.y = __shfl_sync(0xffffffffu, v.y, 0);\n  v.z = __shfl_sync(0xffffffffu, v.z, 0); v.w = __shfl_sync(0xffffffffu, v.w, 0);\n  return v;\n}\ntemplate <int FINE, bool DIRECT_PG = false, bool MAT_SMALL = false, bool BIG = false, int PART = 0, int YL = 0>\n#define MOE_EARLY_INIT 0  // 1: shared-memory barrier setup before the PDL wait (overlaps the gather\'s tail)\n__global__ void __launch_bounds__(PART == 2 ? MOE_N_THREADS : MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {\n  if constexpr (PART == 1) {  // mx W: the gather\'s results first, then let kernel N launch\n    asm volatile("griddepcontrol.wait;" ::: "memory");\n    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  } else if constexpr (PART == 2) {  // mx N: runs next to W (no wait here; see the end)\n    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  } else if constexpr (!MOE_EARLY_INIT) pdl_enter();\n  const int nt_pre_ = PART != 0 ? *fa.g1.ntiles : 0;\n  const int z_pre_ = PART != 0 ? fa.g1.tiles[threadIdx.x & 31].z : 0;\n  RideInfo ri_pre_;\n  ri_pre_.nW = 0; ri_pre_.rb = 0; ri_pre_.nRide = 0; ri_pre_.nH = 0;\n  if constexpr (PART != 0) ri_pre_ = ride_info(fa.g1.tiles, nt_pre_, true, z_pre_);\n  if constexpr (PART == 1 && MX_CONC) {\n    if ((int)blockIdx.x >= w_grid(fa.g1.tiles, nt_pre_, ri_pre_, (int)gridDim.x)) {  return; }\n  }\n  int item0_ = -1;\n  if (PART == 2 && threadIdx.x == MOE_PB) item0_ = atomicAdd(fa.done + nt_pre_, 1);\n  if (PART == 1 && 1 && threadIdx.x == MOE_PB) item0_ = atomicAdd(fa.g1.counter, 1);\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  const uint32_t raw = smem_u32(smem_raw);\n  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;\n  uint8_t* base = smem_raw + pad;\n  const uint32_t bars = smem_u32(base);\n  const uint32_t ibar = bars + 16 * NSLOT;\n  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);\n  uint8_t* ring = base + 1024;\n  uint8_t* stg = ring + NSLOT * SLOT;\n  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);\n  if (threadIdx.x == 0) {\n    *reinterpret_cast<volatile int*>(base + 240) = 0;\n    *reinterpret_cast<volatile int*>(base + 244) = 0;\n    *reinterpret_cast<volatile int*>(base + 248) = 0;\n    for (int s = 0; s < NSLOT; ++s) {\n      mbar_init(bars + 8 * s, 1);\n      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);\n    }\n    for (int k = 0; k < 2; ++k) {\n      mbar_init(ibar + 8 * k, 1);\n      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if constexpr (MOE_EARLY_INIT) pdl_enter();\n  const int nt = PART != 0 ? nt_pre_ : *fa.g1.ntiles;\n  const int n1 = nt * fa.g1.NT;\n  RideInfo ri;\n  ri.nW = 0; ri.rb = nt; ri.nRide = 0;\n  if constexpr (MAT_SMALL && MX_RIDE) ri = PART != 0 ? ri_pre_ : ride_info(fa.g1.tiles, nt);  // mx: every warp, converged\n  const int nitems = (MAT_SMALL && MX_RIDE) ? part_tiles(PART, nt, ri) * (fa.g1.NT + fa.g2.NT) : n1 + nt * fa.g2.NT;\n  const int trace_off = PART == 2 ? ri.nW * (fa.g1.NT + fa.g2.NT) : 0;  // (item trace records of N after W\'s)\n  (void)trace_off;\n  if constexpr (PART == 1 && MX_CONC) {  // mx: W keeps its share of the SMs, the rest go to N at once\n  }\n  int slot = 0;\n  uint32_t ph = 0;\n  if (MOE_CONS_FIRST ? threadIdx.x >= 256 : threadIdx.x < 128) {\n    if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");\n    if (PART == 1 ? threadIdx.x < MOE_PB + 32 : threadIdx.x == MOE_PB) {  // rw: W: producer warp; N: one thread\n      if constexpr (PART == 1) {\n      const int plane = threadIdx.x - MOE_PB;\n      int k = 0;\n      uint32_t iph = 0;\n      while (true) {\n        rw_wait_l0(ibar + 16 + 8 * k, iph ^ 1);\n        int item_ = 0;\n        if (plane == 0) { item_ = item0_ >= 0 ? item0_ : atomicAdd(PART == 2 ? fa.done + nt : fa.g1.counter, 1); item0_ = -1; }\n        const int item = __shfl_sync(0xffffffffu, item_, 0);\n        if constexpr (BIG) {  // moe16: tile entry for the consumers\' fetch (read before they release iring slot k)\n          if (item < nitems && plane == 0) {\n            const bool sec_ = item >= n1;\n            const Args& p_ = sec_ ? fa.g2 : fa.g1;\n            const int it_ = sec_ ? item - n1 : item;\n            const int tl_ = it_ / p_.NT;\n            const int4 ti_ = p_.tiles[tl_];\n            const uint32_t ba = smem_u32(base + 576 + 32 * k);\n            asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" ::"r"(ba), "r"(ti_.x), "r"(ti_.y), "r"(ti_.z), "r"(ti_.w) : "memory");\n            asm volatile("st.shared.v2.s32 [%0], {%1, %2};" ::"r"(ba + 16), "r"(it_ - tl_ * p_.NT), "r"(tl_) : "memory");\n          }\n        }\n        if (rw_elect()) { iring[k] = item; mbar_arrive(ibar + 8 * k); }\n        __syncwarp();\n        if (item >= nitems) break;\n        bool sec_u = item >= n1;\n        int tile, ntile, rtile = -1, rntile = 0;\n        if constexpr (MAT_SMALL && MX_RIDE) part_unit<PART>(item, nt, ri, sec_u, tile, ntile, rtile, rntile);\n        const bool second = sec_u;\n        const Args& p = second ? fa.g2 : fa.g1;\n        const int it2 = second ? item - n1 : item;\n        if constexpr (MAT_SMALL && MX_RIDE) {\n        } else if constexpr (MAT_SMALL) {\n          if (item < n1 && it2 < nt * 32) {\n            tile = (it2 / 8) % nt; ntile = (it2 / (nt * 8)) * 8 + it2 % 8;\n          } else if (item < n1) {\n            const int rest = it2 - nt * 32; tile = rest / 32; ntile = 32 + rest % 32;\n          } else { tile = it2 / 32; ntile = it2 % 32; }\n        } else { tile = it2 / p.NT; ntile = it2 - tile * p.NT; }\n        const int4 ti = rw_bcast4(p.tiles[tile]);\n        const int e = ti.x, row0 = ti.y, n = ti.z;\n        if (second) {\n          const int need = fa.g1.NT;\n          int v;\n          while (true) {\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");\n            if (__all_sync(0xffffffffu, v >= need)) break;\n            __nanosleep(64);\n          }\n          if (MAT_SMALL && MX_RIDE && rtile >= 0) {  // mx: the rider\'s tile too\n            while (true) {\n              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + rtile) : "memory");\n              if (__all_sync(0xffffffffu, v >= need)) break;\n              __nanosleep(64);\n            }\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");\n        }\n        const int kps = kps_for(n);\n        if (MAT_SMALL && MX_RIDE && rtile >= 0) {  // mx: host + rider stages (kps = 1 for every host)\n          const int4 rti = rw_bcast4(p.tiles[rtile]);\n          const uint32_t rxb = rw_uni(rti.z * 128);\n          const uint8_t* rwsrc = rw_unip(p.wrep + ((size_t)(rti.x * p.NT + rntile) * KS) * WBLK);\n          const uint8_t* rxsrc = rw_unip(p.xt + (size_t)rti.y * 8192);\n          const uint32_t xb = rw_uni(n * 128);\n          const uint8_t* wsrc = rw_unip(p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK);\n          const uint8_t* xsrc = rw_unip(p.xt + (size_t)row0 * 8192);\n          const uint32_t ring_s_ = smem_u32(ring);\n          const uint32_t stx_ = xb + rxb + 2 * WBLK;\n          const uint8_t* xs_ = xsrc;\n          const uint8_t* rxs_ = rxsrc;\n          const uint8_t* ws_ = wsrc;\n          const uint8_t* rws_ = rwsrc;\n          if (1 && MOE_L2PF > 0 && rw_elect()) { prefetch_l2(wsrc, WBLK); prefetch_l2(rwsrc, WBLK); }\n          for (int it = 0; it < KS; ++it) {\n            rw_wait_all(bars + 8 * NSLOT + 8 * slot, ph ^ 1);\n            const uint32_t full = bars + 8 * slot;\n            const uint32_t dst = ring_s_ + slot * SLOT;\n            if (rw_elect()) {\n              mbar_expect_tx(full, stx_);\n              bulk_g2s(dst, xs_, xb, full);\n              bulk_g2s(dst + xb + MX_RW * 128, ws_, WBLK, full);\n              bulk_g2s(dst + xb, rxs_, rxb, full);\n              bulk_g2s(dst + xb + MX_RW * 128 + WBLK, rws_, WBLK, full);\n              if (1 && MOE_L2PF > 0 && it + 1 < KS) { prefetch_l2(ws_ + WBLK, WBLK); prefetch_l2(rws_ + WBLK, WBLK); }\n            }\n            xs_ += xb; rxs_ += rxb; ws_ += WBLK; rws_ += WBLK;\n            __syncwarp();\n            if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n          }\n          k ^= 1;\n          if (k == 0) iph ^= 1;\n          continue;\n        }\n        if (plane == 0) {  // rw: plain item stages by one thread (s_b\'s code)\n        const uint32_t xb = n * 128;\n        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;\n        const bool direct_pg = DIRECT_PG && !second;\n        const int pg_pos = direct_pg ? row0 - fa.pg_offsets[e] : 0;\n        const int pg_slot_id = direct_pg && n==256 ? fa.pg_slots[e * fa.pg_kmax + (pg_pos >> 8)] : 0;\n        const uint8_t* xsrc = direct_pg ? (n==256 ? p.xt + (size_t)pg_slot_id * 2097152\n                                               : fa.pg_tail + (size_t)e*2097152 + (size_t)(pg_pos&255)*8192)\n                                      : p.xt + (size_t)row0 * 8192;\n        const bool pf = !BIG && MOE_L2PF > 0 && (MOE_L2PF_ALL || kps >= 2);\n        if (pf) {  // the item\'s first stages: a head start while the previous item\'s last stages are consumed\n          for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);\n        }\n        for (int it = 0; it < KS / kps; ++it) {\n          if (pf && it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);\n          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);\n          slot_proxy_fence();\n          const uint32_t full = bars + 8 * slot;\n          const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;\n          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) + (!lx && !lw ? 16 : 0));\n          const uint32_t dst = smem_u32(ring + slot * SLOT);\n          if (lx) bulk_g2s(dst,xsrc+(size_t)it*kps*xb,kps*xb,full);\n          if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);\n          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);\n          if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n        }\n        }\n        __syncwarp();\n        slot = __shfl_sync(0xffffffffu, slot, 0);\n        ph = __shfl_sync(0xffffffffu, ph, 0);\n        k ^= 1;\n        if (k == 0) iph ^= 1;\n      }\n          } else {\n      int k = 0;\n      uint32_t iph = 0;\n      while (true) {\n        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);\n        const int item = item0_ >= 0 ? item0_ : atomicAdd(PART == 2 ? fa.done + nt : fa.g1.counter, 1);\n        item0_ = -1;\n        if constexpr (BIG) {  // moe16: tile entry for the consumers\' fetch (read before they release iring slot k)\n          if (item < nitems) {\n            const bool sec_ = item >= n1;\n            const Args& p_ = sec_ ? fa.g2 : fa.g1;\n            const int it_ = sec_ ? item - n1 : item;\n            const int tl_ = it_ / p_.NT;\n            const int4 ti_ = p_.tiles[tl_];\n            const uint32_t ba = smem_u32(base + 576 + 32 * k);\n            asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" ::"r"(ba), "r"(ti_.x), "r"(ti_.y), "r"(ti_.z), "r"(ti_.w) : "memory");\n            asm volatile("st.shared.v2.s32 [%0], {%1, %2};" ::"r"(ba + 16), "r"(it_ - tl_ * p_.NT), "r"(tl_) : "memory");\n          }\n        }\n        iring[k] = item;\n        mbar_arrive(ibar + 8 * k);\n        if (item >= nitems) break;\n        bool sec_u = item >= n1;\n        int tile, ntile, rtile = -1, rntile = 0;\n        if constexpr (MAT_SMALL && MX_RIDE) part_unit<PART>(item, nt, ri, sec_u, tile, ntile, rtile, rntile);\n        const bool second = sec_u;\n        const Args& p = second ? fa.g2 : fa.g1;\n        const int it2 = second ? item - n1 : item;\n        if constexpr (MAT_SMALL && MX_RIDE) {\n        } else if constexpr (MAT_SMALL) {\n          if (item < n1 && it2 < nt * 32) {\n            tile = (it2 / 8) % nt; ntile = (it2 / (nt * 8)) * 8 + it2 % 8;\n          } else if (item < n1) {\n            const int rest = it2 - nt * 32; tile = rest / 32; ntile = 32 + rest % 32;\n          } else { tile = it2 / 32; ntile = it2 % 32; }\n        } else { tile = it2 / p.NT; ntile = it2 - tile * p.NT; }\n        const int4 ti = p.tiles[tile];\n        const int e = ti.x, row0 = ti.y, n = ti.z;\n        if (second) {\n          const int need = fa.g1.NT;\n          int v;\n          while (true) {\n            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");\n            if (v >= need) break;\n            __nanosleep(64);\n          }\n          if (MAT_SMALL && MX_RIDE && rtile >= 0) {  // mx: the rider\'s tile too\n            while (true) {\n              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + rtile) : "memory");\n              if (v >= need) break;\n              __nanosleep(64);\n            }\n          }\n          asm volatile("fence.proxy.async.global;" ::: "memory");\n        }\n        const int kps = kps_for(n);\n        if (MAT_SMALL && MX_RIDE && rtile >= 0) {  // mx: host + rider stages (kps = 1 for every host)\n          const int4 rti = p.tiles[rtile];\n          const uint32_t rxb = rti.z * 128;\n          const uint8_t* rwsrc = p.wrep + ((size_t)(rti.x * p.NT + rntile) * KS) * WBLK;\n          const uint8_t* rxsrc = p.xt + (size_t)rti.y * 8192;\n          const uint32_t xb = n * 128;\n          const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;\n          const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;\n          if (MOE_L2PF > 0) { prefetch_l2(wsrc, WBLK); prefetch_l2(rwsrc, WBLK); }\n          for (int it = 0; it < KS; ++it) {\n            if (MOE_L2PF > 0 && it + MOE_L2PF < KS) {\n              prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * WBLK, WBLK);\n              prefetch_l2(rwsrc + (size_t)(it + MOE_L2PF) * WBLK, WBLK);\n            }\n            mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);\n            const uint32_t full = bars + 8 * slot;\n            mbar_expect_tx(full, xb + rxb + 2 * WBLK);\n            const uint32_t dst = smem_u32(ring + slot * SLOT);\n            bulk_g2s(dst, xsrc + (size_t)it * xb, xb, full);\n            bulk_g2s(dst + xb + MX_RW * 128, wsrc + (size_t)it * WBLK, WBLK, full);\n            bulk_g2s(dst + xb, rxsrc + (size_t)it * rxb, rxb, full);\n            bulk_g2s(dst + xb + MX_RW * 128 + WBLK, rwsrc + (size_t)it * WBLK, WBLK, full);\n            if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n          }\n          k ^= 1;\n          if (k == 0) iph ^= 1;\n          continue;\n        }\n        const uint32_t xb = n * 128;\n        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;\n        const bool direct_pg = DIRECT_PG && !second;\n        const int pg_pos = direct_pg ? row0 - fa.pg_offsets[e] : 0;\n        const int pg_slot_id = direct_pg && n==256 ? fa.pg_slots[e * fa.pg_kmax + (pg_pos >> 8)] : 0;\n        const uint8_t* xsrc = direct_pg ? (n==256 ? p.xt + (size_t)pg_slot_id * 2097152\n                                               : fa.pg_tail + (size_t)e*2097152 + (size_t)(pg_pos&255)*8192)\n                                      : p.xt + (size_t)row0 * 8192;\n        const bool pf = !BIG && MOE_L2PF > 0 && (MOE_L2PF_ALL || kps >= 2);\n        if (pf) {  // the item\'s first stages: a head start while the previous item\'s last stages are consumed\n          for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);\n        }\n        for (int it = 0; it < KS / kps; ++it) {\n          if (pf && it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);\n          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);\n          slot_proxy_fence();\n          const uint32_t full = bars + 8 * slot;\n          const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;\n          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) + (!lx && !lw ? 16 : 0));\n          const uint32_t dst = smem_u32(ring + slot * SLOT);\n          if (lx) bulk_g2s(dst,xsrc+(size_t)it*kps*xb,kps*xb,full);\n          if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);\n          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);\n          if (++slot == NSLOT) { slot = 0; ph ^= 1; }\n        }\n        k ^= 1;\n        if (k == 0) iph ^= 1;\n      }\n          }\n    } else if (threadIdx.x >= MOE_PB + 32 && threadIdx.x < MOE_PB + 64) {\n      const int lane = threadIdx.x - (MOE_PB + 32);\n      const uint32_t stg_s = smem_u32(stg);\n      int seen = 0;\n      while (true) {\n        int r = 0;\n        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");\n        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)\n        const int avail = r < 0 ? -r - 1 : r;\n        while (seen < avail) {\n          volatile long long* e = pubq + 4 * (seen & 7);\n          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);\n          int* d = reinterpret_cast<int*>(e[1]);\n          const int kraw_ = reinterpret_cast<volatile int*>(e)[4], kind = kraw_ & 255, amount = reinterpret_cast<volatile int*>(e)[5];\n          const uint32_t soff_ = (uint32_t)(kraw_ >> 8) * 1024u;  // mx: the job\'s staging region\n          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy\n            if (lane == 0) {\n              bulk_s2g(dst, stg_s + soff_, amount);\n              asm volatile("cp.async.bulk.commit_group;" ::: "memory");\n              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");\n            }\n          } else {  // token rows of 256 bytes (272-byte staging pitch): the warp copies them, 16 bytes per lane\n            const uint64_t pol_ = YL != 0 ? pol_last() : 0ull;\n#pragma unroll 4\n            for (int i = lane; i < amount * 16; i += 32) {\n              const int tl = i >> 4, c = i & 15;\n              if constexpr (YL != 0) st_v4_last(dst + (size_t)tl * 8192 + c * 16, *reinterpret_cast<const uint4*>(stg + soff_ + tl * 272 + c * 16), pol_);  // m3k: y stays in L2 for the combine\n              else *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + soff_ + tl * 272 + c * 16);\n            }\n          }\n          __syncwarp();  // after lane 0\'s bulk-copy read of the staging buffer has completed\n          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");\n          int old = -1;\n          if (lane == 0) {\n            if (d) {\n              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first\n                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");\n                asm volatile("fence.proxy.async.global;" ::: "memory");\n              }\n              asm volatile("fence.acq_rel.gpu;" ::: "memory");\n              old = atomicAdd(d, 1);\n            }\n          }\n          if (MOE_CIT && kind == 1 && d != nullptr) {  // CIT: a GEMM2 item; the tile\'s last one counts its tokens\' routes down\n            old = __shfl_sync(0xffffffffu, old, 0);\n            __syncwarp();  // (memory ordering: lane 0\'s acquire of the other items\' releases, before every lane\'s release)\n            if (old == fa.g2.NT - 1) {\n              asm volatile("fence.acq_rel.gpu;" ::: "memory");\n              cit_release(fa.row_tok, fa.tok_left, fa.qctl, fa.cq, reinterpret_cast<volatile int*>(e)[6],\n                          reinterpret_cast<volatile int*>(e)[7], lane);\n            }\n          }\n          ++seen;\n        }\n        if (r < 0) break;\n        __nanosleep(64);\n      }\n      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");\n    }\n  } else {\n    if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");\n    int k = 0;\n    uint32_t iph = 0;\n    volatile long long* pq = pubq;\n    if constexpr (BIG) {  // moe16: software-pipelined item fetch\n      int item = 0, ftile = 0, fntile = 0;\n      int4 fti = make_int4(0, 0, 0, 0);\n      int kcur = 0;\n      auto fetch = [&]() {  // before the epilogue: the next item\'s index\n        mbar_wait(ibar + 8 * k, iph);\n        item = iring[k];\n        kcur = k;\n        k ^= 1;\n        if (k == 0) iph ^= 1;\n      };\n      auto fetch_b = [&]() {  // at the item start: its tile entry, then the hand-off slot goes back to the producer\n        const uint32_t ba = smem_u32(base + 576 + 32 * kcur);\n        asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(fti.x), "=r"(fti.y), "=r"(fti.z), "=r"(fti.w) : "r"(ba) : "memory");\n        asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(fntile), "=r"(ftile) : "r"(ba + 16) : "memory");\n        fti.x = __shfl_sync(0xffffffffu, fti.x, 0); fti.y = __shfl_sync(0xffffffffu, fti.y, 0);\n        fti.z = __shfl_sync(0xffffffffu, fti.z, 0); fti.w = __shfl_sync(0xffffffffu, fti.w, 0);\n        fntile = __shfl_sync(0xffffffffu, fntile, 0); ftile = __shfl_sync(0xffffffffu, ftile, 0);\n        if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * kcur);  // all: each reader orders its own read\n      };\n      fetch();\n      while (item < nitems) {\n        fetch_b();\n        const int4 ti = fti;\n        const int tile = ftile, ntile = fntile;\n        const bool first = item < n1;\n        const Args& p = first ? fa.g1 : fa.g2;\n        int* dn = first ? fa.done + tile : ((MOE_CIT && fa.cit != nullptr) ? fa.cit + tile : nullptr);\n        unsigned long long* tm = nullptr;\n      switch (ti.z) {\n        case 32: consumer_item<32, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch); break;\n        case 64: consumer_item<64, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch); break;\n        case 16: consumer_item<16, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch); break;\n        case 8: consumer_item<8, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch); break;\n        case 128: consumer_item<128, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch); break;\n        case 160:\n          if constexpr (FINE != 0) {\n            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n            else consumer_item<160, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch);\n          }\n          break;\n        case 192:\n          if constexpr (FINE != 0) {\n            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n            else consumer_item<192, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch);\n          }\n          break;\n        case 96: if constexpr(FINE != 0) consumer_item<96, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch); break;\n        case 224: if constexpr(FINE != 0) consumer_item<224, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch); break;\n        default: consumer_item<256, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, fetch); break;\n      }\n      }\n      if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits\n        const int pubn = *reinterpret_cast<volatile int*>(base + 244);\n        asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");\n      }\n    } else\n    while (true) {\n      mbar_wait(ibar + 8 * k, iph);\n      const int item = iring[k];\n      named_bar_sync(1, 256);\n      if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read\n      if (item >= nitems) {\n        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits\n          const int pubn = *reinterpret_cast<volatile int*>(base + 244);\n          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");\n        }\n#define CIT_DBG_NOCOMBINE 0  // timing experiment only: the per-item release path without the tail combine\n        if (MOE_CIT && fa.cit != nullptr && !CIT_DBG_NOCOMBINE) cit_combine(fa, threadIdx.x - MOE_CB, base);  // CIT: combine finished tokens\n        break;\n      }\n      k ^= 1;\n      if (k == 0) iph ^= 1;\n      unsigned long long t_start = 0;\n      if (false /* item tracing disabled */) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));\n      bool sec_u = item >= n1;\n      int tile, ntile, rtile = -1, rntile = 0;\n      if constexpr (MAT_SMALL && MX_RIDE) part_unit<PART>(item, nt, ri, sec_u, tile, ntile, rtile, rntile);\n      const bool first = !sec_u;\n      const Args& p = first ? fa.g1 : fa.g2;\n      const int it2 = first ? item : item - n1;\n      int mx_rw = 0;\n        if constexpr (MAT_SMALL && MX_RIDE) {\n        } else if constexpr (MAT_SMALL) {\n          if (item < n1 && it2 < nt * 32) {\n            tile = (it2 / 8) % nt; ntile = (it2 / (nt * 8)) * 8 + it2 % 8;\n          } else if (item < n1) {\n            const int rest = it2 - nt * 32; tile = rest / 32; ntile = 32 + rest % 32;\n          } else { tile = it2 / 32; ntile = it2 % 32; }\n        } else { tile = it2 / p.NT; ntile = it2 - tile * p.NT; }\n      const int4 ti = p.tiles[tile];\n      int* dn = first ? fa.done + tile : ((MOE_CIT && fa.cit != nullptr) ? fa.cit + tile : nullptr);\n      unsigned long long t_mid = 0;\n      unsigned long long* tm = (false /* item tracing disabled */) ? &t_mid : nullptr;\n      if constexpr (PART == 1) {  // rw: kernel W = one consumer call (combos and plain wide items)\n        int4 rti = make_int4(0, 0, 0, 0);\n        int* rdn = nullptr;\n        if (rtile >= 0) { rti = p.tiles[rtile]; rdn = first ? fa.done + rtile : nullptr; }\n        rw_consumer_w<MOE_CB, !DIRECT_PG, MAT_SMALL, FINE, YL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, ti.z, dn, tm, pq, ti.w,\n                                                       rtile >= 0, rti.x, rti.y, rntile, rdn, rti.w, rti.z,\n                                                       ibar + 8 * k, iph, iring + k, nitems);  // mq: next hand-off entry (last-item copy)\n      } else\n      if (MAT_SMALL && MX_RIDE && rtile >= 0) {  // mx: host + rider\n        const int4 rti = p.tiles[rtile];\n        int* rdn = first ? fa.done + rtile : nullptr;\n        mx_rw = rti.z;\n#define MX_C(HN_) consumer_combo<HN_, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, rti.x, rti.y, rntile, rdn, rti.w, rti.z)\n        if constexpr (MAT_SMALL && MX_RIDE && PART != 2) {\n          if (MX_HMIN <= 224 && ti.z == 224) { if constexpr (FINE != 0 && MX_HMIN <= 224) MX_C(224); }\n          else MX_C(256);\n        }\n#undef MX_C\n      } else\n      if constexpr (DIRECT_PG) {\n      switch (ti.z) {\n        case 32: consumer_item<32, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 64: consumer_item<64, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 16: consumer_item<16, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 8: consumer_item<8, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 128: consumer_item<128, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 160:\n          if constexpr (FINE != 0) {\n            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n            else consumer_item<160, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n          }\n          break;\n        case 192:\n          if constexpr (FINE != 0) {\n            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n            else consumer_item<192, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n          }\n          break;\n        case 96: if constexpr(FINE != 0) consumer_item<96, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 224: if constexpr(FINE != 0) consumer_item<224, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        default: consumer_item<256, MOE_CB, !DIRECT_PG, MAT_SMALL, BIG>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n      }\n      } else {\n      switch (ti.z) {\n        case 208: if constexpr(FINE != 0 && PART != 2) consumer_item<208, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 32: if constexpr (PART != 1) consumer_item<32, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 64: if constexpr (PART != 1) consumer_item<64, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 16: if constexpr (PART != 1) consumer_item<16, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 8: if constexpr (PART != 1) consumer_item<8, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 128: if constexpr (PART != 1) consumer_item<128, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 160:\n          if constexpr (FINE != 0 && PART != 2) {\n            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n            else consumer_item<160, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n          }\n          break;\n        case 192:\n          if constexpr (FINE != 0 && PART != 2) {\n            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n            else consumer_item<192, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);\n          }\n          break;\n        case 96: if constexpr(FINE != 0 && PART != 1) consumer_item<96, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        case 224: if constexpr(FINE != 0 && PART != 2) consumer_item<224, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n        default: if constexpr (PART != 2) consumer_item<256, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;\n      }\n      }\n      if (false /* item tracing disabled */) {\n        unsigned long long t_end;\n        unsigned int smid;\n        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));\n        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));\n        fa.dbg[(size_t)item * 4 + 0] = t_start;\n        fa.dbg[(size_t)item * 4 + 1] = t_end;\n        fa.dbg[(size_t)item * 4 + 2] = smid | ((unsigned long long)(t_mid - t_start) << 16);\n        fa.dbg[(size_t)item * 4 + 3] = blockIdx.x;\n      }\n    }\n  }\n  if constexpr (PART == 2) {  // mx N: the combine (plain launch after N) must see W\'s output too\n    if (threadIdx.x == 0) asm volatile("griddepcontrol.wait;" ::: "memory");\n  }\n}\n\nDEVI int rem_tile(int r, int fine) {\n  if (r == 0) return 0;\n  if (r <= 8) return 8;\n  if (r <= 16) return 16;\n  if (r <= 32) return 32;\n  if (r <= 64) return 64;\n  if (!fine) return r <= 128 ? 128 : 256;\n  if ((MOE_FINE_MASK & 1) && r <= 96) return 96;\n  if (r <= 128) return 128;\n  if ((MOE_FINE_MASK & 2) && r <= 160) return 160;\n  if ((MOE_FINE_MASK & 4) && r <= 192) return 192;\n  if (fine && r <= 208) return 208;\n  if ((MOE_FINE_MASK & 8) && r <= 224) return 224;\n  return 256;\n}\n#define MOE_SPLIT_REM 1\nDEVI void rem_tiles(int r, int fine, int& na, int& nb) {\n  if (MOE_SPLIT_REM && !fine && r > 128 && r <= 192) {\n    na = 128;\n    nb = rem_tile(r - 128, 0);\n  } else {\n    na = rem_tile(r, fine);\n    nb = 0;\n  }\n}\nDEVI void rem_tile_plan(int c, int fine, int& full, int& r, int& nr, int& nb) {\n  full = c >> 8;\n  r = c & 255;\n  if ((fine & 2) && full > 0 && r > 128 && r <= 160) {\n    full -= 1;\n    nr = nb = 208;\n    r += 256;\n    return;\n  }\n  rem_tiles(r, fine & 1, nr, nb);\n}\nDEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,\n                    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {\n  const int fine=order>>8;order&=255;\n  const int c=counts[e];\n  int full,r,nr,nb;rem_tile_plan(c,fine,full,r,nr,nb);\n  const int rows=full*256+nr+nb,nt=full+(nr>0)+(nb>0);\n  constexpr int widths[11]={256,224,208,192,160,128,96,64,32,16,8};\n  int cnt[13],incl[13],tot[13];cnt[0]=rows;cnt[12]=nt;\n#pragma unroll\n  for(int k=0;k<11;++k)cnt[k+1]=(k==0?full:0)+(nr==widths[k])+(nb==widths[k]);\n#pragma unroll\n  for(int k=0;k<13;++k) {\n    int v=cnt[k];\n#pragma unroll\n    for(int o=1;o<32;o<<=1){int a=__shfl_up_sync(0xffffffffu,v,o);if(e>=o)v+=a;}\n    incl[k]=v;tot[k]=__shfl_sync(0xffffffffu,v,31);\n  }\n  const int r0=incl[0]-rows;offsets[e]=r0;rows_per_expert[e]=rows;\n  if(e==31)*ntiles=tot[12];\n  if(order==0) {\n    const int t0=incl[12]-nt;\n    for(int i=0;i<full;++i)tiles[t0+i]=make_int4(e,r0+256*i,256,256);\n    if(nr)tiles[t0+full]=make_int4(e,r0+256*full,nr,nb?nr:r);\n    if(nb)tiles[t0+full+1]=make_int4(e,r0+256*full+nr,nb,r-nr);\n    return;\n  }\n  int base=0;\n#pragma unroll\n  for(int k=0;k<11;++k) {\n    int idx=base+incl[k+1]-cnt[k+1];\n    if(k==0)for(int i=0;i<full;++i)tiles[idx++]=make_int4(e,r0+256*i,256,256);\n    if(nr==widths[k])tiles[idx++]=make_int4(e,r0+256*full,nr,nb?nr:r);\n    if(nb==widths[k])tiles[idx++]=make_int4(e,r0+256*full+nr,nb,r-nr);\n    base+=tot[k+1];\n  }\n}\n\n__global__ void moe_plan_kernel(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,\n                                int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order) {\n  pdl_enter();\n  plan_warp(counts, offsets, tiles, ntiles, rows_per_expert, order, threadIdx.x);  // 32 threads\n}\n\n\nDEVI int rem_tile_pg(int r, int fine) {\n  if (r == 0) return 0;\n  if (r <= 8) return 8;\n  if (r <= 16) return 16;\n  if (r <= 32) return 32;\n  if (r <= 64) return 64;\n  if (!fine) return r <= 128 ? 128 : 256;\n  if ((MOE_FINE_MASK & 1) && r <= 96) return 96;\n  if (r <= 128) return 128;\n  if ((MOE_FINE_MASK & 2) && r <= 160) return 160;\n  if ((MOE_FINE_MASK & 4) && r <= 192) return 192;\n  if ((MOE_FINE_MASK & 8) && r <= 224) return 224;\n  return 256;\n}\nDEVI void rem_tiles_pg(int r, int fine, int& na, int& nb) {\n  if (MOE_SPLIT_REM && !fine && r > 128 && r <= 192) {\n    na = 128;\n    nb = rem_tile_pg(r - 128, 0);\n  } else {\n    na = rem_tile_pg(r, fine);\n    nb = 0;\n  }\n}\nDEVI void plan_warp_pg(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,\n                    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {\n  const int fine=order>>8;order&=255;\n  const int c=counts[e],full=c>>8,r=c&255;\n  int nr,nb;rem_tiles_pg(r,fine,nr,nb);\n  const int rows=full*256+nr+nb,nt=full+(nr>0)+(nb>0);\n  constexpr int widths[10]={256,224,192,160,128,96,64,32,16,8};\n  int cnt[12],incl[12],tot[12];cnt[0]=rows;cnt[11]=nt;\n#pragma unroll\n  for(int k=0;k<10;++k)cnt[k+1]=(k==0?full:0)+(nr==widths[k])+(nb==widths[k]);\n#pragma unroll\n  for(int k=0;k<12;++k) {\n    int v=cnt[k];\n#pragma unroll\n    for(int o=1;o<32;o<<=1){int a=__shfl_up_sync(0xffffffffu,v,o);if(e>=o)v+=a;}\n    incl[k]=v;tot[k]=__shfl_sync(0xffffffffu,v,31);\n  }\n  const int r0=incl[0]-rows;offsets[e]=r0;rows_per_expert[e]=rows;\n  if(e==31)*ntiles=tot[11];\n  if(order==0) {\n    const int t0=incl[11]-nt;\n    for(int i=0;i<full;++i)tiles[t0+i]=make_int4(e,r0+256*i,256,256);\n    if(nr)tiles[t0+full]=make_int4(e,r0+256*full,nr,nb?nr:r);\n    if(nb)tiles[t0+full+1]=make_int4(e,r0+256*full+nr,nb,r-nr);\n    return;\n  }\n  int base=0;\n#pragma unroll\n  for(int k=0;k<10;++k) {\n    int idx=base+incl[k+1]-cnt[k+1];\n    if(k==0)for(int i=0;i<full;++i)tiles[idx++]=make_int4(e,r0+256*i,256,256);\n    if(nr==widths[k])tiles[idx++]=make_int4(e,r0+256*full,nr,nb?nr:r);\n    if(nb==widths[k])tiles[idx++]=make_int4(e,r0+256*full+nr,nb,r-nr);\n    base+=tot[k+1];\n  }\n}\n\n#define MOE_METADATA_PARTS 64\n__global__ void moe_pg_metadata_kernel(const int* counts,const int* lid,const int* pos,\n                                       int* offsets,int4* tiles,int* ntiles,int* rows,\n                                       int* rrow,int T,int order,uint8_t* pg,\n                                       const int* slots,int kmax,uint8_t* tail) {\n  pdl_enter();\n  const int tid=threadIdx.x,route_blocks=(T*8+255)/256;\n  __shared__ int off_s[32];\n  if(blockIdx.x<route_blocks) {\n  if(tid<32) {\n    const int c=counts[tid];int nr,nb;rem_tiles_pg(c&255,order>>8,nr,nb);\n    const int padded=(c>>8)*256+nr+nb;\n    int v=padded;\n#pragma unroll\n    for(int d=1;d<32;d<<=1) {const int q=__shfl_up_sync(0xffffffffu,v,d);if(tid>=d)v+=q;}\n    off_s[tid]=v-padded;\n    if(blockIdx.x==0)plan_warp_pg(counts,offsets,tiles,ntiles,rows,order,tid);\n  }\n  __syncthreads();\n    const int i=blockIdx.x*256+tid;\n    if(i<T*8) {const int e=lid[i];rrow[i]=(unsigned)e<32u?off_s[e]+pos[i]:-1;}\n  } else {\n    const int q=blockIdx.x-route_blocks,e=q/MOE_METADATA_PARTS,part=q%MOE_METADATA_PARTS,c=counts[e],r=c&255;\n    if(!r)return;\n    int nr,nb;rem_tiles_pg(r,order>>8,nr,nb);\n    const int slot=slots[e*kmax+(c>>8)];\n    if(nr==256) {\n      const int pad=256-r;\n      for(int i=part*256+tid;i<pad*512;i+=MOE_METADATA_PARTS*256) {\n        const int lr=r+i/512,k64=(i%512)/8,ch=i&7;\n        *reinterpret_cast<uint4*>(pg+(size_t)slot*2097152+((size_t)k64*256+lr)*128+ch*16)=make_uint4(0,0,0,0);\n      }\n    } else {\n      for(int i=part*256+tid;i<(nr+nb)*512;i+=MOE_METADATA_PARTS*256) {\n        const int lr=i/512,k64=(i%512)/8,ch=i&7;\n        const int row0=lr<nr?0:nr,n=lr<nr?nr:nb;\n        uint4 value=make_uint4(0,0,0,0);\n        if(lr<r)value=*reinterpret_cast<const uint4*>(pg+(size_t)slot*2097152+((size_t)k64*256+lr)*128+ch*16);\n        *reinterpret_cast<uint4*>(tail+(size_t)e*2097152+(size_t)row0*8192+((size_t)k64*n+lr-row0)*128+ch*16)=value;\n      }\n    }\n  }\n}\n#define MOE_GATHER_MINB 1\n#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)\ntemplate <bool PLAN>\n__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,\n                                                         const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,\n                                                         const int* __restrict__ pos, const int* __restrict__ offsets_in,\n                                                         const int* __restrict__ counts, uint8_t* __restrict__ xt,\n                                                         int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,\n                                                         int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,\n                                                         int* __restrict__ rows_out = nullptr, int order = 0,\n                                                         int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,\n                                                         int* __restrict__ qtail = nullptr) {\n  pdl_enter();\n  const int tok = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int fine = order >> 8;\n  __shared__ int off_s[32];\n  const int* offsets = offsets_in;\n  if constexpr (PLAN) {\n    if (tid < 32) {\n      const int c = counts[tid];\n      int full, r, nr, nb;\n      rem_tile_plan(c, fine, full, r, nr, nb);\n      const int rows = full * 256 + nr + nb;\n      int v = rows;\n#pragma unroll\n      for (int o = 1; o < 32; o <<= 1) {\n        const int a2 = __shfl_up_sync(0xffffffffu, v, o);\n        if (tid >= o) v += a2;\n      }\n      off_s[tid] = v - rows;\n      if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);\n    }\n    offsets = off_s;\n  }\n  if (tok >= T) {\n    if constexpr (PLAN) __syncthreads();\n    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;\n    const int c = counts[e];\n    int full, r, nr, nb;\n    rem_tile_plan(c, fine, full, r, nr, nb);\n#pragma unroll\n    for (int q = 0; q < 2; ++q) {\n      const int n = q ? nb : nr;\n      if (n == 0) continue;\n      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);\n      const int used = q ? r - nr : (r < nr ? r : nr);\n      for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {\n        for (int i = tid; i < 64 * 8; i += 256) {\n          const int stg = i >> 3, ch = i & 7;\n          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =\n              make_uint4(0, 0, 0, 0);\n        }\n      }\n    }\n    return;\n  }\n  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 8);\n  uint4 v0 = src[0], v1 = src[256];\n  __shared__ long long mrow[8];\n  __shared__ int mn[8], mlr[8];\n  if constexpr (PLAN) __syncwarp();\n  if (tid < 8) {\n    const int k = tid;\n    const int l = lid[tok * 8 + k];\n    if (l < 0 || l >= 32) {\n      rrow[tok * 8 + k] = -1;\n      mn[k] = 0;\n    } else {\n      const int ps = pos[tok * 8 + k];\n      const int c = counts[l];\n      int full, r, nr, nb;\n      rem_tile_plan(c, fine, full, r, nr, nb);\n      const int tl = min(ps >> 8, full);\n      int row0 = offsets[l] + 256 * tl, lr = ps - 256 * tl, n = tl < full ? 256 : nr;\n      if (tl >= full && nb && lr >= nr) {  // a split remainder\'s second tile\n        row0 += nr;\n        lr -= nr;\n        n = nb;\n      }\n      rrow[tok * 8 + k] = row0 + lr;\n      if (row_tok != nullptr) row_tok[row0 + lr] = tok;  // CIT: which token a GEMM2 row belongs to\n      mrow[k] = (long long)row0 * 8192 + lr * 128;\n      mn[k] = n;\n      mlr[k] = lr;\n    }\n    if (cq != nullptr) {  // CIT: a token without local routes is ready now (its combine writes zeros)\n      const unsigned lm = __ballot_sync(0xffu, l >= 0 && l < 32);\n      if (k == 0 && lm == 0) {\n        const int i = atomicAdd(qtail, 1);\n        asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(tok + 1) : "memory");\n      }\n    }\n  }\n  __syncthreads();\n  const uint32_t outw[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};\n  const int stg = tid >> 3, ch0 = tid & 7;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int n = mn[k];  // (written before the reduction\'s __syncthreads)\n    if (n == 0) continue;\n    const int lr = mlr[k];\n    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;\n    const int x = lr & 7;\n    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);\n    *reinterpret_cast<uint4*>(rowp + (size_t)32 * n * 128 + ((ch0 ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);\n  }\n}\n\n\n\n}  // namespace okc_moe\n\n'

@triton.jit
def _pm__mopt_public_bucket(IDS, LID, POS, CNT, N: tl.constexpr, START: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    e = tl.load(IDS + i, i < N, START + 32) - START
    valid = (i < N) & (e >= 0) & (e < 32)
    p = tl.atomic_add(CNT + tl.maximum(0, tl.minimum(e, 31)), 1, mask=valid, sem='relaxed')
    tl.store(LID + i, tl.where(valid, e, -1), i < N)
    tl.store(POS + i, tl.where(valid, p, -1), i < N)

def _pm__native_expert_prepare(weights):
    """Public MoE only: no attention selection, dense tuning, or synthetic inputs."""
    dev = weights['w13'].device
    mod = _pm__build(_pm__fast_scales_ok(weights))
    st = {'mod': mod, 'w13r': _pm__repack(weights['w13'], weights['w13_sf'], True), 'w2r': _pm__repack(weights['w2'], weights['w2_sf'], False), 'w13_gs': weights['w13_gs'].float().contiguous(), 'w2_gs': weights['w2_gs'].float().contiguous(), 'g_pre_expert_norm': torch.zeros(4096, dtype=torch.bfloat16, device=dev), 'g_post_expert_norm': weights['post_norm_w'].contiguous(), 'ones32': torch.ones(32, dtype=torch.float32, device=dev), 'no_zero': torch.empty(0, dtype=torch.int32, device=dev), 'no_zero_f': torch.empty(0, dtype=torch.float32, device=dev), 'no_zero_b': torch.empty(0, dtype=torch.bfloat16, device=dev), 'moe_dbg': torch.empty(0, dtype=torch.int64, device=dev), 'nsm': torch.cuda.get_device_properties(dev).multi_processor_count, 'smem': _pm_MOE_SMEM_SM90, 'moe_flags': 0, 'prenorm': (weights['pre_norm_w'] + 1.0).contiguous() if 'pre_norm_w' in weights else None}
    mod.moe_init(st['smem'])
    st['moe_zero_scratch'] = torch.zeros((1 + MAX_M * _pm_TOP_K // 256 + 2 * _pm_LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    return st
_pm_previous_prepare = prepare

def prepare(weights):
    state = _pm_previous_prepare(weights)
    nw = {k: weights[k] for k in ('w13', 'w13_sf', 'w13_gs', 'w2', 'w2_sf', 'w2_gs')}
    nw['post_norm_w'] = weights['post_expert_norm']
    nw['pre_norm_w'] = weights['pre_expert_norm']
    state['public_experts'] = _pm__native_expert_prepare(nw)
    state['public_experts']['pg_xs'] = torch.empty((32 + (MAX_M * TOP_K + 255) // 256, 256, 4096), dtype=torch.bfloat16, device=weights['w13'].device)
    state['public_experts']['pg_tail'] = torch.empty((32, 256, 4096), dtype=torch.bfloat16, device=weights['w13'].device)
    return state
_pm_previous_experts = _experts

def _experts(x, topk_weights, topk_ids, state, prenorm=False, bucketed=False, pg_xs=None):
    M = x.shape[0]
    if M < 512 or M > MAX_M:
        return _pm_previous_experts(x, topk_weights, topk_ids, state, prenorm, bucketed, pg_xs)
    ps = state['public_experts']
    nx = state['native_experts']
    if prenorm:
        x = F.rms_norm(x, (4096,), ps['prenorm'], 1e-05).to(x.dtype)
    if bucketed:
        nx = state['native_experts']
        lid, pos, counts = (topk_ids, nx['spos'].view(-1)[:M * 8].view(M, 8), nx['cur'])
    else:
        lid = torch.empty((M, 8), device=x.device, dtype=torch.int32)
        pos = torch.empty_like(lid)
        counts = torch.zeros(32, device=x.device, dtype=torch.int32)
        _pm__mopt_public_bucket[triton.cdiv(M * 8, 256),](topk_ids, lid, pos, counts, M * 8, 0, 256)
    ex = _pm__moe_forward(ps, x, lid, pos, counts, M, pg_xs=pg_xs, pg_slots=nx['tslot'] if pg_xs is not None else None, zb=ps['moe_zero_scratch'])
    out = torch.empty_like(x)
    _pm__combine_kernel[M,](ex['y'], ex['rrow'], lid, topk_weights, ps['ones32'], ps['g_post_expert_norm'], out, counts, nx['tslot'], nx['nslot'], ps['moe_zero_scratch'], H=4096, PGK=PG_KMAX if pg_xs is not None else 0, num_warps=8, ZERO_SIZE=ps['moe_zero_scratch'].numel(), ZERO_BLOCK=triton.next_power_of_2(ps['moe_zero_scratch'].numel()), CACHE_HINT=2048 <= M < 8192)
    return out
_TP_FETCH_OLD = '''template <int BM>
DEVI int ub_fetch(const UParams& p) {
  constexpr int IPM = BM / UB_R;
  for (;;) {'''
_TP_FETCH_NEW = '''#ifndef BN_TAILK
#define BN_TAILK 1
#endif
// BN_TAILR: the last BN_TAILK m-tiles to complete come as finer items of BN_TAILR rows (the boundary left after the
// last GEMM tile spreads over more CTAs). An item is UB_BND | row0 | rows << 16.
template <int BM>
DEVI int bn_ipm(const UParams& p, int slot) {
#ifdef BN_TAILR
  return slot >= p.nta - BN_TAILK ? BM / BN_TAILR : BM / UB_R;
#else
  (void)p; (void)slot;
  return BM / UB_R;
#endif
}
template <int BM>
DEVI int ub_fetch(const UParams& p) {
  constexpr int IPM = BM / UB_R;
#ifdef BN_TAILR
  constexpr int IPM2 = BM / BN_TAILR;
  const int ke = p.nta > BN_TAILK ? p.nta - BN_TAILK : 0, nb = ke * IPM, ntot = nb + (p.nta - ke) * IPM2;
#else
  const int ntot = p.nta * IPM;
#endif
  for (;;) {'''
_TP_CLAIM_OLD = '''        int ta1;
        while ((ta1 = ld_acquire(p.rq + t / IPM)) == 0) { }
        const int row0 = (ta1 - 1) * BM + (t % IPM) * UB_R;
        if (row0 < p.M) return UB_BND | row0;'''
_TP_CLAIM_NEW = '''#ifdef BN_TAILR
        const bool late = t >= nb;
        const int slot = late ? ke + (t - nb) / IPM2 : t / IPM, sub = late ? (t - nb) % IPM2 : t % IPM;
        const int rr = late ? BN_TAILR : UB_R;
#else
        const int slot = t / IPM, sub = t % IPM, rr = UB_R;
#endif
        int ta1;
        while ((ta1 = ld_acquire(p.rq + slot)) == 0) { }
        const int row0 = (ta1 - 1) * BM + sub * rr;
        if (row0 < p.M) return UB_BND | row0 | (rr << 16);'''
_TP_REPS = [
    (_TP_FETCH_OLD, _TP_FETCH_NEW, 1),
    (_TP_CLAIM_OLD, _TP_CLAIM_NEW, 1),
    ('''    if (ld_relaxed(p.ctr + 1) >= p.nta * IPM) return -1;''', '''    if (ld_relaxed(p.ctr + 1) >= ntot) return -1;''', 1),
    ('''          red_release_add(p.ctr + 3, IPM);''', '''          red_release_add(p.ctr + 3, bn_ipm<BM>(p, slot));''', 1),
    ('''const int row0 = item & (UB_BND - 1), nr = min(UB_R, p.M - row0);''',
     '''const int row0 = item & 0xffff, nr = min((item >> 16) & 63, p.M - row0);''', 2),
]


def patch_tail(body, tailr, tailk):
    for old, new, n in _TP_REPS:
        assert body.count(old) == n, old[:80]
        body = body.replace(old, new)
    return f'#ifndef BN_TAILR\n#define BN_TAILR {tailr}\n#endif\n#ifndef BN_TAILK\n#define BN_TAILK {tailk}\n#endif\n' + body

_UB_BODY = patch_tail(_UB_BODY, 4, 1)
_D6_BODY = patch_tail(_D6_BODY, 4, 2)
'Explicit cuBLASLt algorithm configs for the dense GEMMs, from an exhaustive AlgoCheck-validated search (algo id x tile x\nstages x cluster x split-K x swizzle x custom option) timed as CUDA-graph replays after a cold L2\n(research/claude/lt/lt_prefill.py). Each config is rebuilt from its attributes in the loaded library and checked with\ncublasLtMatmulAlgoCheck; if that fails the measured heuristic plan stays.'
LT_X_ALGOS = {(16384, 'pooler'): ('nn', (66, 503, 1, 0, 0, 7, 35, 0, 5), True), (16384, 'qkv_gate'): ('nn', (66, 500, 1, 0, 0, 7, 35, 0, 5), True), (16384, 'router512'): ('tn', (66, 408, 1, 0, 0, 3, 35, 0, 5), True), (3012, 'fused'): ('nn', (66, 408, 1, 0, 0, 3, 35, 0, 5), True), (3012, 'o'): ('tn', (66, 408, 1, 0, 0, 3, 35, 0, 5), True), (3012, 'qkv_gate'): ('tn', (66, 496, 1, 0, 0, 5, 35, 0, 2), True), (3012, 'qkv_smt'): ('tn', (66, 408, 1, 0, 0, 1, 35, 0, 6), True), (3012, 'unpooler'): ('tn', (66, 408, 1, 0, 0, 1, 35, 0, 3), True), (753, 'fused'): ('tn', (66, 185, 1, 0, 0, 4, 35, 0, 2), True), (753, 'unpooler'): ('nn', (66, 31, 1, 0, 0, 4, 35, 0, 5), True)}

class DenseLtX:
    """out[m, n] = x[m, k] @ W^T (W [n, k] BF16), FP32 accumulation, BF16 or FP32 output, one explicit algorithm."""

    def __init__(self, library, m, n, k, workspace, settings, out32=False, sm_count=0, wt=None, ws0=False, src_ptr=0):
        lib = library.lib
        v, i_, s_ = (_ct.c_void_p, _ct.c_int, _ct.c_size_t)
        lib.cublasLtMatmulAlgoInit.argtypes = [v, i_, i_, i_, i_, i_, i_, i_, v]
        lib.cublasLtMatmulAlgoInit.restype = i_
        lib.cublasLtMatmulAlgoConfigSetAttribute.argtypes = [v, i_, v, s_]
        lib.cublasLtMatmulAlgoConfigSetAttribute.restype = i_
        lib.cublasLtMatmulAlgoCheck.argtypes = [v] * 8
        lib.cublasLtMatmulAlgoCheck.restype = i_
        self.library, self.m, self.n, self.k, self.out32 = (library, m, n, k, out32)
        self.desc, self.a, self.b, self.c = [_ct.c_void_p() for _ in range(4)]
        library.check(lib.cublasLtMatmulDescCreate(_ct.byref(self.desc), 68, 0), 'descriptor')
        if sm_count:
            smc = _ct.c_int(sm_count)
            library.check(lib.cublasLtMatmulDescSetAttribute(self.desc, 15, _ct.byref(smc), _ct.sizeof(smc)), 'sm count')
        self.wt = wt
        self.src_ptr = src_ptr
        ta = _ct.c_int(0 if wt is not None else 1)
        library.check(lib.cublasLtMatmulDescSetAttribute(self.desc, 3, _ct.byref(ta), _ct.sizeof(ta)), 'transpose A')
        otype = 0 if out32 else 14
        if wt is not None:
            library.check(lib.cublasLtMatrixLayoutCreate(_ct.byref(self.a), 14, n, k, n), 'A layout')
        else:
            library.check(lib.cublasLtMatrixLayoutCreate(_ct.byref(self.a), 14, k, n, k), 'A layout')
        library.check(lib.cublasLtMatrixLayoutCreate(_ct.byref(self.b), 14, k, m, k), 'B layout')
        library.check(lib.cublasLtMatrixLayoutCreate(_ct.byref(self.c), otype, n, m, n), 'C layout')
        self.algo = _DAlgo()
        library.check(lib.cublasLtMatmulAlgoInit(library.handle, 68, 0, 14, 14, otype, otype, int(settings[0]), _ct.byref(self.algo)), 'algo init')
        for attr in range(1, 9):
            val = _ct.c_uint16(int(settings[attr])) if attr >= 7 else _ct.c_uint32(int(settings[attr]))
            library.check(lib.cublasLtMatmulAlgoConfigSetAttribute(_ct.byref(self.algo), attr, _ct.byref(val), _ct.sizeof(val)), 'algo attribute')
        res = _DHeur()
        library.check(lib.cublasLtMatmulAlgoCheck(library.handle, self.desc, self.a, self.b, self.c, self.c, _ct.byref(self.algo), _ct.byref(res)), 'algo check')
        library.check(res.state, 'algo state')
        self.ws_bytes = 0 if ws0 else res.ws
        if self.ws_bytes > workspace.numel():
            raise RuntimeError('cuBLASLt config needs a larger workspace')
        self.ws = workspace
        self.algorithms = [self.algo]
        self.alpha, self.beta = (_ct.c_float(1.0), _ct.c_float(0.0))

    def run(self, x, weight, index=0, out=None):
        if out is None:
            out = torch.empty((self.m, self.n), device=x.device, dtype=torch.float32 if self.out32 else torch.bfloat16)
        if self.wt is not None:
            if weight.data_ptr() != self.src_ptr:
                raise RuntimeError('cuBLASLt nn plan called with a weight other than the one it transposed')
            weight = self.wt
        st = self.library.lib.cublasLtMatmul(self.library.handle, self.desc, _ct.byref(self.alpha), weight.data_ptr(), self.a, x.data_ptr(), self.b, _ct.byref(self.beta), out.data_ptr(), self.c, out.data_ptr(), self.c, _ct.byref(self.algo), self.ws.data_ptr() if self.ws_bytes else None, self.ws_bytes, torch.cuda.current_stream(x.device).cuda_stream)
        self.library.check(st, 'matmul')
        return out

def _ltx(state, m, n, k, key, w, out32=False, sm_count=0):
    """LT_X_ALGOS[key] = (layout, settings, ws0): 'tn' uses W [n, k] as given, 'nn' a transposed copy W^T [k, n];
    ws0 runs the algorithm without a workspace."""
    spec = LT_X_ALGOS.get(key)
    if spec is None:
        return None
    layout, settings, ws0 = (tuple(spec) + (False,))[:3]
    try:
        wt = None
        if layout == 'nn':
            cache = state.setdefault('ltx_wt', {})
            if w.data_ptr() not in cache:
                cache[w.data_ptr()] = w.t().contiguous()
            wt = cache[w.data_ptr()]
        return DenseLtX(state['prefill_lt_library'], m, n, k, state['prefill_lt_workspace'], settings, out32=out32, sm_count=sm_count, wt=wt, ws0=ws0, src_ptr=w.data_ptr())
    except (RuntimeError, AttributeError, OSError):
        return None
_ltx_base_prepare = prepare

def prepare(weights):
    state = _ltx_base_prepare(weights)
    dense = state['dense']
    for (m, name), _ in list(LT_X_ALGOS.items()):
        if not isinstance(name, str) or name not in dense:
            continue
        w = dense[name]
        n, k = w.shape
        plan = _ltx(state, m, n, k, (m, name), w)
        if plan is not None:
            for key in [kk for kk in SK2_LT0_PLANS if kk[:3] == (m, n, k) and not kk[3]]:
                SK2_LT0_PLANS[key] = (plan, 0)
            _PREFILL_LT_PLANS[m, n, k, w.data_ptr()] = (plan, 0)
            for key in [kk for kk in SK2_ROUTE if kk[:3] == (m, n, k) and not kk[3]]:
                del SK2_ROUTE[key]  # this o_proj shape now runs the measured cuBLASLt config instead of sk2
    for m in list(state.get('qkv_smt', {})):
        w = dense['qkv_gate']
        plan = _ltx(state, m, w.shape[0], w.shape[1], (m, 'qkv_smt'), w, sm_count=QKV_SMT[m])
        if plan is not None:
            state['qkv_smt'][m] = (plan, 0)
    for m in FUSED_ALGOS:
        plan = _ltx(state, m, D_EXPERT + 512, HIDDEN, (m, 'fused'), state['pool_route_w'], out32=True)
        if plan is not None:
            state['fused_plans'][m] = (plan, 0)
            if (m, D_EXPERT + 512, HIDDEN, True) in SK2_LT0_PLANS:
                SK2_LT0_PLANS[m, D_EXPERT + 512, HIDDEN, True] = (plan, 0)
    for m in list(state.get('router512_plans', {})):
        plan = _ltx(state, m, 512, HIDDEN, (m, 'router512'), state['router_hilo'], out32=True)
        if plan is not None:
            state['router512_plans'][m] = (plan, 0)
    torch.cuda.synchronize()
    return state

SLA_SRC = 'typedef unsigned int u32;\ntypedef unsigned short u16;\ntypedef unsigned long long u64;\ntypedef unsigned char u8;\n#define DEVI __device__ __forceinline__\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n\n#ifndef SLA_NS\n#define SLA_NS 8\n#endif\n#define CW 3\n#define QB 24\n#ifndef SLA_CREG\n#define SLA_CREG 160\n#endif\n#ifndef SLA_PREG\n#define SLA_PREG 32\n#endif\n#ifndef SLA_PREP\n#define SLA_PREP 0           // 1: exponent codes before the PV wait; 2: also P packed before it (double-buffered P)\n#endif\n#ifndef SLA_PUB\n#define SLA_PUB 1            // 0: fence + release on the Q path; 1: writers fence, warp 1 releases; 2: warp 1 fences too\n#endif\n#ifndef SLA_GPRE\n#define SLA_GPRE 1           // producer-warpgroup warps 2-3 turn the prefetched gates into FP32 sigmoids during the main loop\n#endif\n#ifndef SLA_FMASK\n#define SLA_FMASK 1          // masked tiles: f16 key-offset compare (sign of min(k - lo, hi - k)) instead of integer selects\n#endif\n#ifndef SLA_CACHE_C\n#define SLA_CACHE_C 1        // the EXPQ bias 1080 - 8 m kept in registers, recomputed only on a rescale (same bits)\n#endif\n#ifndef SLA_PP\n#define SLA_PP 0             // 1: consumer warpgroups issue their wgmmas round robin\n#endif\n#ifndef SLA_SPLIT\n#define SLA_SPLIT 0          // 0: s1\'s split (rank 0 gets max(1, (nt - 1) / 2) tiles); 1: rank 0 gets nt / 2; 2: (nt + 1) / 2\n#endif\n\nDEVI u32 smem_addr(const void* p) {\n  u32 r;\n  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));\n  return r;\n}\nDEVI void mbar_init(u32 bar, u32 count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");\n}\nDEVI void mbar_arrive_tx(u32 bar, u32 bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");\n}\nDEVI void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{ .reg .pred P1; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; bra WAIT_%=; DONE_%=: }"\n               :: "r"(bar), "r"(parity) : "memory");\n}\nDEVI void mbar_wait_cl(u32 bar, u32 parity) {\n  asm volatile("{ .reg .pred P1; WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; bra WAIT_%=; DONE_%=: }"\n               :: "r"(bar), "r"(parity) : "memory");\n}\nDEVI void mbar_arrive_if(u32 bar, int pred) {\n  asm volatile("{ .reg .pred P1; setp.ne.b32 P1, %1, 0; @P1 mbarrier.arrive.shared::cta.b64 _, [%0]; }"\n               :: "r"(bar), "r"(pred) : "memory");\n}\nDEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\nDEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\nDEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\nDEVI void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }\nDEVI u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }\nDEVI void st_async4(u32 a, float x, float y, float z, float w, u32 bar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n               :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(bar) : "memory");\n}\nDEVI void st_async1(u32 a, float x, u32 bar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(a), "f"(x), "r"(bar) : "memory");\n}\nDEVI int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }\nDEVI void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }\n\nDEVI u64 desc_k(u32 saddr) {\n  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(512 >> 4) << 32) | ((u64)2 << 62);\n}\nDEVI u64 desc_v(u32 saddr) {\n  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);\n}\nDEVI void wgmma_qk_h(u32 (&h)[16][2], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, int accumulate) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, %36, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"\n               " {%32,%33,%34,%35}, %37, p, 1, 1; }"\n               : "+r"(h[0][0]), "+r"(h[0][1]), "+r"(h[1][0]), "+r"(h[1][1]), "+r"(h[2][0]), "+r"(h[2][1]), "+r"(h[3][0]), "+r"(h[3][1]),\n                 "+r"(h[4][0]), "+r"(h[4][1]), "+r"(h[5][0]), "+r"(h[5][1]), "+r"(h[6][0]), "+r"(h[6][1]), "+r"(h[7][0]), "+r"(h[7][1]),\n                 "+r"(h[8][0]), "+r"(h[8][1]), "+r"(h[9][0]), "+r"(h[9][1]), "+r"(h[10][0]), "+r"(h[10][1]), "+r"(h[11][0]), "+r"(h[11][1]),\n                 "+r"(h[12][0]), "+r"(h[12][1]), "+r"(h[13][0]), "+r"(h[13][1]), "+r"(h[14][0]), "+r"(h[14][1]), "+r"(h[15][0]), "+r"(h[15][1])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(accumulate), "l"(desc));\n}\nDEVI void wgmma_pv(float (&o)[9][4], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {\n  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "\n               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"\n               " {%36,%37,%38,%39}, %40, p, 1, 1; }"\n               : "+f"(o[0][0]), "+f"(o[0][1]), "+f"(o[0][2]), "+f"(o[0][3]), "+f"(o[1][0]), "+f"(o[1][1]), "+f"(o[1][2]), "+f"(o[1][3]),\n                 "+f"(o[2][0]), "+f"(o[2][1]), "+f"(o[2][2]), "+f"(o[2][3]), "+f"(o[3][0]), "+f"(o[3][1]), "+f"(o[3][2]), "+f"(o[3][3]),\n                 "+f"(o[4][0]), "+f"(o[4][1]), "+f"(o[4][2]), "+f"(o[4][3]), "+f"(o[5][0]), "+f"(o[5][1]), "+f"(o[5][2]), "+f"(o[5][3]),\n                 "+f"(o[6][0]), "+f"(o[6][1]), "+f"(o[6][2]), "+f"(o[6][3]), "+f"(o[7][0]), "+f"(o[7][1]), "+f"(o[7][2]), "+f"(o[7][3]),\n                 "+f"(o[8][0]), "+f"(o[8][1]), "+f"(o[8][2]), "+f"(o[8][3])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n}\nDEVI u32 h2max(u32 a, u32 b) { u32 r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }\nDEVI u32 h2min(u32 a, u32 b) { u32 r; asm("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }\nDEVI u32 h2add(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }\n__host__ __device__ constexpr int ilog2c(int v) { return v >= 2 ? 1 + ilog2c(v >> 1) : 0; }\n__host__ __device__ constexpr u32 h16i(int v) {\n  return v == 0 ? 0u : ((u32)(ilog2c(v) + 15) << 10) | ((u32)(v << (10 - ilog2c(v))) & 0x3FFu);\n}\nDEVI u32 h2fma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }\nDEVI u32 prmt_b(u32 a, u32 b, u32 sel) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }\nDEVI u32 f2_to_h2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }\nDEVI float h2_hi_f(u32 a) { return __half2float(__ushort_as_half((u16)(a >> 16))); }\nDEVI float h2_lo_f(u32 a) { return __half2float(__ushort_as_half((u16)(a & 0xFFFF))); }\nDEVI float ex2_mufu(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }\nDEVI float bf_lo_f(u32 x) { return __uint_as_float(x << 16); }\nDEVI float bf_hi_f(u32 x) { return __uint_as_float(x & 0xFFFF0000u); }\nDEVI u16 f2_to_e4m3x2(float lo, float hi) {\n  u16 r;\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));\n  return r;\n}\ntemplate <int NA> DEVI void pin(float (&a)[NA][4]) {\n#pragma unroll\n  for (int i = 0; i < NA; ++i)\n#pragma unroll\n    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(a[i][j]) :: "memory");\n}\n#ifdef SLA_TRACE\nDEVI u64 gtimer_ns() { u64 t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }\nDEVI u64 clk64() { u64 t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return t; }\n#define STR(k) do { if (threadIdx.x == 128) { p.trace[blockIdx.x * 64 + 2 * (k)] = gtimer_ns(); p.trace[blockIdx.x * 64 + 2 * (k) + 1] = clk64(); } } while (0)\n#define STRT(k) do { if (threadIdx.x == 128 && (k) < 24) { p.trace[blockIdx.x * 64 + 16 + (k)] = gtimer_ns(); } } while (0)\n#else\n#define STR(k) do {} while (0)\n#define STRT(k) do {} while (0)\n#endif\n\nstruct SlaP {\n  const __nv_bfloat16* qkv;    // [T][2304]\n  const u8* q8;                // non-fused: [T][16][64] FP8 from qkv_post2\n  u8* k_cache;\n  u8* v_cache;\n  const long long* cache_loc;\n  const int* page_table;\n  const int* seq_lens;\n  const float* k_scale;\n  const float* v_scale;\n  const float* inv_freq;\n  const float* rope_tab;\n  u8* kp;\n  u8* vp;\n  __nv_bfloat16* out;          // [T][1024]\n  int* sync;                   // [0] pack done, [1] exit count, [2 + 2 b + h] new keys published (per request, head)\n  u64* trace;\n  int B, L, window, rope, page, max_pages, nta, nqb, npos, nblk_pack, flagjoin, fused;\n  float qscale;\n};\n\nDEVI int base_tile(const SlaP& p, int L0) { return p.window ? max(0, L0 - (p.window - 1)) / 128 : 0; }\n\n// ---------------------------------------------------------------------------------------------\nDEVI u32 prmt(u32 a, u32 b, u32 sel) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }\nextern "C" __global__ void __launch_bounds__(256) sla_pack(SlaP p) {\n  __shared__ u32 vsw[128 * 17];\n  const int nblk = p.B * 2 * p.nta;\n  const int tid = threadIdx.x;\n  bool work = (int)blockIdx.x < nblk;\n  if (!work) {\n    const int b = blockIdx.x - nblk;\n    if (tid < 2) p.sync[2 + 2 * b + tid] = 0;\n  }\n  int tile = 0, h = 0, b = 0, L0 = 0, total = 0, lo_req = 0, k0 = 0;\n  if (work) {\n    tile = blockIdx.x % p.nta; h = (blockIdx.x / p.nta) & 1; b = blockIdx.x / (2 * p.nta);\n    L0 = p.seq_lens[b];\n    total = L0 + p.L;\n    lo_req = p.window ? max(0, L0 - (p.window - 1)) : 0;\n    k0 = (base_tile(p, L0) + tile) * 128;\n    if (k0 >= total) work = false;\n    if (k0 >= L0 && k0 + 128 <= total) work = false;   // all new keys: the attention CTAs pack them\n  }\n  if (work) {\n    u8* kd = p.kp + ((size_t)(b * 2 + h) * p.nta + tile) * 8192;\n    u8* vd = p.vp + ((size_t)(b * 2 + h) * p.nta + tile) * 8192;\n    const bool mixed = k0 + 128 > L0;\n    int pg[2];\n    bool ok[2];\n#pragma unroll\n    for (int r = 0; r < 2; ++r) {\n      const int pos = k0 + ((tid + 256 * r) >> 2);\n      ok[r] = pos < total && pos >= lo_req;\n      pg[r] = ok[r] ? __ldg(p.page_table + b * p.max_pages + pos / p.page) : 0;\n    }\n    uint4 kv[2], vv[2];\n#pragma unroll\n    for (int r = 0; r < 2; ++r) {\n      const int u = tid + 256 * r, kk = u >> 2, c = u & 3, pos = k0 + kk;\n      kv[r] = vv[r] = make_uint4(0, 0, 0, 0);\n      if (ok[r]) {\n        const long long rowi = (long long)pg[r] * p.page + pos % p.page;\n        kv[r] = __ldg(reinterpret_cast<const uint4*>(p.k_cache + rowi * 128 + h * 64 + c * 16));\n        vv[r] = __ldg(reinterpret_cast<const uint4*>(p.v_cache + rowi * 128 + h * 64 + c * 16));\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < 2; ++r) {\n      const int u = tid + 256 * r, kk = u >> 2, c = u & 3, pos = k0 + kk;\n      if (!(mixed && pos >= L0 && pos < total)) *reinterpret_cast<uint4*>(kd + kk * 64 + ((c ^ ((kk >> 1) & 3)) << 4)) = kv[r];\n      u32* vrow = vsw + kk * 17 + c * 4;\n      vrow[0] = vv[r].x; vrow[1] = vv[r].y; vrow[2] = vv[r].z; vrow[3] = vv[r].w;\n    }\n    __syncthreads();\n    if (tid < 128) {\n      const int w = tid & 15, un = tid >> 4;\n      u32 x[16];\n#pragma unroll\n      for (int e = 0; e < 16; ++e) x[e] = vsw[(16 * un + e) * 17 + w];\n      u32 o[4][4];\n#pragma unroll\n      for (int q = 0; q < 4; ++q) {\n        const u32 t0 = prmt(x[2 * q], x[2 * q + 1], 0x5140), t1 = prmt(x[2 * q], x[2 * q + 1], 0x7362);\n        const u32 t2 = prmt(x[2 * q + 8], x[2 * q + 9], 0x5140), t3 = prmt(x[2 * q + 8], x[2 * q + 9], 0x7362);\n        o[0][q] = prmt(t0, t2, 0x5410); o[1][q] = prmt(t0, t2, 0x7632);\n        o[2][q] = prmt(t1, t3, 0x5410); o[3][q] = prmt(t1, t3, 0x7632);\n      }\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        const int d = 4 * w + j;\n        u8* dst = vd + d * 128 + ((un ^ (d & 7)) << 4);\n        if (!mixed) {\n          *reinterpret_cast<uint4*>(dst) = make_uint4(o[j][0], o[j][1], o[j][2], o[j][3]);\n        } else {\n#pragma unroll\n          for (int e = 0; e < 16; ++e) {\n            const int pos = k0 + 16 * un + 2 * (e >> 2) + (e & 1) + 8 * ((e >> 1) & 1);\n            if (!(pos >= L0 && pos < total)) dst[e] = (u8)(o[j][e >> 2] >> (8 * (e & 3)));\n          }\n        }\n      }\n    }\n  }\n  if (p.flagjoin) {\n    asm volatile("fence.proxy.async.global;" ::: "memory");\n    __syncthreads();\n    if (tid == 0) { __threadfence(); red_release_add(p.sync, 1); }\n  }\n}\n\n// ---------------------------------------------------------------------------------------------\nDEVI void post_vec(const SlaP& p, uint4 raw, int hv, float (&cs)[4], float (&sn)[4], u32& lo, u32& hi, float cq, float ik, float iv) {\n  const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);\n  float x[8];\n#pragma unroll\n  for (int k = 0; k < 4; ++k) { x[2 * k] = __low2float(h2[k]); x[2 * k + 1] = __high2float(h2[k]); }\n  float ss = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) ss += x[k] * x[k];\n  ss += __shfl_xor_sync(0xffffffff, ss, 1);\n  ss += __shfl_xor_sync(0xffffffff, ss, 2);\n  ss += __shfl_xor_sync(0xffffffff, ss, 4);\n  if (hv < 18) {\n    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);\n#pragma unroll\n    for (int k = 0; k < 8; ++k) x[k] *= r;\n    if (p.rope) {\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        const float y0 = x[2 * k] * cs[k] - x[2 * k + 1] * sn[k], y1 = x[2 * k] * sn[k] + x[2 * k + 1] * cs[k];\n        x[2 * k] = y0; x[2 * k + 1] = y1;\n      }\n    }\n  }\n  const float sc = hv < 16 ? cq : (hv < 18 ? ik : iv);\n  lo = (u32)f2_to_e4m3x2(x[0] * sc, x[1] * sc) | ((u32)f2_to_e4m3x2(x[2] * sc, x[3] * sc) << 16);\n  hi = (u32)f2_to_e4m3x2(x[4] * sc, x[5] * sc) | ((u32)f2_to_e4m3x2(x[6] * sc, x[7] * sc) << 16);\n}\ntemplate <bool ROPE> DEVI void post_q(uint4 raw, const float (&cs)[4], const float (&sn)[4], u32& lo, u32& hi, float cq) {\n  const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);\n  float x[8];\n#pragma unroll\n  for (int k = 0; k < 4; ++k) { x[2 * k] = __low2float(h2[k]); x[2 * k + 1] = __high2float(h2[k]); }\n  float ss = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) ss += x[k] * x[k];\n  ss += __shfl_xor_sync(0xffffffff, ss, 1);\n  ss += __shfl_xor_sync(0xffffffff, ss, 2);\n  ss += __shfl_xor_sync(0xffffffff, ss, 4);\n  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);\n#pragma unroll\n  for (int k = 0; k < 8; ++k) x[k] *= r;\n  if (ROPE) {\n#pragma unroll\n    for (int k = 0; k < 4; ++k) {\n      const float y0 = x[2 * k] * cs[k] - x[2 * k + 1] * sn[k], y1 = x[2 * k] * sn[k] + x[2 * k + 1] * cs[k];\n      x[2 * k] = y0; x[2 * k + 1] = y1;\n    }\n  }\n  lo = (u32)f2_to_e4m3x2(x[0] * cq, x[1] * cq) | ((u32)f2_to_e4m3x2(x[2] * cq, x[3] * cq) << 16);\n  hi = (u32)f2_to_e4m3x2(x[4] * cq, x[5] * cq) | ((u32)f2_to_e4m3x2(x[6] * cq, x[7] * cq) << 16);\n}\ntemplate <bool ROPE> DEVI void post_kv(uint4 raw, bool isv, const float (&cs)[4], const float (&sn)[4], u32& lo, u32& hi, float ik, float iv) {\n  const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);\n  float x[8], xr[8];\n#pragma unroll\n  for (int k = 0; k < 4; ++k) { x[2 * k] = __low2float(h2[k]); x[2 * k + 1] = __high2float(h2[k]); }\n  float ss = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) ss += x[k] * x[k];\n  ss += __shfl_xor_sync(0xffffffff, ss, 1);\n  ss += __shfl_xor_sync(0xffffffff, ss, 2);\n  ss += __shfl_xor_sync(0xffffffff, ss, 4);\n  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);\n#pragma unroll\n  for (int k = 0; k < 8; ++k) xr[k] = x[k] * r;\n  if (ROPE) {\n#pragma unroll\n    for (int k = 0; k < 4; ++k) {\n      const float y0 = xr[2 * k] * cs[k] - xr[2 * k + 1] * sn[k], y1 = xr[2 * k] * sn[k] + xr[2 * k + 1] * cs[k];\n      xr[2 * k] = y0; xr[2 * k + 1] = y1;\n    }\n  }\n#pragma unroll\n  for (int k = 0; k < 8; ++k) x[k] = isv ? x[k] : xr[k];\n  const float sc = isv ? iv : ik;\n  lo = (u32)f2_to_e4m3x2(x[0] * sc, x[1] * sc) | ((u32)f2_to_e4m3x2(x[2] * sc, x[3] * sc) << 16);\n  hi = (u32)f2_to_e4m3x2(x[4] * sc, x[5] * sc) | ((u32)f2_to_e4m3x2(x[6] * sc, x[7] * sc) << 16);\n}\nstruct P0T { static constexpr bool v = true; };\nstruct P0F { static constexpr bool v = false; };\nDEVI void rope_cs(const SlaP& p, int pos, int sub, float (&cs)[4], float (&sn)[4]) {\n  if (pos < p.npos) {\n    const float4* tb = reinterpret_cast<const float4*>(p.rope_tab + ((size_t)pos * 32 + 4 * sub) * 2);\n    const float4 a = tb[0], c = tb[1];\n    cs[0] = a.x; sn[0] = a.y; cs[1] = a.z; sn[1] = a.w; cs[2] = c.x; sn[2] = c.y; cs[3] = c.z; sn[3] = c.w;\n  } else {\n#pragma unroll\n    for (int k = 0; k < 4; ++k) sincosf((float)pos * p.inv_freq[4 * sub + k], &sn[k], &cs[k]);\n  }\n}\n\n// ---------------------------------------------------------------------------------------------\n#define OFF_Q (SLA_NS * 18432)\n#define OFF_G (OFF_Q + 12288)\n#define OFF_GF (OFF_G + 12288)\n#define OFF_X (OFF_GF + 24576)\n#define OFF_XL (OFF_X + 384 * 64)\n#define OFF_BAR (OFF_XL + 384 * 4)\n#define SLA_SMEM (OFF_BAR + 16 * SLA_NS + 64)   // barriers: full/empty [NS], gate, exchange, sigmoid\n\nextern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128 * (1 + CW), 1) sla_fwd(SlaP p) {\n  STR(0);\n  extern __shared__ __align__(1024) u8 smem[];\n  const u32 sbase = smem_addr(smem);\n  const u32 bars = sbase + OFF_BAR;\n  const u32 gbar = bars + 16 * SLA_NS, xbar = gbar + 8, sbar = gbar + 16;\n  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;\n  const int rank = blockIdx.x & 1, u = blockIdx.x >> 1;\n  const int b = u / (2 * p.nqb), rr = u % (2 * p.nqb), h = rr / p.nqb, qb = rr % p.nqb;\n  if (tid == 0) {\n    for (int s = 0; s < SLA_NS; ++s) {\n      mbar_init(bars + 16 * s, 1);\n      mbar_init(bars + 16 * s + 8, CW);\n    }\n    mbar_init(gbar, 1);\n    mbar_init(xbar, 1);\n    mbar_init(sbar, 2);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  for (int i = tid; i < SLA_NS * 256; i += blockDim.x)\n    reinterpret_cast<u32*>(smem + (i >> 8) * 18432 + 16384)[i & 255] = 0x38383838u;\n  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n  __syncthreads();\n  if (tid == 128) mbar_arrive_tx(xbar, 384 * 68);   // the partner\'s 384 threads x 68 bytes\n  asm volatile("barrier.cluster.arrive;" ::: "memory");\n  if (!p.fused) asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: qkv_post2\'s q8 / new keys\n  const int L0 = p.seq_lens[b];\n  const int i0 = qb * QB, i1 = min(i0 + QB, p.L);\n  const int lo = p.window ? max(0, L0 + i0 - (p.window - 1)) : 0, hi = L0 + i1;\n  const int bt = base_tile(p, L0);\n  const int nt = (hi + 127) / 128 - lo / 128;\n#if SLA_SPLIT == 0\n  const int mid = max(1, (nt - 1) / 2);\n#elif SLA_SPLIT == 1\n  const int mid = max(1, nt / 2);\n#else\n  const int mid = max(1, (nt + 1) / 2);\n#endif\n  const int t0 = rank ? mid : 0, n = rank ? nt - mid : mid;\n  const int tfirst = lo / 128 - bt + t0;\n\n  if (wg == 0) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(SLA_PREG) : "memory");\n#if SLA_PUB\n    if (p.fused && (tid >> 5) == 1) {\n      asm volatile("bar.sync 2, 96;" ::: "memory");\n      if (tid == 32) {\n#if SLA_PUB == 2\n        asm volatile("fence.proxy.async.global;" ::: "memory");\n#endif\n        red_release_add(p.sync + 2 + 2 * b + h, 1);\n      }\n      return;\n    }\n#endif\n#if SLA_GPRE\n    if ((tid >> 5) >= 2) {\n      mbar_wait(gbar, 0);\n      const u32* g32 = reinterpret_cast<const u32*>(smem + OFF_G);\n      float2* gf = reinterpret_cast<float2*>(smem + OFF_GF);\n      for (int i = tid - 64; i < 12 * 256; i += 64) {\n        const u32 gv = g32[i];\n        gf[i] = make_float2(__fdividef(1.f, 1.f + __expf(-bf_lo_f(gv))), __fdividef(1.f, 1.f + __expf(-bf_hi_f(gv))));\n      }\n      __syncwarp();\n      if ((tid & 31) == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(sbar) : "memory");\n      return;\n    }\n#endif\n    if (p.fused && (tid >> 5) >= 2) {\n      const int ht = tid - 64;\n      long long rw[3];\n#pragma unroll\n      for (int k = 0; k < 3; ++k) {\n        const int gp = i0 + 12 * rank + ((ht + 64 * k) >> 4);\n        rw[k] = gp < p.L ? p.cache_loc[b * p.L + gp] : 0;\n      }\n      asm volatile("bar.sync 3, 448;" ::: "memory");\n#pragma unroll\n      for (int k = 0; k < 3; ++k) {\n        const int qq = ht + 64 * k, sub = qq & 7, isv = (qq >> 3) & 1, cw = qq >> 4;\n        const int gp = i0 + 12 * rank + cw;\n        if (gp < p.L) {\n          const uint2 w = *reinterpret_cast<const uint2*>(smem + OFF_GF + qq * 8);\n          *reinterpret_cast<uint2*>((isv ? p.v_cache : p.k_cache) + rw[k] * 128 + h * 64 + 8 * sub) = w;\n          const int pos = L0 + gp;\n          const int tl = pos / 128 - bt, kk = pos & 127;\n          const size_t tix = (size_t)(b * 2 + h) * p.nta + tl;\n          if (!isv) {\n            *reinterpret_cast<uint2*>(p.kp + tix * 8192 + kk * 64 + ((((sub >> 1) ^ ((kk >> 1) & 3))) << 4) + 8 * (sub & 1)) = w;\n          } else {\n            const int un = kk >> 4, kr = kk & 15;\n            const int e = 4 * ((kr & 7) >> 1) + 2 * (kr >> 3) + (kr & 1);\n            u8* vb_ = p.vp + tix * 8192 + e;\n            const u32 wv[2] = {w.x, w.y};\n#pragma unroll\n            for (int q = 0; q < 8; ++q) {\n              const int d = 8 * sub + q;\n              vb_[d * 128 + ((un ^ (d & 7)) << 4)] = (u8)(wv[q >> 2] >> (8 * (q & 3)));\n            }\n          }\n        }\n      }\n      asm volatile("fence.proxy.async.global;" ::: "memory");\n      asm volatile("bar.arrive 2, 96;" ::: "memory");\n      return;\n    }\n    if (tid != 0) return;\n    if (p.flagjoin) { while (ld_acquire(p.sync) < p.nblk_pack) { } asm volatile("fence.proxy.async.global;" ::: "memory"); }\n    const int need = 2 * p.nqb;\n    bool rdy = !p.fused, gdc = !p.fused;\n    const size_t tix0 = (size_t)(b * 2 + h) * p.nta + tfirst;\n    auto gates = [&]() {\n      if (!gdc) { asm volatile("griddepcontrol.wait;" ::: "memory"); gdc = true; }\n      int nv = 0;\n      for (int k = 0; k < 12; ++k) nv += (i0 + 2 * k + rank < p.L);\n      mbar_arrive_tx(gbar, nv * 1024);\n      for (int k = 0; k < 12; ++k) {\n        const int ti = i0 + 2 * k + rank;\n        if (ti < p.L) bulk_g2s(sbase + OFF_G + k * 1024, p.qkv + (size_t)(b * p.L + ti) * 2304 + 1280 + h * 512, 1024, gbar);\n      }\n    };\n    if (n <= 0) gates();\n    for (int j = 0; j < n; ++j) {\n      const int st = j % SLA_NS;\n      const bool isnew = (bt + tfirst + j) * 128 + 128 > L0;\n      if (!gdc && (isnew || j >= SLA_NS)) {\n        asm volatile("griddepcontrol.wait;" ::: "memory");\n        gdc = true;\n      }\n      if (isnew && !rdy) {\n        while (ld_acquire(p.sync + 2 + 2 * b + h) < need) { }\n        asm volatile("fence.proxy.async.global;" ::: "memory");\n        rdy = true;\n      }\n      if (j >= SLA_NS) mbar_wait(bars + 16 * st + 8, ((j / SLA_NS) & 1) ^ 1);\n      const u32 full = bars + 16 * st;\n      mbar_arrive_tx(full, 16384);\n      bulk_g2s(sbase + st * 18432, p.kp + (tix0 + j) * 8192, 8192, full);\n      bulk_g2s(sbase + st * 18432 + 8192, p.vp + (tix0 + j) * 8192, 8192, full);\n      if (j == min(n, SLA_NS) - 1) gates();\n    }\n    return;\n  }\n\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(SLA_CREG) : "memory");\n  const float vsc_epi = p.v_scale[0];\n  const int c = wg - 1, warp = lt >> 5, lane = lt & 31;\n  const int g = lane >> 2, tq = lane & 3;\n  const int tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;\n  const int head = g;\n  const int ia = i0 + tok_a, ib = i0 + tok_b;\n  const bool va = ia < p.L, vb = ib < p.L;\n  const int pa = L0 + ia, pb = L0 + ib;\n  const int hg = h * 8 + head;\n  u32 qa[2][4];\n  if (p.fused) {\n    const int cw = c * 4 + warp, sub = lane & 7, hvl = lane >> 3;\n    const int tq0 = 2 * cw, tq1 = 2 * cw + 1, tp = 12 * rank + cw;      // tokens in the block\n    const int gq0 = i0 + tq0, gq1 = i0 + tq1, gp = i0 + tp;\n    const bool vq0 = gq0 < p.L, vq1 = gq1 < p.L, vp_ = gp < p.L && hvl < 2;\n    float cs0[4], sn0[4], cs1[4], sn1[4], csp[4], snp[4];\n    if (p.rope) {\n      rope_cs(p, L0 + (vq0 ? gq0 : 0), sub, cs0, sn0);\n      rope_cs(p, L0 + (vq1 ? gq1 : 0), sub, cs1, sn1);\n      rope_cs(p, L0 + (gp < p.L ? gp : 0), sub, csp, snp);\n    }\n    const long long rowi = gp < p.L ? p.cache_loc[b * p.L + gp] : 0;\n    const float ks_ = p.k_scale[0], vs_ = p.v_scale[0];\n    const float cq = p.qscale * ks_, ik = 1.f / ks_, iv = 1.f / vs_;\n    asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: the projection\n    STR(1);\n    uint4 raw[5];\n    const __nv_bfloat16* r0 = p.qkv + (size_t)(b * p.L + (vq0 ? gq0 : 0)) * 2304;\n    const __nv_bfloat16* r1 = p.qkv + (size_t)(b * p.L + (vq1 ? gq1 : 0)) * 2304;\n    const __nv_bfloat16* rp = p.qkv + (size_t)(b * p.L + (gp < p.L ? gp : 0)) * 2304;\n    raw[0] = *reinterpret_cast<const uint4*>(r0 + (h * 8 + hvl) * 64 + 8 * sub);\n    raw[1] = *reinterpret_cast<const uint4*>(r0 + (h * 8 + 4 + hvl) * 64 + 8 * sub);\n    raw[2] = *reinterpret_cast<const uint4*>(r1 + (h * 8 + hvl) * 64 + 8 * sub);\n    raw[3] = *reinterpret_cast<const uint4*>(r1 + (h * 8 + 4 + hvl) * 64 + 8 * sub);\n    const int hvp = (hvl & 1) ? 18 + h : 16 + h;\n    raw[4] = *reinterpret_cast<const uint4*>(rp + hvp * 64 + 8 * sub);\n#ifdef SLA_TRACE\n    if (threadIdx.x == 128) { asm volatile("" :: "r"(raw[0].x), "r"(raw[4].x)); p.trace[blockIdx.x * 64 + 12] = gtimer_ns() + (raw[0].x & raw[4].x & 0); }\n#endif\n    u8* sq = smem + OFF_Q;\n    const bool isv = (hvl & 1) != 0;\n    auto produce = [&](auto rope_tag) {\n      constexpr bool RP = decltype(rope_tag)::v;\n      u32 ql[4], qh[4], kl, kh;\n#pragma unroll\n      for (int ps = 0; ps < 4; ++ps) post_q<RP>(raw[ps], ps < 2 ? cs0 : cs1, ps < 2 ? sn0 : sn1, ql[ps], qh[ps], cq);\n      post_kv<RP>(raw[4], isv, csp, snp, kl, kh, ik, iv);\n      if (hvl < 2) *reinterpret_cast<uint2*>(smem + OFF_GF + ((cw * 2 + hvl) * 8 + sub) * 8) = make_uint2(kl, kh);\n#pragma unroll\n      for (int ps = 0; ps < 4; ++ps) {\n        const bool v = ps < 2 ? vq0 : vq1;\n        const int tk = ps < 2 ? tq0 : tq1, hd = 4 * (ps & 1) + hvl;\n        *reinterpret_cast<uint2*>(sq + tk * 512 + hd * 64 + 8 * sub) = v ? make_uint2(ql[ps], qh[ps]) : make_uint2(0u, 0u);\n      }\n    };\n    if (p.rope) produce(P0T{}); else produce(P0F{});\n#ifdef SLA_TRACE\n    if (threadIdx.x == 128) p.trace[blockIdx.x * 64 + 14] = gtimer_ns();\n#endif\n    __syncwarp();   // each warp\'s Q rows are exactly the tokens it produced (tq0, tq1 = tok_a, tok_b)\n    asm volatile("bar.arrive 3, 448;" ::: "memory");   // K/V staged: the store warps may go\n    const u8* ra = sq + tok_a * 512 + head * 64;\n    const u8* rb = sq + tok_b * 512 + head * 64;\n#pragma unroll\n    for (int ks = 0; ks < 2; ++ks) {\n      qa[ks][0] = *reinterpret_cast<const u32*>(ra + 32 * ks + 4 * tq);\n      qa[ks][1] = *reinterpret_cast<const u32*>(rb + 32 * ks + 4 * tq);\n      qa[ks][2] = *reinterpret_cast<const u32*>(ra + 32 * ks + 16 + 4 * tq);\n      qa[ks][3] = *reinterpret_cast<const u32*>(rb + 32 * ks + 16 + 4 * tq);\n    }\n  } else {\n    STR(1);\n    const u8* ra = p.q8 + ((size_t)(b * p.L + ia) * 16 + hg) * 64;\n    const u8* rb = p.q8 + ((size_t)(b * p.L + ib) * 16 + hg) * 64;\n#pragma unroll\n    for (int ks = 0; ks < 2; ++ks) {\n      qa[ks][0] = va ? *reinterpret_cast<const u32*>(ra + 32 * ks + 4 * tq) : 0u;\n      qa[ks][1] = vb ? *reinterpret_cast<const u32*>(rb + 32 * ks + 4 * tq) : 0u;\n      qa[ks][2] = va ? *reinterpret_cast<const u32*>(ra + 32 * ks + 16 + 4 * tq) : 0u;\n      qa[ks][3] = vb ? *reinterpret_cast<const u32*>(rb + 32 * ks + 16 + 4 * tq) : 0u;\n    }\n  }\n  STR(2);\n#ifdef SLA_TRIG\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n  const u64 dk0 = desc_k(sbase), dv0 = desc_v(sbase + 8192);\n  float o[9][4];\n#pragma unroll\n  for (int j = 0; j < 9; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;\n  float la = 0.f, lb = 0.f;\n  float ma = -1e30f, mb = -1e30f;\n  float sca = 1.f, scb = 1.f;\n  bool resc = false;\n#if SLA_CACHE_C\n  u32 cha_c, chb_c;\n  { const float c0 = 1080.f - 8.f * fminf(fmaxf(ma, -1000.f), 1000.f); cha_c = chb_c = f2_to_h2(c0, c0); }\n#endif\n  const int wa_lo = p.window ? pa - (p.window - 1) : 0, wb_lo = p.window ? pb - (p.window - 1) : 0;\n  const int pmin = L0 + i0, pmax = L0 + i1 - 1;\n  u32 pf[4][4];\n  auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {\n    const u32 st = (u32)jt % SLA_NS;\n    mbar_wait(bars + 16 * st, ((u32)jt / SLA_NS) & 1);\n    const u64 dk = dk0 + (u64)(st * (18432 >> 4));\n    wg_fence();\n    wgmma_qk_h(hs, qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk, 0);\n    wgmma_qk_h(hs, qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + 2, 1);\n    wg_commit();\n  };\n  auto issue_pv = [&](int jt) {\n    const u64 dv = dv0 + (u64)(((u32)jt % SLA_NS) * (18432 >> 4));\n#pragma unroll\n    for (int kc = 0; kc < 4; ++kc)\n      wgmma_pv(o, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);\n    wg_commit();\n  };\n  auto softmax_h = [&](u32 (&hs)[16][2], int jt) {\n#ifdef SLA_ABL_SOFT\n    return;   // ablation (timing only, wrong output): no softmax at all\n#endif\n    const int k0 = (bt + tfirst + jt) * 128;\n#ifdef SLA_ABL_MASK\n    const bool masked = false;   // ablation (timing only)\n#else\n    const bool masked = (k0 + 127 > pmin) || (p.window && k0 < pmax - (p.window - 1));\n#endif\n    const bool m_tc = k0 + 127 > pmin, m_tw = p.window && k0 < pmax - (p.window - 1);\n    if (masked && m_tc != m_tw) {\n      const int ofs = -k0 - 2 * tq - (m_tc ? 0 : 1);\n      const int da = (m_tc ? pa : wa_lo) + ofs, db = (m_tc ? pb : wb_lo) + ofs;\n      const int sgn = m_tc ? -1 : 1, c0 = m_tc ? 127 : 128;\n      const u32 dof = m_tc ? 0x03020100u : 0xFCFDFF00u, stp = m_tc ? 0x04040404u : 0xFBFBFBFCu;\n      auto m_w = [&](int d) -> u32 { const int q = min(max(d >> 3, -100), 100); return (u32)(c0 + sgn * q) * 0x01010101u + dof; };\n      u32 a0 = m_w(da), a1 = m_w(da - 1), b0 = m_w(db), b1 = m_w(db - 1);\n#pragma unroll\n      for (int g4 = 0; g4 < 4; ++g4) {\n#pragma unroll\n        for (int k = 0; k < 4; ++k) {\n          const int n8 = 4 * g4 + k;\n          const u32 sel = (0x88u + 0x11u * k) | ((0xCCu + 0x11u * k) << 8);\n          const u32 ma = prmt_b(a0, a1, sel), mb = prmt_b(b0, b1, sel);\n          hs[n8][0] = (hs[n8][0] & ~ma) | (0xFC00FC00u & ma);\n          hs[n8][1] = (hs[n8][1] & ~mb) | (0xFC00FC00u & mb);\n        }\n        a0 += stp; a1 += stp; b0 += stp; b1 += stp;\n      }\n    } else if (masked) {\n#if SLA_FMASK\n      const int ba = k0 + 2 * tq;\n      const float loa = (float)min(max(wa_lo - ba, -4), 132), hia = (float)min(max(pa - ba, -4), 132);\n      const float lob = (float)min(max(wb_lo - ba, -4), 132), hib = (float)min(max(pb - ba, -4), 132);\n      const u32 nla = f2_to_h2(-loa, -loa), ha2 = f2_to_h2(hia, hia), nlb = f2_to_h2(-lob, -lob), hb2 = f2_to_h2(hib, hib);\n#pragma unroll\n      for (int n8 = 0; n8 < 16; ++n8) {\n        const u32 ko = h16i(8 * n8) | (h16i(8 * n8 + 1) << 16), nko = ko ^ 0x80008000u;\n        const u32 va = h2min(h2add(ko, nla), h2add(ha2, nko)), vb = h2min(h2add(ko, nlb), h2add(hb2, nko));\n        const u32 sa = prmt_b(va, 0u, 0xBB99), sb = prmt_b(vb, 0u, 0xBB99);\n        hs[n8][0] = (hs[n8][0] & ~sa) | (0xFC00FC00u & sa);\n        hs[n8][1] = (hs[n8][1] & ~sb) | (0xFC00FC00u & sb);\n      }\n#else\n#pragma unroll\n      for (int n8 = 0; n8 < 16; ++n8) {\n        const int kc = k0 + n8 * 8 + 2 * tq;\n        const u32 m0 = ((kc <= pa && kc >= wa_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pa && kc + 1 >= wa_lo) ? 0xFFFF0000u : 0u);\n        const u32 m1 = ((kc <= pb && kc >= wb_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pb && kc + 1 >= wb_lo) ? 0xFFFF0000u : 0u);\n        hs[n8][0] = (hs[n8][0] & m0) | (0xFC00FC00u & ~m0);\n        hs[n8][1] = (hs[n8][1] & m1) | (0xFC00FC00u & ~m1);\n      }\n#endif\n    }\n    {\n      u32 xa[4], xb[4];\n#pragma unroll\n      for (int k = 0; k < 4; ++k) { xa[k] = hs[k][0]; xb[k] = hs[k][1]; }\n#pragma unroll\n      for (int n8 = 4; n8 < 16; ++n8) { xa[n8 & 3] = h2max(xa[n8 & 3], hs[n8][0]); xb[n8 & 3] = h2max(xb[n8 & 3], hs[n8][1]); }\n      const u32 pa2 = h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])), pb2 = h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3]));\n      float ta = fmaxf(h2_lo_f(pa2), h2_hi_f(pa2)), tb = fmaxf(h2_lo_f(pb2), h2_hi_f(pb2));\n      ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 1)); ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 2));\n      tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 1)); tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 2));\n      const bool na = ta > ma + 8.f, nb = tb > mb + 8.f;\n      resc = __any_sync(0xffffffff, na || nb);\n#ifdef SLA_ABL_RESC\n      if (jt > 0) resc = false;   // ablation (timing only): rescale on the first tile only\n#endif\n      if (resc) {\n#if SLA_CACHE_C == 2\n        const float ra = rintf(ta * 8.f), rb = rintf(tb * 8.f);\n        if (na) cha_c = f2_to_h2(1144.f - ra, 1144.f - ra);\n        if (nb) chb_c = f2_to_h2(1144.f - rb, 1144.f - rb);\n        const float ma2 = na ? (ra - 64.f) * 0.125f : ma, mb2 = nb ? (rb - 64.f) * 0.125f : mb;\n        sca = ex2_mufu(ma - ma2); scb = ex2_mufu(mb - mb2);\n        ma = ma2; mb = mb2;\n#else\n        float ma2 = na ? ta - 8.f : ma, mb2 = nb ? tb - 8.f : mb;\n        ma2 = rintf(ma2 * 8.f) * 0.125f; mb2 = rintf(mb2 * 8.f) * 0.125f;\n        sca = ex2_mufu(ma - ma2); scb = ex2_mufu(mb - mb2);\n        ma = ma2; mb = mb2;\n#endif\n#if SLA_CACHE_C == 1\n        { const float ca = 1080.f - 8.f * fminf(fmaxf(ma, -1000.f), 1000.f), cb = 1080.f - 8.f * fminf(fmaxf(mb, -1000.f), 1000.f);\n          cha_c = f2_to_h2(ca, ca); chb_c = f2_to_h2(cb, cb); }\n#endif\n      }\n    }\n    {\n#if SLA_CACHE_C\n      const u32 cha = cha_c, chb = chb_c;\n#else\n      const float ca = 1080.f - 8.f * fminf(fmaxf(ma, -1000.f), 1000.f), cb = 1080.f - 8.f * fminf(fmaxf(mb, -1000.f), 1000.f);\n      const u32 cha = f2_to_h2(ca, ca), chb = f2_to_h2(cb, cb);\n#endif\n#pragma unroll\n      for (int n8 = 0; n8 < 16; ++n8) {\n        hs[n8][0] = h2max(h2fma(hs[n8][0], 0x48004800u, cha), 0x64006400u);\n        hs[n8][1] = h2max(h2fma(hs[n8][1], 0x48004800u, chb), 0x64006400u);\n      }\n    }\n  };\n  auto to_p_h = [&](u32 (&hs)[16][2]) {\n#pragma unroll\n    for (int kc = 0; kc < 4; ++kc) {\n      pf[kc][0] = prmt_b(hs[4 * kc][0], hs[4 * kc + 1][0], 0x6420);\n      pf[kc][1] = prmt_b(hs[4 * kc][1], hs[4 * kc + 1][1], 0x6420);\n      pf[kc][2] = prmt_b(hs[4 * kc + 2][0], hs[4 * kc + 3][0], 0x6420);\n      pf[kc][3] = prmt_b(hs[4 * kc + 2][1], hs[4 * kc + 3][1], 0x6420);\n    }\n  };\n  auto pin_h = [&](u32 (&hs)[16][2]) {\n#pragma unroll\n    for (int i = 0; i < 16; ++i) { asm volatile("" : "+r"(hs[i][0]) :: "memory"); asm volatile("" : "+r"(hs[i][1]) :: "memory"); }\n  };\n  auto pin_p = [&]() {\n#pragma unroll\n    for (int i = 0; i < 4; ++i)\n#pragma unroll\n      for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(pf[i][k]) :: "memory");\n  };\n  auto rescale_o = [&]() {\n    if (resc) {\n#pragma unroll\n      for (int j = 0; j < 9; ++j) { o[j][0] *= sca; o[j][1] *= sca; o[j][2] *= scb; o[j][3] *= scb; }\n      resc = false;\n    }\n  };\n#if SLA_PP\n  if (c == CW - 1) asm volatile("bar.arrive 8, 256;" ::: "memory");\n  auto turn_b = [&]() { named_sync(8 + c, 256); };\n  auto turn_e = [&]() { asm volatile("bar.arrive %0, 256;" :: "r"(8 + (c + 1) % CW) : "memory"); };\n#else\n  auto turn_b = [&]() {};\n  auto turn_e = [&]() {};\n#endif\n  if (n > 0) {\n    u32 hs[16][2];\n    turn_b();\n    issue_qk_h(hs, 0);\n    turn_e();\n    wg_wait<0>();\n    pin_h(hs);\n    softmax_h(hs, 0);\n    rescale_o();\n    to_p_h(hs);\n    STRT(0);\n#if SLA_PREP == 2\n    u32 pg[4][4];\n    auto swap_p = [&]() {\n#pragma unroll\n      for (int i = 0; i < 4; ++i)\n#pragma unroll\n        for (int k = 0; k < 4; ++k) { const u32 t = pf[i][k]; pf[i][k] = pg[i][k]; pg[i][k] = t; }\n    };\n    for (int j = 1; j < n; ++j) {\n      issue_qk_h(hs, j);\n      wg_fence();\n      issue_pv(j - 1);\n      wg_wait<1>();\n      pin_h(hs);\n      softmax_h(hs, j);\n      swap_p();          // pf: free buffer (register renaming: no moves after unrolling)\n      to_p_h(hs);\n      pin_p();\n      wg_wait<0>();\n      pin(o);\n      mbar_arrive_if(bars + 16 * ((u32)(j - 1) % SLA_NS) + 8, lt == 0);\n      rescale_o();\n      STRT(j);\n    }\n#else\n    for (int j = 1; j < n; ++j) {\n      turn_b();\n      issue_qk_h(hs, j);\n      wg_fence();\n      issue_pv(j - 1);\n      turn_e();\n      wg_wait<1>();\n      pin_h(hs);\n      softmax_h(hs, j);\n#if SLA_PREP == 1\n      pin_h(hs);         // the exponent codes before the PV wait (the compiler sinks them below it otherwise)\n#endif\n      wg_wait<0>();\n      pin(o);\n      pin_p();\n      mbar_arrive_if(bars + 16 * ((u32)(j - 1) % SLA_NS) + 8, lt == 0);\n      rescale_o();\n      to_p_h(hs);\n      STRT(j);\n    }\n#endif\n    turn_b();\n    wg_fence();\n    issue_pv(n - 1);\n    turn_e();\n    wg_wait<0>();\n    pin(o);\n    pin_p();\n    mbar_arrive_if(bars + 16 * ((u32)(n - 1) % SLA_NS) + 8, lt == 0);\n  }\n  STR(3);\n  la = o[8][0]; lb = o[8][2];\n  {\n    const float fa = ex2_mufu(ma), fb = ex2_mufu(mb);\n#pragma unroll\n    for (int j = 0; j < 8; ++j) { o[j][0] *= fa; o[j][1] *= fa; o[j][2] *= fb; o[j][3] *= fb; }\n    la *= fa; lb *= fb;\n  }\n  float ok[8][2], lk;\n  {\n    asm volatile("barrier.cluster.wait;" ::: "memory");\n    const u32 peer = rank ^ 1;\n    const u32 rx = mapa(sbase + OFF_X, peer), rl = mapa(sbase + OFF_XL, peer), rbar = mapa(xbar, peer);\n    const int slot = c * 128 + lt;\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      if (rank == 0) st_async4(rx + (q * 384 + slot) * 16, o[2 * q][2], o[2 * q][3], o[2 * q + 1][2], o[2 * q + 1][3], rbar);\n      else st_async4(rx + (q * 384 + slot) * 16, o[2 * q][0], o[2 * q][1], o[2 * q + 1][0], o[2 * q + 1][1], rbar);\n    }\n    st_async1(rl + slot * 4, rank == 0 ? lb : la, rbar);\n#pragma unroll\n    for (int j = 0; j < 8; ++j) { ok[j][0] = rank == 0 ? o[j][0] : o[j][2]; ok[j][1] = rank == 0 ? o[j][1] : o[j][3]; }\n    lk = rank == 0 ? la : lb;\n    mbar_wait_cl(xbar, 0);\n    STR(4);\n    const float4* xs = reinterpret_cast<const float4*>(smem + OFF_X);\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      const float4 v = xs[q * 384 + slot];\n      ok[2 * q][0] += v.x; ok[2 * q][1] += v.y; ok[2 * q + 1][0] += v.z; ok[2 * q + 1][1] += v.w;\n    }\n    lk += reinterpret_cast<const float*>(smem + OFF_XL)[slot];\n  }\n  {\n    const int tk = rank == 0 ? tok_a : tok_b;\n    const int ik = i0 + tk;\n    const bool vk = ik < p.L;\n    const float rk = lk / vsc_epi;\n    float s = 0.f;\n#pragma unroll\n    for (int j = 0; j < 8; ++j) s += ok[j][0] * ok[j][0] + ok[j][1] * ok[j][1];\n    s += __shfl_xor_sync(0xffffffff, s, 1); s += __shfl_xor_sync(0xffffffff, s, 2);\n    const float nk = copysignf(rsqrtf(s * (1.f / 64.f) + 1e-5f * rk * rk), rk);\n    __nv_bfloat16* ou = p.out + (size_t)(b * p.L + ik) * 1024 + hg * 64;\n#if SLA_GPRE\n    mbar_wait(sbar, 0);\n    const float* gfs = reinterpret_cast<const float*>(smem + OFF_GF) + (tk >> 1) * 512 + head * 64;\n    if (vk) {\n#pragma unroll\n      for (int j = 0; j < 8; ++j) {\n        const int d = j * 8 + 2 * tq;\n        const float2 gg = *reinterpret_cast<const float2*>(gfs + d);\n        *reinterpret_cast<__nv_bfloat162*>(ou + d) = __floats2bfloat162_rn(ok[j][0] * nk * gg.x, ok[j][1] * nk * gg.y);\n      }\n    }\n#else\n    mbar_wait(gbar, 0);\n    const u8* gs = smem + OFF_G + (tk >> 1) * 1024 + head * 128;\n    if (vk) {\n      u8* stg = smem + OFF_Q + (c * 4 + warp) * 1024;   // Q staging, free since the Q fragment loads\n#pragma unroll\n      for (int j = 0; j < 8; ++j) {\n        const int d = j * 8 + 2 * tq;\n        const u32 gv = *reinterpret_cast<const u32*>(gs + 2 * d);\n        const float g0 = __fdividef(1.f, 1.f + __expf(-bf_lo_f(gv))), g1 = __fdividef(1.f, 1.f + __expf(-bf_hi_f(gv)));\n        *reinterpret_cast<__nv_bfloat162*>(stg + head * 128 + ((j ^ head) << 4) + 4 * tq) =\n            __floats2bfloat162_rn(ok[j][0] * nk * g0, ok[j][1] * nk * g1);\n      }\n      __syncwarp();\n      u8* orow = reinterpret_cast<u8*>(p.out + (size_t)(b * p.L + ik) * 1024 + h * 512);\n#pragma unroll\n      for (int hf = 0; hf < 2; ++hf) {\n        const int r = 4 * hf + (lane >> 3), k = lane & 7;\n        const uint4 v = *reinterpret_cast<const uint4*>(stg + r * 128 + ((k ^ r) << 4));\n        *reinterpret_cast<uint4*>(orow + hf * 512 + lane * 16) = v;\n      }\n    }\n#endif\n  }\n  STR(5);\n  if (p.flagjoin) {\n    named_sync(1, 384);\n    if (tid == 128) {\n      const int old = atomicAdd(p.sync + 1, 1);\n      if (old == (int)gridDim.x - 1) { p.sync[1] = 0; p.sync[0] = 0; }\n    }\n  }\n}\n'
SLA_FUSED = 1
SLA_FLAGJOIN = 1
SLA_DEFINES = ['SLA_SPLIT 0', 'SLA_TRIG', 'SLA_CACHE_C 2', 'SLA_PP 1', 'SLA_GPRE 0']
SLA_MAX_GRID = 128
SLA_TRACE = False


class _SlaP(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ('qkv', 'q8', 'k_cache', 'v_cache', 'cache_loc', 'page_table', 'seq_lens',
                                               'k_scale', 'v_scale', 'inv_freq', 'rope_tab', 'kp', 'vp', 'out', 'sync',
                                               'trace')] + \
        [(n, ctypes.c_int) for n in ('B', 'L', 'window', 'rope', 'page', 'max_pages', 'nta', 'nqb', 'npos', 'nblk_pack',
                                     'flagjoin', 'fused')] + [('qscale', ctypes.c_float)]


def _sla_smem(ns):
    return ns * 18432 + 12288 + 12288 + 24576 + 384 * 64 + 384 * 4 + 16 * ns + 64


class _Sla:
    def __init__(self, att, device):
        self.mod = _AttCuda(SLA_SRC, list(SLA_DEFINES))
        self.ns = 8
        for d in SLA_DEFINES:
            if d.startswith('SLA_NS '):
                self.ns = int(d.split()[1])
        self.smem = _sla_smem(self.ns)
        self.sync = torch.zeros(2 + 2 * 64, dtype=torch.int32, device=device)
        self.trace = torch.zeros(132 * 64, dtype=torch.int64, device=device)
        self.nsm = torch.cuda.get_device_properties(device).multi_processor_count
        self.max_clusters = self._max_clusters()
        print(f'sla: {self.nsm} SMs, {self.max_clusters} co-resident 2-CTA clusters of sla_fwd', flush=True)

    def _max_clusters(self):
        try:
            d = self.mod.driver
            f = self.mod.func('sla_fwd', self.smem)
            cfg = d.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (128, 1, 1)
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (512, 1, 1)
            cfg.sharedMemBytes = self.smem
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = (2, 1, 1)
            cfg.attrs = [at]
            cfg.numAttrs = 1
            err, n = d.cuOccupancyMaxActiveClusters(f, cfg)
            if int(err):
                cfg.attrs = []
                cfg.numAttrs = 0
                err, n = d.cuOccupancyMaxActiveClusters(f, cfg)
            return int(n) if not int(err) else 0
        except Exception as e:
            print('sla: cluster occupancy query failed:', e, flush=True)
            return 0

    def ok(self, cfg):
        if not cfg['window'] or cfg['rope_theta'] not in (0.0, 500000.0):
            return False
        B, L = cfg['batch'], cfg['q_len']
        nqb = (L + 23) // 24
        clusters = 2 * B * nqb
        return 4 * B * nqb <= SLA_MAX_GRID and B <= 64 and clusters <= self.max_clusters and 2 * clusters <= self.nsm - 4

    def params(self, att, data, qkv, bf):
        cfg = data['config']
        B, L = cfg['batch'], cfg['q_len']
        pt = data['page_table']
        p = _SlaP()
        p.qkv = qkv.data_ptr() if qkv is not None else 0
        p.q8 = bf['q8'].data_ptr()
        p.k_cache, p.v_cache = data['k_cache'].data_ptr(), data['v_cache'].data_ptr()
        p.cache_loc, p.page_table, p.seq_lens = data['cache_loc'].data_ptr(), pt.data_ptr(), data['seq_lens'].data_ptr()
        p.k_scale, p.v_scale = data['k_scale'].data_ptr(), data['v_scale'].data_ptr()
        p.inv_freq, p.rope_tab = att.inv_freq.data_ptr(), att.rope_tab.data_ptr()
        p.kp, p.vp, p.out = bf['kp'].data_ptr(), bf['vp'].data_ptr(), bf['out'].data_ptr()
        p.sync, p.trace = self.sync.data_ptr(), self.trace.data_ptr()
        p.B, p.L, p.window, p.rope = B, L, cfg['window'], 1 if cfg['rope_theta'] else 0
        p.page, p.max_pages, p.nta, p.nqb = cfg['page_size'], pt.shape[1], bf['nta'], (L + 23) // 24
        p.npos = att.npos
        p.nblk_pack = B * 2 * bf['nta'] + B
        p.flagjoin, p.fused = SLA_FLAGJOIN, SLA_FUSED
        p.qscale = float(cfg['sm_scale'] * cfg['qk_scale_factor'] * ATT_LOG2E)
        return p


_sla_pa_fork = PrefillAttention.fork
_sla_pa_pre = PrefillAttention.pre
_sla_pa_call = PrefillAttention.__call__


def _sla_use(self, data):
    sla = getattr(self, 'sla', None)
    return sla is not None and sla.ok(data['config'])


def _sla_fork(self, data=None):
    self.sla_mode = data is not None and _sla_use(self, data)
    return _sla_pa_fork(self, data)


def _sla_pre(self, data):
    if not getattr(self, 'sla_mode', False):
        return _sla_pa_pre(self, data)
    if getattr(self, 'fork_ev', None) is None:
        _sla_pa_fork(self, data)
    self.side.wait_event(self.fork_ev)
    self.fork_ev = None
    cfg = data['config']
    bf = self._bufs(cfg, data['page_table'].shape[1], cfg['page_size'], data['k_cache'].device)
    p = self.sla.params(self, data, None, bf)
    with torch.cuda.stream(self.side):
        self.sla.mod.launch('sla_pack', p.nblk_pack, 256, 0, p)
    self.sla_pre_done = True


def _sla_call(self, data, qkv):
    if not (getattr(self, 'sla_mode', False) and getattr(self, 'sla_pre_done', False)):
        return _sla_pa_call(self, data, qkv)
    self.sla_pre_done = False
    self.sla_mode = False
    cfg = data['config']
    bf = self._bufs(cfg, data['page_table'].shape[1], cfg['page_size'], data['k_cache'].device)
    p = self.sla.params(self, data, qkv, bf)
    if not SLA_FUSED:
        prm, _ = self._params(data, qkv)
        prm.direct_new = 1
        self.mod.launch('qkv_post2', (prm.B * prm.L + 7) // 8, 256, 0, prm, pdl=True)
    if SLA_FLAGJOIN:
        self.sla_join = True
    else:
        torch.cuda.current_stream().wait_stream(self.side)
    self.sla.mod.launch('sla_fwd', 4 * p.B * p.nqb, 512, self.sla.smem, p, pdl=True)
    return bf['out']


def _sla_join(att):
    if att is not None and getattr(att, 'sla_join', False):
        torch.cuda.current_stream().wait_stream(att.side)
        att.sla_join = False


PrefillAttention.fork = _sla_fork
PrefillAttention.pre = _sla_pre
PrefillAttention.__call__ = _sla_call
_sla_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    r = _sla_prev_kernel_fn(data, state)
    _sla_join(state.get('att'))
    return r


def _front(data, state):
    """front-of-layer probe hook (research/claude/attn/front.py): s1's front + the deferred join."""
    cfg = data['config']
    dense = state['dense']
    state['att'].fork(data)
    smt = None if cfg['window'] else state.get('qkv_smt', {}).get(data['attn_input'].shape[0])
    qkv = smt[0].run(data['attn_input'], dense['qkv_gate'], smt[1]) if smt is not None else _gemm(data['attn_input'], dense['qkv_gate'])
    state['att'].pre(data)
    o = state['att'](data, qkv)
    if cfg['tokens'] in state.get('d6_plans', {}):
        _sla_join(state['att'])
        return o
    r = _gemm(o, dense['o'])
    _sla_join(state['att'])
    return r


_sla_prev_prepare = prepare


def prepare(weights):
    state = _sla_prev_prepare(weights)
    att = state.get('att')
    if att is not None:
        att.sla = _Sla(att, weights['qkv_gate'].device)
    torch.cuda.synchronize()
    return state


import os as _stk_os
import triton.language.extra.cuda as _stk_tlc  # noqa: F401  (gdc_wait for the PDL combine)
STK_PF_UNPOOL = 0       # A: k-stages of the unpool GEMM's weights the combine kernel prefetches into L2 (0 = off)
STK_COMB_HOIST = False  # B: combine with every route's loads issued up front (same arithmetic, same order)
STK_COMB_PDL = False    # B: combine launched with PDL (constants and the prefetch before griddepcontrol.wait)
STK_MAX_T = 8191        # both levers only below the 16K path (T >= 8192 keeps m16's kernels)
_STK_GATHER = [None]    # B: replacement gather + plan launcher
_STK_ZBAR = [None]      # B: the fused router + gather's barrier words, zeroed by the combine (program 0)


@triton.jit
def _stk_combine_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, reset_ptr, pg_slot_ptr, pg_count_ptr,
                        zero_scratch_ptr, pf_base, pf_lines, pf_per_row, pf_ld, zbar_ptr, H: tl.constexpr, PGK: tl.constexpr = 0, ZBAR: tl.constexpr = 0,
                        ZERO_SIZE: tl.constexpr = 0, ZERO_BLOCK: tl.constexpr = 0, CACHE_HINT: tl.constexpr = False,
                        PF: tl.constexpr = 0, HOIST: tl.constexpr = False, GDC: tl.constexpr = False):
    t = tl.program_id(0)
    if PF > 0:
        j = tl.minimum(t * PF + tl.arange(0, PF), pf_lines - 1)
        addr = pf_base + (j // pf_per_row).to(tl.int64) * pf_ld + (j % pf_per_row).to(tl.int64) * 128
        tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [addr], dtype=tl.int32,
                                  is_pure=False, pack=1)
    offs = tl.arange(0, H)
    pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    if GDC:
        tl.extra.cuda.gdc_wait()
    if tl.program_id(0) == 0:
        tl.store(reset_ptr + tl.arange(0, 32), 0)
        if PGK:
            tl.store(pg_slot_ptr + tl.arange(0, 32 * PGK), -1)
            tl.store(pg_count_ptr, 0)
        if ZERO_SIZE:
            zi = tl.arange(0, ZERO_BLOCK)
            tl.store(zero_scratch_ptr + zi, 0, mask=zi < ZERO_SIZE)
        if ZBAR:
            tl.store(zbar_ptr + tl.arange(0, ZBAR), 0)
    acc = tl.zeros([H], dtype=tl.float32)
    if HOIST:
        b8 = t * 8
        l0 = tl.load(lid_ptr + b8 + 0, eviction_policy=("evict_last" if CACHE_HINT else ""))
        l1 = tl.load(lid_ptr + b8 + 1, eviction_policy=("evict_last" if CACHE_HINT else ""))
        l2 = tl.load(lid_ptr + b8 + 2, eviction_policy=("evict_last" if CACHE_HINT else ""))
        l3 = tl.load(lid_ptr + b8 + 3, eviction_policy=("evict_last" if CACHE_HINT else ""))
        l4 = tl.load(lid_ptr + b8 + 4, eviction_policy=("evict_last" if CACHE_HINT else ""))
        l5 = tl.load(lid_ptr + b8 + 5, eviction_policy=("evict_last" if CACHE_HINT else ""))
        l6 = tl.load(lid_ptr + b8 + 6, eviction_policy=("evict_last" if CACHE_HINT else ""))
        l7 = tl.load(lid_ptr + b8 + 7, eviction_policy=("evict_last" if CACHE_HINT else ""))
        r0 = tl.load(rrow_ptr + b8 + 0, eviction_policy=("evict_last" if CACHE_HINT else ""))
        r1 = tl.load(rrow_ptr + b8 + 1, eviction_policy=("evict_last" if CACHE_HINT else ""))
        r2 = tl.load(rrow_ptr + b8 + 2, eviction_policy=("evict_last" if CACHE_HINT else ""))
        r3 = tl.load(rrow_ptr + b8 + 3, eviction_policy=("evict_last" if CACHE_HINT else ""))
        r4 = tl.load(rrow_ptr + b8 + 4, eviction_policy=("evict_last" if CACHE_HINT else ""))
        r5 = tl.load(rrow_ptr + b8 + 5, eviction_policy=("evict_last" if CACHE_HINT else ""))
        r6 = tl.load(rrow_ptr + b8 + 6, eviction_policy=("evict_last" if CACHE_HINT else ""))
        r7 = tl.load(rrow_ptr + b8 + 7, eviction_policy=("evict_last" if CACHE_HINT else ""))
        w0 = tl.load(w_ptr + b8 + 0, eviction_policy=("evict_last" if CACHE_HINT else ""))
        w1 = tl.load(w_ptr + b8 + 1, eviction_policy=("evict_last" if CACHE_HINT else ""))
        w2 = tl.load(w_ptr + b8 + 2, eviction_policy=("evict_last" if CACHE_HINT else ""))
        w3 = tl.load(w_ptr + b8 + 3, eviction_policy=("evict_last" if CACHE_HINT else ""))
        w4 = tl.load(w_ptr + b8 + 4, eviction_policy=("evict_last" if CACHE_HINT else ""))
        w5 = tl.load(w_ptr + b8 + 5, eviction_policy=("evict_last" if CACHE_HINT else ""))
        w6 = tl.load(w_ptr + b8 + 6, eviction_policy=("evict_last" if CACHE_HINT else ""))
        w7 = tl.load(w_ptr + b8 + 7, eviction_policy=("evict_last" if CACHE_HINT else ""))
        v0 = (l0 >= 0) & (l0 < 32)
        v1 = (l1 >= 0) & (l1 < 32)
        v2 = (l2 >= 0) & (l2 < 32)
        v3 = (l3 >= 0) & (l3 < 32)
        v4 = (l4 >= 0) & (l4 < 32)
        v5 = (l5 >= 0) & (l5 < 32)
        v6 = (l6 >= 0) & (l6 < 32)
        v7 = (l7 >= 0) & (l7 < 32)
        y0 = tl.load(y_ptr + tl.where(v0, r0, 0).to(tl.int64) * H + offs, mask=(offs < H) & v0, other=0.0, eviction_policy=("evict_first" if CACHE_HINT else ""))
        y1 = tl.load(y_ptr + tl.where(v1, r1, 0).to(tl.int64) * H + offs, mask=(offs < H) & v1, other=0.0, eviction_policy=("evict_first" if CACHE_HINT else ""))
        y2 = tl.load(y_ptr + tl.where(v2, r2, 0).to(tl.int64) * H + offs, mask=(offs < H) & v2, other=0.0, eviction_policy=("evict_first" if CACHE_HINT else ""))
        y3 = tl.load(y_ptr + tl.where(v3, r3, 0).to(tl.int64) * H + offs, mask=(offs < H) & v3, other=0.0, eviction_policy=("evict_first" if CACHE_HINT else ""))
        y4 = tl.load(y_ptr + tl.where(v4, r4, 0).to(tl.int64) * H + offs, mask=(offs < H) & v4, other=0.0, eviction_policy=("evict_first" if CACHE_HINT else ""))
        y5 = tl.load(y_ptr + tl.where(v5, r5, 0).to(tl.int64) * H + offs, mask=(offs < H) & v5, other=0.0, eviction_policy=("evict_first" if CACHE_HINT else ""))
        y6 = tl.load(y_ptr + tl.where(v6, r6, 0).to(tl.int64) * H + offs, mask=(offs < H) & v6, other=0.0, eviction_policy=("evict_first" if CACHE_HINT else ""))
        y7 = tl.load(y_ptr + tl.where(v7, r7, 0).to(tl.int64) * H + offs, mask=(offs < H) & v7, other=0.0, eviction_policy=("evict_first" if CACHE_HINT else ""))
        if v0:
            y = y0.to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * w0)
        if v1:
            y = y1.to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * w1)
        if v2:
            y = y2.to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * w2)
        if v3:
            y = y3.to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * w3)
        if v4:
            y = y4.to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * w4)
        if v5:
            y = y5.to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * w5)
        if v6:
            y = y6.to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * w6)
        if v7:
            y = y7.to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
            acc += y * (rr * w7)
    else:
        for k in tl.static_range(8):
            lid = tl.load(lid_ptr + t * 8 + k, eviction_policy=("evict_last" if CACHE_HINT else ""))
            if (lid >= 0) & (lid < 32):
                row = tl.load(rrow_ptr + t * 8 + k, eviction_policy=("evict_last" if CACHE_HINT else ""))
                y = tl.load(y_ptr + row.to(tl.int64) * H + offs, eviction_policy=("evict_first" if CACHE_HINT else "")).to(tl.float32) * pw
                rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
                acc += y * (rr * tl.load(w_ptr + t * 8 + k, eviction_policy=("evict_last" if CACHE_HINT else "")))
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


def _stk_pf_unpool(state, M):
    """(base, lines, per_row, ld) of the unpool GEMM's first STK_PF_UNPOOL k-stages (64 K-columns each), or None."""
    if not STK_PF_UNPOOL or M > STK_MAX_T:
        return None
    cache = state.setdefault('stk_pfu', {})
    if M not in cache:
        w = state['dense']['unpooler']                    # [8192, 4096] BF16
        sel = _PREFILL_LT_PLANS.get((M, w.shape[0], w.shape[1], w.data_ptr()))
        wt = getattr(sel[0], 'wt', None) if sel is not None else None
        S = STK_PF_UNPOOL
        if wt is not None:   # 'nn': W^T [4096, 8192], the first S*64 rows are contiguous
            cache[M] = (wt.data_ptr(), S * 64 * wt.shape[1] * 2 // 128, 1 << 30, 0)
        else:                # 'tn' (or cuBLAS default): W [8192, 4096] K-major, S 128-byte lines at the head of every row
            cache[M] = (w.data_ptr(), w.shape[0] * S, S, w.shape[1] * 2)
    return cache[M]


def _stk_combine(ex, lid, topk_weights, ps, nx, out, M, pg_xs, state, counts):
    pf = _stk_pf_unpool(state, M)
    pfa = pf if pf is not None else (0, 1, 1, 0)
    PFN = 0
    if pf is not None:
        PFN = 1
        while PFN * M < pf[1]:
            PFN *= 2
    kw = dict(H=4096, PGK=PG_KMAX if pg_xs is not None else 0, num_warps=8, ZERO_SIZE=ps['moe_zero_scratch'].numel(),
              ZERO_BLOCK=triton.next_power_of_2(ps['moe_zero_scratch'].numel()), CACHE_HINT=2048 <= M < 8192, PF=PFN,
              HOIST=bool(STK_COMB_HOIST and M <= STK_MAX_T), GDC=bool(STK_COMB_PDL and M <= STK_MAX_T))
    if kw['GDC']:
        kw['launch_pdl'] = True
    zb = _STK_ZBAR[0]
    if zb is not None:
        kw['ZBAR'] = zb.numel()
    _stk_combine_kernel[M,](ex['y'], ex['rrow'], lid, topk_weights, ps['ones32'], ps['g_post_expert_norm'], out, counts, nx['tslot'], nx['nslot'], ps['moe_zero_scratch'], pfa[0], pfa[1], pfa[2], pfa[3], zb if zb is not None else counts, **kw)


def _stk_moe_forward(st, p, lid, pos, cnt, T, order=None, zb=None, cit=None, pg_xs=None, pg_slots=None):
    """_pm__moe_forward with an optional gather replacement (lever B); otherwise the same launches."""
    g = _STK_GATHER[0]
    if g is None or pg_xs is not None or cit is not None or T > STK_MAX_T or not _pm_GATHER_PLAN or _pm_MOE_MODE_SMALL != 'fused' or T >= _pm_MOE_LARGE_T:
        return _pm__moe_forward(st, p, lid, pos, cnt, T, order=order, zb=zb, cit=cit, pg_xs=pg_xs, pg_slots=pg_slots)
    dev = p.device
    mod = st['mod']
    maxrows = T * _pm_TOP_K + _pm_LOCAL_EXPERTS * _pm_MAX_PADDED_ROWS_PER_EXPERT
    maxtiles = _pm__max_tiles(T)
    offsets = torch.empty((_pm_LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    rows = torch.empty((_pm_LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
    if order is None:
        order = _pm_MOE_ORDER_SMALL
    fine = 1 if _pm_FINE_MIN_T and T >= _pm_FINE_MIN_T else 0
    order = order | (fine | (2 if 2048 <= T < 8192 else 0)) << _pm_MOE_FINE_ORDER_SHIFT  # m3k: re-split
    xt = torch.empty((maxrows, _pm_D_EXPERT), dtype=torch.bfloat16, device=dev)
    rrow = torch.empty((T, _pm_TOP_K), dtype=torch.int32, device=dev)
    cz, ctok = st['no_zero'], st['no_zero']
    g(st, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, T)
    inter = torch.empty((maxrows, _pm_D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((maxrows, _pm_D_EXPERT), dtype=torch.bfloat16, device=dev)
    if zb is None:
        zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
    mod.moe_fused(st['w13r'], st['w2r'], xt, inter, y, tiles, ntiles, st['w13_gs'], st['w2_gs'], st['nsm'] * (2 if _pm_SKINNY_TEST else 1), st['smem'], zb[0:1], zb[1:1 + maxtiles], st['moe_dbg'], st['moe_flags'] | fine << _pm_MOE_FINE_ORDER_SHIFT, cz, ctok, rrow, lid, st['no_zero_f'], st['g_post_expert_norm'], st['no_zero_b'])
    return dict(y=y, rrow=rrow, xt=xt, inter=inter, tiles=tiles, ntiles=ntiles, offsets=offsets, rows=rows, counters=zb)


_stk_prev_experts = _experts


def _experts(x, topk_weights, topk_ids, state, prenorm=False, bucketed=False, pg_xs=None):
    M = x.shape[0]
    on = (STK_PF_UNPOOL or STK_COMB_HOIST or STK_COMB_PDL or _STK_GATHER[0] is not None) and M <= STK_MAX_T
    if not on or M < 512 or M > MAX_M:
        return _stk_prev_experts(x, topk_weights, topk_ids, state, prenorm, bucketed, pg_xs)
    ps = state['public_experts']
    nx = state['native_experts']
    if prenorm:
        x = F.rms_norm(x, (4096,), ps['prenorm'], 1e-05).to(x.dtype)
    if bucketed:
        lid, pos, counts = (topk_ids, nx['spos'].view(-1)[:M * 8].view(M, 8), nx['cur'])
    else:
        lid = torch.empty((M, 8), device=x.device, dtype=torch.int32)
        pos = torch.empty_like(lid)
        counts = torch.zeros(32, device=x.device, dtype=torch.int32)
        _pm__mopt_public_bucket[triton.cdiv(M * 8, 256),](topk_ids, lid, pos, counts, M * 8, 0, 256)
    ex = _stk_moe_forward(ps, x, lid, pos, counts, M, pg_xs=pg_xs, pg_slots=nx['tslot'] if pg_xs is not None else None, zb=ps['moe_zero_scratch'])
    out = torch.empty_like(x)
    _stk_combine(ex, lid, topk_weights, ps, nx, out, M, pg_xs, state, counts)
    return out


STK_GATHER_TPC = int(_stk_os.environ.get('STK_GATHER_TPC', '0'))        # tokens per CTA below 2048 tokens (0: m16's gather)
STK_GATHER_TPC_L = int(_stk_os.environ.get('STK_GATHER_TPC_L', '0'))    # tokens per CTA from 2048 tokens (0: m16's gather)
STK_GATHER_PARTS = int(_stk_os.environ.get('STK_GATHER_PARTS', '8'))
STK_GTRACE = int(_stk_os.environ.get('STK_GTRACE', '0'))
STK_GPADFIRST = int(_stk_os.environ.get('STK_GPADFIRST', '1'))   # pad-fill CTAs before the token CTAs
STK_MOEPF = 0           # A: first-wave expert items whose first weight stage the plan CTA prefetches (0 = off)


def _stk_moe_helpers():
    """The MoE plan's helpers (rem_tile / rem_tiles / plan_warp + MOE_FINE_MASK), verbatim from the expert module."""
    src = _pm__CUDA_SRC
    i0 = src.index('DEVI int rem_tile(int r, int fine) {')
    i1 = src.index('__global__ void moe_plan_kernel(')
    body = src[i0:i1]
    m = [ln for ln in src.split('\n') if ln.startswith('#define MOE_FINE_MASK ')]
    assert len(m) == 1 and 'plan_warp' in body and 'rem_tiles' in body
    return m[0] + '\n' + body.replace('rem_tile', 'stk_rem_tile').replace('plan_warp', 'stk_plan_warp')


STK_GATHER_SRC = '\n// ---- stk: MoE gather + plan with TPC tokens per CTA, pad-fill CTAs first ----\n' + _stk_moe_helpers() + r'''
struct StkGP {
  const unsigned short* p; const int* lid; const int* pos; const int* counts;
  unsigned char* xt; int* rrow; int* offsets; int4* tiles; int* ntiles; int* rows;
  int T, order, npad, parts;
  unsigned long long* dbg;   // STK_GTRACE builds: per-CTA globaltimer stamps
  const unsigned char* w13; int npf, matsmall;   // A: the expert kernel's first-wave weight stages to prefetch
};
// A: the expert kernel's first npf GEMM1 items (its claim order: item i -> (tile, weight n-tile) as moe_fused_persistent's
// producer maps it), first weight stage (kps x 4608 bytes) of each into L2. Lane l of the plan warp, after the plan.
DEVI void stk_moe_pf(const StkGP& a, int lane) {
  if (a.w13 == nullptr || a.npf <= 0) return;
  __syncwarp();
  const int nt = __ldcg(a.ntiles);
  const int n1 = nt * 64;
  for (int item = lane; item < n1 && item < a.npf; item += 32) {
    int tile, ntile;
    if (a.matsmall) {
      if (item < nt * 32) { tile = (item / 8) % nt; ntile = (item / (nt * 8)) * 8 + item % 8; }
      else { const int rest = item - nt * 32; tile = rest / 32; ntile = 32 + rest % 32; }
    } else { tile = item / 64; ntile = item % 64; }
    const int4 ti = __ldcg(a.tiles + tile);
    const int n = ti.z, kps = n >= 160 ? 1 : (n <= 32 ? 4 : 2);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a.w13 + (size_t)(ti.x * 64 + ntile) * 64 * 4608), "r"(kps * 4608) : "memory");
  }
}
DEVI unsigned long long stk_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#ifdef STK_GTRACE
#define GTR(i) do { if (threadIdx.x == 0 && a.dbg) a.dbg[blockIdx.x * 4 + (i)] = stk_gt(); } while (0)
#else
#define GTR(i) do {} while (0)
#endif
// token CTAs first (TPC tokens each), then npad pad-fill CTAs. Every global load the CTA needs (counts, its routes'
// lid / pos, its rows) is issued right after the PDL wait; the expert offsets come from one warp scan (moe_gather's),
// counts[l] / offsets[l] from shared memory: one dependent round trip before the stores (moe_gather: three).
template <int TPC>
DEVI void stk_gather_body(const StkGP& a) {
  GTR(0);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  GTR(1);
  const int tid = threadIdx.x;
  const int fine = a.order >> 8;
  const int ntc = (a.T + TPC - 1) / TPC;
  const bool tokc = (int)blockIdx.x < ntc;
  __shared__ int off_s[32], cnt_s[32];
  __shared__ long long mrow[8 * TPC];
  __shared__ int mn[8 * TPC], mlr[8 * TPC];
  const int tok0 = (int)blockIdx.x * TPC;
  int c = 0, l = -1, ps = 0;
  if (tid < 32) c = a.counts[tid];
  if (tokc && tid < 8 * TPC) {
    const int tok = tok0 + (tid >> 3);
    if (tok < a.T) {
      l = a.lid[tok * 8 + (tid & 7)];
      ps = a.pos[tok * 8 + (tid & 7)];
    }
  }
  uint4 v0[TPC], v1[TPC];
  if (tokc) {
#pragma unroll
    for (int j = 0; j < TPC; ++j) {
      const int tok = min(tok0 + j, a.T - 1);
      const uint4* src = reinterpret_cast<const uint4*>(a.p + (size_t)tok * 4096 + tid * 8);
      v0[j] = src[0];
      v1[j] = src[256];
    }
  }
  if (tid < 32) {
    int full, r, nr, nb;
    stk_rem_tile_plan(c, fine, full, r, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
    cnt_s[tid] = c;
    if (blockIdx.x == 0) { stk_plan_warp(a.counts, a.offsets, a.tiles, a.ntiles, a.rows, a.order, tid); stk_moe_pf(a, tid); }
  }
  __syncthreads();
  GTR(2);
  if (!tokc) {
    // pad-row zero fill: CTA ntc + e * parts + part zeroes part of expert e's pad rows
    const int idx = (int)blockIdx.x - ntc, e = idx / a.parts, part = idx % a.parts;
    const int ce = cnt_s[e];
    int full, r, nr, nb;
    stk_rem_tile_plan(ce, fine, full, r, nr, nb);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = off_s[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += a.parts) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(a.xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) = make_uint4(0, 0, 0, 0);
        }
      }
    }
    __syncthreads();
    GTR(3);
    return;
  }
  if (tid < 8 * TPC) {
    const int k = tid & 7, tok = tok0 + (tid >> 3);
    if (tok >= a.T) {
      mn[tid] = 0;
    } else if (l < 0 || l >= 32) {
      a.rrow[tok * 8 + k] = -1;
      mn[tid] = 0;
    } else {
      const int cl = cnt_s[l];
      int full, r, nr, nb;
      stk_rem_tile_plan(cl, fine, full, r, nr, nb);
      const int tl = min(ps >> 8, full);
      int row0 = off_s[l] + 256 * tl, lr = ps - 256 * tl, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      a.rrow[tok * 8 + k] = row0 + lr;
      mrow[tid] = (long long)row0 * 8192 + lr * 128;
      mn[tid] = n;
      mlr[tid] = lr;
    }
  }
  __syncthreads();
  const int stg = tid >> 3, ch0 = tid & 7;
#pragma unroll
  for (int j = 0; j < TPC; ++j) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int n = mn[8 * j + k];
      if (n == 0) continue;
      const int lr = mlr[8 * j + k];
      unsigned char* rowp = a.xt + mrow[8 * j + k] + (size_t)stg * n * 128;
      const int x = lr & 7;
      *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = v0[j];
      *reinterpret_cast<uint4*>(rowp + (size_t)32 * n * 128 + ((ch0 ^ x) << 4)) = v1[j];
    }
  }
  __syncthreads();
  GTR(3);
}
extern "C" __global__ void __launch_bounds__(256, 4) stk_gather1(StkGP a) { stk_gather_body<1>(a); }
extern "C" __global__ void __launch_bounds__(256, 4) stk_gather2(StkGP a) { stk_gather_body<2>(a); }
extern "C" __global__ void __launch_bounds__(256, 4) stk_gather3(StkGP a) { stk_gather_body<3>(a); }
extern "C" __global__ void __launch_bounds__(256, 4) stk_gather4(StkGP a) { stk_gather_body<4>(a); }
extern "C" __global__ void __launch_bounds__(256, 3) stk_gather6(StkGP a) { stk_gather_body<6>(a); }
extern "C" __global__ void __launch_bounds__(256, 3) stk_gather8(StkGP a) { stk_gather_body<8>(a); }
'''
if STK_GTRACE:
    STK_GATHER_SRC = '#define STK_GTRACE\n' + STK_GATHER_SRC
if STK_GPADFIRST:
    STK_GATHER_SRC = STK_GATHER_SRC.replace('const bool tokc = (int)blockIdx.x < ntc;', 'const bool tokc = (int)blockIdx.x >= a.npad;').replace(
        'const int tok0 = (int)blockIdx.x * TPC;', 'const int tok0 = ((int)blockIdx.x - a.npad) * TPC;').replace(
        'const int idx = (int)blockIdx.x - ntc, e', 'const int idx = (int)blockIdx.x, e')
    assert STK_GATHER_SRC.count('a.npad') >= 2
ROUTE_SRC = ROUTE_SRC + STK_GATHER_SRC


class _StkGP(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ('p', 'lid', 'pos', 'counts', 'xt', 'rrow', 'offsets', 'tiles', 'ntiles', 'rows')] + \
        [(n, ctypes.c_int) for n in ('T', 'order', 'npad', 'parts')] + [('dbg', ctypes.c_void_p)] + \
        [('w13', ctypes.c_void_p), ('npf', ctypes.c_int), ('matsmall', ctypes.c_int)]


_STK_BND = [None]
_STK_GDBG = [None]


_STK_W13 = [None]
_STK_FUSED = [None]     # B: callable(st, args...) -> True when it ran the fused router + gather for this call


def _stk_gp(st, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, T, npad, parts):
    w13 = _STK_W13[0]
    return _StkGP(p.data_ptr(), lid.data_ptr(), pos.data_ptr(), cnt.data_ptr(), xt.data_ptr(), rrow.data_ptr(), offsets.data_ptr(),
                  tiles.data_ptr(), ntiles.data_ptr(), rows.data_ptr(), T, order, npad, parts,
                  _STK_GDBG[0].data_ptr() if _STK_GDBG[0] is not None else 0,
                  w13.data_ptr() if (w13 is not None and STK_MOEPF) else 0, STK_MOEPF, 1 if 512 <= T < 2048 else 0)


def _stk_gather_dispatch(st, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, T):
    f = _STK_FUSED[0]
    if f is not None and f(st, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, T):
        return
    px = _STK_BND[0]
    if px is not None and hasattr(px, 'flush'):
        px.flush()
    tpc = STK_GATHER_TPC if T < 2048 else STK_GATHER_TPC_L
    if tpc <= 0 and STK_MOEPF:
        tpc = 1
    if tpc <= 0:
        st['mod'].moe_gather_plan(p, st['g_pre_expert_norm'], lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, st['no_zero'], st['no_zero'])
        return
    npad = 32 * STK_GATHER_PARTS
    prm = _stk_gp(st, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, T, npad, STK_GATHER_PARTS)
    _STK_BND[0].launch(f'stk_gather{tpc}', (T + tpc - 1) // tpc + npad, 256, 0, prm, pdl=True)


_STK_GATHER[0] = _stk_gather_dispatch
_stkG_prev_prepare = prepare


def prepare(weights):
    state = _stkG_prev_prepare(weights)
    _STK_BND[0] = state['bnd_mod']
    _STK_W13[0] = state['public_experts']['w13r']
    if STK_GTRACE:
        _STK_GDBG[0] = torch.zeros(4 * 8192, dtype=torch.int64, device=weights['w13'].device)
    return state


STK_COMB_PDL = bool(int(_stk_os.environ.get('STK_COMB_PDL', '0')))


class _StkBndProxy:
    """state['bnd_mod'] stand-in: holds back a pnr5 launch so the expert path can run the fused router + gather."""

    def __init__(self, mod):
        self._m = mod
        self.pending = None

    def __getattr__(self, k):
        return getattr(self._m, k)

    def flush(self):
        if self.pending is not None:
            prm, grid = self.pending
            self.pending = None
            self._m.launch('pnr5', grid, 160, 0, prm)

    def launch(self, name, grid, block, smem, params, pdl=False):
        self.flush()
        return self._m.launch(name, grid, block, smem, params, pdl)


import os as _kv_os

KVA_PROBE = int(_kv_os.environ.get('KVA_PROBE', '1'))   # early non-blocking probe of the next tile's full barrier
KVA_F16S2 = int(_kv_os.environ.get('KVA_F16S2', '0'))   # test: double-buffered f16 scores (ATT_F16S 2) on full layers


def _kva_rep(src, old, new, count=1):
    assert src.count(old) == count, (src.count(old), old[:100])
    return src.replace(old, new)


_KVA_HDR = r'''
#ifndef KVA_PROBE
#define KVA_PROBE %d
#endif
#ifndef KVA_F16S2
#define KVA_F16S2 %d
#endif
#if defined(ATT_VOTEMAX) && KVA_F16S2
#undef ATT_F16S
#define ATT_F16S 2
#endif
#if defined(ATT_VOTEMAX) && KVA_PROBE
#define KVA_PROBE_ON 1
#else
#define KVA_PROBE_ON 0
#endif
'''


def _kva_patch(src):
    s = (_KVA_HDR % (KVA_PROBE, KVA_F16S2)) + src
    s = _kva_rep(s, '#if ATT_EXPQ != 1 || ATT_F16S != 1 || ATT_BIAS\n',
                 '#if ATT_EXPQ != 1 || (ATT_F16S != 1 && !(defined(ATT_VOTEMAX) && KVA_F16S2)) || ATT_BIAS\n')
    s = _kva_rep(s, '// arrive by one thread of the warpgroup, without a branch\n',
                 'DEVI u32 mbar_test(u32 bar, u32 parity) {\n'
                 '  u32 ok;\n'
                 '  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"\n'
                 '               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n'
                 '  return ok;\n'
                 '}\n'
                 'DEVI void mbar_wait_unless(u32 bar, u32 parity, u32 ready) {\n'
                 '  asm volatile("{ .reg .pred P1; setp.ne.b32 P1, %2, 0; @P1 bra DONE_%=; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; bra WAIT_%=; DONE_%=: }"\n'
                 '               :: "r"(bar), "r"(parity), "r"(ready) : "memory");\n'
                 '}\n'
                 '// arrive by one thread of the warpgroup, without a branch\n')
    s = _kva_rep(s, '''      auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {
        const u32 itj = (u32)(it0 + jt), st = itj % ATT_NS;
        mbar_wait(bars + 16 * st, (itj / ATT_NS) & 1);
''', '''      u32 kva_rdy = 0u;   // KVA_PROBE: the next tile's full barrier was seen complete
      auto kva_probe = [&](int jt) {
        const u32 itj = (u32)(it0 + jt);
        kva_rdy = jt < n ? mbar_test(bars + 16 * (itj % ATT_NS), (itj / ATT_NS) & 1) : 0u;
      };
      auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {
        const u32 itj = (u32)(it0 + jt), st = itj % ATT_NS;
#if KVA_PROBE_ON
        mbar_wait_unless(bars + 16 * st, (itj / ATT_NS) & 1, kva_rdy);
        kva_rdy = 0u;
#else
        mbar_wait(bars + 16 * st, (itj / ATT_NS) & 1);
#endif
''')
    s = _kva_rep(s, '''        softmax_h(hs, 0, true);
        // No PV has issued: O is +0, and the first rescale factors are 0 or 1.
        resc = false;
        to_p_h(hs);
''', '''        softmax_h(hs, 0, true);
        // No PV has issued: O is +0, and the first rescale factors are 0 or 1.
        resc = false;
#if KVA_PROBE_ON
        kva_probe(1);
#endif
        to_p_h(hs);
''')
    s = _kva_rep(s, '''          mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % ATT_NS) + 8, lt == 0);
          rescale_o();
          to_p_h(hs);
        }
''', '''          mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % ATT_NS) + 8, lt == 0);
#if KVA_PROBE_ON
          kva_probe(j + 1);
#endif
          rescale_o();
          to_p_h(hs);
        }
''')
    return s


ATT_EXPQ_CACHE_CUDA_SRC = _kva_patch(ATT_EXPQ_CACHE_CUDA_SRC)
import os as _kv_os

KVT_JM = int(_kv_os.environ.get('KVT_JM', '1'))
KVT_EMPTY = int(_kv_os.environ.get('KVT_EMPTY', '0'))   # also patch the empty-cache module


def _kvt_rep(src, old, new):
    assert src.count(old) == 1, (src.count(old), old[:100])
    return src.replace(old, new)


def _kvt_patch(src):
    s = ('\n#if defined(ATT_VOTEMAX) && %d\n#define KVT_JM_ON 1\n#else\n#define KVT_JM_ON 0\n#endif\n' % KVT_JM) + src
    s = _kvt_rep(s, '      const int pmin = L0 + sg.qb * ATT_QB, pmax = L0 + min(sg.qb * ATT_QB + ATT_QB - 1, p.L - 1);\n',
                 '      const int pmin = L0 + sg.qb * ATT_QB, pmax = L0 + min(sg.qb * ATT_QB + ATT_QB - 1, p.L - 1);\n'
                 '#if KVT_JM_ON\n      const int kvt_jm = ((pmin + 1) >> 7) - bt - tfirst;   // first tile index with a key past pmin\n#endif\n')
    s = _kvt_rep(s, '''      auto softmax_h = [&](u32 (&hs)[16][2], int jt, const bool first_zero = false) {
        const int k0 = (bt + tfirst + jt) * 128;
        const bool masked = (k0 + 127 > pmin) || (p.window && k0 < pmax - (p.window - 1));
''', '''      auto softmax_h = [&](u32 (&hs)[16][2], int jt, const bool first_zero = false) {
        const int k0 = (bt + tfirst + jt) * 128;
#if KVT_JM_ON
        const bool masked = jt >= kvt_jm;   // full layers (p.window == 0): k0 + 127 > pmin
#else
        const bool masked = (k0 + 127 > pmin) || (p.window && k0 < pmax - (p.window - 1));
#endif
''')
    return s


ATT_EXPQ_CACHE_CUDA_SRC = _kvt_patch(ATT_EXPQ_CACHE_CUDA_SRC)
if KVT_EMPTY:
    ATT_EMPTY_EXPQ_CACHE_CUDA_SRC = _kvt_patch(ATT_EMPTY_EXPQ_CACHE_CUDA_SRC)
import os as _kv_os

KVC = int(_kv_os.environ.get('KVC', '1'))


def _kvc_rep(src, old, new):
    assert src.count(old) == 1, (src.count(old), old[:100])
    return src.replace(old, new)


def _kvc_patch(s):
    s = _kvc_rep(s, '  if ((int)blockIdx.x < p.B) {   // the ctab / split-table blocks come first\n    if (p.part == 2) return;\n',
                 '  if (p.part != 4 && (int)blockIdx.x < p.B) {   // the ctab / split-table blocks come first\n    if (p.part == 2) return;\n')
    s = _kvc_rep(s, '  const int bx_ = (int)blockIdx.x - p.B; const int tile = bx_ % p.nta, h = (bx_ / p.nta) & 1, b = bx_ / (2 * p.nta);\n',
                 '  int tile, h, b;\n'
                 '  if (p.part == 4) {   // compact part 2: block (b, h, j) -> the j-th tile from the one holding key seq_lens[b]\n'
                 '    const int nt2 = (p.L + 127) / 128 + 1, j = (int)blockIdx.x % nt2;\n'
                 '    h = ((int)blockIdx.x / nt2) & 1; b = (int)blockIdx.x / (2 * nt2);\n'
                 '    const int L0b = p.seq_lens[b];\n'
                 '    tile = L0b / 128 - base_tile(p, L0b) + j;\n'
                 '  } else {\n'
                 '    const int bx_ = (int)blockIdx.x - p.B; tile = bx_ % p.nta; h = (bx_ / p.nta) & 1; b = bx_ / (2 * p.nta);\n'
                 '  }\n')
    s = _kvc_rep(s, '  if ((p.part == 1 && k0 + 128 > L0) || (p.part == 2 && k0 + 128 <= L0)) return;\n',
                 '  if ((p.part == 1 && k0 + 128 > L0) || ((p.part == 2 || p.part == 4) && k0 + 128 <= L0)) return;\n')
    return s


if KVC:
    ATT_CUDA_SRC = _kvc_patch(ATT_CUDA_SRC)
    _kvc_prev_prepare = prepare

    def prepare(weights):
        state = _kvc_prev_prepare(weights)
        att = state.get('att')
        mod = getattr(att, 'mod', None) if att is not None else None
        if mod is not None:
            _orig = mod.launch

            def _kvc_launch(name, grid, block, smem, params, pdl=False, _o=_orig):
                if name == 'kv_pack' and params.part == 2:
                    params.part = 4
                    try:
                        return _o(name, params.B * 2 * ((params.L + 127) // 128 + 1), block, smem, params, pdl)
                    finally:
                        params.part = 2
                return _o(name, grid, block, smem, params, pdl)
            mod.launch = _kvc_launch
        return state

import os as _t1_os
T1_ON = int(_t1_os.environ.get('T1_ON', '1'))
T1_MIN = int(_t1_os.environ.get('T1_MIN', '512'))
T1_MAX = int(_t1_os.environ.get('T1_MAX', '4096'))
T1_PARTS = 8    # pad-fill parts per expert (moe_gather's MOE_PADFILL_PARTS)
T1_RPDL = int(_t1_os.environ.get('T1_RPDL', '1'))   # t1_route as a PDL dependent of the pool GEMM (+ griddepcontrol.wait)
T1_SRC = r'''
struct T1NP { RouteP r; StkGP g; };
extern "C" __global__ void __launch_bounds__(256) t1_route(T1NP P) {
  const RouteP& p = P.r;
#if T1_RPDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  __shared__ int s_cnt[32], s_base[32];
  if (threadIdx.x < 32) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.cur + threadIdx.x * 32) : "memory");
    s_cnt[threadIdx.x] = 0;
  }
  const bool live = row < p.rows;
  const float* y = p.y + (size_t)(live ? row : 0) * p.ld;
  const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.bias + 8 * lane)), b1 = __ldg(reinterpret_cast<const float4*>(p.bias + 8 * lane + 4));
  const int lstart = __ldg(p.local_start);
  const float4 h0 = *reinterpret_cast<const float4*>(y + 4096 + 8 * lane), h1 = *reinterpret_cast<const float4*>(y + 4096 + 8 * lane + 4);
  const float4 l0 = *reinterpret_cast<const float4*>(y + 4352 + 8 * lane), l1 = *reinterpret_cast<const float4*>(y + 4352 + 8 * lane + 4);
  const float lg[8] = {h0.x + l0.x, h0.y + l0.y, h0.z + l0.z, h0.w + l0.w, h1.x + l1.x, h1.y + l1.y, h1.z + l1.z, h1.w + l1.w};

  const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  float sc[8];
  unsigned long long k8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sc[i] = __fdividef(1.f, 1.f + __expf(-lg[i] * p.mult));
    const float st = sc[i] + bb[i];
    const u32 ub = __float_as_uint(st);
    const u32 key = (ub & 0x80000000u) ? ~ub : (ub | 0x80000000u);  // float order as unsigned order
    k8[i] = st > __int_as_float(0xff800000u) ? ((unsigned long long)key << 32) | (u32)(0xffffffffu - (u32)(8 * lane + i)) : 0ull;
  }
#define T1_CAS(x, y) do { const bool sw_ = k8[y] > k8[x]; const unsigned long long a_ = k8[x], b_ = k8[y]; k8[x] = sw_ ? b_ : a_; k8[y] = sw_ ? a_ : b_; } while (0)
  T1_CAS(0, 2); T1_CAS(1, 3); T1_CAS(4, 6); T1_CAS(5, 7);
  T1_CAS(0, 4); T1_CAS(1, 5); T1_CAS(2, 6); T1_CAS(3, 7);
  T1_CAS(0, 1); T1_CAS(2, 3); T1_CAS(4, 5); T1_CAS(6, 7);
  T1_CAS(2, 4); T1_CAS(3, 5);
  T1_CAS(1, 4); T1_CAS(3, 6);
  T1_CAS(1, 2); T1_CAS(3, 4); T1_CAS(5, 6);
#undef T1_CAS
  u32 lo8 = 0;
  int okm = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const u32 hi = (u32)(k8[0] >> 32), lo = (u32)k8[0];
    const u32 mh = __reduce_max_sync(0xffffffffu, hi);
    const u32 ml = __reduce_max_sync(0xffffffffu, hi == mh ? lo : 0u);
    if (hi == mh && lo == ml) {
#pragma unroll
      for (int i = 0; i < 7; ++i) k8[i] = k8[i + 1];
      k8[7] = 0ull;
    }
    if (lane == j) { lo8 = ml; okm = mh != 0u; }
  }
  const int my_id = okm ? (int)(0xffffffffu - lo8) : 1 << 30;
  const int src = okm ? my_id >> 3 : 0, kk = my_id & 7;
  float my_w = 0.f, sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = __shfl_sync(0xffffffffu, sc[i], src);
    if (kk == i) my_w = v;
  }
  my_w = okm ? my_w : 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) sum += __shfl_sync(0xffffffffu, my_w, j);
  const int e = my_id - lstart;
  const bool loc = live && lane < 8 && (unsigned)e < 32u;
  if (live && lane < 8) {
    const float inv = __fdividef(1.f, sum + 1e-15f);
    p.tw[row * 8 + lane] = my_w * inv;
    p.ti[row * 8 + lane] = my_id;
    p.li[row * 8 + lane] = (my_id - lstart) & 255;
  }
  __syncthreads();
  int lrank = 0;
  if (loc) lrank = atomicAdd(&s_cnt[e], 1);
  __syncthreads();
  if (threadIdx.x < 32) {
    const int n = s_cnt[threadIdx.x];
    if (n) s_base[threadIdx.x] = atomicAdd(p.cur + threadIdx.x * 32, n);
  }
  __syncthreads();
  const int pos = loc ? s_base[e] + lrank : -1;
  if (loc) p.bkt[(size_t)e * p.rows + pos] = (unsigned short)row;
  if (live && lane < 8) p.spos[row * 8 + lane] = pos;
}
DEVI void t1_padfill(const StkGP& a, const int* cnt_s, const int* off_s, int fine, int e, int part, int t) {
  const int ce = cnt_s[e];
  int full, r, nr, nb;
  stk_rem_tile_plan(ce, fine, full, r, nr, nb);
#pragma unroll
  for (int q2 = 0; q2 < 2; ++q2) {
    const int n = q2 ? nb : nr;
    if (n == 0) continue;
    const int r0 = off_s[e] + 256 * full + (q2 ? nr : 0);
    const int used = q2 ? r - nr : (r < nr ? r : nr);
    for (int lr = used + part; lr < n; lr += a.parts) {
      for (int i = t; i < 64 * 8; i += 128) {
        const int stg = i >> 3, ch = i & 7;
        *reinterpret_cast<uint4*>(a.xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) = make_uint4(0, 0, 0, 0);
      }
    }
  }
}
extern "C" __global__ void __launch_bounds__(128, 8) t1_pns(T1NP P) {
  const RouteP& p = P.r;
  const StkGP& a = P.g;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
  const int tok = blockIdx.x;
  __shared__ float red[4];
  __shared__ int off_s[32], cnt_s[32];
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  if (tok == p.rows) {
#pragma unroll 1
    for (int it = 0; it < 2; ++it) {
      if (it) asm volatile("griddepcontrol.wait;" ::: "memory");
      if (t < 32) {
        int* scr = reinterpret_cast<int*>(const_cast<unsigned short*>(a.p));
        cnt_s[t] = it ? a.counts[t * 32] : 200 + 37 * t;
        __syncwarp();
        stk_plan_warp(cnt_s, it ? a.offsets : scr, it ? a.tiles : reinterpret_cast<int4*>(scr + 128), it ? a.ntiles : scr + 64,
                      it ? a.rows : scr + 32, a.order, t);
      }
    }
    return;
  }
  u32 o[16];
  {
    const float* y = p.y + (size_t)tok * p.ld;
    float4 v[8];
    float q = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[k] = *reinterpret_cast<const float4*>(y + 512 * k + 4 * t);
      q += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) q += __shfl_xor_sync(0xffffffff, q, o2);
    if (lane == 0) red[wp] = q;
    __syncthreads();
    q = red[0] + red[1] + red[2] + red[3];
    const float r = rsqrtf(q * (1.f / 4096.f) + p.eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float4 w = *reinterpret_cast<const float4*>(p.w + 512 * k + 4 * t);
      o[2 * k] = pack_bf(v[k].x * r * w.x, v[k].y * r * w.y);
      o[2 * k + 1] = pack_bf(v[k].z * r * w.z, v[k].w * r * w.w);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int fine = a.order >> 8;
  int c = 0, l = -1, ps = 0;
  if (t < 32) c = a.counts[t * 32];   // (nothing in this grid reads the counters before the wait)
  if (wp == 1 && lane < 8) {
    l = a.lid[tok * 8 + lane];
    ps = a.pos[tok * 8 + lane];
  }
  if (t < 32) {
    int full, r, nr, nb;
    stk_rem_tile_plan(c, fine, full, r, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o2 = 1; o2 < 32; o2 <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o2);
      if (t >= o2) v += a2;
    }
    off_s[t] = v - rows;
    cnt_s[t] = c;
  }
  __syncthreads();
  if (wp == 1 && lane < 8) {
    const int k = lane;
    if (l < 0 || l >= 32) {
      a.rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int cl = cnt_s[l];
      int full, r, nr, nb;
      stk_rem_tile_plan(cl, fine, full, r, nr, nb);
      const int tl = min(ps >> 8, full);
      int row0 = off_s[l] + 256 * tl, lr = ps - 256 * tl, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      a.rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  __syncthreads();
  // thread t holds columns 512 k + 4 t .. +3: stage 8 k + (t >> 4), 16-byte chunk (t >> 1) & 7, half t & 1
  const int ch = (t >> 1) & 7, half = t & 1, s0 = t >> 4;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];
    if (n == 0) continue;
    const int x = mlr[k] & 7;
    unsigned char* rowp = a.xt + mrow[k] + (((ch ^ x) << 4) | (half << 3));
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
      *reinterpret_cast<uint2*>(rowp + (size_t)(8 * kk + s0) * n * 128) = make_uint2(o[2 * kk], o[2 * kk + 1]);
  }
  for (int idx = tok; idx < 32 * a.parts; idx += p.rows) t1_padfill(a, cnt_s, off_s, fine, idx / a.parts, idx % a.parts, t);
}
'''
ROUTE_SRC = ROUTE_SRC + '#define T1_RPDL %d\n' % T1_RPDL + T1_SRC
_T1_READY = [False]


class _T1NP(ctypes.Structure):
    _fields_ = [('r', _RouteP), ('g', _StkGP)]


def _t1_ok(T):
    return T1_ON and _T1_READY[0] and T1_MIN <= T <= T1_MAX


_t1_proxy_prev_launch = _StkBndProxy.launch


def _t1_proxy_launch(self, name, grid, block, smem, params, pdl=False):
    if name == 'pnr5' and _t1_ok(grid):   # held back: the expert path's gather call runs t1_route + t1_pns instead
        self.flush()
        self.pending = (params, grid)
        return
    return _t1_proxy_prev_launch(self, name, grid, block, smem, params, pdl)


_StkBndProxy.launch = _t1_proxy_launch


def _t1_launch(mod, rp, gp, T):
    """position counters: one 128-byte line per expert at word 1024 of the barrier-word buffer the combine zeroes"""
    gp.parts = T1_PARTS
    gp.npad = 0
    prm = _T1NP(rp, gp)
    prm.r.cur = prm.g.counts = _STK_ZBAR[0].data_ptr() + 1024 * 4
    mod.launch('t1_route', (T + 7) // 8, 256, 0, prm, pdl=bool(T1_RPDL))
    mod.launch('t1_pns', T + 1, 128, 0, prm, pdl=True)


_t1_prev_fused = _STK_FUSED[0]


def _t1_fused_launch(st, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, T):
    px = _STK_BND[0]
    pend = getattr(px, 'pending', None)
    if pend is not None and pend[1] == T and _t1_ok(T):
        px.pending = None
        _t1_launch(px._m, pend[0], _stk_gp(st, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, T, 0, 1), T)
        return True
    return _t1_prev_fused(st, p, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order, T) if _t1_prev_fused is not None else False


_STK_FUSED[0] = _t1_fused_launch


def _t1_selftest(state, T, seed):
    """prepare-time check (untimed): t1_route + t1_pns vs pnr5 + m16's gather on skewed random router inputs (hot
    experts with full 256-row tiles, remainders, idle experts): routing, counts, plan, every local route's row in the
    tile layout, pad rows zero, non-local rrow = -1."""
    dev = state['pool_route_w'].device
    nx, ps = state['native_experts'], state['public_experts']
    g = torch.Generator(device=dev).manual_seed(seed)
    y = torch.randn(T, D_EXPERT + 512, device=dev, generator=g)
    y[:, D_EXPERT:] *= 3.0
    y[:, D_EXPERT:D_EXPERT + 2] += 40.0     # experts 0, 1: hot
    y[:, D_EXPERT + 2:D_EXPERT + 6] += 12.0
    ls = torch.zeros(1, dtype=torch.int32, device=dev)
    zb = _STK_ZBAR[0]
    outs = []
    for mine in (False, True):
        nx['cur'].zero_()
        zb.zero_()
        ei = torch.zeros((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        tw = torch.empty(T, 8, device=dev)
        ti = torch.empty(T, 8, dtype=torch.int32, device=dev)
        li = torch.empty(T, 8, dtype=torch.int32, device=dev)
        prm = _RouteP(y.data_ptr(), D_EXPERT + 512, state['pre_expert_w32'].data_ptr(), ei.data_ptr(), state['router_bias32'].data_ptr(), tw.data_ptr(), ti.data_ptr(), li.data_ptr(), ls.data_ptr(), ROUTER_MULT, RMS_EPS, T, nx['cur'].data_ptr(), nx['bkt'].data_ptr(), nx['spos'].data_ptr(), 0, nx['tslot'].data_ptr(), nx['nslot'].data_ptr(), 0, PG_KMAX)
        maxtiles = _pm__max_tiles(T)
        nrow = T * 8 + 32 * 256
        xt = torch.full((nrow, D_EXPERT), -3.0, dtype=torch.bfloat16, device=dev)
        rrow = torch.full((T, 8), -7, dtype=torch.int32, device=dev)
        offs = torch.empty(32, dtype=torch.int32, device=dev)
        rows = torch.empty(32, dtype=torch.int32, device=dev)
        tiles = torch.zeros((maxtiles, 4), dtype=torch.int32, device=dev)
        nt = torch.empty(1, dtype=torch.int32, device=dev)
        order = _pm_MOE_ORDER_SMALL | ((1 if _pm_FINE_MIN_T and T >= _pm_FINE_MIN_T else 0) | (2 if 2048 <= T < 8192 else 0)) << _pm_MOE_FINE_ORDER_SHIFT  # m3k
        pos = nx['spos'].view(-1)[:T * 8].view(T, 8)
        m = state['bnd_mod']
        m = getattr(m, '_m', m)
        if mine:
            _t1_launch(m, prm, _stk_gp(ps, ei, li, pos, nx['cur'], xt, rrow, offs, tiles, nt, rows, order, T, 0, 1), T)
        else:
            m.launch('pnr5', T, 160, 0, prm)
            ps['mod'].moe_gather_plan(ei, ps['g_pre_expert_norm'], li, pos, nx['cur'], xt, rrow, offs, tiles, nt, rows, order, ps['no_zero'], ps['no_zero'])
        torch.cuda.synchronize()
        n = int(nt)
        loc = (li >= 0) & (li < 32)
        xb = xt.view(torch.uint8).view(-1)
        rec = torch.zeros((nrow, 8192), dtype=torch.uint8, device=dev)
        inlay = torch.zeros(nrow, dtype=torch.bool, device=dev)
        for e_, row0, w_, used in tiles[:n].cpu().tolist():
            blk = xb[row0 * 8192:(row0 + w_) * 8192].view(64, w_, 8, 16)
            lr = torch.arange(w_, device=dev)
            pp = torch.arange(8, device=dev)[None, :] ^ (lr[:, None] & 7)
            rec[row0:row0 + w_] = blk[:, lr[:, None], pp].permute(1, 0, 2, 3).reshape(w_, 8192)
            inlay[row0:row0 + w_] = True
        used_rows = torch.zeros(nrow, dtype=torch.bool, device=dev)
        used_rows[rrow[loc].long()] = True
        pad = inlay & ~used_rows
        outs.append(dict(tw=tw, ti=ti, li=li, offs=offs, rows=rows, tiles=tiles[:n].clone(), nt=nt.clone(),
                         cnt=(zb[1024:2048:32] if mine else nx['cur']).clone(), used=used_rows, ok=bool((rrow[~loc] == -1).all()),
                         padzero=bool((rec[pad] == 0).all()), rows_ok=rec[rrow[loc].long()], ei=ei,
                         tok=torch.arange(T, device=dev)[:, None].expand(T, 8)[loc], full=int((nx['cur'] if not mine else zb[1024:2048:32]).max()) >= 256))
    nx['cur'].zero_()
    zb.zero_()
    torch.cuda.synchronize()
    a, b = outs
    same = all(torch.equal(a[k], b[k]) for k in ('tw', 'ti', 'li', 'offs', 'rows', 'tiles', 'nt', 'cnt', 'used'))
    same = same and a['ok'] and b['ok'] and a['padzero'] and b['padzero'] and (a['full'] or T < 300)
    ref = a['ei'].view(torch.uint8).view(T, 8192)
    return same and torch.equal(a['rows_ok'], ref[a['tok']]) and torch.equal(b['rows_ok'], ref[b['tok']])


_t1_prev_prepare = prepare


def prepare(weights):
    state = _t1_prev_prepare(weights)
    if T1_ON:
        if _STK_ZBAR[0] is None:
            _STK_ZBAR[0] = torch.zeros(2048, dtype=torch.int32, device=weights['w13'].device)
        bm = state['bnd_mod']
        if not isinstance(bm, _StkBndProxy):
            bm = _StkBndProxy(bm)
            state['bnd_mod'] = bm
        _STK_BND[0] = bm
        try:
            tl = sorted({max(T1_MIN, 520), 753, min(T1_MAX, 2047)} | ({3012, min(T1_MAX, 8191)} if T1_MAX >= 3012 else set()))
            ok = _STK_ZBAR[0].numel() >= 2048 and all(_t1_selftest(state, T, 4321 + T) for T in tl)
        except Exception as e:  # noqa: BLE001
            print('t1: route + norm/scatter self-test failed:', e, flush=True)
            ok = False
        if not ok:
            print('t1: route + norm/scatter self-test mismatch: path off', flush=True)
        _T1_READY[0] = ok
        state['native_experts']['cur'].zero_()
        _STK_ZBAR[0].zero_()
        torch.cuda.synchronize()
    return state


def _at_rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (src.count(old), old[:120])
    return src.replace(old, new)


def _at_ec(s):
    s = _at_rep(s, '''#pragma unroll
        for (int j = 0; j < 8; ++j) __stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(o[j][0], o[j][1], o[j][2], o[j][3]));
        __stcg(reinterpret_cast<float2*>(sl + 8 * 128 * 4) + lt, make_float2(la, lb));
        if (ATT_INCOMB) {''', '''#pragma unroll
        for (int j = 0; j < 8; ++j) __stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(o[j][0], o[j][1], o[j][2], o[j][3]));
        __stcg(reinterpret_cast<float2*>(sl + 8 * 128 * 4) + lt, make_float2(la, lb));
        named_sync(1 + c, 128);   // the warpgroup's slot is stored: one release counts it for attn_comb
        if (lt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.cnt + ((b * 2 + sg.h) * p.nqb + sg.qi) * ATT_CW + c) : "memory");
        if (ATT_INCOMB) {''')
    s = _at_rep(s, '''  if (b >= p.B) return;
  const int G = p.agrid;''', '''  if (b >= p.B) { asm volatile("griddepcontrol.wait;" ::: "memory"); return; }
  const int G = p.agrid;''')
    s = _at_rep(s, '''  if (X1 <= X0) return;
  const int* tu_''', '''  if (X1 <= X0) { asm volatile("griddepcontrol.wait;" ::: "memory"); return; }
  const int* tu_''')
    s = _at_rep(s, '''  if (c0 == c1) return;   // whole in one CTA: attn_fwd finished it
  asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: attn_fwd's slots
#if 1
  comb_block(p.pslot, p.ctab, p.qkv, p.out, p.v_scale[0], G, p.nqb, p.L, b, h, qi, c, c0, c1, p.sktab ? tu_[2] : X0, p.sktab ? -1 : W);
}''', '''  if (c0 == c1) { asm volatile("griddepcontrol.wait;" ::: "memory"); return; }   // whole in one CTA: attn_fwd finished it
#if 1
  {
    const int X0f = p.sktab ? tu_[2] : X0, Wf = p.sktab ? -1 : W;
    const int lt = threadIdx.x & 127, warp = lt >> 5, lane = lt & 31, g = lane >> 2, tq = lane & 3;
    const int qb = qb_of(qi, p.nqb);
    const int tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;
    const int ia = qb * ATT_QB + tok_a, ib = qb * ATT_QB + tok_b;
    const bool va = ia < p.L, vb = ib < p.L;
    const int hg = h * 8 + g;
    const size_t ta = (size_t)(b * p.L + ia), tb = (size_t)(b * p.L + ib);
    const float vsc = p.v_scale[0];
    // the gates (projection output, complete before attn_fwd started) and their sigmoids while attn_fwd runs
    const __nv_bfloat16* gra = p.qkv + ta * 2304 + 1280 + hg * 64;
    const __nv_bfloat16* grb = p.qkv + tb * 2304 + 1280 + hg * 64;
    float2 ga[8], gb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = j * 8 + 2 * tq;
      const u32 gva = va ? __ldg(reinterpret_cast<const unsigned int*>(gra + d)) : 0u;
      const u32 gvb = vb ? __ldg(reinterpret_cast<const unsigned int*>(grb + d)) : 0u;
      ga[j] = make_float2(__fdividef(1.f, 1.f + __expf(-bf_lo_f(gva))), __fdividef(1.f, 1.f + __expf(-bf_hi_f(gva))));
      gb[j] = make_float2(__fdividef(1.f, 1.f + __expf(-bf_lo_f(gvb))), __fdividef(1.f, 1.f + __expf(-bf_hi_f(gvb))));
    }
    // this block's c1 - c0 + 1 parts (one slot each), counted by attn_fwd as they are stored
    int* ecn = p.cnt + ((b * 2 + h) * p.nqb + qi) * ATT_CW + c;
    if (threadIdx.x == 0) {
      const int need = c1 - c0 + 1;
      int v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ecn) : "memory");
        if (v >= need) break;
        __nanosleep(100);
      }
    }
    __syncthreads();
    float o[8][4], la = 0.f, lb = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    for (int k = c0; k <= c1; ++k) {
      const int kind = Wf < 0 ? ((k == c0 && X0f) ? 1 : 0) : ((int)((long long)Wf * k / G) >= X0f ? 0 : 1);
      const float* sk = p.pslot + ((((size_t)b * G + k) * 2 + kind) * ATT_CW + c) * (128 * 34);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);
        o[j][0] += v.x; o[j][1] += v.y; o[j][2] += v.z; o[j][3] += v.w;
      }
      const float2 l2 = __ldcg(reinterpret_cast<const float2*>(sk + 8 * 128 * 4) + lt);
      la += l2.x; lb += l2.y;
    }
    const float ra = la / vsc, rb = lb / vsc;
    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sa += o[j][0] * o[j][0] + o[j][1] * o[j][1];
      sb += o[j][2] * o[j][2] + o[j][3] * o[j][3];
    }
    sa += __shfl_xor_sync(0xffffffff, sa, 1); sa += __shfl_xor_sync(0xffffffff, sa, 2);
    sb += __shfl_xor_sync(0xffffffff, sb, 1); sb += __shfl_xor_sync(0xffffffff, sb, 2);
    const float na = copysignf(rsqrtf(sa * (1.f / 64.f) + 1e-5f * ra * ra), ra), nb = copysignf(rsqrtf(sb * (1.f / 64.f) + 1e-5f * rb * rb), rb);
    __nv_bfloat16* oua = p.out + ta * 1024 + hg * 64;
    __nv_bfloat16* oub = p.out + tb * 1024 + hg * 64;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = j * 8 + 2 * tq;
      if (va) *reinterpret_cast<__nv_bfloat162*>(oua + d) = __floats2bfloat162_rn(o[j][0] * na * ga[j].x, o[j][1] * na * ga[j].y);
      if (vb) *reinterpret_cast<__nv_bfloat162*>(oub + d) = __floats2bfloat162_rn(o[j][2] * nb * gb[j].x, o[j][3] * nb * gb[j].y);
    }
    __syncthreads();
    if (threadIdx.x == 0) *ecn = 0;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");   // complete only after attn_fwd (its whole blocks' output)
}''')
    return s


ATT_VOTE_EC_CUDA_SRC = _at_ec(ATT_EXPQ_CACHE_CUDA_SRC)
ATT_EMPTY_EXPQ_CACHE_CUDA_SRC = _at_ec(ATT_EMPTY_EXPQ_CACHE_CUDA_SRC)
_at_ec_pa_init = PrefillAttention.__init__


def _at_ec_init(self, device, defines=(), grid=None):
    _at_ec_pa_init(self, device, defines, grid)
    if self.mod_sk_vote is not None:
        self.mod_sk_vote = _AttCuda(ATT_VOTE_EC_CUDA_SRC, list(defines) + ['ATT_COMB 3', 'ATT_SK_ONLY 1', 'ATT_VOTEMAX 1', 'ATT_RESC_TRIG 0.7500f', 'ATT_HEADROOM 0.0000f'])
        self.mod_sk_vote.comb3 = True
        self.mod_sk_vote.incomb = False


PrefillAttention.__init__ = _at_ec_init
import os as _t2_os
T2_ON = int(_t2_os.environ.get('T2_ON', '1'))       # 16K front: t2_route + t2_pns
T2C_ON = int(_t2_os.environ.get('T2C_ON', '1'))     # 16K combine: t2_combp
T2_ROUTE = int(_t2_os.environ.get('T2_ROUTE', '1'))   # t2_route (else t1_route)
T2C_SMALL = int(_t2_os.environ.get('T2C_SMALL', '1'))  # t2_combp also for 512 <= T < 8192 (else the Triton combine)
T2_PARTS = 8    # pad-fill parts per expert
T2P_NR = int(_t2_os.environ.get('T2P_NR', '8'))     # t2_combp ring slots (8 KB rows)
T2P_CPS = int(_t2_os.environ.get('T2P_CPS', '3'))    # t2_combp CTAs per SM


def _t2_pg_helpers():
    """rem_tile_pg / rem_tiles_pg / plan_warp_pg, verbatim from the expert module (renamed)."""
    src = _pm__CUDA_SRC
    body = src[src.index('DEVI int rem_tile_pg(int r, int fine) {'):src.index('#define MOE_METADATA_PARTS 64')]
    assert 'plan_warp_pg' in body and 'rem_tiles_pg' in body
    return body.replace('rem_tiles_pg', 't2_rem_tiles_pg').replace('rem_tile_pg', 't2_rem_tile_pg').replace('plan_warp_pg', 't2_plan_warp_pg')


T2_SRC = '\n' + _t2_pg_helpers() + r'''
DEVI void t2_mbar_wait(u32 b, u32 ph) {
  asm volatile("{\n.reg .pred P1;\nW_%=:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
// ---- t2_route: t1_route with a cheaper selection for the 16K routing (issue-bound there: 124 tokens per SM). 32-bit
// keys: the float-order key with its low 3 bits replaced by 7 - (index in the lane); per lane a min/max sort, per round
// one warp max-reduction (lowest lane on equal keys). That order is the exact one (value desc, index asc) unless two of
// the 9 best keys agree in their top 29 bits; then (rare: values within ~2^-20) the warp redoes the selection with
// t1_route's exact 64-bit composite keys. ----
extern "C" __global__ void __launch_bounds__(256) t2_route(T1NP P) {
  const RouteP& p = P.r;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  __shared__ int s_cnt[32], s_base[32];
  if (threadIdx.x < 32) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.cur + threadIdx.x * 32) : "memory");
    s_cnt[threadIdx.x] = 0;
  }
  const bool live = row < p.rows;
  const float* y = p.y + (size_t)(live ? row : 0) * p.ld;
  const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.bias + 8 * lane)), b1 = __ldg(reinterpret_cast<const float4*>(p.bias + 8 * lane + 4));
  const int lstart = __ldg(p.local_start);
  const float4 h0 = *reinterpret_cast<const float4*>(y + 4096 + 8 * lane), h1 = *reinterpret_cast<const float4*>(y + 4096 + 8 * lane + 4);
  const float4 l0 = *reinterpret_cast<const float4*>(y + 4352 + 8 * lane), l1 = *reinterpret_cast<const float4*>(y + 4352 + 8 * lane + 4);
  const float lg[8] = {h0.x + l0.x, h0.y + l0.y, h0.z + l0.z, h0.w + l0.w, h1.x + l1.x, h1.y + l1.y, h1.z + l1.z, h1.w + l1.w};
  const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  float sc[8];
  u32 pk[8], ok8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sc[i] = __fdividef(1.f, 1.f + __expf(-lg[i] * p.mult));
    const float st = sc[i] + bb[i];
    const u32 ub = __float_as_uint(st);
    ok8[i] = st > __int_as_float(0xff800000u) ? ((ub & 0x80000000u) ? ~ub : (ub | 0x80000000u)) : 0u;
    pk[i] = ok8[i] ? (ok8[i] & ~7u) | (u32)(7 - i) : 0u;
  }
#define T2_MM(x, y) do { const u32 a_ = pk[x], b_ = pk[y]; pk[x] = max(a_, b_); pk[y] = min(a_, b_); } while (0)
  T2_MM(0, 2); T2_MM(1, 3); T2_MM(4, 6); T2_MM(5, 7);
  T2_MM(0, 4); T2_MM(1, 5); T2_MM(2, 6); T2_MM(3, 7);
  T2_MM(0, 1); T2_MM(2, 3); T2_MM(4, 5); T2_MM(6, 7);
  T2_MM(2, 4); T2_MM(3, 5);
  T2_MM(1, 4); T2_MM(3, 6);
  T2_MM(1, 2); T2_MM(3, 4); T2_MM(5, 6);
#undef T2_MM
  u32 mk = 0, m9 = 0;
  int my_id = 1 << 30;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const u32 m = __reduce_max_sync(0xffffffffu, pk[0]);
    if (j == 8) { m9 = m; break; }
    const int wl = __ffs(__ballot_sync(0xffffffffu, pk[0] == m)) - 1;
    if (lane == wl) {
#pragma unroll
      for (int i = 0; i < 7; ++i) pk[i] = pk[i + 1];
      pk[7] = 0u;
    }
    if (lane == j) { mk = m; my_id = m ? 8 * wl + 7 - (int)(m & 7u) : 1 << 30; }
  }
  u32 nx = __shfl_down_sync(0xffffffffu, mk, 1);
  if (lane == 7) nx = m9;
  if (__ballot_sync(0xffffffffu, lane < 8 && (mk >> 3) == (nx >> 3))) {   // near tie: t1_route's exact selection
    unsigned long long k8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) k8[i] = ok8[i] ? ((unsigned long long)ok8[i] << 32) | (u32)(0xffffffffu - (u32)(8 * lane + i)) : 0ull;
#define T1_CAS(x, y) do { const bool sw_ = k8[y] > k8[x]; const unsigned long long a_ = k8[x], b_ = k8[y]; k8[x] = sw_ ? b_ : a_; k8[y] = sw_ ? a_ : b_; } while (0)
    T1_CAS(0, 2); T1_CAS(1, 3); T1_CAS(4, 6); T1_CAS(5, 7);
    T1_CAS(0, 4); T1_CAS(1, 5); T1_CAS(2, 6); T1_CAS(3, 7);
    T1_CAS(0, 1); T1_CAS(2, 3); T1_CAS(4, 5); T1_CAS(6, 7);
    T1_CAS(2, 4); T1_CAS(3, 5);
    T1_CAS(1, 4); T1_CAS(3, 6);
    T1_CAS(1, 2); T1_CAS(3, 4); T1_CAS(5, 6);
#undef T1_CAS
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
      const u32 hi = (u32)(k8[0] >> 32), lo = (u32)k8[0];
      const u32 mh = __reduce_max_sync(0xffffffffu, hi);
      const u32 ml = __reduce_max_sync(0xffffffffu, hi == mh ? lo : 0u);
      if (hi == mh && lo == ml) {
#pragma unroll
        for (int i = 0; i < 7; ++i) k8[i] = k8[i + 1];
        k8[7] = 0ull;
      }
      if (lane == j) my_id = mh ? (int)(0xffffffffu - ml) : 1 << 30;
    }
  }
  const bool okm = my_id != (1 << 30);
  const int src = okm ? my_id >> 3 : 0, kk = my_id & 7;
  float my_w = 0.f, sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = __shfl_sync(0xffffffffu, sc[i], src);
    if (kk == i) my_w = v;
  }
  my_w = okm ? my_w : 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) sum += __shfl_sync(0xffffffffu, my_w, j);
  const int e = my_id - lstart;
  const bool loc = live && lane < 8 && (unsigned)e < 32u;
  if (live && lane < 8) {
    const float inv = __fdividef(1.f, sum + 1e-15f);
    p.tw[row * 8 + lane] = my_w * inv;
    p.ti[row * 8 + lane] = my_id;
    p.li[row * 8 + lane] = (my_id - lstart) & 255;
  }
  __syncthreads();
  int lrank = 0;
  if (loc) lrank = atomicAdd(&s_cnt[e], 1);
  __syncthreads();
  if (threadIdx.x < 32) {
    const int n = s_cnt[threadIdx.x];
    if (n) s_base[threadIdx.x] = atomicAdd(p.cur + threadIdx.x * 32, n);
  }
  __syncthreads();
  const int pos = loc ? s_base[e] + lrank : -1;
  if (loc) p.bkt[(size_t)e * p.rows + pos] = (unsigned short)row;
  if (live && lane < 8) p.spos[row * 8 + lane] = pos;
}
// pad rows of expert e's remainder tile (part `part` of them): the page rows r..255 of a full-width remainder, else
// the pg_tail rows r..n of its one or two tiles (moe_pg_metadata's zero fill)
DEVI void t2_padfill(const RouteP& p, const StkGP& a, const int* cnt_s, const int* sb_s, const int* nr_s, int e, int part, int t, int nth = 128) {
  const int c = cnt_s[e], r = c & 255;
  if (!r) return;
  const int nr = nr_s[e] & 0xffff, nb = nr_s[e] >> 16;
  if (nr == 256) {
    unsigned char* base = reinterpret_cast<unsigned char*>(p.xs) + (size_t)(sb_s[e] + (c >> 8)) * 2097152;
    for (int lr = r + part; lr < 256; lr += a.parts)
      for (int i = t; i < 512; i += nth)
        *reinterpret_cast<uint4*>(base + ((size_t)(i >> 3) * 256 + lr) * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
    return;
  }
#pragma unroll
  for (int q2 = 0; q2 < 2; ++q2) {
    const int n = q2 ? nb : nr;
    if (n == 0) continue;
    unsigned char* base = a.xt + (size_t)e * 2097152 + (size_t)(q2 ? nr : 0) * 8192;
    const int used = q2 ? r - nr : (r < nr ? r : nr);
    for (int lr = used + part; lr < n; lr += a.parts)
      for (int i = t; i < 512; i += nth)
        *reinterpret_cast<uint4*>(base + (size_t)(i >> 3) * n * 128 + lr * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
  }
}
// ---- t2_pns: CTA t < T: token t; CTA T: the plan (offsets / tiles / tile count / rows) + the slot table (expert e's
// 256-row block j -> slot sb[e] + j). r = the routing's RouteP (xb pooled BF16 rows, xs pages, tslot slot table),
// g = StkGP (xt = pg_tail, counts = t1_route's per-expert lines, p = scratch for the plan's dry run). ----
extern "C" __global__ void __launch_bounds__(128, 8) t2_pns(T1NP P) {
  const RouteP& p = P.r;
  const StkGP& a = P.g;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
  const int tok = blockIdx.x;
  const int fine = a.order >> 8;
  __shared__ float red[4];
  __shared__ int off_s[32], cnt_s[32], sb_s[32], nr_s[32];
  __shared__ unsigned long long mdst[8];
  __shared__ int mn[8], mlr[8];
  if (tok == p.rows) {
#pragma unroll 1
    for (int it = 0; it < 2; ++it) {
      if (it) asm volatile("griddepcontrol.wait;" ::: "memory");
      if (t < 32) {
        int* scr = reinterpret_cast<int*>(const_cast<unsigned short*>(a.p));
        const int c = it ? a.counts[t * 32] : 200 + 297 * t;
        cnt_s[t] = c;
        __syncwarp();
        t2_plan_warp_pg(cnt_s, it ? a.offsets : scr, it ? a.tiles : reinterpret_cast<int4*>(scr + 128), it ? a.ntiles : scr + 64,
                        it ? a.rows : scr + 32, a.order, t);
        int nr, nb;
        t2_rem_tiles_pg(c & 255, fine, nr, nb);
        const int nblk = (c >> 8) + (nr == 256);
        int v = nblk;
#pragma unroll
        for (int o2 = 1; o2 < 32; o2 <<= 1) {
          const int a2 = __shfl_up_sync(0xffffffffu, v, o2);
          if (t >= o2) v += a2;
        }
        int* ts = it ? p.tslot + t * (-p.kmax) : scr + 4096 + t * 64;
        for (int j = 0; j < nblk; ++j) ts[j] = v - nblk + j;
      }
    }
    return;
  }
  u32 o[16];
  {  // pnr2y's norm, op for op (the row kept as packed BF16: v = its exact FP32 value)
    const unsigned short* xr = p.xb + (size_t)tok * 4096;
    uint2 u[8];
    float q = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) u[k] = *reinterpret_cast<const uint2*>(xr + 512 * k + 4 * t);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float v0 = __uint_as_float(u[k].x << 16), v1 = __uint_as_float(u[k].x & 0xFFFF0000u);
      const float v2 = __uint_as_float(u[k].y << 16), v3 = __uint_as_float(u[k].y & 0xFFFF0000u);
      q += v0 * v0; q += v1 * v1; q += v2 * v2; q += v3 * v3;
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) q += __shfl_xor_sync(0xffffffff, q, o2);
    if (lane == 0) red[wp] = q;
    __syncthreads();
    q = red[0] + red[1] + red[2] + red[3];
    const float r = rsqrtf(q * (1.f / 4096.f) + p.eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float4 w = *reinterpret_cast<const float4*>(p.w + 512 * k + 4 * t);
      o[2 * k] = pack_bf(__uint_as_float(u[k].x << 16) * r * w.x, __uint_as_float(u[k].x & 0xFFFF0000u) * r * w.y);
      o[2 * k + 1] = pack_bf(__uint_as_float(u[k].y << 16) * r * w.z, __uint_as_float(u[k].y & 0xFFFF0000u) * r * w.w);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int c = 0, l = -1, ps = 0;
  if (t < 32) c = a.counts[t * 32];
  if (wp == 1 && lane < 8) {
    l = a.lid[tok * 8 + lane];
    ps = a.pos[tok * 8 + lane];
  }
  if (t < 32) {
    int nr, nb;
    t2_rem_tiles_pg(c & 255, fine, nr, nb);
    const int padded = (c >> 8) * 256 + nr + nb, nblk = (c >> 8) + (nr == 256);
    const int me = padded | (nblk << 20);
    int v = me;
#pragma unroll
    for (int o2 = 1; o2 < 32; o2 <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o2);
      if (t >= o2) v += a2;
    }
    v -= me;
    off_s[t] = v & 0xfffff;
    sb_s[t] = v >> 20;
    cnt_s[t] = c;
    nr_s[t] = nr | (nb << 16);
  }
  __syncthreads();
  if (wp == 1 && lane < 8) {
    const int k = lane;
    if (l < 0 || l >= 32) {
      a.rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      a.rrow[tok * 8 + k] = off_s[l] + ps;
      const int full = cnt_s[l] >> 8, nr = nr_s[l] & 0xffff, nb = nr_s[l] >> 16, blk = ps >> 8, lr = ps & 255;
      unsigned char* d;
      int n;
      if (blk < full || nr == 256) {
        d = reinterpret_cast<unsigned char*>(p.xs) + (size_t)(sb_s[l] + blk) * 2097152 + lr * 128;
        n = 256;
      } else {
        const int row0 = lr < nr ? 0 : nr;
        n = lr < nr ? nr : nb;
        d = a.xt + (size_t)l * 2097152 + (size_t)row0 * 8192 + (lr - row0) * 128;
      }
      mdst[k] = reinterpret_cast<unsigned long long>(d);
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  __syncthreads();
  // thread t holds columns 512 k + 4 t .. +3: stage 8 k + (t >> 4), 16-byte chunk (t >> 1) & 7, half t & 1
  const int ch = (t >> 1) & 7, half = t & 1, s0 = t >> 4;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];
    if (n == 0) continue;
    const int x = mlr[k] & 7;
    unsigned char* rowp = reinterpret_cast<unsigned char*>(mdst[k]) + (((ch ^ x) << 4) | (half << 3));
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
      *reinterpret_cast<uint2*>(rowp + (size_t)(8 * kk + s0) * n * 128) = make_uint2(o[2 * kk], o[2 * kk + 1]);
  }
  for (int idx = tok; idx < 32 * a.parts; idx += p.rows) t2_padfill(p, a, cnt_s, sb_s, nr_s, idx / a.parts, idx % a.parts, t);
}
// ---- t2_comb: the MoE combine, one CTA (128 threads) per token, every local row in flight (cp.async, up to 4 in
// shared memory); op for op the Triton combine (num_warps = 8: thread t plays its threads t and t + 128; butterfly
// 16..1, cross-warp ((p0+p4)+(p2+p6))+((p1+p5)+(p3+p7)), rsqrt.approx(fma(sum, 2^-12, 1e-8)), fma(y, rr*w, acc)).
// CTA 0 also does the Triton program 0's resets (+ the page slot table / slot count, t1_route's counter lines). ----
struct T2CP {
  const unsigned short* y; const int* rrow; const int* lid; const float* tw; const unsigned short* pw; unsigned short* out;
  int* reset; int* zs; int zsn; int* zbar; int zbarn; int* pgs; int pgsn; int* pgc;
};
DEVI float t2c_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEVI float t2c_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEVI float t2c_fma(float a, float b, float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
DEVI float t2c_lo(u32 u) { return __uint_as_float(u << 16); }
DEVI float t2c_hi(u32 u) { return __uint_as_float(u & 0xffff0000u); }
DEVI float t2c_half(const uint4& q, const float* p) {
  const float v0 = t2c_mul(p[0], t2c_lo(q.x)), v1 = t2c_mul(p[1], t2c_hi(q.x)), v2 = t2c_mul(p[2], t2c_lo(q.y)), v3 = t2c_mul(p[3], t2c_hi(q.y));
  const float v4 = t2c_mul(p[4], t2c_lo(q.z)), v5 = t2c_mul(p[5], t2c_hi(q.z)), v6 = t2c_mul(p[6], t2c_lo(q.w)), v7 = t2c_mul(p[7], t2c_hi(q.w));
  const float q0 = t2c_fma(v0, v0, t2c_mul(v1, v1)), q1 = t2c_fma(v2, v2, t2c_mul(v3, v3));
  const float q2 = t2c_fma(v4, v4, t2c_mul(v5, v5)), q3 = t2c_fma(v6, v6, t2c_mul(v7, v7));
  return t2c_add(t2c_add(q0, q1), t2c_add(q2, q3));
}
DEVI float t2c_bfly(float x) {
#pragma unroll
  for (int o = 16; o; o >>= 1) x = t2c_add(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}
// ---- t2_combp: the same combine, persistent. G CTAs x 288 threads: warps 0-7 = the Triton program's 256 threads
// (thread T: uint4 T and 256 + T of each row; op for op as t2_comb), warp 8 lane 0 = producer: the CTA's tokens
// b, b + G, ... in order, each local row one 8 KB bulk copy into a ring of T2P_NR shared slots (full / empty
// mbarriers), up to T2P_NR rows ahead of the combine. Route lists of all the CTA's tokens loaded once up front. ----
struct T2PP { T2CP c; int T, mt; };
extern "C" __global__ void __launch_bounds__(288, T2P_CPS) t2_combp(T2PP P) {
  const T2CP& c = P.c;
  extern __shared__ __align__(1024) unsigned char t2p_sm[];
  const uint4* ring = reinterpret_cast<const uint4*>(t2p_sm);
  int* s_row = reinterpret_cast<int*>(t2p_sm + T2P_NR * 8192);
  float* s_w = reinterpret_cast<float*>(s_row + 8 * P.mt);
  int* s_n = reinterpret_cast<int*>(s_w + 8 * P.mt);
  __shared__ __align__(8) unsigned long long bars[2 * T2P_NR];   // full[i], empty[i] = bars[T2P_NR + i]
  __shared__ __align__(16) float part[2][1][8];
  const int t = threadIdx.x, lane = t & 31, wr = t >> 5;
  const int G = gridDim.x, b = blockIdx.x;
  const int ntok = (P.T - b + G - 1) / G;
  const u32 bar0 = (u32)__cvta_generic_to_shared(bars), ring0 = (u32)__cvta_generic_to_shared(t2p_sm);
  if (b == 0) {
    if (t < 32) c.reset[t] = 0;
    for (int i = t; i < c.zsn; i += 288) c.zs[i] = 0;
    for (int i = t; i < c.zbarn; i += 288) c.zbar[i] = 0;
    for (int i = t; i < c.pgsn; i += 288) c.pgs[i] = -1;
    if (t == 0 && c.pgc) *c.pgc = 0;
  }
  if (t == 0) {
    for (int i = 0; i < T2P_NR; ++i) {
      asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(bar0 + 8 * i));
      asm volatile("mbarrier.init.shared.b64 [%0], 256;" :: "r"(bar0 + 8 * (T2P_NR + i)));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int j0 = 0; j0 < ntok; j0 += 36) {   // thread i: token j0 + i / 8, route i % 8
    const int j = j0 + (t >> 3), k = t & 7;
    int l = -1, r = 0;
    float w = 0.f;
    if (j < ntok) { const int tk = b + j * G; l = c.lid[tk * 8 + k]; r = c.rrow[tk * 8 + k]; w = c.tw[tk * 8 + k]; }
    const bool loc = j < ntok && l >= 0 && l < 32;
    const unsigned m = (__ballot_sync(0xffffffffu, loc) >> (lane & 24)) & 0xffu;
    if (loc) { const int q = __popc(m & ((1u << k) - 1)); s_row[8 * j + q] = r; s_w[8 * j + q] = w; }
    if (k == 0 && j < ntok) s_n[j] = __popc(m);
  }
  __syncthreads();
  if (wr == 8) {
    if (lane == 0) {
      int seq = 0;
      for (int j = 0; j < ntok; ++j) {
        const int n = s_n[j];
        for (int q = 0; q < n; ++q, ++seq) {
          const int slot = seq % T2P_NR, rnd = seq / T2P_NR;
          if (rnd) t2_mbar_wait(bar0 + 8 * (T2P_NR + slot), (rnd - 1) & 1);
          asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], 8192;" :: "r"(bar0 + 8 * slot) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];"
                       :: "r"(ring0 + slot * 8192), "l"(c.y + (size_t)s_row[8 * j + q] * 4096), "r"(bar0 + 8 * slot) : "memory");
        }
      }
    }
    return;
  }
  float p[2][8];   // pw1 = f32(pw) + 1 of uint4 t and 256 + t
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(c.pw) + t + 256 * h);
    p[h][0] = t2c_add(t2c_lo(w.x), 1.f); p[h][1] = t2c_add(t2c_hi(w.x), 1.f); p[h][2] = t2c_add(t2c_lo(w.y), 1.f); p[h][3] = t2c_add(t2c_hi(w.y), 1.f);
    p[h][4] = t2c_add(t2c_lo(w.z), 1.f); p[h][5] = t2c_add(t2c_hi(w.z), 1.f); p[h][6] = t2c_add(t2c_lo(w.w), 1.f); p[h][7] = t2c_add(t2c_hi(w.w), 1.f);
  }
  // rows one at a time: the row's squares -> block sum (part[], double-buffered by row parity) -> its scale -> the
  // accumulation of the products kept in registers (the Triton program's ops and route order)
  int slot = 0, par = 0, rp = 0;
  for (int j = 0; j < ntok; ++j) {
    const int n = s_n[j];
    float acc[2][8] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
    for (int q = 0; q < n; ++q) {
      t2_mbar_wait(bar0 + 8 * slot, par);
      const uint4 qa = ring[slot * 512 + t], qb = ring[slot * 512 + 256 + t];
      float v[2][8];
      v[0][0] = t2c_mul(p[0][0], t2c_lo(qa.x)); v[0][1] = t2c_mul(p[0][1], t2c_hi(qa.x)); v[0][2] = t2c_mul(p[0][2], t2c_lo(qa.y)); v[0][3] = t2c_mul(p[0][3], t2c_hi(qa.y));
      v[0][4] = t2c_mul(p[0][4], t2c_lo(qa.z)); v[0][5] = t2c_mul(p[0][5], t2c_hi(qa.z)); v[0][6] = t2c_mul(p[0][6], t2c_lo(qa.w)); v[0][7] = t2c_mul(p[0][7], t2c_hi(qa.w));
      v[1][0] = t2c_mul(p[1][0], t2c_lo(qb.x)); v[1][1] = t2c_mul(p[1][1], t2c_hi(qb.x)); v[1][2] = t2c_mul(p[1][2], t2c_lo(qb.y)); v[1][3] = t2c_mul(p[1][3], t2c_hi(qb.y));
      v[1][4] = t2c_mul(p[1][4], t2c_lo(qb.z)); v[1][5] = t2c_mul(p[1][5], t2c_hi(qb.z)); v[1][6] = t2c_mul(p[1][6], t2c_lo(qb.w)); v[1][7] = t2c_mul(p[1][7], t2c_hi(qb.w));
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // W11V pf_fix
      asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar0 + 8 * (T2P_NR + slot)) : "memory");
      float hs[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float q0 = t2c_fma(v[h][0], v[h][0], t2c_mul(v[h][1], v[h][1])), q1 = t2c_fma(v[h][2], v[h][2], t2c_mul(v[h][3], v[h][3]));
        const float q2 = t2c_fma(v[h][4], v[h][4], t2c_mul(v[h][5], v[h][5])), q3 = t2c_fma(v[h][6], v[h][6], t2c_mul(v[h][7], v[h][7]));
        hs[h] = t2c_add(t2c_add(q0, q1), t2c_add(q2, q3));
      }
      const float pa = t2c_bfly(t2c_add(hs[0], hs[1]));
      if (lane == 0) part[rp][0][wr] = pa;
      asm volatile("bar.sync 1, 256;" ::: "memory");
      const float4 u0 = *reinterpret_cast<const float4*>(part[rp][0]), u1 = *reinterpret_cast<const float4*>(part[rp][0] + 4);
      const float tot = t2c_add(t2c_add(t2c_add(u0.x, u1.x), t2c_add(u0.z, u1.z)), t2c_add(t2c_add(u0.y, u1.y), t2c_add(u0.w, u1.w)));
      float x, rr;
      asm("fma.rn.f32 %0, %1, 0f39800000, 0f322BCC77;" : "=f"(x) : "f"(tot));
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rr) : "f"(x));
      const float sk = t2c_mul(rr, s_w[8 * j + q]);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[h][e] = t2c_fma(v[h][e], sk, acc[h][e]);
      rp ^= 1;
      if (++slot == T2P_NR) { slot = 0; par ^= 1; }
    }
    uint4* ov = reinterpret_cast<uint4*>(c.out) + (size_t)(b + j * G) * 512;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 o;
      o.x = pack_bf(acc[h][0], acc[h][1]); o.y = pack_bf(acc[h][2], acc[h][3]); o.z = pack_bf(acc[h][4], acc[h][5]); o.w = pack_bf(acc[h][6], acc[h][7]);
      ov[t + 256 * h] = o;
    }
  }
}
'''
ROUTE_SRC = ROUTE_SRC + '#define T2P_NR %d\n#define T2P_CPS %d\n' % (T2P_NR, T2P_CPS) + T2_SRC
_T2_READY = [False, False, False]   # [16K route front, 16K combine, combine below 8192]
_T2_RT = [False]             # t2_route checked


class _T2CP(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ('y', 'rrow', 'lid', 'tw', 'pw', 'out', 'reset', 'zs')] + [('zsn', ctypes.c_int), ('zbar', ctypes.c_void_p), ('zbarn', ctypes.c_int), ('pgs', ctypes.c_void_p), ('pgsn', ctypes.c_int), ('pgc', ctypes.c_void_p)]


class _T2PP(ctypes.Structure):
    _fields_ = [('c', _T2CP), ('T', ctypes.c_int), ('mt', ctypes.c_int)]




_t2_proxy_prev_launch = _StkBndProxy.launch


def _t2_proxy_launch(self, name, grid, block, smem, params, pdl=False):
    """a public-page pnr2y launch is held back: the 16K expert path runs t1_route + t2_pns instead"""
    if name == 'pnr2y' and T2_ON and _T2_READY[0] and params.xs and params.kmax < 0 and grid >= 8192:
        self.flush()
        self.pending2 = (params, grid)
        return
    self.flush2()
    return _t2_proxy_prev_launch(self, name, grid, block, smem, params, pdl)


def _t2_flush2(self):
    pend = getattr(self, 'pending2', None)
    if pend is not None:
        self.pending2 = None
        self._m.launch('pnr2y', pend[1], 160, 0, pend[0])


_StkBndProxy.launch = _t2_proxy_launch
_StkBndProxy.flush2 = _t2_flush2


def _t2_combp(ps, y, rrow, lid, tw, out, counts, zs, zb, pgs, pgsn, pgc, M):
    G = min(M, T2P_CPS * ps['nsm'])
    mt = (M + G - 1) // G
    prm = _T2CP(y.data_ptr(), rrow.data_ptr(), lid.data_ptr(), tw.data_ptr(), ps['g_post_expert_norm'].data_ptr(), out.data_ptr(), counts.data_ptr(),
                zs.data_ptr(), zs.numel(), zb.data_ptr() if zb is not None else 0, zb.numel() if zb is not None else 0,
                pgs.data_ptr() if pgs is not None else 0, pgsn, pgc.data_ptr() if pgc is not None else 0)
    _STK_BND[0]._m.launch('t2_combp', G, 288, T2P_NR * 8192 + 68 * mt, _T2PP(prm, M, mt))


_t2_prev_stk_combine = _stk_combine


def _stk_combine(ex, lid, topk_weights, ps, nx, out, M, pg_xs, state, counts):
    if (T2C_SMALL and _T2_READY[2] and pg_xs is None and 512 <= M < 8192 and _stk_pf_unpool(state, M) is None and not STK_COMB_HOIST
            and not STK_COMB_PDL):
        _t2_combp(ps, ex['y'], ex['rrow'], lid, topk_weights, out, counts, ps['moe_zero_scratch'], _STK_ZBAR[0], None, 0, None, M)
        return
    return _t2_prev_stk_combine(ex, lid, topk_weights, ps, nx, out, M, pg_xs, state, counts)


def _t2_combine(state, y, rrow, lid, tw, out, counts, M, mine):
    """the 16K combine + the Triton combine's resets (+ the page slot table / count, t1_route's counter lines)"""
    ps, nx = state['public_experts'], state['native_experts']
    zs, zb = ps['moe_zero_scratch'], _STK_ZBAR[0]
    if mine:
        _t2_combp(ps, y, rrow, lid, tw, out, counts, zs, zb, nx['tslot'], 32 * PG_KMAX, nx['nslot'], M)
        return
    _stk_combine_kernel[M,](y, rrow, lid, tw, ps['ones32'], ps['g_post_expert_norm'], out, counts, nx['tslot'], nx['nslot'], zs, 0, 1, 1, 0, zb,
                            H=4096, PGK=PG_KMAX, num_warps=8, ZERO_SIZE=zs.numel(), ZERO_BLOCK=triton.next_power_of_2(zs.numel()), ZBAR=zb.numel())


_t2_prev_experts = _experts


def _t2_run_front(state, rp, x, lid, M):
    """t1_route + t2_pns for M tokens: the plan / rrow the 16K MoE reads (pages + pg_tail filled)"""
    ps, nx = state['public_experts'], state['native_experts']
    dev = x.device
    md = dict(offsets=torch.empty((32,), dtype=torch.int32, device=dev), rows=torch.empty((32,), dtype=torch.int32, device=dev),
              tiles=torch.empty((_pm__max_tiles(M), 4), dtype=torch.int32, device=dev), ntiles=torch.empty((1,), dtype=torch.int32, device=dev),
              rrow=torch.empty((M, 8), dtype=torch.int32, device=dev), fine=1 if _pm_FINE_MIN_T and M >= _pm_FINE_MIN_T else 0)
    order = _pm_MOE_ORDER_LARGE | md['fine'] << _pm_MOE_FINE_ORDER_SHIFT
    gp = _stk_gp(ps, x, lid, nx['spos'].view(-1)[:M * 8].view(M, 8), nx['cur'], ps['pg_tail'], md['rrow'], md['offsets'], md['tiles'], md['ntiles'], md['rows'], order, M, 0, T2_PARTS)
    prm = _T1NP(rp, gp)
    prm.r.y = rp.y - 4096 * 4   # t1_route reads the logits at y + 4096 / + 4352: the router GEMM's hi | lo halves (ld 512)
    prm.r.ld = 512
    prm.r.cur = prm.g.counts = _STK_ZBAR[0].data_ptr() + 1024 * 4   # per-expert lines of the barrier words the combine zeroes
    m = _STK_BND[0]._m
    m.launch('t2_route' if _T2_RT[0] else 't1_route', (M + 7) // 8, 256, 0, prm, pdl=True)
    m.launch('t2_pns', M + 1, 128, 0, prm, pdl=True)
    return md


def _t2_moe(state, pg_xs, md, lid, M):
    ps, nx = state['public_experts'], state['native_experts']
    maxrows = M * _pm_TOP_K + _pm_LOCAL_EXPERTS * _pm_MAX_PADDED_ROWS_PER_EXPERT
    inter = torch.empty((maxrows, _pm_D_EXPERT), dtype=torch.bfloat16, device=pg_xs.device)
    y = torch.empty_like(inter)
    zb = ps['moe_zero_scratch']
    ps['mod'].moe_fused_pg(ps['w13r'], ps['w2r'], pg_xs, inter, y, md['tiles'], md['ntiles'], ps['w13_gs'], ps['w2_gs'], ps['nsm'], ps['smem'], zb[0:1],
                           zb[1:1 + _pm__max_tiles(M)], ps['moe_dbg'], ps['moe_flags'] | md['fine'] << _pm_MOE_FINE_ORDER_SHIFT, ps['no_zero'], ps['no_zero'],
                           md['rrow'], lid, ps['no_zero_f'], ps['g_post_expert_norm'], ps['no_zero_b'], nx['tslot'], md['offsets'], PG_KMAX, ps['pg_tail'])
    return y


def _experts(x, topk_weights, topk_ids, state, prenorm=False, bucketed=False, pg_xs=None):
    M = x.shape[0]
    bp = _STK_BND[0]
    pend = getattr(bp, 'pending2', None) if bp is not None else None
    if pend is None or prenorm or not bucketed or pg_xs is None or pend[1] != M:
        if pend is not None:
            bp.flush2()
        return _t2_prev_experts(x, topk_weights, topk_ids, state, prenorm, bucketed, pg_xs)
    bp.pending2 = None
    md = _t2_run_front(state, pend[0], x, topk_ids, M)
    y = _t2_moe(state, pg_xs, md, topk_ids, M)
    out = torch.empty_like(x)
    _t2_combine(state, y, md['rrow'], topk_ids, topk_weights, out, state['native_experts']['cur'], M, _T2_READY[1])
    return out


def _t2_view(state, offs, tiles):
    """the rows the 16K MoE's GEMM1 reads, tile by tile (pages via the slot table, remainder tiles from pg_tail), in
    natural k order: [rows, 8192] bytes + the mask of rows inside tiles"""
    ps, nx = state['public_experts'], state['native_experts']
    xs, tl = ps['pg_xs'].view(torch.uint8).view(-1), ps['pg_tail'].view(torch.uint8).view(-1)
    ts, offs = nx['tslot'].cpu().tolist(), offs.cpu().tolist()
    nrow = max(r0 + n for _, r0, n, _ in tiles)
    rec = torch.zeros((nrow, 8192), dtype=torch.uint8, device=xs.device)
    inlay = torch.zeros(nrow, dtype=torch.bool, device=xs.device)
    for e, r0, n, _ in tiles:
        pp = r0 - offs[e]
        src, b = (xs, ts[e * PG_KMAX + (pp >> 8)] * 2097152) if n == 256 else (tl, e * 2097152 + (pp & 255) * 8192)
        blk = src[b:b + n * 8192].view(64, n, 8, 16)
        lr = torch.arange(n, device=xs.device)
        rec[r0:r0 + n] = blk[:, lr[:, None], torch.arange(8, device=xs.device)[None, :] ^ (lr[:, None] & 7)].permute(1, 0, 2, 3).reshape(n, 8192)
        inlay[r0:r0 + n] = True
    return rec, inlay


def _t2_idle(state, dirty=False):
    ps, nx, zb = state['public_experts'], state['native_experts'], _STK_ZBAR[0]
    if dirty:
        nx['cur'].fill_(5), ps['moe_zero_scratch'].fill_(3), zb.fill_(9), nx['tslot'].fill_(7), nx['nslot'].fill_(4)
        return True
    torch.cuda.synchronize()
    return bool((nx['cur'] == 0).all() and (ps['moe_zero_scratch'] == 0).all() and (zb == 0).all() and (nx['tslot'][:32 * PG_KMAX] == -1).all() and (nx['nslot'][:1] == 0).all())


def _t2_selftest(state, T, seed):
    """prepare-time check (untimed), skewed random pooled rows / logits (hot experts with full pages, every remainder
    width): t2's front vs pnr2y + moe_pg_metadata (routing, counts, plan, every local route's row as the MoE reads it,
    pad rows zero, rrow inside its tile); t2_comb vs the Triton combine on the same MoE output (bit for bit, resets).
    (The MoE output itself is not reproducible run to run in s6: rows move between full and remainder tiles.)"""
    dev = state['pool_route_w'].device
    nx, ps = state['native_experts'], state['public_experts']
    g = torch.Generator(device=dev).manual_seed(seed)
    pooled = (torch.randn(T, D_EXPERT, device=dev, generator=g) * 2.0).to(torch.bfloat16)
    lg = torch.randn(T, 512, device=dev, generator=g)
    lg[:, :256] *= 3.0
    lg[:, :2] += 40.0
    lg[:, 2:6] += 12.0
    lg[:, 6:32] += torch.linspace(0.0, 8.0, 26, device=dev)
    lg[:, 256:] *= 1e-3
    ls = torch.zeros(1, dtype=torch.int32, device=dev)
    pg_xs = ps['pg_xs']
    res = []
    for mine in (False, True):
        ei = torch.zeros((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        tw = torch.empty(T, 8, device=dev)
        ti = torch.empty(T, 8, dtype=torch.int32, device=dev)
        li = torch.empty(T, 8, dtype=torch.int32, device=dev)
        rp = _RouteP(lg.data_ptr(), 512, state['pre_expert_w32'].data_ptr(), ei.data_ptr(), state['router_bias32'].data_ptr(), tw.data_ptr(), ti.data_ptr(), li.data_ptr(), ls.data_ptr(), ROUTER_MULT, RMS_EPS, T, nx['cur'].data_ptr(), nx['bkt'].data_ptr(), nx['spos'].data_ptr(), pooled.data_ptr(), nx['tslot'].data_ptr(), nx['nslot'].data_ptr(), pg_xs.data_ptr(), -PG_KMAX)
        if mine:
            md = _t2_run_front(state, rp, ei, li, T)
            cnt = _STK_ZBAR[0][1024:2048:32]
        else:
            md = dict(offsets=torch.empty(32, dtype=torch.int32, device=dev), rows=torch.empty(32, dtype=torch.int32, device=dev),
                      tiles=torch.zeros((_pm__max_tiles(T), 4), dtype=torch.int32, device=dev), ntiles=torch.empty(1, dtype=torch.int32, device=dev),
                      rrow=torch.empty((T, 8), dtype=torch.int32, device=dev))
            state['bnd_mod']._m.launch('pnr2y', T, 160, 0, rp)
            ps['mod'].moe_pg_metadata(nx['cur'], li, nx['spos'].view(-1)[:T * 8].view(T, 8), md['offsets'], md['tiles'], md['ntiles'], md['rows'], md['rrow'],
                                      _pm_MOE_ORDER_LARGE | 1 << _pm_MOE_FINE_ORDER_SHIFT, pg_xs, nx['tslot'], PG_KMAX, ps['pg_tail'])
            cnt = nx['cur']
        torch.cuda.synchronize()
        n = int(md['ntiles'])
        tiles = md['tiles'][:n].cpu().tolist()
        rec, inlay = _t2_view(state, md['offsets'], tiles)
        loc = (li >= 0) & (li < 32)
        rr = md['rrow'][loc].long()
        used = torch.zeros_like(inlay)
        used[rr] = True
        r = dict(rt=(tw.clone(), ti.clone(), li.clone()), plan=(md['offsets'].clone(), md['rows'].clone(), md['tiles'][:n].clone(), cnt.clone()),
                 rows=rec[rr], ok=bool(inlay[rr].all() and (rec[inlay & ~used] == 0).all() and (md['rrow'][~loc] == -1).all() and int(used.sum()) == int(loc.sum())))
        del rec, inlay
        if mine:   # the combines on one MoE output of this front
            y = _t2_moe(state, pg_xs, md, li, T)
            outs = []
            for c2 in (0, 1):
                o = torch.full((T, D_EXPERT), 7.0, dtype=torch.bfloat16, device=dev)
                _t2_idle(state, dirty=c2 > 0)
                _t2_combine(state, y, md['rrow'], li, tw, o, nx['cur'], T, c2)
                outs.append((o, _t2_idle(state)))
            r['comb'] = torch.equal(outs[0][0], outs[1][0]) and outs[0][1] and outs[1][1]
            del y
        else:
            nx['cur'].zero_(), nx['tslot'].fill_(-1), nx['nslot'].zero_()
        res.append(r)
    a, b = res
    front = a['ok'] and b['ok'] and all(torch.equal(u, v) for k in ('rt', 'plan') for u, v in zip(a[k], b[k])) and torch.equal(a['rows'], b['rows'])
    return [front, front and b['comb']]


def _t2_rt_test(state, T=2048):
    """routing alone, tie-heavy (logits on a 1/4 grid, zero bias: many exactly equal scores) and near-tie (scores
    1-8 ulps apart) inputs: t2_route vs pnr2y's selection (ids, weights, local ids)"""
    dev = state['pool_route_w'].device
    nx = state['native_experts']
    g = torch.Generator(device=dev).manual_seed(99)
    ok = True
    for kind in (0, 1):
        if kind == 0:
            lg = torch.zeros(T, 512, device=dev)
            lg[:, :256] = torch.round(torch.randn(T, 256, device=dev, generator=g) * 2.0) / 4.0
            bias = torch.zeros(256, device=dev)
        else:
            lg = torch.zeros(T, 512, device=dev)
            lg[:, :256] = torch.randn(T, 256, device=dev, generator=g) * 0.05
            bias = (torch.arange(256, device=dev) % 8).float() * 6e-8 + 0.5
        ls = torch.zeros(1, dtype=torch.int32, device=dev)
        xb = torch.zeros(T, D_EXPERT, dtype=torch.bfloat16, device=dev)
        outs = []
        for mine in (False, True):
            tw = torch.empty(T, 8, device=dev)
            ti = torch.empty(T, 8, dtype=torch.int32, device=dev)
            li = torch.empty(T, 8, dtype=torch.int32, device=dev)
            rp = _RouteP(lg.data_ptr(), 512, state['pre_expert_w32'].data_ptr(), 0, bias.data_ptr(), tw.data_ptr(), ti.data_ptr(), li.data_ptr(), ls.data_ptr(), ROUTER_MULT, RMS_EPS, T, nx['cur'].data_ptr(), nx['bkt'].data_ptr(), nx['spos'].data_ptr(), xb.data_ptr(), nx['tslot'].data_ptr(), nx['nslot'].data_ptr(), 0, -PG_KMAX)
            rp.p = xb.data_ptr()
            if mine:
                prm = _T1NP(rp, _StkGP())
                prm.r.y = rp.y - 4096 * 4
                prm.r.cur = _STK_ZBAR[0].data_ptr() + 1024 * 4
                _STK_BND[0]._m.launch('t2_route', (T + 7) // 8, 256, 0, prm)
            else:
                _STK_BND[0]._m.launch('pnr2y', T, 160, 0, rp)
            torch.cuda.synchronize()
            outs.append((tw, ti, li))
            nx['cur'].zero_(), _STK_ZBAR[0].zero_()
        ok = ok and all(torch.equal(a, b) for a, b in zip(*outs))
    return ok


def _t2_comb_test(state, T, seed):
    """t2_combp vs the Triton combine below 8192 tokens (as _stk_combine launches it) on random rows / routes (0..8
    local routes per token): output bytes and the resets (counts, MoE scratch, barrier words)"""
    dev = state['pool_route_w'].device
    ps, nx = state['public_experts'], state['native_experts']
    g = torch.Generator(device=dev).manual_seed(seed)
    maxrows = T * 8 + 32 * 256
    y = (torch.randn(maxrows, 4096, device=dev, generator=g) * 3.0).to(torch.bfloat16)
    nloc = torch.randint(0, 9, (T, 1), device=dev, generator=g)
    loc = torch.rand(T, 8, device=dev, generator=g).argsort(1) < nloc
    lid = torch.where(loc, torch.randint(0, 32, (T, 8), device=dev, generator=g, dtype=torch.int32), torch.randint(32, 256, (T, 8), device=dev, generator=g, dtype=torch.int32))
    rrow = torch.where(loc, torch.randperm(maxrows, device=dev, generator=g)[:T * 8].view(T, 8).to(torch.int32), torch.full((T, 8), -1, dtype=torch.int32, device=dev))
    tw = torch.rand(T, 8, device=dev, generator=g)
    res = []
    for mine in (False, True):
        out = torch.full((T, 4096), 7.0, dtype=torch.bfloat16, device=dev)
        _t2_idle(state, dirty=True)
        nx['tslot'].fill_(-1), nx['nslot'].zero_()
        if mine:
            _t2_combp(ps, y, rrow, lid, tw, out, nx['cur'], ps['moe_zero_scratch'], _STK_ZBAR[0], None, 0, None, T)
        else:
            _t2_prev_stk_combine(dict(y=y, rrow=rrow), lid, tw, ps, nx, out, T, None, state, nx['cur'])
        res.append((out, _t2_idle(state)))
    return torch.equal(res[0][0], res[1][0]) and res[0][1] and res[1][1]


_t2_prev_prepare = prepare


def prepare(weights):
    state = _t2_prev_prepare(weights)
    if (T2_ON or T2C_ON) and isinstance(state.get('bnd_mod'), _StkBndProxy) and _STK_ZBAR[0] is not None and _T1_READY[0]:
        try:
            _T2_RT[0] = bool(T2_ROUTE and _t2_rt_test(state))
            ok = _t2_selftest(state, 16384, 777)
        except Exception as e:  # noqa: BLE001
            print('t2: 16K route front / combine self-test failed:', e, flush=True)
            ok = [False, False]
        if not all(ok):
            print('t2: 16K self-test mismatch (front, combine):', ok, flush=True)
        _T2_READY[0] = bool(T2_ON and ok[0])
        _T2_READY[1] = bool(T2C_ON and ok[1])
        try:
            _T2_READY[2] = bool(T2C_SMALL and all(_t2_comb_test(state, T, 31 + T) for T in (520, 753, 2047, 3012, 8191)))
        except Exception as e:  # noqa: BLE001
            print('t2: combine self-test failed:', e, flush=True)
        nx = state['native_experts']
        nx['cur'].zero_(), state['public_experts']['moe_zero_scratch'].zero_(), _STK_ZBAR[0].zero_(), nx['tslot'].fill_(-1), nx['nslot'].zero_()
        torch.cuda.synchronize()
        print('t2: 16K front / combine / t2_route', _T2_READY, _T2_RT, flush=True)
    return state


def _at2_rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (src.count(old), old[:120])
    return src.replace(old, new)



def _at2_fm(s):
    old = '''        if (masked) {
#pragma unroll
          for (int n8 = 0; n8 < 16; ++n8) {
            const int kc = k0 + n8 * 8 + 2 * tq;
            const u32 m0 = ((kc <= pa && kc >= wa_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pa && kc + 1 >= wa_lo) ? 0xFFFF0000u : 0u);
            const u32 m1 = ((kc <= pb && kc >= wb_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pb && kc + 1 >= wb_lo) ? 0xFFFF0000u : 0u);
            hs[n8][0] = (hs[n8][0] & m0) | (0xFC00FC00u & ~m0);
            hs[n8][1] = (hs[n8][1] & m1) | (0xFC00FC00u & ~m1);
          }
        }'''
    new = '''        const bool at2_tc = k0 + 127 > pmin, at2_tw = p.window && k0 < pmax - (p.window - 1);
        if (masked && at2_tc != at2_tw) {
          // one-sided tile: causal (n8 > q masked) or window (n8 <= q masked), q = floor((d - e) / 8)
          const int ofs = -k0 - 2 * tq - (at2_tc ? 0 : 1);
          const int da = (at2_tc ? pa : wa_lo) + ofs, db = (at2_tc ? pb : wb_lo) + ofs;
          const int sgn = at2_tc ? -1 : 1, c0 = at2_tc ? 127 : 128;
          const u32 dof = at2_tc ? 0x03020100u : 0xFCFDFF00u, stp = at2_tc ? 0x04040404u : 0xFBFBFBFCu;
          auto at2_w = [&](int d) -> u32 { const int q = min(max(d >> 3, -100), 100); return (u32)(c0 + sgn * q) * 0x01010101u + dof; };
          u32 a0 = at2_w(da), a1 = at2_w(da - 1), b0 = at2_w(db), b1 = at2_w(db - 1);
#pragma unroll
          for (int g4 = 0; g4 < 4; ++g4) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int n8 = 4 * g4 + k;
              const u32 sel = (0x88u + 0x11u * k) | ((0xCCu + 0x11u * k) << 8);
              const u32 ma = prmt_b(a0, a1, sel), mb = prmt_b(b0, b1, sel);
              hs[n8][0] = (hs[n8][0] & ~ma) | (0xFC00FC00u & ma);
              hs[n8][1] = (hs[n8][1] & ~mb) | (0xFC00FC00u & mb);
            }
            a0 += stp; a1 += stp; b0 += stp; b1 += stp;
          }
        } else if (masked) {
#pragma unroll
          for (int n8 = 0; n8 < 16; ++n8) {
            const int kc = k0 + n8 * 8 + 2 * tq;
            const u32 m0 = ((kc <= pa && kc >= wa_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pa && kc + 1 >= wa_lo) ? 0xFFFF0000u : 0u);
            const u32 m1 = ((kc <= pb && kc >= wb_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pb && kc + 1 >= wb_lo) ? 0xFFFF0000u : 0u);
            hs[n8][0] = (hs[n8][0] & m0) | (0xFC00FC00u & ~m0);
            hs[n8][1] = (hs[n8][1] & m1) | (0xFC00FC00u & ~m1);
          }
        }'''
    return _at2_rep(s, old, new)


ATT_EXPQ_CACHE_CUDA_SRC = _at2_fm(ATT_EXPQ_CACHE_CUDA_SRC)



def _at2_rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (src.count(old), old[:120])
    return src.replace(old, new)


AT2_HE_REG = 24      # producer warpgroup registers (as in s6)
AT2_HE_FTZ = 1       # ex2.approx.ftz in the sigmoid (same values: 1 + a denormal rounds to 1)
AT2_HE_LAST = 1      # last unit: helpers stage its gates, the consumers finish it from shared memory
_AT2_TB_STRIDE = 388                       # float2 per t row (384 + 4: conflict-free helper reads)
AT2_HE_BYTES = 16 * _AT2_TB_STRIDE * 8 + 24 * 1024   # t buffer + gate buffer beyond the base smem


def _at2_he(s):
    base = 'ATT_NS * 18432 + 16 * ATT_NS + 64 + 1024 + 4096'
    defs = '''
#define AT2_HB (ATT_NS * 18432 + 16 * ATT_NS + 64)          // tfull, tempty (free bias-tile area, ATT_BIAS 0)
#define AT2_TB (%s)
#define AT2_TS %d
#define AT2_HE_FTZ %d
#define AT2_HE_LAST %d
#define AT2_GB (AT2_TB + 16 * AT2_TS * 8)
#if ATT_BIAS
#error AT2 helper epilogue uses the bias-tile area
#endif
DEVI float at2_sig(float v) {
#if AT2_HE_FTZ
  float e; asm("ex2.approx.ftz.f32 %%0, %%1;" : "=f"(e) : "f"(v * __int_as_float(0xBFB8AA3B)));
  return __fdividef(1.f, 1.f + e);
#else
  return __fdividef(1.f, 1.f + __expf(-v));
#endif
}
DEVI void at2_rows(const Params& p, u32 sbase, int b, int h, int tok0, int ti, int nthr) {
  const int hj = ti & 15, r0 = ti >> 4;    // 4-dim group hj of rows r0, r0 + nthr / 16, ...
  const u32 tbh = sbase + AT2_TB + (u32)(((hj >> 1) * AT2_TS + 2 * (hj & 1)) * 8), gbh = sbase + AT2_GB + (u32)(hj * 8);
    __nv_bfloat16* obase = p.out + (size_t)(b * p.L + tok0) * 1024 + h * 512 + hj * 4;
    const int nv = min(ATT_QB, p.L - tok0);
    for (int row = r0; row < ATT_QB * 8; row += nthr >> 4) {
      const int tk = row >> 3, g = row & 7;
      if (tk >= nv) break;
      const u32 ta_ = tbh + (u32)(((tk & 1) * 8 * AT2_TS + (tk >> 3) * 128 + ((tk & 7) >> 1) * 32 + g * 4) * 8);
      float t0, t1, t2, t3; u32 g0, g1;
      asm volatile("ld.shared.v4.f32 {%%0, %%1, %%2, %%3}, [%%4];" : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3) : "r"(ta_) : "memory");
      asm volatile("ld.shared.v2.b32 {%%0, %%1}, [%%2];" : "=r"(g0), "=r"(g1) : "r"(gbh + (u32)(row * 128)) : "memory");
      const float s0 = at2_sig(bf_lo_f(g0)), s1 = at2_sig(bf_hi_f(g0)), s2 = at2_sig(bf_lo_f(g1)), s3 = at2_sig(bf_hi_f(g1));
      const __nv_bfloat162 r0_ = __floats2bfloat162_rn(t0 * s0, t1 * s1), r1_ = __floats2bfloat162_rn(t2 * s2, t3 * s3);
      uint2 w; w.x = *reinterpret_cast<const u32*>(&r0_); w.y = *reinterpret_cast<const u32*>(&r1_);
      *reinterpret_cast<uint2*>(obase + (size_t)tk * 1024 + g * 64) = w;
    }
}
DEVI void at2_helper(const Params& p, u32 sbase, int cta, int G) {
  const int ht = (int)threadIdx.x - 32;   // 0..95
  const int U = p.B * 2 * p.nqb;
  const int nu = cta < U ? (U - 1 - cta) / G + 1 : 0;
  const u32 tfull = sbase + AT2_HB, tempty = tfull + 8, gb = sbase + AT2_GB;
  for (int k = 0; k < nu - 1 + AT2_HE_LAST; ++k) {
    const int u = cta + k * G;
    const int b = u / (2 * p.nqb), r = u - b * (2 * p.nqb);
    const int h = r / p.nqb, qb = qb_of(r - h * p.nqb, p.nqb);
    const int tok0 = qb * ATT_QB;
    const __nv_bfloat16* gsrc = p.qkv + (size_t)(b * p.L) * 2304 + 1280 + h * 512;
    for (int q = ht; q < ATT_QB * 64; q += 96) {
      const int tk = q >> 6;
      const bool v = tok0 + tk < p.L;
      const __nv_bfloat16* src = gsrc + (size_t)(v ? tok0 + tk : 0) * 2304 + (q & 63) * 8;
      asm volatile("cp.async.cg.shared.global [%%0], [%%1], 16, %%2;" :: "r"(gb + q * 16), "l"(src), "r"(v ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (AT2_HE_LAST && k == nu - 1) {   // the CTA's last unit: gates only, the consumers finish it
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
      if ((threadIdx.x & 31) == 0) mbar_arrive(tfull + 16);
      break;
    }
    mbar_wait(tfull, k & 1);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    asm volatile("bar.sync 15, 96;" ::: "memory");   // every helper's gate copies have landed (rows cross threads)
    at2_rows(p, sbase, b, h, tok0, ht, 96);
    asm volatile("bar.sync 15, 96;" ::: "memory");   // every helper is done with t and the gates of this unit
    __syncwarp();
    if ((threadIdx.x & 31) == 0) mbar_arrive(tempty);
  }
}
''' % (base, _AT2_TB_STRIDE, AT2_HE_FTZ, AT2_HE_LAST)
    s = _at2_rep(s, '''extern "C" __global__ void __launch_bounds__(128 * (1 + ATT_CW), 1) attn_fwd(Params p) {''',
                 defs + '''extern "C" __global__ void __launch_bounds__(128 * (1 + ATT_CW), 1) attn_fwd(Params p) {''')
    s = _at2_rep(s, '''      mbar_init(bars + 16 * s + 8, ATT_CW);
    }
''', '''      mbar_init(bars + 16 * s + 8, ATT_CW);
    }
    mbar_init(sbase + AT2_HB, ATT_CW);
    mbar_init(sbase + AT2_HB + 8, 3);
    mbar_init(sbase + AT2_HB + 16, 3);
''')
    if AT2_HE_REG != 24:
        s = _at2_rep(s, 'asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");', 'asm volatile("setmaxnreg.dec.sync.aligned.u32 %d;" ::: "memory");' % AT2_HE_REG)
    s = _at2_rep(s, '''    if (tid != 0) return;
    int it = 0;''', '''    if (tid != 0) {
      if (tid >= 32 && p.unit == 1) at2_helper(p, sbase, cta, G);
      return;
    }
    int it = 0;''')
    s = _at2_rep(s, '''// head within the KV group
  int it = 0;
''', '''// head within the KV group
  int it = 0;
  int he_ku = 0;
  const int he_nu = p.unit == 1 ? (cta < p.B * 2 * p.nqb ? (p.B * 2 * p.nqb - 1 - cta) / G + 1 : 0) : 0;
''')
    s = _at2_rep(s, '''        const float na = copysignf(rsqrtf(sa * (1.f / 64.f) + 1e-5f * ra * ra), ra), nb = copysignf(rsqrtf(sb * (1.f / 64.f) + 1e-5f * rb * rb), rb);
        const __nv_bfloat16* gra = p.qkv + ta * 2304 + 1280 + hg * 64;''', '''        const float na = copysignf(rsqrtf(sa * (1.f / 64.f) + 1e-5f * ra * ra), ra), nb = copysignf(rsqrtf(sb * (1.f / 64.f) + 1e-5f * rb * rb), rb);
        if (he_ku + 1 < he_nu || (AT2_HE_LAST && he_ku + 1 == he_nu)) {
          mbar_wait(sbase + AT2_HB + 8, (he_ku & 1) ^ 1);   // the helpers are done with the previous hand-off
          const u32 tw = sbase + AT2_TB + (u32)(c * 128 + lt) * 8;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(tw + j * (AT2_TS * 8)), "f"(o[j][0] * na), "f"(o[j][1] * na) : "memory");
            asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(tw + (8 + j) * (AT2_TS * 8)), "f"(o[j][2] * nb), "f"(o[j][3] * nb) : "memory");
          }
          if (he_ku + 1 < he_nu) {
            named_sync(12 + c, 128);
            if (lt == 0) mbar_arrive(sbase + AT2_HB);
          } else {
            named_sync(11, 128 * ATT_CW);                  // every consumer's t is in shared memory
            mbar_wait(sbase + AT2_HB + 16, 0);            // the helpers staged this unit's gates
            at2_rows(p, sbase, b, sg.h, sg.qb * ATT_QB, c * 128 + lt, 128 * ATT_CW);
          }
        } else {
        const __nv_bfloat16* gra = p.qkv + ta * 2304 + 1280 + hg * 64;''')
    s = _at2_rep(s, '''        }
      }
#ifdef ATT_ALLSLOT
      }
#endif
      ATR(5);
''', '''        }
        }
      }
#ifdef ATT_ALLSLOT
      }
#endif
      ATR(5);
      ++he_ku;
''')
    return s


if True:
    ATT_EXPQ_CACHE_CUDA_SRC = _at2_he(ATT_EXPQ_CACHE_CUDA_SRC)
    _at2_he_init = PrefillAttention.__init__

    def _at2_he_pa_init(self, *a, **k):
        _at2_he_init(self, *a, **k)
        m = getattr(self, 'mod_sk', None)
        if m is not None:
            _l = m.launch

            def _launch(name, grid, block, smem, params, pdl=False, _l=_l):
                return _l(name, grid, block, smem + AT2_HE_BYTES if name == 'attn_fwd' else smem, params, pdl)
            m.launch = _launch
    PrefillAttention.__init__ = _at2_he_pa_init
def _bw_ef(body, ef=0, efs=0):
    old = 'DEVI void red_add_f32('
    assert body.count(old) == 1
    body = body.replace(old, '''#ifndef BW_EF
#define BW_EF %d
#endif''' % ef + '''
DEVI void bulk_g2s_h(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void bulk_g2s_p(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol, bool ef) {
  if (ef) bulk_g2s_h(dst, src, bytes, bar, pol); else bulk_g2s(dst, src, bytes, bar);
}
''' + old)
    reps = [('bulk_g2s(dst, p.s + o, 32768, full);', 'bulk_g2s_p(dst, p.s + o, 32768, full, pol_ef, BW_EF & 1);'),
            ('bulk_g2s(dst + 32768, p.a + o, 16384, full);', 'bulk_g2s_p(dst + 32768, p.a + o, 16384, full, pol_ef, BW_EF & 2);'),
            ('bulk_g2s(dst + 49152, p.f + o, 16384, full);', 'bulk_g2s_p(dst + 49152, p.f + o, 16384, full, pol_ef, BW_EF & 4);'),
            ('bulk_g2s(dst + SBYTES - 16384, p.f + o, 16384, full);', 'bulk_g2s_p(dst + SBYTES - 16384, p.f + o, 16384, full, pol_ef, BW_EF & 4);')]
    n = 0
    for a, b in reps:
        n += body.count(a)
        body = body.replace(a, b)
    assert n == 3, n
    old = '''    if (lt != 0) return;
    // ---------------------------------------------------------------- producer: the queue, TMA, bulk copies
'''
    assert body.count(old) == 1
    body = body.replace(old, old + '''    u64 pol_ef;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
''')
    a1 = 'DEVI void st_f4(float* p, float a, float b, float c, float d) {'
    a2 = 'DEVI void st_u2(void* p, u32 a, u32 b) {'
    assert body.count(a1) == 1 and body.count(a2) == 1
    body = body.replace(a1, '''#ifndef BW_EFS
#define BW_EFS %d
#endif''' % efs + '''
DEVI u64 pol_evict_first() { u64 r; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(r)); return r; }
DEVI void st_f4h(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d), "l"(pol_evict_first()) : "memory");
}
DEVI void st_u2h(void* p, u32 a, u32 b) {
  asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1, %2}, %3;" :: "l"(p), "r"(a), "r"(b), "l"(pol_evict_first()) : "memory");
}
''' + a1 + '''
  if (BW_EFS & 1) { st_f4h(p, a, b, c, d); return; }''')
    body = body.replace(a2, a2 + ''' if (BW_EFS & 2) { st_u2h(p, a, b); return; }''')
    return body


_UB_BODY = _bw_ef(_UB_BODY, 7, 3)
_D6_BODY = _bw_ef(_D6_BODY, 5, 0)

def _bw_tse(body):
    def rep(old, new, cnt=1):
        nonlocal body
        assert body.count(old) == cnt, (old[:70], body.count(old))
        body = body.replace(old, new)
    rep('''  unsigned long long* trace;   // UB_TRACE: [grid][UB_TRN][4]
};''', '''  unsigned long long* trace;   // UB_TRACE: [grid][UB_TRN][4]
  TMap tf;                  // bw: f, box 64 columns x 128 rows (128B swizzle), for the TMA-store epilogue
};''')
    rep('DEVI void red_add_f32(', '''DEVI void mbar_arrive_cnt(u32 bar, u32 n) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(n) : "memory"); }
DEVI void red_add_f32(''')
    rep('''    for (int s = 0; s < 4; ++s) mbar_init(rbar + 8 * s, NWG * 4);
''', '''    for (int s = 0; s < 4; ++s) mbar_init(rbar + 8 * s, NWG * 4);
    for (int s = 0; s < 4; ++s) mbar_init(bars + 1024 + 8 * s, NWG * 4);   // tile staged (bw TSE)
''')
    rep('''  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;
  if (tid == 0) {''', '''  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;
  const u32 xbar = bars + 1024;
  volatile int* xslot = reinterpret_cast<volatile int*>(gbase + NS * STAGE + 1024 + 64);
  if (tid == 0) {''')
    rep('''    if (lt != 0) return;
    // ---------------------------------------------------------------- producer: the queue, TMA, bulk copies
''', '''    if (lt == 64) {
      // -------------------------------------------------------------- storer: staged tiles -> f (TMA), then the publisher
      asm volatile("prefetch.tensormap [%0];" :: "l"(&p.tf) : "memory");
      int xs = 0, xph = 0, ts2 = 0, tph2 = 0;
      for (;;) {
        mbar_wait(xbar + 8 * xs, xph);
        const int t0 = xslot[2 * xs], t1 = xslot[2 * xs + 1];
        if (++xs == 4) { xs = 0; xph ^= 1; }
        if (t0 < 0) break;
        const int ta = t0 & 0xffff, tb = t0 >> 16, sA = t1 & 0xff, sB = t1 >> 8;
#pragma unroll
        for (int w = 0; w < NWG; ++w) {   // one bulk group per warpgroup's stage
#pragma unroll
          for (int pp = 0; pp < BN / 64; ++pp)
            tma_store_2d(&p.tf, sbase + (w ? sB : sA) * STAGE + pp * (RM * 64 * 128), tb * BN + pp * 64, ta * BM + w * RM * 64);
          bulk_commit();
        }
        asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
        mbar_arrive_cnt(bars + 8 * NS + 8 * sA, NWG * 4);   // stage A is free again
        bulk_wait_read0();
        mbar_arrive_cnt(bars + 8 * NS + 8 * sB, NWG * 4);   // and stage B
        bulk_wait0();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        mbar_wait(tbar + 8 * UB_NT + 8 * ts2, tph2 ^ 1);
        tbuf[ts2] = ta;
        mbar_arrive_if(tbar + 8 * ts2, true);
        if (++ts2 == UB_NT) { ts2 = 0; tph2 ^= 1; }
      }
      bulk_wait0();
      mbar_wait(tbar + 8 * UB_NT + 8 * ts2, tph2 ^ 1);   // stop the publisher
      tbuf[ts2] = -1;
      mbar_arrive_if(tbar + 8 * ts2, true);
      return;
    }
    if (lt != 0) return;
    // ---------------------------------------------------------------- producer: the queue, TMA, bulk copies
''')
    rep('''      if (tid == 0) {   // stop the publisher
        mbar_wait(tbar + 8 * UB_NT + 8 * ts, tph ^ 1);
        tbuf[ts] = -1;
        mbar_arrive_if(tbar + 8 * ts, true);
      }''', '''      if (tid == 0) { xslot[2 * ts] = -1; mbar_arrive_cnt(xbar + 8 * ts, NWG * 4); }   // stop the storer''')
    rep('''        if (kb > 0) {
          wg_wait<1>();
          mbar_arrive_if(bars + 8 * NS + 8 * prev, lane == 0);
        }''', '''        if (kb > 0) {
          wg_wait<1>();
          mbar_arrive_if(bars + 8 * NS + 8 * prev, lane == 0 && kb + 1 < p.kb);   // the last two stay for the epilogue
        }''')
    old = '''      wg_wait<0>();
      mbar_arrive_if(bars + 8 * NS + 8 * prev, lane == 0);
'''
    assert body.count(old) == 1, 'final release'
    body = body.replace(old, '''      wg_wait<0>();
''')
    i = body.index('      // f = bf16(e W^T) stored (the boundary applies 1 + wpost)')
    j = body.index('    } else {\n      // ---------------------------------------------------------------- boundary rows')
    body = body[:i] + '''      {   // bw TSE: the tile leaves through the last two k-block stages (WG 0 -> sA, WG 1 -> sB) by TMA stores
        const int sB = prev, sA = (prev + NS - 1) % NS;
        named_sync(1, 256);   // both warpgroups' wgmmas are done reading the two stages
        const u32 pb = sbase + (wg ? sB : sA) * STAGE;
        const int q = lane >> 3;
#pragma unroll
        for (int r = 0; r < RM; ++r) {
          const int rw = r * 64 + 16 * warp + (lane & 7) + 8 * (q & 1);   // row within the warpgroup's 128
#pragma unroll
          for (int j = 0; j < BN / 8; j += 2) {
            const int cb = j + (q >> 1);
            const u32 a = pb + (cb >> 3) * (RM * 64 * 128) + rw * 128 + (((cb & 7) ^ (rw & 7)) << 4);
            stsm4(a, pack_bf16(acc[r][4 * j], acc[r][4 * j + 1]), pack_bf16(acc[r][4 * j + 2], acc[r][4 * j + 3]),
                  pack_bf16(acc[r][4 * j + 4], acc[r][4 * j + 5]), pack_bf16(acc[r][4 * j + 6], acc[r][4 * j + 7]));
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (tid == 0) { xslot[2 * ts] = ta | (tb << 16); xslot[2 * ts + 1] = sA | (sB << 8); }
        mbar_arrive_if(xbar + 8 * ts, lane == 0);
        ts = (ts + 1) & 3;
        if (tid == 0) mbar_arrive_if(qbar + 8 * UB_NQ + 8 * qcur, true);
      }
''' + body[j:]
    return body


_D6_BODY = _bw_tse(_D6_BODY)
_D6_PBYTES = 576
_bw_d6_params0 = D6Plan.params


def _bw_d6_params(self, e, w, s, a, ra, vecs, sout, xout):
    raw = bytearray(_bw_d6_params0(self, e, w, s, a, ra, vecs, sout, xout).raw[:_D6_PBYTES])
    raw[448:576] = _sk2_tmap(self.f, 128)
    return ctypes.create_string_buffer(bytes(raw), _D6_PBYTES)


D6Plan.params = _bw_d6_params

def _bw_gq(body):
    def rep(old, new, cnt=1):
        nonlocal body
        assert body.count(old) == cnt, (old[:70], body.count(old))
        body = body.replace(old, new)
    rep('uint2 (&fq)[8], float* redf', 'float4 (&fq)[8], float* redf')
    if 'if (BK == 1 || BK == 4) fq[k] = fv;' in body:
        rep('''    if (BK == 1 || BK == 4) fq[k] = fv;
    else fq[k] = make_uint2(pack_bf16(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y), pack_bf16(bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w));
    const float h0 = bf_lo(fq[k].x), h1 = bf_hi(fq[k].x), h2 = bf_lo(fq[k].y), h3 = bf_hi(fq[k].y);''', '''    uint2 fp;
    if (BK == 1 || BK == 4) fp = fv;
    else fp = make_uint2(pack_bf16(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y), pack_bf16(bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w));
    const float h0 = bf_lo(fp.x), h1 = bf_hi(fp.x), h2 = bf_lo(fp.y), h3 = bf_hi(fp.y);
    fq[k] = make_float4(h0, h1, h2, h3);''')
    else:
        rep('''    fq[k] = make_uint2(pack_bf16(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y), pack_bf16(bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w));
    const float h0 = bf_lo(fq[k].x), h1 = bf_hi(fq[k].x), h2 = bf_lo(fq[k].y), h3 = bf_hi(fq[k].y);''', '''    const uint2 fp = make_uint2(pack_bf16(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y), pack_bf16(bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w));
    const float h0 = bf_lo(fp.x), h1 = bf_hi(fp.x), h2 = bf_lo(fp.y), h3 = bf_hi(fp.y);
    fq[k] = make_float4(h0, h1, h2, h3);''')
    rep('      uint2 fq[8];', '      float4 fq[8];')
    rep('const u32 f0 = pack_bf16(bf_lo(fq[k].x) * rf, bf_hi(fq[k].x) * rf), f1 = pack_bf16(bf_lo(fq[k].y) * rf, bf_hi(fq[k].y) * rf);',
        'const u32 f0 = pack_bf16(fq[k].x * rf, fq[k].y * rf), f1 = pack_bf16(fq[k].z * rf, fq[k].w * rf);')
    return body


_D6_BODY = _bw_gq(_D6_BODY)

def _bw_tse_ub(body):
    def rep(old, new, cnt=1):
        nonlocal body
        assert body.count(old) == cnt, (old[:70], body.count(old))
        body = body.replace(old, new)
    rep('''  unsigned long long* trace;   // UB_TRACE: [grid][UB_TRN][4]
};''', '''  unsigned long long* trace;   // UB_TRACE: [grid][UB_TRN][4]
  TMap tf;                  // bw: f, box 64 columns x 128 rows (128B swizzle), for the TMA-store epilogue
};''')
    rep('DEVI void red_add_f32(', '''DEVI void mbar_arrive_cnt(u32 bar, u32 n) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(n) : "memory"); }
DEVI void red_add_f32(''')
    rep('''    for (int s = 0; s < 4; ++s) mbar_init(rbar + 8 * s, NWG * 4);
''', '''    for (int s = 0; s < 4; ++s) mbar_init(rbar + 8 * s, NWG * 4);
    for (int s = 0; s < 4; ++s) mbar_init(bars + 1024 + 8 * s, NWG * 4);   // tile staged (bw TSE)
    mbar_init(bars + 1024 + 32, 1);                                          // wsm read by the storer
''')
    rep('''  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;
  if (tid == 0) {''', '''  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;
  const u32 xbar = bars + 1024, wfree = bars + 1024 + 32, wsma = sbase + NS * STAGE + 2048;
  volatile int* xslot = reinterpret_cast<volatile int*>(gbase + NS * STAGE + 1024 + 64);
  if (tid == 0) {''')
    rep('''    if (lt != 0) return;
    // ---------------------------------------------------------------- producer: the queue, TMA, bulk copies
''', '''    if (lt == 64) {
      // -------------------------------------------------------------- storer: staged tiles -> f (TMA), then the publisher
      asm volatile("prefetch.tensormap [%0];" :: "l"(&p.tf) : "memory");
      int xs = 0, xph = 0, ts2 = 0, tph2 = 0;
      for (;;) {
        mbar_wait(xbar + 8 * xs, xph);
        const int t0 = xslot[2 * xs], sB = xslot[2 * xs + 1];
        if (++xs == 4) { xs = 0; xph ^= 1; }
        if (t0 < 0) break;
        const int ta = t0 & 0xffff, tb = t0 >> 16;
        const u32 pb = sbase + sB * STAGE;
#pragma unroll
        for (int pp = 0; pp < 3; ++pp) tma_store_2d(&p.tf, pb + pp * 16384, tb * BN + pp * 64, ta * BM);
        tma_store_2d(&p.tf, pb + 49152, tb * BN, ta * BM + 128);
        bulk_commit();
        tma_store_2d(&p.tf, wsma, tb * BN + 64, ta * BM + 128);
        tma_store_2d(&p.tf, wsma + 16384, tb * BN + 128, ta * BM + 128);
        bulk_commit();
        asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
        mbar_arrive_cnt(bars + 8 * NS + 8 * sB, NWG * 4);   // the stage is free again
        bulk_wait_read0();
        mbar_arrive_cnt(wfree, 1);                          // and the (1 + wnext) table may be reloaded
        bulk_wait0();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        mbar_wait(tbar + 8 * UB_NT + 8 * ts2, tph2 ^ 1);
        tbuf[ts2] = ta;
        mbar_arrive_if(tbar + 8 * ts2, true);
        if (++ts2 == UB_NT) { ts2 = 0; tph2 ^= 1; }
      }
      bulk_wait0();
      mbar_wait(tbar + 8 * UB_NT + 8 * ts2, tph2 ^ 1);   // stop the publisher
      tbuf[ts2] = -1;
      mbar_arrive_if(tbar + 8 * ts2, true);
      return;
    }
    if (lt != 0) return;
    // ---------------------------------------------------------------- producer: the queue, TMA, bulk copies
''')
    rep('''  int st = 0, ph = 0, qs = 0, qph = 0, ts = 0, tph = 0, rcnt = 0;
''', '''  int st = 0, ph = 0, qs = 0, qph = 0, ts = 0, tph = 0, rcnt = 0;
  int wst = 0;   // bw: bits 0-14 wsm stagings, 15-29 wfree waits done, bit 30: wsm must be reloaded
''')
    rep('''      if (tid == 0) {   // stop the publisher
        mbar_wait(tbar + 8 * UB_NT + 8 * ts, tph ^ 1);
        tbuf[ts] = -1;
        mbar_arrive_if(tbar + 8 * ts, true);
      }''', '''      if (tid == 0) { xslot[2 * ts] = -1; mbar_arrive_cnt(xbar + 8 * ts, NWG * 4); }   // stop the storer''')
    old = '''      wg_wait<0>();
      mbar_arrive_if(bars + 8 * NS + 8 * prev, lane == 0);
'''
    assert body.count(old) == 1
    body = body.replace(old, '''      wg_wait<0>();
''')
    i = body.index('      // f = bf16(e W^T) stored (the boundary applies 1 + wpost)')
    j = body.index('    } else {\n      // ---------------------------------------------------------------- boundary rows')
    body = body[:i] + '''      {   // bw TSE: WG 0 -> stage sB panels 0-2, WG 1 -> sB panel 3 and the wsm table (2 panels)
        const int sB = prev;
        if ((wst & 0x7fff) != ((wst >> 15) & 0x7fff)) {   // the previous tile's wsm panels must have been read
          mbar_wait(wfree, (wst >> 15) & 1);
          wst += 1 << 15;
        }
        named_sync(1, 256);   // both warpgroups' wgmmas are done reading the stage
        const u32 pb = sbase + sB * STAGE;
        const int q = lane >> 3;
#pragma unroll
        for (int r = 0; r < RM; ++r) {
          const int rw = r * 64 + 16 * warp + (lane & 7) + 8 * (q & 1);   // row within the warpgroup's 128
#pragma unroll
          for (int j = 0; j < BN / 8; j += 2) {
            const int cb = j + (q >> 1), pp = cb >> 3;
            const u32 base = wg == 0 ? pb + pp * 16384 : (pp == 0 ? pb + 49152 : wsma + (pp - 1) * 16384);
            const u32 a = base + rw * 128 + (((cb & 7) ^ (rw & 7)) << 4);
            stsm4(a, pack_bf16(acc[r][4 * j], acc[r][4 * j + 1]), pack_bf16(acc[r][4 * j + 2], acc[r][4 * j + 3]),
                  pack_bf16(acc[r][4 * j + 4], acc[r][4 * j + 5]), pack_bf16(acc[r][4 * j + 6], acc[r][4 * j + 7]));
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (tid == 0) { xslot[2 * ts] = ta | (tb << 16); xslot[2 * ts + 1] = sB; }
        mbar_arrive_if(xbar + 8 * ts, lane == 0);
        ts = (ts + 1) & 3;
        wst = (wst + 1) | (1 << 30);
        if (tid == 0) mbar_arrive_if(qbar + 8 * UB_NQ + 8 * qcur, true);
      }
''' + body[j:]
    rep('''next row's S1 runs between S3 and S4.
      const int row0 = item & 0xffff, nr = min((item >> 16) & 63, p.M - row0);
''', '''next row's S1 runs between S3 and S4.
      const int row0 = item & 0xffff, nr = min((item >> 16) & 63, p.M - row0);
      if (wst & (1 << 30)) {   // bw TSE: a tile epilogue used the (1 + wnext) table: reload it once the storer read it
        if ((wst & 0x7fff) != ((wst >> 15) & 0x7fff)) {
          mbar_wait(wfree, (wst >> 15) & 1);
          wst += 1 << 15;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k)
          *reinterpret_cast<float4*>(gbase + NS * STAGE + 2048 + (1024 * k + 4 * tid) * 4) = __ldg(reinterpret_cast<const float4*>(p.wn1 + 1024 * k + 4 * tid));
        named_sync(1, 256);
        wst &= ~(1 << 30);
      }
''')
    return body


_UB_BODY = _bw_tse_ub(_UB_BODY)
_UB_PBYTES = 576
_bw_ub_params0 = UbPlan.params


def _bw_ub_params(self, e, w, s, a, ra, vecs, sout, xout):
    raw = bytearray(_bw_ub_params0(self, e, w, s, a, ra, vecs, sout, xout).raw[:_UB_PBYTES])
    raw[448:576] = _sk2_tmap(self.f, 128)
    return ctypes.create_string_buffer(bytes(raw), _UB_PBYTES)


UbPlan.params = _bw_ub_params
import os as _t2p_os
T2P_PDL = int(_t2p_os.environ.get('T2P_PDL', '1'))
_T2P_OLD = ('''  if (b == 0) {
    if (t < 32) c.reset[t] = 0;
    for (int i = t; i < c.zsn; i += 288) c.zs[i] = 0;
    for (int i = t; i < c.zbarn; i += 288) c.zbar[i] = 0;
    for (int i = t; i < c.pgsn; i += 288) c.pgs[i] = -1;
    if (t == 0 && c.pgc) *c.pgc = 0;
  }
''', '''  __syncthreads();
  if (wr == 8) {
''')
assert ROUTE_SRC.count(_T2P_OLD[0]) == 1 and ROUTE_SRC.count(_T2P_OLD[1]) == 1
ROUTE_SRC = ROUTE_SRC.replace(_T2P_OLD[0], '').replace(_T2P_OLD[1], '''  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");   // (PDL launch below 8192 tokens; a no-op otherwise)
''' + _T2P_OLD[0] + '''  if (wr == 8) {
''')
_t2p_prev_combp = _t2_combp


def _t2_combp(ps, y, rrow, lid, tw, out, counts, zs, zb, pgs, pgsn, pgc, M):
    G = min(M, T2P_CPS * ps['nsm'])
    mt = (M + G - 1) // G
    prm = _T2CP(y.data_ptr(), rrow.data_ptr(), lid.data_ptr(), tw.data_ptr(), ps['g_post_expert_norm'].data_ptr(), out.data_ptr(), counts.data_ptr(),
                zs.data_ptr(), zs.numel(), zb.data_ptr() if zb is not None else 0, zb.numel() if zb is not None else 0,
                pgs.data_ptr() if pgs is not None else 0, pgsn, pgc.data_ptr() if pgc is not None else 0)
    _STK_BND[0]._m.launch('t2_combp', G, 288, T2P_NR * 8192 + 68 * mt, _T2PP(prm, M, mt), pdl=bool(T2P_PDL and M < 8192))
import os as _af_os

AF_PRB = int(_af_os.environ.get('AF_PRB', '1'))
AF_PRB_SK = int(_af_os.environ.get('AF_PRB_SK', '0'))   # also turn the probe on in mod_sk (sliding, cases 2 / 5)
if AF_PRB:
    _old = '''          if (ATT_PP != 2) turn_end();
          wg_wait<1>();
          pin_h(hs);
          softmax_h(hs, j);
          wg_wait<0>();
          pin(o);
          pin_p();
          mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % ATT_NS) + 8, lt == 0);
#if KVA_PROBE_ON
          kva_probe(j + 1);
#endif
          rescale_o();
          to_p_h(hs);
        }
'''
    _new = '''          if (ATT_PP != 2) turn_end();
#if KVA_PROBE_ON
          kva_probe(j + 1);
#endif
          wg_wait<1>();
          pin_h(hs);
          softmax_h(hs, j);
          wg_wait<0>();
          pin(o);
          pin_p();
          mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % ATT_NS) + 8, lt == 0);
          rescale_o();
          to_p_h(hs);
        }
'''
    assert ATT_VOTE_EC_CUDA_SRC.count(_old) == 1
    ATT_VOTE_EC_CUDA_SRC = ATT_VOTE_EC_CUDA_SRC.replace(_old, _new)
    if AF_PRB_SK:
        _h = '#if defined(ATT_VOTEMAX) && KVA_PROBE\n#define KVA_PROBE_ON 1\n#else\n#define KVA_PROBE_ON 0\n#endif\n'
        assert ATT_EXPQ_CACHE_CUDA_SRC.count(_h) == 1 and ATT_EXPQ_CACHE_CUDA_SRC.count(_old) == 1
        ATT_EXPQ_CACHE_CUDA_SRC = ATT_EXPQ_CACHE_CUDA_SRC.replace(_h, '#define KVA_PROBE_ON 1\n').replace(_old, _new)
import os as _af_os

AF_HMASK = int(_af_os.environ.get('AF_HMASK', '1'))
if AF_HMASK:
    _old = '''        if (masked) {
#pragma unroll
          for (int n8 = 0; n8 < 16; ++n8) {
            const int kc = k0 + n8 * 8 + 2 * tq;
            const u32 m0 = ((kc <= pa && kc >= wa_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pa && kc + 1 >= wa_lo) ? 0xFFFF0000u : 0u);
            const u32 m1 = ((kc <= pb && kc >= wb_lo) ? 0x0000FFFFu : 0u) | ((kc + 1 <= pb && kc + 1 >= wb_lo) ? 0xFFFF0000u : 0u);
            hs[n8][0] = (hs[n8][0] & m0) | (0xFC00FC00u & ~m0);
            hs[n8][1] = (hs[n8][1] & m1) | (0xFC00FC00u & ~m1);
          }
        }
#ifdef ATT_NOMAXH'''
    _new = '''        if (masked) {
          // full layers only (p.window == 0, wa_lo = wb_lo = 0 <= every key): visible iff kc <= pa; the small signed
          // offsets are exact in f16, so the packed compare gives the integer path's 0xffff / 0 halfword masks
          const float da = float(pa - k0 - 2 * tq), db = float(pb - k0 - 2 * tq);
          const u32 dha = f2_to_h2(da, da - 1.f), dhb = f2_to_h2(db, db - 1.f);
#pragma unroll
          for (int n8 = 0; n8 < 16; ++n8) {
            const u32 offset = f2_to_h2(float(8 * n8), float(8 * n8));
            u32 m0, m1;
            asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(m0) : "r"(dha), "r"(offset));
            asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(m1) : "r"(dhb), "r"(offset));
            hs[n8][0] = (hs[n8][0] & m0) | (0xFC00FC00u & ~m0);
            hs[n8][1] = (hs[n8][1] & m1) | (0xFC00FC00u & ~m1);
          }
        }
#ifdef ATT_NOMAXH'''
    assert ATT_VOTE_EC_CUDA_SRC.count(_old) == 1, ATT_VOTE_EC_CUDA_SRC.count(_old)
    ATT_VOTE_EC_CUDA_SRC = ATT_VOTE_EC_CUDA_SRC.replace(_old, _new)
import os as _af_os

AF_PRB_EMPTY = int(_af_os.environ.get('AF_PRB_EMPTY', '0'))
AF_PRB_SLA = int(_af_os.environ.get('AF_PRB_SLA', '0'))   # orchestrator s13b: sla probe off (case 0 guard)

_AF_PRB_HELP = '''DEVI u32 af_mbar_test(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
DEVI void af_mbar_wait_unless(u32 bar, u32 parity, u32 ready) {
  asm volatile("{ .reg .pred P1; setp.ne.b32 P1, %2, 0; @P1 bra DONE_%=; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; bra WAIT_%=; DONE_%=: }"
               :: "r"(bar), "r"(parity), "r"(ready) : "memory");
}
'''


def _af_rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (src.count(old), old[:120])
    return src.replace(old, new)


if AF_PRB_EMPTY:
    _s = ATT_EMPTY_EXPQ_CACHE_CUDA_SRC
    _s = _af_rep(_s, '// arrive by one thread of the warpgroup, without a branch\n', _AF_PRB_HELP + '// arrive by one thread of the warpgroup, without a branch\n')
    _s = _af_rep(_s, '''      auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {
        const u32 itj = (u32)(it0 + jt), st = itj % ATT_NS;
        mbar_wait(bars + 16 * st, (itj / ATT_NS) & 1);
''', '''      u32 af_rdy = 0u;
      auto af_probe = [&](int jt) {
        const u32 itj = (u32)(it0 + jt);
        af_rdy = jt < n ? af_mbar_test(bars + 16 * (itj % ATT_NS), (itj / ATT_NS) & 1) : 0u;
      };
      auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {
        const u32 itj = (u32)(it0 + jt), st = itj % ATT_NS;
        af_mbar_wait_unless(bars + 16 * st, (itj / ATT_NS) & 1, af_rdy);
        af_rdy = 0u;
''')
    _s = _af_rep(_s, '''          if (ATT_PP != 2) turn_end();
          wg_wait<1>();
          pin_h(hs);
          softmax_h(hs, j);
''', '''          if (ATT_PP != 2) turn_end();
          af_probe(j + 1);
          wg_wait<1>();
          pin_h(hs);
          softmax_h(hs, j);
''')
    ATT_EMPTY_EXPQ_CACHE_CUDA_SRC = _s

if AF_PRB_SLA:
    _s = SLA_SRC
    _s = _af_rep(_s, 'DEVI void mbar_arrive_if(u32 bar, int pred) {\n', _AF_PRB_HELP + 'DEVI void mbar_arrive_if(u32 bar, int pred) {\n')
    _s = _af_rep(_s, '''  auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {
    const u32 st = (u32)jt % SLA_NS;
    mbar_wait(bars + 16 * st, ((u32)jt / SLA_NS) & 1);
''', '''  u32 af_rdy = 0u;
  auto af_probe = [&](int jt) { af_rdy = jt < n ? af_mbar_test(bars + 16 * ((u32)jt % SLA_NS), ((u32)jt / SLA_NS) & 1) : 0u; };
  auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {
    const u32 st = (u32)jt % SLA_NS;
    af_mbar_wait_unless(bars + 16 * st, ((u32)jt / SLA_NS) & 1, af_rdy);
    af_rdy = 0u;
''')
    _s = _af_rep(_s, '''      issue_pv(j - 1);
      turn_e();
      wg_wait<1>();
      pin_h(hs);
      softmax_h(hs, j);
#if SLA_PREP == 1''', '''      issue_pv(j - 1);
      turn_e();
      af_probe(j + 1);
      wg_wait<1>();
      pin_h(hs);
      softmax_h(hs, j);
#if SLA_PREP == 1''')
    SLA_SRC = _s
import os as _af_os

AF_COMB = int(_af_os.environ.get('AF_COMB', '1'))

_AF_COMB_OLD = '''    for (int k = c0; k <= c1; ++k) {
      const int kind = Wf < 0 ? ((k == c0 && X0f) ? 1 : 0) : ((int)((long long)Wf * k / G) >= X0f ? 0 : 1);
      const float* sk = p.pslot + ((((size_t)b * G + k) * 2 + kind) * ATT_CW + c) * (128 * 34);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);
        o[j][0] += v.x; o[j][1] += v.y; o[j][2] += v.z; o[j][3] += v.w;
      }
      const float2 l2 = __ldcg(reinterpret_cast<const float2*>(sk + 8 * 128 * 4) + lt);
      la += l2.x; lb += l2.y;
    }
'''
_AF_COMB_NEW = '''    {
      auto af_slot = [&](int k) -> const float* {
        const int kind = Wf < 0 ? ((k == c0 && X0f) ? 1 : 0) : ((int)((long long)Wf * k / G) >= X0f ? 0 : 1);
        return p.pslot + ((((size_t)b * G + k) * 2 + kind) * ATT_CW + c) * (128 * 34);
      };
      float4 v[4][8];
      float2 lv[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (c0 + q <= c1) {
          const float* sk = af_slot(c0 + q);
#pragma unroll
          for (int j = 0; j < 8; ++j) v[q][j] = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);
          lv[q] = __ldcg(reinterpret_cast<const float2*>(sk + 8 * 128 * 4) + lt);
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (c0 + q <= c1) {
#pragma unroll
          for (int j = 0; j < 8; ++j) { o[j][0] += v[q][j].x; o[j][1] += v[q][j].y; o[j][2] += v[q][j].z; o[j][3] += v[q][j].w; }
          la += lv[q].x; lb += lv[q].y;
        }
      }
    }
    for (int k = c0 + 4; k <= c1; ++k) {
      const int kind = Wf < 0 ? ((k == c0 && X0f) ? 1 : 0) : ((int)((long long)Wf * k / G) >= X0f ? 0 : 1);
      const float* sk = p.pslot + ((((size_t)b * G + k) * 2 + kind) * ATT_CW + c) * (128 * 34);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);
        o[j][0] += v.x; o[j][1] += v.y; o[j][2] += v.z; o[j][3] += v.w;
      }
      const float2 l2 = __ldcg(reinterpret_cast<const float2*>(sk + 8 * 128 * 4) + lt);
      la += l2.x; lb += l2.y;
    }
'''
AF_COMB_MAXG = int(_af_os.environ.get('AF_COMB_MAXG', '0'))   # attn_comb grids up to this use attn_comb4 (0: 1.5 x #SMs)
_AF_CB_HEAD = 'extern "C" __global__ void __launch_bounds__(128) attn_comb(Params p) {\n'


def _af_comb4(s):
    i = s.index(_AF_CB_HEAD)
    e = s.index('\n}\n#else', i)
    body = s[i:e] + '\n}\n'
    assert body.count(_AF_COMB_OLD) == 1
    k4 = body.replace(_AF_COMB_OLD, _AF_COMB_NEW).replace(' attn_comb(Params p)', ' attn_comb4(Params p)')
    assert k4.count('#if 1\n') == 1
    k4 = k4.replace('#if 1\n', '', 1)   # its #else / #endif stay with attn_comb
    return s[:i] + '// af: attn_comb with the slot loads of up to four parts in flight (small grids: more registers per block)\n' + k4 + s[i:]


if AF_COMB:
    ATT_VOTE_EC_CUDA_SRC = _af_comb4(ATT_VOTE_EC_CUDA_SRC)
    ATT_EMPTY_EXPQ_CACHE_CUDA_SRC = _af_comb4(ATT_EMPTY_EXPQ_CACHE_CUDA_SRC)
    _af_ac_init0 = _AttCuda.__init__
    _af_ac_launch0 = _AttCuda.launch

    def _af_ac_init(self, src, defines=()):
        _af_ac_init0(self, src, defines)
        self.af_comb4 = 'attn_comb4(Params p)' in src

    def _af_ac_launch(self, name, grid, block, smem, params, pdl=False):
        global AF_COMB_MAXG
        if name == 'attn_comb' and AF_COMB_MAXG <= 0:
            AF_COMB_MAXG = 3 * torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // 2
        if name == 'attn_comb' and getattr(self, 'af_comb4', False) and grid <= AF_COMB_MAXG:
            name = 'attn_comb4'
        return _af_ac_launch0(self, name, grid, block, smem, params, pdl)

    _AttCuda.__init__ = _af_ac_init
    _AttCuda.launch = _af_ac_launch

import os as _kq_os
KQ = int(_kq_os.environ.get('KQ', '1'))
KQ_W = int(_kq_os.environ.get('KQ_W', '16'))   # packer warps per CTA
KQ_F = {753: 24, 3012: 24}   # full-layer T -> SMs its QKV grid (QKV_SMT) leaves = kvq's grid
KQ_FLAG = int(_kq_os.environ.get('KQ_FLAG', '1'))
KQ_FLAGB = int(_kq_os.environ.get('KQ_FLAGB', '1'))   # the flag also after the base side kv_pack (other T, sliding)
KQ_SRC = 'typedef unsigned int u32;\ntypedef unsigned char u8;\ntypedef unsigned long long u64;\n#define DEVI __device__ __forceinline__\n#ifndef ATT_CW\n#define ATT_CW 2\n#endif\n#ifndef ATT_SK_BETA\n#define ATT_SK_BETA 12\n#endif\n#ifndef KQ_NS\n#define KQ_NS 1\n#endif\n#define KQ_QB (8 * ATT_CW)\n#define KQ_WSMEM ((KQ_NS * 8192 + 1024 + 128 + 512 + 8 * (KQ_NS + 2) + 127) / 128 * 128)   // one warp\'s region\n#define KQ_CAP (1u << 26)   // every wait is bounded: ~2^26 polls (seconds) can only expire on a broken run -> trap\n\nstruct KqP {\n  const u8* k_cache;\n  const u8* v_cache;\n  const int* page_table;\n  const int* seq_lens;\n  u8* kp;\n  u8* vp;\n  int* ctab;\n  int* sktab;\n  int* ctr;          // [0] group counter, [1] finished warps (the last one resets both)\n  int B, L, window, page, max_pages, nta, nqb, agrid, part;\n  int* flag;         // attn_fwd\'s flag block (or null): [0] done, [1] its readers, [2] CTAs started, [3] all resident\n};\nstruct KqG {         // one group (request b, tile): everything its jobs need\n  int b, tile, k0, lo, total, L0, mixed, e0;\n};\n\nDEVI u32 su32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\nDEVI void cpa16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory"); }\nDEVI void cpa4(u32 dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory"); }\nDEVI void cpa_arrive(u32 mb) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(mb) : "memory"); }\nDEVI void mb_init(u32 mb, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mb), "r"(n) : "memory"); }\nDEVI u32 mb_try(u32 mb, u32 par) {\n  u32 ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n               : "=r"(ok) : "r"(mb), "r"(par) : "memory");\n  return ok;\n}\nDEVI void mb_wait(u32 mb, u32 par) {\n  for (u32 i = 0; !mb_try(mb, par); ++i)\n    if (i > KQ_CAP) __trap();\n}\nDEVI void sts0(u32 a) { asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(a), "r"(0u) : "memory"); }\nDEVI u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }\n\nDEVI int base_tile(const KqP& p, int L0) { return p.window ? max(0, L0 - (p.window - 1)) / 128 : 0; }\nDEVI int qb_of(int i, int nqb) { return (i & 1) ? nqb - 1 - (i >> 1) : (i >> 1); }\nDEVI void qb_range(const KqP& p, int L0, int qb, int& lo, int& hi) {\n  const int i0 = qb * KQ_QB, i1 = min(qb * KQ_QB + KQ_QB, p.L);\n  hi = L0 + i1;\n  lo = p.window ? max(0, L0 + i0 - (p.window - 1)) : 0;\n}\n\nDEVI void kq_ctab(const KqP& p, int b, int lane, int* cs) {\n  const int L0 = p.seq_lens[b];\n  int carry = 0;\n  for (int q0 = 0; q0 < p.nqb; q0 += 32) {\n    const int qi = q0 + lane;\n    int n = 0;\n    if (qi < p.nqb) {\n      int lo, hi;\n      qb_range(p, L0, qb_of(qi, p.nqb), lo, hi);\n      n = (hi + 127) / 128 - lo / 128;\n    }\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) {\n      const int v = __shfl_up_sync(0xffffffffu, n, o);\n      if (lane >= o) n += v;\n    }\n    if (qi < p.nqb) { p.ctab[b * (p.nqb + 1) + qi + 1] = carry + n; cs[qi + 1] = carry + n; }\n    carry += __shfl_sync(0xffffffffu, n, 31);\n  }\n  if (lane == 0) { p.ctab[b * (p.nqb + 1)] = 0; cs[0] = 0; }\n  __syncwarp();\n  if (p.sktab && !p.window) {\n    const int G = p.agrid, nq = p.nqb;\n    const int wh = cs[nq];\n    const long long C = 2LL * wh + (long long)ATT_SK_BETA * 2 * nq;\n    int* tb = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb);\n    for (int k = lane; k <= G; k += 32) {\n      int s = 0;\n      if (k >= G) s = 2 * wh;\n      else if (k > 0) {\n        const long long T = (C * k + G - 1) / G;\n        int lo = 0, hi = 2 * nq - 1;\n        while (lo < hi) {\n          const int mid = (lo + hi) >> 1;\n          const int mh = mid >= nq;\n          const int X1 = mh * wh + cs[mid - mh * nq + 1];\n          if ((long long)X1 - 1 + (long long)ATT_SK_BETA * mid >= T) hi = mid; else lo = mid + 1;\n        }\n        const int lh = lo >= nq;\n        const int X0 = lh * wh + cs[lo - lh * nq];\n        s = (int)min((long long)(2 * wh), max((long long)X0, T - (long long)ATT_SK_BETA * lo));\n      }\n      tb[k] = s;\n    }\n    for (int u = lane; u < 2 * nq; u += 32) {\n      const int hh = u >= nq, qq = u - hh * nq;\n      const int X0 = hh * wh + cs[qq], X1 = hh * wh + cs[qq + 1];\n      const int c0 = (int)(((long long)X0 + (long long)ATT_SK_BETA * u) * G / C),\n                c1 = (int)(((long long)X1 - 1 + (long long)ATT_SK_BETA * u) * G / C);\n      const int fl = (X0 > 0 && (int)(((long long)X0 - 1 + (long long)ATT_SK_BETA * (u - 1)) * G / C) == c0) ? 1 : 0;\n      tb[G + 1 + 3 * u] = c0;\n      tb[G + 1 + 3 * u + 1] = c1;\n      tb[G + 1 + 3 * u + 2] = fl;\n    }\n  }\n  __syncwarp();\n}\n\nDEVI void kq_counts(const KqP& p, int b, int& na, int& tl) {\n  const int L0 = p.seq_lens[b], total = L0 + p.L, bt = base_tile(p, L0);\n  tl = -1;\n  if (p.part == 1) {\n    na = max(0, L0 / 128 - bt);\n  } else {\n    na = max(0, (L0 + 127) / 128 - bt);\n    const int t = (total - 1) / 128 - bt;\n    if ((bt + t) * 128 >= L0 && total % 128 != 0 && t >= na) tl = t;\n  }\n}\n\nDEVI void kq_decode(const KqP& p, int g, int lane, const int4* rt, KqG* gi) {\n  const int idx = g - p.B;\n  int4 r = make_int4(0, 0, -1, 0);\n  if (lane < p.B) r = rt[lane];\n  const u32 m = __ballot_sync(0xffffffffu, lane < p.B && r.y + (r.z >= 0) > 0 && idx >= r.x);\n  if (lane == 0) {\n    const int b = 31 - __clz(m);\n    const int4 rb = rt[b];\n    const int j = idx - rb.x;\n    const int L0 = rb.w;\n    const int tile = rb.z >= 0 ? (j == 0 ? rb.z : j - 1) : j;   // the byte-masked trailing tile first\n    const int k0 = (base_tile(p, L0) + tile) * 128;\n    gi->b = b; gi->tile = tile; gi->k0 = k0; gi->L0 = L0; gi->total = L0 + p.L;\n    gi->lo = p.window ? max(0, L0 - (p.window - 1)) : 0;\n    gi->mixed = p.part == 3 && k0 + 128 > L0;\n    gi->e0 = k0 / p.page;\n  }\n}\n\nDEVI void kq_pt(const KqP& p, const KqG& g, int* pt, u32 mb, int lane) {\n  const int lo = max(g.k0, g.lo), hi = min(g.k0 + 128, g.total);\n  if (lo < hi) {\n    const int e1 = lo / p.page, e2 = (hi - 1) / p.page;\n    const int* src = p.page_table + (size_t)g.b * p.max_pages;\n    for (int e = e1 + lane; e <= e2; e += 32) cpa4(su32(pt + (e - g.e0)), src + e);\n  }\n  cpa_arrive(mb);\n}\n\nDEVI int vrow(int kk) { return kk ^ ((kk >> 4) & 1); }\n\nDEVI void kq_issue(const KqP& p, const KqG& g, const int* pt, int sub, u32 slot, u32 mb, int lane) {\n  const int kind = sub >> 1, h = sub & 1, c = lane & 3;\n  const int vhi = min(g.k0 + 128, g.mixed ? g.L0 : g.total), vlo = max(g.k0, g.lo);\n  const int page = p.page;\n  const u8* base = (kind ? p.v_cache : p.k_cache) + h * 64 + c * 16;\n#pragma unroll 4\n  for (int i = 0; i < 16; ++i) {\n    const int kk = 8 * i + (lane >> 2), pos = g.k0 + kk;\n    const u32 dst = slot + 64 * (kind ? vrow(kk) : kk) + 16 * c;\n    if (pos >= vlo && pos < vhi) {\n      const long long row = page == 1 ? (long long)pt[kk] : (long long)pt[pos / page - g.e0] * page + pos % page;\n      cpa16(dst, base + row * 128);\n    } else {\n      sts0(dst);\n    }\n  }\n  cpa_arrive(mb);\n}\n\nDEVI void kq_consume(const KqP& p, const KqG& g, int sub, u8* slot, int lane) {\n  const int kind = sub >> 1, h = sub & 1;\n  const size_t tix = (size_t)(g.b * 2 + h) * p.nta + g.tile;\n  if (kind == 0) {\n    u8* kd = p.kp + tix * 8192;\n    const int c = lane & 3;\n#pragma unroll 4\n    for (int i = 0; i < 16; ++i) {\n      const int kk = 8 * i + (lane >> 2);\n      const uint4 v = *reinterpret_cast<const uint4*>(slot + kk * 64 + c * 16);\n      if (!(g.mixed && g.k0 + kk >= g.L0 && g.k0 + kk < g.total))\n        *reinterpret_cast<uint4*>(kd + kk * 64 + ((c ^ ((kk >> 1) & 3)) << 4)) = v;\n    }\n    return;\n  }\n  u8* vd = p.vp + tix * 8192;\n  const int w = lane & 15;\n  const bool mixed = g.mixed;\n#pragma unroll 1\n  for (int pp = 0; pp < 4; ++pp) {\n    const int un = 2 * pp + (lane >> 4);\n    const u8* xb = slot + 1024 * un + 4 * w;\n    const int sh = 64 * (un & 1);\n    const u8* x0 = xb + sh;\n    const u8* x1 = xb - sh;\n    u32 x[16];\n#pragma unroll\n    for (int e = 0; e < 16; ++e) x[e] = *reinterpret_cast<const u32*>((e & 1 ? x1 : x0) + 64 * e);\n    u8* vb = vd + 512 * w;\n    const int ux = un ^ (4 * (w & 1));\n    const int kb = g.k0 + 16 * un;\n    const bool skipall = mixed && kb >= g.L0 && kb + 16 <= g.total;\n    const bool partial = mixed && !skipall && kb + 16 > g.L0 && kb < g.total;\n    if (!partial) {\n      if (!skipall) {\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n          const u32 sel = (u32)j | ((u32)(4 + j) << 4);\n          u32 o[4];\n#pragma unroll\n          for (int q = 0; q < 4; ++q) o[q] = prmt(prmt(x[2 * q], x[2 * q + 1], sel), prmt(x[2 * q + 8], x[2 * q + 9], sel), 0x5410);\n          *reinterpret_cast<uint4*>(vb + 128 * j + ((ux ^ j) << 4)) = make_uint4(o[0], o[1], o[2], o[3]);\n        }\n      }\n    } else {\n#pragma unroll 1\n      for (int j = 0; j < 4; ++j) {\n        u8* dst = vb + 128 * j + ((ux ^ j) << 4);\n#pragma unroll\n        for (int e = 0; e < 16; ++e) {\n          const int ke = 2 * (e >> 2) + (e & 1) + 8 * ((e >> 1) & 1);\n          if (!(kb + ke >= g.L0 && kb + ke < g.total)) dst[e] = (u8)(x[ke] >> (8 * j));\n        }\n      }\n    }\n  }\n}\n\nextern "C" __global__ void kvq(KqP p) {\n  extern __shared__ __align__(1024) u8 smb[];\n  u8* sm = smb + (threadIdx.x >> 5) * KQ_WSMEM;\n  u8* slots = sm;                                                  // KQ_NS x 8192\n  int* pts = reinterpret_cast<int*>(sm + KQ_NS * 8192);            // 2 x 128 page-table entries\n  KqG* gis = reinterpret_cast<KqG*>(sm + KQ_NS * 8192 + 1024);     // 4 group records\n  int4* rt = reinterpret_cast<int4*>(sm + KQ_NS * 8192 + 1024 + 4 * sizeof(KqG));   // 32 requests\n  u64* mbs = reinterpret_cast<u64*>(sm + KQ_NS * 8192 + 1024 + 4 * sizeof(KqG) + 512);  // KQ_NS slots + 2 pt\n  const int lane = threadIdx.x & 31;\n  if (p.flag && threadIdx.x == 0 && atomicAdd(p.flag + 2, 1) == (int)gridDim.x - 1)\n    asm volatile("st.release.gpu.b32 [%0], %1;" ::"l"(p.flag + 3), "r"(1) : "memory");\n  if (lane == 0) {\n    for (int i = 0; i < KQ_NS + 2; ++i) mb_init(su32(mbs + i), 32);\n  }\n  int NG;\n  {\n    int na = 0, tl = -1, n = 0;\n    if (lane < p.B) { kq_counts(p, lane, na, tl); n = na + (tl >= 0); }\n    int off = n;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) {\n      const int v = __shfl_up_sync(0xffffffffu, off, o);\n      if (lane >= o) off += v;\n    }\n    NG = p.B + __shfl_sync(0xffffffffu, off, 31);\n    if (lane < p.B) rt[lane] = make_int4(off - n, na, tl, p.seq_lens[lane]);\n  }\n  __syncwarp();\n  int g = 0;\n  if (lane == 0) g = atomicAdd(p.ctr, 1);\n  g = __shfl_sync(0xffffffffu, g, 0);\n  while (g < p.B) {   // ctab ids come first, so once past them a warp never sees one again\n    kq_ctab(p, g, lane, reinterpret_cast<int*>(slots));\n    if (lane == 0) g = atomicAdd(p.ctr, 1);\n    g = __shfl_sync(0xffffffffu, g, 0);\n  }\n  int nvalid = 0;   // groups set up so far; once a draw is past NG, every later one is too\n  if (g < NG) {\n    kq_decode(p, g, lane, rt, gis);\n    __syncwarp();\n    kq_pt(p, gis[0], pts, su32(mbs + KQ_NS), lane);\n    nvalid = 1;\n    if (lane == 0) g = atomicAdd(p.ctr, 1);\n    g = __shfl_sync(0xffffffffu, g, 0);\n    if (g < NG) {\n      kq_decode(p, g, lane, rt, gis + 1);\n      __syncwarp();\n      kq_pt(p, gis[1], pts + 128, su32(mbs + KQ_NS + 1), lane);\n      nvalid = 2;\n      if (lane == 0) g = atomicAdd(p.ctr, 1);   // group 2\'s id, read when group 1 starts issuing\n    } else {\n      g = NG;\n    }\n  }\n  int ni = 0;   // next job to issue\n#pragma unroll 1\n  for (int n = 0;; ++n) {\n#pragma unroll 1\n    while (ni < n + KQ_NS && (ni >> 2) < nvalid) {\n      const int k = ni >> 2, sub = ni & 3;\n      if (sub == 0) {\n        mb_wait(su32(mbs + KQ_NS + (k & 1)), (u32)((k >> 1) & 1));\n        if (k >= 1 && nvalid == k + 1) {   // group k + 1 into the buffers group k - 1 used (its jobs are issued)\n          const int gn = __shfl_sync(0xffffffffu, g, 0);\n          if (gn < NG) {\n            kq_decode(p, gn, lane, rt, gis + ((k + 1) & 3));\n            __syncwarp();\n            kq_pt(p, gis[(k + 1) & 3], pts + 128 * ((k + 1) & 1), su32(mbs + KQ_NS + ((k + 1) & 1)), lane);\n            nvalid = k + 2;\n            if (lane == 0) g = atomicAdd(p.ctr, 1);\n          }\n        }\n      }\n      kq_issue(p, gis[k & 3], pts + 128 * (k & 1), sub, su32(slots + (ni % KQ_NS) * 8192), su32(mbs + ni % KQ_NS), lane);\n      ++ni;\n    }\n    if ((n >> 2) >= nvalid) break;\n    const int k = n >> 2, sub = n & 3, s = n % KQ_NS;\n    mb_wait(su32(mbs + s), (u32)((n / KQ_NS) & 1));\n    __syncwarp();   // the zero chunks other lanes wrote with st.shared\n    kq_consume(p, gis[k & 3], sub, slots + s * 8192, lane);\n    __syncwarp();\n  }\n  __syncwarp();\n  if (lane == 0) {\n    __threadfence();\n    if (atomicAdd(p.ctr + 1, 1) == (int)(gridDim.x * (blockDim.x >> 5)) - 1) {\n      __threadfence();\n      p.ctr[0] = 0;\n      p.ctr[1] = 0;\n      if (p.flag) {   // done first, then the residency words for the next call\n        asm volatile("st.release.gpu.b32 [%0], %1;" ::"l"(p.flag), "r"(1) : "memory");\n        p.flag[2] = 0;\n        p.flag[3] = 0;\n      }\n    }\n  }\n}\n\nextern "C" __global__ void kq_flagset(int* f) {\n  if (threadIdx.x == 0) asm volatile("st.release.gpu.b32 [%0], %1;" ::"l"(f), "r"(1) : "memory");\n}\n'
_KQ_SPIN = '{ for (unsigned i = 0;; ++i) { int a, b; asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(a) : "l"(K) : "memory"); asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(b) : "l"(K + 3) : "memory"); if (a | b) break; if (i > (1u << 26)) __trap(); __nanosleep(64); } asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }'
_KQ_RD = 'int kq_f = 0; if (kq_g) { int a, b; asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(a) : "l"(p.kqf) : "memory"); asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(b) : "l"(p.kqf + 3) : "memory"); kq_f = a | b; }'
_KQ_PATCH = [
    ('*', 'int agrid; int* sktab;', 'int agrid; int* sktab; int* kqf;'),
    ('*', '  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n  __syncthreads();\n#if !ATT_EARLYKV\n',
     '  asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); if (p.kqf && tid == 0) { for (unsigned i = 0;; ++i) { int f; asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(f) : "l"(p.kqf) : "memory"); if (f) break; if (i > (1u << 26)) __trap(); __nanosleep(64); } asm volatile("fence.proxy.async.global;" ::: "memory"); if (atomicAdd(p.kqf + 1, 1) == (int)gridDim.x - 1) { p.kqf[1] = 0; p.kqf[0] = 0; } }\n  __syncthreads();\n#if !ATT_EARLYKV\n'),
    ('A', 'extern "C" __global__ void __launch_bounds__(256) qkv_post2(Params p) {\n',
     'extern "C" __global__ void __launch_bounds__(256) qkv_post2(Params p) { const bool kq_g = p.kqf && p.direct_new && threadIdx.x == 0; ' + _KQ_RD + ' if (!(p.kqf && p.direct_new))\n'),
    ('A', '  asm volatile("griddepcontrol.wait;" ::: "memory");\n  const __nv_bfloat16* row = p.qkv + (size_t)t * 2304;\n',
     '  if (kq_g) { const int* K = p.kqf; if (kq_f) asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); else ' + _KQ_SPIN + ' } asm volatile("griddepcontrol.wait;" ::: "memory");\n  const __nv_bfloat16* row = p.qkv + (size_t)t * 2304;\n'),
    ('A', 'extern "C" __global__ void __launch_bounds__(256) kv_pack(Params p) {\n',
     'extern "C" __global__ void __launch_bounds__(256) kv_pack(Params p) { const bool kq_g = p.part == 4 && p.kqf && threadIdx.x == 0; ' + _KQ_RD + '\n'),
    ('A', '    uint4 kv[2], vv[2];\n',
     '    if (kq_g && kq_f) asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); uint4 kv[2], vv[2];\n'),
    ('A', '  __syncthreads();\n#if !KVP_OLD\n',
     '  if (kq_g && !kq_f) { const int* K = p.kqf; ' + _KQ_SPIN + ' } __syncthreads();\n#if !KVP_OLD\n'),
]
_KQ_ON = bool(KQ and KQ_FLAG and globals().get('KVC') and globals().get('QKV_POST2'))
if _KQ_ON:
    for _kq_n in [n for n, v in list(globals().items()) if isinstance(v, str) and n.endswith('_SRC') and 'attn_fwd(Params p)' in v]:
        _kq_s = globals()[_kq_n]
        for _kq_w, _kq_a, _kq_b in _KQ_PATCH:
            if _kq_w == '*' or _kq_n == 'ATT_CUDA_SRC':
                assert _kq_s.count(_kq_a) == 1, (_kq_n, _kq_a[:60])
                assert _kq_a.count('\n') == _kq_b.count('\n')
                _kq_s = _kq_s.replace(_kq_a, _kq_b)
        globals()[_kq_n] = _kq_s

    class _AttP(ctypes.Structure):
        _fields_ = _AttP._fields_ + [('kqf', ctypes.c_void_p)]
    _kq_prev_params = PrefillAttention._params

    def _kq_params(self, data, qkv):
        prm, bf = _kq_prev_params(self, data, qkv)
        prm.kqf = self.kq_ctr.data_ptr() + 8 if (qkv is not None and getattr(self, 'kq_flag_on', False)) else 0
        return prm, bf
    PrefillAttention._params = _kq_params


class _KqCuda(_AttCuda):
    """_AttCuda with extra NVRTC options (the register cap)."""

    def __init__(self, src, defines=(), opts=()):
        from cuda.bindings import driver, nvrtc
        self.driver = driver
        src = ''.join(f'#define {d}\n' for d in defines) + src
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b'kvq.cu', 0, [], [])
        major, minor = torch.cuda.get_device_capability()
        inc = [f'-I{p}'.encode() for p in ('/usr/local/cuda/include',) if _kq_os.path.isdir(p)]
        o = [f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode(), b'-std=c++17', b'-default-device'] + inc + list(opts)
        err, = nvrtc.nvrtcCompileProgram(prog, len(o), o)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b' ' * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError('NVRTC failed:\n' + log.decode(errors='replace'))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b' ' * size
        err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
        self.cubin = cubin
        err, self.module = driver.cuModuleLoadData(cubin)
        if int(err):
            raise RuntimeError(f'cuModuleLoadData failed: {err}')
        self.funcs = {}


class _KqPrm(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ('k_cache', 'v_cache', 'page_table', 'seq_lens', 'kp', 'vp', 'ctab', 'sktab', 'ctr')] + \
               [(n, ctypes.c_int) for n in ('B', 'L', 'window', 'page', 'max_pages', 'nta', 'nqb', 'agrid', 'part')] + [('flag', ctypes.c_void_p)]


KQ_WSMEM = (8192 + 1024 + 128 + 512 + 24 + 127) // 128 * 128


def _kq_build(att):
    defs = [d for d in att.defines if d.startswith(('ATT_CW ', 'ATT_SK_BETA '))]
    att.kq = _KqCuda(KQ_SRC, defs, [b'--maxrregcount=64'])
    att.kq_ctr = torch.zeros(6, dtype=torch.int32, device=att.oacc.device)   # kvq: counter, done; flag block [2..5]


def _kq_launch(att, data, prm, bf):
    q = _KqPrm(prm.k_cache, prm.v_cache, prm.page_table, prm.seq_lens, prm.kp, prm.vp, prm.ctab, prm.sktab,
               att.kq_ctr.data_ptr(), prm.B, prm.L, prm.window, prm.page, prm.max_pages, prm.nta, prm.nqb, prm.agrid,
               3 if att._direct(prm.B, prm.L) else 1, att.kq_ctr.data_ptr() + 8 if getattr(att, 'kq_flag_on', False) else None)
    att.kq.launch('kvq', getattr(att, 'kq_grid', None) or KQ_F[prm.B * prm.L], 32 * KQ_W, KQ_W * KQ_WSMEM, q)


def _kq_use(att, data):
    cfg = data['config']
    return (KQ and getattr(att, 'kq', None) is not None and not getattr(att, 'sla_mode', False) and not getattr(att, 'inline', False)
            and not cfg['window'] and cfg['batch'] <= 32 and cfg['batch'] * cfg['q_len'] in KQ_F)


_kq_prev_pre = PrefillAttention.pre


def _kq_pre(self, data):
    self.kq_flag_on = False
    if not _kq_use(self, data):
        r = _kq_prev_pre(self, data)
        if (_KQ_ON and KQ_FLAGB and getattr(self, 'kq', None) is not None and getattr(self, 'pre_done', False)
                and not getattr(self, 'sla_mode', False) and not getattr(self, 'inline', False)):
            with torch.cuda.stream(self.side):
                self.kq.launch('kq_flagset', 1, 32, 0, ctypes.c_void_p(self.kq_ctr.data_ptr() + 8))
            self.kq_flag_on = True
            self.inline = True     # __call__ skips its join before attn_fwd ...
            self.sla_join = True   # ... and the side stream rejoins at the layer's end (_sla_join)
        return r
    if getattr(self, 'fork_ev', None) is None:
        self.fork()
    self.side.wait_event(self.fork_ev)
    self.fork_ev = None
    self.kq_flag_on = _KQ_ON
    with torch.cuda.stream(self.side):
        prm, bf = self._params(data, None)
        _kq_launch(self, data, prm, bf)
    self.pre_done = True
    if _KQ_ON:
        self.inline = True
        self.sla_join = True


PrefillAttention.pre = _kq_pre
_kq_prev_prepare = prepare


def prepare(weights):
    state = _kq_prev_prepare(weights)
    att = state.get('att')
    if KQ and att is not None:
        _kq_build(att)
    torch.cuda.synchronize()
    return state
import os as _rf_os
RF_SAT_VOTE = int(_rf_os.environ.get('RF_SAT_VOTE', '1'))
RF_SAT_EMPTY = int(_rf_os.environ.get('RF_SAT_EMPTY', '1'))
_RF_H = ('DEVI u32 h2fma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }\n')
_RF_H2 = _RF_H + 'DEVI u32 h2fma_sat(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }\n'
_RF_B0 = '        expq_bias_a=cha; expq_bias_b=chb;\n'
_RF_B1 = '        expq_bias_a=h2fma(cha, 0x00010001u, 0x84008400u); expq_bias_b=h2fma(chb, 0x00010001u, 0x84008400u);\n'
_RF_E0 = '''            hs[n8][0] = h2max(h2fma(hs[n8][0], 0x48004800u, cha), 0x64006400u);
            hs[n8][1] = h2max(h2fma(hs[n8][1], 0x48004800u, chb), 0x64006400u);
'''
_RF_E1 = '''            hs[n8][0] = h2fma_sat(hs[n8][0], 0x00080008u, cha);
            hs[n8][1] = h2fma_sat(hs[n8][1], 0x00080008u, chb);
'''


def _rf_sat(src, on):
    if not on:
        return src
    for a, b in ((_RF_H, _RF_H2), (_RF_B0, _RF_B1), (_RF_E0, _RF_E1)):
        assert src.count(a) == 1, (a[:40], src.count(a))
        src = src.replace(a, b)
    return src


ATT_VOTE_EC_CUDA_SRC = _rf_sat(ATT_VOTE_EC_CUDA_SRC, RF_SAT_VOTE)
ATT_EMPTY_EXPQ_CACHE_CUDA_SRC = _rf_sat(ATT_EMPTY_EXPQ_CACHE_CUDA_SRC, RF_SAT_EMPTY)


# ==== pf overlay: ATT_CREG overridable (ATT_CREG_OVR) in every attention source ====
for _pf_n in ('ATT_CUDA_SRC', 'ATT_EXPQ_CACHE_CUDA_SRC', 'ATT_EMPTY_EXPQ_CACHE_CUDA_SRC', 'ATT_VOTE_EC_CUDA_SRC'):
    _pf_s = globals()[_pf_n]
    _pf_o = '#if ATT_CW == 2\n#define ATT_CREG 240\n'
    assert _pf_s.count(_pf_o) == 1, _pf_n
    globals()[_pf_n] = _pf_s.replace(_pf_o, '#ifdef ATT_CREG_OVR\n#define ATT_CREG ATT_CREG_OVR\n#elif ATT_CW == 2\n#define ATT_CREG 240\n')


# ==== pf overlay: ATT_F16O 1 = P.V accumulates in FP16 (18 instead of 36 accumulator registers per thread) ====
# Rules (2026-11-03): attention may accumulate P.V in FP16. The row-sum column (the ones rows of V^T) is scaled by 2^-9
# (E4M3 code 0x01) so the f16 row sum cannot overflow (P <= 2^8.75, < 2^16 keys per segment at P max); the epilogue
# multiplies it back. The output is rmsnorm(O / l), so l only enters through the eps term.
_PF_F16O_HELP = r'''
// O[9][2] (+)= P (64 x 32 FP8) * V (32 keys x 72) with f16 accumulators: [n8][0] = row g (cols 2tq, 2tq+1), [n8][1] = row g+8
DEVI void wgmma_pv_h(u32 (&o)[9][2], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17},"
               " {%18,%19,%20,%21}, %22, p, 1, 1; }"
               : "+r"(o[0][0]), "+r"(o[0][1]), "+r"(o[1][0]), "+r"(o[1][1]), "+r"(o[2][0]), "+r"(o[2][1]), "+r"(o[3][0]), "+r"(o[3][1]),
                 "+r"(o[4][0]), "+r"(o[4][1]), "+r"(o[5][0]), "+r"(o[5][1]), "+r"(o[6][0]), "+r"(o[6][1]), "+r"(o[7][0]), "+r"(o[7][1]),
                 "+r"(o[8][0]), "+r"(o[8][1])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
'''
_PF_F16O_REPS = [
    # helper after wgmma_pv
    ('DEVI u32 pack_e4m3x4(float a, float b, float c, float d) {', '#ifndef ATT_F16O\n#define ATT_F16O 0\n#endif\n#ifndef ATT_PSHIFT\n#define ATT_PSHIFT (ATT_F16O ? 2.f : 0.f)\n#endif\n#if ATT_F16O\n' + _PF_F16O_HELP + '#endif\nDEVI u32 pack_e4m3x4(float a, float b, float c, float d) {'),
    # ones rows: 2^-9 under F16O
    ('[i & 255] = 0x38383838u;', '[i & 255] = ATT_F16O ? 0x01010101u : 0x38383838u;'),
    # accumulator declaration
    ('      float o[9][4];\n#pragma unroll\n      for (int j = 0; j < 9; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;\n',
     '      float o[9][4];\n#pragma unroll\n      for (int j = 0; j < 9; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;\n'
     '#if ATT_F16O\n      u32 oh[9][2];\n#pragma unroll\n      for (int j = 0; j < 9; ++j) oh[j][0] = oh[j][1] = 0u;\n#endif\n'
     '      auto pin_acc = [&]() {\n#if ATT_F16O\n#pragma unroll\n        for (int j = 0; j < 9; ++j) { asm volatile("" : "+r"(oh[j][0]) :: "memory"); asm volatile("" : "+r"(oh[j][1]) :: "memory"); }\n#else\n        pin<9>(o);\n#endif\n      };\n'),
    ('          wgmma_pv(o, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);',
     '#if ATT_F16O\n          wgmma_pv_h(oh, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);\n#else\n          wgmma_pv(o, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);\n#endif'),
    ('          for (int j = 0; j < 9; ++j) { o[j][0] *= sca; o[j][1] *= sca; o[j][2] *= scb; o[j][3] *= scb; }\n          resc = false;',
     '#if ATT_F16O\n          { const u32 sha = f2_to_h2(sca, sca), shb = f2_to_h2(scb, scb);\n#pragma unroll\n          for (int j = 0; j < 9; ++j) { oh[j][0] = h2mul(oh[j][0], sha); oh[j][1] = h2mul(oh[j][1], shb); } }\n#else\n'
     '          for (int j = 0; j < 9; ++j) { o[j][0] *= sca; o[j][1] *= sca; o[j][2] *= scb; o[j][3] *= scb; }\n#endif\n          resc = false;'),
    ('      ATR(3);\n      // row sums: the ones rows (columns 64..71 of O)\n      la = o[8][0]; lb = o[8][2];',
     '      ATR(3);\n#if ATT_F16O\n#pragma unroll\n      for (int j = 0; j < 9; ++j) {\n        const float s = j == 8 ? 512.f : 1.f;\n'
     '        o[j][0] = h2_lo_f(oh[j][0]) * s; o[j][1] = h2_hi_f(oh[j][0]) * s; o[j][2] = h2_lo_f(oh[j][1]) * s; o[j][3] = h2_hi_f(oh[j][1]) * s;\n      }\n#endif\n'
     '      // row sums: the ones rows (columns 64..71 of O)\n      la = o[8][0]; lb = o[8][2];'),
]


def _pf_f16o(src):
    for old, new in _PF_F16O_REPS:
        assert src.count(old) == 1, ('f16o', old[:70], src.count(old))
        src = src.replace(old, new)
    # P scale under F16O: m = tile max - (8 - PSHIFT), rescale above P = 2^(8.75 - PSHIFT) (bounds |O| in f16)
    o3 = 'float ma2 = na ? ta - (8.f - ATT_HEADROOM) : ma, mb2 = nb ? tb - (8.f - ATT_HEADROOM) : mb;'
    assert src.count(o3) == 2
    src = src.replace(o3, 'float ma2 = na ? ta - (8.f - ATT_HEADROOM - ATT_PSHIFT) : ma, mb2 = nb ? tb - (8.f - ATT_HEADROOM - ATT_PSHIFT) : mb;')
    nt = src.count('(8.f+ATT_RESC_TRIG)') + src.count('(8.f + ATT_RESC_TRIG)')
    assert nt >= 2, nt
    src = src.replace('(8.f+ATT_RESC_TRIG)', '(8.f-ATT_PSHIFT+ATT_RESC_TRIG)').replace('(8.f + ATT_RESC_TRIG)', '(8.f - ATT_PSHIFT + ATT_RESC_TRIG)')
    n = src.count('pin(o);')
    assert n >= 3, n
    return src.replace('pin(o);', 'pin_acc();')


ATT_VOTE_EC_CUDA_SRC = _pf_f16o(ATT_VOTE_EC_CUDA_SRC)
ATT_EMPTY_EXPQ_CACHE_CUDA_SRC = _pf_f16o(ATT_EMPTY_EXPQ_CACHE_CUDA_SRC)


# ==== pf overlay: ATT_F16O available in the sliding modules too (mod_sk = EXPQ_CACHE, unit module = ATT_CUDA_SRC) ====
ATT_EXPQ_CACHE_CUDA_SRC = _pf_f16o(ATT_EXPQ_CACHE_CUDA_SRC)
ATT_CUDA_SRC = _pf_f16o(ATT_CUDA_SRC)


# ==== pf overlay: SLA_F16O 1 = sla_fwd (case 0 short sliding) accumulates P.V in FP16 (as ATT_F16O) ====
_PF_SLA_HELP = r'''
#ifndef SLA_F16O
#define SLA_F16O 0
#endif
#ifndef SLA_PSHIFT
#define SLA_PSHIFT (SLA_F16O ? 2 : 0)
#endif
#if SLA_F16O
DEVI u32 pfs_h2mul(u32 a, u32 b) { u32 r; asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI void wgmma_pv_h(u32 (&o)[9][2], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17},"
               " {%18,%19,%20,%21}, %22, p, 1, 1; }"
               : "+r"(o[0][0]), "+r"(o[0][1]), "+r"(o[1][0]), "+r"(o[1][1]), "+r"(o[2][0]), "+r"(o[2][1]), "+r"(o[3][0]), "+r"(o[3][1]),
                 "+r"(o[4][0]), "+r"(o[4][1]), "+r"(o[5][0]), "+r"(o[5][1]), "+r"(o[6][0]), "+r"(o[6][1]), "+r"(o[7][0]), "+r"(o[7][1]),
                 "+r"(o[8][0]), "+r"(o[8][1])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
#endif
'''
_PF_SLA_REPS = [
    ('DEVI float ex2_mufu(float x) {', _PF_SLA_HELP + 'DEVI float ex2_mufu(float x) {'),
    ('[i & 255] = 0x38383838u;', '[i & 255] = SLA_F16O ? 0x01010101u : 0x38383838u;'),
    ('  float o[9][4];\n#pragma unroll\n  for (int j = 0; j < 9; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;\n',
     '  float o[9][4];\n#pragma unroll\n  for (int j = 0; j < 9; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;\n'
     '#if SLA_F16O\n  u32 oh[9][2];\n#pragma unroll\n  for (int j = 0; j < 9; ++j) oh[j][0] = oh[j][1] = 0u;\n#endif\n'
     '  auto pin_acc = [&]() {\n#if SLA_F16O\n#pragma unroll\n    for (int j = 0; j < 9; ++j) { asm volatile("" : "+r"(oh[j][0]) :: "memory"); asm volatile("" : "+r"(oh[j][1]) :: "memory"); }\n#else\n    pin<9>(o);\n#endif\n  };\n'),
    ('      wgmma_pv(o, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);',
     '#if SLA_F16O\n      wgmma_pv_h(oh, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);\n#else\n      wgmma_pv(o, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);\n#endif'),
    ('      for (int j = 0; j < 9; ++j) { o[j][0] *= sca; o[j][1] *= sca; o[j][2] *= scb; o[j][3] *= scb; }\n      resc = false;',
     '#if SLA_F16O\n      { const u32 sha = f2_to_h2(sca, sca), shb = f2_to_h2(scb, scb);\n#pragma unroll\n      for (int j = 0; j < 9; ++j) { oh[j][0] = pfs_h2mul(oh[j][0], sha); oh[j][1] = pfs_h2mul(oh[j][1], shb); } }\n#else\n'
     '      for (int j = 0; j < 9; ++j) { o[j][0] *= sca; o[j][1] *= sca; o[j][2] *= scb; o[j][3] *= scb; }\n#endif\n      resc = false;'),
    ('  STR(3);\n  la = o[8][0]; lb = o[8][2];',
     '  STR(3);\n#if SLA_F16O\n#pragma unroll\n  for (int j = 0; j < 9; ++j) {\n    const float s = j == 8 ? 512.f : 1.f;\n'
     '    o[j][0] = h2_lo_f(oh[j][0]) * s; o[j][1] = h2_hi_f(oh[j][0]) * s; o[j][2] = h2_lo_f(oh[j][1]) * s; o[j][3] = h2_hi_f(oh[j][1]) * s;\n  }\n#endif\n'
     '  la = o[8][0]; lb = o[8][2];'),
    # P scale: m = max - (8 - PSHIFT) (SLA_CACHE_C 2 form), rescale threshold likewise
    ('      const bool na = ta > ma + 8.f, nb = tb > mb + 8.f;\n      resc = __any_sync(0xffffffff, na || nb);\n#ifdef SLA_ABL_RESC',
     '      const bool na = ta > ma + (8.f - SLA_PSHIFT), nb = tb > mb + (8.f - SLA_PSHIFT);\n      resc = __any_sync(0xffffffff, na || nb);\n#ifdef SLA_ABL_RESC'),
    ('        if (na) cha_c = f2_to_h2(1144.f - ra, 1144.f - ra);\n        if (nb) chb_c = f2_to_h2(1144.f - rb, 1144.f - rb);\n        const float ma2 = na ? (ra - 64.f) * 0.125f : ma, mb2 = nb ? (rb - 64.f) * 0.125f : mb;',
     '        if (na) cha_c = f2_to_h2(1144.f - 8.f * SLA_PSHIFT - ra, 1144.f - 8.f * SLA_PSHIFT - ra);\n        if (nb) chb_c = f2_to_h2(1144.f - 8.f * SLA_PSHIFT - rb, 1144.f - 8.f * SLA_PSHIFT - rb);\n'
     '        const float ma2 = na ? (ra - 64.f + 8.f * SLA_PSHIFT) * 0.125f : ma, mb2 = nb ? (rb - 64.f + 8.f * SLA_PSHIFT) * 0.125f : mb;'),
]


def _pf_slaf16(src):
    for old, new in _PF_SLA_REPS:
        assert src.count(old) == 1, ('slaf16', old[:70], src.count(old))
        src = src.replace(old, new)
    assert src.count('pin(o);') == 3
    return src.replace('pin(o);', 'pin_acc();')


SLA_SRC = _pf_slaf16(SLA_SRC)


# ==== pf overlay: ATT_BFPART 1 = stream-K partials (pslot O) stored as BF16 (rules 2026-11-03: split-KV partials may
# be held, and combined, in BF16). The row sums stay FP32 (same offset); the combine still sums in FP32 registers. ====
_PF_BFP_HELP = r'''
#ifndef ATT_BFPART
#define ATT_BFPART 0
#endif
DEVI void pslot_st(float* sl, int j, int lt, float a, float b, float c, float d) {
#if ATT_BFPART
  uint2 v; v.x = pack_bf16(a, b); v.y = pack_bf16(c, d);
  __stcg(reinterpret_cast<uint2*>(sl) + j * 128 + lt, v);
#else
  __stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(a, b, c, d));
#endif
}
DEVI float4 pslot_ld(const float* sk, int j, int lt) {
#if ATT_BFPART
  const uint2 v = __ldcg(reinterpret_cast<const uint2*>(sk) + j * 128 + lt);
  return make_float4(bf_lo_f(v.x), bf_hi_f(v.x), bf_lo_f(v.y), bf_hi_f(v.y));
#else
  return __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);
#endif
}
'''


def _pf_bfpart(src):
    st = '__stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(o[j][0], o[j][1], o[j][2], o[j][3]))'
    ld = '__ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt)'
    assert src.count(st) == 2 and src.count(ld) == 6, (src.count(st), src.count(ld))
    src = src.replace(st, 'pslot_st(sl, j, lt, o[j][0], o[j][1], o[j][2], o[j][3])').replace(ld, 'pslot_ld(sk, j, lt)')
    assert src.count('\nstruct Params {') == 1
    return src.replace('\nstruct Params {', '\n' + _PF_BFP_HELP + 'struct Params {')

ATT_VOTE_EC_CUDA_SRC = _pf_bfpart(ATT_VOTE_EC_CUDA_SRC)
ATT_EMPTY_EXPQ_CACHE_CUDA_SRC = _pf_bfpart(ATT_EMPTY_EXPQ_CACHE_CUDA_SRC)


# ==== pf overlay: full layers on a second PrefillAttention built with 4 consumer warpgroups (32-token blocks) ====
PF_FULL_CW = 4
PF_FULL_CREG = 120
PF_FULL_EXTRA = []


def _pf_full_defines():
    extra = ['ATT_CW %d' % PF_FULL_CW, 'ATT_CREG_OVR %d' % PF_FULL_CREG] + list(PF_FULL_EXTRA)
    keys = {d.split()[0] for d in extra}
    return [d for d in ATT_DEFINES if d.split()[0] not in keys] + extra


def _pf_kvc_wrap(att):
    mod = getattr(att, 'mod', None)
    if mod is None or not KVC:
        return
    _orig = mod.launch

    def _kvc_launch(name, grid, block, smem, params, pdl=False, _o=_orig):
        if name == 'kv_pack' and params.part == 2:
            params.part = 4
            try:
                return _o(name, params.B * 2 * ((params.L + 127) // 128 + 1), block, smem, params, pdl)
            finally:
                params.part = 2
        return _o(name, grid, block, smem, params, pdl)
    mod.launch = _kvc_launch


_pf_cw_prev_prepare = prepare


def prepare(weights):
    state = _pf_cw_prev_prepare(weights)
    if PF_FULL_CW and state.get('att') is not None:
        af = PrefillAttention(weights['qkv_gate'].device, _pf_full_defines())
        af.sla = None
        _pf_kvc_wrap(af)
        if KQ:
            _kq_build(af)
        state['att_full'] = af
        torch.cuda.synchronize()
    return state


_pf_cw_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    af = state.get('att_full')
    if af is not None and not data['config']['window']:
        a0 = state['att']
        state['att'] = af
        try:
            return _pf_cw_prev_kernel_fn(data, state)
        finally:
            state['att'] = a0
    return _pf_cw_prev_kernel_fn(data, state)


_pf_cw_prev_front = _front


def _front(data, state):
    af = state.get('att_full')
    if af is not None and not data['config']['window']:
        a0 = state['att']
        state['att'] = af
        try:
            return _pf_cw_prev_front(data, state)
        finally:
            state['att'] = a0
    return _pf_cw_prev_front(data, state)


# ==== pf overlay: sliding (non-sla) layers on the 4-WG instance too; at2's helper epilogue sized for ATT_CW 4 ====
_pf_o = '#define AT2_TS 388\n'
assert ATT_EXPQ_CACHE_CUDA_SRC.count(_pf_o) == 1
ATT_EXPQ_CACHE_CUDA_SRC = ATT_EXPQ_CACHE_CUDA_SRC.replace(_pf_o, '#ifdef AT2_TS_OVR\n#define AT2_TS AT2_TS_OVR\n#else\n#define AT2_TS 388\n#endif\n')
PF_SLIDE_CW4 = True
PF_SLIDE_MIN_T = 8192                 # 4-WG units only where there are many waves of them (3012: 192 units -> 1.45 waves, loses)
PF_SLIDE_NS = 6                       # 6 x 18 KB stages + the 4-WG t buffer (16 x 516 x 8 B) + 32 KB of gates <= 227 KB
_pf_cs_prev_defines = _pf_full_defines


def _pf_full_defines():
    d = _pf_cs_prev_defines()
    if not PF_SLIDE_CW4:
        return d
    extra = ['ATT_NS %d' % PF_SLIDE_NS, 'AT2_TS_OVR %d' % (128 * PF_FULL_CW + 4)]
    keys = {x.split()[0] for x in extra}
    return [x for x in d if x.split()[0] not in keys] + extra


_pf_cs_prev_prepare = prepare


def prepare(weights):
    state = _pf_cs_prev_prepare(weights)
    af = state.get('att_full')
    m = getattr(af, 'mod_sk', None) if af is not None else None
    if PF_SLIDE_CW4 and m is not None:
        delta = (16 * (128 * PF_FULL_CW + 4) * 8 + 8 * PF_FULL_CW * 1024) - AT2_HE_BYTES   # at2 wrapper adds AT2_HE_BYTES (CW 3)
        _l = m.launch

        def _launch(name, grid, block, smem, params, pdl=False, _l=_l):
            return _l(name, grid, block, smem + delta if name == 'attn_fwd' else smem, params, pdl)
        m.launch = _launch
    return state


def _pf_use_full(data, state):
    af = state.get('att_full')
    if af is None:
        return False
    cfg = data['config']
    if not cfg['window']:
        return True
    if not PF_SLIDE_CW4 or cfg['batch'] * cfg['q_len'] < PF_SLIDE_MIN_T:
        return False
    sla = getattr(state.get('att'), 'sla', None)
    return not (sla is not None and sla.ok(cfg))


_pf_cs_prev_kernel_fn = _pf_cw_prev_kernel_fn


def kernel_fn(data, state):
    if _pf_use_full(data, state):
        a0 = state['att']
        state['att'] = state['att_full']
        try:
            return _pf_cs_prev_kernel_fn(data, state)
        finally:
            state['att'] = a0
    return _pf_cs_prev_kernel_fn(data, state)


def _front(data, state):
    if _pf_use_full(data, state):
        a0 = state['att']
        state['att'] = state['att_full']
        try:
            return _pf_cw_prev_front(data, state)
        finally:
            state['att'] = a0
    return _pf_cw_prev_front(data, state)

PF_FULL_CW = 4
PF_FULL_CREG = 112
PF_FULL_EXTRA = ['ATT_F16O 1']

PF_FULL_EXTRA = list(PF_FULL_EXTRA) + ['ATT_BFPART 1']

ATT_DEFINES = list(ATT_DEFINES) + ['ATT_F16O 1']

SLA_DEFINES = list(SLA_DEFINES) + ['SLA_F16O 1']

PF_FULL_EXTRA = list(PF_FULL_EXTRA) + ['ATT_SK_BETA 6']


# ==== pf overlay: EXPQ-SAT (one saturating f16 FMA per score pair, rd_fa stage 1) in the sliding modules too ====
# mod_sk (cases 2 / 5): rf's _rf_sat as is. sla_fwd (case 0): same identity on its SLA_CACHE_C 2 bias registers.
ATT_EXPQ_CACHE_CUDA_SRC = _rf_sat(ATT_EXPQ_CACHE_CUDA_SRC, 1)
_PF_SLASAT = [
    ('DEVI u32 h2fma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }\n',
     'DEVI u32 h2fma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }\n'
     'DEVI u32 h2fma_sat(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }\n'
     '#ifndef SLA_SAT\n#define SLA_SAT 0\n#endif\n'
     'DEVI u32 sla_bias(u32 c) { return SLA_SAT ? h2fma(c, 0x00010001u, 0x84008400u) : c; }\n'),
    ('cha_c = chb_c = f2_to_h2(c0, c0); }', 'cha_c = chb_c = sla_bias(f2_to_h2(c0, c0)); }'),
    ('        if (na) cha_c = f2_to_h2(1144.f - 8.f * SLA_PSHIFT - ra, 1144.f - 8.f * SLA_PSHIFT - ra);\n        if (nb) chb_c = f2_to_h2(1144.f - 8.f * SLA_PSHIFT - rb, 1144.f - 8.f * SLA_PSHIFT - rb);\n',
     '        if (na) cha_c = sla_bias(f2_to_h2(1144.f - 8.f * SLA_PSHIFT - ra, 1144.f - 8.f * SLA_PSHIFT - ra));\n        if (nb) chb_c = sla_bias(f2_to_h2(1144.f - 8.f * SLA_PSHIFT - rb, 1144.f - 8.f * SLA_PSHIFT - rb));\n'),
    ('        hs[n8][0] = h2max(h2fma(hs[n8][0], 0x48004800u, cha), 0x64006400u);\n        hs[n8][1] = h2max(h2fma(hs[n8][1], 0x48004800u, chb), 0x64006400u);\n',
     '#if SLA_SAT && SLA_CACHE_C == 2\n        hs[n8][0] = h2fma_sat(hs[n8][0], 0x00080008u, cha);\n        hs[n8][1] = h2fma_sat(hs[n8][1], 0x00080008u, chb);\n#else\n'
     '        hs[n8][0] = h2max(h2fma(hs[n8][0], 0x48004800u, cha), 0x64006400u);\n        hs[n8][1] = h2max(h2fma(hs[n8][1], 0x48004800u, chb), 0x64006400u);\n#endif\n'),
]
for _pf_a, _pf_b in _PF_SLASAT:
    assert SLA_SRC.count(_pf_a) == 1, _pf_a[:60]
    SLA_SRC = SLA_SRC.replace(_pf_a, _pf_b)
SLA_DEFINES = list(SLA_DEFINES) + ['SLA_SAT 1']


# ==== pf overlay: one-line diagnostics in the run log (prepare / first full-layer call) ====
_pf_diag_prev_prepare = prepare


def prepare(weights):
    state = _pf_diag_prev_prepare(weights)
    af = state.get('att_full')
    print('pf: att_full', 'ready cw=%d' % af.cw if af is not None else 'MISSING', _pf_full_defines() if af is not None else '', flush=True)
    return state


_pf_diag_seen = set()
_pf_diag_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    cfg = data['config']
    k = (cfg['batch'], cfg['q_len'], cfg['window'])
    if k not in _pf_diag_seen:
        _pf_diag_seen.add(k)
        af = state.get('att_full')
        use = _pf_use_full(data, state) if '_pf_use_full' in globals() else (af is not None and not cfg['window'])
        print('pf: shape', k, 'attention', 'cw4-f16o' if use else 'base', flush=True)
    return _pf_diag_prev_kernel_fn(data, state)


# ---- PF5 (2026-11-04): boundary instruction diet in the 16K fused kernels (ub: unpooler + post-FFN boundary,
# d6: o_proj + post-attention boundary). The boundary rows were ~773 SASS instructions per row and thread, about a
# third of them BF16 round trips (pack + unpack) that only mimic SGLang's intermediate BF16 roundings of f (1 + w),
# a ra and f' rf. UBX_DIET 1 keeps those intermediates in FP32 (more accurate, not less: the reference is FP32),
# folds the products into FMAs and sums with independent chains / vector loads (sum8). Inputs and outputs keep
# their types (f, a BF16 in; stream FP32, next attention input BF16 out).
def _pf5_rep(body, old, new, cnt=1):
    assert body.count(old) == cnt, (old[:80], body.count(old))
    return body.replace(old, new)


def _pf5_diet_ub(b):
    b = _pf5_rep(b, 'template <int BM>\nDEVI int ub_fetch', '''#ifndef UBX_DIET
#define UBX_DIET 1
#endif
DEVI float ubx_sum8(const float* red8) {
  const float4 u = *reinterpret_cast<const float4*>(red8), v = *reinterpret_cast<const float4*>(red8 + 4);
  return ((u.x + u.y) + (u.z + u.w)) + ((v.x + v.y) + (v.z + v.w));
}
// UBX_DIET: f' = f (1 + wpost) kept in FP32 (no BF16 round trip), its sum of squares in two chains
DEVI void ub_s1x(const unsigned char* sb, const float4 (&cP)[8], float4 (&fq)[8], float* redf, u32 barf, int lane, int tid) {
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint2 fv = *reinterpret_cast<const uint2*>(sb + 49152 + (1024 * k + 4 * tid) * 2);
    fq[k] = make_float4(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y, bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w);
    q0 = fmaf(fq[k].x, fq[k].x, q0); q1 = fmaf(fq[k].y, fq[k].y, q1);
    q0 = fmaf(fq[k].z, fq[k].z, q0); q1 = fmaf(fq[k].w, fq[k].w, q1);
  }
  float qf = q0 + q1;
#pragma unroll
  for (int o = 16; o; o >>= 1) qf += __shfl_xor_sync(0xffffffffu, qf, o);
  if (lane == 0) redf[tid >> 5] = qf;
  mbar_arrive_if(barf, lane == 0);
}
#if UBX_DIET
#define UBX_S1 ub_s1x
#else
#define UBX_S1 ub_s1
#endif
template <int BM>
DEVI int ub_fetch''')
    b = _pf5_rep(b, '      uint2 fq[8];\n      float y[32];\n', '''#if UBX_DIET
      float4 fq[8];
#else
      uint2 fq[8];
#endif
      float y[32];
''')
    b = _pf5_rep(b, 'ub_s1(gbase + scur * STAGE, cP, fq,', 'UBX_S1(gbase + scur * STAGE, cP, fq,', 2)
    b = _pf5_rep(b, '''          const u32 a0 = pack_bf16(bf_lo(av.x) * rar, bf_hi(av.x) * rar), a1 = pack_bf16(bf_lo(av.y) * rar, bf_hi(av.y) * rar);
          float* yy = y + 4 * k;
          yy[0] = cA[k].x * sv.x + cB[k].x * bf_lo(a0);
          yy[1] = cA[k].y * sv.y + cB[k].y * bf_hi(a0);
          yy[2] = cA[k].z * sv.z + cB[k].z * bf_lo(a1);
          yy[3] = cA[k].w * sv.w + cB[k].w * bf_hi(a1);
''', '''          float* yy = y + 4 * k;
#if UBX_DIET
          yy[0] = fmaf(cB[k].x, bf_lo(av.x) * rar, cA[k].x * sv.x);
          yy[1] = fmaf(cB[k].y, bf_hi(av.x) * rar, cA[k].y * sv.y);
          yy[2] = fmaf(cB[k].z, bf_lo(av.y) * rar, cA[k].z * sv.z);
          yy[3] = fmaf(cB[k].w, bf_hi(av.y) * rar, cA[k].w * sv.w);
#else
          const u32 a0 = pack_bf16(bf_lo(av.x) * rar, bf_hi(av.x) * rar), a1 = pack_bf16(bf_lo(av.y) * rar, bf_hi(av.y) * rar);
          yy[0] = cA[k].x * sv.x + cB[k].x * bf_lo(a0);
          yy[1] = cA[k].y * sv.y + cB[k].y * bf_hi(a0);
          yy[2] = cA[k].z * sv.z + cB[k].z * bf_lo(a1);
          yy[3] = cA[k].w * sv.w + cB[k].w * bf_hi(a1);
#endif
''')
    b = _pf5_rep(b, '''        float totf = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) totf += red[8 * b + w];
        const float rf = rsqrtf(totf * (1.f / 8192.f) + 1e-8f);
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const u32 f0 = pack_bf16(bf_lo(fq[k].x) * rf, bf_hi(fq[k].x) * rf), f1 = pack_bf16(bf_lo(fq[k].y) * rf, bf_hi(fq[k].y) * rf);
          float* yy = y + 4 * k;
          yy[0] += cC[k].x * bf_lo(f0);
          yy[1] += cC[k].y * bf_hi(f0);
          yy[2] += cC[k].z * bf_lo(f1);
          yy[3] += cC[k].w * bf_hi(f1);
          q += yy[0] * yy[0] + yy[1] * yy[1] + yy[2] * yy[2] + yy[3] * yy[3];
''', '''#if UBX_DIET
        const float rf = rsqrtf(ubx_sum8(red + 8 * b) * (1.f / 8192.f) + 1e-8f);
        float qa[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          float* yy = y + 4 * k;
          yy[0] = fmaf(cC[k].x, fq[k].x * rf, yy[0]);
          yy[1] = fmaf(cC[k].y, fq[k].y * rf, yy[1]);
          yy[2] = fmaf(cC[k].z, fq[k].z * rf, yy[2]);
          yy[3] = fmaf(cC[k].w, fq[k].w * rf, yy[3]);
          qa[0] = fmaf(yy[0], yy[0], qa[0]); qa[1] = fmaf(yy[1], yy[1], qa[1]);
          qa[2] = fmaf(yy[2], yy[2], qa[2]); qa[3] = fmaf(yy[3], yy[3], qa[3]);
#else
        float totf = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) totf += red[8 * b + w];
        const float rf = rsqrtf(totf * (1.f / 8192.f) + 1e-8f);
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const u32 f0 = pack_bf16(bf_lo(fq[k].x) * rf, bf_hi(fq[k].x) * rf), f1 = pack_bf16(bf_lo(fq[k].y) * rf, bf_hi(fq[k].y) * rf);
          float* yy = y + 4 * k;
          yy[0] += cC[k].x * bf_lo(f0);
          yy[1] += cC[k].y * bf_hi(f0);
          yy[2] += cC[k].z * bf_lo(f1);
          yy[3] += cC[k].w * bf_hi(f1);
          q += yy[0] * yy[0] + yy[1] * yy[1] + yy[2] * yy[2] + yy[3] * yy[3];
#endif
''')
    b = _pf5_rep(b, '''        }
#pragma unroll
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        if (lane == 0) red[16 + 8 * b + (tid >> 5)] = q;''', '''        }
#if UBX_DIET
        float q = (qa[0] + qa[1]) + (qa[2] + qa[3]);
#endif
#pragma unroll
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        if (lane == 0) red[16 + 8 * b + (tid >> 5)] = q;''')
    b = _pf5_rep(b, '''        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[16 + 8 * b + w];
        const float r2 = rsqrtf(tot * (1.f / 8192.f) + 1e-5f);''', '''#if UBX_DIET
        const float r2 = rsqrtf(ubx_sum8(red + 16 + 8 * b) * (1.f / 8192.f) + 1e-5f);
#else
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[16 + 8 * b + w];
        const float r2 = rsqrtf(tot * (1.f / 8192.f) + 1e-5f);
#endif''')
    return b


def _pf5_diet_d6(b):
    b = _pf5_rep(b, '''    uint2 fp;
    if (BK == 1 || BK == 4) fp = fv;
    else fp = make_uint2(pack_bf16(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y), pack_bf16(bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w));
    const float h0 = bf_lo(fp.x), h1 = bf_hi(fp.x), h2 = bf_lo(fp.y), h3 = bf_hi(fp.y);''', '''#if UBX_DIET
    float h0 = bf_lo(fv.x), h1 = bf_hi(fv.x), h2 = bf_lo(fv.y), h3 = bf_hi(fv.y);
    if (BK == 2 || BK == 3) { h0 *= cP[k].x; h1 *= cP[k].y; h2 *= cP[k].z; h3 *= cP[k].w; }
#else
    uint2 fp;
    if (BK == 1 || BK == 4) fp = fv;
    else fp = make_uint2(pack_bf16(bf_lo(fv.x) * cP[k].x, bf_hi(fv.x) * cP[k].y), pack_bf16(bf_lo(fv.y) * cP[k].z, bf_hi(fv.y) * cP[k].w));
    const float h0 = bf_lo(fp.x), h1 = bf_hi(fp.x), h2 = bf_lo(fp.y), h3 = bf_hi(fp.y);
#endif''')
    b = _pf5_rep(b, 'DEVI void ub_s1(const unsigned char* sb, const float4 (&cP)[8], float4 (&fq)[8],', '''#ifndef UBX_DIET
#define UBX_DIET 1
#endif
DEVI void ub_s1(const unsigned char* sb, const float4 (&cP)[8], float4 (&fq)[8],''')
    b = _pf5_rep(b, '''            const u32 a0 = pack_bf16(bf_lo(av.x) * rar, bf_hi(av.x) * rar), a1 = pack_bf16(bf_lo(av.y) * rar, bf_hi(av.y) * rar);
            yy[0] = cA[k].x * sv.x + cB[k].x * bf_lo(a0);
            yy[1] = cA[k].y * sv.y + cB[k].y * bf_hi(a0);
            yy[2] = cA[k].z * sv.z + cB[k].z * bf_lo(a1);
            yy[3] = cA[k].w * sv.w + cB[k].w * bf_hi(a1);''', '''#if UBX_DIET
            yy[0] = fmaf(cB[k].x, bf_lo(av.x) * rar, cA[k].x * sv.x);
            yy[1] = fmaf(cB[k].y, bf_hi(av.x) * rar, cA[k].y * sv.y);
            yy[2] = fmaf(cB[k].z, bf_lo(av.y) * rar, cA[k].z * sv.z);
            yy[3] = fmaf(cB[k].w, bf_hi(av.y) * rar, cA[k].w * sv.w);
#else
            const u32 a0 = pack_bf16(bf_lo(av.x) * rar, bf_hi(av.x) * rar), a1 = pack_bf16(bf_lo(av.y) * rar, bf_hi(av.y) * rar);
            yy[0] = cA[k].x * sv.x + cB[k].x * bf_lo(a0);
            yy[1] = cA[k].y * sv.y + cB[k].y * bf_hi(a0);
            yy[2] = cA[k].z * sv.z + cB[k].z * bf_lo(a1);
            yy[3] = cA[k].w * sv.w + cB[k].w * bf_hi(a1);
#endif''')
    b = _pf5_rep(b, '''          const u32 f0 = pack_bf16(fq[k].x * rf, fq[k].y * rf), f1 = pack_bf16(fq[k].z * rf, fq[k].w * rf);
          float* yy = y + 4 * k;
          yy[0] += cC[k].x * bf_lo(f0);
          yy[1] += cC[k].y * bf_hi(f0);
          yy[2] += cC[k].z * bf_lo(f1);
          yy[3] += cC[k].w * bf_hi(f1);''', '''          float* yy = y + 4 * k;
#if UBX_DIET
          yy[0] = fmaf(cC[k].x, fq[k].x * rf, yy[0]);
          yy[1] = fmaf(cC[k].y, fq[k].y * rf, yy[1]);
          yy[2] = fmaf(cC[k].z, fq[k].z * rf, yy[2]);
          yy[3] = fmaf(cC[k].w, fq[k].w * rf, yy[3]);
#else
          const u32 f0 = pack_bf16(fq[k].x * rf, fq[k].y * rf), f1 = pack_bf16(fq[k].z * rf, fq[k].w * rf);
          yy[0] += cC[k].x * bf_lo(f0);
          yy[1] += cC[k].y * bf_hi(f0);
          yy[2] += cC[k].z * bf_lo(f1);
          yy[3] += cC[k].w * bf_hi(f1);
#endif''')
    return b


_UB_BODY = _pf5_diet_ub(_UB_BODY)
_D6_BODY = _pf5_diet_d6(_D6_BODY)



# ==== PF7 (2026-11-04): the 512 <= T <= T1_MAX MoE combine overlapped with the expert N kernel's ragged tail ==========
# Before: t2_combp is the expert N kernel's PDL dependent; its CTAs take the SMs the N CTAs leave during N's tail
# (up to ~10 us) but every CTA waits at a grid-wide griddepcontrol.wait for the LAST expert item.
# Now:
# - kernel W counts its GEMM2 n-tiles per token tile (one relaxed atomic by the item loop after each GEMM2 item, on a
#   counter indexed by the tile's first row; the consumer, epilogue and publisher code are untouched, no fences); kernel
#   N publishes nothing; N's thread 0, after its end-of-kernel griddepcontrol.wait on W, sets a W-complete flag
#   (st.release.gpu);
# - t1_route zeroes the counters + flag + claim counter each call (it completes before either expert kernel passes its
#   griddepcontrol.wait; the previous call's readers finished before this call's unpool GEMM); t1_pns records each
#   route's tile row;
# - t2_combp (readiness mode): every CTA's producer warp claims tokens one at a time from the call-wide counter; the lane
#   of a route waits for the W flag (acquire) and reads the tile counter: 32 = a W tile, copy now; less = an N tile (or a
#   rider tile partly in N): griddepcontrol.wait, i.e. the old grid-wide wait, for that route only; then the generic ->
#   async proxy fence and the row's bulk copy; each ring row carries a record (token, weight, flags) for the consumers,
#   whose arithmetic is the static loop's (same rows, same order: the combined rows are bit-identical). CTA 0 still waits
#   for the whole expert grid, now at its end, before the counter resets.
# Tokens whose local routes are all in W tiles are combined during N's tail; the rest right after N's end.
# The mode is tied to one call: the t1 launch arms it, the expert launch that got the counter buffer marks its result,
# and only that result's combine runs in readiness mode (self-tests and every other path keep the grid-wide wait).
import os as _pf7_os

PF7_RC = int(_pf7_os.environ.get('PF7_RC', '1'))
PF7_SPIN_NS = 500000000   # a flag that never arrives releases its waiter after 0.5 s (wrong output, never a hang)


def _pf7_rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (src.count(old), old[:100])
    return src.replace(old, new)


# -- expert kernels (codegen-neutral: the consumer / publisher / epilogue code is untouched)
_pm__CUDA_SRC = '#ifndef PF7_RC\n#define PF7_RC %d\n#endif\n' % PF7_RC + _pm__CUDA_SRC
_pm__CUDA_SRC = _pf7_rep(_pm__CUDA_SRC,   # kernel N: its GEMM2 items publish like GEMM1's `done` (publisher: rows, fence, atomic)
    'int* dn = first ? fa.done + tile : ((MOE_CIT && fa.cit != nullptr) ? fa.cit + tile : nullptr);\n      unsigned long long t_mid = 0;',
    'int* dn = first ? fa.done + tile : ((MOE_CIT && fa.cit != nullptr) ? fa.cit + tile\n'
    '                                         : ((PF7_RC && PART == 2 && YL == 0 && fa.cit != nullptr) ? fa.cit + ti.y : nullptr));  // PF7: N publishes (T >= 2048 instantiations)\n'
    '      unsigned long long t_mid = 0;')
_pm__CUDA_SRC = _pf7_rep(_pm__CUDA_SRC,
    '''        if (rtile >= 0) { rti = p.tiles[rtile]; rdn = first ? fa.done + rtile : nullptr; }
        rw_consumer_w<MOE_CB, !DIRECT_PG, MAT_SMALL, FINE, YL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, ti.z, dn, tm, pq, ti.w,
                                                       rtile >= 0, rti.x, rti.y, rntile, rdn, rti.w, rti.z,
                                                       ibar + 8 * k, iph, iring + k, nitems);  // mq: next hand-off entry (last-item copy)
''',
    '''        if (rtile >= 0) { rti = p.tiles[rtile]; rdn = first ? fa.done + rtile : nullptr; }
#if PF7_RC
        if (PF7_RC && YL == 0 && fa.cit != nullptr && threadIdx.x == MOE_CB) {   // PF7: this GEMM2 item's tile rows, counted once it is done
          volatile int* s7 = reinterpret_cast<volatile int*>(base + 224);   // (free bytes 96..239 of the header)
          s7[0] = first ? -1 : ti.y;
          s7[1] = (first || rtile < 0) ? -1 : rti.y;
        }
#endif
        rw_consumer_w<MOE_CB, !DIRECT_PG, MAT_SMALL, FINE, YL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, ti.z, dn, tm, pq, ti.w,
                                                       rtile >= 0, rti.x, rti.y, rntile, rdn, rti.w, rti.z,
                                                       ibar + 8 * k, iph, iring + k, nitems);  // mq: next hand-off entry (last-item copy)
#if PF7_RC
        if (PF7_RC && YL == 0 && fa.cit != nullptr && threadIdx.x == MOE_CB) {   // PF7: count it (relaxed: the W-complete flag releases the rows)
          volatile int* s7 = reinterpret_cast<volatile int*>(base + 224);
          const int a7 = s7[0], b7 = s7[1];
          if (a7 >= 0) atomicAdd(fa.cit + a7, 1);
          if (b7 >= 0) atomicAdd(fa.cit + b7, 1);
        }
#endif
''')
_pm__CUDA_SRC = _pf7_rep(_pm__CUDA_SRC,
    '''  if constexpr (PART == 2) {  // mx N: the combine (plain launch after N) must see W's output too
    if (threadIdx.x == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
  }
}''',
    '''  if constexpr (PART == 2) {  // mx N: the combine (plain launch after N) must see W's output too
    if (threadIdx.x == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      if (PF7_RC && YL == 0 && fa.cit != nullptr && atomicCAS(fa.qctl + 1, 0, 1) == 0)   // PF7: the first N CTA here releases
        asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(fa.qctl), "r"(1) : "memory");   // "kernel W is complete"
    }
  }
}''')



def _pf7_kernel(src, head):
    """the text of one kernel: its head line through the brace that closes its body"""
    assert src.count(head) == 1, head
    i = src.index(head)
    j, depth = src.index('{', i + len(head) - 1), 0
    while True:
        ch = src[j]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return src[i:j + 1] + '\n'
        j += 1


# -- t1 front
_pf7_K1 = _pf7_kernel(ROUTE_SRC, 'extern "C" __global__ void __launch_bounds__(128, 8) t1_pns(T1NP P) {')
_pf7_K2 = _pf7_kernel(ROUTE_SRC, 'extern "C" __global__ void __launch_bounds__(288, T2P_CPS) t2_combp(T2PP P) {')
_pf7_K1 = _pf7_rep(_pf7_K1, 't1_pns(T1NP P) {', 't1_pns7(T1NP7 P) {   // PF7: t1_pns + this call\'s counter zeroing + each route\'s tile row')
_pf7_K2 = _pf7_rep(_pf7_K2, 't2_combp(T2PP P) {', 't2_combp7(T2PP7 P) {   // PF7: t2_combp in readiness mode')
_pf7_HDR = 'struct T1NP7 { RouteP r; StkGP g; int* rr0; int* g2c; int g2cn; };   // PF7: T1NP + route tile rows, counters\n'
_pf7_K1 = _pf7_rep(_pf7_K1,
    '  const RouteP& p = P.r;\n  const StkGP& a = P.g;\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
    '  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;\n  const int tok = blockIdx.x;\n',
    '  const RouteP& p = P.r;\n  const StkGP& a = P.g;\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
    '  if (P.g2c != nullptr)   // PF7: this call\'s tile counters, claim / queue counters and W flag start at zero (before\n'
    '    for (int i = blockIdx.x * 128 + threadIdx.x; i < P.g2cn; i += gridDim.x * 128) P.g2c[i] = 0;   // the wait: beside t1_route)\n'
    '  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;\n  const int tok = blockIdx.x;\n')
_pf7_K1 = _pf7_rep(_pf7_K1, '      a.rrow[tok * 8 + k] = row0 + lr;\n      mrow[k] = (long long)row0 * 8192 + lr * 128;\n',
                     '      a.rrow[tok * 8 + k] = row0 + lr;\n      if (P.rr0 != nullptr) P.rr0[tok * 8 + k] = row0;   // PF7: the route\'s tile row\n'
                     '      mrow[k] = (long long)row0 * 8192 + lr * 128;\n')

# -- t2_combp
_pf7_HDR += ('struct T2PP7 { T2CP c; int T, mt; const int* rr0; const int* g2c; int* claim; const int* wflag; };   // PF7: T2PP + readiness inputs\n'
    'DEVI void pf7_wait32(const int* c) {   // PF7: acquire-wait until a tile has its 32 GEMM2 n-tiles\n'
    '  unsigned long long t0 = 0, now;\n'
    '  for (int it = 0;; ++it) {\n'
    '    int v;\n'
    '    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");\n'
    '    if (v >= 32) return;\n'
    '    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));\n'
    '    if (it == 0) t0 = now;\n'
    '    else if (now - t0 > ' + str(PF7_SPIN_NS) + 'ull) { asm volatile("griddepcontrol.wait;" ::: "memory"); return; }\n'
    '    __nanosleep(64);\n'
    '  }\n'
    '}\n'
    'DEVI void pf7_waitflag(const int* f) {   // PF7: acquire-wait for the W-complete flag\n'
    '  unsigned long long t0 = 0, now;\n'
    '  for (int it = 0;; ++it) {\n'
    '    int v;\n'
    '    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");\n'
    '    if (v != 0) return;\n'
    '    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));\n'
    '    if (it == 0) t0 = now;\n'
    '    else if (now - t0 > ' + str(PF7_SPIN_NS) + 'ull) return;\n'
    '    __nanosleep(128);\n'
    '  }\n'
    '}\n')
_pf7_K2 = _pf7_rep(_pf7_K2, '  for (int j0 = 0; j0 < ntok; j0 += 36) {', '  for (int j0 = 0; j0 < (P.g2c != nullptr ? 0 : ntok); j0 += 36) {')
_pf7_resets = '''    if (t < 32) c.reset[t] = 0;
    for (int i = t; i < c.zsn; i += NTH_) c.zs[i] = 0;
    for (int i = t; i < c.zbarn; i += NTH_) c.zbar[i] = 0;
    for (int i = t; i < c.pgsn; i += NTH_) c.pgs[i] = -1;
    if (t == 0 && c.pgc) *c.pgc = 0;
'''
_pf7_K2 = _pf7_rep(_pf7_K2,
    '  __syncthreads();\n  asm volatile("griddepcontrol.wait;" ::: "memory");   // (PDL launch below 8192 tokens; a no-op otherwise)\n'
    '  if (b == 0) {\n' + _pf7_resets.replace('NTH_', '288') + '  }\n  if (wr == 8) {\n',
    '  __syncthreads();\n'
    '  if (P.g2c == nullptr) {   // PF7: the grid-wide wait only outside readiness mode\n'
    '  asm volatile("griddepcontrol.wait;" ::: "memory");   // (PDL launch below 8192 tokens; a no-op otherwise)\n'
    '  if (b == 0) {\n' + _pf7_resets.replace('NTH_', '288') + '  }\n'
    '  }\n'
    '''  __shared__ int s_dtok[T2P_NR], s_dfl[T2P_NR];   // PF7: per ring slot: token, flags (1 last row, 2 no route, 4 end)
  __shared__ float s_dw[T2P_NR];
  if (wr == 8 && P.g2c != nullptr) {   // PF7 producer: claimed tokens; lane q = route q of the token
    int seq = 0, nxt = 0;
    if (lane == 0) {
      nxt = atomicAdd(P.claim, 1);
      pf7_waitflag(P.wflag);   // kernel W complete (set before any N CTA exits: normally already there)
    }
    __syncwarp();   // (orders lane 0's acquire before every lane's later reads and copies)
    nxt = __shfl_sync(0xffffffffu, nxt, 0);
    while (true) {
      const int idx = nxt;
      const bool end = idx >= P.T;
      if (lane == 0 && !end) nxt = atomicAdd(P.claim, 1);   // the next claim in flight
      int l = -1, r = 0, r0_ = 0;
      float w = 0.f;
      if (!end && lane < 8) {
        l = __ldcg(c.lid + idx * 8 + lane); r = __ldcg(c.rrow + idx * 8 + lane); w = __ldcg(c.tw + idx * 8 + lane);
        r0_ = __ldcg(P.rr0 + idx * 8 + lane);
      }
      const bool loc = !end && lane < 8 && l >= 0 && l < 32;
      const unsigned m = __ballot_sync(0xffffffffu, loc);
      const int n = __popc(m);
      if (n == 0) {   // the end sentinel, or a token without local routes (its combine writes zeros): a record, no row
        if (lane == 0) {
          const int slot = seq % T2P_NR, rnd = seq / T2P_NR;
          if (rnd) t2_mbar_wait(bar0 + 8 * (T2P_NR + slot), (rnd - 1) & 1);
          s_dtok[slot] = idx; s_dfl[slot] = end ? 4 : 3; s_dw[slot] = 0.f;
          asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar0 + 8 * slot) : "memory");
        }
        ++seq;
      } else {
        if (loc) {   // n <= 8 consecutive ring positions: every slot's previous round was issued before (one phase ahead at most)
          const int q = __popc(m & ((1u << lane) - 1));
          const int sq = seq + q, slot = sq % T2P_NR, rnd = sq / T2P_NR;
          pf7_wait32(P.g2c + r0_);   // all 32 GEMM2 n-tiles of the route's tile: W's counted (rows released by the W
                                     // flag), N's published with release
          asm volatile("fence.proxy.async.global;" ::: "memory");
          if (rnd) t2_mbar_wait(bar0 + 8 * (T2P_NR + slot), (rnd - 1) & 1);
          s_dtok[slot] = idx; s_dfl[slot] = q == n - 1 ? 1 : 0; s_dw[slot] = w;
          asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], 8192;" :: "r"(bar0 + 8 * slot) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];"
                       :: "r"(ring0 + slot * 8192), "l"(c.y + (size_t)r * 4096), "r"(bar0 + 8 * slot) : "memory");
        }
        seq += n;
      }
      __syncwarp();
      if (end) break;
      nxt = __shfl_sync(0xffffffffu, nxt, 0);
    }
    return;
  }
  if (wr == 8) {
''')
_pf7_K2 = _pf7_rep(_pf7_K2, '  int slot = 0, par = 0, rp = 0;\n  for (int j = 0; j < ntok; ++j) {',
    '''  int slot = 0, par = 0, rp = 0;
  if (P.g2c != nullptr) {   // PF7 consumers: one ring row at a time, a token's sum written at its last row
    float acc[2][8] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
    while (true) {
      t2_mbar_wait(bar0 + 8 * slot, par);
      const int tok = s_dtok[slot], fl = s_dfl[slot];
      const float wq = s_dw[slot];
      if (fl & 4) break;
      if (fl & 2) {
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar0 + 8 * (T2P_NR + slot)) : "memory");
      } else {
        const uint4 qa = ring[slot * 512 + t], qb = ring[slot * 512 + 256 + t];
        float v[2][8];
        v[0][0] = t2c_mul(p[0][0], t2c_lo(qa.x)); v[0][1] = t2c_mul(p[0][1], t2c_hi(qa.x)); v[0][2] = t2c_mul(p[0][2], t2c_lo(qa.y)); v[0][3] = t2c_mul(p[0][3], t2c_hi(qa.y));
        v[0][4] = t2c_mul(p[0][4], t2c_lo(qa.z)); v[0][5] = t2c_mul(p[0][5], t2c_hi(qa.z)); v[0][6] = t2c_mul(p[0][6], t2c_lo(qa.w)); v[0][7] = t2c_mul(p[0][7], t2c_hi(qa.w));
        v[1][0] = t2c_mul(p[1][0], t2c_lo(qb.x)); v[1][1] = t2c_mul(p[1][1], t2c_hi(qb.x)); v[1][2] = t2c_mul(p[1][2], t2c_lo(qb.y)); v[1][3] = t2c_mul(p[1][3], t2c_hi(qb.y));
        v[1][4] = t2c_mul(p[1][4], t2c_lo(qb.z)); v[1][5] = t2c_mul(p[1][5], t2c_hi(qb.z)); v[1][6] = t2c_mul(p[1][6], t2c_lo(qb.w)); v[1][7] = t2c_mul(p[1][7], t2c_hi(qb.w));
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // W11V pf_fix
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar0 + 8 * (T2P_NR + slot)) : "memory");
        float hs[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float q0 = t2c_fma(v[h][0], v[h][0], t2c_mul(v[h][1], v[h][1])), q1 = t2c_fma(v[h][2], v[h][2], t2c_mul(v[h][3], v[h][3]));
          const float q2 = t2c_fma(v[h][4], v[h][4], t2c_mul(v[h][5], v[h][5])), q3 = t2c_fma(v[h][6], v[h][6], t2c_mul(v[h][7], v[h][7]));
          hs[h] = t2c_add(t2c_add(q0, q1), t2c_add(q2, q3));
        }
        const float pa = t2c_bfly(t2c_add(hs[0], hs[1]));
        if (lane == 0) part[rp][0][wr] = pa;
        asm volatile("bar.sync 1, 256;" ::: "memory");
        const float4 u0 = *reinterpret_cast<const float4*>(part[rp][0]), u1 = *reinterpret_cast<const float4*>(part[rp][0] + 4);
        const float tot = t2c_add(t2c_add(t2c_add(u0.x, u1.x), t2c_add(u0.z, u1.z)), t2c_add(t2c_add(u0.y, u1.y), t2c_add(u0.w, u1.w)));
        float x, rr;
        asm("fma.rn.f32 %0, %1, 0f39800000, 0f322BCC77;" : "=f"(x) : "f"(tot));
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rr) : "f"(x));
        const float sk = t2c_mul(rr, wq);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[h][e] = t2c_fma(v[h][e], sk, acc[h][e]);
        rp ^= 1;
      }
      if (fl & 1) {
        uint4* ov = reinterpret_cast<uint4*>(c.out) + (size_t)tok * 512;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint4 o;
          o.x = pack_bf(acc[h][0], acc[h][1]); o.y = pack_bf(acc[h][2], acc[h][3]); o.z = pack_bf(acc[h][4], acc[h][5]); o.w = pack_bf(acc[h][6], acc[h][7]);
          ov[t + 256 * h] = o;
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[h][e] = 0.f;
        }
      }
      if (++slot == T2P_NR) { slot = 0; par ^= 1; }
    }
  } else
  for (int j = 0; j < ntok; ++j) {''')
_pf7_K2 = _pf7_rep(_pf7_K2, '      ov[t + 256 * h] = o;\n    }\n  }\n}\n',
    '      ov[t + 256 * h] = o;\n    }\n  }\n'
    '  if (P.g2c != nullptr && b == 0) {   // PF7: the resets after the whole expert grid, as in the grid-wide mode\n'
    '    asm volatile("griddepcontrol.wait;" ::: "memory");\n' + _pf7_resets.replace('NTH_', '256') + '  }\n}\n')

ROUTE_SRC = ROUTE_SRC + '\n' + _pf7_HDR + _pf7_K1 + '\n' + _pf7_K2 + '\n'

class _T1NP7(ctypes.Structure):   # PF7: T1NP + rr0 / g2c / g2cn (t1_pns7 only)
    _fields_ = [('r', _RouteP), ('g', _StkGP), ('rr0', ctypes.c_void_p), ('g2c', ctypes.c_void_p), ('g2cn', ctypes.c_int)]


class _T2PP7(ctypes.Structure):   # PF7: T2PP + rr0 / g2c / claim / wflag (t2_combp7 only)
    _fields_ = [('c', _T2CP), ('T', ctypes.c_int), ('mt', ctypes.c_int), ('rr0', ctypes.c_void_p), ('g2c', ctypes.c_void_p),
                ('claim', ctypes.c_void_p), ('wflag', ctypes.c_void_p)]


_PF7_BUF = [None]     # (tile counters by tile row + claim counter + W flag (the expert launch's qctl = cit + numel - 4), route tile rows)
_PF7_CALL = [0, 0]    # [0]: T of the t1 front that zeroed the counters, [1]: T of the expert launch that counts them
_PF7_NC = 8192 * _pm_TOP_K + _pm_LOCAL_EXPERTS * _pm_MAX_PADDED_ROWS_PER_EXPERT + 64


def _pf7_on(T):
    return bool(PF7_RC) and _PF7_BUF[0] is not None and 512 <= T <= T1_MAX and T < 8192


def _pf7_n(T):   # the call's slice of the buffer: tile counters [0, rows), claim counter at rows + 16, W flag at rows + 28
    return T * _pm_TOP_K + _pm_LOCAL_EXPERTS * _pm_MAX_PADDED_ROWS_PER_EXPERT + 32


_pf7_prev_t1_launch = _t1_launch


def _t1_launch(mod, rp, gp, T):
    if not _pf7_on(T):
        _PF7_CALL[0] = 0
        return _pf7_prev_t1_launch(mod, rp, gp, T)
    gp.parts = T1_PARTS
    gp.npad = 0
    prm = _T1NP(rp, gp)
    prm.r.cur = prm.g.counts = _STK_ZBAR[0].data_ptr() + 1024 * 4
    g2c, rr0 = _PF7_BUF[0]
    p7 = _T1NP7(prm.r, prm.g)
    p7.rr0, p7.g2c, p7.g2cn = rr0.data_ptr(), g2c.data_ptr(), _pf7_n(T)
    mod.launch('t1_route', (T + 7) // 8, 256, 0, prm, pdl=bool(T1_RPDL))
    mod.launch('t1_pns7', T + 1, 128, 0, p7, pdl=True)
    _PF7_CALL[0] = T


class _Pf7Mod:
    """the expert module, its moe_fused handing the counter buffer to the launch the armed t1 front feeds"""

    def __init__(self, m):
        self._m = m

    def __getattr__(self, k):
        return getattr(self._m, k)

    def moe_fused(self, *a):
        T = a[17].shape[0]
        if _PF7_CALL[0] == T and _pf7_on(T) and a[15].numel() == 0:
            _PF7_CALL[0] = 0
            a = list(a)
            a[15] = a[16] = _PF7_BUF[0][0][:_pf7_n(T)]   # cit = counters; qctl = cit + numel - 4 = the W flag
            _PF7_CALL[1] = T
        return self._m.moe_fused(*a)


_pf7_prev_moe_forward = _stk_moe_forward


def _stk_moe_forward(st, p, lid, pos, cnt, T, order=None, zb=None, cit=None, pg_xs=None, pg_slots=None):
    _PF7_CALL[1] = 0
    ex = _pf7_prev_moe_forward(st, p, lid, pos, cnt, T, order=order, zb=zb, cit=cit, pg_xs=pg_xs, pg_slots=pg_slots)
    if _PF7_CALL[1] == T:
        ex['pf7'] = True
    _PF7_CALL[0] = _PF7_CALL[1] = 0
    return ex


def _t2_combp(ps, y, rrow, lid, tw, out, counts, zs, zb, pgs, pgsn, pgc, M, pf7=False):
    G = min(M, T2P_CPS * ps['nsm'])
    mt = (M + G - 1) // G
    prm = _T2CP(y.data_ptr(), rrow.data_ptr(), lid.data_ptr(), tw.data_ptr(), ps['g_post_expert_norm'].data_ptr(), out.data_ptr(), counts.data_ptr(),
                zs.data_ptr(), zs.numel(), zb.data_ptr() if zb is not None else 0, zb.numel() if zb is not None else 0,
                pgs.data_ptr() if pgs is not None else 0, pgsn, pgc.data_ptr() if pgc is not None else 0)
    if not pf7:
        _STK_BND[0]._m.launch('t2_combp', G, 288, T2P_NR * 8192 + 68 * mt, _T2PP(prm, M, mt), pdl=bool(T2P_PDL and M < 8192))
        return
    g2c, rr0 = _PF7_BUF[0]
    n = _pf7_n(M)
    pp = _T2PP7(prm, M, mt)
    pp.rr0, pp.g2c, pp.claim, pp.wflag = rr0.data_ptr(), g2c.data_ptr(), g2c.data_ptr() + 4 * (n - 16), g2c.data_ptr() + 4 * (n - 4)
    _STK_BND[0]._m.launch('t2_combp7', G, 288, T2P_NR * 8192 + 68 * mt, pp, pdl=bool(T2P_PDL and M < 8192))


_pf7_prev_stk_combine = _stk_combine


def _stk_combine(ex, lid, topk_weights, ps, nx, out, M, pg_xs, state, counts):
    if (ex.get('pf7') and T2C_SMALL and _T2_READY[2] and pg_xs is None and 512 <= M < 8192 and _stk_pf_unpool(state, M) is None
            and not STK_COMB_HOIST and not STK_COMB_PDL):
        _t2_combp(ps, ex['y'], ex['rrow'], lid, topk_weights, out, counts, ps['moe_zero_scratch'], _STK_ZBAR[0], None, 0, None, M, pf7=True)
        return
    return _pf7_prev_stk_combine(ex, lid, topk_weights, ps, nx, out, M, pg_xs, state, counts)


_pf7_prev_prepare = prepare


def prepare(weights):
    state = _pf7_prev_prepare(weights)
    if PF7_RC and _T1_READY[0]:
        dev = weights['w13'].device
        _PF7_BUF[0] = (torch.zeros(_PF7_NC, dtype=torch.int32, device=dev), torch.full((8192 * _pm_TOP_K,), -1, dtype=torch.int32, device=dev))
        ps = state['public_experts']
        if not isinstance(ps['mod'], _Pf7Mod):
            ps['mod'] = _Pf7Mod(ps['mod'])
        torch.cuda.synchronize()
    print('pf7: combine overlapped with the expert tail', 'on' if _PF7_BUF[0] is not None else 'off', flush=True)
    return state


# ---- PF7 prepare-time self-test (untimed): the readiness-mode combine vs the grid-wide combine on random rows / routes
# (0..8 local routes per token), ~30% of the routes' tile counters left short (deferred: combined after
# griddepcontrol.wait), the W flag set: output bytes and the resets must match; on a mismatch the mode stays off.
def _pf7_selftest(state, T, seed):
    dev = state['pool_route_w'].device
    ps, nx = state['public_experts'], state['native_experts']
    g = torch.Generator(device=dev).manual_seed(seed)
    maxrows = T * _pm_TOP_K + _pm_LOCAL_EXPERTS * _pm_MAX_PADDED_ROWS_PER_EXPERT
    y = (torch.randn(maxrows, 4096, device=dev, generator=g) * 3.0).to(torch.bfloat16)
    nloc = torch.randint(0, 9, (T, 1), device=dev, generator=g)
    loc = torch.rand(T, 8, device=dev, generator=g).argsort(1) < nloc
    lid = torch.where(loc, torch.randint(0, 32, (T, 8), device=dev, generator=g, dtype=torch.int32), torch.randint(32, 256, (T, 8), device=dev, generator=g, dtype=torch.int32))
    rrow = torch.where(loc, torch.randperm(maxrows, device=dev, generator=g)[:T * 8].view(T, 8).to(torch.int32), torch.full((T, 8), -1, dtype=torch.int32, device=dev))
    tw = torch.rand(T, 8, device=dev, generator=g)
    ready = torch.rand(maxrows, device=dev, generator=g) < 0.7
    g2c, rr0 = _PF7_BUF[0]
    n = _pf7_n(T)
    res = []
    for mine in (False, True):
        out = torch.full((T, 4096), 7.0, dtype=torch.bfloat16, device=dev)
        _t2_idle(state, dirty=True)
        nx['tslot'].fill_(-1), nx['nslot'].zero_()
        if mine:
            g2c.zero_()
            rr0[:T * 8].copy_(torch.where(rrow >= 0, rrow, torch.zeros_like(rrow)).view(-1))   # a route's "tile row" = its own row
            g2c[:maxrows][ready] = 32
            g2c[n - 4] = 1   # the W-complete flag
        torch.cuda.synchronize()
        _t2_combp(ps, y, rrow, lid, tw, out, nx['cur'], ps['moe_zero_scratch'], _STK_ZBAR[0], None, 0, None, T, pf7=mine)
        res.append((out, _t2_idle(state)))
    g2c.zero_()
    torch.cuda.synchronize()
    return torch.equal(res[0][0], res[1][0]) and res[0][1] and res[1][1]


_pf7st_prev_prepare = prepare


def prepare(weights):
    state = _pf7st_prev_prepare(weights)
    if _PF7_BUF[0] is not None:
        try:
            if 't2_combp7' in ROUTE_SRC:   # its dynamic shared memory limit, once, for the largest token count it serves
                _STK_BND[0]._m.func('t2_combp7', T2P_NR * 8192 + 68 * 64)
            ok = all(_pf7_selftest(state, T, 7700 + T) for T in (520, 753, 3012, 4096))
        except Exception as e:  # noqa: BLE001
            print('pf7: self-test failed:', e, flush=True)
            ok = False
        if not ok:
            print('pf7: self-test mismatch: readiness combine off', flush=True)
            _PF7_BUF[0] = None
        else:
            print('pf7: self-test ok', flush=True)
        state['native_experts']['cur'].zero_()
        _STK_ZBAR[0].zero_()
        torch.cuda.synchronize()
    return state


# PF7: the overlap only where it measured a gain (3012-token calls); below 2048 tokens the grid-wide combine as before
PF7_MIN_T = 2048
_pf7h_prev_on = _pf7_on


def _pf7_on(T):
    return T >= PF7_MIN_T and _pf7h_prev_on(T)

# PF9: 3012-token dense-GEMM configs re-selected IN-LAYER in the judge's (fast) clock state (tools/ils.py: one GEMM's
# plan replaced inside the full-layer CUDA graph; 1 GiB flush, replay, 2 ms idle; rotated / reversed order; two
# identical base graphs as the spread). Static per-shape table entries.
LT_X_ALGOS.update({
    (3012, 'fused'): ('tn', (66, 408, 1, 0, 0, 1, 35, 0, 3), True),   # was nn c3 cl5: +1.81 us in-layer
    (3012, 'o'): ('nn', (66, 408, 1, 0, 0, 3, 35, 0, 3), True),       # was tn cl5: +0.78 us
    (3012, 'qkv_smt'): ('nn', (66, 408, 1, 0, 0, 1, 35, 0, 6), True), # full 3012 qkv on 108 SMs, was tn: +1.55 us
})


# ---- PF5 (2026-11-04): the 16K d6 kernel (o_proj + post-attention boundary) lets up to 40 CTAs stream boundary rows
# while GEMM tiles remain (was 32): isolated +2.5..+4.5 us (31-36/40 wins) with the boundary diet.
_pf5_d6b_prev_prepare = prepare


def prepare(weights):
    state = _pf5_d6b_prev_prepare(weights)
    p = D6Plan(16384, bk=4, G=2, R=16, bcap=40, tail=(2, 1, 1))
    p._one_plus(state['bnd']['wpre'])
    state['d6_plans'][16384] = p
    torch.cuda.synchronize()
    return state


# ==== AUD/PF (2026-11-04): dispatch guard (config / shape only) for three input classes our attention kernels get wrong:
# 1. a cache scale other than 1 (config["kv_scale"], e.g. 1/64): the kernels fold k_scale into the FP8 query before its
#    E4M3 cast and size their F16 stages for unit-scale cache values; at 1/64 the attention output has NaNs and every
#    shape >= 200 tokens failed ("routing: expert id out of range");
# 2. full-attention layers with short blocks (q_len <= AUD_FULL_SMALL_L): with a short cached context the split table
#    has fewer key tiles than CTAs (2 * key tiles + 12 * 32-query blocks < 132) and attn_comb waits for parts attn_fwd
#    never stores (hang: q_len 1 / 17 / 32 at ctx 4096, 33 at ctx 2048, 64 at ctx 1000, 128 at ctx 500, 200 at
#    ctx 100); q_len >= 257 has >= 138 tile units at any context (verified down to ctx 0 with 64-token pages);
# 3. more than ATT_MAX_T (16384) tokens in one call (batch * q_len > 16384): PrefillAttention asserts T <= ATT_MAX_T.
# All three take SGLang's attention path instead (optimized_attention: FP8 queries of the normalized q, FA3
# flash_attn_with_kvcache with k / v descale, the same norm-gate epilogue); the rest of the layer is unchanged.
# Every other call (all scored shapes: kv_scale 1, q_len 753 / 16384) runs exactly the code above.
AUD_FULL_SMALL_L = 256


class _AudSglangAttention:
    def fork(self, data=None):
        pass

    def pre(self, data):
        pass

    def __call__(self, data, qkv):
        cfg = data['config']
        return optimized_attention(data, qkv, custom_window=False).reshape(cfg['tokens'], cfg['num_q_heads'] * cfg['head_dim'])


_AUD_SGL_ATT = _AudSglangAttention()
_aud_prev_kernel_fn = kernel_fn


def _aud_sglang_attention(cfg):
    return (cfg['kv_scale'] != 1.0 or (not cfg['window'] and cfg['q_len'] <= AUD_FULL_SMALL_L)
            or cfg['batch'] * cfg['q_len'] > ATT_MAX_T)


def kernel_fn(data, state):
    if _aud_sglang_attention(data['config']):
        saved = (state.get('att'), state.get('att_full'))
        state['att'], state['att_full'] = _AUD_SGL_ATT, None
        try:
            return _aud_prev_kernel_fn(data, state)
        finally:
            state['att'], state['att_full'] = saved
    return _aud_prev_kernel_fn(data, state)
