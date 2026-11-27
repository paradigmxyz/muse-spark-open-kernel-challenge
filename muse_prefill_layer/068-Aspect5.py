# okc: problem=muse_prefill_layer
# okc-kernels/J 2026-10-31 cand_j7: cand_j6_k1f2pw_bbw.py (5e81ae8d) + attention ATTN_LEAN=3 ATTN_TRIM=3 (cached exponent-map offsets, uniform rescale flag; bit-identical to j6's kernels), variants slide 177 short 177 batch 187 long 177.
# B 2026-10-31 cand_bbw (w-B/bbw2; kernels from w-B/bndbw 10-28): base cand_j6_k1f2pw.py (sha 4590c4f7) + persistent multi-stage boundary-recompute kernels
# (own NVRTC, end of file): attn boundary k16 from 8192 tokens, ffn boundary t2 from 192 tokens; outputs
# bit-identical to the bnd kernels; prepare self-test falls back to the bnd kernels.
# B 2026-10-31 slim: 46b67a0b minus the unused owned-FA3 sources (w-B/slim).
# okc-kernels/J 2026-10-31: attention = vjeux's attn_fwd with a MUFU-free softmax P: the exponent-linear map gives the FP32
#   bit pattern of P = 2^y (FFMA with a 1.5*2^17 magic, shift by 17: exponent floor(y), linear 6-bit mantissa) and
#   cvt.rn.satfinite.e4m3x2.f32 rounds it to e4m3 in hardware, subnormals included (FA3's underflow floor); no ex2, no
#   exp turns, S masked in place (no spills), staged sweeps. Variants 177 (exact running max) / 187 (stale-max fast path):
#   sliding 177, full B1 177, full B>1 187, full ctx0 177, full long-context 177 + okc-kernels/B's light-tail hybrid split 2:0.05;
#   source okc-work/J/attn/make_schr.py + make_hyb.py over the vjport block (Apache-2.0 portions as noted below).
# B 2026-10-28 cand_vjm = cand_vjb.py + vjeux/okc-2026's fused NVFP4 MoE block (Apache-2.0, attribution at the ported block) for tokens >= 2048 (build_vjm.py).
# B 2026-10-28 cand_vjb (w-B/stack): cand_vjp (cand_mix + vjeux attention port, Apache-2.0, w-B/vjport) + boundary recompute from 192 tokens:
# the attn boundary writes only h and each row's post_rstd (no fp32 intermediate stream), the ffn boundary
# rebuilds that stream from (input stream, o-proj output, post_rstd) with the same instructions and continues.
# Own NVRTC kernels (bnd_attn / bnd_ffn, end of file); outputs bit-identical to the entry's SGLang calls.
# okc-kernels/B vjport: + vjeux/okc-2026 prefill attention path (Apache-2.0, see the vjport block at the end; build_vjp.py)
# B 2026-10-28 cand_mix = cand_sdnw + wg MoE kernels at every M (M > 3072: plain wg k1/k2 instead of ww + 2-CTA multicast k2,
# judge-like T16384 routings -1.1%) + fused kfz up to M = 3072 (was 1024; T3012 -1.2..1.5%). Bit-identical expert outputs.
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
  router                           FP32 F.linear up to 8 tokens, above that one BF16 GEMM
                                   on concatenated hi/lo weights (MuseSpark1xRouter), summed
                                   in FP32; on a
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
import triton
import triton.language as tl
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
        "router_hi_t": hi.t().contiguous(),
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
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    torch.cuda.synchronize()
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


@triton.jit
def _gather_page1_fp8_kv_bytes(
    K, V, PAGE_TABLE, CACHE_SEQLENS, K_CONTIG, V_CONTIG,
    K_PAGE_STRIDE: tl.constexpr, K_HEAD_STRIDE: tl.constexpr, K_DIM_STRIDE: tl.constexpr,
    V_PAGE_STRIDE: tl.constexpr, V_HEAD_STRIDE: tl.constexpr, V_DIM_STRIDE: tl.constexpr,
    TABLE_BATCH_STRIDE: tl.constexpr, TABLE_TOKEN_STRIDE: tl.constexpr,
    SEQLEN_STRIDE: tl.constexpr,
    K_PAGES: tl.constexpr, V_PAGES: tl.constexpr,
    TABLE_CAPACITY: tl.constexpr, CAPACITY: tl.constexpr,
    NHEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr, BLOCK_ELEMENTS: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    token = tl.program_id(0).to(tl.int64) * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    element = tl.arange(0, BLOCK_ELEMENTS)
    head, dim = element // HEAD_DIM, element % HEAD_DIM
    seqlen = tl.load(CACHE_SEQLENS + batch * SEQLEN_STRIDE)
    token_valid = (token < CAPACITY) & (token < TABLE_CAPACITY) & (token < seqlen)
    # page_size == 1: logical token t lives at physical page PAGE_TABLE[b, t].
    page = tl.load(
        PAGE_TABLE + batch * TABLE_BATCH_STRIDE + token * TABLE_TOKEN_STRIDE,
        mask=token_valid, other=-1,
    ).to(tl.int64)
    source_valid = token_valid & (page >= 0) & (page < K_PAGES) & (page < V_PAGES)
    safe_page = tl.where(source_valid, page, 0)
    element_valid = element < NHEADS * HEAD_DIM
    load_mask = source_valid[:, None] & element_valid[None, :]
    # The within-page offset is zero; all other source strides are tensor strides.
    k_offset = (safe_page[:, None] * K_PAGE_STRIDE
                + head[None, :] * K_HEAD_STRIDE + dim[None, :] * K_DIM_STRIDE)
    v_offset = (safe_page[:, None] * V_PAGE_STRIDE
                + head[None, :] * V_HEAD_STRIDE + dim[None, :] * V_DIM_STRIDE)
    k_bytes = tl.load(K + k_offset, mask=load_mask, other=0)
    v_bytes = tl.load(V + v_offset, mask=load_mask, other=0)
    dest = ((batch * CAPACITY + token[:, None]) * (NHEADS * HEAD_DIM)
            + element[None, :])
    store_mask = (token < CAPACITY)[:, None] & element_valid[None, :]
    tl.store(K_CONTIG + dest, k_bytes, mask=store_mask)
    tl.store(V_CONTIG + dest, v_bytes, mask=store_mask)


def _contiguous_page1_kv(k_cache, v_cache, page_table, cache_seqlens, batch):
    nheads, head_dim = k_cache.shape[2:]
    # Shape-only padding keeps the capacity aligned; actual lengths still bound FA3.
    capacity = triton.cdiv(page_table.shape[1], 128) * 128
    shape = (batch, capacity, nheads, head_dim)
    k_contig = torch.empty(shape, dtype=k_cache.dtype, device=k_cache.device)
    v_contig = torch.empty(shape, dtype=v_cache.dtype, device=v_cache.device)
    _gather_page1_fp8_kv_bytes[(triton.cdiv(capacity, 32), batch)](
        k_cache.view(torch.uint8), v_cache.view(torch.uint8), page_table, cache_seqlens,
        k_contig.view(torch.uint8), v_contig.view(torch.uint8),
        k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(2), v_cache.stride(3),
        page_table.stride(0), page_table.stride(1), cache_seqlens.stride(0),
        k_cache.shape[0], v_cache.shape[0], page_table.shape[1], capacity,
        nheads, head_dim, BLOCK_TOKENS=32,
        BLOCK_ELEMENTS=triton.next_power_of_2(nheads * head_dim), num_warps=4,
    )
    return k_contig, v_contig


# Combined preparation derived from SGLang's Apache-2.0 FusedQKNorm above.
# Keep normalization and interleaved RoPE in FP32, exchange adjacent columns
# in registers, then write final queries and the original paged cache directly.
@triton.jit
def _combined_e4m3_bytes(x):
    encoded = x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    # torch.to(float8_e4m3fn) uses nonsaturating RN conversion. Triton's
    # saturating conversion needs this overflow fixup; 464 is the last tie
    # that rounds to the finite maximum 448. Preserve signed NaN on overflow.
    overflow = tl.where(x < 0.0, 255, 127).to(tl.uint8)
    return tl.where(tl.abs(x) > 464.0, overflow, encoded)


@triton.jit
def _combined_qnorm_rope_cache(
    QKV, Q_BYTES, K_BYTES, V_BYTES, POS, COS_SIN, LOC, KSCALE, VSCALE,
    TOKENS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr, LOC_STRIDE: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    HAS_ROPE: tl.constexpr, SCALED: tl.constexpr,
    EPS: tl.constexpr, BLOCK_ROWS: tl.constexpr,
):
    # Flatten the contiguous Q/K/V head region, excluding output gates.
    # A tile contains multiple complete heads; the reduction spans all D.
    HEADS: tl.constexpr = HQ + 2 * HKV
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    token = (rows // HEADS).to(tl.int64)
    head = rows % HEADS
    valid = token < TOKENS
    is_q = head < HQ
    is_k = (head >= HQ) & (head < HQ + HKV)
    is_v = head >= HQ + HKV
    dim = tl.arange(0, D)
    raw = tl.load(
        QKV + token[:, None] * QKV_STRIDE + head[:, None] * D + dim[None, :],
        mask=valid[:, None], other=0.0,
    ).to(tl.float32)
    var = tl.sum(raw * raw, axis=1) / D
    normed = raw * tl.rsqrt(var + EPS)[:, None]
    if HAS_ROPE:
        # Gather the partner from the FP32 normalized head. No second global
        # load and no intermediate BF16 rounding before rotation.
        partner_index = tl.broadcast_to((dim ^ 1)[None, :], (BLOCK_ROWS, D))
        partner = tl.gather(normed, partner_index, axis=1)
        pos = tl.load(POS + token * POS_STRIDE, mask=valid & ~is_v, other=0).to(tl.int64)
        cs_off = pos[:, None] * COS_STRIDE + (dim // 2)[None, :]
        cs_mask = (valid & ~is_v)[:, None]
        cosine = tl.load(COS_SIN + cs_off, mask=cs_mask, other=1.0)
        sine = tl.load(COS_SIN + cs_off + D // 2, mask=cs_mask, other=0.0)
        signed_partner = tl.where((dim % 2 == 0)[None, :], -partner, partner)
        normed = normed * cosine + signed_partner * sine

    # Q stays FP32 until its permitted final E4M3 rounding. K retains the
    # baseline BF16 boundary after norm/RoPE. V is the unnormalized BF16 slice.
    q_dst = ((token[:, None] * HQ + head[:, None]) * D + dim[None, :])
    tl.store(Q_BYTES + q_dst, _combined_e4m3_bytes(normed), mask=(valid & is_q)[:, None])
    kv = tl.where(is_v[:, None], raw, normed.to(tl.bfloat16).to(tl.float32))
    if SCALED:
        k_scale = tl.load(KSCALE)
        v_scale = tl.load(VSCALE)
        scale = tl.where(is_v, v_scale, k_scale)
        # A BF16 tensor divided by an FP32 scalar tensor produces BF16 in
        # PyTorch. Preserve that rounding before the final FP8 conversion.
        kv = tl.div_rn(kv, scale[:, None]).to(tl.bfloat16).to(tl.float32)
    loc = tl.load(LOC + token * LOC_STRIDE, mask=valid & ~is_q, other=0).to(tl.int64)
    kv_head = tl.where(is_v, head - HQ - HKV, head - HQ)
    kv_dst = ((loc[:, None] * HKV + kv_head[:, None]) * D + dim[None, :])
    encoded = _combined_e4m3_bytes(kv)
    # Every supplied slot is live, including slot zero, as reserved_skip_index=-1.
    tl.store(K_BYTES + kv_dst, encoded, mask=(valid & is_k)[:, None])
    tl.store(V_BYTES + kv_dst, encoded, mask=(valid & is_v)[:, None])


def _combined_attention_prepare(qkv, data, state):
    cfg = data["config"]
    tokens, hq, hkv, d = cfg["tokens"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    q = torch.empty((tokens, hq, d), dtype=FP8, device=qkv.device)
    # Shape-only launch geometry, matching the large-row SGLang norm tile.
    block_rows = 32
    _combined_qnorm_rope_cache[(triton.cdiv(tokens * (hq + 2 * hkv), block_rows),)](
        qkv, q.view(torch.uint8), data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8),
        data["positions"], state["cos_sin"], data["cache_loc"], data["k_scale"], data["v_scale"],
        tokens, qkv.stride(0), data["positions"].stride(0), data["cache_loc"].stride(0),
        state["cos_sin"].stride(0), hq, hkv, d,
        HAS_ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0,
        EPS=RMS_EPS, BLOCK_ROWS=block_rows, num_warps=4, enable_fp_fusion=False,
    )
    return q


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    # Attention: MuseSpark1xAttention.forward.
    qkv = _lt_gemm("qkv_gate", data["attn_input"], dense)
    o = _vjp_attention(qkv, data, state)  # okc-kernels/B vjport: ported attention (None: shape not taken)
    if o is None:
        o = _vjp_base_attention(qkv, data, state)
    attn_output = _lt_gemm("o", o, dense)  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    # B 2026-10-28 (w-B/bnd): from 8192 tokens the boundary writes h and post_rstd only; the ffn boundary rebuilds
    # the intermediate stream from (data["stream"], attn_output, post_rstd) bit-identically. Shape guards only.
    bnd = state.get("bnd") if tokens >= _BND_MIN_TOKENS and split_router else None
    if bnd is not None and not _bnd_ok(bnd, data["stream"], attn_output):
        bnd = None
    if bnd is not None:
        ffn_input, bnd_rstd = _bnd_attn(bnd, data["stream"], attn_output)
        stream = router_input = None
    else:
        ffn_input, stream, router_input = state["attn_boundary"](
            data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    # B vjm 2026-10-28: tokens >= _VJM_MIN_T (shape-only) run the ported vjeux/okc-2026 MoE block (their route kernel on
    # our router logits, gather+plan with the pre-expert norm, fused k1+k2 persistent kernel, Triton combine)
    vjm = state.get("vjm") if tokens >= _VJM_MIN_T else None
    if vjm is not None:
        expert_output, topk_ids = _vjm_moe_block(ffn_input, data, state, vjm)
    else:
        # The router and routing run on a side stream, overlapping the pooler on the main one.
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]

        def router_logits():
            if split_router:
                # Each half retains the baseline BF16 operands and FP32 accumulation.
                logits_hilo = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)
                return logits_hilo[:, :N_EXPERTS] + logits_hilo[:, N_EXPERTS:]
            return F.linear(router_input, state["router"])

        def route_chain(logits):
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
            # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
            local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
            plan = _b_route_plan(local_ids, topk_weights, state) if tokens <= _MAX_CHUNK else None
            return topk_weights, topk_ids, local_ids, plan

        if tokens <= _B_EARLY_ROUTER_MAX:
            logits = router_logits()
            side_stream.wait_stream(main_stream)
            with torch.cuda.stream(side_stream):
                topk_weights, topk_ids, local_ids, plan = route_chain(logits)
            expert_input = _lt_gemm("pooler", ffn_input, dense)
        else:
            side_stream.wait_stream(main_stream)
            with torch.cuda.stream(side_stream):
                topk_weights, topk_ids, local_ids, plan = route_chain(router_logits())
            expert_input = _lt_gemm("pooler", ffn_input, dense)
        main_stream.wait_stream(side_stream)
        expert_x = state["pre_expert_norm"](expert_input) if plan is None else expert_input
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids, local_ids, *(plan[:3] if plan is not None else ())):
                tensor.record_stream(main_stream)
        # all-reduce: identity
        if plan is None:
            expert_output = _experts(expert_x, topk_weights, local_ids, state)
        else:
            expert_output = _b_route_gemm(expert_x, plan, state, (state['xs_norm_w'], RMS_EPS))
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _lt_gemm("unpooler", expert_output, dense)

    # Post-FFN boundary, with the next layer's pre-attention norm.
    if bnd is not None and _bnd_ok(bnd, data["stream"], attn_output, ffn_output):
        next_attn_input, stream = _bnd_ffn(bnd, data["stream"], attn_output, bnd_rstd, ffn_output)
    else:
        if bnd is not None:  # not at any scored shape: the intermediate stream from SGLang's own kernel
            _, stream, _ = state["attn_boundary"](data["stream"], attn_output, branch_dtype=torch.bfloat16)
        next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids


# ======================================================================
# moe_d (small-M fused NVFP4 MoE)
# ======================================================================
import ctypes
import struct
from typing import TypedDict
import numpy as np
import torch
from cuda.bindings import driver as cu
import cupy
from cupy.cuda import compiler as _cupy_compiler
from cupy.cuda import function as _cupy_function
_md_H = 4096
_md_I = 4096
_md_EPS = 1e-08

class _md_Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor
_md_CUDA_SRC = """
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
  uint4 v;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// The three kernels (route, fused gemm, combine) are launched one after the other on the caller's stream
// (plain launches): each starts only after the previous one has completed and its writes are visible. The
// route kernel re-zeroes the queue counter and the done[] counters at the start of every call.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, int local_start, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2) {
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int e = ids[i] - local_start;
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + 31) >> 5;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      ai.sc1 = gs1[local_start + ai.e] * 256.f; ai.sc2 = gs2[local_start + ai.e] * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = ids[i] - local_start;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout (lo half / hi half = +16): pair p: sign bit SB[p], magnitude (e1,e0,m) at MB[p],MB[p]-1,MB[p]-2
//   p0: sign 15 mag 8..6 ; p1: sign 12 mag 5..3 ; p2: sign 14 mag 11..9 ; p3: sign 13 mag 2..0
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u

__device__ __forceinline__ void decode_word(u32 W, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = (W << 3) & MSK_ALL;
  u32 r2 = ((W >> 3) & MSK_MAG) | ((W << 1) & MSK_SGN);
  u32 r3 = ((W & 0x20072007u) * 0x44u) & MSK_ALL;
  a0 = hmul2(r0, sg);
  a1 = hmul2(r1, sg8);
  a2 = hmul2(r2, sg);
  a3 = hmul2(r3, sg8);
}

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

// ---------------------------------------------------------------------------------------------
// CTA-cooperative GEMM with compile-time split-K (KS warps share one 16-row tile's K range; partial sums are
// added through shared memory). A CTA (8 warps) takes an item = (expert, 8/KS consecutive tiles). The token
// activations of a chunk are staged once per CTA in shared memory (cp.async, XOR-swizzled), the weights stream
// straight into registers.
#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 1
#define NSTAGE 2
#define CH 8
#define STAGE_MAX (CH * 4096)

template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

template <int MODE, int NT, int KS>
__device__ __noinline__ void cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot) {
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  const uint4* wpc = wp + ks * CPW * 32;
  constexpr int WR = (KS == 1) ? WRING : WRING2;
  uint4 wr[WR];
#pragma unroll
  for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);
  const uint4* spc = sp + ks * NGRP * 32;
  uint4 sq = ldg_stream(spc);
  const char* rd = sm + ks * NT * 1024 + g * 128;
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA's next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    uint4 sn;
    const bool more = (grp + 1 < NGRP);
    if (more) sn = ldg_stream(spc + (grp + 1) * 32);
    const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int ii = grp * 8 + c;
      const int sc2 = ii / CH;                   // stage (CH chunks)
      if ((c % CH) == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (sc2 + NSTAGE - 1 < CPW / CH) {
          char* dst = sm + ((sc2 + NSTAGE - 1) % NSTAGE) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (sc2 + NSTAGE - 1) + h) * 128);
          }
        }
        cp_commit();
      }
      uint4 bb[NT][2];
      const char* stg = rd + (sc2 % NSTAGE) * STAGE_BYTES + (c % CH) * SUB;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        bb[j][0] = lds128(stg + j * 1024 + off0);
        bb[j][1] = lds128(stg + j * 1024 + off1);
      }
      const uint4 wq = wr[c % WR];
      if (ii + WR < CPW) wr[c % WR] = ldg_stream(wpc + (ii + WR) * 32);
      const u32 q = sw[c >> 1];
      const int bi = 2 * (c & 1);
      u32 x0 = prmt(q, 0u, 0x4040u | ((u32)bi << 8) | (u32)bi);
      u32 x1 = prmt(q, 0u, 0x4040u | ((u32)(bi + 1) << 8) | (u32)(bi + 1));
      u32 sg = x0 * 16u + 0x76007600u;
      u32 sg8 = x1 * 16u + 0x76007600u;
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        u32 a0, a1, a2, a3;
        decode_word(w4[s], sg, sg8, a0, a1, a2, a3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = bb[j][s >> 1];
          const u32 b0 = (s & 1) ? bv.z : bv.x;
          const u32 b1 = (s & 1) ? bv.w : bv.y;
          if (s & 1) mma16816(acc2[j], a0, a1, a2, a3, b0, b1);
          else mma16816(acc[j], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    if (more) sq = sn;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks > 0) { __syncthreads(); return; }
#pragma unroll
    for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
    }
    __syncthreads();
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // the GEMM1 output is materialised in BF16 (gate and up) before SwiGLU, as in the baseline
          const float gt = bf2f(f2bf(acc[j][qq] * sc)), up = bf2f(f2bf(acc[j][2 + qq] * sc));
          const float v = silu(gt) * up;
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(v);
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        const u32 yb0 = f2bf(acc[j][qq] * sc), yb1 = f2bf(acc[j][2 + qq] * sc);
        const float y0 = bf2f(yb0) * n0, y1 = bf2f(yb1) * n1;
        float p = y0 * y0 + y1 * y1;
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}

template <int MODE, int KS, int NT>
__device__ __forceinline__ void run_pass(
    const uint4* wp, const uint4* sp, const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot) {
  constexpr int CPW = 64 / KS;
  constexpr int NSEG = KS * NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = tile jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
    const int us = tid + 256 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)row_tok[base + idx] : (long long)(base + idx);
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  cta_pass<MODE, NT, KS>(wp, sp, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot);
}

template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot) {
  const int tg0 = 32 * p;
  const int ptok = min(32, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (!USE_NT3 && nt == 3) nt = 4;
    if (nt == 1) {
      run_pass<MODE, KS, 1>(wp, sp, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot);
    } else if (nt == 2) {
      if constexpr (NTCAP >= 2)
        run_pass<MODE, KS, 2>(wp, sp, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot);
    } else if (nt == 3) {
      if constexpr (NTCAP >= 3 && USE_NT3)
        run_pass<MODE, KS, 3>(wp, sp, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot);
    } else {
      if constexpr (NTCAP >= 3)
        run_pass<MODE, KS, 4>(wp, sp, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bin,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int TPI = 8 / KS;
  const int ipe = NTILES / TPI;            // items per (expert, pass)
  const int tp = warp / KS, ks = warp % KS;
  const int ps = item / ipe;
  const int gi = item % ipe;
  // expert whose pass range contains ps: largest a with s_cp[a] <= ps
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  const int p = ps - s_info[a].cp;
  const int tau = gi * TPI + tp;
  const int e = local_start + s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  const uint4* wp = Wr + ((unsigned long long)e * NTILES + tau) * (64 * 32) + lane;
  const uint4* sp = Sr + ((unsigned long long)e * NTILES + tau) * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
#if KS_ALL
  if (KS == 1)
    one_pass<MODE, 1>(wp, sp, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot);
  else if (KS == 2)
    one_pass<MODE, 2>(wp, sp, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot);
  else
    one_pass<MODE, 4>(wp, sp, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot);
#else
  one_pass<MODE, 1>(wp, sp, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot);
#endif
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) are one work queue, item index g in
// [0, total1 + total2), phase-1 items first, handed out in increasing order by one global atomic counter. Every CTA
// (including its first item) takes its items from the queue, so nothing depends on how many CTAs are resident or in
// which order they start. Deadlock freedom: a phase-2 item waits only for phase-1 items, which have smaller numbers
// and so were handed out earlier, to CTAs that are running; a CTA only holds an item it can start without waiting for
// anything of a larger number (the item it works on is never larger than the one it took next).
extern "C" __global__ void __launch_bounds__(256, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, int local_start, int M) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  extern __shared__ __align__(16) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1 (+ n_act at 4)
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  if (tid == 0) s_next[0] = atomicAdd(counter, 1);       // first item of this CTA
  if (tid < 33) s_info[tid] = ginfo[tid];
  if (tid == 63) s_next[4] = meta[0];
  __syncthreads();
  const int n_act = s_next[4];
  for (int i = 33 + tid; i <= n_act; i += blockDim.x) s_info[i] = ginfo[i];
  if (n_act >= 33) __syncthreads();
  const int* row_tok = meta + META_POS + M * 8;
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (8 / KS1));
  const int total2 = npass_total * (256 / (8 / KS2));
  const int total = total1 + total2;
  int item = s_next[0];
  int par = 1;
  while (item < total) {
    int a = -1;
    if (item < total1)
      a = do_item<1>(item, KS1, W1, S1, x, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
                     smem_all, tid, lane, warp, counter, s_next + par);
    else
      do_item<2>(item - total1, KS2, W2, S2, inter, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + par);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, 8 / KS1);   // all of the CTA's stores to inter[] precede this
    item = s_next[par];
    par ^= 1;
  }
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int* pos = meta + META_POS;
  float wv[16];
  {
    const uint4* wp = (const uint4*)(nw + tid * 16);
    const uint4 a = wp[0], b = wp[1];
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int s = 0; s < 8; ++s) {
    const int r = pos[t * 8 + s];
    if (r >= 0) {
      // out += topk_weight * (y * (1 + w)) * rsqrt(mean((y * (1 + w))^2) + eps), y the BF16 GEMM2 output
      const float coef = tw[t * 8 + s] * rsqrtf(ss[r] * (1.f / 4096.f) + 1e-8f);
      const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
      const uint4 a = yp[0], b = yp[1];
      const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[2 * i] += coef * (bf2f(yr[i] & 0xffffu) * wv[2 * i]);
        acc[2 * i + 1] += coef * (bf2f(yr[i] >> 16) * wv[2 * i + 1]);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
"""
_md__MODS = {}
_md__SMS = {}
_md_SMEM_CTA = 2 * 8 * 4096 + 64 + 257 * 32
_md_ROUTE_SMEM = 96 * 1024
_md_M_MAX = _md_ROUTE_SMEM // 32
_md_MINB = {1: 2, 2: 2, 4: 2}

class _md__Mod:
    """The four kernels of one build, loaded from an NVRTC-compiled cubin."""

    def __init__(self, src, dev_index):
        major, minor = torch.cuda.get_device_capability(dev_index)
        cubin, _ = _cupy_compiler.compile_using_nvrtc(src, options=('--std=c++17',), arch=major * 10 + minor)
        with cupy.cuda.Device(dev_index):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fns = {}
            for n in ('route_kernel', 'fused_kernel', 'combine_kernel'):
                f = self.module.get_function(n)
                smem = _md_SMEM_CTA if n == 'fused_kernel' else _md_ROUTE_SMEM if n == 'route_kernel' else 0
                if smem:
                    err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                    if err != cu.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(f'cuFuncSetAttribute failed: {err}')
                self.fns[n] = f

    def get_function(self, name):
        return self.fns[name]

def _md__module(ntmax, dev_index):
    key = (dev_index, ntmax)
    m = _md__MODS.get(key)
    if m is None:
        prefix = '#define NTMAX_ %d\n#define MINB_ %d\n#define KS_ALL %d\n' % (ntmax, _md_MINB[ntmax], 1 if ntmax == 1 else 0)
        m = _md__Mod(prefix + _md_CUDA_SRC, dev_index)
        _md__MODS[key] = m
    return m

def _md__ntmax_for(M):
    return 1 if M <= 8 else 2 if M <= 16 else 4
_md_SB = (15, 12, 14, 13)
_md_MB = (8, 5, 11, 2)

def _md__scale_lut(device):
    lut = np.zeros(128, dtype=np.uint8)
    for b in range(128):
        if b >= 8:
            lut[b] = b + 16
        elif b == 0:
            lut[b] = 0
        else:
            v = float(b) * 2.0 ** 109
            f = struct.unpack('<I', struct.pack('<f', v))[0] >> 16
            d = f - 30208
            assert d >= 0 and d % 16 == 0 and (d // 16 < 256), (b, f)
            lut[b] = d // 16
    return torch.from_numpy(lut).to(device)

def _md__unpack_codes(w):
    lo = w & 15
    hi = w >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)

def _md__repack(w, sf, kind, lut):
    """w uint8 [E, R, K/2], sf uint8 view of e4m3 [E, R, K/16].
    Returns words int32 [E, T, 64, 32, 4] and scale bytes uint8 [E, T, 8, 32, 16]."""
    E, R, K2 = w.shape
    K = K2 * 2
    dev = w.device
    codes = _md__unpack_codes(w).view(E, R, K // 16, 16)
    mag = sf & 127
    neg = sf >> 7 != 0
    codes = torch.where((mag == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
    codes = codes ^ neg.unsqueeze(-1).to(torch.uint8) * 8
    codes = codes.view(E, R, K)
    smap = lut[mag.long()]
    if kind == 'w13':
        T = R // 16
        tau = torch.arange(T, device=dev)[:, None] * 8 + torch.arange(8, device=dev)[None, :]
        rowA = tau
        rowB = tau + R // 2
    else:
        T = R // 16
        tau = torch.arange(T, device=dev)[:, None] * 16 + torch.arange(8, device=dev)[None, :]
        rowA = tau
        rowB = tau + 8
    CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
    CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
    word = torch.zeros((E, T, 8, 64, 4, 4), dtype=torch.int32, device=dev)
    for p in range(4):
        src = CA if p % 2 == 0 else CB
        hi = p // 2
        for h in range(2):
            c = src[..., hi, h].to(torch.int32)
            word |= (c >> 3 & 1) << 16 * h + _md_SB[p]
            word |= (c & 7) << 16 * h + _md_MB[p] - 2
    out_w = word.permute(0, 1, 3, 2, 4, 5).contiguous()
    SA = smap[:, rowA.reshape(-1)].view(E, T, 8, 64, 4)
    SBb = smap[:, rowB.reshape(-1)].view(E, T, 8, 64, 4)
    sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 8, 8, 4, 2)
    out_s = sc.permute(0, 1, 3, 2, 5, 4, 6).contiguous()
    return (out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 8, 32, 16))

def _md__check_weights(w):
    E = w['w13'].shape[0]
    want = {'w13': ((E, 2 * _md_I, _md_H // 2), torch.uint8), 'w13_sf': ((E, 2 * _md_I, _md_H // 16), torch.float8_e4m3fn), 'w13_gs': ((E,), torch.float32), 'w2': ((E, _md_H, _md_I // 2), torch.uint8), 'w2_sf': ((E, _md_H, _md_I // 16), torch.float8_e4m3fn), 'w2_gs': ((E,), torch.float32), 'post_norm_w': ((_md_H,), torch.bfloat16)}
    dev = w['w13'].device
    for k, (shape, dt) in want.items():
        t = w[k]
        if tuple(t.shape) != shape or t.dtype != dt or (not t.is_cuda):
            raise ValueError(f'muse_moe_w4a16: weights[{k!r}] must be a CUDA {dt} tensor of shape {shape}, got {tuple(t.shape)} {t.dtype}')
        if t.device != dev:
            raise ValueError(f'muse_moe_w4a16: weights[{k!r}] is on {t.device}, expected every weight tensor on {dev}')
    if not 1 <= E <= 256:
        raise ValueError(f'muse_moe_w4a16: expected 1..256 experts, got {E}')
    for k in ('w13_sf', 'w2_sf'):
        if bool((w[k].view(torch.uint8) & 127 == 127).any()):
            raise ValueError(f'muse_moe_w4a16: weights[{k!r}] contains a NaN block scale')
    for k in ('w13_gs', 'w2_gs'):
        if not bool(torch.isfinite(w[k]).all()):
            raise ValueError(f'muse_moe_w4a16: weights[{k!r}] contains a non-finite global scale')

def _md_prepare(weights):
    _md__check_weights(weights)
    dev = weights['w13'].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    for nt in (1, 2, 4):
        _md__module(nt, didx)
    _md__SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    lut = _md__scale_lut(dev)
    n_e = weights['w13'].shape[0]
    st = {}
    for name, kind in (('w13', 'w13'), ('w2', 'w2')):
        ws, ss_ = ([], [])
        for e0 in range(0, n_e, 8):
            sl = slice(e0, min(e0 + 8, n_e))
            w = weights[name][sl]
            sf = weights[name + '_sf'][sl].view(torch.uint8)
            a, b = _md__repack(w, sf, kind, lut)
            ws.append(a)
            ss_.append(b)
        st[name + '_w'] = torch.cat(ws).contiguous()
        st[name + '_s'] = torch.cat(ss_).contiguous()
        st[name + '_gs'] = weights[name + '_gs'].float().contiguous()
        del ws, ss_
    st['nw'] = (weights['post_norm_w'].float() + 1.0).to(torch.bfloat16).contiguous()
    torch.cuda.synchronize()
    return st

def _md__launch(fn, grid, block, smem, stream_ptr, args):
    """Plain launch of one kernel on the given stream (cuLaunchKernel)."""
    vals, types = ([], [])
    for a in args:
        if isinstance(a, np.integer):
            vals.append(int(a))
            types.append(ctypes.c_int)
        else:
            vals.append(int(a))
            types.append(ctypes.c_void_p)
    err, = cu.cuLaunchKernel(cu.CUfunction(fn.ptr), grid, 1, 1, block, 1, 1, smem, cu.CUstream(stream_ptr), (tuple(vals), tuple(types)), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'cuLaunchKernel failed: {err}')

def _md__check_inputs(data, st):
    cfg = data['config']
    x, ids, tw = (data['hidden_states'], data['topk_ids'], data['topk_weights'])
    if x.dim() != 2 or x.shape[1] != _md_H or x.dtype != torch.bfloat16 or (not x.is_cuda):
        raise ValueError(f'muse_moe_w4a16: hidden_states must be a CUDA bfloat16 [M, {_md_H}] tensor')
    M = x.shape[0]
    if tuple(ids.shape) != (M, 8) or ids.dtype != torch.int32:
        raise ValueError('muse_moe_w4a16: topk_ids must be int32 [M, 8] (top_k = 8)')
    if tuple(tw.shape) != (M, 8) or tw.dtype != torch.float32:
        raise ValueError('muse_moe_w4a16: topk_weights must be float32 [M, 8]')
    dev = st['w13_w'].device
    if x.device != dev or ids.device != dev or tw.device != dev:
        raise ValueError(f"muse_moe_w4a16: hidden_states, topk_ids and topk_weights must be on the weights' device {dev}, got {x.device}, {ids.device}, {tw.device}")
    if M > _md_M_MAX:
        raise ValueError(f'muse_moe_w4a16: batch size {M} exceeds the supported maximum of {_md_M_MAX} tokens')
    if cfg.get('top_k', 8) != 8 or cfg.get('d_hidden', _md_H) != _md_H or cfg.get('d_expert', _md_I) != _md_I:
        raise ValueError('muse_moe_w4a16: only top_k = 8, d_hidden = d_expert = 4096 are supported')
    ls, lc = (int(cfg['local_start']), int(cfg['local_count']))
    n_exp = st['w13_gs'].shape[0]
    if not (0 <= lc <= 256 and ls >= 0 and (ls + lc <= n_exp)):
        raise ValueError(f'muse_moe_w4a16: local experts [{ls}, {ls + lc}) outside the {n_exp} prepared experts (at most 256 local)')
    return (M, ls, lc)

def _md_kernel_fn(data, st):
    M, ls, lc = _md__check_inputs(data, st)
    x = data['hidden_states']
    ids = data['topk_ids']
    tw = data['topk_weights']
    dev = x.device
    if M == 0:
        return torch.zeros((0, _md_H), dtype=torch.bfloat16, device=dev)
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _md__module(_md__ntmax_for(M), didx)
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty(P, dtype=torch.float32, device=dev)
    inter = torch.empty((P, _md_I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, _md_H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, _md_H), dtype=torch.bfloat16, device=dev)
    x = x.contiguous()
    ids = ids.contiguous()
    tw = tw.contiguous()
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    if didx not in _md__SMS:
        _md__SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    grid = _md__SMS[didx] * _md_MINB[_md__ntmax_for(M)]
    with torch.cuda.device(dev):
        _md__launch(mod.get_function('route_kernel'), 1, 1024, 4 * P, sp, (ids.data_ptr(), i32(M), i32(ls), i32(lc), meta.data_ptr(), ss.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr()))
        _md__launch(mod.get_function('fused_kernel'), grid, 256, _md_SMEM_CTA, sp, (st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(), st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr(), i32(ls), i32(M)))
        _md__launch(mod.get_function('combine_kernel'), M, 256, 0, sp, (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M)))
    return out


# ======================================================================
# wg_moe_s (size-class wgmma NVFP4 MoE)
# ======================================================================
import os, sys
import numpy as np
import torch
import cupy
from cupy.cuda import compiler as _cc
from cupy.cuda import function as _cf
from cuda.bindings import driver as cu
_wg_H = _wg_I = 4096
_wg_NS = 7

def _wg__wgmma_asm():
    out = ''
    for n in (256, 128, 64, 32):
        R = n // 2
        outs = ','.join((f'%{i}' for i in range(R)))
        cons = ', '.join((f'"+f"(d[{i}])' for i in range(R)))
        out += f'\n__device__ __forceinline__ void wgmma{n}(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {{\n  int one = 1;\n  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{R + 5}, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{R},%{R + 1},%{R + 2},%{R + 3}}}, %{R + 4}, p, 1, 1, 0;\\n}}\\n"\n    : {cons}\n    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(one));\n}}\n'
    out += """
template <int TN> __device__ __forceinline__ void wgmma_n(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {
  if constexpr (TN == 256) wgmma256(d, a0, a1, a2, a3, desc);
  else if constexpr (TN == 128) wgmma128(d, a0, a1, a2, a3, desc);
  else if constexpr (TN == 64) wgmma64(d, a0, a1, a2, a3, desc);
  else wgmma32(d, a0, a1, a2, a3, desc);
}
"""
    return out

def _wg_small__wgmma_asm():
    out = ''
    for n in (256, 128, 64, 32, 16, 8):
        R = n // 2
        outs = ','.join((f'%{i}' for i in range(R)))
        cons = ', '.join((f'"+f"(d[{i}])' for i in range(R)))
        out += f'\n__device__ __forceinline__ void wgmma{n}(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {{\n  int one = 1;\n  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{R + 5}, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{R},%{R + 1},%{R + 2},%{R + 3}}}, %{R + 4}, p, 1, 1, 0;\\n}}\\n"\n    : {cons}\n    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(one));\n}}\n'
    out += """
template <int TN> __device__ __forceinline__ void wgmma_n(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {
  if constexpr (TN == 256) wgmma256(d, a0, a1, a2, a3, desc);
  else if constexpr (TN == 128) wgmma128(d, a0, a1, a2, a3, desc);
  else if constexpr (TN == 64) wgmma64(d, a0, a1, a2, a3, desc);
  else if constexpr (TN == 32) wgmma32(d, a0, a1, a2, a3, desc);
  else if constexpr (TN == 16) wgmma16(d, a0, a1, a2, a3, desc);
  else wgmma8(d, a0, a1, a2, a3, desc);
}
"""
    return out

_wg_SRC = '\ntypedef unsigned int u32; typedef unsigned short u16; typedef unsigned long long u64;\n#define MSK_ALL 0x81C081C0u\n#define MSK_MAG 0x01C001C0u\n#define MSK_SGN 0x80008000u\n#define NS %NS%\n#define STG 26624   // B: 2 k-blocks of a TN <= 32 tile fit one stage (26 KB)\n#define META_INFO 8\n#define LC_MAX 256\n#define META_DONE (8 + (LC_MAX + 1) * 8)\n#define META_POS (META_DONE + LC_MAX + 8)\nstruct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };\nstruct __align__(64) CUtensorMap { unsigned long long opaque[16]; };\n__device__ __forceinline__ void mbar_expect_tx(unsigned int a, unsigned int bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory"); }\n__device__ __forceinline__ void tma_2d(const CUtensorMap* map, unsigned int dst, unsigned int bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"\n    :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory"); }\n__device__ __forceinline__ void tma_3d(const CUtensorMap* map, unsigned int dst, unsigned int bar, int c0, int c1, int c2) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"\n    :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory"); }\n\n__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n__device__ __forceinline__ u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }\n__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }\n__device__ __forceinline__ u32 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r; }\n__device__ __forceinline__ void cp_async_cg(u32 d, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory"); }\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {\n  uint4 v; asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }\n__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {\n  uint2 v; asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }\n__device__ __forceinline__ uint4 lds128(u32 a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; }\n__device__ __forceinline__ uint2 lds64(u32 a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }\n// L8 word bits: _wg_L8_POS in _wg__repack_nat; retain the native A-register/scale order.\n__device__ __forceinline__ void decode_word(u32 W, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {\n  u32 r0 = W & MSK_ALL;\n  const u32 w10 = __funnelshift_l(W, W, 10);\n  u32 r1 = w10 & MSK_ALL;\n  u32 r2 = (w10 * 8u) & MSK_ALL;   // == rotl(W,13) & MSK_ALL: every MSK_ALL bit is >= 3\n  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;\n  a0 = hmul2(r0, sg); a1 = hmul2(r1, sg8); a2 = hmul2(r2, sg); a3 = hmul2(r3, sg8);\n}\n__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 s) {   // a * {s.lo, s.lo} (ptxas: HMUL2 ... s.H0_H0)\n  u32 d; asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s)); return d; }\n__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 s) {   // a * {s.hi, s.hi} (ptxas: HMUL2 ... s.H1_H1)\n  u32 d; asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s)); return d; }\n__device__ __forceinline__ u32 sg_pair(u32 q, u32 c) {   // (q & 0x0FF00FF0) | c in one LOP3 (c in a register)\n  u32 d; asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;" : "=r"(d) : "r"(q), "r"(c)); return d; }\n__device__ __forceinline__ void decode_word_h(u32 W, u32 sg, u32& a0, u32& a1, u32& a2, u32& a3) {\n  u32 r0 = W & MSK_ALL;\n  const u32 w10 = __funnelshift_l(W, W, 10);\n  u32 r1 = w10 & MSK_ALL;\n  u32 r2 = (w10 * 8u) & MSK_ALL;   // == rotl(W,13) & MSK_ALL: every MSK_ALL bit is >= 3\n  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;\n  a0 = hmul2_lo(r0, sg); a1 = hmul2_hi(r1, sg); a2 = hmul2_lo(r2, sg); a3 = hmul2_hi(r3, sg);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n__device__ __forceinline__ u64 make_desc(u32 saddr) {\n  return (u64)((saddr & 0x3FFFFu) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62);\n}\n%WGMMA%\n__device__ __forceinline__ float rcp_approx(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }\n__device__ __forceinline__ float silu(float x) { return x * rcp_approx(1.f + __expf(-x)); }\n\nstruct Meta { int e, j, cnt, base, tok0, tn; float sc; };\nstruct Ctx {\n  const uint4* Wr; const uint2* Sr; const char* bsrc; char* outp; const u16* nw; float* ss; const int* row_tok;\n  int local_start, n_act, total; u32 sbase, bars; const ActInfo* s_info; const int* s_pref;\n  int* queue; int* work_item;\n  const CUtensorMap* tmW; const CUtensorMap* tmS;\n  const CUtensorMap *tb8, *tb16, *tb32, *tb64, *tb128;\n};\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(u32 a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }\n__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {\n  asm volatile("{\\n.reg .pred P1;\\nLAB_WAIT:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@P1 bra DONE;\\nbra LAB_WAIT;\\nDONE:\\n}" :: "r"(a), "r"(par) : "memory"); }\n__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }\n__device__ __forceinline__ void cp_arrive_noinc(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(a) : "memory"); }\n__device__ __forceinline__ void bar_wg(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }\n\n// MODE 1: B = gathered x rows (row_tok), weights w13 (512 tiles/expert), out inter\n// MODE 2: B = inter rows (sorted), weights w2 (256 tiles/expert), out y + ss\n// Actual token tile width, rounded up to 8/16/32/64/128 from the device remainder.\ntemplate <int MODE>\n__device__ __forceinline__ Meta mkm(const Ctx& c, int item) {\n  constexpr int NJ = (MODE == 1 ? 512 : 256) / 16;\n  Meta m;\n  const int tt = item / NJ; m.j = item - tt * NJ;\n  int lo = 0, hi = c.n_act - 1;\n  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (c.s_pref[mid] <= tt) lo = mid; else hi = mid - 1; }\n  const int a = lo;\n  m.cnt = c.s_info[a].cnt; m.base = c.s_info[a].base;\n  m.e = c.local_start + c.s_info[a].e;\n  m.tok0 = (tt - c.s_pref[a]) * 128;\n  const int rem = m.cnt - m.tok0;\n  m.tn = rem > 64 ? 128 : (rem > 32 ? 64 : (rem > 16 ? 32 : (rem > 8 ? 16 : 8)));\n  m.sc = MODE == 1 ? c.s_info[a].sc1 : c.s_info[a].sc2;\n  return m;\n}\n\n// producer warpgroup (128 threads): streams (B rows + weight tile + scales) stages into the ring for every item of this CTA\ntemplate <int MODE>\n__device__ __forceinline__ void producer(const Ctx& c) {\n  constexpr int NTILES = MODE == 1 ? 512 : 256;\n  constexpr int NJ = NTILES / 16;\n  const int p = threadIdx.x - 256, lane = p & 31, pw = p >> 5;\n  const int q = p & 7, r0 = p >> 3;\n  const u32 full0 = c.bars, empty0 = c.bars + NS * 8;\n  // A one-item mailbox is independent of the existing data-stage ring.\n  // Each of the eight consumer warps acknowledges copying its item ID.\n  const u32 work_ready = c.bars + NS * 16, work_empty = work_ready + 8;\n  u32 work_phase = 0;\n  u32 stage = 0, phase = 0;\n  for (;;) {\n    mbar_wait(work_empty, work_phase ^ 1);\n    if (p == 0) *c.work_item = atomicAdd(c.queue, 1);\n    bar_wg(3);\n    const int item = *c.work_item;\n    // All producer threads must capture the ID before consumers can release\n    // the mailbox. Only the producer leader publishes or reserves work.\n    bar_wg(3);\n    if (p == 0) mbar_arrive(work_ready);\n    if (item >= c.total) break;  // publish the same termination ID to consumers\n    work_phase ^= 1;\n    const Meta m = mkm<MODE>(c, item);\n    u32 boff[8];\n#pragma unroll\n    for (int u = 0; u < 8; ++u) {\n      if (r0 + 16 * u < m.tn) {\n        int idx = m.tok0 + r0 + 16 * u; idx = idx < m.cnt ? idx : m.cnt - 1;\n        const long long row = MODE == 1 ? (long long)c.row_tok[m.base + idx] : (long long)(m.base + idx);\n        boff[u] = (u32)(row * 8192 + q * 16);\n      } else boff[u] = 0;\n    }\n    const unsigned long long tb = (unsigned long long)m.e * NTILES + m.j * 16;\n    const char* wsrc = (const char*)(c.Wr + (tb + pw) * (64 * 32) + lane);   // logical warp pw (+4 for wi=1), +8 tiles for second half\n    const char* ssrc = (const char*)c.Sr + (tb + ((p & 63) >> 2)) * (64 * 8 * 8) + (p & 3) * 16;\n    const u32 bdst = (u32)(r0 * 128 + ((q ^ (r0 & 7)) << 4));\n    const u32 wdst = (u32)(pw * 512 + lane * 16);\n    const bool k2b = m.tn <= 32;   // two k-blocks per stage for small token tiles\n    const int nst = k2b ? 32 : 64;\n    for (int kc = 0; kc < nst; ++kc) {\n      mbar_wait(empty0 + stage * 8, phase ^ 1);\n      const u32 st = c.sbase + stage * STG;\n      // token rows of the tile are contiguous (k1: expert-sorted copy from xnorm_scatter; k2: inter rows): one box per k-block\n      if (p == 0) {\n        const CUtensorMap* bm = m.tn == 128 ? c.tb128 : (m.tn == 64 ? c.tb64 : (m.tn == 32 ? c.tb32 : (m.tn == 16 ? c.tb16 : c.tb8)));\n        if (k2b) {\n          mbar_expect_tx(full0 + stage * 8, 2u * (9216u + (u32)m.tn * 128u));\n#pragma unroll\n          for (int kb = 0; kb < 2; ++kb) {\n            tma_2d(bm, st + kb * m.tn * 128, full0 + stage * 8, (2 * kc + kb) * 64, m.base + m.tok0);\n            tma_3d(c.tmW, st + 8192 + kb * 8192, full0 + stage * 8, 0, 2 * kc + kb, (int)tb);\n            tma_3d(c.tmS, st + 24576 + kb * 1024, full0 + stage * 8, 0, 2 * kc + kb, (int)tb);\n          }\n        } else {\n          mbar_expect_tx(full0 + stage * 8, 9216u + (u32)m.tn * 128u);\n          tma_2d(bm, st, full0 + stage * 8, kc * 64, m.base + m.tok0);\n          tma_3d(c.tmW, st + 16384, full0 + stage * 8, 0, kc, (int)tb);\n          tma_3d(c.tmS, st + 16384 + 8192, full0 + stage * 8, 0, kc, (int)tb);\n        }\n      }\n      cp_arrive_noinc(full0 + stage * 8);\n      if (++stage == NS) { stage = 0; phase ^= 1; }\n    }\n  }\n}\n\ntemplate <int MODE>\n__device__ __forceinline__ void issue_item(const Ctx& c, const Meta& m, u32& stage, u32& phase) {\n  constexpr int NTILES = MODE == 1 ? 512 : 256;\n  const int p = threadIdx.x - 256, lane = p & 31, pw = p >> 5;\n  const int q = p & 7, r0 = p >> 3;\n  const u32 full0 = c.bars, empty0 = c.bars + NS * 8;\n    u32 boff[8];\n#pragma unroll\n    for (int u = 0; u < 8; ++u) {\n      if (r0 + 16 * u < m.tn) {\n        int idx = m.tok0 + r0 + 16 * u; idx = idx < m.cnt ? idx : m.cnt - 1;\n        const long long row = MODE == 1 ? (long long)c.row_tok[m.base + idx] : (long long)(m.base + idx);\n        boff[u] = (u32)(row * 8192 + q * 16);\n      } else boff[u] = 0;\n    }\n    const unsigned long long tb = (unsigned long long)m.e * NTILES + m.j * 16;\n    const char* wsrc = (const char*)(c.Wr + (tb + pw) * (64 * 32) + lane);   // logical warp pw (+4 for wi=1), +8 tiles for second half\n    const char* ssrc = (const char*)c.Sr + (tb + ((p & 63) >> 2)) * (64 * 8 * 8) + (p & 3) * 16;\n    const u32 bdst = (u32)(r0 * 128 + ((q ^ (r0 & 7)) << 4));\n    const u32 wdst = (u32)(pw * 512 + lane * 16);\n    const bool k2b = m.tn <= 32;   // two k-blocks per stage for small token tiles\n    const int nst = k2b ? 32 : 64;\n    for (int kc = 0; kc < nst; ++kc) {\n      mbar_wait(empty0 + stage * 8, phase ^ 1);\n      const u32 st = c.sbase + stage * STG;\n      // token rows of the tile are contiguous (k1: expert-sorted copy from xnorm_scatter; k2: inter rows): one box per k-block\n      if (p == 0) {\n        const CUtensorMap* bm = m.tn == 128 ? c.tb128 : (m.tn == 64 ? c.tb64 : (m.tn == 32 ? c.tb32 : (m.tn == 16 ? c.tb16 : c.tb8)));\n        if (k2b) {\n          mbar_expect_tx(full0 + stage * 8, 2u * (9216u + (u32)m.tn * 128u));\n#pragma unroll\n          for (int kb = 0; kb < 2; ++kb) {\n            tma_2d(bm, st + kb * m.tn * 128, full0 + stage * 8, (2 * kc + kb) * 64, m.base + m.tok0);\n            tma_3d(c.tmW, st + 8192 + kb * 8192, full0 + stage * 8, 0, 2 * kc + kb, (int)tb);\n            tma_3d(c.tmS, st + 24576 + kb * 1024, full0 + stage * 8, 0, 2 * kc + kb, (int)tb);\n          }\n        } else {\n          mbar_expect_tx(full0 + stage * 8, 9216u + (u32)m.tn * 128u);\n          tma_2d(bm, st, full0 + stage * 8, kc * 64, m.base + m.tok0);\n          tma_3d(c.tmW, st + 16384, full0 + stage * 8, 0, kc, (int)tb);\n          tma_3d(c.tmS, st + 16384 + 8192, full0 + stage * 8, 0, kc, (int)tb);\n        }\n      }\n      cp_arrive_noinc(full0 + stage * 8);\n      if (++stage == NS) { stage = 0; phase ^= 1; }\n    }\n}\n\n#define FZ_C2(cc, base_) Ctx cc = base_; cc.Wr = W2; cc.Sr = S2; cc.bsrc = inter; cc.outp = y; cc.total = total2;   cc.tmW = tmW2; cc.tmS = tmS2; cc.tb8 = ib8; cc.tb16 = ib16; cc.tb32 = ib32; cc.tb64 = ib64; cc.tb128 = ib128;\n__device__ __forceinline__ void producer_fz(const Ctx& c1, const int total2, const int* done,\n    const uint4* W2, const uint2* S2, const char* inter, char* y,\n    const CUtensorMap* tmW2, const CUtensorMap* tmS2, const CUtensorMap* ib8, const CUtensorMap* ib16, const CUtensorMap* ib32,\n    const CUtensorMap* ib64, const CUtensorMap* ib128) {\n  const int p = threadIdx.x - 256;\n  const u32 work_ready = c1.bars + NS * 16, work_empty = work_ready + 8;\n  u32 work_phase = 0;\n  u32 stage = 0, phase = 0;\n  const int total = c1.total + total2;\n  for (;;) {\n    mbar_wait(work_empty, work_phase ^ 1);\n    if (p == 0) *c1.work_item = atomicAdd(c1.queue, 1);\n    bar_wg(3);\n    const int item = *c1.work_item;\n    bar_wg(3);\n    if (p == 0) mbar_arrive(work_ready);\n    if (item >= total) break;  // publish the same termination ID to consumers\n    work_phase ^= 1;\n    if (item < c1.total) {\n      const Meta m = mkm<1>(c1, item);\n      issue_item<1>(c1, m, stage, phase);\n    } else {\n      const int it2 = item - c1.total;\n      FZ_C2(c2, c1)\n      const Meta m = mkm<2>(c2, it2);\n      if (p == 0) {\n        // k2 reads this token tile\'s inter rows: wait for all 64 k1 epilogue halves of the tile\n        const int* dp = done + it2 / 16;\n        int v;\n        for (;;) {\n          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(dp) : "memory");\n          if (v >= 64) break;\n          __nanosleep(64);\n        }\n        asm volatile("fence.proxy.async.global;" ::: "memory");   // generic inter stores -> async-proxy TMA reads\n      }\n      issue_item<2>(c2, m, stage, phase);\n    }\n  }\n}\n\ntemplate <int MODE, int TN>\n__device__ __forceinline__ void consume_tile(const Ctx& c, const Meta& m, u32& stage, u32& phase) {\n  constexpr int NA = TN / 2;\n  extern __shared__ char smem_raw[];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, w4 = warp & 3;\n  const int g = (lane >> 2), t = lane & 3, ptid = tid & 127;\n  const u32 full0 = c.bars, empty0 = c.bars + NS * 8;\n  const int j = m.j, cnt_e = m.cnt, base = m.base, tok0 = m.tok0;\n  const int wt0 = m.j * 16 + (wg * 2 + 0) * 4 + w4, wt1 = wt0 + 4;\n  const float sc = m.sc;\n  float acc0[NA], acc1[NA];\n#pragma unroll\n  for (int i = 0; i < NA; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }\n  u32 af[2][2][4];\n  const u32 rw0 = (8 * wg + w4) * 512 + lane * 16, rw1 = rw0 + 4 * 512, rs0 = (8 * wg + w4) * 64 + g * 8, rs1 = rs0 + 4 * 64;\n  u32 prev = 0;\n  constexpr int KPS = TN <= 32 ? 2 : 1;   // k-blocks per stage (producer: same rule)\n  for (int kc = 0; kc < 64 / KPS; ++kc) {\n    mbar_wait(full0 + stage * 8, phase);   // TMA data: the mbarrier acquire makes it visible (no proxy fence)\n    const u32 stg = c.sbase + stage * STG;\n#pragma unroll\n    for (int kb = 0; kb < KPS; ++kb) {\n    const u32 dlo = (((stg + (KPS == 2 ? kb * TN * 128 : 0)) & 0x3FFFFu) >> 4) | 0x10000u;   // B descriptor low word\n    const u32 wst = KPS == 2 ? stg + 8192 + kb * 8192 : stg + 16384;\n    const u32 sst = KPS == 2 ? stg + 24576 + kb * 1024 : stg + 16384 + 8192;\n    const uint4 W0 = lds128(wst + rw0), W1 = lds128(wst + rw1);\n    const uint2 S0 = lds64(sst + rs0), S1 = lds64(sst + rs1);\n    const u32 sw0[2] = {S0.x, S0.y}, sw1[2] = {S1.x, S1.y};\n    const u32 ww0[4] = {W0.x, W0.y, W0.z, W0.w};\n    const u32 ww1[4] = {W1.x, W1.y, W1.z, W1.w};\n#pragma unroll\n    for (int s = 0; s < 4; ++s) {\n      const u32 q0 = sw0[s >> 1], q1 = sw1[s >> 1];\n      // B: bit-permuted scale bytes (_sdn_permute): rows A/B of step s as one bf16x2 (A low, B high), x 2^-12\n      const u32 g0 = sg_pair((s & 1) ? __funnelshift_l(q0, q0, 8) : q0, 0x70007000u);\n      const u32 g1 = sg_pair((s & 1) ? __funnelshift_l(q1, q1, 8) : q1, 0x70007000u);\n      decode_word_h(ww0[s], g0, af[s & 1][0][0], af[s & 1][0][1], af[s & 1][0][2], af[s & 1][0][3]);\n      decode_word_h(ww1[s], g1, af[s & 1][1][0], af[s & 1][1][1], af[s & 1][1][2], af[s & 1][1][3]);\n      wg_fence();\n      const u64 desc = ((u64)0x40000040u << 32) | (u64)(dlo + 2u * (u32)s);   // == make_desc(stg + s * 32)\n      wgmma_n<TN>(acc0, af[s & 1][0][0], af[s & 1][0][1], af[s & 1][0][2], af[s & 1][0][3], desc);\n      wgmma_n<TN>(acc1, af[s & 1][1][0], af[s & 1][1][1], af[s & 1][1][2], af[s & 1][1][3], desc);\n      wg_commit();\n      wg_wait<1>();\n      if (s == 0 && kb == 0 && kc > 0 && lane == 0) mbar_arrive(empty0 + prev * 8);   // stage kc-1 fully retired\n    }\n    }\n    prev = stage;\n    if (++stage == NS) { stage = 0; phase ^= 1; }\n  }\n  wg_wait<0>();\n  if (lane == 0) mbar_arrive(empty0 + prev * 8);\n#pragma unroll\n  for (int i = 0; i < NA; ++i) { asm volatile("" : "+f"(acc0[i]) :: "memory"); asm volatile("" : "+f"(acc1[i]) :: "memory"); }\n  // epilogue: per-WG 16 KB staging buffer (128 B swizzled rows), WG-local named barrier, 16-byte coalesced stores\n  char* sa = smem_raw + (c.sbase - smem_u32(smem_raw)) + NS * STG + wg * 16384;\n  if (MODE == 1) {\n    u16* inter = (u16*)c.outp;\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) {\n      const float* ac = mt ? acc1 : acc0;\n      const int lw = mt * 4 + w4;\n#pragma unroll\n      for (int jj = 0; jj < TN / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const float gt = bf2f(f2bf(ac[4 * jj + qq] * sc)), up = bf2f(f2bf(ac[4 * jj + 2 + qq] * sc));\n          *(u16*)(sa + rl * 128 + ((lw ^ (rl & 7)) << 4) + g * 2) = (u16)f2bf(silu(gt) * up);\n        }\n      }\n    }\n    bar_wg(1 + wg);\n#pragma unroll\n    for (int i = 0; i < (TN + 15) / 16; ++i) {\n      const int v = ptid + 128 * i, row = v >> 3, cc = v & 7;\n      if (row < TN && tok0 + row < cnt_e) {\n        const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));\n        *(uint4*)(inter + (long long)(base + tok0 + row) * 4096 + 128 * j + wg * 64 + cc * 8) = d;\n      }\n    }\n    bar_wg(1 + wg);\n  } else {\n    u16* y = (u16*)c.outp;\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) {\n      const float* ac = mt ? acc1 : acc0;\n      const int wt = mt ? wt1 : wt0;\n      // Norm is reduced by combine_fusednorm from these materialized BF16 y values.\n      const int c0 = w4 * 2;\n#pragma unroll\n      for (int jj = 0; jj < TN / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const u32 yb0 = f2bf(ac[4 * jj + qq] * sc), yb1 = f2bf(ac[4 * jj + 2 + qq] * sc);\n          *(u16*)(sa + rl * 128 + ((c0 ^ (rl & 7)) << 4) + g * 2) = (u16)yb0;\n          *(u16*)(sa + rl * 128 + (((c0 + 1) ^ (rl & 7)) << 4) + g * 2) = (u16)yb1;\n        }\n      }\n      bar_wg(1 + wg);\n#pragma unroll\n      for (int i = 0; i < (TN + 15) / 16; ++i) {\n        const int v = ptid + 128 * i, row = v >> 3, cc = v & 7;\n        if (row < TN && tok0 + row < cnt_e) {\n          const int tl = cc >> 1;\n          const int gcol = 16 * (j * 16 + (wg * 2 + mt) * 4 + tl) + (cc & 1) * 8;\n          const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));\n          *(uint4*)(y + (long long)(base + tok0 + row) * 4096 + gcol) = d;\n        }\n      }\n      bar_wg(1 + wg);\n    }\n  }\n}\n\ntemplate <int TN>\n__device__ __forceinline__ void consume_tile_fz(const Ctx& c, char* outp_, const Meta& m, u32& stage, u32& phase, const int mode) {\n  constexpr int NA = TN / 2;\n  extern __shared__ char smem_raw[];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, w4 = warp & 3;\n  const int g = (lane >> 2), t = lane & 3, ptid = tid & 127;\n  const u32 full0 = c.bars, empty0 = c.bars + NS * 8;\n  const int j = m.j, cnt_e = m.cnt, base = m.base, tok0 = m.tok0;\n  const int wt0 = m.j * 16 + (wg * 2 + 0) * 4 + w4, wt1 = wt0 + 4;\n  const float sc = m.sc;\n  float acc0[NA], acc1[NA];\n#pragma unroll\n  for (int i = 0; i < NA; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }\n  u32 af[2][2][4];\n  const u32 rw0 = (8 * wg + w4) * 512 + lane * 16, rw1 = rw0 + 4 * 512, rs0 = (8 * wg + w4) * 64 + g * 8, rs1 = rs0 + 4 * 64;\n  u32 prev = 0;\n  constexpr int KPS = TN <= 32 ? 2 : 1;   // k-blocks per stage (producer: same rule)\n  for (int kc = 0; kc < 64 / KPS; ++kc) {\n    mbar_wait(full0 + stage * 8, phase);   // TMA data: the mbarrier acquire makes it visible (no proxy fence)\n    const u32 stg = c.sbase + stage * STG;\n#pragma unroll\n    for (int kb = 0; kb < KPS; ++kb) {\n    const u32 dlo = (((stg + (KPS == 2 ? kb * TN * 128 : 0)) & 0x3FFFFu) >> 4) | 0x10000u;   // B descriptor low word\n    const u32 wst = KPS == 2 ? stg + 8192 + kb * 8192 : stg + 16384;\n    const u32 sst = KPS == 2 ? stg + 24576 + kb * 1024 : stg + 16384 + 8192;\n    const uint4 W0 = lds128(wst + rw0), W1 = lds128(wst + rw1);\n    const uint2 S0 = lds64(sst + rs0), S1 = lds64(sst + rs1);\n    const u32 sw0[2] = {S0.x, S0.y}, sw1[2] = {S1.x, S1.y};\n    const u32 ww0[4] = {W0.x, W0.y, W0.z, W0.w};\n    const u32 ww1[4] = {W1.x, W1.y, W1.z, W1.w};\n#pragma unroll\n    for (int s = 0; s < 4; ++s) {\n      const u32 q0 = sw0[s >> 1], q1 = sw1[s >> 1];\n      // B: bit-permuted scale bytes (_sdn_permute): rows A/B of step s as one bf16x2 (A low, B high), x 2^-12\n      const u32 g0 = sg_pair((s & 1) ? __funnelshift_l(q0, q0, 8) : q0, 0x70007000u);\n      const u32 g1 = sg_pair((s & 1) ? __funnelshift_l(q1, q1, 8) : q1, 0x70007000u);\n      decode_word_h(ww0[s], g0, af[s & 1][0][0], af[s & 1][0][1], af[s & 1][0][2], af[s & 1][0][3]);\n      decode_word_h(ww1[s], g1, af[s & 1][1][0], af[s & 1][1][1], af[s & 1][1][2], af[s & 1][1][3]);\n      wg_fence();\n      const u64 desc = ((u64)0x40000040u << 32) | (u64)(dlo + 2u * (u32)s);   // == make_desc(stg + s * 32)\n      wgmma_n<TN>(acc0, af[s & 1][0][0], af[s & 1][0][1], af[s & 1][0][2], af[s & 1][0][3], desc);\n      wgmma_n<TN>(acc1, af[s & 1][1][0], af[s & 1][1][1], af[s & 1][1][2], af[s & 1][1][3], desc);\n      wg_commit();\n      wg_wait<1>();\n      if (s == 0 && kb == 0 && kc > 0 && lane == 0) mbar_arrive(empty0 + prev * 8);   // stage kc-1 fully retired\n    }\n    }\n    prev = stage;\n    if (++stage == NS) { stage = 0; phase ^= 1; }\n  }\n  wg_wait<0>();\n  if (lane == 0) mbar_arrive(empty0 + prev * 8);\n#pragma unroll\n  for (int i = 0; i < NA; ++i) { asm volatile("" : "+f"(acc0[i]) :: "memory"); asm volatile("" : "+f"(acc1[i]) :: "memory"); }\n  // epilogue: per-WG 16 KB staging buffer (128 B swizzled rows), WG-local named barrier, 16-byte coalesced stores\n  char* sa = smem_raw + (c.sbase - smem_u32(smem_raw)) + NS * STG + wg * 16384;\n  if (mode == 1) {\n    u16* inter = (u16*)outp_;\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) {\n      const float* ac = mt ? acc1 : acc0;\n      const int lw = mt * 4 + w4;\n#pragma unroll\n      for (int jj = 0; jj < TN / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const float gt = bf2f(f2bf(ac[4 * jj + qq] * sc)), up = bf2f(f2bf(ac[4 * jj + 2 + qq] * sc));\n          *(u16*)(sa + rl * 128 + ((lw ^ (rl & 7)) << 4) + g * 2) = (u16)f2bf(silu(gt) * up);\n        }\n      }\n    }\n    bar_wg(1 + wg);\n#pragma unroll\n    for (int i = 0; i < (TN + 15) / 16; ++i) {\n      const int v = ptid + 128 * i, row = v >> 3, cc = v & 7;\n      if (row < TN && tok0 + row < cnt_e) {\n        const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));\n        *(uint4*)(inter + (long long)(base + tok0 + row) * 4096 + 128 * j + wg * 64 + cc * 8) = d;\n      }\n    }\n    bar_wg(1 + wg);\n  } else {\n    u16* y = (u16*)outp_;\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) {\n      const float* ac = mt ? acc1 : acc0;\n      const int wt = mt ? wt1 : wt0;\n      // Norm is reduced by combine_fusednorm from these materialized BF16 y values.\n      const int c0 = w4 * 2;\n#pragma unroll\n      for (int jj = 0; jj < TN / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const u32 yb0 = f2bf(ac[4 * jj + qq] * sc), yb1 = f2bf(ac[4 * jj + 2 + qq] * sc);\n          *(u16*)(sa + rl * 128 + ((c0 ^ (rl & 7)) << 4) + g * 2) = (u16)yb0;\n          *(u16*)(sa + rl * 128 + (((c0 + 1) ^ (rl & 7)) << 4) + g * 2) = (u16)yb1;\n        }\n      }\n      bar_wg(1 + wg);\n#pragma unroll\n      for (int i = 0; i < (TN + 15) / 16; ++i) {\n        const int v = ptid + 128 * i, row = v >> 3, cc = v & 7;\n        if (row < TN && tok0 + row < cnt_e) {\n          const int tl = cc >> 1;\n          const int gcol = 16 * (j * 16 + (wg * 2 + mt) * 4 + tl) + (cc & 1) * 8;\n          const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));\n          *(uint4*)(y + (long long)(base + tok0 + row) * 4096 + gcol) = d;\n        }\n      }\n      bar_wg(1 + wg);\n    }\n  }\n}\n\ntemplate <int MODE>\n__device__ __forceinline__ void run(const uint4* __restrict__ Wr, const uint2* __restrict__ Sr, const char* __restrict__ bsrc,\n    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss, int* __restrict__ meta, int local_start, int M,\n    const CUtensorMap* tmW, const CUtensorMap* tmS,\n    const CUtensorMap* b8, const CUtensorMap* b16, const CUtensorMap* b32, const CUtensorMap* b64, const CUtensorMap* b128) {\n  constexpr int NJ = (MODE == 1 ? 512 : 256) / 16;\n  extern __shared__ char smem_raw[];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  u32 sbase = smem_u32(smem_raw);\n  sbase = (sbase + 1023u) & ~1023u;\n  char* sp = smem_raw + (sbase - smem_u32(smem_raw)) + NS * STG + 2 * 16384;\n  ActInfo* s_info = (ActInfo*)sp;\n  int* s_pref = (int*)(s_info + (LC_MAX + 1));\n  u32 bars = smem_u32(s_pref + (LC_MAX + 8));\n  bars = (bars + 7u) & ~7u;\n  __shared__ int s_wsum[8], s_work_item;\n  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);\n  const int n_act = meta[0];\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(bars + s * 8, 129); mbar_init(bars + NS * 8 + s * 8, 8); }\n    // These two barriers fit in the existing 64-byte allocation tail.\n    mbar_init(bars + NS * 16, 1);       // producer publishes an item or sentinel\n    mbar_init(bars + NS * 16 + 8, 8);   // one acknowledgement per consumer warp\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  // tile prefix (token tiles of up to 128 per active expert)\n  {\n    int cc = 0, v = 0;\n    if (tid < n_act) { s_info[tid] = ginfo[tid]; cc = (ginfo[tid].cnt + 127) >> 7; }\n    v = cc;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int tt = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += tt; }\n    if (lane == 31 && tid < 256) s_wsum[warp] = v;\n    __syncthreads();\n    int off = 0;\n    for (int w = 0; w < min(warp, 8); ++w) off += s_wsum[w];\n    if (tid < n_act) s_pref[tid] = off + v - cc;\n    if (tid == 0) { int tot = 0; for (int w = 0; w < 8; ++w) tot += s_wsum[w]; s_pref[n_act] = tot; }\n    __syncthreads();\n  }\n  Ctx c;\n  c.Wr = Wr; c.Sr = Sr; c.bsrc = bsrc; c.outp = outp; c.nw = nw; c.ss = ss; c.row_tok = meta + META_POS + M * 8;\n  c.local_start = local_start; c.n_act = n_act; c.total = s_pref[n_act] * NJ; c.sbase = sbase; c.bars = bars; c.s_info = s_info; c.s_pref = s_pref;\n  // Both route paths zero meta[1] and meta[2] on every call/graph replay.\n  // Separate phase counters avoid any dependency on another CTA\'s progress.\n  c.queue = meta + MODE; c.work_item = &s_work_item;\n  c.tmW = tmW; c.tmS = tmS; c.tb8 = b8; c.tb16 = b16; c.tb32 = b32; c.tb64 = b64; c.tb128 = b128;\n  if (tid >= 256) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");\n    producer<MODE>(c);\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");\n    const u32 work_ready = bars + NS * 16, work_empty = work_ready + 8;\n    u32 work_phase = 0;\n    u32 stage = 0, phase = 0;\n    for (;;) {\n      mbar_wait(work_ready, work_phase);\n      const int item = *c.work_item;\n      if (item >= c.total) break;\n      // Every lane has its own item ID before its warp acknowledges. The\n      // next item may be published while this item\'s GEMM/epilogue finishes;\n      // mkm uses immutable expert metadata and the captured ID only.\n      __syncwarp();\n      if (lane == 0) mbar_arrive(work_empty);\n      work_phase ^= 1;\n      const Meta m = mkm<MODE>(c, item);\n      if (m.tn == 128) consume_tile<MODE, 128>(c, m, stage, phase);\n      else if (m.tn == 64) consume_tile<MODE, 64>(c, m, stage, phase);\n      else if (m.tn == 32) consume_tile<MODE, 32>(c, m, stage, phase);\n      else if (m.tn == 16) consume_tile<MODE, 16>(c, m, stage, phase);\n      else consume_tile<MODE, 8>(c, m, stage, phase);\n    }\n  }\n}\n\n__device__ __forceinline__ void run_fz(const uint4* __restrict__ W1, const uint2* __restrict__ S1, const char* __restrict__ x,\n    char* __restrict__ inter, const uint4* __restrict__ W2, const uint2* __restrict__ S2, char* __restrict__ y,\n    const u16* __restrict__ nw, float* __restrict__ ss, int* __restrict__ meta, int* __restrict__ done, int local_start, int M,\n    const CUtensorMap* tmW1, const CUtensorMap* tmS1, const CUtensorMap* xb8, const CUtensorMap* xb16, const CUtensorMap* xb32,\n    const CUtensorMap* xb64, const CUtensorMap* xb128,\n    const CUtensorMap* tmW2, const CUtensorMap* tmS2, const CUtensorMap* ib8, const CUtensorMap* ib16, const CUtensorMap* ib32,\n    const CUtensorMap* ib64, const CUtensorMap* ib128) {\n  extern __shared__ char smem_raw[];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  u32 sbase = smem_u32(smem_raw);\n  sbase = (sbase + 1023u) & ~1023u;\n  char* sp = smem_raw + (sbase - smem_u32(smem_raw)) + NS * STG + 2 * 16384;\n  ActInfo* s_info = (ActInfo*)sp;\n  int* s_pref = (int*)(s_info + (LC_MAX + 1));\n  u32 bars = smem_u32(s_pref + (LC_MAX + 8));\n  bars = (bars + 7u) & ~7u;\n  __shared__ int s_wsum[8], s_work_item;\n  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);\n  const int n_act = meta[0];\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(bars + s * 8, 129); mbar_init(bars + NS * 8 + s * 8, 8); }\n    // These two barriers fit in the existing 64-byte allocation tail.\n    mbar_init(bars + NS * 16, 1);       // producer publishes an item or sentinel\n    mbar_init(bars + NS * 16 + 8, 8);   // one acknowledgement per consumer warp\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  // tile prefix (token tiles of up to 128 per active expert)\n  {\n    int cc = 0, v = 0;\n    if (tid < n_act) { s_info[tid] = ginfo[tid]; cc = (ginfo[tid].cnt + 127) >> 7; }\n    v = cc;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int tt = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += tt; }\n    if (lane == 31 && tid < 256) s_wsum[warp] = v;\n    __syncthreads();\n    int off = 0;\n    for (int w = 0; w < min(warp, 8); ++w) off += s_wsum[w];\n    if (tid < n_act) s_pref[tid] = off + v - cc;\n    if (tid == 0) { int tot = 0; for (int w = 0; w < 8; ++w) tot += s_wsum[w]; s_pref[n_act] = tot; }\n    __syncthreads();\n  }\n  Ctx c;\n  c.Wr = W1; c.Sr = S1; c.bsrc = x; c.outp = inter; c.nw = nw; c.ss = ss; c.row_tok = meta + META_POS + M * 8;\n  c.local_start = local_start; c.n_act = n_act; c.total = s_pref[n_act] * 32; c.sbase = sbase; c.bars = bars; c.s_info = s_info; c.s_pref = s_pref;\n  // Both route paths zero meta[1] and meta[2] on every call/graph replay.\n  // Separate phase counters avoid any dependency on another CTA\'s progress.\n  c.queue = meta + 1; c.work_item = &s_work_item;   // one queue: k1 items [0, total1), then k2 items\n  c.tmW = tmW1; c.tmS = tmS1; c.tb8 = xb8; c.tb16 = xb16; c.tb32 = xb32; c.tb64 = xb64; c.tb128 = xb128;\n  const int total2 = s_pref[n_act] * 16;\n  const int total = c.total + total2;\n  if (tid >= 256) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");\n    producer_fz(c, total2, done, W2, S2, inter, y, tmW2, tmS2, ib8, ib16, ib32, ib64, ib128);\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");\n    const u32 work_ready = bars + NS * 16, work_empty = work_ready + 8;\n    u32 work_phase = 0;\n    u32 stage = 0, phase = 0;\n    for (;;) {\n      mbar_wait(work_ready, work_phase);\n      const int item = *c.work_item;\n      if (item >= total) break;\n      // Every lane has its own item ID before its warp acknowledges. The\n      // next item may be published while this item\'s GEMM/epilogue finishes;\n      // mkm uses immutable expert metadata and the captured ID only.\n      __syncwarp();\n      if (lane == 0) mbar_arrive(work_empty);\n      work_phase ^= 1;\n      const bool first = item < c.total;\n      const Meta m = first ? mkm<1>(c, item) : mkm<2>(c, item - c.total);\n      char* const outp_ = first ? inter : y;\n      const int mode = first ? 1 : 2;\n      if (m.tn == 128) consume_tile_fz<128>(c, outp_, m, stage, phase, mode);\n      else if (m.tn == 64) consume_tile_fz<64>(c, outp_, m, stage, phase, mode);\n      else if (m.tn == 32) consume_tile_fz<32>(c, outp_, m, stage, phase, mode);\n      else if (m.tn == 16) consume_tile_fz<16>(c, outp_, m, stage, phase, mode);\n      else consume_tile_fz<8>(c, outp_, m, stage, phase, mode);\n      if (first && (threadIdx.x & 127) == 0) {\n        // this warpgroup\'s inter stores of the item are all issued (epilogue\'s final named barrier): publish them\n        asm volatile("fence.acq_rel.gpu;" ::: "memory");\n        atomicAdd(done + item / 32, 1);\n      }\n    }\n  }\n}\n\n// ---- route_big: M up to 16384 (P = 8M pairs). rb1: per-block histogram + global offsets; rb2: sort/scan (1 CTA); rb3: scatter.\nextern "C" __global__ void __launch_bounds__(1024)\nrb1(const int* __restrict__ ids, int P, int local_start, int local_count, int* __restrict__ cnt, int* __restrict__ rk, int chunk) {\n  __shared__ int s_h[LC_MAX], s_off[LC_MAX];\n  const int tid = threadIdx.x;\n  if (tid < LC_MAX) s_h[tid] = 0;\n  __syncthreads();\n  const int i0 = blockIdx.x * chunk, i1 = min(P, i0 + chunk);\n  for (int i = i0 + tid; i < i1; i += blockDim.x) {\n    int e = ids[i] - local_start; int r = -1;\n    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_h[e], 1);\n    rk[i] = r;\n  }\n  __syncthreads();\n  if (tid < local_count) s_off[tid] = s_h[tid] ? atomicAdd(&cnt[tid], s_h[tid]) : 0;\n  __syncthreads();\n  for (int i = i0 + tid; i < i1; i += blockDim.x) {\n    int r = rk[i];\n    if (r >= 0) rk[i] = r + s_off[ids[i] - local_start];\n  }\n}\nextern "C" __global__ void __launch_bounds__(256)\nrb2(const int* __restrict__ cnt, int local_start, int local_count, int* __restrict__ meta, int* __restrict__ ebase,\n    const float* __restrict__ gs1, const float* __restrict__ gs2) {\n  __shared__ int s_cnt[LC_MAX], s_ac[LC_MAX], s_ae[LC_MAX], s_wsum[8], s_nact;\n  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;\n  s_cnt[tid] = tid < local_count ? cnt[tid] : 0; s_ac[tid] = 0; s_ae[tid] = 0;\n  if (tid == 0) s_nact = 0;\n  meta[META_DONE + tid] = 0;\n  __syncthreads();\n  const int mc = s_cnt[tid];\n  if (mc > 0) {\n    int a = 0;\n    for (int f = 0; f < LC_MAX; ++f) { int cf = s_cnt[f]; a += (cf > mc) || (cf == mc && f < tid); }\n    s_ac[a] = mc; s_ae[a] = tid;\n    atomicAdd(&s_nact, 1);\n  }\n  __syncthreads();\n  const int c = s_ac[tid];\n  int v = c;\n#pragma unroll\n  for (int d = 1; d < 32; d <<= 1) { int t_ = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += t_; }\n  if (lane == 31) s_wsum[wid] = v;\n  __syncthreads();\n  int xr = v - c;\n  for (int w = 0; w < wid; ++w) xr += s_wsum[w];\n  const int n = s_nact;\n  ActInfo* info = (ActInfo*)(meta + META_INFO);\n  ActInfo ai; ai.pad0 = 0; ai.pad1 = 0;\n  if (tid < n) {\n    ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = 0;\n    ai.sc1 = gs1[local_start + ai.e] * 256.f; ai.sc2 = gs2[local_start + ai.e] * 256.f;\n    info[tid] = ai;\n    ebase[ai.e] = xr;\n    if (n == LC_MAX && tid == LC_MAX - 1) { ai.e = 0; ai.cnt = 0; ai.base = xr + c; ai.sc1 = 0.f; ai.sc2 = 0.f; info[LC_MAX] = ai; }\n  } else if (tid == n) {\n    ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = 0; ai.sc1 = 0.f; ai.sc2 = 0.f; info[n] = ai;\n  }\n  if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; }\n  if (tid == 255) meta[3] = xr + c;\n}\nextern "C" __global__ void __launch_bounds__(256)\nrb3(const int* __restrict__ ids, const int* __restrict__ rk, const int* __restrict__ ebase, int P, int local_start,\n    int* __restrict__ meta, float* __restrict__ ss) {\n  int* pos = meta + META_POS;\n  int* row_tok = meta + META_POS + P;\n  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {\n    int r = rk[i], p = -1;\n    if (r >= 0) { p = ebase[ids[i] - local_start] + r; row_tok[p] = i >> 3; }\n    pos[i] = p; ss[i] = 0.f;\n  }\n}\n\nextern "C" __global__ void __launch_bounds__(384, 1)\nk1(const uint4* W, const uint2* S, const char* x, char* inter, int* meta, int local_start, int M,\n   const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmS,\n   const __grid_constant__ CUtensorMap b8, const __grid_constant__ CUtensorMap b16, const __grid_constant__ CUtensorMap b32,\n   const __grid_constant__ CUtensorMap b64, const __grid_constant__ CUtensorMap b128) {\n  run<1>(W, S, x, inter, nullptr, nullptr, meta, local_start, M, &tmW, &tmS, &b8, &b16, &b32, &b64, &b128);\n}\nextern "C" __global__ void __launch_bounds__(384, 1)\nk2(const uint4* W, const uint2* S, const char* inter, char* y, const u16* nw, float* ss, int* meta, int local_start, int M,\n   const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmS,\n   const __grid_constant__ CUtensorMap b8, const __grid_constant__ CUtensorMap b16, const __grid_constant__ CUtensorMap b32,\n   const __grid_constant__ CUtensorMap b64, const __grid_constant__ CUtensorMap b128) {\n  run<2>(W, S, inter, y, nw, ss, meta, local_start, M, &tmW, &tmS, &b8, &b16, &b32, &b64, &b128);\n}\n\n\nextern "C" __global__ void __launch_bounds__(384, 1)\nkfz(const uint4* W1, const uint2* S1, const char* x, char* inter, const uint4* W2, const uint2* S2, char* y,\n    const u16* nw, float* ss, int* meta, int* done, int local_start, int M,\n    const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmS1,\n    const __grid_constant__ CUtensorMap xb8, const __grid_constant__ CUtensorMap xb16, const __grid_constant__ CUtensorMap xb32,\n    const __grid_constant__ CUtensorMap xb64, const __grid_constant__ CUtensorMap xb128,\n    const __grid_constant__ CUtensorMap tmW2, const __grid_constant__ CUtensorMap tmS2,\n    const __grid_constant__ CUtensorMap ib8, const __grid_constant__ CUtensorMap ib16, const __grid_constant__ CUtensorMap ib32,\n    const __grid_constant__ CUtensorMap ib64, const __grid_constant__ CUtensorMap ib128) {\n  run_fz(W1, S1, x, inter, W2, S2, y, nw, ss, meta, done, local_start, M, &tmW1, &tmS1, &xb8, &xb16, &xb32, &xb64, &xb128,\n         &tmW2, &tmS2, &ib8, &ib16, &ib32, &ib64, &ib128);\n}\n\n// Finish norm and weighted route combination using the BF16 y values loaded once.\n// Each CTA handles one token; all threads follow the same route-presence branch.\nextern "C" __global__ void __launch_bounds__(256)\ncombine_fusednorm(const u16* __restrict__ y, const float* __restrict__ ss_unused,\n                 const int* __restrict__ meta, const float* __restrict__ tw,\n                 const u16* __restrict__ nw, u16* __restrict__ out, int M) {\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int* pos = meta + META_POS;\n  // Distinct slots per route prevent a later route overwriting a norm while a\n  // slower warp is still reading it, without a third CTA barrier per route.\n  __shared__ float norm[8][8];\n  float wv[16], acc[16];\n  const uint4* wp = (const uint4*)(nw + tid * 16);\n  const uint4 wa = wp[0], wb = wp[1];\n  const u32 wr_[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};\n#pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16);\n    acc[2 * i] = 0.f; acc[2 * i + 1] = 0.f;\n  }\n  for (int s = 0; s < 8; ++s) {\n    const int r = pos[t * 8 + s];\n    if (r >= 0) {\n      const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);\n      const uint4 a = yp[0], b = yp[1];\n      const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};\n      float z[16], p = 0.f;\n#pragma unroll\n      for (int i = 0; i < 8; ++i) {\n        z[2 * i] = bf2f(yr[i] & 0xffffu) * wv[2 * i];\n        z[2 * i + 1] = bf2f(yr[i] >> 16) * wv[2 * i + 1];\n        p += z[2 * i] * z[2 * i] + z[2 * i + 1] * z[2 * i + 1];\n      }\n#pragma unroll\n      for (int d = 16; d > 0; d >>= 1) p += __shfl_down_sync(0xffffffffu, p, d);\n      if (lane == 0) norm[s][warp] = p;\n      __syncthreads();\n      if (warp == 0) {\n        float q = lane < 8 ? norm[s][lane] : 0.f;\n#pragma unroll\n        for (int d = 4; d > 0; d >>= 1) q += __shfl_down_sync(0xffffffffu, q, d);\n        if (lane == 0) norm[s][0] = q;\n      }\n      __syncthreads();\n      const float coef = tw[t * 8 + s] * rsqrtf(norm[s][0] * (1.f / 4096.f) + 1e-8f);\n#pragma unroll\n      for (int i = 0; i < 16; ++i) acc[i] += coef * z[i];\n    }\n  }\n  uint4 o[2];\n  u32* op = (u32*)o;\n#pragma unroll\n  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);\n  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);\n  dst[0] = o[0]; dst[1] = o[1];\n}\n\n// Pre-expert RMSnorm in F.rms_norm\'s order (vectorized_layer_norm_kernel<bf16, float, rms_norm=true>): XNT threads,\n// 4-element vectors, each thread an FMA chain over its vectors i = tid + XNT*k, warp shfl_down tree, pairwise inter-warp\n// tree, rstd = rsqrt(ss / N + eps), y = gamma * (rstd * x). The row is written to every local route position of the\n// token (expert-sorted copy for the k1 TMA boxes). do_norm == 0: plain copy (input already normalized).\n#define XNT 128\nextern "C" __global__ void __launch_bounds__(XNT)\nxnorm_scatter(const u16* __restrict__ x, const u16* __restrict__ w, const int* __restrict__ meta, u16* __restrict__ xs,\n              float eps, int do_norm) {\n  constexpr int NV = 4096 / 4 / XNT;   // 4-element vectors per thread\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wy = tid >> 5;\n  const int* pos = meta + META_POS + t * 8;\n  int pr[8]; bool any = false;\n#pragma unroll\n  for (int s = 0; s < 8; ++s) { pr[s] = pos[s]; any |= pr[s] >= 0; }\n  if (!any) return;\n  const uint2* xv = (const uint2*)(x + (long long)t * 4096);\n  uint2 d[NV];\n#pragma unroll\n  for (int k = 0; k < NV; ++k) d[k] = xv[tid + XNT * k];\n  if (do_norm) {\n    float ss = 0.f;\n#pragma unroll\n    for (int k = 0; k < NV; ++k) {\n      const float v0 = bf2f(d[k].x & 0xffffu), v1 = bf2f(d[k].x >> 16), v2 = bf2f(d[k].y & 0xffffu), v3 = bf2f(d[k].y >> 16);\n      ss = fmaf(v0, v0, ss); ss = fmaf(v1, v1, ss); ss = fmaf(v2, v2, ss); ss = fmaf(v3, v3, ss);\n    }\n#pragma unroll\n    for (int off = 16; off > 0; off >>= 1) ss = ss + __shfl_down_sync(0xffffffffu, ss, off);\n    __shared__ float buf[XNT / 32 + 2];\n    for (int off = (XNT / 32) / 2; off > 0; off >>= 1) {\n      if (lane == 0 && wy >= off && wy < 2 * off) buf[wy - off] = ss;\n      __syncthreads();\n      if (lane == 0 && wy < off) ss = ss + buf[wy];\n      __syncthreads();\n    }\n    if (tid == 0) buf[0] = ss / 4096.f;\n    __syncthreads();\n    const float rstd = rsqrtf(buf[0] + eps);\n    const uint2* wv = (const uint2*)w;\n#pragma unroll\n    for (int k = 0; k < NV; ++k) {\n      const uint2 g = wv[tid + XNT * k];\n      const u32 a = f2bf(bf2f(g.x & 0xffffu) * (rstd * bf2f(d[k].x & 0xffffu))) | (f2bf(bf2f(g.x >> 16) * (rstd * bf2f(d[k].x >> 16))) << 16);\n      const u32 b = f2bf(bf2f(g.y & 0xffffu) * (rstd * bf2f(d[k].y & 0xffffu))) | (f2bf(bf2f(g.y >> 16) * (rstd * bf2f(d[k].y >> 16))) << 16);\n      d[k].x = a; d[k].y = b;\n    }\n  }\n#pragma unroll\n  for (int s = 0; s < 8; ++s) {\n    if (pr[s] >= 0) {\n      uint2* dst = (uint2*)(xs + (long long)pr[s] * 4096);\n#pragma unroll\n      for (int k = 0; k < NV; ++k) dst[tid + XNT * k] = d[k];\n    }\n  }\n}\n'
_wg_SMEM = 1024 + _wg_NS * 26624 + 2 * 16384 + 257 * 32 + 264 * 4 + _wg_NS * 16 + 64
_wg__MOD = {}

def _wg__module(didx):
    m = _wg__MOD.get(didx)
    if m is None:
        src = _wg_SRC.replace('%NS%', str(_wg_NS)).replace('%WGMMA%', _wg_small__wgmma_asm())
        cubin, _ = _cc.compile_using_nvrtc(src, options=('--std=c++17', '--gpu-architecture=sm_90a', '-lineinfo'))
        with cupy.cuda.Device(didx):
            mod = _cf.Module()
            mod.load(cubin)
            fns = {}
            for n in ('k1', 'k2', 'kfz', 'rb1', 'rb2', 'rb3', 'combine_fusednorm', 'xnorm_scatter'):
                f = mod.get_function(n)
                if n in ('k1', 'k2', 'kfz'):
                    err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _wg_SMEM)
                    assert err == cu.CUresult.CUDA_SUCCESS, err
                fns[n] = f
        m = (mod, fns)
        _wg__MOD[didx] = m
    return m[1]

# Exact donor ref/moe_l8_b60.py POS[p][h]: (sign, e1, e0, m0).
# _md__repack/_md_CUDA_SRC keep their original matched b60 layout; prefill uses
# _wg__repack_nat -> _wg_SRC/_ww_SRC, and only route_kernel from _md_CUDA_SRC.
_wg_L8_POS = (((15, 8, 7, 6), (31, 24, 23, 22)),
              ((5, 30, 29, 28), (21, 14, 13, 12)),
              ((2, 27, 26, 25), (18, 11, 10, 9)),
              ((1, 0, 4, 3), (17, 16, 20, 19)))

def _wg__repack_nat(w, sf, kind, lut):
    """natural K order: words int32 [E,T,64,32,4] (lane=g*4+t, s), scale bytes uint8 [E,T,64,8,8] (g, s*2+rowsel)."""
    E, R, K2 = w.shape
    K = K2 * 2
    dev = w.device
    codes = _md__unpack_codes(w).view(E, R, K // 16, 16)
    mag = sf & 127
    neg = sf >> 7 != 0
    codes = torch.where((mag == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
    codes = codes ^ neg.unsqueeze(-1).to(torch.uint8) * 8
    codes = codes.view(E, R, K)
    smap = lut[mag.long()]
    T = R // 16
    if kind == 'w13':
        tau = torch.arange(T, device=dev)[:, None] * 8 + torch.arange(8, device=dev)[None, :]
        rowA, rowB = (tau, tau + R // 2)
    else:
        tau = torch.arange(T, device=dev)[:, None] * 16 + torch.arange(8, device=dev)[None, :]
        rowA, rowB = (tau, tau + 8)
    CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 2, 4, 2)
    CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 2, 4, 2)
    word = torch.zeros((E, T, 8, 64, 4, 4), dtype=torch.int32, device=dev)
    for p in range(4):
        src = CA if p % 2 == 0 else CB
        hi = p // 2
        for h in range(2):
            c = src[:, :, :, :, :, hi, :, h].permute(0, 1, 2, 3, 5, 4).to(torch.int32)
            for b, pos in zip((3, 2, 1, 0), _wg_L8_POS[p][h]):
                word |= ((c >> b) & 1) << pos
    out_w = word.permute(0, 1, 3, 2, 4, 5).contiguous()
    SA = smap[:, rowA.reshape(-1)].view(E, T, 8, 64, 4)
    SBb = smap[:, rowB.reshape(-1)].view(E, T, 8, 64, 4)
    sc = torch.stack((SA, SBb), dim=-1)
    out_s = sc.permute(0, 1, 3, 2, 4, 5).contiguous()
    return (out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 64, 8, 8))

def _wg_prepare(weights):
    _md__check_weights(weights)
    dev = weights['w13'].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    _wg__module(didx)
    _ww__module(didx)
    for nt in (4,):
        _md__module(nt, didx)
    _md__SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    lut = _md__scale_lut(dev)
    n_e = weights['w13'].shape[0]
    st = {}
    for name in ('w13', 'w2'):
        ws, ss_ = ([], [])
        for e0 in range(0, n_e, 8):
            sl = slice(e0, min(e0 + 8, n_e))
            a, b = _wg__repack_nat(weights[name][sl], weights[name + '_sf'][sl].view(torch.uint8), name, lut)
            ws.append(a)
            ss_.append(b)
        st[name + '_w'] = torch.cat(ws).contiguous()
        st[name + '_s'] = torch.cat(ss_).contiguous()
        st[name + '_gs'] = weights[name + '_gs'].float().contiguous()
        del ws, ss_
    st['nw'] = (weights['post_norm_w'].float() + 1.0).to(torch.bfloat16).contiguous()
    torch.cuda.synchronize()
    return st

def _wg_kernel_fn(data, st):
    xs_norm = None
    big = data['hidden_states'].shape[0] > _md_M_MAX
    if big:
        M, ls, lc = _md__check_inputs({**data, 'hidden_states': data['hidden_states'][:_md_M_MAX], 'topk_ids': data['topk_ids'][:_md_M_MAX], 'topk_weights': data['topk_weights'][:_md_M_MAX]}, {'w13_w': st['w13_w'], 'w13_gs': st['w13_gs']})
        M = data['hidden_states'].shape[0]
        assert M <= 16384 and data['topk_ids'].shape == (M, 8) and (data['topk_weights'].shape == (M, 8))
    else:
        M, ls, lc = _md__check_inputs(data, {'w13_w': st['w13_w'], 'w13_gs': st['w13_gs']})
    if '_sdn' in st:
        st = st['_sdn']   # B: permuted scale bytes, global scales x 4096
    x = data['hidden_states'].contiguous()
    ids = data['topk_ids'].contiguous()
    tw = data['topk_weights'].contiguous()
    dev = x.device
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    dm = _md__module(4, didx)
    fns = _ww__module(didx) if M > 16384 else _wg__module(didx)
    moe_smem = _ww_SMEM if M > 16384 else _wg_SMEM
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty(P, dtype=torch.float32, device=dev)
    inter = torch.empty((P, _wg_I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, _wg_H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, _wg_H), dtype=torch.bfloat16, device=dev)
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    nsm = _md__SMS[didx]
    with torch.cuda.device(dev):
        if big:
            cnt = torch.zeros(256, dtype=torch.int32, device=dev)
            ebase = torch.zeros(256, dtype=torch.int32, device=dev)
            rk = torch.empty(P, dtype=torch.int32, device=dev)
            chunk = 4096
            _md__launch(fns['rb1'], (P + chunk - 1) // chunk, 1024, 0, sp, (ids.data_ptr(), i32(P), i32(ls), i32(lc), cnt.data_ptr(), rk.data_ptr(), i32(chunk)))
            _md__launch(fns['rb2'], 1, 256, 0, sp, (cnt.data_ptr(), i32(ls), i32(lc), meta.data_ptr(), ebase.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr()))
            _md__launch(fns['rb3'], 256, 256, 0, sp, (ids.data_ptr(), rk.data_ptr(), ebase.data_ptr(), i32(P), i32(ls), meta.data_ptr(), ss.data_ptr()))
        else:
            _md__launch(dm.get_function('route_kernel'), 1, 1024, 4 * P, sp, (ids.data_ptr(), i32(M), i32(ls), i32(lc), meta.data_ptr(), ss.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr()))
        if M > 16384:
            _mc_launch_k(fns, didx, moe_smem, sp, st, x, inter, y, ss, meta, ls, M, xs_norm)
        else:
            _xs_scatter(didx, sp, x, st, meta, y, M, xs_norm)
            if M <= 3072:   # B mix: fused k1+k2 wg launch up to 3072 (judge-like routings: T3012 MoE -1.2..1.5%)
                done_fz = torch.zeros(((M * 8 + 127) // 128) + 64, dtype=torch.int32, device=x.device)
                _tw_launch(fns['kfz'], nsm, moe_smem, sp,
                           (_c1_buf(st, 'w13').data_ptr(), st['w13_s'].data_ptr(), y.data_ptr(), inter.data_ptr(), _c1_buf(st, 'w2').data_ptr(), st['w2_s'].data_ptr(),
                            y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr(), done_fz.data_ptr()), (ls, M),
                           _tw_maps(st, 'w13', 16) + tuple(_mc_box_map(y, r) for r in (8, 16, 32, 64, 128))
                           + _tw_maps(st, 'w2', 16) + tuple(_mc_box_map(inter, r) for r in (8, 16, 32, 64, 128)))
            else:
                _tw_launch(fns['k1'], nsm, moe_smem, sp, (st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), y.data_ptr(), inter.data_ptr(), meta.data_ptr()), (ls, M), _tw_maps(st, 'w13', 16) + tuple(_mc_box_map(y, r) for r in (8, 16, 32, 64, 128)))
                _tw_launch(fns['k2'], nsm, moe_smem, sp, (st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), inter.data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr()), (ls, M), _tw_maps(st, 'w2', 16) + tuple(_mc_box_map(inter, r) for r in (8, 16, 32, 64, 128)))
        _md__launch(fns['combine_fusednorm'], M, 256, 0, sp, (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M)))
    return out

# Wide-token MoE with the same fused normalization/combination kernel.
_ww_NS = 5
_ww_SRC = '\ntypedef unsigned int u32; typedef unsigned short u16; typedef unsigned long long u64;\n#define MSK_ALL 0x81C081C0u\n#define MSK_MAG 0x01C001C0u\n#define MSK_SGN 0x80008000u\n#define NS %NS%\n#define STG 37888\n#define META_INFO 8\n#define LC_MAX 256\n#define SM_ACT 40   // smem activity table: n_act <= local_count = 32\n#define META_DONE (8 + (LC_MAX + 1) * 8)\n#define META_POS (META_DONE + LC_MAX + 8)\nstruct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };\nstruct __align__(64) CUtensorMap { unsigned long long opaque[16]; };\n__device__ __forceinline__ void mbar_expect_tx(unsigned int a, unsigned int bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory"); }\n__device__ __forceinline__ void tma_2d(const CUtensorMap* map, unsigned int dst, unsigned int bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"\n    :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory"); }\n__device__ __forceinline__ void tma_3d(const CUtensorMap* map, unsigned int dst, unsigned int bar, int c0, int c1, int c2) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"\n    :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory"); }\n\n__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n__device__ __forceinline__ u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }\n__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }\n__device__ __forceinline__ u32 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r; }\n__device__ __forceinline__ void cp_async_cg(u32 d, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory"); }\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {\n  uint4 v; asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }\n__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {\n  uint2 v; asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }\n__device__ __forceinline__ uint4 lds128(u32 a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; }\n__device__ __forceinline__ uint2 lds64(u32 a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }\n// L8 word bits: _wg_L8_POS in _wg__repack_nat; retain the native A-register/scale order.\n__device__ __forceinline__ void decode_word(u32 W, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {\n  u32 r0 = W & MSK_ALL;\n  const u32 w10 = __funnelshift_l(W, W, 10);\n  u32 r1 = w10 & MSK_ALL;\n  u32 r2 = (w10 * 8u) & MSK_ALL;   // == rotl(W,13) & MSK_ALL: every MSK_ALL bit is >= 3\n  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;\n  a0 = hmul2(r0, sg); a1 = hmul2(r1, sg8); a2 = hmul2(r2, sg); a3 = hmul2(r3, sg8);\n}\n__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 s) {   // a * {s.lo, s.lo} (ptxas: HMUL2 ... s.H0_H0)\n  u32 d; asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s)); return d; }\n__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 s) {   // a * {s.hi, s.hi} (ptxas: HMUL2 ... s.H1_H1)\n  u32 d; asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s)); return d; }\n__device__ __forceinline__ u32 sg_pair(u32 q, u32 c) {   // (q & 0x0FF00FF0) | c in one LOP3 (c in a register)\n  u32 d; asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;" : "=r"(d) : "r"(q), "r"(c)); return d; }\n__device__ __forceinline__ void decode_word_h(u32 W, u32 sg, u32& a0, u32& a1, u32& a2, u32& a3) {\n  u32 r0 = W & MSK_ALL;\n  const u32 w10 = __funnelshift_l(W, W, 10);\n  u32 r1 = w10 & MSK_ALL;\n  u32 r2 = (w10 * 8u) & MSK_ALL;   // == rotl(W,13) & MSK_ALL: every MSK_ALL bit is >= 3\n  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;\n  a0 = hmul2_lo(r0, sg); a1 = hmul2_hi(r1, sg); a2 = hmul2_lo(r2, sg); a3 = hmul2_hi(r3, sg);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n__device__ __forceinline__ u64 make_desc(u32 saddr) {\n  return (u64)((saddr & 0x3FFFFu) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62);\n}\n%WGMMA%\n__device__ __forceinline__ float rcp_approx(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }\n__device__ __forceinline__ float silu(float x) { return x * rcp_approx(1.f + __expf(-x)); }\n\nstruct Meta { int e, j, cnt, base, tok0, nu; float sc; };\nstruct Ctx {\n  const uint4* Wr; const uint2* Sr; const char* bsrc; char* outp; const u16* nw; float* ss; const int* row_tok;\n  int local_start, n_act, total; u32 sbase, bars; const ActInfo* s_info; const int* s_pref;\n  int* queue; int* work_item;\n  const CUtensorMap* tmW; const CUtensorMap* tmS;\n  const CUtensorMap *tb32, *tb64, *tb128, *tb256;\n};\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(u32 a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }\n__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {\n  asm volatile("{\\n.reg .pred P1;\\nLAB_WAIT:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@P1 bra DONE;\\nbra LAB_WAIT;\\nDONE:\\n}" :: "r"(a), "r"(par) : "memory"); }\n__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }\n__device__ __forceinline__ void cp_arrive_noinc(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(a) : "memory"); }\n__device__ __forceinline__ void bar_wg(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }\n\n// MODE 1: B = gathered x rows (row_tok), weights w13 (512 tiles/expert), out inter\n// MODE 2: B = inter rows (sorted), weights w2 (256 tiles/expert), out y + ss\n// token tile size class by remainder: >64 -> 128, >32 -> 64, else 32 (nu = TN/32)\ntemplate <int MODE>\n__device__ __forceinline__ Meta mkm(const Ctx& c, int item) {\n  constexpr int NJ = (MODE == 1 ? 512 : 256) / 8;\n  Meta m;\n  const int tt = item / NJ; m.j = item - tt * NJ;\n  int lo = 0, hi = c.n_act - 1;\n  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (c.s_pref[mid] <= tt) lo = mid; else hi = mid - 1; }\n  const int a = lo;\n  m.cnt = c.s_info[a].cnt; m.base = c.s_info[a].base;\n  m.e = c.local_start + c.s_info[a].e;\n  m.tok0 = (tt - c.s_pref[a]) * 256;\n  const int rem = m.cnt - m.tok0;\n  m.nu = rem > 128 ? 8 : (rem > 64 ? 4 : (rem > 32 ? 2 : 1));\n  m.sc = MODE == 1 ? c.s_info[a].sc1 : c.s_info[a].sc2;\n  return m;\n}\n\n// producer warpgroup (128 threads): streams (B rows + weight tile + scales) stages into the ring for every item of this CTA\ntemplate <int MODE>\n__device__ __forceinline__ void producer(const Ctx& c) {\n  constexpr int NTILES = MODE == 1 ? 512 : 256;\n  constexpr int NJ = NTILES / 8;\n  const int p = threadIdx.x - 256, lane = p & 31, pw = p >> 5;\n  const int q = p & 7, r0 = p >> 3;\n  const u32 full0 = c.bars, empty0 = c.bars + NS * 8;\n  // A one-item mailbox is independent of the existing data-stage ring.\n  // Each of the eight consumer warps acknowledges copying its item ID.\n  const u32 work_ready = c.bars + NS * 16, work_empty = work_ready + 8;\n  u32 work_phase = 0;\n  u32 stage = 0, phase = 0;\n  for (;;) {\n    mbar_wait(work_empty, work_phase ^ 1);\n    if (p == 0) *c.work_item = atomicAdd(c.queue, 1);\n    bar_wg(3);\n    const int item = *c.work_item;\n    // All producer threads must capture the ID before consumers can release\n    // the mailbox. Only the producer leader publishes or reserves work.\n    bar_wg(3);\n    if (p == 0) mbar_arrive(work_ready);\n    if (item >= c.total) break;  // publish the same termination ID to consumers\n    work_phase ^= 1;\n    const Meta m = mkm<MODE>(c, item);\n    const int nu2 = m.nu * 2;\n    u32 boff[16];\n#pragma unroll\n    for (int u = 0; u < 16; ++u) {\n      if (u < nu2) {\n        int idx = m.tok0 + r0 + 16 * u; idx = idx < m.cnt ? idx : m.cnt - 1;\n        const long long row = MODE == 1 ? (long long)c.row_tok[m.base + idx] : (long long)(m.base + idx);\n        boff[u] = (u32)(row * 8192 + q * 16);\n      } else boff[u] = 0;\n    }\n    const unsigned long long tb = (unsigned long long)m.e * NTILES + m.j * 8;\n    const char* wsrc = (const char*)(c.Wr + (tb + pw) * (64 * 32) + lane);   // logical warp pw (+4 for wi=1), +8 tiles for second half\n    const char* ssrc = (const char*)c.Sr + (tb + ((p & 31) >> 2)) * (64 * 8 * 8) + (p & 3) * 16;\n    const u32 bdst = (u32)(r0 * 128 + ((q ^ (r0 & 7)) << 4));\n    const u32 wdst = (u32)(pw * 512 + lane * 16);\n    for (int kc = 0; kc < 64; ++kc) {\n      mbar_wait(empty0 + stage * 8, phase ^ 1);\n      const u32 st = c.sbase + stage * STG;\n      if (p == 0) {   // token tile (one box) + 8 weight tiles x 512 B + 8 scale tiles x 64 B, three TMA copies\n        const CUtensorMap* bm = m.nu == 8 ? c.tb256 : (m.nu == 4 ? c.tb128 : (m.nu == 2 ? c.tb64 : c.tb32));\n        mbar_expect_tx(full0 + stage * 8, 4608u + (u32)m.nu * 4096u);\n        tma_2d(bm, st, full0 + stage * 8, kc * 64, m.base + m.tok0);\n        tma_3d(c.tmW, st + 32768, full0 + stage * 8, 0, kc, (int)tb);\n        tma_3d(c.tmS, st + 32768 + 4096, full0 + stage * 8, 0, kc, (int)tb);\n      }\n      cp_arrive_noinc(full0 + stage * 8);\n      if (++stage == NS) { stage = 0; phase ^= 1; }\n    }\n  }\n}\n\n\n// A wide item is 128 weight rows x up to 256 tokens. Each consumer WG owns\n// one m64nTN accumulator. K1\'s 64 physical rows are 32 gate/up pairs.\ntemplate <int MODE, int TN>\n__device__ __forceinline__ void consume_tile(const Ctx& c, const Meta& m, u32& stage, u32& phase) {\n  constexpr int NA = TN / 2;\n  extern __shared__ char smem_raw[];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, w4 = warp & 3;\n  const int g = lane >> 2, t = lane & 3, ptid = tid & 127;\n  const u32 full0 = c.bars, empty0 = c.bars + NS * 8;\n  const int j = m.j, cnt_e = m.cnt, base = m.base, tok0 = m.tok0;\n  const int wt = m.j * 8 + wg * 4 + w4;\n  const float sc = m.sc;\n  float acc[NA];\n#pragma unroll\n  for (int i = 0; i < NA; ++i) acc[i] = 0.f;\n  u32 af[2][4];\n  const u32 rw = (4 * wg + w4) * 512 + lane * 16;\n  const u32 rs = (4 * wg + w4) * 64 + g * 8;\n  u32 prev = 0;\n  for (int kc = 0; kc < 64; ++kc) {\n    mbar_wait(full0 + stage * 8, phase);   // TMA data: the mbarrier acquire makes it visible (no proxy fence)\n    const u32 stg = c.sbase + stage * STG;\n    const u32 wst = stg + 32768;\n    const uint4 W = lds128(wst + rw);\n    const uint2 S = lds64(wst + 4096 + rs);\n    const u32 sw[2] = {S.x, S.y};\n    const u32 ww[4] = {W.x, W.y, W.z, W.w};\n#pragma unroll\n    for (int s = 0; s < 4; ++s) {\n      const u32 q = sw[s >> 1];\n      // B: bit-permuted scale bytes (_sdn_permute): rows A/B of step s as one bf16x2 (A low, B high), x 2^-12\n      const u32 g0 = sg_pair((s & 1) ? __funnelshift_l(q, q, 8) : q, 0x70007000u);\n      decode_word_h(ww[s], g0, af[s & 1][0], af[s & 1][1], af[s & 1][2], af[s & 1][3]);\n      wg_fence();\n      const u64 desc = make_desc(stg + s * 32);\n      wgmma_n<TN>(acc, af[s & 1][0], af[s & 1][1], af[s & 1][2], af[s & 1][3], desc);\n      wg_commit();\n      wg_wait<1>();\n      if (s == 0 && kc > 0 && lane == 0) mbar_arrive(empty0 + prev * 8);\n    }\n    prev = stage;\n    if (++stage == NS) { stage = 0; phase ^= 1; }\n  }\n  wg_wait<0>();\n  if (lane == 0) mbar_arrive(empty0 + prev * 8);\n#pragma unroll\n  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");\n  // Reuse 16KB per WG for consecutive 128-token output slices, so the\n  // four-stage 37KB input ring fits comfortably within Hopper\'s smem limit.\n  char* sa = smem_raw + (c.sbase - smem_u32(smem_raw)) + NS * STG + wg * 16384;\n#pragma unroll\n  for (int nb = 0; nb < TN; nb += 128) {\n    constexpr int NE = TN < 128 ? TN : 128;\n    if constexpr (MODE == 1) {\n      u16* inter = (u16*)c.outp;\n#pragma unroll\n      for (int jj = 0; jj < NE / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const int ai = 4 * (jj + nb / 8);\n          const float gt = bf2f(f2bf(acc[ai + qq] * sc));\n          const float up = bf2f(f2bf(acc[ai + 2 + qq] * sc));\n          *(u16*)(sa + rl * 128 + ((w4 ^ (rl & 7)) << 4) + g * 2) = (u16)f2bf(silu(gt) * up);\n        }\n      }\n      bar_wg(1 + wg);\n#pragma unroll\n      for (int i = 0; i < NE / 32; ++i) {\n        const int v = ptid + 128 * i, row = v >> 2, cc = v & 3;\n        if (tok0 + nb + row < cnt_e) {\n          const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));\n          *(uint4*)(inter + (long long)(base + tok0 + nb + row) * 4096 + 64 * j + wg * 32 + cc * 8) = d;\n        }\n      }\n      bar_wg(1 + wg);\n    } else {\n      u16* y = (u16*)c.outp;\n      // Norm is reduced by combine_fusednorm from these materialized BF16 y values.\n      const int c0 = w4 * 2;\n#pragma unroll\n      for (int jj = 0; jj < NE / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const int ai = 4 * (jj + nb / 8);\n          const u32 yb0 = f2bf(acc[ai + qq] * sc), yb1 = f2bf(acc[ai + 2 + qq] * sc);\n          *(u16*)(sa + rl * 128 + ((c0 ^ (rl & 7)) << 4) + g * 2) = (u16)yb0;\n          *(u16*)(sa + rl * 128 + (((c0 + 1) ^ (rl & 7)) << 4) + g * 2) = (u16)yb1;\n        }\n      }\n      bar_wg(1 + wg);\n#pragma unroll\n      for (int i = 0; i < NE / 16; ++i) {\n        const int v = ptid + 128 * i, row = v >> 3, cc = v & 7;\n        if (tok0 + nb + row < cnt_e) {\n          const int tl = cc >> 1;\n          const int gcol = 16 * (j * 8 + wg * 4 + tl) + (cc & 1) * 8;\n          const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));\n          *(uint4*)(y + (long long)(base + tok0 + nb + row) * 4096 + gcol) = d;\n        }\n      }\n      bar_wg(1 + wg);\n    }\n  }\n}\n\ntemplate <int MODE>\n__device__ __forceinline__ void run(const uint4* __restrict__ Wr, const uint2* __restrict__ Sr, const char* __restrict__ bsrc,\n    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss, int* __restrict__ meta, int local_start, int M,\n    const CUtensorMap* tmW, const CUtensorMap* tmS,\n    const CUtensorMap* b32, const CUtensorMap* b64, const CUtensorMap* b128, const CUtensorMap* b256) {\n  constexpr int NJ = (MODE == 1 ? 512 : 256) / 8;\n  extern __shared__ char smem_raw[];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  u32 sbase = smem_u32(smem_raw);\n  sbase = (sbase + 1023u) & ~1023u;\n  char* sp = smem_raw + (sbase - smem_u32(smem_raw)) + NS * STG + 2 * 16384;\n  ActInfo* s_info = (ActInfo*)sp;\n  int* s_pref = (int*)(s_info + (SM_ACT + 1));\n  u32 bars = smem_u32(s_pref + (SM_ACT + 8));\n  bars = (bars + 7u) & ~7u;\n  __shared__ int s_wsum[8], s_work_item;\n  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);\n  const int n_act = meta[0];\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(bars + s * 8, 129); mbar_init(bars + NS * 8 + s * 8, 8); }\n    // These two barriers fit in the existing 64-byte allocation tail.\n    mbar_init(bars + NS * 16, 1);       // producer publishes an item or sentinel\n    mbar_init(bars + NS * 16 + 8, 8);   // one acknowledgement per consumer warp\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  // tile prefix (token tiles of up to 128 per active expert)\n  {\n    int cc = 0, v = 0;\n    if (tid < n_act) { s_info[tid] = ginfo[tid]; cc = (ginfo[tid].cnt + 255) >> 8; }\n    v = cc;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int tt = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += tt; }\n    if (lane == 31 && tid < 256) s_wsum[warp] = v;\n    __syncthreads();\n    int off = 0;\n    for (int w = 0; w < min(warp, 8); ++w) off += s_wsum[w];\n    if (tid < n_act) s_pref[tid] = off + v - cc;\n    if (tid == 0) { int tot = 0; for (int w = 0; w < 8; ++w) tot += s_wsum[w]; s_pref[n_act] = tot; }\n    __syncthreads();\n  }\n  Ctx c;\n  c.Wr = Wr; c.Sr = Sr; c.bsrc = bsrc; c.outp = outp; c.nw = nw; c.ss = ss; c.row_tok = meta + META_POS + M * 8;\n  c.local_start = local_start; c.n_act = n_act; c.total = s_pref[n_act] * NJ; c.sbase = sbase; c.bars = bars; c.s_info = s_info; c.s_pref = s_pref;\n  // Both route paths zero meta[1] and meta[2] on every call/graph replay.\n  // Separate phase counters avoid any dependency on another CTA\'s progress.\n  c.queue = meta + MODE; c.work_item = &s_work_item;\n  c.tmW = tmW; c.tmS = tmS; c.tb32 = b32; c.tb64 = b64; c.tb128 = b128; c.tb256 = b256;\n  if (tid >= 256) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;");\n    producer<MODE>(c);\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");\n    const u32 work_ready = bars + NS * 16, work_empty = work_ready + 8;\n    u32 work_phase = 0;\n    u32 stage = 0, phase = 0;\n    for (;;) {\n      mbar_wait(work_ready, work_phase);\n      const int item = *c.work_item;\n      if (item >= c.total) break;\n      // Every lane has its own item ID before its warp acknowledges. The\n      // next item may be published while this item\'s GEMM/epilogue finishes;\n      // mkm uses immutable expert metadata and the captured ID only.\n      __syncwarp();\n      if (lane == 0) mbar_arrive(work_empty);\n      work_phase ^= 1;\n      const Meta m = mkm<MODE>(c, item);\n      if (m.nu == 8) consume_tile<MODE, 256>(c, m, stage, phase);\n      else if (m.nu == 4) consume_tile<MODE, 128>(c, m, stage, phase);\n      else if (m.nu == 2) consume_tile<MODE, 64>(c, m, stage, phase);\n      else consume_tile<MODE, 32>(c, m, stage, phase);\n    }\n  }\n}\n\n// ---- route_big: M up to 16384 (P = 8M pairs). rb1: per-block histogram + global offsets; rb2: sort/scan (1 CTA); rb3: scatter.\nextern "C" __global__ void __launch_bounds__(1024)\nrb1(const int* __restrict__ ids, int P, int local_start, int local_count, int* __restrict__ cnt, int* __restrict__ rk, int chunk) {\n  __shared__ int s_h[LC_MAX], s_off[LC_MAX];\n  const int tid = threadIdx.x;\n  if (tid < LC_MAX) s_h[tid] = 0;\n  __syncthreads();\n  const int i0 = blockIdx.x * chunk, i1 = min(P, i0 + chunk);\n  for (int i = i0 + tid; i < i1; i += blockDim.x) {\n    int e = ids[i] - local_start; int r = -1;\n    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_h[e], 1);\n    rk[i] = r;\n  }\n  __syncthreads();\n  if (tid < local_count) s_off[tid] = s_h[tid] ? atomicAdd(&cnt[tid], s_h[tid]) : 0;\n  __syncthreads();\n  for (int i = i0 + tid; i < i1; i += blockDim.x) {\n    int r = rk[i];\n    if (r >= 0) rk[i] = r + s_off[ids[i] - local_start];\n  }\n}\nextern "C" __global__ void __launch_bounds__(256)\nrb2(const int* __restrict__ cnt, int local_start, int local_count, int* __restrict__ meta, int* __restrict__ ebase,\n    const float* __restrict__ gs1, const float* __restrict__ gs2) {\n  __shared__ int s_cnt[LC_MAX], s_ac[LC_MAX], s_ae[LC_MAX], s_wsum[8], s_nact;\n  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;\n  s_cnt[tid] = tid < local_count ? cnt[tid] : 0; s_ac[tid] = 0; s_ae[tid] = 0;\n  if (tid == 0) s_nact = 0;\n  meta[META_DONE + tid] = 0;\n  __syncthreads();\n  const int mc = s_cnt[tid];\n  if (mc > 0) {\n    int a = 0;\n    for (int f = 0; f < LC_MAX; ++f) { int cf = s_cnt[f]; a += (cf > mc) || (cf == mc && f < tid); }\n    s_ac[a] = mc; s_ae[a] = tid;\n    atomicAdd(&s_nact, 1);\n  }\n  __syncthreads();\n  const int c = s_ac[tid];\n  int v = c;\n#pragma unroll\n  for (int d = 1; d < 32; d <<= 1) { int t_ = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += t_; }\n  if (lane == 31) s_wsum[wid] = v;\n  __syncthreads();\n  int xr = v - c;\n  for (int w = 0; w < wid; ++w) xr += s_wsum[w];\n  const int n = s_nact;\n  ActInfo* info = (ActInfo*)(meta + META_INFO);\n  ActInfo ai; ai.pad0 = 0; ai.pad1 = 0;\n  if (tid < n) {\n    ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = 0;\n    ai.sc1 = gs1[local_start + ai.e] * 256.f; ai.sc2 = gs2[local_start + ai.e] * 256.f;\n    info[tid] = ai;\n    ebase[ai.e] = xr;\n    if (n == LC_MAX && tid == LC_MAX - 1) { ai.e = 0; ai.cnt = 0; ai.base = xr + c; ai.sc1 = 0.f; ai.sc2 = 0.f; info[LC_MAX] = ai; }\n  } else if (tid == n) {\n    ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = 0; ai.sc1 = 0.f; ai.sc2 = 0.f; info[n] = ai;\n  }\n  if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; }\n  if (tid == 255) meta[3] = xr + c;\n}\nextern "C" __global__ void __launch_bounds__(256)\nrb3(const int* __restrict__ ids, const int* __restrict__ rk, const int* __restrict__ ebase, int P, int local_start,\n    int* __restrict__ meta, float* __restrict__ ss) {\n  int* pos = meta + META_POS;\n  int* row_tok = meta + META_POS + P;\n  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {\n    int r = rk[i], p = -1;\n    if (r >= 0) { p = ebase[ids[i] - local_start] + r; row_tok[p] = i >> 3; }\n    pos[i] = p; ss[i] = 0.f;\n  }\n}\n\nextern "C" __global__ void __launch_bounds__(384, 1)\nk1(const uint4* W, const uint2* S, const char* x, char* inter, int* meta, int local_start, int M,\n   const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmS,\n   const __grid_constant__ CUtensorMap b32, const __grid_constant__ CUtensorMap b64, const __grid_constant__ CUtensorMap b128,\n   const __grid_constant__ CUtensorMap b256) {\n  run<1>(W, S, x, inter, nullptr, nullptr, meta, local_start, M, &tmW, &tmS, &b32, &b64, &b128, &b256);\n}\nextern "C" __global__ void __launch_bounds__(384, 1)\nk2(const uint4* W, const uint2* S, const char* inter, char* y, const u16* nw, float* ss, int* meta, int local_start, int M,\n   const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmS) {\n  run<2>(W, S, inter, y, nw, ss, meta, local_start, M, &tmW, &tmS, nullptr, nullptr, nullptr, nullptr);\n}\n\n// Finish norm and weighted route combination using the BF16 y values loaded once.\n// Each CTA handles one token; all threads follow the same route-presence branch.\nextern "C" __global__ void __launch_bounds__(256)\ncombine_fusednorm(const u16* __restrict__ y, const float* __restrict__ ss_unused,\n                 const int* __restrict__ meta, const float* __restrict__ tw,\n                 const u16* __restrict__ nw, u16* __restrict__ out, int M) {\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int* pos = meta + META_POS;\n  // Distinct slots per route prevent a later route overwriting a norm while a\n  // slower warp is still reading it, without a third CTA barrier per route.\n  __shared__ float norm[8][8];\n  float wv[16], acc[16];\n  const uint4* wp = (const uint4*)(nw + tid * 16);\n  const uint4 wa = wp[0], wb = wp[1];\n  const u32 wr_[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};\n#pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16);\n    acc[2 * i] = 0.f; acc[2 * i + 1] = 0.f;\n  }\n  for (int s = 0; s < 8; ++s) {\n    const int r = pos[t * 8 + s];\n    if (r >= 0) {\n      const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);\n      const uint4 a = yp[0], b = yp[1];\n      const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};\n      float z[16], p = 0.f;\n#pragma unroll\n      for (int i = 0; i < 8; ++i) {\n        z[2 * i] = bf2f(yr[i] & 0xffffu) * wv[2 * i];\n        z[2 * i + 1] = bf2f(yr[i] >> 16) * wv[2 * i + 1];\n        p += z[2 * i] * z[2 * i] + z[2 * i + 1] * z[2 * i + 1];\n      }\n#pragma unroll\n      for (int d = 16; d > 0; d >>= 1) p += __shfl_down_sync(0xffffffffu, p, d);\n      if (lane == 0) norm[s][warp] = p;\n      __syncthreads();\n      if (warp == 0) {\n        float q = lane < 8 ? norm[s][lane] : 0.f;\n#pragma unroll\n        for (int d = 4; d > 0; d >>= 1) q += __shfl_down_sync(0xffffffffu, q, d);\n        if (lane == 0) norm[s][0] = q;\n      }\n      __syncthreads();\n      const float coef = tw[t * 8 + s] * rsqrtf(norm[s][0] * (1.f / 4096.f) + 1e-8f);\n#pragma unroll\n      for (int i = 0; i < 16; ++i) acc[i] += coef * z[i];\n    }\n  }\n  uint4 o[2];\n  u32* op = (u32*)o;\n#pragma unroll\n  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);\n  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);\n  dst[0] = o[0]; dst[1] = o[1];\n}\n'
_ww_SMEM = 1024 + _ww_NS * 37888 + 2 * 16384 + 41 * 32 + 48 * 4 + _ww_NS * 16 + 64
_ww__MOD = {}

# B 2026-10-27: cluster TMA-multicast copy of the wide kernels (k2 used for M > 16384).
_wwmc_SRC = '\ntypedef unsigned int u32; typedef unsigned short u16; typedef unsigned long long u64;\n#define MSK_ALL 0x81C081C0u\n#define MSK_MAG 0x01C001C0u\n#define MSK_SGN 0x80008000u\n#define NS %NS%\n#define STG 37888\n#define META_INFO 8\n#define LC_MAX 256\n#define SM_ACT 40   // smem activity table: n_act <= local_count = 32\n#define META_DONE (8 + (LC_MAX + 1) * 8)\n#define META_POS (META_DONE + LC_MAX + 8)\nstruct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };\nstruct __align__(64) CUtensorMap { unsigned long long opaque[16]; };\n__device__ __forceinline__ void mbar_expect_tx(unsigned int a, unsigned int bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory"); }\n__device__ __forceinline__ void tma_row_mc(const CUtensorMap* map, unsigned int dst, unsigned int bar, int k0, int row) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4}], [%2], %5;"\n    :: "r"(dst), "l"(map), "r"(bar), "r"(k0), "r"(row), "h"((unsigned short)3) : "memory"); }\n__device__ __forceinline__ void tma_box_mc(const CUtensorMap* map, unsigned int dst, unsigned int bar, int k0, int row) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4}], [%2], %5;"\n    :: "r"(dst), "l"(map), "r"(bar), "r"(k0), "r"(row), "h"((unsigned short)3) : "memory"); }\n__device__ __forceinline__ void tma_3d(const CUtensorMap* map, unsigned int dst, unsigned int bar, int c0, int c1, int c2) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"\n    :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory"); }\n__device__ __forceinline__ unsigned int cl_rank() { unsigned int r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }\n__device__ __forceinline__ unsigned int cl_id() { unsigned int r; asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(r)); return r; }\n__device__ __forceinline__ unsigned int cl_n() { unsigned int r; asm volatile("mov.u32 %0, %%nclusterid.x;" : "=r"(r)); return r; }\n__device__ __forceinline__ void cl_sync() { asm volatile("barrier.cluster.arrive.release;\\nbarrier.cluster.wait.acquire;" ::: "memory"); }\n__device__ __forceinline__ void mbar_arrive_peer(unsigned int a, unsigned int peer) {\n  unsigned int ra;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(peer));\n  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory"); }\n\n__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n__device__ __forceinline__ u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }\n__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }\n__device__ __forceinline__ u32 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r; }\n__device__ __forceinline__ void cp_async_cg(u32 d, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory"); }\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {\n  uint4 v; asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }\n__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {\n  uint2 v; asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }\n__device__ __forceinline__ uint4 lds128(u32 a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; }\n__device__ __forceinline__ uint2 lds64(u32 a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }\n// L8 word bits: _wg_L8_POS in _wg__repack_nat; retain the native A-register/scale order.\n__device__ __forceinline__ void decode_word(u32 W, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {\n  u32 r0 = W & MSK_ALL;\n  const u32 w10 = __funnelshift_l(W, W, 10);\n  u32 r1 = w10 & MSK_ALL;\n  u32 r2 = (w10 * 8u) & MSK_ALL;   // == rotl(W,13) & MSK_ALL: every MSK_ALL bit is >= 3\n  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;\n  a0 = hmul2(r0, sg); a1 = hmul2(r1, sg8); a2 = hmul2(r2, sg); a3 = hmul2(r3, sg8);\n}\n__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 s) {   // a * {s.lo, s.lo} (ptxas: HMUL2 ... s.H0_H0)\n  u32 d; asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s)); return d; }\n__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 s) {   // a * {s.hi, s.hi} (ptxas: HMUL2 ... s.H1_H1)\n  u32 d; asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s)); return d; }\n__device__ __forceinline__ u32 sg_pair(u32 q, u32 c) {   // (q & 0x0FF00FF0) | c in one LOP3 (c in a register)\n  u32 d; asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;" : "=r"(d) : "r"(q), "r"(c)); return d; }\n__device__ __forceinline__ void decode_word_h(u32 W, u32 sg, u32& a0, u32& a1, u32& a2, u32& a3) {\n  u32 r0 = W & MSK_ALL;\n  const u32 w10 = __funnelshift_l(W, W, 10);\n  u32 r1 = w10 & MSK_ALL;\n  u32 r2 = (w10 * 8u) & MSK_ALL;   // == rotl(W,13) & MSK_ALL: every MSK_ALL bit is >= 3\n  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;\n  a0 = hmul2_lo(r0, sg); a1 = hmul2_hi(r1, sg); a2 = hmul2_lo(r2, sg); a3 = hmul2_hi(r3, sg);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n__device__ __forceinline__ u64 make_desc(u32 saddr) {\n  return (u64)((saddr & 0x3FFFFu) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62);\n}\n%WGMMA%\n__device__ __forceinline__ float rcp_approx(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }\n__device__ __forceinline__ float silu(float x) { return x * rcp_approx(1.f + __expf(-x)); }\n\nstruct Meta { int e, j, cnt, base, tok0, nu; float sc; };\nstruct Ctx {\n  const uint4* Wr; const uint2* Sr; const char* bsrc; char* outp; const u16* nw; float* ss; const int* row_tok;\n  int local_start, n_act, total; u32 sbase, bars; const ActInfo* s_info; const int* s_pref;\n  int* queue; int* work_item;\n  const CUtensorMap* tmB; const CUtensorMap* tmW; const CUtensorMap* tmS; const CUtensorMap *tmBx0, *tmBx1, *tmBx2, *tmBx3; int rank, peer, cid, ncl;\n};\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(u32 a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }\n__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {\n  asm volatile("{\\n.reg .pred P1;\\nLAB_WAIT:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@P1 bra DONE;\\nbra LAB_WAIT;\\nDONE:\\n}" :: "r"(a), "r"(par) : "memory"); }\n__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }\n__device__ __forceinline__ void cp_arrive_noinc(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(a) : "memory"); }\n__device__ __forceinline__ void bar_wg(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }\n\n// MODE 1: B = gathered x rows (row_tok), weights w13 (512 tiles/expert), out inter\n// MODE 2: B = inter rows (sorted), weights w2 (256 tiles/expert), out y + ss\n// token tile size class by remainder: >64 -> 128, >32 -> 64, else 32 (nu = TN/32)\ntemplate <int MODE>\n__device__ __forceinline__ Meta mkm(const Ctx& c, int item) {\n  constexpr int NJ = (MODE == 1 ? 512 : 256) / 8;\n  Meta m;\n  const int tt = item / NJ; m.j = item - tt * NJ;\n  int lo = 0, hi = c.n_act - 1;\n  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (c.s_pref[mid] <= tt) lo = mid; else hi = mid - 1; }\n  const int a = lo;\n  m.cnt = c.s_info[a].cnt; m.base = c.s_info[a].base;\n  m.e = c.local_start + c.s_info[a].e;\n  m.tok0 = (tt - c.s_pref[a]) * 256;\n  const int rem = m.cnt - m.tok0;\n  m.nu = rem > 128 ? 8 : (rem > 64 ? 4 : (rem > 32 ? 2 : 1));\n  m.sc = MODE == 1 ? c.s_info[a].sc1 : c.s_info[a].sc2;\n  return m;\n}\n\n// producer: one warp issues every TMA for this CTA. Static round-robin of pair-items over clusters: pair pi is\n// token tile pi / (NJ/2) with weight tiles j = 2*(pi % (NJ/2)) + rank. This CTA loads rows [rank*TN/2, (rank+1)*TN/2)\n// of the token tile into BOTH CTAs (multicast) and its own W/S tiles; full[s] expects TN*128 + 4096 + 512 bytes.\ntemplate <int MODE>\n__device__ __forceinline__ void producer(const Ctx& c) {\n  constexpr int NTILES = MODE == 1 ? 512 : 256;\n  constexpr int NJ = NTILES / 8;\n  const int p = threadIdx.x - 256, lane = p & 31;\n  if (p >= 32) return;\n  const u32 full0 = c.bars, empty0 = c.bars + NS * 8;\n  u32 stage = 0, phase = 0;\n  const int npair = c.total >> 1;\n  for (int pi = c.cid; pi < npair; pi += c.ncl) {\n    const int item = (pi / (NJ / 2)) * NJ + 2 * (pi % (NJ / 2)) + c.rank;\n    const Meta m = mkm<MODE>(c, item);\n    const int half = m.nu * 16;\n    int rows[4];\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      int idx = m.tok0 + c.rank * half + lane + 32 * i; idx = idx < m.cnt ? idx : m.cnt - 1;\n      rows[i] = MODE == 1 ? c.row_tok[m.base + idx] : m.base + idx;\n    }\n    const int tile0 = m.e * NTILES + m.j * 8;\n    const u32 bytes = (u32)(half * 2) * 128u + 4096u + 512u;\n    const u32 rdst = (u32)(c.rank * half + lane) * 128u;\n    for (int kc = 0; kc < 64; ++kc) {\n      mbar_wait(empty0 + stage * 8, phase ^ 1);\n      const u32 st = c.sbase + stage * STG, fb = full0 + stage * 8;\n      if (lane == 0) {\n        mbar_expect_tx(fb, bytes);\n        tma_3d(c.tmW, st + 32768, fb, 0, kc, tile0);\n        tma_3d(c.tmS, st + 32768 + 4096, fb, 0, kc, tile0);\n      }\n      if constexpr (MODE == 2) {\n        // inter rows of a tile are contiguous: one box of `half` rows; map index = log2(half / 16)\n        if (lane == 0) {\n          const CUtensorMap* bm = m.nu == 8 ? c.tmBx3 : (m.nu == 4 ? c.tmBx2 : (m.nu == 2 ? c.tmBx1 : c.tmBx0));\n          tma_box_mc(bm, st + (u32)(c.rank * half) * 128u, fb, kc * 64, m.base + m.tok0 + c.rank * half);\n        }\n      } else {\n        __syncwarp();\n#pragma unroll\n        for (int i = 0; i < 4; ++i)\n          if (lane + 32 * i < half) tma_row_mc(c.tmB, st + rdst + i * 4096u, fb, kc * 64, rows[i]);\n      }\n      if (++stage == NS) { stage = 0; phase ^= 1; }\n    }\n  }\n}\n\n\n// A wide item is 128 weight rows x up to 256 tokens. Each consumer WG owns\n// one m64nTN accumulator. K1\'s 64 physical rows are 32 gate/up pairs.\ntemplate <int MODE, int TN>\n__device__ __forceinline__ void consume_tile(const Ctx& c, const Meta& m, u32& stage, u32& phase) {\n  constexpr int NA = TN / 2;\n  extern __shared__ char smem_raw[];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, w4 = warp & 3;\n  const int g = lane >> 2, t = lane & 3, ptid = tid & 127;\n  const u32 full0 = c.bars, empty0 = c.bars + NS * 8;\n  const int j = m.j, cnt_e = m.cnt, base = m.base, tok0 = m.tok0;\n  const int wt = m.j * 8 + wg * 4 + w4;\n  const float sc = m.sc;\n  float acc[NA];\n#pragma unroll\n  for (int i = 0; i < NA; ++i) acc[i] = 0.f;\n  u32 af[2][4];\n  const u32 rw = (4 * wg + w4) * 512 + lane * 16;\n  const u32 rs = (4 * wg + w4) * 64 + g * 8;\n  u32 prev = 0;\n  for (int kc = 0; kc < 64; ++kc) {\n    mbar_wait(full0 + stage * 8, phase);\n    fence_proxy_async();\n    const u32 stg = c.sbase + stage * STG;\n    const u32 wst = stg + 32768;\n    const uint4 W = lds128(wst + rw);\n    const uint2 S = lds64(wst + 4096 + rs);\n    const u32 sw[2] = {S.x, S.y};\n    const u32 ww[4] = {W.x, W.y, W.z, W.w};\n#pragma unroll\n    for (int s = 0; s < 4; ++s) {\n      const u32 q = sw[s >> 1];\n      // B: bit-permuted scale bytes (_sdn_permute): rows A/B of step s as one bf16x2 (A low, B high), x 2^-12\n      const u32 g0 = sg_pair((s & 1) ? __funnelshift_l(q, q, 8) : q, 0x70007000u);\n      decode_word_h(ww[s], g0, af[s & 1][0], af[s & 1][1], af[s & 1][2], af[s & 1][3]);\n      wg_fence();\n      const u64 desc = make_desc(stg + s * 32);\n      wgmma_n<TN>(acc, af[s & 1][0], af[s & 1][1], af[s & 1][2], af[s & 1][3], desc);\n      wg_commit();\n      wg_wait<1>();\n      if (s == 0 && kc > 0 && lane == 0) { mbar_arrive(empty0 + prev * 8); mbar_arrive_peer(empty0 + prev * 8, c.peer); }\n    }\n    prev = stage;\n    if (++stage == NS) { stage = 0; phase ^= 1; }\n  }\n  wg_wait<0>();\n  if (lane == 0) { mbar_arrive(empty0 + prev * 8); mbar_arrive_peer(empty0 + prev * 8, c.peer); }\n#pragma unroll\n  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");\n  // Reuse 16KB per WG for consecutive 128-token output slices, so the\n  // four-stage 37KB input ring fits comfortably within Hopper\'s smem limit.\n  char* sa = smem_raw + (c.sbase - smem_u32(smem_raw)) + NS * STG + wg * 16384;\n#pragma unroll\n  for (int nb = 0; nb < TN; nb += 128) {\n    constexpr int NE = TN < 128 ? TN : 128;\n    if constexpr (MODE == 1) {\n      u16* inter = (u16*)c.outp;\n#pragma unroll\n      for (int jj = 0; jj < NE / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const int ai = 4 * (jj + nb / 8);\n          const float gt = bf2f(f2bf(acc[ai + qq] * sc));\n          const float up = bf2f(f2bf(acc[ai + 2 + qq] * sc));\n          *(u16*)(sa + rl * 128 + ((w4 ^ (rl & 7)) << 4) + g * 2) = (u16)f2bf(silu(gt) * up);\n        }\n      }\n      bar_wg(1 + wg);\n#pragma unroll\n      for (int i = 0; i < NE / 32; ++i) {\n        const int v = ptid + 128 * i, row = v >> 2, cc = v & 3;\n        if (tok0 + nb + row < cnt_e) {\n          const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));\n          *(uint4*)(inter + (long long)(base + tok0 + nb + row) * 4096 + 64 * j + wg * 32 + cc * 8) = d;\n        }\n      }\n      bar_wg(1 + wg);\n    } else {\n      u16* y = (u16*)c.outp;\n      // Norm is reduced by combine_fusednorm from these materialized BF16 y values.\n      const int c0 = w4 * 2;\n#pragma unroll\n      for (int jj = 0; jj < NE / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const int ai = 4 * (jj + nb / 8);\n          const u32 yb0 = f2bf(acc[ai + qq] * sc), yb1 = f2bf(acc[ai + 2 + qq] * sc);\n          *(u16*)(sa + rl * 128 + ((c0 ^ (rl & 7)) << 4) + g * 2) = (u16)yb0;\n          *(u16*)(sa + rl * 128 + (((c0 + 1) ^ (rl & 7)) << 4) + g * 2) = (u16)yb1;\n        }\n      }\n      bar_wg(1 + wg);\n#pragma unroll\n      for (int i = 0; i < NE / 16; ++i) {\n        const int v = ptid + 128 * i, row = v >> 3, cc = v & 7;\n        if (tok0 + nb + row < cnt_e) {\n          const int tl = cc >> 1;\n          const int gcol = 16 * (j * 8 + wg * 4 + tl) + (cc & 1) * 8;\n          const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));\n          *(uint4*)(y + (long long)(base + tok0 + nb + row) * 4096 + gcol) = d;\n        }\n      }\n      bar_wg(1 + wg);\n    }\n  }\n}\n\ntemplate <int MODE>\n__device__ __forceinline__ void run(const uint4* __restrict__ Wr, const uint2* __restrict__ Sr, const char* __restrict__ bsrc,\n    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss, int* __restrict__ meta, int local_start, int M,\n    const CUtensorMap* tmB, const CUtensorMap* tmW, const CUtensorMap* tmS,\n    const CUtensorMap* tb0, const CUtensorMap* tb1, const CUtensorMap* tb2, const CUtensorMap* tb3) {\n  constexpr int NJ = (MODE == 1 ? 512 : 256) / 8;\n  extern __shared__ char smem_raw[];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  u32 sbase = smem_u32(smem_raw);\n  sbase = (sbase + 1023u) & ~1023u;\n  char* sp = smem_raw + (sbase - smem_u32(smem_raw)) + NS * STG + 2 * 16384;\n  ActInfo* s_info = (ActInfo*)sp;\n  int* s_pref = (int*)(s_info + (SM_ACT + 1));\n  u32 bars = smem_u32(s_pref + (SM_ACT + 8));\n  bars = (bars + 7u) & ~7u;\n  __shared__ int s_wsum[8], s_work_item;\n  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);\n  const int n_act = meta[0];\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) { mbar_init(bars + s * 8, 1); mbar_init(bars + NS * 8 + s * 8, 16); }\n    // These two barriers fit in the existing 64-byte allocation tail.\n    mbar_init(bars + NS * 16, 1);       // producer publishes an item or sentinel\n    mbar_init(bars + NS * 16 + 8, 8);   // one acknowledgement per consumer warp\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  // tile prefix (token tiles of up to 128 per active expert)\n  {\n    int cc = 0, v = 0;\n    if (tid < n_act) { s_info[tid] = ginfo[tid]; cc = (ginfo[tid].cnt + 255) >> 8; }\n    v = cc;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int tt = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += tt; }\n    if (lane == 31 && tid < 256) s_wsum[warp] = v;\n    __syncthreads();\n    int off = 0;\n    for (int w = 0; w < min(warp, 8); ++w) off += s_wsum[w];\n    if (tid < n_act) s_pref[tid] = off + v - cc;\n    if (tid == 0) { int tot = 0; for (int w = 0; w < 8; ++w) tot += s_wsum[w]; s_pref[n_act] = tot; }\n    __syncthreads();\n  }\n  Ctx c;\n  c.Wr = Wr; c.Sr = Sr; c.bsrc = bsrc; c.outp = outp; c.nw = nw; c.ss = ss; c.row_tok = meta + META_POS + M * 8;\n  c.local_start = local_start; c.n_act = n_act; c.total = s_pref[n_act] * NJ; c.sbase = sbase; c.bars = bars; c.s_info = s_info; c.s_pref = s_pref;\n  // Both route paths zero meta[1] and meta[2] on every call/graph replay.\n  // Separate phase counters avoid any dependency on another CTA\'s progress.\n  c.queue = meta + MODE; c.work_item = &s_work_item;\n  c.tmB = tmB; c.tmW = tmW; c.tmS = tmS; c.tmBx0 = tb0; c.tmBx1 = tb1; c.tmBx2 = tb2; c.tmBx3 = tb3;\n  c.rank = (int)cl_rank(); c.peer = c.rank ^ 1; c.cid = (int)cl_id(); c.ncl = (int)cl_n();\n  cl_sync();   // peer barriers initialized before any multicast or remote arrive\n  if (tid >= 256) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;");\n    producer<MODE>(c);\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");\n    u32 stage = 0, phase = 0;\n    const int npair = c.total >> 1;\n    for (int pi = c.cid; pi < npair; pi += c.ncl) {\n      const int item = (pi / (NJ / 2)) * NJ + 2 * (pi % (NJ / 2)) + c.rank;\n      const Meta m = mkm<MODE>(c, item);\n      if (m.nu == 8) consume_tile<MODE, 256>(c, m, stage, phase);\n      else if (m.nu == 4) consume_tile<MODE, 128>(c, m, stage, phase);\n      else if (m.nu == 2) consume_tile<MODE, 64>(c, m, stage, phase);\n      else consume_tile<MODE, 32>(c, m, stage, phase);\n    }\n  }\n  cl_sync();   // no CTA leaves while its peer may still multicast into it or arrive on its barriers\n}\n\n// ---- route_big: M up to 16384 (P = 8M pairs). rb1: per-block histogram + global offsets; rb2: sort/scan (1 CTA); rb3: scatter.\nextern "C" __global__ void __launch_bounds__(1024)\nrb1(const int* __restrict__ ids, int P, int local_start, int local_count, int* __restrict__ cnt, int* __restrict__ rk, int chunk) {\n  __shared__ int s_h[LC_MAX], s_off[LC_MAX];\n  const int tid = threadIdx.x;\n  if (tid < LC_MAX) s_h[tid] = 0;\n  __syncthreads();\n  const int i0 = blockIdx.x * chunk, i1 = min(P, i0 + chunk);\n  for (int i = i0 + tid; i < i1; i += blockDim.x) {\n    int e = ids[i] - local_start; int r = -1;\n    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_h[e], 1);\n    rk[i] = r;\n  }\n  __syncthreads();\n  if (tid < local_count) s_off[tid] = s_h[tid] ? atomicAdd(&cnt[tid], s_h[tid]) : 0;\n  __syncthreads();\n  for (int i = i0 + tid; i < i1; i += blockDim.x) {\n    int r = rk[i];\n    if (r >= 0) rk[i] = r + s_off[ids[i] - local_start];\n  }\n}\nextern "C" __global__ void __launch_bounds__(256)\nrb2(const int* __restrict__ cnt, int local_start, int local_count, int* __restrict__ meta, int* __restrict__ ebase,\n    const float* __restrict__ gs1, const float* __restrict__ gs2) {\n  __shared__ int s_cnt[LC_MAX], s_ac[LC_MAX], s_ae[LC_MAX], s_wsum[8], s_nact;\n  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;\n  s_cnt[tid] = tid < local_count ? cnt[tid] : 0; s_ac[tid] = 0; s_ae[tid] = 0;\n  if (tid == 0) s_nact = 0;\n  meta[META_DONE + tid] = 0;\n  __syncthreads();\n  const int mc = s_cnt[tid];\n  if (mc > 0) {\n    int a = 0;\n    for (int f = 0; f < LC_MAX; ++f) { int cf = s_cnt[f]; a += (cf > mc) || (cf == mc && f < tid); }\n    s_ac[a] = mc; s_ae[a] = tid;\n    atomicAdd(&s_nact, 1);\n  }\n  __syncthreads();\n  const int c = s_ac[tid];\n  int v = c;\n#pragma unroll\n  for (int d = 1; d < 32; d <<= 1) { int t_ = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += t_; }\n  if (lane == 31) s_wsum[wid] = v;\n  __syncthreads();\n  int xr = v - c;\n  for (int w = 0; w < wid; ++w) xr += s_wsum[w];\n  const int n = s_nact;\n  ActInfo* info = (ActInfo*)(meta + META_INFO);\n  ActInfo ai; ai.pad0 = 0; ai.pad1 = 0;\n  if (tid < n) {\n    ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = 0;\n    ai.sc1 = gs1[local_start + ai.e] * 256.f; ai.sc2 = gs2[local_start + ai.e] * 256.f;\n    info[tid] = ai;\n    ebase[ai.e] = xr;\n    if (n == LC_MAX && tid == LC_MAX - 1) { ai.e = 0; ai.cnt = 0; ai.base = xr + c; ai.sc1 = 0.f; ai.sc2 = 0.f; info[LC_MAX] = ai; }\n  } else if (tid == n) {\n    ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = 0; ai.sc1 = 0.f; ai.sc2 = 0.f; info[n] = ai;\n  }\n  if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; }\n  if (tid == 255) meta[3] = xr + c;\n}\nextern "C" __global__ void __launch_bounds__(256)\nrb3(const int* __restrict__ ids, const int* __restrict__ rk, const int* __restrict__ ebase, int P, int local_start,\n    int* __restrict__ meta, float* __restrict__ ss) {\n  int* pos = meta + META_POS;\n  int* row_tok = meta + META_POS + P;\n  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {\n    int r = rk[i], p = -1;\n    if (r >= 0) { p = ebase[ids[i] - local_start] + r; row_tok[p] = i >> 3; }\n    pos[i] = p; ss[i] = 0.f;\n  }\n}\n\nextern "C" __global__ void __launch_bounds__(384, 1)\nk1(const uint4* W, const uint2* S, const char* x, char* inter, int* meta, int local_start, int M,\n   const __grid_constant__ CUtensorMap tmB, const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmS) {\n  run<1>(W, S, x, inter, nullptr, nullptr, meta, local_start, M, &tmB, &tmW, &tmS, nullptr, nullptr, nullptr, nullptr);\n}\nextern "C" __global__ void __launch_bounds__(384, 1)\nk2(const uint4* W, const uint2* S, const char* inter, char* y, const u16* nw, float* ss, int* meta, int local_start, int M,\n   const __grid_constant__ CUtensorMap tmB, const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmS,\n   const __grid_constant__ CUtensorMap tmB16, const __grid_constant__ CUtensorMap tmB32, const __grid_constant__ CUtensorMap tmB64, const __grid_constant__ CUtensorMap tmB128) {\n  run<2>(W, S, inter, y, nw, ss, meta, local_start, M, &tmB, &tmW, &tmS, &tmB16, &tmB32, &tmB64, &tmB128);\n}\n\n// Finish norm and weighted route combination using the BF16 y values loaded once.\n// Each CTA handles one token; all threads follow the same route-presence branch.\nextern "C" __global__ void __launch_bounds__(256)\ncombine_fusednorm(const u16* __restrict__ y, const float* __restrict__ ss_unused,\n                 const int* __restrict__ meta, const float* __restrict__ tw,\n                 const u16* __restrict__ nw, u16* __restrict__ out, int M) {\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int* pos = meta + META_POS;\n  // Distinct slots per route prevent a later route overwriting a norm while a\n  // slower warp is still reading it, without a third CTA barrier per route.\n  __shared__ float norm[8][8];\n  float wv[16], acc[16];\n  const uint4* wp = (const uint4*)(nw + tid * 16);\n  const uint4 wa = wp[0], wb = wp[1];\n  const u32 wr_[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};\n#pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16);\n    acc[2 * i] = 0.f; acc[2 * i + 1] = 0.f;\n  }\n  for (int s = 0; s < 8; ++s) {\n    const int r = pos[t * 8 + s];\n    if (r >= 0) {\n      const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);\n      const uint4 a = yp[0], b = yp[1];\n      const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};\n      float z[16], p = 0.f;\n#pragma unroll\n      for (int i = 0; i < 8; ++i) {\n        z[2 * i] = bf2f(yr[i] & 0xffffu) * wv[2 * i];\n        z[2 * i + 1] = bf2f(yr[i] >> 16) * wv[2 * i + 1];\n        p += z[2 * i] * z[2 * i] + z[2 * i + 1] * z[2 * i + 1];\n      }\n#pragma unroll\n      for (int d = 16; d > 0; d >>= 1) p += __shfl_down_sync(0xffffffffu, p, d);\n      if (lane == 0) norm[s][warp] = p;\n      __syncthreads();\n      if (warp == 0) {\n        float q = lane < 8 ? norm[s][lane] : 0.f;\n#pragma unroll\n        for (int d = 4; d > 0; d >>= 1) q += __shfl_down_sync(0xffffffffu, q, d);\n        if (lane == 0) norm[s][0] = q;\n      }\n      __syncthreads();\n      const float coef = tw[t * 8 + s] * rsqrtf(norm[s][0] * (1.f / 4096.f) + 1e-8f);\n#pragma unroll\n      for (int i = 0; i < 16; ++i) acc[i] += coef * z[i];\n    }\n  }\n  uint4 o[2];\n  u32* op = (u32*)o;\n#pragma unroll\n  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);\n  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);\n  dst[0] = o[0]; dst[1] = o[1];\n}\n'
_wwmc__MOD = {}


def _wwmc__module(didx):
    m = _wwmc__MOD.get(didx)
    if m is None:
        src = _wwmc_SRC.replace('%NS%', str(_ww_NS)).replace('%WGMMA%', _wg__wgmma_asm())
        cubin, _ = _cc.compile_using_nvrtc(src, options=('--std=c++17', '--gpu-architecture=sm_90a', '-lineinfo'))
        with cupy.cuda.Device(didx):
            mod = _cf.Module()
            mod.load(cubin)
            fns = {}
            for n in ('k1', 'k2'):
                f = mod.get_function(n)
                err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _ww_SMEM)
                assert err == cu.CUresult.CUDA_SUCCESS, err
                fns[n] = f
        m = (mod, fns)
        _wwmc__MOD[didx] = m
    return m[1]


# ---- B 2026-10-27: 2-CTA cluster TMA-multicast launch of the wide (M > 16384) prefill MoE kernels.
_mc_lib = ctypes.CDLL('libcuda.so.1')
_mc_encode = _mc_lib.cuTensorMapEncodeTiled
_mc_encode.restype = ctypes.c_int
_mc_encode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                       ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_mc_WMAPS = {}
_mc_NCL = {}


def _mc_map(ptr, dtype, dims, strides, box, swizzle):
    storage = ctypes.create_string_buffer(192)
    addr = (ctypes.addressof(storage) + 63) & ~63
    n = len(dims)
    err = _mc_encode(addr, int(dtype), n, ptr, (ctypes.c_uint64 * n)(*dims), (ctypes.c_uint64 * (n - 1))(*strides),
                     (ctypes.c_uint32 * n)(*box), (ctypes.c_uint32 * n)(*([1] * n)),
                     int(cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE), int(swizzle),
                     int(cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     int(cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE))
    if err:
        raise RuntimeError(f'cuTensorMapEncodeTiled failed: {err}')
    return storage, addr


def _mc_rows_map(t):
    R, K = t.shape
    return _mc_map(t.data_ptr(), cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, (K, R), (K * 2,), (64, 1),
                   cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B)


def _mc_weight_maps(st, name):
    key = (name, st[name + '_w'].data_ptr(), st[name + '_s'].data_ptr())
    m = _mc_WMAPS.get(key)
    if m is None:
        w, s = st[name + '_w'], st[name + '_s']
        tiles = w.shape[0] * w.shape[1]
        u32 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32
        none = cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE
        mw = _mc_map(w.data_ptr(), u32, (128, 64, tiles), (512, 32768), (128, 1, 8), none)
        ms = _mc_map(s.data_ptr(), u32, (16, 64, tiles), (64, 4096), (16, 1, 8), none)
        m = (mw, ms)
        _mc_WMAPS[key] = m
    return m


def _mc_ncl(fn, didx, smem):
    n = _mc_NCL.get(didx)
    if n is None:
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = 2 * _md__SMS[didx], 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 384, 1, 1
        cfg.sharedMemBytes = smem
        a = cu.CUlaunchAttribute()
        a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = 2, 1, 1
        cfg.attrs = [a]; cfg.numAttrs = 1
        err, n = cu.cuOccupancyMaxActiveClusters(cu.CUfunction(fn.ptr), cfg)
        if err != cu.CUresult.CUDA_SUCCESS or n < 1:
            n = _md__SMS[didx] // 2
        n = min(int(n), _md__SMS[didx] // 2)
        _mc_NCL[didx] = n
    return n


def _mc_launch(fn, ncl, smem, stream_ptr, ptrs, ints, maps):
    vals = [ctypes.c_void_p(int(p)) for p in ptrs] + [ctypes.c_int(int(i)) for i in ints]
    addrs = [ctypes.addressof(v) for v in vals] + [m[1] for m in maps]
    params = (ctypes.c_void_p * len(addrs))(*addrs)
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = 2 * ncl, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 384, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = cu.CUstream(stream_ptr)
    a = cu.CUlaunchAttribute()
    a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = 2, 1, 1
    cfg.attrs = [a]; cfg.numAttrs = 1
    err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), ctypes.addressof(params), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'cuLaunchKernelEx failed: {err}')


# ---- B 2026-10-27: 3D TMA maps of the repacked NVFP4 weight words / scale bytes (box = one item's tiles at one kc).
_TW_MAPS = {}


def _tw_maps(st, name, ntile):
    key = (name, ntile, st[name + '_w'].data_ptr(), st[name + '_s'].data_ptr())
    m = _TW_MAPS.get(key)
    if m is None:
        w, s = st[name + '_w'], st[name + '_s']
        tiles = w.shape[0] * w.shape[1]
        u32 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32
        none = cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE
        m = (_mc_map(w.data_ptr(), u32, (128, 64, tiles), (512, 32768), (128, 1, ntile), none),
             _mc_map(s.data_ptr(), u32, (16, 64, tiles), (64, 4096), (16, 1, ntile), none))
        _TW_MAPS[key] = m
    return m


# ---- B 2026-10-27: expert-sorted MoE input for the k1 TMA boxes (norm fused: F.rms_norm order, see xnorm_scatter).
def _xs_scatter(didx, sp, x, st, meta, xs, M, xs_norm):
    f = _wg__module(didx)['xnorm_scatter']
    if xs_norm is None:   # harness path: x already normalized -> copy rows to their sorted positions
        w_ptr, eps, do_norm = x.data_ptr(), 0.0, 0
    else:
        w_ptr, eps, do_norm = xs_norm[0].data_ptr(), float(xs_norm[1]), 1
    vals = [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w_ptr), ctypes.c_void_p(meta.data_ptr()), ctypes.c_void_p(xs.data_ptr()),
            ctypes.c_float(eps), ctypes.c_int(do_norm)]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    err, = cu.cuLaunchKernel(cu.CUfunction(f.ptr), M, 1, 1, _XS_NT, 1, 1, 0, cu.CUstream(sp), ctypes.addressof(params), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'cuLaunchKernel xnorm_scatter failed: {err}')


_XS_NT = 128


def _tw_launch(fn, grid, smem, stream_ptr, ptrs, ints, maps):
    vals = [ctypes.c_void_p(int(p)) for p in ptrs] + [ctypes.c_int(int(i)) for i in ints]
    addrs = [ctypes.addressof(v) for v in vals] + [m[1] for m in maps]
    params = (ctypes.c_void_p * len(addrs))(*addrs)
    err, = cu.cuLaunchKernel(cu.CUfunction(fn.ptr), grid, 1, 1, 384, 1, 1, smem, cu.CUstream(stream_ptr), ctypes.addressof(params), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'cuLaunchKernel failed: {err}')


def _mc_box_map(t, rows):
    R, K = t.shape
    return _mc_map(t.data_ptr(), cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, (K, R), (K * 2,), (64, rows),
                   cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B)


def _mc_launch_k(fns, didx, smem, sp, st, x, inter, y, ss, meta, ls, M, xs_norm=None):
    i32 = np.int32
    nsm = _md__SMS[didx]
    _xs_scatter(didx, sp, x, st, meta, y, M, xs_norm)
    _tw_launch(fns['k1'], nsm, smem, sp, (st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), y.data_ptr(), inter.data_ptr(), meta.data_ptr()), (ls, M), _tw_maps(st, 'w13', 8) + tuple(_mc_box_map(y, r) for r in (32, 64, 128, 256)))
    mf = _wwmc__module(didx)
    ncl = _mc_ncl(mf['k2'], didx, smem)
    w2, s2 = _mc_weight_maps(st, 'w2')
    bi = _mc_rows_map(inter)
    boxes = tuple(_mc_box_map(inter, r) for r in (16, 32, 64, 128))
    _mc_launch(mf['k2'], ncl, smem, sp, (st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), inter.data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr()),
               (ls, M), (bi, w2, s2) + boxes)

def _ww__module(didx):
    m = _ww__MOD.get(didx)
    if m is None:
        src = _ww_SRC.replace('%NS%', str(_ww_NS)).replace('%WGMMA%', _wg__wgmma_asm())
        cubin, _ = _cc.compile_using_nvrtc(src, options=('--std=c++17', '--gpu-architecture=sm_90a', '-lineinfo'))
        with cupy.cuda.Device(didx):
            mod = _cf.Module()
            mod.load(cubin)
            fns = {}
            for n in ('k1', 'k2', 'rb1', 'rb2', 'rb3', 'combine_fusednorm'):
                f = mod.get_function(n)
                if n in ('k1', 'k2'):
                    err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _ww_SMEM)
                    assert err == cu.CUresult.CUDA_SUCCESS, err
                fns[n] = f
        m = (mod, fns)
        _ww__MOD[didx] = m
    return m[1]

# ======================================================================
# glue: experts via the wgmma size-class MoE (_wg_); the _md_ module supplies the route kernel
# ======================================================================
_MAX_CHUNK = 16384
_BASE_PREPARE = prepare


def prepare(weights):
    state = _BASE_PREPARE(weights)
    # Output columns [hi.T | lo.T]: one GEMM, with no change to the split.
    state["router_hilo_t"] = torch.cat(
        (state.pop("router_hi_t"), state.pop("router_lo_t")), dim=1)
    mw = dict(weights)
    mw["post_norm_w"] = weights["post_expert_norm"]
    state["moe_wg"] = _wg_prepare(mw)
    state["xs_norm_w"] = state["pre_expert_norm"]._get_effective_weight().detach().to(torch.bfloat16).contiguous()
    torch.cuda.synchronize()
    return state


def _experts(x, topk_weights, topk_ids, state):
    data = {"hidden_states": x.contiguous(), "topk_ids": topk_ids.to(torch.int32).contiguous(),
            "topk_weights": topk_weights.to(torch.float32).contiguous(),
            "config": {"local_start": 0, "local_count": LOCAL_EXPERTS, "top_k": TOP_K,
                       "d_hidden": D_EXPERT, "d_expert": D_EXPERT}}
    M = x.shape[0]
    if M <= _MAX_CHUNK:
        return _wg_kernel_fn(data, state["moe_wg"])
    # more than 16384 tokens in total (batch x q_len): the MoE is per-token, so run it in 16384-token row chunks
    outs = []
    for s in range(0, M, _MAX_CHUNK):
        e = min(s + _MAX_CHUNK, M)
        outs.append(_wg_kernel_fn({**data, "hidden_states": data["hidden_states"][s:e], "topk_ids": data["topk_ids"][s:e],
                                   "topk_weights": data["topk_weights"][s:e]}, state["moe_wg"]))
    return torch.cat(outs)

# B: FA3 exact rescale skip plus BF16 per-head output RMS/gate epilogue.
_BFA_TAG = '5332b6cb95c6'
_BFA_FILES = {}  # B 2026-10-31 slim: owned-FA3 sources removed (1 MB submission limit); see w-B/slim/slim.py
_BFA_CU = ''  # B 2026-10-31 slim: removed with _BFA_FILES
_BFA_CPP = r'''#include <torch/extension.h>
#include <optional>
#include <vector>
std::vector<int64_t> bfa_configure(at::Tensor anchor);
at::Tensor bfa_fwd(at::Tensor q, at::Tensor k, at::Tensor v,
                   at::Tensor cuq, at::Tensor usedk,
                   std::optional<at::Tensor> qd, std::optional<at::Tensor> kd,
                   std::optional<at::Tensor> vd, int64_t max_q,
                   double softmax_scale, int64_t grid_ctas);

at::Tensor bfa_fwd_gate(at::Tensor q, at::Tensor k, at::Tensor v,
                   at::Tensor cuq, at::Tensor usedk,
                   std::optional<at::Tensor> qd, std::optional<at::Tensor> kd,
                   std::optional<at::Tensor> vd, int64_t max_q,
                   double softmax_scale, int64_t grid_ctas, at::Tensor gate);
'''
_BFA_FLAGS = ['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--expt-relaxed-constexpr', '--expt-extended-lambda', '--use_fast_math', '-DCUTE_USE_PACKED_TUPLE=1', '-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1', '-DCUTLASS_VERSIONS_GENERATED', '-DCUTLASS_ENABLE_GDC_FOR_SM90', '-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED', '-DFLASHATTENTION_DISABLE_BACKWARD', '-DFLASHATTENTION_DISABLE_DROPOUT', '-DFLASHATTENTION_DISABLE_FP16', '-DFLASHATTENTION_DISABLE_SM8x', '-DFLASHATTENTION_DISABLE_SPARSE_MASK', '-DFLASHATTENTION_VARLEN_ONLY', '-DNDEBUG', '-DCUTLASS_DEBUG_TRACE_LEVEL=0', '-DFLASHATTENTION_DISABLE_UNEVEN_K', '-DFLASHATTENTION_DISABLE_HDIMDIFF64', '-DFLASHATTENTION_DISABLE_HDIMDIFF192', '-Xcompiler=-fno-strict-aliasing', '-Xcompiler=-fvisibility=hidden', '-DBFA_BN=160', '-DBFA_SKIP_RESCALE', '-DBFA_FUSE_NORM_GATE']
_BFA = {}
_BFA_STOCK_FA3 = flash_attn_with_kvcache


def _bfa_build(device):
    import importlib.util
    import os
    import tempfile
    from torch.utils.cpp_extension import load_inline
    root = tempfile.mkdtemp(prefix="okc_bfa_")
    inc = os.path.join(root, "hopper")
    os.makedirs(inc)
    for name, text in _BFA_FILES.items():
        with open(os.path.join(inc, name), "w") as f:
            f.write(text)
    spec = importlib.util.find_spec("deep_gemm")
    cutlass_inc = os.path.join(list(spec.submodule_search_locations)[0], "include")
    build = os.path.join(root, "build")
    os.makedirs(build)
    mod = load_inline(
        name="okc_bfa_" + _BFA_TAG, cpp_sources=_BFA_CPP, cuda_sources=_BFA_CU,
        functions=["bfa_configure", "bfa_fwd", "bfa_fwd_gate"], extra_include_paths=[inc, cutlass_inc],
        extra_cflags=["-O3", "-std=c++20", "-fvisibility=hidden"], extra_cuda_cflags=list(_BFA_FLAGS),
        with_cuda=True, verbose=False, build_directory=build)
    cfg = mod.bfa_configure(torch.empty(1, device=device))
    return {"mod": mod, "grid": int(cfg[5]), "sms": int(cfg[4])}


_BFA_PREV_PREPARE = prepare


def prepare(weights):
    state = _BFA_PREV_PREPARE(weights)
    device = weights["qkv_gate"].device
    try:
        if _vjp_skip_bfa(device):  # okc-kernels/B vjport: the port takes every full-attention scored shape
            print("okc-kernels/B vjport: owned FA3 (BFA) build skipped", flush=True)
        else:
            _BFA[device.index] = _bfa_build(device)
    except Exception as exc:  # keep the stock FA3 path
        print("okc-kernels/B: owned FA3 build failed, stock FA3 kept:", type(exc).__name__, str(exc)[:400])
    torch.cuda.synchronize()
    return state


_BFA_KEYS = {"q", "k_cache", "v_cache", "page_table", "cache_seqlens", "cu_seqlens_q", "max_seqlen_q",
             "softmax_scale", "causal", "window_size", "scheduler_metadata", "k_descale", "v_descale"}


def _bfa_gate_attention(gate, *args, **kw):
    q = kw.get("q")
    bfa = _BFA.get(q.device.index) if (not args and q is not None and q.is_cuda) else None
    if (bfa is not None and set(kw) <= _BFA_KEYS and kw.get("page_table") is None and kw.get("causal") is True
            and tuple(kw.get("window_size", (-1, -1))) == (-1, -1) and kw.get("scheduler_metadata") is None
            and kw.get("k_descale") is None and kw.get("v_descale") is None):
        k, v, cuq, used = kw["k_cache"], kw["v_cache"], kw.get("cu_seqlens_q"), kw.get("cache_seqlens")
        max_q = kw.get("max_seqlen_q")
        if (cuq is not None and used is not None and max_q is not None and q.dtype == torch.float8_e4m3fn
                and q.dim() == 3 and q.shape[1] == 16 and q.shape[2] == 64 and q.is_contiguous()
                and k.dtype == torch.float8_e4m3fn and v.dtype == torch.float8_e4m3fn and k.dim() == 4
                and k.shape[2] == 2 and k.shape[3] == 64 and v.shape == k.shape and k.is_contiguous() and v.is_contiguous()
                and cuq.dtype == torch.int32 and used.dtype == torch.int32 and k.shape[0] == cuq.numel() - 1
                and used.numel() == k.shape[0]
                and gate.dtype == torch.bfloat16 and gate.device == q.device
                and gate.dim() == 2 and gate.shape == (q.shape[0], 1024) and gate.stride(1) == 1
                and k.shape[0] * ((max_q * 8 + 191) // 192) * 2 >= bfa["sms"]):
            return (bfa["mod"].bfa_fwd_gate(q, k, v, cuq, used, None, None, None, int(max_q),
                                         float(kw["softmax_scale"]), bfa["grid"], gate), True)
    return _BFA_STOCK_FA3(*args, **kw), False





# ======================================================================
# Worker B: MoE route metadata split from the expert GEMMs, so the route kernels can run on the side stream
# ======================================================================
_B_EARLY_ROUTER_MAX = 1024


def _b_route_plan(local_ids, topk_weights, state):
    """Route metadata for _b_route_gemm: the route half of _wg_kernel_fn (same kernels, same buffers)."""
    st = state["moe_wg"]
    ids = local_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    M = ids.shape[0]
    assert M <= _MAX_CHUNK and ids.shape == (M, 8) and tw.shape == (M, 8)
    if '_sdn' in st:
        st = st['_sdn']   # B: x4096 global scales for the permuted-scale decode
    ls, lc = 0, LOCAL_EXPERTS
    dev = ids.device
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty(P, dtype=torch.float32, device=dev)
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    with torch.cuda.device(dev):
        if M > _md_M_MAX:
            fns = _ww__module(didx) if M > 16384 else _wg__module(didx)
            cnt = torch.zeros(256, dtype=torch.int32, device=dev)
            ebase = torch.zeros(256, dtype=torch.int32, device=dev)
            rk = torch.empty(P, dtype=torch.int32, device=dev)
            chunk = 4096
            _md__launch(fns['rb1'], (P + chunk - 1) // chunk, 1024, 0, sp, (ids.data_ptr(), i32(P), i32(ls), i32(lc), cnt.data_ptr(), rk.data_ptr(), i32(chunk)))
            _md__launch(fns['rb2'], 1, 256, 0, sp, (cnt.data_ptr(), i32(ls), i32(lc), meta.data_ptr(), ebase.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr()))
            _md__launch(fns['rb3'], 256, 256, 0, sp, (ids.data_ptr(), rk.data_ptr(), ebase.data_ptr(), i32(P), i32(ls), meta.data_ptr(), ss.data_ptr()))
        else:
            dm = _md__module(4, didx)
            _md__launch(dm.get_function('route_kernel'), 1, 1024, 4 * P, sp, (ids.data_ptr(), i32(M), i32(ls), i32(lc), meta.data_ptr(), ss.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr()))
    return meta, ss, tw, M, ls


def _b_route_gemm(x, plan, state, xs_norm=None):
    """The expert half of _wg_kernel_fn: k1, k2 and the fused post-expert norm combine on the given metadata."""
    meta, ss, tw, M, ls = plan
    st = state["moe_wg"]
    if '_sdn' in st:
        st = st['_sdn']   # B: permuted scale bytes
    x = x.contiguous()
    assert x.shape == (M, _wg_H) and x.dtype == torch.bfloat16
    dev = x.device
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    fns = _ww__module(didx) if M > 16384 else _wg__module(didx)
    moe_smem = _ww_SMEM if M > 16384 else _wg_SMEM
    inter = torch.empty((P, _wg_I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, _wg_H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, _wg_H), dtype=torch.bfloat16, device=dev)
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    nsm = _md__SMS[didx]
    with torch.cuda.device(dev):
        if M > 16384:
            _mc_launch_k(fns, didx, moe_smem, sp, st, x, inter, y, ss, meta, ls, M, xs_norm)
        else:
            _xs_scatter(didx, sp, x, st, meta, y, M, xs_norm)
            if M <= 3072:   # B mix: fused k1+k2 wg launch up to 3072 (judge-like routings: T3012 MoE -1.2..1.5%)
                done_fz = torch.zeros(((M * 8 + 127) // 128) + 64, dtype=torch.int32, device=x.device)
                _tw_launch(fns['kfz'], nsm, moe_smem, sp,
                           (_c1_buf(st, 'w13').data_ptr(), st['w13_s'].data_ptr(), y.data_ptr(), inter.data_ptr(), _c1_buf(st, 'w2').data_ptr(), st['w2_s'].data_ptr(),
                            y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr(), done_fz.data_ptr()), (ls, M),
                           _tw_maps(st, 'w13', 16) + tuple(_mc_box_map(y, r) for r in (8, 16, 32, 64, 128))
                           + _tw_maps(st, 'w2', 16) + tuple(_mc_box_map(inter, r) for r in (8, 16, 32, 64, 128)))
            else:
                _tw_launch(fns['k1'], nsm, moe_smem, sp, (st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), y.data_ptr(), inter.data_ptr(), meta.data_ptr()), (ls, M), _tw_maps(st, 'w13', 16) + tuple(_mc_box_map(y, r) for r in (8, 16, 32, 64, 128)))
                _tw_launch(fns['k2'], nsm, moe_smem, sp, (st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), inter.data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr()), (ls, M), _tw_maps(st, 'w2', 16) + tuple(_mc_box_map(inter, r) for r in (8, 16, 32, 64, 128)))
        _md__launch(fns['combine_fusednorm'], M, 256, 0, sp, (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M)))
    return out


# ======================================================================
# B 2026-10-27: prefill dense projections through cuBLASLt (algorithm per (GEMM, M) chosen in prepare)
# lt_plan.cpp: cuBLASLt enumerator by okc-kernels/codex (w-codex/prefill-dense), used unchanged.
# ======================================================================
_LT_CPP = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <cublasLt.h>\n#include <algorithm>\n#include <array>\n#include <memory>\n#include <set>\n#include <vector>\n\n#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)\n\nusing Config = std::array<int64_t, 9>;\n\nConfig config_of(const cublasLtMatmulAlgo_t& a) {\n  Config c{};\n  for (int i = 0; i < 9; ++i) {\n    size_t written = 0;\n    if (i >= 7) {\n      uint16_t value = 0;\n      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,\n                                          &value, sizeof(value), &written);\n      c[i] = value;\n    } else {\n      uint32_t value = 0;\n      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,\n                                          &value, sizeof(value), &written);\n      c[i] = value;\n    }\n  }\n  return c;\n}\n\nbool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {\n  if (attr >= 7) {\n    uint16_t v = value;\n    return cublasLtMatmulAlgoConfigSetAttribute(&a,\n      (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;\n  }\n  uint32_t v = value;\n  return cublasLtMatmulAlgoConfigSetAttribute(&a,\n    (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;\n}\n\nstd::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {\n  size_t bytes = 0;\n  cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);\n  if (!bytes) return {0};\n  std::vector<uint32_t> values(bytes / sizeof(uint32_t));\n  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, values.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS)\n    return {0};\n  return values;\n}\n\nuint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {\n  uint32_t v = 0;\n  size_t written = 0;\n  cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &written);\n  return v;\n}\n\nstruct LtContext {\n  cublasLtHandle_t handle = nullptr;\n  torch::Tensor workspace;\n  explicit LtContext(torch::Tensor ws) : workspace(ws) {\n    c10::cuda::CUDAGuard guard(ws.device());\n    LT_OK(cublasLtCreate(&handle));\n  }\n  ~LtContext() { if (handle) cublasLtDestroy(handle); }\n};\n\nstruct LtPlan {\n  std::shared_ptr<LtContext> context;\n  cublasLtMatmulDesc_t operation = nullptr;\n  cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;\n  torch::Tensor weight, bias;\n  int m, n, k, layout, epilogue;\n  std::vector<cublasLtMatmulAlgo_t> algorithms;\n  std::vector<size_t> workspaces;\n  std::set<Config> seen;\n  std::vector<std::vector<int64_t>> diagnostics;\n  int checked = 0, heuristic_count = 0, id_count = 0;\n\n  LtPlan(std::shared_ptr<LtContext> ctx, torch::Tensor w, int rows, int cols,\n         int inner, int variant, int epi)\n      : context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant), epilogue(epi) {\n    c10::cuda::CUDAGuard guard(w.device());\n    LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));\n    int8_t fast = 0;\n    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));\n    bool is_row = layout % 2;\n    bool is_packed = layout >= 2;\n    cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;\n    cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;\n    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));\n    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));\n    if (is_row) {\n      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));\n      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n,\n                                      is_packed ? n : k, is_packed ? n : k));\n      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, m, n, n));\n      cublasLtOrder_t order = CUBLASLT_ORDER_ROW;\n      for (auto d : {a_layout, b_layout, d_layout})\n        LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));\n    } else {\n      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k,\n                                      is_packed ? k : n, is_packed ? n : k));\n      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));\n      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, n, m, n));\n    }\n    cublasLtEpilogue_t e = epi ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;\n    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));\n    if (epi) {\n      bias = torch::zeros({std::max(m, n)}, w.options());\n      void* ptr = bias.data_ptr();\n      LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));\n    }\n  }\n\n  ~LtPlan() {\n    if (operation) cublasLtMatmulDescDestroy(operation);\n    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);\n    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);\n    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);\n  }\n\n  bool add(const cublasLtMatmulAlgo_t& algo) {\n    Config c = config_of(algo);\n    if (seen.count(c)) return false;\n    seen.insert(c);\n    ++checked;\n    if (diagnostics.size() < 32) {\n      uint64_t flags = 0;\n      size_t written = 0;\n      int status = cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,\n        &flags, sizeof(flags), &written);\n      std::vector<int64_t> row(c.begin(), c.end());\n      row.push_back(flags);\n      row.push_back(status);\n      diagnostics.push_back(row);\n    }\n    if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)\n      return false;\n    if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;\n    uint64_t flags = 0;\n    size_t written = 0;\n    if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,\n                                         &flags, sizeof(flags), &written) != CUBLAS_STATUS_SUCCESS) return false;\n    if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)\n      return false;\n    // Algo 66 reports INPUT_16F even for CUDA_R_16BF descriptors in cuBLASLt 13.\n    // The descriptors fix BF16 storage; reject TF32 and require FP32 accumulators.\n    if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)\n      return false;\n    cublasLtMatmulHeuristicResult_t result{};\n    if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout,\n                               d_layout, d_layout, &algo, &result) != CUBLAS_STATUS_SUCCESS) return false;\n    if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel())) return false;\n    algorithms.push_back(algo);\n    workspaces.push_back(result.workspaceSize);\n    return true;\n  }\n\n  int restore(std::vector<int64_t> values) {\n    TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");\n    cublasLtMatmulAlgo_t algo{};\n    if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,\n        CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, values[0], &algo) != CUBLAS_STATUS_SUCCESS) return -1;\n    for (int i = 1; i < 9; ++i) {\n      if (!set_config(algo, i, values[i]) && values[i] != 0) return -1;\n    }\n    if (!add(algo)) return -1;\n    return algorithms.size() - 1;\n  }\n\n  void enumerate(bool exhaustive) {\n    c10::cuda::CUDAGuard guard(weight.device());\n    cublasLtMatmulPreference_t pref;\n    LT_OK(cublasLtMatmulPreferenceCreate(&pref));\n    uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;\n    LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,\n                                             &reduction, sizeof(reduction)));\n    for (size_t ws : {size_t(0), size_t(4 << 20), size_t(32 << 20), size_t(128 << 20)}) {\n      ws = std::min(ws, size_t(context->workspace.numel()));\n      LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));\n      std::vector<cublasLtMatmulHeuristicResult_t> result(64);\n      int count = 0;\n      auto rc = cublasLtMatmulAlgoGetHeuristic(context->handle, operation, a_layout, b_layout,\n                                               d_layout, d_layout, pref, 64, result.data(), &count);\n      if (rc != CUBLAS_STATUS_SUCCESS) continue;\n      heuristic_count += count;\n      for (int i = 0; i < count; ++i) if (result[i].state == CUBLAS_STATUS_SUCCESS) add(result[i].algo);\n    }\n    cublasLtMatmulPreferenceDestroy(pref);\n    if (!exhaustive) return;\n    std::array<int, 256> ids{};\n    LT_OK(cublasLtMatmulAlgoGetIds(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,\n      CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids.size(), ids.data(), &id_count));\n    for (int i = 0; i < id_count; ++i) {\n      cublasLtMatmulAlgo_t a{};\n      if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,\n          CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;\n      auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS);\n      auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);\n      for (auto tile : tiles) for (auto stage : stages) {\n        auto b = a;\n        if (!set_config(b, 1, tile) || !set_config(b, 6, stage)) continue;\n        add(b);\n        if (tiles.size() > 100) {\n          for (int cluster : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {\n            auto s = b;\n            if (set_config(s, 8, cluster)) add(s);\n          }\n        }\n      }\n    }\n  }\n\n  void expand(std::vector<int> indices) {\n    for (int index : indices) {\n      auto a = algorithms.at(index);\n      if (cap_int(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&\n          (cap_int(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {\n        for (int split : {2, 3, 4, 6, 8, 12, 16}) {\n          auto b = a;\n          if (set_config(b, 2, split) && set_config(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b);\n        }\n      }\n      auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);\n      for (auto stage : stages) {\n        auto b = a;\n        if (set_config(b, 6, stage)) add(b);\n      }\n      for (int swizzle = 0; swizzle <= int(cap_int(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)); ++swizzle) {\n        for (int custom = 0; custom <= int(cap_int(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX)); ++custom) {\n          for (int cluster : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {\n            auto b = a;\n            if (set_config(b, 4, swizzle) && set_config(b, 5, custom) && set_config(b, 8, cluster)) add(b);\n          }\n        }\n      }\n    }\n  }\n\n  std::vector<std::vector<int64_t>> metadata() const {\n    std::vector<std::vector<int64_t>> result;\n    for (size_t i = 0; i < algorithms.size(); ++i) {\n      Config c = config_of(algorithms[i]);\n      std::vector<int64_t> row(c.begin(), c.end());\n      row.push_back(workspaces[i]);\n      result.push_back(row);\n    }\n    return result;\n  }\n\n  int run(torch::Tensor x, torch::Tensor out, int index) {\n    const float alpha = 1.0f, beta = 0.0f;\n    const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();\n    const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();\n    return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout,\n      &beta, out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algorithms.at(index),\n      context->workspace.data_ptr(), workspaces.at(index), at::cuda::getCurrentCUDAStream(x.get_device())));\n  }\n};\n\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n  m.def("version", []() { return cublasLtGetVersion(); });\n  pybind11::class_<LtContext, std::shared_ptr<LtContext>>(m, "Context")\n    .def(pybind11::init<torch::Tensor>());\n  pybind11::class_<LtPlan, std::shared_ptr<LtPlan>>(m, "Plan")\n    .def(pybind11::init<std::shared_ptr<LtContext>, torch::Tensor, int, int, int, int, int>())\n    .def("enumerate", &LtPlan::enumerate).def("expand", &LtPlan::expand)\n    .def("metadata", &LtPlan::metadata).def("restore", &LtPlan::restore).def("run", &LtPlan::run)\n    .def_readonly("checked", &LtPlan::checked).def_readonly("heuristic_count", &LtPlan::heuristic_count)\n    .def_readonly("diagnostics", &LtPlan::diagnostics)\n    .def_readonly("id_count", &LtPlan::id_count);\n}\n'
_LT = {}
_LT_ROWS = (16384,)   # B: in-layer A/B lt1: picks at 753 lost (turn 1 0.988), 3012 neutral, 16384 won (first turn 1.018)
_LT_SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}


def _lt_time(fn, flush, reps=3):
    import statistics
    fn(); fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.zero_()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    del g
    return statistics.median(ts)


def _lt_build(device, dense):
    import hashlib, json, os, tempfile, time
    from torch.utils.cpp_extension import load_inline
    t0 = time.time()
    root = tempfile.mkdtemp(prefix="okc_lt_")
    ext = load_inline(name="okc_lt_" + hashlib.sha256(_LT_CPP.encode()).hexdigest()[:12], cpp_sources=_LT_CPP,
                      with_cuda=True, extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-l:libcublasLt.so.13"],
                      verbose=False, build_directory=root)
    ctx = ext.Context(torch.empty(128 << 20, device=device, dtype=torch.uint8))
    flush = torch.empty(256 << 20, device=device, dtype=torch.uint8)
    gen = torch.Generator(device=device).manual_seed(20261027)
    plans, report = {}, {}
    for name, (n, k) in _LT_SHAPES.items():
        w = dense[name]
        if tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16 or not w.is_contiguous():
            continue
        wt = w.t().contiguous()
        for m in _LT_ROWS:
            x = torch.randn((m, k), device=device, dtype=torch.bfloat16, generator=gen)
            ref = _gemm(x, w)
            out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
            base_ms = _lt_time(lambda: _gemm(x, w), flush)
            best = None
            for layout in range(4):
                p = ext.Plan(ctx, wt if layout >= 2 else w, m, n, k, layout, 0)
                p.enumerate(False)
                for i in range(len(p.metadata())):
                    if p.run(x, out, i) != 0:
                        continue
                    torch.cuda.synchronize()
                    if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                        continue
                    ms = _lt_time(lambda p=p, i=i: p.run(x, out, i), flush)
                    if best is None or ms < best[0]:
                        best = (ms, layout, i, p)
            if best is not None and best[0] < 0.99 * base_ms:
                plans[(name, m)] = (best[3], best[2], n)
            report["%s_%d" % (name, m)] = (round(base_ms * 1000, 1), None if best is None else round(best[0] * 1000, 1),
                                           None if best is None else best[1])
            del x, ref, out
        del wt
    del flush
    torch.cuda.empty_cache()
    print("okc-kernels/B lt_dense", json.dumps({"build_s": round(time.time() - t0, 1), "chosen": len(plans), "us": report}), flush=True)
    return {"ext": ext, "ctx": ctx, "plans": plans}


def _lt_gemm(name, x, dense):
    lt = _LT.get(x.device.index)
    if lt is not None and x.dim() == 2 and x.is_contiguous() and x.dtype == torch.bfloat16:
        pe = lt["plans"].get((name, x.shape[0]))
        if pe is not None:
            p, i, n = pe
            out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
            if p.run(x, out, i) == 0:
                return out
    return _gemm(x, dense[name])



# B 2026-10-27 17:50Z: pinned T=16384 cuBLASLt configs (w-B/dense/results_h100.json finalists; vjeux/okc-2026 pins the
# same tiles 201 / 29 and reports identical picks on the judge). Prepare-time timing flipped between near-equal configs
# (A/B fz1: first turn -1.4% from a different draw), so these are restored, checked bitwise against F.linear, no timing.
_LT_PIN = {("qkv_gate", 16384): (3, [66, 24, 1, 0, 0, 7, 35, 0, 5]),
           ("o", 16384): (1, [66, 201, 1, 0, 0, 2, 35, 0, 5]),
           ("pooler", 16384): (1, [66, 29, 1, 0, 0, 1, 35, 0, 3]),
           ("unpooler", 16384): (2, [66, 29, 1, 0, 0, 1, 35, 0, 3])}   # best paired ratio per GEMM on the H100


def _lt_build_pinned(device, dense):
    import hashlib, json, tempfile, time
    from torch.utils.cpp_extension import load_inline
    t0 = time.time()
    root = tempfile.mkdtemp(prefix="okc_lt_")
    ext = load_inline(name="okc_lt_" + hashlib.sha256(_LT_CPP.encode()).hexdigest()[:12], cpp_sources=_LT_CPP,
                      with_cuda=True, extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-l:libcublasLt.so.13"],
                      verbose=False, build_directory=root)
    ctx = ext.Context(torch.empty(128 << 20, device=device, dtype=torch.uint8))
    gen = torch.Generator(device=device).manual_seed(20261027)
    plans, report = {}, {}
    for (name, m), (layout, cfg) in _LT_PIN.items():
        w = dense[name]
        n, k = _LT_SHAPES[name]
        if tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16 or not w.is_contiguous():
            report[name] = "shape"
            continue
        p = ext.Plan(ctx, w if layout < 2 else w.t().contiguous(), m, n, k, layout, 0)
        i = p.restore(list(cfg))
        if i < 0:
            report[name] = "not restorable"
            continue
        x = torch.randn((m, k), device=device, dtype=torch.bfloat16, generator=gen)
        ref = _gemm(x, w)
        out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
        ok = p.run(x, out, i) == 0
        torch.cuda.synchronize()
        if ok and torch.equal(out.view(torch.int16), ref.view(torch.int16)):
            plans[(name, m)] = (p, i, n)
            report[name] = "pinned"
        else:
            report[name] = "mismatch" if ok else "run failed"
        del x, ref, out
    torch.cuda.empty_cache()
    print("okc-kernels/B lt_dense_pinned", json.dumps({"build_s": round(time.time() - t0, 1), "chosen": len(plans), "status": report}), flush=True)
    return {"ext": ext, "ctx": ctx, "plans": plans}

_LT_PREV_PREPARE = prepare


def prepare(weights):
    state = _LT_PREV_PREPARE(weights)
    device = weights["qkv_gate"].device
    try:
        _LT[device.index] = _lt_build_pinned(device, state["dense"])
    except Exception as exc:  # keep SGLang's dispatch
        print("okc-kernels/B: cuBLASLt dense build failed, F.linear kept:", type(exc).__name__, str(exc)[:400])
    torch.cuda.synchronize()
    return state



# ======================================================================
# B 2026-10-27: permuted scale bytes for the wg (M <= 3072) decode (build_sdn.py)
# ======================================================================
def _sdn_permute(s):
    """uint8 [..., 8] (s0A s0B s1A s1B | s2A s2B s3A s3B) -> two u32 words per group:
    x = s0A<<4 | s0B<<20 | s1A>>4 | (s1A&15)<<28 | (s1B>>4)<<16 | (s1B&15)<<12, y the same for s2/s3 (lossless)."""
    out = torch.empty_like(s)
    flat, dst = s.view(-1, 8), out.view(-1, 8)
    step = 1 << 22
    for a in range(0, flat.shape[0], step):
        o = flat[a:a + step].to(torch.int64)

        def word(a0, b0, a1, b1):
            return ((a0 << 4) | (b0 << 20) | ((a1 >> 4) & 15) | ((a1 & 15) << 28) | (((b1 >> 4) & 15) << 16) | ((b1 & 15) << 12))
        xy = torch.stack((word(o[:, 0], o[:, 1], o[:, 2], o[:, 3]), word(o[:, 4], o[:, 5], o[:, 6], o[:, 7])), dim=-1) & 0xFFFFFFFF
        dst[a:a + step] = torch.stack([(xy >> (8 * k)) & 255 for k in range(4)], dim=-1).reshape(-1, 8).to(torch.uint8)
    return out


_SDN_PREV_WG_PREPARE = _wg_prepare


def _wg_prepare(weights):
    st = _SDN_PREV_WG_PREPARE(weights)
    view = dict(st)
    for name in ('w13', 'w2'):
        view[name + '_s'] = _sdn_permute(st[name + '_s']).contiguous()
        view[name + '_gs'] = (st[name + '_gs'] * 4096.0).contiguous()
    st['_sdn'] = view
    torch.cuda.synchronize()
    return st


# ======================================================================
# okc-kernels/B vjport (2026-10-28): vjeux/okc-2026's prefill attention path
#   qkv -> qk_prep (q/k RMSNorm + RoPE + e4m3 q, K/V cache rows) -> attn_prep / attn_prep2 (paged K/V -> swizzled
#   K tiles + transposed V tiles) -> attn_fwd (FP8 wgmma attention, output RMSNorm * sigmoid(gate) fused) ->
#   attn_combine2 (key splits merged, norm + gate), PDL-chained; written by build_vjp.py.
# Portions (okc_attn attention path, qk_prep) derived from vjeux/okc-2026 muse_prefill_layer.py (team vjeux; snapshot
# 2026-10-27T17:10Z, file sha256 44dffd0a25adb95987500c04d06625697d86ebcbfc4db3252f9da602ad6c40d8), Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
# modified by IRSI okc-kernels/B: only the attention + q/k-prep kernels kept (MoE, boundary, router code dropped), launch
# glue reduced to the shipped attention variants 8 and 43 with launch-error checks, host code re-wrapped as this module
# (prepare-time build + validation, shape-only dispatch from kernel_fn, our attention path kept as the fallback).
# Distributed under the License on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
# ======================================================================
_VJP_CUDA_SRC = '#define ATTN_PADV 2\n#define ATTN_KV_PACKED 1\n#ifndef ATTN_PADV\n#define ATTN_PADV 0\n#endif\n#ifndef ATTN_KV_PACKED\n#define ATTN_KV_PACKED 0\n#endif\nstatic_assert(!ATTN_KV_PACKED || ATTN_PADV == 2);\n#define OKC_PDL 1\n// ==== okc-kernels/B vjport: CUDA source ====\n// Portions (okc_attn attention path, qk_prep) derived from vjeux/okc-2026 muse_prefill_layer.py (team vjeux; snapshot\n// 2026-10-27T17:10Z, file sha256 44dffd0a25adb95987500c04d06625697d86ebcbfc4db3252f9da602ad6c40d8), Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);\n// modified by IRSI okc-kernels/B: only the attention + q/k-prep kernels kept (MoE, boundary, router code dropped), launch\n// glue reduced to the shipped attention variants 8 and 43 with launch-error checks, host code re-wrapped as this module\n// (prepare-time build + validation, shape-only dispatch from kernel_fn, our attention path kept as the fallback).\n// Distributed under the License on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.\n// ---- vjeux muse_prefill_layer.py lines 739-887 (_CUDA_SRC preamble + okc_moe helpers), verbatim ----\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\n#define DEVI __device__ __forceinline__\n\n// ---- programmatic dependent launch (OKC_PDL): every kernel lets its successor launch as soon as all of its blocks\n// are running, and waits for its predecessor\'s results before touching global memory (a no-op when the kernel was not\n// launched with the PDL attribute) ----\n#ifndef OKC_PDL\n#define OKC_PDL 0\n#endif\n__device__ __forceinline__ void pdl_enter() {\n#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n#endif\n}\n#ifndef MOE_PROXY_FENCE\n#define MOE_PROXY_FENCE 0  // not needed for a WAR on generic reads (free either way)\n#endif\n// Before lane 0 hands a ring slot back, the whole warp\'s generic reads of it are ordered before the arrive (a warp\n// barrier: the memory model orders the other lanes\' LDS before lane 0\'s release only through it).\n#ifndef MOE_SYNCWARP_RELEASE\n#define MOE_SYNCWARP_RELEASE 0  // measured: a __syncwarp at the release point costs ~17% of the MoE span (wgmma pipeline)\n#endif\n// MOE_ALLLANE_RELEASE: every lane arrives on the slot\'s empty barrier (count 32 per warp), so each lane\'s own reads are\n// ordered before its own arrive without a warp barrier.\n#ifndef MOE_ALLLANE_RELEASE\n#define MOE_ALLLANE_RELEASE 1  // v70: formally ordered slot release, measured free\n#endif\n#define REL_LANES (MOE_ALLLANE_RELEASE ? 32 : 1)\n\nnamespace okc_moe {\n\nconstexpr int KS = 64;        // k-stages of 64 elements (K = 4096)\nconstexpr int WBLK = 4608;    // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes\nconstexpr int MAX_STAGES = 24;\n\nDEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }\n\nDEVI void mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\nDEVI void mbar_inval(uint32_t bar) { asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar) : "memory"); }\n// Norm weights stay BF16 exactly as given; kernels form 1 + w in fp32 when they load them (the same value an fp32\n// (1 + w) table would hold). g1p4: 4 consecutive weights (8-byte aligned) -> 1 + w.\nDEVI float4 g1p4(const __nv_bfloat16* g) {\n  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));\n  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));\n  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));\n  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);\n}\nDEVI void mbar_wait(uint32_t bar, uint32_t parity) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile(\n      "{\\n.reg .pred P1;\\nWAIT_%=:\\n"\n      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\\n"\n      "@!P1 bra WAIT_%=;\\n}\\n" ::"r"(bar),\n      "r"(parity)\n      : "memory");\n#else\n  asm volatile(\n      "{\\n.reg .pred P1;\\nWAIT_%=:\\n"\n      "mbarrier.test_wait.parity.shared.b64 P1, [%0], %1;\\n"\n      "@!P1 bra WAIT_%=;\\n}\\n" ::"r"(bar),\n      "r"(parity)\n      : "memory");\n#endif\n}\nDEVI void mbar_arrive(uint32_t bar) {\n  uint64_t state;\n  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");\n}\n\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\nDEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");\n}\n// L2 prefetch of a weight block a few stages ahead of its TMA load (fire and forget: no smem, no barrier), so the\n// weight stream keeps more bytes in flight than the 4-slot ring holds. MOE_L2PF = distance in stages (0: off).\n#ifndef MOE_L2PF\n#define MOE_L2PF 1  // Oct 26: 1 + ALL = +0.29% (search r21, x24)\n#endif\n#ifndef MOE_L2PF_ALL\n#define MOE_L2PF_ALL 1  // 0: small token tiles only (2+ k-blocks per stage); 1: every item\n#endif\nDEVI void prefetch_l2(const void* src, uint32_t bytes) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");\n#endif\n}\n// A ring slot whose weight codes and scales the consumers read with generic loads (LDS) is about to be overwritten by\n// the async proxy (bulk copy): after the empty-barrier acquire, a proxy fence orders those generic reads before the\n// async writes (PTX memory model; compute-sanitizer racecheck flags the slot reuse without it).\nDEVI void rel_sync() {\n#if MOE_SYNCWARP_RELEASE\n  __syncwarp();\n#endif\n}\nDEVI void slot_proxy_fence() {\n#if MOE_PROXY_FENCE && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n#endif\n}\nDEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),\n               "l"(src), "r"(bytes), "r"(bar)\n               : "memory");\n}\n// shared -> global bulk copy (async proxy), tracked per thread with bulk groups\nDEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");\n}\nDEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\nDEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N>\nDEVI void wg_wait() {\n  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");\n}\n#endif\n\nDEVI void keep_alive(const uint32_t (&a)[4]) {\n  asm volatile("" ::"r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");\n}\n\nDEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }\n\n// SwiGLU\'s x * sigmoid(x) as 0.5 x (1 + tanh(x / 2)): one MUFU op instead of exp + reciprocal (the epilogue is\n// MUFU-bound and the tensor cores idle during it)\nDEVI float silu_fast(float x) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750\n  float t;\n  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));\n  return 0.5f * x * (1.f + t);\n#else\n  return x / (1.f + __expf(-x));\n#endif\n}\n\n// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).\nDEVI uint64_t desc_sw128(uint32_t saddr) {\n  uint64_t d = 0;\n  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);\n  d |= (uint64_t)1 << 16;           // LBO (unused for swizzled K-major)\n  d |= (uint64_t)(1024 >> 4) << 32; // SBO: 8 rows x 128 B\n  d |= (uint64_t)1 << 62;           // SWIZZLE_128B\n  return d;\n}\n}  // namespace okc_moe (okc-kernels/B: the MoE kernels that followed in the original are not part of the port)\n\n// ---- vjeux lines 3134-3225 (q/k prep), verbatim, inside namespace okc_moe as in the original ----\nnamespace okc_moe {\n// ---- q/k prep, CUDA version of the Triton _qk_prep_kernel (QK_PREP_CUDA): one block of 128 threads per token.\n// Per-head RMSNorm (eps 1e-5) of q (16 heads) and k (2 heads), RoPE on interleaved (even, odd) pairs with the angle\n// pos * inv_freq[i] rounded to fp32 as in the Triton kernel (cos/sin evaluated in double, then rounded), e4m3 (RNE,\n// satfinite) q rows and k/v cache rows (k and v divided by their scales when SCALED). Thread layout: q head tid/8, dims\n// 8*(tid%8)..+7; threads 0..15 also do the k heads (head tid/8), threads 16..31 the v row (dims 8*(tid-16)..+7).\nDEVI uint32_t qk_e4m3x2(float lo, float hi) {\n  uint16_t r;\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));\n  return r;\n}\nDEVI uint2 qk_pack8(const float (&x)[8]) {\n  return make_uint2(qk_e4m3x2(x[0], x[1]) | (qk_e4m3x2(x[2], x[3]) << 16), qk_e4m3x2(x[4], x[5]) | (qk_e4m3x2(x[6], x[7]) << 16));\n}\nDEVI void qk_load8(const __nv_bfloat16* p, float (&x)[8]) {\n  const uint4 v = *reinterpret_cast<const uint4*>(p);\n  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);\n#pragma unroll\n  for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(h[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }\n}\ntemplate <bool ROPE>\nDEVI void qk_norm_rope8(float (&x)[8], const float* cs, const float* sn, int d0) {\n  float ss = 0.f;\n#pragma unroll\n  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];\n  ss += __shfl_xor_sync(0xffffffffu, ss, 1);\n  ss += __shfl_xor_sync(0xffffffffu, ss, 2);\n  ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n  const float r = rsqrtf(ss / 64.f + 1e-5f);\n#pragma unroll\n  for (int i = 0; i < 8; ++i) x[i] *= r;\n  if constexpr (ROPE) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];\n      const float e = x[2 * j], o = x[2 * j + 1];\n      x[2 * j] = e * c - o * s;\n      x[2 * j + 1] = e * s + o * c;\n    }\n  }\n}\ntemplate <bool ROPE, bool SCALED, typename PT, typename LT>\n__global__ void __launch_bounds__(128) qk_prep_kernel(const __nv_bfloat16* __restrict__ qkv, const PT* __restrict__ pos,\n                                                      const LT* __restrict__ loc, const float* __restrict__ invf,\n                                                      uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,\n                                                      const float* __restrict__ ksc, const float* __restrict__ vsc) {\n  __shared__ float s_cos[32], s_sin[32];\n  const int t = blockIdx.x, tid = threadIdx.x;\n  float pf = 0.f;\n  if (ROPE && tid < 32) pf = (float)pos[t];  // positions / cache rows are inputs, not the predecessor\'s results\n  const long long lrow = tid < 32 ? (long long)loc[t] : 0;\n  pdl_enter();\n  if constexpr (ROPE) {\n    if (tid < 32) {\n      const float ang = __fmul_rn(pf, invf[tid]);\n      double sd, cd;\n      sincos((double)ang, &sd, &cd);\n      s_cos[tid] = (float)cd;\n      s_sin[tid] = (float)sd;\n    }\n    __syncthreads();\n  }\n  const __nv_bfloat16* row = qkv + (size_t)t * 2304;\n  const int d0 = (tid & 7) * 8;\n  {\n    float x[8];\n    qk_load8(row + (tid >> 3) * 64 + d0, x);\n    qk_norm_rope8<ROPE>(x, s_cos, s_sin, d0);\n    *reinterpret_cast<uint2*>(q8 + (size_t)t * 1024 + (tid >> 3) * 64 + d0) = qk_pack8(x);\n  }\n  if (tid < 16) {  // k heads 0, 1 (the 8-lane groups of the reduction stay within one head)\n    float x[8];\n    qk_load8(row + 1024 + (tid >> 3) * 64 + d0, x);\n    qk_norm_rope8<ROPE>(x, s_cos, s_sin, d0);\n    if constexpr (SCALED) {\n      const float ks = *ksc;\n#pragma unroll\n      for (int i = 0; i < 8; ++i) x[i] = __fdiv_rn(x[i], ks);\n    }\n    *reinterpret_cast<uint2*>(kc + lrow * 128 + (tid >> 3) * 64 + d0) = qk_pack8(x);\n  } else if (tid < 32) {  // v: no norm\n    float x[8];\n    const int dv = (tid - 16) * 8;\n    qk_load8(row + 1152 + dv, x);\n    if constexpr (SCALED) {\n      const float vs = *vsc;\n#pragma unroll\n      for (int i = 0; i < 8; ++i) x[i] = __fdiv_rn(x[i], vs);\n    }\n    *reinterpret_cast<uint2*>(vc + lrow * 128 + dv) = qk_pack8(x);\n  }\n}\n\n}  // namespace okc_moe\n\n// ---- vjeux lines 3372-5870 (attention), verbatim ----\n// FP8 prefill attention for Muse Spark (hdim 64, 16 q heads / 2 kv heads), fused output RMSNorm * sigmoid(gate).\n// Appended after moe_gemm.cu (uses its helpers).\n//\n// attn_prep_kernel gathers each request\'s attended keys/values from the paged cache into per-(request, kv head,\n// 128-key tile) blocks: K tiles in the 64B-swizzled K-major layout; V tiles transposed (72 rows x 128 keys, 128B\n// swizzle) with the keys permuted inside each 32-key chunk so that the QK^T accumulator registers are directly the\n// FP8 A operand of the P.V wgmma, plus a row of ones (row 64) so the tensor core also sums P (the softmax\n// denominator, exactly over the FP8-rounded P that multiplies V).\n//\n// attn_fwd_kernel: one CTA = 16 query tokens x the 8 query heads of one kv head (128 rows); 2 consumer warpgroups\n// (64 rows each) + 1 producer warp streaming K/V tiles with bulk copies into a 4-stage ring. Per tile and\n// warpgroup: S = Q K^T (FP8 wgmma) -> mask -> online softmax (P scaled by 2^8 like FA3) -> P.V (FP8 wgmma).\n// EXPMODE n >= 0: n of each thread\'s 64 exponentials per tile as an FMA-pipe polynomial, the rest on the MUFU;\n// -1: exp2 on f16 pairs converted straight to FP8 pairs. P is rounded to E4M3 for the P.V MMA in every mode.\nDEVI void wgmma_fp8_ss_n128(float* d, uint64_t da, uint64_t db, int scale_d) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n    : "l"(da), "l"(db), "r"(scale_d));\n#endif\n}\n\nDEVI void wgmma_fp8_rs_n64(float* d, const uint32_t* a, uint64_t db, int scale_d) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %37, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));\n#endif\n}\n\nDEVI void wgmma_fp8_rs_n72(float* d, const uint32_t* a, uint64_t db, int scale_d) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %41, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));\n#endif\n}\n\n\nDEVI void wgmma_fp8_ss_n64(float* d, uint64_t da, uint64_t db, int scale_d) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %34, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n    : "l"(da), "l"(db), "r"(scale_d));\n#endif\n}\n\n#ifndef ATTN_BISECT\n#define ATTN_BISECT 0\n#endif\n\nnamespace okc_attn {\nusing namespace okc_moe;\n\nconstexpr int NK = 128;                   // keys per tile\nconstexpr int TILE_K = NK * 64;           // 8 KB\nconstexpr int VROWS = 72;                 // 64 head dims + the ones row (+ 7 zero rows)\nconstexpr int TILE_V = VROWS * NK;        // 9 KB\nconstexpr int KT_GLOBAL = ATTN_KV_PACKED ? NK * 136 : TILE_K;\nconstexpr int VT_GLOBAL = ATTN_KV_PACKED ? NK * 136 : TILE_V;\nconstexpr int STAGE = TILE_K + TILE_V;    // 17 KB (1024-aligned)\n#ifndef ATTN_ASTAGES\n#define ATTN_ASTAGES 4\n#endif\nconstexpr int ASTAGES = ATTN_ASTAGES;\n#ifndef ATTN_VOTEMAX\n#define ATTN_VOTEMAX 1  // exp-turn softmax: skip the row-max shuffles and rescale exps when a warp\'s maxima did not grow\n#endif\n#ifndef ATTN_VOTEMAX_ALL\n#define ATTN_VOTEMAX_ALL 0  // the same in the other softmax paths (slower for the sliding-window variant 8)\n#endif\n#ifndef ATTN_GATE_PF\n#define ATTN_GATE_PF 1\n#endif\n#ifndef ATTN_RR_HAND2\n#define ATTN_RR_HAND2 48  // early hand-off point (exps per thread) of the non-pipelined RR step (variants 41/42: slower than 8 on sliding)\n#endif\n\n#ifndef ATTN_PREP_PRMT\n#define ATTN_PREP_PRMT 1  // attn_prep2\'s V transpose by register 4x4 byte transposes (PRMT) instead of byte loads\n#endif\nDEVI int sigma32(int s) {\n  const int t = (s & 15) >> 2, i = s & 3;\n  return (s & 16) + ((i < 2) ? (2 * t + i) : (8 + 2 * t + i - 2));\n}\n\n// grid (ntk * HALVES, 2, B), block 256; HALVES = 2: each block stages one 64-key half of a tile (short windows: more\n// blocks in flight)\n// ---- programmatic dependent launch (OKC_PDL): every kernel lets its successor launch as soon as all of its blocks\n// are running, and waits for its predecessor\'s results before touching global memory (a no-op when the kernel was not\n// launched with the PDL attribute) ----\n#ifndef OKC_PDL\n#define OKC_PDL 0\n#endif\n__device__ __forceinline__ void pdl_enter_attn() {\n#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n#endif\n}\n__device__ __forceinline__ void pdl_trigger_attn() {\n#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n}\n__device__ __forceinline__ void pdl_wait_attn() {\n#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n#endif\n}\n// ATTN_EARLY_Q: the K/V staging kernels let the attention kernel launch only after their own wait (so qk_prep, which\n// writes Q, is complete), and the attention kernel waits for the staged K/V in its producer only: barrier setup and the\n// consumers\' Q staging overlap the staging kernel.\n#ifndef ATTN_EARLY_Q\n#define ATTN_EARLY_Q 1  // (Oct 26: search +0.06..0.09% on v113; the staging kernel triggers only after its own wait, so Q is complete)\n#endif\n__device__ __forceinline__ void pdl_enter_prep() {\n  if constexpr (ATTN_EARLY_Q) {\n    pdl_wait_attn();\n    pdl_trigger_attn();\n  } else {\n    pdl_enter_attn();\n  }\n}\n\n#ifndef ATTN_SAFE_MAP\n#define ATTN_SAFE_MAP 4\n#endif\n\nDEVI float e4m3_to_float(uint8_t packed);\n\nDEVI float certificate_chunk(uint4 packed) {\n  const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};\n  float sum = 0.f;\n#pragma unroll\n  for (int dimension = 0; dimension < 16; ++dimension) {\n    const uint8_t value = (uint8_t)(words[dimension >> 2] >> (8 * (dimension & 3)));\n    const float decoded = e4m3_to_float(value);\n    sum = __fadd_ru(sum, decoded * decoded);\n  }\n  sum = __fadd_ru(sum, __shfl_xor_sync(0xffffffffu, sum, 1));\n  return __fadd_ru(sum, __shfl_xor_sync(0xffffffffu, sum, 2));\n}\n\ntemplate <int HALVES>\n__global__ void __launch_bounds__(256) attn_prep_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,\n                                                        const int* __restrict__ page_table, int max_pages, int page,\n                                                        const int* __restrict__ seq_lens, int L, int window, int ntk,\n                                                        uint8_t* __restrict__ kt, uint8_t* __restrict__ vt, int part = 0) {\n  pdl_enter_prep();\n  const int tile = blockIdx.x / HALVES, hf = blockIdx.x % HALVES, h = blockIdx.y, b = blockIdx.z;\n  constexpr int NKH = NK / HALVES;  // keys staged by this block\n  const int seq = seq_lens[b];\n  const int first = window ? max(0, seq - window + 1) : 0;\n  const int nk = seq + L - first;\n  if (tile * NK >= nk) return;\n  // part 1: only tiles made entirely of keys already in the cache before this call (they need nothing from this\n  // call\'s qk_prep, so they are staged on a side stream during the qkv GEMM); part 2: the rest; part 0: all\n  if (part && ((part == 1) != (tile < (seq - first) / NK))) return;\n#if ATTN_PREP_PRMT\n  constexpr int VPS = 68;  // padded rows (17 words): the transposing LDS.32 reads of 4 keys hit different banks\n#else\n  constexpr int VPS = 64;\n#endif\n  __shared__ __align__(16) uint8_t vs[NK * VPS];\n  const size_t tb = ((size_t)(b * 2 + h) * ntk + tile);\n  uint8_t* ko = kt + tb * KT_GLOBAL;\n  uint8_t* vo = vt + tb * VT_GLOBAL;\n#if ATTN_SAFE_MAP >= 4\n  float certificate_maximum = 0.f;\n  __shared__ float certificate_warps[8];\n#endif\n  for (int i = threadIdx.x; i < NKH * 4; i += 256) {\n    const int r = hf * NKH + (i >> 2), c = i & 3;\n    const int j = tile * NK + r;\n    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);\n    if (j < nk) {\n      const int pos = first + j;\n      const long row = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;\n      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + h * 64 + c * 16);\n      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + h * 64 + c * 16);\n    }\n#if ATTN_SAFE_MAP >= 4\n    certificate_maximum = fmaxf(certificate_maximum, certificate_chunk(kv));\n#endif\n    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;\n#if ATTN_PREP_PRMT\n    uint32_t* vw = reinterpret_cast<uint32_t*>(vs + r * VPS + c * 16);\n    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;\n#else\n    *reinterpret_cast<uint4*>(vs + r * 64 + c * 16) = vv;\n#endif\n  }\n#if ATTN_SAFE_MAP >= 4\n#pragma unroll\n  for (int shift = 16; shift > 0; shift >>= 1)\n    certificate_maximum = fmaxf(certificate_maximum, __shfl_xor_sync(0xffffffffu, certificate_maximum, shift));\n  if ((threadIdx.x & 31) == 0) certificate_warps[threadIdx.x >> 5] = certificate_maximum;\n#endif\n  __syncthreads();\n#if ATTN_SAFE_MAP >= 4\n  if (threadIdx.x < 32) {\n    float maximum = threadIdx.x < 8 ? certificate_warps[threadIdx.x] : 0.f;\n#pragma unroll\n    for (int shift = 16; shift > 0; shift >>= 1)\n      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, shift));\n    if (threadIdx.x == 0) {\n      float* bound = reinterpret_cast<float*>(vo + 65 * NK + 16);\n      bound[hf] = __fsqrt_ru(maximum);\n      if constexpr (HALVES == 1) bound[1] = bound[0];\n    }\n  }\n#endif\n#if ATTN_PREP_PRMT\n  // V^T by register 4x4 byte transposes (as attn_prep2): this block\'s chunks cc of 16 dim groups, then the ones and\n  // zero rows\n  for (int i = threadIdx.x; i < 16 * (8 / HALVES); i += 256) {\n    const int dg = i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);\n    const int d0 = 4 * dg, kb = (cc >> 1) * 32 + (cc & 1) * 16;\n    uint32_t w[4][4];\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs + (kb + 2 * q) * VPS + d0);\n      const uint32_t a0 = r0[0], a1 = r0[VPS / 4], a2 = r0[8 * VPS / 4], a3 = r0[9 * VPS / 4];\n      const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);\n      const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);\n      w[0][q] = __byte_perm(t0, t1, 0x5410);\n      w[1][q] = __byte_perm(t0, t1, 0x7632);\n      w[2][q] = __byte_perm(t2, t3, 0x5410);\n      w[3][q] = __byte_perm(t2, t3, 0x7632);\n    }\n#pragma unroll\n    for (int dd = 0; dd < 4; ++dd) {\n      const int d = d0 + dd;\n      *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);\n    }\n  }\n  for (int i = threadIdx.x; i < 8 * (8 / HALVES); i += 256) {\n    const int d = 64 + i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);\n    const uint32_t one = d == 64 ? 0x38383838u : 0u;  // e4m3 1.0\n#if ATTN_SAFE_MAP >= 4\n    if (d == 65 && cc == 0)\n      *reinterpret_cast<uint64_t*>(vo + d * 128 + ((cc ^ (d & 7)) << 4) + 8) = 0;\n    else\n#endif\n    *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(one, one, one, one);\n  }\n}\n#else\n  for (int i = threadIdx.x; i < VROWS * (8 / HALVES); i += 256) {\n    const int d = i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);\n    uint4 out;\n    if (d < 64) {\n      uint32_t w[4];\n#pragma unroll\n      for (int q = 0; q < 4; ++q) {\n        uint32_t v = 0;\n#pragma unroll\n        for (int e = 0; e < 4; ++e) {\n          const int s = cc * 16 + q * 4 + e;\n          const int key = (s & ~31) + sigma32(s & 31);\n          v |= (uint32_t)vs[key * 64 + d] << (8 * e);\n        }\n        w[q] = v;\n      }\n      out = make_uint4(w[0], w[1], w[2], w[3]);\n    } else {\n      const uint32_t one = d == 64 ? 0x38383838u : 0u;  // e4m3 1.0\n      out = make_uint4(one, one, one, one);\n    }\n#if ATTN_SAFE_MAP >= 4\n    if (d == 65 && cc == 0)\n      *reinterpret_cast<uint64_t*>(vo + d * 128 + ((cc ^ (d & 7)) << 4) + 8) = 0;\n    else\n#endif\n    *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = out;\n  }\n}\n#endif\n\n// grid (ntk, 1, B), block 256: both heads of a 128-key tile per block (full 128-byte cache rows, one page-table read per\n// key); V goes through shared memory with a 68-byte row pitch so the byte transpose reads are bank-conflict free\n__global__ void __launch_bounds__(256) attn_prep2_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,\n                                                         const int* __restrict__ page_table, int max_pages, int page,\n                                                         const int* __restrict__ seq_lens, int L, int window, int ntk,\n                                                         uint8_t* __restrict__ kt, uint8_t* __restrict__ vt, int part = 0) {\n  pdl_enter_prep();\n  const int tile = blockIdx.x, b = blockIdx.z;\n  const int seq = seq_lens[b];\n  const int first = window ? max(0, seq - window + 1) : 0;\n  const int nk = seq + L - first;\n  if (tile * NK >= nk) return;\n  if (part && ((part == 1) != (tile < (seq - first) / NK))) return;  // (see attn_prep_kernel)\n  constexpr int VP = 68;\n  __shared__ __align__(16) uint8_t vs[2][NK * VP];\n  // 128 keys x 8 chunks of 16 bytes (chunks 0-3: head 0, 4-7: head 1)\n  // (explicitly batching a thread\'s 4 page lookups and 8 row loads measured slower: 12.0 -> 13.4 us at turn-1 full)\n#if ATTN_SAFE_MAP >= 4\n  float certificate_maximum = 0.f;\n  __shared__ float certificate_warps[2][8];\n#endif\n  for (int i = threadIdx.x; i < NK * 8; i += 256) {\n    const int r = i >> 3, c8 = i & 7, h = c8 >> 2, c = c8 & 3;\n    const int j = tile * NK + r;\n    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);\n    if (j < nk) {\n      const int pos = first + j;\n      const long row = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;\n      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + c8 * 16);\n      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + c8 * 16);\n    }\n    uint8_t* ko = kt + ((size_t)(b * 2 + h) * ntk + tile) * KT_GLOBAL;\n#if ATTN_SAFE_MAP >= 4\n    certificate_maximum = fmaxf(certificate_maximum, certificate_chunk(kv));\n#endif\n    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;\n    uint32_t* vw = reinterpret_cast<uint32_t*>(vs[h] + r * VP + c * 16);  // 4-byte aligned (68 = 17 words)\n    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;\n  }\n#if ATTN_SAFE_MAP >= 4\n#pragma unroll\n  for (int shift = 8; shift <= 16; shift <<= 1)\n    certificate_maximum = fmaxf(certificate_maximum, __shfl_xor_sync(0xffffffffu, certificate_maximum, shift));\n  if ((threadIdx.x & 31) == 0 || (threadIdx.x & 31) == 4)\n    certificate_warps[(threadIdx.x >> 2) & 1][threadIdx.x >> 5] = certificate_maximum;\n#endif\n  __syncthreads();\n#if ATTN_SAFE_MAP >= 4\n  if (threadIdx.x < 32) {\n    const int head = threadIdx.x >> 4, lane = threadIdx.x & 15;\n    float maximum = lane < 8 ? certificate_warps[head][lane] : 0.f;\n#pragma unroll\n    for (int shift = 8; shift > 0; shift >>= 1)\n      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, shift));\n    if (lane == 0) {\n      float* bound = reinterpret_cast<float*>(vt + ((size_t)(b * 2 + head) * ntk + tile) * VT_GLOBAL + 65 * NK + 16);\n      bound[0] = __fsqrt_ru(maximum);\n      bound[1] = bound[0];\n    }\n  }\n#endif\n#if ATTN_PREP_PRMT\n  // V^T by 4x4 byte transposes in registers: thread (h, dims 4dg..4dg+3, chunk cc) reads, for each of the chunk\'s 4\n  // words q, the 4 keys\' 4-dim words (LDS.32) and transposes them with 8 PRMTs into 4 dims\' words of 4 keys\n  {\n    const int h = threadIdx.x >> 7, dg = (threadIdx.x >> 3) & 15, cc = threadIdx.x & 7;\n    const int d0 = 4 * dg;\n    const int kb = (cc >> 1) * 32 + (cc & 1) * 16;\n    uint32_t w[4][4];  // [dim dd][word q]\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs[h] + (kb + 2 * q) * VP + d0);\n      const uint32_t a0 = r0[0], a1 = r0[VP / 4], a2 = r0[8 * VP / 4], a3 = r0[9 * VP / 4];  // keys 2q, 2q+1, 2q+8, 2q+9\n      const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);\n      const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);\n      w[0][q] = __byte_perm(t0, t1, 0x5410);\n      w[1][q] = __byte_perm(t0, t1, 0x7632);\n      w[2][q] = __byte_perm(t2, t3, 0x5410);\n      w[3][q] = __byte_perm(t2, t3, 0x7632);\n    }\n    uint8_t* vo = vt + ((size_t)(b * 2 + h) * ntk + tile) * VT_GLOBAL;\n#pragma unroll\n    for (int dd = 0; dd < 4; ++dd) {\n      const int d = d0 + dd;\n      *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);\n    }\n    // the ones row (d = 64) and 7 zero rows: 2 heads x 8 rows x 8 chunks = 128 stores\n    if (threadIdx.x < 128) {\n      const int hh = threadIdx.x >> 6, dr = 64 + ((threadIdx.x >> 3) & 7), c2 = threadIdx.x & 7;\n      const uint32_t one = dr == 64 ? 0x38383838u : 0u;  // e4m3 1.0\n      uint8_t* vo2 = vt + ((size_t)(b * 2 + hh) * ntk + tile) * VT_GLOBAL;\n#if ATTN_SAFE_MAP >= 4\n    if (dr == 65 && c2 == 0)\n      *reinterpret_cast<uint64_t*>(vo2 + dr * 128 + ((c2 ^ (dr & 7)) << 4) + 8) = 0;\n    else\n#endif\n      *reinterpret_cast<uint4*>(vo2 + dr * 128 + ((c2 ^ (dr & 7)) << 4)) = make_uint4(one, one, one, one);\n    }\n  }\n}\n#else\n  for (int i = threadIdx.x; i < 2 * VROWS * 8; i += 256) {\n    const int h = i / (VROWS * 8), ii = i - h * (VROWS * 8);\n    const int d = ii >> 3, cc = ii & 7;\n    uint4 out;\n    if (d < 64) {\n      uint32_t w[4];\n#pragma unroll\n      for (int q = 0; q < 4; ++q) {\n        uint32_t v = 0;\n#pragma unroll\n        for (int e = 0; e < 4; ++e) {\n          const int s2 = cc * 16 + q * 4 + e;\n          const int key = (s2 & ~31) + sigma32(s2 & 31);\n          v |= (uint32_t)vs[h][key * VP + d] << (8 * e);\n        }\n        w[q] = v;\n      }\n      out = make_uint4(w[0], w[1], w[2], w[3]);\n    } else {\n      const uint32_t one = d == 64 ? 0x38383838u : 0u;  // e4m3 1.0\n      out = make_uint4(one, one, one, one);\n    }\n    uint8_t* vo = vt + ((size_t)(b * 2 + h) * ntk + tile) * VT_GLOBAL;\n#if ATTN_SAFE_MAP >= 4\n    if (d == 65 && cc == 0)\n      *reinterpret_cast<uint64_t*>(vo + d * 128 + ((cc ^ (d & 7)) << 4) + 8) = 0;\n    else\n#endif\n    *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = out;\n  }\n}\n#endif\n\nstruct AttnArgs {\n  const uint8_t* q;         // [T, 16, 64] e4m3\n  const uint8_t* kt;\n  const uint8_t* vt;\n  const int* seq_lens;\n  const __nv_bfloat16* qkv; // [T, 2304]: gate at 1280 + head*64\n  __nv_bfloat16* out;       // [T, 1024]\n  int L, window, ntk, nqb;\n  float c;                  // softmax scale * k_scale * log2(e)\n  float v_scale;\n  int nsplit;               // key-range splits (grid.y = 2 * nsplit); > 1 writes partials to ws\n  float* ws;                // [nsplit, T, 16, 66] fp32: O (64, unnormalized), m, l\n  int zero;                 // always 0: the first QK k-step\'s scale-d, opaque to the compiler\n  const uint8_t* pf;        // ATTN_PF: the next GEMM\'s weight, prefetched into L2 by the producers (nullptr: none)\n  unsigned long long pf_bytes;\n  int sk;                   // stream-K (attn_fwd_sk_kernel): the grid size G; 0 otherwise\n  int nb;                   // stream-K: batch count\n  int* skbuf;               // stream-K: [0] = W (tiles per CTA), [1 .. npairs+1] = pair prefix, then each CTA\'s first pair\n  int hyb_nt, hyb_s;        // okc-kernels/B vjexp hybrid split: the hyb_nt lightest query blocks split hyb_s ways (0: off)\n};\n#ifndef ATTN_PF\n#define ATTN_PF 0  // (Oct 26 03:12: o-proj weight prefetch during the attention: no change, off)\n#endif\n\nDEVI uint64_t desc_sw64(uint32_t saddr) {\n  uint64_t d = 0;\n  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);\n  d |= (uint64_t)1 << 16;\n  d |= (uint64_t)(512 >> 4) << 32;  // 8 rows x 64 B\n  d |= (uint64_t)2 << 62;           // SWIZZLE_64B\n  return d;\n}\n\n#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890)\nDEVI uint32_t sw_e4m3(float x) {  // RTNE, satfinite (448)\n  const float a = fabsf(x);\n  const uint32_t u = __float_as_uint(a);\n  int code;\n  if (a < 0.015625f) code = (int)rintf(a * 512.f);\n  else code = (int)(((u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20) - 960u);\n  code = min(code, 126);\n  return (uint32_t)(x < 0.f ? (code | 128) : code);\n}\n#endif\n\nDEVI uint32_t pack_e4m3x4(float p0, float p1, float p2, float p3) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n  uint16_t lo, hi;\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));\n  return (uint32_t)lo | ((uint32_t)hi << 16);\n#else\n  return sw_e4m3(p0) | (sw_e4m3(p1) << 8) | (sw_e4m3(p2) << 16) | (sw_e4m3(p3) << 24);\n#endif\n}\n\n// e4m3 bytes of 2^y0..2^y3 (low to high) via f16 pairs: one MUFU op per two exponentials\nDEVI uint32_t exp2_e4m3x4(float y0, float y1, float y2, float y3) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n  uint32_t h01, h23;\n  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h01) : "f"(y1), "f"(y0));\n  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h23) : "f"(y3), "f"(y2));\n  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h01));\n  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h23));\n  uint16_t b01, b23;\n  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b01) : "r"(h01));\n  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b23) : "r"(h23));\n  return (uint32_t)b01 | ((uint32_t)b23 << 16);\n#else\n  auto h = [](float y) { return __half2float(__float2half_rn(exp2f(__half2float(__float2half_rn(y))))); };\n  return sw_e4m3(h(y0)) | (sw_e4m3(h(y1)) << 8) | (sw_e4m3(h(y2)) << 16) | (sw_e4m3(h(y3)) << 24);\n#endif\n}\n\n// okc-kernels/J: EXPMODE -2, MUFU-free P. With y = log2(P) (P = 2^y <= 2^ATTN_POFF), the e4m3 byte of P under the\n// exponent-linear map is 8*y + 56 (exponent field n + 7, mantissa 8*frac(y)); ATTN_SCHR_CB centres its error (the\n// linear mantissa overestimates 2^frac by up to 6%). y_sat = sat((8y + 56 + CB) / 126) (one FFMA.SAT: masked -inf -> 0,\n// top clamp 126 = 448), byte = round(126 * y_sat) in the low mantissa bits of fma(y_sat, 126, 1.5 * 2^23), PRMT pack.\n#ifndef ATTN_SCHR_CB\n#define ATTN_SCHR_CB -0.4f\n#endif\nDEVI float schr_sat(float s, float k1, float k0) {\n#if defined(__CUDA_ARCH__)\n  float y;\n  asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(s), "f"(k1), "f"(k0));\n  return y;\n#else\n  return fminf(fmaxf(fmaf(s, k1, k0), 0.f), 1.f);\n#endif\n}\nDEVI uint32_t schr_bits(float ys) {\n#if defined(__CUDA_ARCH__)\n  float r;\n  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(ys), "f"(126.f), "f"(12582912.f));\n  return __float_as_uint(r);\n#else\n  return (uint32_t)rintf(ys * 126.f);\n#endif\n}\n// bytes (low to high) of P for scores s0..s3 of one row: k1 = 8c/126, k0 = (56 + CB - 8 * off) / 126\nDEVI uint32_t schr_e4m3x4(float s0, float s1, float s2, float s3, float k1, float k0) {\n  const uint32_t r0 = schr_bits(schr_sat(s0, k1, k0)), r1 = schr_bits(schr_sat(s1, k1, k0));\n  const uint32_t r2 = schr_bits(schr_sat(s2, k1, k0)), r3 = schr_bits(schr_sat(s3, k1, k0));\n  return __byte_perm(__byte_perm(r0, r1, 0x5140), __byte_perm(r2, r3, 0x5140), 0x5410);\n}\nDEVI float schr_k0(float off) { return (56.f + ATTN_SCHR_CB - 8.f * off) * (1.f / 126.f); }\n// EXPMODE -3 (f16 form): v = 8*y + 1080 + CB in FP32 (one FFMA), cvt.rn.f16x2 rounds it to an integer (f16 ulp is 1 on\n// [1024, 2048)), max.f16x2 with 1024 clamps masked / far-below scores to byte 0, and the low byte of each half is the\n// e4m3 byte: one PRMT per four. Needs v <= 1144 (exact running max: y <= ATTN_POFF = 8).\nDEVI uint32_t schr16_e4m3x4(float s0, float s1, float s2, float s3, float k1, float k0) {\n#if defined(__CUDA_ARCH__)\n  const float y0 = fmaf(s0, k1, k0), y1 = fmaf(s1, k1, k0), y2 = fmaf(s2, k1, k0), y3 = fmaf(s3, k1, k0);\n  uint32_t h01, h23;\n  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h01) : "f"(y1), "f"(y0));\n  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h23) : "f"(y3), "f"(y2));\n  asm("max.f16x2 %0, %0, %1;" : "+r"(h01) : "r"(0x64006400u));\n  asm("max.f16x2 %0, %0, %1;" : "+r"(h23) : "r"(0x64006400u));\n  return __byte_perm(h01, h23, 0x6420);\n#else\n  auto b = [&](float s) { float v = rintf(fmaf(s, k1, k0)); v = v < 1024.f ? 1024.f : v; return (uint32_t)(v - 1024.f); };\n  return b(s0) | (b(s1) << 8) | (b(s2) << 16) | (b(s3) << 24);\n#endif\n}\nDEVI uint32_t f2h2(float hi, float lo) {\n#if defined(__CUDA_ARCH__)\n  uint32_t r;\n  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));\n  return r;\n#else\n  return 0u;\n#endif\n}\nDEVI uint32_t hmax2(uint32_t a, uint32_t b) {\n#if defined(__CUDA_ARCH__)\n  uint32_t r;\n  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));\n  return r;\n#else\n  return a > b ? a : b;\n#endif\n}\n// EXPMODE -8/-9: the 1024 clamp on the FMA pipe: ys = sat((v - 1024) / 128) (FFMA.SAT), v\' = 128 ys + 1024 (FFMA) in [1024, 1152],\n// cvt.rn.f16x2 rounds to the integer byte; no max.f16x2 (ALU). k1s = 8c / 128, k0s = (k0 - 1024) / 128.\nDEVI uint32_t schr16s_e4m3x4(float s0, float s1, float s2, float s3, float k1s, float k0s) {\n  const float y0 = fmaf(schr_sat(s0, k1s, k0s), 128.f, 1024.f), y1 = fmaf(schr_sat(s1, k1s, k0s), 128.f, 1024.f);\n  const float y2 = fmaf(schr_sat(s2, k1s, k0s), 128.f, 1024.f), y3 = fmaf(schr_sat(s3, k1s, k0s), 128.f, 1024.f);\n  return __byte_perm(f2h2(y1, y0), f2h2(y3, y2), 0x6420);\n}\n// EXPMODE -11/-12 (FA3-like subnormals, per the 2026-10-31 independent review): the exponent-linear map builds the f16 BIT\n// PATTERN of P: B = round(1024 * (y + 15 + CBY)) (y = log2 P, P <= 2^ATTN_POFF), clamped to [0, 24576] by FFMA.SAT and a\n// 1.5*2^23 magic; B read as f16 is P with a linear mantissa, and cvt.rn.satfinite.e4m3x2.f16x2 rounds it to e4m3 in hardware,\n// subnormals included (floor 2^-10 absolute as FA3). k1g = 1024 c / 24576, k0g = 1024 (15 + CBY - off) / 24576.\n#ifndef ATTN_SCHR_CBY\n#define ATTN_SCHR_CBY -0.05f\n#endif\nDEVI uint32_t schrg_bits(float s, float k1g, float k0g) {\n#if defined(__CUDA_ARCH__)\n  float r;\n  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(schr_sat(s, k1g, k0g)), "f"(24576.f), "f"(12582912.f));\n  return __float_as_uint(r);\n#else\n  return 0u;\n#endif\n}\nDEVI uint32_t schrg_e4m3x4(float s0, float s1, float s2, float s3, float k1g, float k0g) {\n#if defined(__CUDA_ARCH__)\n  const uint32_t h01 = __byte_perm(schrg_bits(s0, k1g, k0g), schrg_bits(s1, k1g, k0g), 0x5410);\n  const uint32_t h23 = __byte_perm(schrg_bits(s2, k1g, k0g), schrg_bits(s3, k1g, k0g), 0x5410);\n  uint16_t c01, c23;\n  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c01) : "r"(h01));\n  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c23) : "r"(h23));\n  return (uint32_t)c01 | ((uint32_t)c23 << 16);\n#else\n  return 0u;\n#endif\n}\n// EXPMODE -13/-14 (leaner FA3-like subnormals): r = fma(s, c, 127 + CBY - off + 1.5*2^17) holds t = y + 127 + CBY with 6\n// fraction bits in its low mantissa (FP32 ulp 2^-6 on [2^17, 2^18)); bits = r_bits << 17 is the FP32 pattern of 2^(y+CBY)\n// with a linear 6-bit mantissa (exponent floor(t)); cvt.rn.satfinite.e4m3x2.f32 rounds it to e4m3 in hardware, subnormals\n// included. Input contract: t >= 0 iff the score is within 134.95 log2 units of the row max. Unit-RMS q and k give <= 126.3\n// in exact arithmetic; judge inputs: max gap 80.6 (okc-kernels/S review, okc-work/S/review-schr/REVIEW.md). Outside the\n// contract the byte is NaN (1-unit band) or -448, not 0. Masked -inf gives r = -inf -> bits 0 -> P = +0.\ntemplate <bool UPPER = true>\nDEVI float schrf_safe_map(float value) {\n#if ATTN_SAFE_MAP == 1\n  value = fmaxf(value, 196608.f);\n  return __uint_as_float(__float_as_uint(value) << 17);\n#elif ATTN_SAFE_MAP >= 2\n  int bits;\n  asm("max.s32 %0, %1, %2;" : "=r"(bits) : "r"(__float_as_int(value)), "n"(0x48400000));\n  if constexpr (ATTN_SAFE_MAP == 2 || ATTN_SAFE_MAP >= 4 || UPPER) {\n    asm("min.s32 %0, %0, %1;" : "+r"(bits) : "n"(0x48402200));\n  }\n  return __uint_as_float((uint32_t)bits << 17);\n#else\n  return __uint_as_float(__float_as_uint(value) << 17);\n#endif\n}\nDEVI float schrf_v(float s, float c, float k0) {\n#if defined(__CUDA_ARCH__)\n  return schrf_safe_map(fmaf(s, c, k0));\n#else\n  return 0.f;\n#endif\n}\nDEVI uint32_t schrf_e4m3x4(float s0, float s1, float s2, float s3, float c, float k0) {\n#if defined(__CUDA_ARCH__)\n  uint16_t lo, hi;\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(schrf_v(s1, c, k0)), "f"(schrf_v(s0, c, k0)));\n  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(schrf_v(s3, c, k0)), "f"(schrf_v(s2, c, k0)));\n  return (uint32_t)lo | ((uint32_t)hi << 16);\n#else\n  return 0u;\n#endif\n}\nDEVI float schrf_k0(float off) { return 127.f + ATTN_SCHR_CBY - off + 196608.f; }\nDEVI float schrg_k1(float c) { return c * (1024.f / 24576.f); }\nDEVI float schrg_k0(float off) { return (15.f + ATTN_SCHR_CBY - off) * (1024.f / 24576.f); }\ntemplate <int EM> DEVI float schr_k1t(float c) { return EM == -13 ? c : ((EM == -3 || EM == -4) ? 8.f * c : c * (8.f / 126.f)); }\ntemplate <int EM> DEVI float schr_k0t(float off) { return EM == -13 ? schrf_k0(off) : ((EM == -3 || EM == -4) ? (1080.f + ATTN_SCHR_CB - 8.f * off) : schr_k0(off)); }\ntemplate <int EM> DEVI uint32_t schr_pack(float s0, float s1, float s2, float s3, float k1, float k0) {\n  if constexpr (EM == -13) return schrf_e4m3x4(s0, s1, s2, s3, k1, k0);\n  else if constexpr (EM == -3 || EM == -4) return schr16_e4m3x4(s0, s1, s2, s3, k1, k0);\n  else return schr_e4m3x4(s0, s1, s2, s3, k1, k0);\n}\n\n// 2^y on the FMA pipe (FA4-style): round-to-nearest split, degree-3 minimax on [-0.5, 0.5], exponent add.\nDEVI float exp2_poly(float y) {\n  y = fmaxf(y, -127.f);\n  const float jm = y + 12582912.f;  // 1.5 * 2^23: integer part lands in the mantissa\n  const float j = jm - 12582912.f;\n  const float f = y - j;            // [-0.5, 0.5]\n  float pf = fmaf(f, 0.0555041086648216f, 0.2402264923172690f);\n  pf = fmaf(pf, f, 0.6931472028550421f);\n  pf = fmaf(pf, f, 1.0f);\n  return __int_as_float(__float_as_int(pf) + (__float_as_int(jm) << 23));\n}\n\nDEVI float e4m3_to_float(uint8_t b) {\n  const int e = (b >> 3) & 15, m = b & 7;\n  const float v = e ? __uint_as_float(((uint32_t)(b & 0x7F) << 20) + (120u << 23)) : (float)m * 0.001953125f;\n  return (b & 0x80) ? -v : v;\n}\n\n\ntemplate <int N>\nDEVI void fence_f(float* r) {\n#pragma unroll\n  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");\n}\ntemplate <int N>\nDEVI void fence_u(uint32_t* r) {\n#pragma unroll\n  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");\n}\n\n// P = exp2(s * c - (m * c - ATTN_POFF)): P is 2^ATTN_POFF at the running maximum, rounded to e4m3 (max 448). Every\n// softmax path (masked or not, split partials) must use the same offset: O and l carry the same 2^ATTN_POFF factor.\n#ifndef ATTN_POFF\n#define ATTN_POFF 8.f\n#endif\n// ATTN_LATEMAX (exp-turn path, unmasked tiles): no row maximum before the exps. P is computed against the running\n// maximum of earlier tiles, packed, then tested on the packed bytes: a byte of 0x7E (P >= ~432, or saturated) means a\n// score jumped past the headroom (448 / 2^ATTN_POFF); only then (and on the first tile, whose running maximum is\n// -1e30) the warp takes the exact path: row maxima, rescale factors, and the tile\'s P again from the fp32 scores.\n// P below 448 against a stale maximum is still exact softmax arithmetic (O and l share the reference).\n#ifndef ATTN_LATEMAX\n#define ATTN_LATEMAX 0\n#endif\n#ifndef ATTN_LEAN\n#define ATTN_LEAN 3  // okc-kernels/J bookkeeping trims (make_lean.py)\n#endif\nstruct AttnState {\n  float o[36];  // columns 0..63: O; column 64: the softmax denominator (ones row of V)\n  float mA, mB;\n  int nready;   // ATTN_EARLY_TEST: the next tile\'s K/V barrier already tested complete\n#if ATTN_LEAN & 3\n  float kA, kB;  // ATTN_LEAN & 1: schrf_k0(m * c - POFF) for the current running maxima\n  int resc;      // ATTN_LEAN & 2: this tile moved some row\'s max (warp-uniform)\n#endif\n#ifdef ATTN_PROF\n  long long pw, pq, ps, pp, pt;\n#endif\n};\n#ifndef ATTN_MERGE\n#define ATTN_MERGE 0  // (1: +3..7 us slower, Oct 26 01:06) key splits merged by the last-finishing split\'s CTA (no attn_combine2 launch)\n#endif\n__device__ int* g_attn_cnt;  // per (batch, query block, kv head) arrival counters (zeroed at prepare; reset by the merger)\n#ifdef ATTN_PROF\n__device__ unsigned long long* g_attn_prof;\nDEVI unsigned long long gtimer() {\n  unsigned long long t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n#endif\nstruct AttnCtx {\n  const AttnArgs& p;\n  uint8_t* qs;\n  uint8_t* ring;\n  uint32_t bars;\n  int wg, w, lane, g, t4;\n  int kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end;\n  uint64_t dq, dk0, dv0;  // wgmma descriptors of this warpgroup\'s Q tile and of stage 0\'s K / V tiles (ATTN_TRIM)\n  int t_ring;             // the tile that sits in ring position 0 (t_begin, or earlier for later stream-K segments)\n};\n\n#ifndef ATTN_TRIM\n#define ATTN_TRIM 3  // bits: 1 unsigned stage math, 2 descriptors hoisted out of the tile loop, 4 immediate scale-d (exact)\n#endif\n#if ATTN_TRIM & 1\nDEVI int stage_of(const AttnCtx& cx, int t) { return (int)((unsigned)(t - cx.t_ring) % ASTAGES); }\nDEVI uint32_t phase_of(const AttnCtx& cx, int t) { return ((unsigned)(t - cx.t_ring) / ASTAGES) & 1; }\n#else\nDEVI int stage_of(const AttnCtx& cx, int t) { return (t - cx.t_ring) % ASTAGES; }\nDEVI uint32_t phase_of(const AttnCtx& cx, int t) { return ((t - cx.t_ring) / ASTAGES) & 1; }\n#endif\ntemplate <int SD>\nDEVI void wgmma_fp8_ss_n128_c(float* d, uint64_t da, uint64_t db) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n    : "l"(da), "l"(db), "n"(SD));\n#endif\n}\n\ntemplate <int SD>\nDEVI void wgmma_fp8_rs_n72_c(float* d, const uint32_t* a, uint64_t db) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %41, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(SD));\n#endif\n}\n\n\nDEVI void issue_qk(const AttnCtx& cx, float* sacc, int stage) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#if ATTN_TRIM & 2\n  const uint64_t dq = cx.dq, dk = cx.dk0 + (uint64_t)(stage * (STAGE >> 4));\n#else\n  uint8_t* kst = cx.ring + stage * STAGE;\n  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));\n  const uint64_t dk = desc_sw64(smem_u32(kst));\n#endif\n  fence_f<64>(sacc);\n  wg_fence();\n#if ATTN_TRIM & 4\n  wgmma_fp8_ss_n128_c<0>(sacc, dq, dk);\n  wgmma_fp8_ss_n128_c<1>(sacc, dq + 2, dk + 2);\n#else\n  wgmma_fp8_ss_n128(sacc, dq, dk, cx.p.zero);\n  wgmma_fp8_ss_n128(sacc, dq + 2, dk + 2, 1);\n#endif\n  wg_commit();\n  fence_f<64>(sacc);\n#endif\n}\n\n#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)\nDEVI void emul_qk(const AttnCtx& cx, float* sacc, int stage) {\n  uint8_t* kst = cx.ring + stage * STAGE;\n  const int rA = 64 * cx.wg + 16 * cx.w + cx.g;\n#pragma unroll 1\n  for (int jj = 0; jj < 16; ++jj) {\n#pragma unroll 1\n    for (int e = 0; e < 4; ++e) {\n      const int r = rA + ((e >> 1) << 3);\n      const int key = 8 * jj + 2 * cx.t4 + (e & 1);\n      float acc = 0.f;\n      for (int d = 0; d < 64; ++d) {\n        const int qc = d >> 4;\n        const float qv = e4m3_to_float(cx.qs[r * 64 + ((qc ^ ((r >> 1) & 3)) << 4) + (d & 15)]);\n        const float kv = e4m3_to_float(kst[key * 64 + ((qc ^ ((key >> 1) & 3)) << 4) + (d & 15)]);\n        acc += qv * kv;\n      }\n      sacc[4 * jj + e] = acc;\n    }\n  }\n}\n#endif\n\n// one key tile, sequential within the warpgroup (QK -> softmax -> P.V); the two consumer warpgroups overlap each\n// other\'s softmax with their MMAs.\n// EXPMODE: -1 = exp2 on f16 pairs; 0..64 = that many of each thread\'s 64 exponentials per tile on the FMA pipe\nDEVI void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }\n\n// RR: the consumer warpgroups take turns on the softmax (named barriers 4..4+NWG-1), so each softmax has the SM\'s\n// exp2 units to itself while the other warpgroups run their QK^T / P.V on the tensor cores.\ntemplate <int EXPMODE, bool OVL, int RR = 0>\nDEVI void attn_step(const AttnCtx& cx, AttnState& st, float* sacc, int t) {\n  const AttnArgs& p = cx.p;\n  const int scu = stage_of(cx, t);\n#ifdef ATTN_PROF\n  const long long c0 = clock64();\n  long long c1 = c0, c2 = c0;\n#endif\n  if (!OVL) {  // OVL: S(t) was computed by the previous step (issued together with its P.V)\n    mbar_wait(cx.bars + 8 * scu, phase_of(cx, t));\n#ifdef ATTN_PROF\n    c1 = clock64();\n#endif\n    issue_qk(cx, sacc, scu);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    wg_wait<0>();\n#else\n    emul_qk(cx, sacc, scu);\n#endif\n#ifdef ATTN_PROF\n    c2 = clock64();\n#endif\n  }\n  const int k0 = t * NK;\n  const int L = cx.L, nk = cx.nk;\n  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);\n  if (need_mask) {\n#pragma unroll\n    for (int jj = 0; jj < 16; ++jj) {\n#pragma unroll\n      for (int e = 0; e < 2; ++e) {\n        const int key = k0 + 8 * jj + 2 * cx.t4 + e;\n        if (key > cx.kmaxA || key < cx.kminA) sacc[4 * jj + e] = -INFINITY;\n        if (key > cx.kmaxB || key < cx.kminB) sacc[4 * jj + 2 + e] = -INFINITY;\n      }\n    }\n  }\n  const float c = p.c;\n  // tree reductions (short dependency chains): row A = elements 4jj, 4jj+1; row B = 4jj+2, 4jj+3\n#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))\n  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));\n  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));\n#undef MX4\n  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));\n  float nmA = st.mA, nmB = st.mB;\n  float scA = 1.f, scB = 1.f;\n  // exact skip: when no lane\'s local maximum exceeds its row\'s running maximum, every row of this warp keeps\n  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units\n  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));\n    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);\n    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);\n    st.mA = nmA; st.mB = nmB;\n  }\n  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;\n  uint32_t pa[4][4];\n  if constexpr (EXPMODE == -2 || EXPMODE == -3 || EXPMODE == -4 || EXPMODE == -13) {  // okc-kernels/J: MUFU-free P\n    const float k1 = schr_k1t<EXPMODE>(c), kA = schr_k0t<EXPMODE>(offA), kB = schr_k0t<EXPMODE>(offB);\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = schr_pack<EXPMODE>(x[0], x[1], x[4], x[5], k1, kA);\n      pa[cc][1] = schr_pack<EXPMODE>(x[2], x[3], x[6], x[7], k1, kB);\n      pa[cc][2] = schr_pack<EXPMODE>(x[8], x[9], x[12], x[13], k1, kA);\n      pa[cc][3] = schr_pack<EXPMODE>(x[10], x[11], x[14], x[15], k1, kB);\n    }\n  } else if constexpr (EXPMODE < 0) {\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = exp2_e4m3x4(fmaf(x[0], c, -offA), fmaf(x[1], c, -offA), fmaf(x[4], c, -offA), fmaf(x[5], c, -offA));\n      pa[cc][1] = exp2_e4m3x4(fmaf(x[2], c, -offB), fmaf(x[3], c, -offB), fmaf(x[6], c, -offB), fmaf(x[7], c, -offB));\n      pa[cc][2] = exp2_e4m3x4(fmaf(x[8], c, -offA), fmaf(x[9], c, -offA), fmaf(x[12], c, -offA), fmaf(x[13], c, -offA));\n      pa[cc][3] = exp2_e4m3x4(fmaf(x[10], c, -offB), fmaf(x[11], c, -offB), fmaf(x[14], c, -offB), fmaf(x[15], c, -offB));\n    }\n  } else {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    // RR: the warpgroups take turns on the exp2 units for the exp loop only (the max before it and the FP8 packing\n    // after it run outside the turn), so the SM\'s MUFU pipe always has one warpgroup\'s exps to issue\n    if constexpr (RR > 1) {\n      named_bar_sync(4 + cx.wg, 256);\n      fence_f<64>(sacc);\n    }\n#endif\n#pragma unroll\n    for (int jj = 0; jj < 16; ++jj) {\n      if (4 * jj < EXPMODE) {\n        sacc[4 * jj] = exp2_poly(fmaf(sacc[4 * jj], c, -offA));\n        sacc[4 * jj + 1] = exp2_poly(fmaf(sacc[4 * jj + 1], c, -offA));\n        sacc[4 * jj + 2] = exp2_poly(fmaf(sacc[4 * jj + 2], c, -offB));\n        sacc[4 * jj + 3] = exp2_poly(fmaf(sacc[4 * jj + 3], c, -offB));\n      } else {\n#if ATTN_BISECT == 9\n        sacc[4 * jj] = fmaf(sacc[4 * jj], c, -offA);\n        sacc[4 * jj + 1] = fmaf(sacc[4 * jj + 1], c, -offA);\n        sacc[4 * jj + 2] = fmaf(sacc[4 * jj + 2], c, -offB);\n        sacc[4 * jj + 3] = fmaf(sacc[4 * jj + 3], c, -offB);\n#else\n        sacc[4 * jj] = exp2f(fmaf(sacc[4 * jj], c, -offA));\n        sacc[4 * jj + 1] = exp2f(fmaf(sacc[4 * jj + 1], c, -offA));\n        sacc[4 * jj + 2] = exp2f(fmaf(sacc[4 * jj + 2], c, -offB));\n        sacc[4 * jj + 3] = exp2f(fmaf(sacc[4 * jj + 3], c, -offB));\n#endif\n      }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n      if constexpr (RR > 1 && ATTN_RR_HAND2 < 64) {\n        if (4 * jj + 4 == ATTN_RR_HAND2) {  // early hand-off: the next warpgroup\'s turn starts now\n          fence_f<ATTN_RR_HAND2>(sacc);\n          named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);\n        }\n      }\n#endif\n    }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    if constexpr (RR > 1) {\n      if constexpr (ATTN_RR_HAND2 >= 64) {\n        fence_f<64>(sacc);\n        named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);  // the next warpgroup\'s turn\n      }\n    }\n#endif\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);\n      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);\n      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);\n      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);\n    }\n  }\n  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {  // the running max rarely moves after a few tiles\n#pragma unroll\n    for (int jj = 0; jj < 9; ++jj) {\n      st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;\n      st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;\n    }\n  }\n  uint8_t* vst = cx.ring + scu * STAGE + TILE_K;\n#ifdef ATTN_PROF\n  const long long c3 = clock64();\n#endif\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  const uint64_t dv = desc_sw128(smem_u32(vst));\n  fence_u<16>(&pa[0][0]);\n  fence_f<36>(st.o);\n  wg_fence();\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(st.o, pa[cc], dv + 2 * cc, 1);\n  wg_commit();\n  fence_f<36>(st.o);\n  if (OVL && t + 1 <= cx.t_end) {  // the next tile\'s QK^T runs on the tensor cores together with this P.V\n    const int sn = stage_of(cx, t + 1);\n    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));\n    issue_qk(cx, sacc, sn);\n  }\n  wg_wait<0>();\n#ifdef ATTN_PROF\n  {\n    const long long c4 = clock64();\n    st.pw += c1 - c0; st.pq += c2 - c1; st.ps += c3 - c2; st.pp += c4 - c3;\n#ifdef ATTN_TL\n    const int k = t - cx.t_begin;\n    if (k < 24 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && (threadIdx.x & 127) == 0 && g_attn_prof) {\n      unsigned long long* tl = g_attn_prof + 400000 + (cx.wg * 24 + k) * 5;\n      tl[0] = c0; tl[1] = c1; tl[2] = c2; tl[3] = c3; tl[4] = c4;\n    }\n#endif\n  }\n#endif\n#else\n  uint8_t* pw = cx.ring + ASTAGES * STAGE + cx.wg * 64 * 128;  // sm80 emulation staging\n  const int rl = 16 * cx.w + cx.g;\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    *reinterpret_cast<uint32_t*>(pw + rl * 128 + 32 * cc + 4 * cx.t4) = pa[cc][0];\n    *reinterpret_cast<uint32_t*>(pw + (rl + 8) * 128 + 32 * cc + 4 * cx.t4) = pa[cc][1];\n    *reinterpret_cast<uint32_t*>(pw + rl * 128 + 32 * cc + 16 + 4 * cx.t4) = pa[cc][2];\n    *reinterpret_cast<uint32_t*>(pw + (rl + 8) * 128 + 32 * cc + 16 + 4 * cx.t4) = pa[cc][3];\n  }\n  named_bar_sync(2 + cx.wg, 128);\n#pragma unroll 1\n  for (int jj = 0; jj < 9; ++jj) {\n#pragma unroll 1\n    for (int e = 0; e < 4; ++e) {\n      const int r = rl + ((e >> 1) << 3);\n      const int dcol = 8 * jj + 2 * cx.t4 + (e & 1);\n      float acc = 0.f;\n      for (int sl = 0; sl < 128; ++sl) {\n        const float pv = e4m3_to_float(pw[r * 128 + sl]);\n        const float vv = e4m3_to_float(vst[dcol * 128 + ((((sl >> 4) ^ (dcol & 7))) << 4) + (sl & 15)]);\n        acc += pv * vv;\n      }\n      st.o[4 * jj + e] += acc;\n    }\n  }\n  named_bar_sync(2 + cx.wg, 128);\n  if (OVL && t + 1 <= cx.t_end) {\n    const int sn = stage_of(cx, t + 1);\n    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));\n    emul_qk(cx, sacc, sn);\n  }\n#endif\n  __syncwarp();\n  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * scu);\n}\n\n// ---------------- half tiles: each 128-key stage in two 64-key steps ----------------\n// S and P are half as large (32 + 8 registers), so four consumer warpgroups fit the register file: more warps per\n// scheduler keep the exp2 units busy while other warpgroups wait on their MMAs.\nDEVI void issue_qk_h(const AttnCtx& cx, float* sacc, int stage, int h) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  uint8_t* kst = cx.ring + stage * STAGE + h * 64 * 64;\n  uint64_t dq0 = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));\n  uint64_t dk0 = desc_sw64(smem_u32(kst));\n  uint64_t dq1 = dq0 + 2, dk1 = dk0 + 2;\n  // both k-steps\' descriptors exist before the pipeline stage opens (a descriptor register rewritten between the two\n  // wgmmas serializes every wgmma in the kernel, C7513)\n  asm volatile("" : "+l"(dq0), "+l"(dk0), "+l"(dq1), "+l"(dk1));\n  fence_f<32>(sacc);\n  wg_fence();\n#if ATTN_BISECT == 3\n  wgmma_fp8_ss_n64(sacc, dq0, dk0, 0);\n#else\n  wgmma_fp8_ss_n64(sacc, dq0, dk0, cx.p.zero);\n#endif\n  wgmma_fp8_ss_n64(sacc, dq1, dk1, 1);\n  wg_commit();\n  fence_f<32>(sacc);\n#endif\n}\n\ntemplate <int EXPMODE>\nDEVI void attn_step_h(const AttnCtx& cx, AttnState& st, float* sacc, int t) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  const AttnArgs& p = cx.p;\n  const int scu = stage_of(cx, t);\n  mbar_wait(cx.bars + 8 * scu, phase_of(cx, t));\n  uint8_t* vst = cx.ring + scu * STAGE + TILE_K;\n  const uint64_t dv = desc_sw128(smem_u32(vst));\n  const int L = cx.L, nk = cx.nk;\n  const float c = p.c;\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    issue_qk_h(cx, sacc, scu, h);\n    wg_wait<0>();\n    const int k0 = t * NK + 64 * h;\n    const bool need_mask = (k0 + 63 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);\n    if (need_mask) {\n#pragma unroll\n      for (int jj = 0; jj < 8; ++jj) {\n#pragma unroll\n        for (int e = 0; e < 2; ++e) {\n          const int key = k0 + 8 * jj + 2 * cx.t4 + e;\n          if (key > cx.kmaxA || key < cx.kminA) sacc[4 * jj + e] = -INFINITY;\n          if (key > cx.kmaxB || key < cx.kminB) sacc[4 * jj + 2 + e] = -INFINITY;\n        }\n      }\n    }\n#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))\n    float tmA = fmaxf(fmaxf(MX4(0), MX4(8)), fmaxf(MX4(16), MX4(24)));\n    float tmB = fmaxf(fmaxf(MX4(2), MX4(10)), fmaxf(MX4(18), MX4(26)));\n#undef MX4\n    float nmA = st.mA, nmB = st.mB;\n    float scA = 1.f, scB = 1.f;\n    // exact skip: when no lane\'s local maximum exceeds its row\'s running maximum, every row of this warp keeps\n    // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units\n    if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {\n      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));\n      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));\n      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));\n      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));\n      nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);\n      scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);\n      st.mA = nmA; st.mB = nmB;\n    }\n    const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;\n#pragma unroll\n    for (int jj = 0; jj < 8; ++jj) {\n      if (4 * jj < EXPMODE) {\n        sacc[4 * jj] = exp2_poly(fmaf(sacc[4 * jj], c, -offA));\n        sacc[4 * jj + 1] = exp2_poly(fmaf(sacc[4 * jj + 1], c, -offA));\n        sacc[4 * jj + 2] = exp2_poly(fmaf(sacc[4 * jj + 2], c, -offB));\n        sacc[4 * jj + 3] = exp2_poly(fmaf(sacc[4 * jj + 3], c, -offB));\n      } else {\n        sacc[4 * jj] = exp2f(fmaf(sacc[4 * jj], c, -offA));\n        sacc[4 * jj + 1] = exp2f(fmaf(sacc[4 * jj + 1], c, -offA));\n        sacc[4 * jj + 2] = exp2f(fmaf(sacc[4 * jj + 2], c, -offB));\n        sacc[4 * jj + 3] = exp2f(fmaf(sacc[4 * jj + 3], c, -offB));\n      }\n    }\n    uint32_t pa[2][4];\n#pragma unroll\n    for (int cc = 0; cc < 2; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);\n      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);\n      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);\n      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);\n    }\n    if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {\n#pragma unroll\n      for (int jj = 0; jj < 9; ++jj) {\n        st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;\n        st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;\n      }\n    }\n    fence_u<8>(&pa[0][0]);\n    fence_f<36>(st.o);\n    wg_fence();\n#pragma unroll\n    for (int cc = 0; cc < 2; ++cc) wgmma_fp8_rs_n72(st.o, pa[cc], dv + 2 * (2 * h + cc), 1);\n    wg_commit();\n    fence_f<36>(st.o);\n    wg_wait<0>();\n  }\n  __syncwarp();\n  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * scu);\n#else\n  attn_step<EXPMODE, false>(cx, st, sacc, t);  // sm_80 test builds: the full-tile step (same results)\n#endif\n}\n\n// ---------------- software-pipelined consumer (FA3-style intra-warpgroup overlap) ----------------\n// Tile t\'s softmax runs while the tensor cores do tile t-1\'s P.V: per tile, issue QK(t) and P.V(t-1), wait for QK(t),\n// softmax(t) into a second P register set, wait for P.V(t-1), rescale O, release tile t-1\'s stage.\n// Reads S without writing it (S is the accumulator of a wgmma still inside an open pipeline stage: writing it in place\n// makes ptxas serialize every wgmma, C7513); masking is applied on the fly.\ntemplate <int EXPMODE, bool MASK>\nDEVI void softmax_core(const AttnCtx& cx, AttnState& st, const float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {\n  auto V = [&](int i) -> float {\n    if constexpr (!MASK) {\n      return sacc[i];\n    } else {\n      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);\n      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);\n      return bad ? -INFINITY : sacc[i];\n    }\n  };\n  const float c = cx.p.c;\n  if constexpr (EXPMODE == -4 && !MASK) {  // okc-kernels/J: stale-max fast path (no FP32 row max)\n    // P bytes against the running maximum (O and l keep that reference: rescale 1); an f16 max over the tile\'s v values\n    // detects any byte past 126 (P > 448, or the integer range of f16 left), and then the warp takes the exact path.\n    if (__all_sync(0xffffffffu, st.mA > -1e29f && st.mB > -1e29f)) {\n      const float k1 = 8.f * c;\n      const float kA = 1080.f + ATTN_SCHR_CB - 8.f * (st.mA * c - ATTN_POFF), kB = 1080.f + ATTN_SCHR_CB - 8.f * (st.mB * c - ATTN_POFF);\n      uint32_t h[32];\n#pragma unroll\n      for (int cc = 0; cc < 4; ++cc) {\n        const int o = 16 * cc;\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n          const int base = o + ((j & 2) ? 8 : 0) + ((j & 1) ? 2 : 0);\n          const float kk = (j & 1) ? kB : kA;\n          h[8 * cc + 2 * j] = f2h2(fmaf(V(base + 1), k1, kk), fmaf(V(base), k1, kk));\n          h[8 * cc + 2 * j + 1] = f2h2(fmaf(V(base + 5), k1, kk), fmaf(V(base + 4), k1, kk));\n        }\n      }\n      uint32_t m8[8];\n#pragma unroll\n      for (int i = 0; i < 8; ++i) m8[i] = hmax2(hmax2(h[4 * i], h[4 * i + 1]), hmax2(h[4 * i + 2], h[4 * i + 3]));\n      uint32_t mm = hmax2(hmax2(hmax2(m8[0], m8[1]), hmax2(m8[2], m8[3])), hmax2(hmax2(m8[4], m8[5]), hmax2(m8[6], m8[7])));\n      mm = hmax2(mm, 0x64006400u);  // both halves >= 1024: unsigned order = value order\n      const bool over = (mm & 0xFFFFu) > 0x647Eu || (mm >> 16) > 0x647Eu;  // 0x647E = 1150 = byte 126 (448)\n      if (!__any_sync(0xffffffffu, over)) {\n#pragma unroll\n        for (int cc = 0; cc < 4; ++cc)\n#pragma unroll\n          for (int j = 0; j < 4; ++j)\n            pa[cc][j] = __byte_perm(hmax2(h[8 * cc + 2 * j], 0x64006400u), hmax2(h[8 * cc + 2 * j + 1], 0x64006400u), 0x6420);\n        scA = 1.f; scB = 1.f;\n        return;\n      }\n    }\n  }\n#define MX4(o) fmaxf(fmaxf(V(o), V((o) + 1)), fmaxf(V((o) + 4), V((o) + 5)))\n  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));\n  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));\n#undef MX4\n  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));\n  float nmA = st.mA, nmB = st.mB;\n  scA = 1.f; scB = 1.f;\n  // exact skip: when no lane\'s local maximum exceeds its row\'s running maximum, every row of this warp keeps\n  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units\n  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));\n    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);\n    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);\n    st.mA = nmA; st.mB = nmB;\n  }\n  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;\n  if constexpr (EXPMODE == -2 || EXPMODE == -3 || EXPMODE == -4 || EXPMODE == -13) {  // okc-kernels/J: MUFU-free P\n    const float k1 = schr_k1t<EXPMODE>(c), kA = schr_k0t<EXPMODE>(offA), kB = schr_k0t<EXPMODE>(offB);\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const int o = 16 * cc;\n      pa[cc][0] = schr_pack<EXPMODE>(V(o + 0), V(o + 1), V(o + 4), V(o + 5), k1, kA);\n      pa[cc][1] = schr_pack<EXPMODE>(V(o + 2), V(o + 3), V(o + 6), V(o + 7), k1, kB);\n      pa[cc][2] = schr_pack<EXPMODE>(V(o + 8), V(o + 9), V(o + 12), V(o + 13), k1, kA);\n      pa[cc][3] = schr_pack<EXPMODE>(V(o + 10), V(o + 11), V(o + 14), V(o + 15), k1, kB);\n    }\n    return;\n  }\n  auto E = [&](int i) -> float {\n    const float y = fmaf(V(i), c, (i & 2) ? -offB : -offA);\n    if (i < EXPMODE) return exp2_poly(y);\n    return exp2f(y);\n  };\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const int o = 16 * cc;\n    pa[cc][0] = pack_e4m3x4(E(o + 0), E(o + 1), E(o + 4), E(o + 5));\n    pa[cc][1] = pack_e4m3x4(E(o + 2), E(o + 3), E(o + 6), E(o + 7));\n    pa[cc][2] = pack_e4m3x4(E(o + 8), E(o + 9), E(o + 12), E(o + 13));\n    pa[cc][3] = pack_e4m3x4(E(o + 10), E(o + 11), E(o + 14), E(o + 15));\n  }\n}\n\n#ifndef ATTN_RR_HAND\n#define ATTN_RR_HAND 24  // v64: 24 measured +0.16% with the vote-skip\n#endif\n// RR > 1: the softmax with the warpgroups taking turns on the exp2 units (named barriers 4..4+RR-1) for the exp loop\n// only; the max before it and the FP8 packing after it run outside the turn. Exps are written over S in place.\ntemplate <bool MASK, int RR, int EXPMODE = 0>\nDEVI void softmax_core_rr(const AttnCtx& cx, AttnState& st, float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {\n  // EXPMODE > 0: that many of the 64 exps per thread run as a cubic polynomial on the FMA pipe (every 64/EXPMODE-th),\n  // off the exp2 units that bound the turns\n  auto EXP = [&](int i, float y) -> float {\n    if constexpr (EXPMODE > 0) {\n      if (i % (64 / EXPMODE) == 0) return exp2_poly(y);\n    }\n    #ifdef ATTN_DBG_NOEXP  // timing experiment only (wrong results): no exp2 units\n    return fmaf(y, 0.0078125f, 1.0f);\n#endif\n    return exp2f(y);\n  };\n#if ATTN_LATEMAX\n  if constexpr (!MASK) {\n    const float c = cx.p.c;\n    scA = 1.f; scB = 1.f;\n    float offA = st.mA * c - ATTN_POFF, offB = st.mB * c - ATTN_POFF;\n    // P register (cc, j) packs scores base, base+1, base+4, base+5 with base = 16cc + 8(j>>1) + 2(j&1); odd j: row B\n    auto pack_p = [&](int r) -> uint32_t {\n      const int cc = r >> 2, j = r & 3;\n      const int base = 16 * cc + ((j & 2) ? 8 : 0) + ((j & 1) ? 2 : 0);\n      const float off = (j & 1) ? offB : offA;\n      const float e0 = EXP(base, fmaf(sacc[base], c, -off)), e1 = EXP(base + 1, fmaf(sacc[base + 1], c, -off));\n      const float e2 = EXP(base + 4, fmaf(sacc[base + 4], c, -off)), e3 = EXP(base + 5, fmaf(sacc[base + 5], c, -off));\n      return pack_e4m3x4(e0, e1, e2, e3);\n    };\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#ifdef ATTN_PROF\n    const long long tq0 = clock64();\n#endif\n    named_bar_sync(4 + cx.wg, 256);  // my turn\n#ifdef ATTN_PROF\n    st.pt += clock64() - tq0;\n#endif\n    fence_f<64>(sacc);\n#endif\n#pragma unroll\n    for (int r = 0; r < 16; ++r) {\n      pa[r >> 2][r & 3] = pack_p(r);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n      if (4 * (r + 1) == (ATTN_RR_HAND & ~3)) {\n        fence_u<(ATTN_RR_HAND >> 2)>(&pa[0][0]);  // the P registers packed so far (row-major [4][4])\n        named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);\n      }\n#endif\n    }\n    uint32_t fl = 0u;\n#pragma unroll\n    for (int r = 0; r < 16; ++r) fl |= pa[r >> 2][r & 3] + 0x02020202u;  // bytes <= 0x7E: no carry between bytes\n#ifndef ATTN_LM_FORCE\n#define ATTN_LM_FORCE -1  // timing experiments: 0 = never take the exact path, 1 = always\n#endif\n    const bool slow = ATTN_LM_FORCE == 0 ? false : (ATTN_LM_FORCE == 1 ? true : __any_sync(0xffffffffu, (fl & 0x80808080u) != 0u));\n    if (slow) {\n#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))\n      const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));\n      const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));\n#undef MX4\n      float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));\n      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));\n      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));\n      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));\n      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));\n      const float nmA = fmaxf(st.mA, tmA), nmB = fmaxf(st.mB, tmB);\n      scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);\n      st.mA = nmA; st.mB = nmB;\n      offA = nmA * c - ATTN_POFF; offB = nmB * c - ATTN_POFF;\n#pragma unroll\n      for (int r = 0; r < 16; ++r) pa[r >> 2][r & 3] = pack_p(r);\n    }\n    return;\n  }\n#endif\n#if ATTN_LATEMAX == 2\n  // after the first tile (running maximum set): exps against the running maximum straight away, in place, the same\n  // turn order as below; then the packed-P test. A flagged warp renormalises each row from its fp32 exps (exact\n  // values; only the e4m3 packing saturates): factor f = 2^POFF / max P, applied to the row\'s P and returned as the\n  // O rescale, and the running maximum moves by log2(max P / 2^POFF) / c.\n  if (!MASK && st.mA > -1e29f) {\n    const float c = cx.p.c;\n    scA = 1.f; scB = 1.f;\n    const float offA = st.mA * c - ATTN_POFF, offB = st.mB * c - ATTN_POFF;\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#ifdef ATTN_PROF\n    const long long tq0 = clock64();\n#endif\n    named_bar_sync(4 + cx.wg, 256);  // my turn\n#ifdef ATTN_PROF\n    st.pt += clock64() - tq0;\n#endif\n    fence_f<64>(sacc);\n#endif\n#pragma unroll\n    for (int i = 0; i < ATTN_RR_HAND; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    fence_f<ATTN_RR_HAND>(sacc);\n    named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);\n#endif\n#pragma unroll\n    for (int i = ATTN_RR_HAND; i < 64; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));\n    auto pack_all = [&]() {\n#pragma unroll\n      for (int cc = 0; cc < 4; ++cc) {\n        const float* x = sacc + 16 * cc;\n        pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);\n        pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);\n        pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);\n        pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);\n      }\n    };\n    pack_all();\n    uint32_t fl = 0u;\n#pragma unroll\n    for (int r = 0; r < 16; ++r) fl |= pa[r >> 2][r & 3] + 0x02020202u;  // bytes <= 0x7E: no carry between bytes\n#ifndef ATTN_LM_FORCE\n#define ATTN_LM_FORCE -1\n#endif\n    const bool slow = ATTN_LM_FORCE == 0 ? false : (ATTN_LM_FORCE == 1 ? true : __any_sync(0xffffffffu, (fl & 0x80808080u) != 0u));\n    if (slow) {\n#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))\n      const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));\n      const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));\n#undef MX4\n      float pmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), pmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));\n      pmA = fmaxf(pmA, __shfl_xor_sync(0xffffffffu, pmA, 1));\n      pmA = fmaxf(pmA, __shfl_xor_sync(0xffffffffu, pmA, 2));\n      pmB = fmaxf(pmB, __shfl_xor_sync(0xffffffffu, pmB, 1));\n      pmB = fmaxf(pmB, __shfl_xor_sync(0xffffffffu, pmB, 2));\n      constexpr float PTOP = (float)(1 << (int)ATTN_POFF);\n      const float fA = pmA > PTOP ? PTOP / pmA : 1.f, fB = pmB > PTOP ? PTOP / pmB : 1.f;\n#pragma unroll\n      for (int i = 0; i < 64; ++i) sacc[i] *= (i & 2) ? fB : fA;\n      pack_all();\n      if (pmA > PTOP) st.mA += __log2f(pmA / PTOP) / c;\n      if (pmB > PTOP) st.mB += __log2f(pmB / PTOP) / c;\n      scA = fA; scB = fB;\n    }\n    return;\n  }\n#endif\n  if constexpr (MASK) {\n#pragma unroll\n    for (int i = 0; i < 64; ++i) {\n      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);\n      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);\n      if (bad) sacc[i] = -INFINITY;\n    }\n  }\n  const float c = cx.p.c;\n#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))\n  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));\n  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));\n#undef MX4\n  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));\n  float nmA = st.mA, nmB = st.mB;\n  scA = 1.f; scB = 1.f;\n#ifdef ATTN_DBG_NOMAX  // timing experiment only (wrong results after the first tile): no row maximum on later tiles\n  if (st.mA < -1e29f) {\n#else\n  // exact skip: when no lane\'s local maximum exceeds its row\'s running maximum, every row of this warp keeps\n  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units\n  if (!ATTN_VOTEMAX || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {\n#endif\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));\n    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);\n    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);\n    st.mA = nmA; st.mB = nmB;\n  }\n  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#ifdef ATTN_PROF\n  const long long tq0 = clock64();\n#endif\n  named_bar_sync(4 + cx.wg, 256);  // my turn\n#ifdef ATTN_PROF\n  st.pt += clock64() - tq0;\n#endif\n  fence_f<64>(sacc);\n#endif\n  if constexpr (EXPMODE == -2 || EXPMODE == -3 || EXPMODE == -4 || EXPMODE == -13) {  // okc-kernels/J: MUFU-free P (the turn is handed on at once)\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);\n#endif\n    const float k1 = schr_k1t<EXPMODE>(c), kA = schr_k0t<EXPMODE>(offA), kB = schr_k0t<EXPMODE>(offB);\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = schr_pack<EXPMODE>(x[0], x[1], x[4], x[5], k1, kA);\n      pa[cc][1] = schr_pack<EXPMODE>(x[2], x[3], x[6], x[7], k1, kB);\n      pa[cc][2] = schr_pack<EXPMODE>(x[8], x[9], x[12], x[13], k1, kA);\n      pa[cc][3] = schr_pack<EXPMODE>(x[10], x[11], x[14], x[15], k1, kB);\n    }\n    return;\n  }\n  // the next warpgroup\'s turn starts after the first ATTN_RR_HAND of my 64 exps: two warpgroups overlap on the exp2\n  // units for the rest, which hides the hand-off latency\n#pragma unroll\n  for (int i = 0; i < ATTN_RR_HAND; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  fence_f<ATTN_RR_HAND>(sacc);\n  named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);\n#endif\n#pragma unroll\n  for (int i = ATTN_RR_HAND; i < 64; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const float* x = sacc + 16 * cc;\n    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);\n    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);\n    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);\n    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);\n  }\n}\n\ntemplate <bool MASK, int EXPMODE>\nDEVI void softmax_core_ip(const AttnCtx& cx, AttnState& st, float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {\n  const float c = cx.p.c;\n#if ATTN_LEAN & 2\n  st.resc = 0;\n#endif\n  if constexpr (EXPMODE == -16 && !MASK) {  // staged stale max: the scores are kept (packed from copies) for the exact path\n    if (__all_sync(0xffffffffu, st.mA > -1e29f && st.mB > -1e29f)) {\n#if ATTN_LEAN & 1\n      const float kAf = st.kA, kBf = st.kB;\n#else\n      const float kAf = schrf_k0(st.mA * c - ATTN_POFF), kBf = schrf_k0(st.mB * c - ATTN_POFF);\n#endif\n      float v[64];\n#pragma unroll\n      for (int i = 0; i < 64; ++i) v[i] = fmaf(sacc[i], c, (i & 2) ? kBf : kAf);\n#if ATTN_SAFE_MAP >= 4\n      const float* certificate = reinterpret_cast<const float*>(cx.ring + stage_of(cx, k0 / NK) * STAGE + TILE_K + 65 * NK + 16);\n      const float norm_bound = fmaxf(certificate[0], certificate[1]);\n      const float score_bound = __fmul_ru(9.f, norm_bound);\n      const float lower = fmaf(-score_bound, c, fminf(kAf, kBf));\n      const float upper = fmaf(score_bound, c, fmaxf(kAf, kBf));\n      const bool safe_domain = __all_sync(0xffffffffu, norm_bound >= 0.f && lower >= 196608.f && upper < 196864.f);\n      if (safe_domain) {\n#pragma unroll\n        for (int i = 0; i < 64; ++i) v[i] = __uint_as_float(__float_as_uint(v[i]) << 17);\n      } else {\n#pragma unroll\n        for (int i = 0; i < 64; ++i) v[i] = schrf_safe_map(v[i]);\n      }\n#else\n#pragma unroll\n      for (int i = 0; i < 64; ++i) v[i] = schrf_safe_map(v[i]);\n#endif\n#pragma unroll\n      for (int cc = 0; cc < 4; ++cc) {\n        const float* x = v + 16 * cc;\n        pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);\n        pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);\n        pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);\n        pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);\n      }\n      uint32_t fl = 0u;\n#pragma unroll\n      for (int r = 0; r < 16; ++r) fl |= pa[r >> 2][r & 3] + 0x02020202u;\n      if (!__any_sync(0xffffffffu, (fl & 0x80808080u) != 0u)) {\n        scA = 1.f; scB = 1.f;\n        return;\n      }\n    }\n  }\n  if constexpr (EXPMODE == -14 && !MASK) {  // stale max, FA3-like subnormals (FP32 bit-pattern form)\n    if (__all_sync(0xffffffffu, st.mA > -1e29f && st.mB > -1e29f)) {\n      const float kAf = schrf_k0(st.mA * c - ATTN_POFF), kBf = schrf_k0(st.mB * c - ATTN_POFF);\n#pragma unroll\n      for (int cc = 0; cc < 4; ++cc) {\n        const float* x = sacc + 16 * cc;\n        pa[cc][0] = schrf_e4m3x4(x[0], x[1], x[4], x[5], c, kAf);\n        pa[cc][1] = schrf_e4m3x4(x[2], x[3], x[6], x[7], c, kBf);\n        pa[cc][2] = schrf_e4m3x4(x[8], x[9], x[12], x[13], c, kAf);\n        pa[cc][3] = schrf_e4m3x4(x[10], x[11], x[14], x[15], c, kBf);\n      }\n      uint32_t fl = 0u;\n#pragma unroll\n      for (int r = 0; r < 16; ++r) fl |= pa[r >> 2][r & 3] + 0x02020202u;  // bytes <= 0x7E: no carry between bytes\n      if (!__any_sync(0xffffffffu, (fl & 0x80808080u) != 0u)) {  // no byte reached 0x7E (P >= ~432 or saturated)\n        scA = 1.f; scB = 1.f;\n        return;\n      }\n    }\n  }\n  if constexpr (EXPMODE == -12 && !MASK) {  // stale max, FA3-like subnormals\n    if (__all_sync(0xffffffffu, st.mA > -1e29f && st.mB > -1e29f)) {\n      const float k1g = schrg_k1(c), kAg = schrg_k0(st.mA * c - ATTN_POFF), kBg = schrg_k0(st.mB * c - ATTN_POFF);\n      uint32_t h[32];\n#pragma unroll\n      for (int cc = 0; cc < 4; ++cc) {\n        const float* x = sacc + 16 * cc;\n        h[8 * cc + 0] = __byte_perm(schrg_bits(x[0], k1g, kAg), schrg_bits(x[1], k1g, kAg), 0x5410);\n        h[8 * cc + 1] = __byte_perm(schrg_bits(x[4], k1g, kAg), schrg_bits(x[5], k1g, kAg), 0x5410);\n        h[8 * cc + 2] = __byte_perm(schrg_bits(x[2], k1g, kBg), schrg_bits(x[3], k1g, kBg), 0x5410);\n        h[8 * cc + 3] = __byte_perm(schrg_bits(x[6], k1g, kBg), schrg_bits(x[7], k1g, kBg), 0x5410);\n        h[8 * cc + 4] = __byte_perm(schrg_bits(x[8], k1g, kAg), schrg_bits(x[9], k1g, kAg), 0x5410);\n        h[8 * cc + 5] = __byte_perm(schrg_bits(x[12], k1g, kAg), schrg_bits(x[13], k1g, kAg), 0x5410);\n        h[8 * cc + 6] = __byte_perm(schrg_bits(x[10], k1g, kBg), schrg_bits(x[11], k1g, kBg), 0x5410);\n        h[8 * cc + 7] = __byte_perm(schrg_bits(x[14], k1g, kBg), schrg_bits(x[15], k1g, kBg), 0x5410);\n      }\n      uint32_t m8[8];\n#pragma unroll\n      for (int i = 0; i < 8; ++i) m8[i] = hmax2(hmax2(h[4 * i], h[4 * i + 1]), hmax2(h[4 * i + 2], h[4 * i + 3]));\n      const uint32_t mm = hmax2(hmax2(hmax2(m8[0], m8[1]), hmax2(m8[2], m8[3])), hmax2(hmax2(m8[4], m8[5]), hmax2(m8[6], m8[7])));\n      const bool over = (mm & 0xFFFFu) > 0x5F00u || (mm >> 16) > 0x5F00u;  // f16 448 (all values >= +0: unsigned order)\n      if (!__any_sync(0xffffffffu, over)) {\n#pragma unroll\n        for (int cc = 0; cc < 4; ++cc)\n#pragma unroll\n          for (int j = 0; j < 4; ++j) {\n            uint16_t c01, c23;\n            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c01) : "r"(h[8 * cc + 2 * j]));\n            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c23) : "r"(h[8 * cc + 2 * j + 1]));\n            pa[cc][j] = (uint32_t)c01 | ((uint32_t)c23 << 16);\n          }\n        scA = 1.f; scB = 1.f;\n        return;\n      }\n    }\n  }\n  if constexpr ((EXPMODE == -6 || EXPMODE == -9) && !MASK) {\n    if (__all_sync(0xffffffffu, st.mA > -1e29f && st.mB > -1e29f)) {\n      const float k1 = 8.f * c;\n      const float kA = 1080.f + ATTN_SCHR_CB - 8.f * (st.mA * c - ATTN_POFF), kB = 1080.f + ATTN_SCHR_CB - 8.f * (st.mB * c - ATTN_POFF);\n      uint32_t h[32];\n      if constexpr (EXPMODE == -9) {  // clamp on the FMA pipe (values stay in [1024, 1152])\n        const float k1s = k1 * (1.f / 128.f), kAs = (kA - 1024.f) * (1.f / 128.f), kBs = (kB - 1024.f) * (1.f / 128.f);\n        auto S = [&](float x, float k0s) { return fmaf(schr_sat(x, k1s, k0s), 128.f, 1024.f); };\n#pragma unroll\n        for (int cc = 0; cc < 4; ++cc) {\n          const float* x = sacc + 16 * cc;\n          h[8 * cc + 0] = f2h2(S(x[1], kAs), S(x[0], kAs));\n          h[8 * cc + 1] = f2h2(S(x[5], kAs), S(x[4], kAs));\n          h[8 * cc + 2] = f2h2(S(x[3], kBs), S(x[2], kBs));\n          h[8 * cc + 3] = f2h2(S(x[7], kBs), S(x[6], kBs));\n          h[8 * cc + 4] = f2h2(S(x[9], kAs), S(x[8], kAs));\n          h[8 * cc + 5] = f2h2(S(x[13], kAs), S(x[12], kAs));\n          h[8 * cc + 6] = f2h2(S(x[11], kBs), S(x[10], kBs));\n          h[8 * cc + 7] = f2h2(S(x[15], kBs), S(x[14], kBs));\n        }\n      } else {\n#pragma unroll\n      for (int cc = 0; cc < 4; ++cc) {\n        const float* x = sacc + 16 * cc;\n        h[8 * cc + 0] = f2h2(fmaf(x[1], k1, kA), fmaf(x[0], k1, kA));\n        h[8 * cc + 1] = f2h2(fmaf(x[5], k1, kA), fmaf(x[4], k1, kA));\n        h[8 * cc + 2] = f2h2(fmaf(x[3], k1, kB), fmaf(x[2], k1, kB));\n        h[8 * cc + 3] = f2h2(fmaf(x[7], k1, kB), fmaf(x[6], k1, kB));\n        h[8 * cc + 4] = f2h2(fmaf(x[9], k1, kA), fmaf(x[8], k1, kA));\n        h[8 * cc + 5] = f2h2(fmaf(x[13], k1, kA), fmaf(x[12], k1, kA));\n        h[8 * cc + 6] = f2h2(fmaf(x[11], k1, kB), fmaf(x[10], k1, kB));\n        h[8 * cc + 7] = f2h2(fmaf(x[15], k1, kB), fmaf(x[14], k1, kB));\n      }\n      }\n      uint32_t m8[8];\n#pragma unroll\n      for (int i = 0; i < 8; ++i) m8[i] = hmax2(hmax2(h[4 * i], h[4 * i + 1]), hmax2(h[4 * i + 2], h[4 * i + 3]));\n      uint32_t mm = hmax2(hmax2(hmax2(m8[0], m8[1]), hmax2(m8[2], m8[3])), hmax2(hmax2(m8[4], m8[5]), hmax2(m8[6], m8[7])));\n      mm = hmax2(mm, 0x64006400u);\n      const bool over = (mm & 0xFFFFu) > 0x647Eu || (mm >> 16) > 0x647Eu;\n      if (!__any_sync(0xffffffffu, over)) {\n#pragma unroll\n        for (int cc = 0; cc < 4; ++cc)\n#pragma unroll\n          for (int j = 0; j < 4; ++j) {\n            if constexpr (EXPMODE == -9) pa[cc][j] = __byte_perm(h[8 * cc + 2 * j], h[8 * cc + 2 * j + 1], 0x6420);\n            else pa[cc][j] = __byte_perm(hmax2(h[8 * cc + 2 * j], 0x64006400u), hmax2(h[8 * cc + 2 * j + 1], 0x64006400u), 0x6420);\n          }\n        scA = 1.f; scB = 1.f;\n        return;\n      }\n    }\n  }\n  if constexpr (MASK) {\n#pragma unroll\n    for (int i = 0; i < 64; ++i) {\n      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);\n      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);\n      if (bad) sacc[i] = -INFINITY;\n    }\n  }\n#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))\n  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));\n  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));\n#undef MX4\n  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));\n  float nmA = st.mA, nmB = st.mB;\n  scA = 1.f; scB = 1.f;\n  if (!ATTN_VOTEMAX || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));\n    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);\n    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);\n    st.mA = nmA; st.mB = nmB;\n#if ATTN_LEAN & 1\n    if constexpr (EXPMODE == -15 || EXPMODE == -16) { st.kA = schrf_k0(nmA * c - ATTN_POFF); st.kB = schrf_k0(nmB * c - ATTN_POFF); }\n#endif\n#if ATTN_LEAN & 2\n    st.resc = 1;\n#endif\n  }\n  if constexpr (EXPMODE == -7) {  // exact: exp2 on the MUFU, RNE e4m3 (the v43 softmax arithmetic), in place, no turns\n    const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;\n#pragma unroll\n    for (int i = 0; i < 64; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);\n      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);\n      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);\n      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);\n    }\n    return;\n  }\n  const float k1 = 8.f * c, kA = 1080.f + ATTN_SCHR_CB - 8.f * (nmA * c - ATTN_POFF), kB = 1080.f + ATTN_SCHR_CB - 8.f * (nmB * c - ATTN_POFF);\n  if constexpr (EXPMODE == -15 || EXPMODE == -16) {  // staged: wide independent sweeps over the in-register scores\n#if ATTN_LEAN & 1\n    const float kAf = st.kA, kBf = st.kB;\n#else\n    const float kAf = schrf_k0(nmA * c - ATTN_POFF), kBf = schrf_k0(nmB * c - ATTN_POFF);\n#endif\n#pragma unroll\n    for (int i = 0; i < 64; ++i) sacc[i] = fmaf(sacc[i], c, (i & 2) ? kBf : kAf);\n#if ATTN_SAFE_MAP >= 4\n    const float* certificate = reinterpret_cast<const float*>(cx.ring + stage_of(cx, k0 / NK) * STAGE + TILE_K + 65 * NK + 16);\n      const float norm_bound = fmaxf(certificate[0], certificate[1]);\n    const float score_bound = __fmul_ru(9.f, norm_bound);\n    const float lower = fmaf(-score_bound, c, fminf(kAf, kBf));\n    const float upper = fmaf(score_bound, c, fmaxf(kAf, kBf));\n    const bool safe_domain = __all_sync(0xffffffffu, norm_bound >= 0.f && lower >= 196608.f && upper < 196864.f);\n    if (safe_domain) {\n#pragma unroll\n      for (int i = 0; i < 64; ++i) sacc[i] = __uint_as_float(__float_as_uint(sacc[i]) << 17);\n    } else {\n#pragma unroll\n      for (int i = 0; i < 64; ++i) sacc[i] = schrf_safe_map<false>(sacc[i]);\n    }\n#else\n#pragma unroll\n    for (int i = 0; i < 64; ++i) sacc[i] = schrf_safe_map<false>(sacc[i]);\n#endif\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);\n      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);\n      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);\n      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);\n    }\n    return;\n  }\n  if constexpr (EXPMODE == -13 || EXPMODE == -14) {\n    const float kAf = schrf_k0(nmA * c - ATTN_POFF), kBf = schrf_k0(nmB * c - ATTN_POFF);\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = schrf_e4m3x4(x[0], x[1], x[4], x[5], c, kAf);\n      pa[cc][1] = schrf_e4m3x4(x[2], x[3], x[6], x[7], c, kBf);\n      pa[cc][2] = schrf_e4m3x4(x[8], x[9], x[12], x[13], c, kAf);\n      pa[cc][3] = schrf_e4m3x4(x[10], x[11], x[14], x[15], c, kBf);\n    }\n    return;\n  }\n  if constexpr (EXPMODE == -11 || EXPMODE == -12) {\n    const float k1g = schrg_k1(c), kAg = schrg_k0(nmA * c - ATTN_POFF), kBg = schrg_k0(nmB * c - ATTN_POFF);\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = schrg_e4m3x4(x[0], x[1], x[4], x[5], k1g, kAg);\n      pa[cc][1] = schrg_e4m3x4(x[2], x[3], x[6], x[7], k1g, kBg);\n      pa[cc][2] = schrg_e4m3x4(x[8], x[9], x[12], x[13], k1g, kAg);\n      pa[cc][3] = schrg_e4m3x4(x[10], x[11], x[14], x[15], k1g, kBg);\n    }\n    return;\n  }\n  if constexpr (EXPMODE == -8 || EXPMODE == -9) {\n    const float k1s = k1 * (1.f / 128.f), kAs = (kA - 1024.f) * (1.f / 128.f), kBs = (kB - 1024.f) * (1.f / 128.f);\n#pragma unroll\n    for (int cc = 0; cc < 4; ++cc) {\n      const float* x = sacc + 16 * cc;\n      pa[cc][0] = schr16s_e4m3x4(x[0], x[1], x[4], x[5], k1s, kAs);\n      pa[cc][1] = schr16s_e4m3x4(x[2], x[3], x[6], x[7], k1s, kBs);\n      pa[cc][2] = schr16s_e4m3x4(x[8], x[9], x[12], x[13], k1s, kAs);\n      pa[cc][3] = schr16s_e4m3x4(x[10], x[11], x[14], x[15], k1s, kBs);\n    }\n    return;\n  }\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const float* x = sacc + 16 * cc;\n    pa[cc][0] = schr16_e4m3x4(x[0], x[1], x[4], x[5], k1, kA);\n    pa[cc][1] = schr16_e4m3x4(x[2], x[3], x[6], x[7], k1, kB);\n    pa[cc][2] = schr16_e4m3x4(x[8], x[9], x[12], x[13], k1, kA);\n    pa[cc][3] = schr16_e4m3x4(x[10], x[11], x[14], x[15], k1, kB);\n  }\n}\n\ntemplate <int EXPMODE, int RR = 0>\nDEVI void softmax_tile(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pa)[4][4], float& scA, float& scB) {\n  const AttnArgs& p = cx.p;\n  const int k0 = t * NK;\n  const int L = cx.L, nk = cx.nk;\n  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);\n  if constexpr (EXPMODE == -5 || EXPMODE == -6 || EXPMODE == -7 || EXPMODE == -8 || EXPMODE == -9 || EXPMODE == -11 || EXPMODE == -12 || EXPMODE == -13 || EXPMODE == -14 || EXPMODE == -15 || EXPMODE == -16) {  // okc-kernels/J: in place, no turns\n    if (need_mask) softmax_core_ip<true, EXPMODE>(cx, st, sacc, k0, pa, scA, scB);\n    else softmax_core_ip<false, EXPMODE>(cx, st, sacc, k0, pa, scA, scB);\n  } else if constexpr (RR > 1) {\n    if (need_mask) softmax_core_rr<true, RR, EXPMODE>(cx, st, sacc, k0, pa, scA, scB);\n    else softmax_core_rr<false, RR, EXPMODE>(cx, st, sacc, k0, pa, scA, scB);\n  } else {\n    if (need_mask) softmax_core<EXPMODE, true>(cx, st, sacc, k0, pa, scA, scB);\n    else softmax_core<EXPMODE, false>(cx, st, sacc, k0, pa, scA, scB);\n  }\n}\n\nDEVI void issue_pv(const AttnCtx& cx, float* o, uint32_t (&pa)[4][4], int stage) {\n  uint8_t* vst = cx.ring + stage * STAGE + TILE_K;\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#if ATTN_TRIM & 2\n  const uint64_t dv = cx.dv0 + (uint64_t)(stage * (STAGE >> 4));\n#else\n  const uint64_t dv = desc_sw128(smem_u32(vst));\n#endif\n  fence_u<16>(&pa[0][0]);\n  fence_f<36>(o);\n  wg_fence();\n#pragma unroll\n#if ATTN_TRIM & 4\n  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72_c<1>(o, pa[cc], dv + 2 * cc);\n#else\n  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);\n#endif\n  wg_commit();\n  fence_f<36>(o);\n#else\n  uint8_t* pw = cx.ring + ASTAGES * STAGE + cx.wg * 64 * 128;  // sm80 emulation staging\n  const int rl = 16 * cx.w + cx.g;\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    *reinterpret_cast<uint32_t*>(pw + rl * 128 + 32 * cc + 4 * cx.t4) = pa[cc][0];\n    *reinterpret_cast<uint32_t*>(pw + (rl + 8) * 128 + 32 * cc + 4 * cx.t4) = pa[cc][1];\n    *reinterpret_cast<uint32_t*>(pw + rl * 128 + 32 * cc + 16 + 4 * cx.t4) = pa[cc][2];\n    *reinterpret_cast<uint32_t*>(pw + (rl + 8) * 128 + 32 * cc + 16 + 4 * cx.t4) = pa[cc][3];\n  }\n  named_bar_sync(2 + cx.wg, 128);\n#pragma unroll 1\n  for (int jj = 0; jj < 9; ++jj) {\n#pragma unroll 1\n    for (int e = 0; e < 4; ++e) {\n      const int r = rl + ((e >> 1) << 3);\n      const int dcol = 8 * jj + 2 * cx.t4 + (e & 1);\n      float acc = 0.f;\n      for (int sl = 0; sl < 128; ++sl) {\n        const float pv = e4m3_to_float(pw[r * 128 + sl]);\n        const float vv = e4m3_to_float(vst[dcol * 128 + ((((sl >> 4) ^ (dcol & 7))) << 4) + (sl & 15)]);\n        acc += pv * vv;\n      }\n      o[4 * jj + e] += acc;\n    }\n  }\n  named_bar_sync(2 + cx.wg, 128);\n#endif\n}\n\nDEVI void rescale_o(AttnState& st, float scA, float scB) {\n  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {\n#pragma unroll\n    for (int jj = 0; jj < 9; ++jj) {\n      st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;\n      st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;\n    }\n  }\n}\ntemplate <int EXPMODE>\nDEVI void rescale_o_t(AttnState& st, float scA, float scB) {\n#if ATTN_LEAN & 2\n  if constexpr (EXPMODE == -15 || EXPMODE == -16) {\n    if (st.resc) {\n#pragma unroll\n      for (int jj = 0; jj < 9; ++jj) {\n        st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;\n        st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;\n      }\n    }\n    return;\n  }\n#endif\n  rescale_o(st, scA, scB);\n}\n\nDEVI void release_stage(const AttnCtx& cx, int stage) {\n  __syncwarp();\n  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * stage);\n}\n\n#ifndef ATTN_EARLY_TEST\n#define ATTN_EARLY_TEST 0  // test the next tile\'s K/V barrier (non-blocking) before the P.V wait; skip the blocking wait\n#endif\nDEVI bool mbar_test(uint32_t bar, uint32_t parity) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  uint32_t r;\n  asm volatile("{\\n.reg .pred p;\\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\\nselp.u32 %0, 1, 0, p;\\n}\\n"\n               : "=r"(r) : "r"(bar), "r"(parity) : "memory");\n  return r != 0;\n#else\n  return false;\n#endif\n}\ntemplate <int EXPMODE, int RR = 0>\nDEVI void pipe_step(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {\n  const int s = stage_of(cx, t), sp = stage_of(cx, t - 1);\n#ifdef ATTN_PROF\n  const long long c0 = clock64();\n#endif\n  if (!ATTN_EARLY_TEST || !st.nready) mbar_wait(cx.bars + 8 * s, phase_of(cx, t));\n#ifdef ATTN_PROF\n  const long long c1 = clock64();\n#endif\n  issue_qk(cx, sacc, s);\n#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)\n  emul_qk(cx, sacc, s);\n#endif\n  issue_pv(cx, st.o, pin, sp);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run\n#endif\n#ifdef ATTN_PROF\n  const long long c2 = clock64();\n#endif\n  float scA, scB;\n  softmax_tile<EXPMODE, RR>(cx, st, sacc, t, pout, scA, scB);\n#ifdef ATTN_PROF\n  const long long c3 = clock64();\n#endif\n  if (ATTN_EARLY_TEST) st.nready = t + 1 <= cx.t_end && mbar_test(cx.bars + 8 * stage_of(cx, t + 1), phase_of(cx, t + 1));\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  wg_wait<0>();  // P.V(t-1) is done\n#endif\n  fence_u<16>(&pin[0][0]);\n  fence_f<36>(st.o);\n  release_stage(cx, sp);\n  rescale_o_t<EXPMODE>(st, scA, scB);\n#ifdef ATTN_PROF\n  st.pw += c1 - c0; st.pq += c2 - c1; st.ps += c3 - c2; st.pp += clock64() - c3;\n#endif\n}\n\nDEVI void pipe_last(const AttnCtx& cx, AttnState& st, uint32_t (&pin)[4][4]) {\n  const int sl = stage_of(cx, cx.t_end);\n  issue_pv(cx, st.o, pin, sl);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  wg_wait<0>();\n#endif\n  fence_u<16>(&pin[0][0]);\n  fence_f<36>(st.o);\n  release_stage(cx, sl);\n}\n\n// okc-kernels/J ATTN_LEAN & 4: pipe_step for an unmasked tile whose ring stage S is known at compile time (t_ring = t_begin)\ntemplate <int EXPMODE, int RR, int S>\nDEVI void pipe_step_s(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t ph, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {\n  constexpr int SP = (S + ASTAGES - 1) % ASTAGES;\n  mbar_wait(cx.bars + 8 * S, ph);\n  issue_qk(cx, sacc, S);\n#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)\n  emul_qk(cx, sacc, S);\n#endif\n  issue_pv(cx, st.o, pin, SP);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run\n#endif\n  float scA, scB;\n  softmax_core_ip<false, EXPMODE>(cx, st, sacc, t * NK, pout, scA, scB);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  wg_wait<0>();  // P.V(t-1) is done\n#endif\n  fence_u<16>(&pin[0][0]);\n  fence_f<36>(st.o);\n  release_stage(cx, SP);\n  rescale_o_t<EXPMODE>(st, scA, scB);\n}\n\n// two P register sets alternate (no copies: a copy into an in-flight wgmma\'s operand serializes the pipeline)\ntemplate <int EXPMODE, int RR = 0>\nDEVI void attn_pipe(const AttnCtx& cx, AttnState& st, float* sacc) {\n  const int tb = cx.t_begin, te = cx.t_end;\n  if (tb > te) return;\n  uint32_t p0[4][4], p1[4][4];\n  {\n    const int s = stage_of(cx, tb);\n    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));\n    issue_qk(cx, sacc, s);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    wg_wait<0>();\n#else\n    emul_qk(cx, sacc, s);\n#endif\n    float scA, scB;\n    softmax_tile<EXPMODE, RR>(cx, st, sacc, tb, p0, scA, scB);  // O is still zero: nothing to rescale\n  }\n  int t = tb + 1;\n#if (ATTN_LEAN & 4) && !ATTN_EARLY_TEST && !defined(ATTN_PROF)\n  if constexpr ((EXPMODE == -15 || EXPMODE == -16) && ASTAGES == 4 && RR <= 1) {\n    // this CTA\'s fully unmasked tiles [tu_lo, tu_hi], mirroring softmax_tile\'s need_mask\n    const int A = cx.nk - cx.L + cx.q_first;\n    const int tu_hi = (A - NK + 1 >= 0) ? (A - NK + 1) / NK : -1;\n    const int Bv = cx.nk - cx.L + cx.q_last - cx.p.window + 1;\n    const int tu_lo = (!cx.p.window || Bv <= 0) ? 0 : (Bv + NK - 1) / NK;\n    // shipped x2 steps until t is unmasked and sits in ring stage 1 ((t - t_ring) % 4 == 1, t_ring == tb)\n    for (; t + 1 <= te && (t < tu_lo || ((t - tb - 1) & 3)); t += 2) {\n      pipe_step<EXPMODE, RR>(cx, st, sacc, t, p0, p1);\n      pipe_step<EXPMODE, RR>(cx, st, sacc, t + 1, p1, p0);\n    }\n    uint32_t ph = ((unsigned)(t - tb) >> 2) & 1u;  // phase of tiles t .. t+2; t+3 opens the next ring lap\n    for (; t + 3 <= te && t + 3 <= tu_hi; t += 4) {\n      pipe_step_s<EXPMODE, RR, 1>(cx, st, sacc, t, ph, p0, p1);\n      pipe_step_s<EXPMODE, RR, 2>(cx, st, sacc, t + 1, ph, p1, p0);\n      pipe_step_s<EXPMODE, RR, 3>(cx, st, sacc, t + 2, ph, p0, p1);\n      pipe_step_s<EXPMODE, RR, 0>(cx, st, sacc, t + 3, ph ^ 1u, p1, p0);\n      ph ^= 1u;\n    }\n  }\n#endif\n  for (; t + 1 <= te; t += 2) {\n    pipe_step<EXPMODE, RR>(cx, st, sacc, t, p0, p1);\n    pipe_step<EXPMODE, RR>(cx, st, sacc, t + 1, p1, p0);\n  }\n  if (t <= te) {\n    pipe_step<EXPMODE, RR>(cx, st, sacc, t, p0, p1);\n    pipe_last(cx, st, p1);\n  } else {\n    pipe_last(cx, st, p0);\n  }\n}\n\n#ifndef ATTN_EARLY_QK\n#define ATTN_EARLY_QK 0\n#endif\n// Early QK^T: QK(t+1) is issued as soon as softmax(t) has packed P(t) (S is dead then), so its latency hides behind the\n// P.V(t-1) drain, the O rescale and the next step\'s P.V issue instead of opening the next step. On entry QK(t) is in\n// flight.\ntemplate <int EXPMODE, int RR, bool MORE>\nDEVI void pipe_step_eq(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {\n  // compile-time MORE: a wgmma issued under a runtime branch serializes the kernel (ptxas C7513)\n  const int sp = stage_of(cx, t - 1);\n  issue_pv(cx, st.o, pin, sp);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run\n#endif\n  float scA, scB;\n  softmax_tile<EXPMODE, RR>(cx, st, sacc, t, pout, scA, scB);\n  if constexpr (MORE) {\n    const int sn = stage_of(cx, t + 1);\n    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));\n    issue_qk(cx, sacc, sn);\n#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)\n    emul_qk(cx, sacc, sn);\n#endif\n  }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if constexpr (MORE) wg_wait<1>();  // P.V(t-1) is done; QK(t+1) may still run\n  else wg_wait<0>();\n#endif\n  fence_u<16>(&pin[0][0]);\n  fence_f<36>(st.o);\n  release_stage(cx, sp);\n  rescale_o_t<EXPMODE>(st, scA, scB);\n}\n\ntemplate <int EXPMODE, int RR = 0>\nDEVI void attn_pipe_eq(const AttnCtx& cx, AttnState& st, float* sacc) {\n  const int tb = cx.t_begin, te = cx.t_end;\n  if (tb > te) return;\n  uint32_t p0[4][4], p1[4][4];\n  {\n    const int s = stage_of(cx, tb);\n    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));\n    issue_qk(cx, sacc, s);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    wg_wait<0>();\n#else\n    emul_qk(cx, sacc, s);\n#endif\n    float scA, scB;\n    softmax_tile<EXPMODE, RR>(cx, st, sacc, tb, p0, scA, scB);  // O is still zero: nothing to rescale\n  }\n  {  // QK(tb + 1) runs while the first tile\'s tail drains. Issued even for a single-tile range (the producer loads a\n     // dummy tile): a separate single-tile path makes ptxas serialize every wgmma (C7511)\n    const int sn = stage_of(cx, tb + 1);\n    mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));\n    issue_qk(cx, sacc, sn);\n#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)\n    emul_qk(cx, sacc, sn);\n#endif\n  }\n  int t = tb + 1;\n  for (; t + 2 <= te; t += 2) {\n    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t, p0, p1);\n    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t + 1, p1, p0);\n  }\n  if (t + 1 == te) {\n    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t, p0, p1);\n    pipe_step_eq<EXPMODE, RR, false>(cx, st, sacc, t + 1, p1, p0);\n    pipe_last(cx, st, p0);\n  } else if (t == te) {\n    pipe_step_eq<EXPMODE, RR, false>(cx, st, sacc, t, p0, p1);\n    pipe_last(cx, st, p1);\n  } else {  // a single-tile range: P(tb) is in p0; pipe_last\'s wait also retires the dummy QK\n    pipe_last(cx, st, p0);\n  }\n}\n\n// Deeper pipeline: QK(t+1) and P.V(t-1) both run on the tensor cores during softmax(t) (two S and two P register sets).\ntemplate <int EXPMODE>\nDEVI void pipe2_step(const AttnCtx& cx, AttnState& st, int t, float* s_cur, float* s_next, uint32_t (&pin)[4][4],\n                     uint32_t (&pout)[4][4]) {\n  const bool more = t + 1 <= cx.t_end;\n  if (more) {\n    const int sn = stage_of(cx, t + 1);\n    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));\n    issue_qk(cx, s_next, sn);\n#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)\n    emul_qk(cx, s_next, sn);\n#endif\n  }\n  const int sp = stage_of(cx, t - 1);\n  issue_pv(cx, st.o, pin, sp);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if (more) wg_wait<2>();  // QK(t) is done\n  else wg_wait<1>();\n#endif\n  float scA, scB;\n  softmax_tile<EXPMODE>(cx, st, s_cur, t, pout, scA, scB);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  wg_wait<0>();  // P.V(t-1) (and QK(t+1), issued before it) are done\n#endif\n  fence_u<16>(&pin[0][0]);\n  fence_f<36>(st.o);\n  release_stage(cx, sp);\n  rescale_o(st, scA, scB);\n}\n\ntemplate <int EXPMODE>\nDEVI void attn_pipe2(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {\n  const int tb = cx.t_begin, te = cx.t_end;\n  if (tb > te) return;\n  uint32_t p0[4][4], p1[4][4];\n  {\n    const int s = stage_of(cx, tb);\n    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));\n    issue_qk(cx, s0, s);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    wg_wait<0>();\n#else\n    emul_qk(cx, s0, s);\n#endif\n    if (tb + 1 <= te) {\n      const int sn = stage_of(cx, tb + 1);\n      mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));\n      issue_qk(cx, s1, sn);\n#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)\n      emul_qk(cx, s1, sn);\n#endif\n    }\n    float scA, scB;\n    softmax_tile<EXPMODE>(cx, st, s0, tb, p0, scA, scB);\n  }\n  int t = tb + 1;\n  for (; t + 1 <= te; t += 2) {\n    pipe2_step<EXPMODE>(cx, st, t, s1, s0, p0, p1);\n    pipe2_step<EXPMODE>(cx, st, t + 1, s0, s1, p1, p0);\n  }\n  if (t <= te) {\n    pipe2_step<EXPMODE>(cx, st, t, s1, s0, p0, p1);\n    pipe_last(cx, st, p1);\n  } else {\n    pipe_last(cx, st, p0);\n  }\n}\n\n// ---------------- variant 53: two consumer warpgroups (240 registers), two S register sets, one P set, exp turns ----------------\n// Step t (QK(t) in flight on entry): issue P.V(t-1); issue QK(t+1) into the other S set; wait QK(t); softmax(t): row max\n// (vote-skipped), my exp turn (the other warpgroup\'s turn starts after ATTN_RR_HAND exps), then wait P.V(t-1), rescale O,\n// pack P(t). P.V(t-1) and QK(t+1) run on the tensor cores during the softmax; the two warpgroups alternate on the exp2\n// units. MORE (another tile follows) is compile-time: a wgmma issued under a runtime branch serializes (C7513).\n#ifndef ATTN_P3_HAND\n#define ATTN_P3_HAND ATTN_RR_HAND\n#endif\n#ifndef ATTN_P3_DIRECT\n#define ATTN_P3_DIRECT 0  // 1: exps packed straight into P (S only read); needs ATTN_P3_PVW >= 1\n#endif\n#ifndef ATTN_P3_PVW\n#define ATTN_P3_PVW 0  // where softmax(t) waits for P.V(t-1): 0 after the exps, 1 after the row max, 2 before the row max\n#endif\ntemplate <bool MASK, int RR, bool PVPEND, bool MORE>\nDEVI void softmax_core_p3(const AttnCtx& cx, AttnState& st, float* sacc, int k0, uint32_t (&pa)[4][4]) {\n  auto pv_wait = [&]() {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    if constexpr (PVPEND) {\n      if constexpr (MORE) wg_wait<1>();  // QK(t+1), issued after P.V(t-1), may still run\n      else wg_wait<0>();\n    }\n#endif\n    fence_u<16>(&pa[0][0]);\n    fence_f<36>(st.o);\n  };\n  if constexpr (ATTN_P3_PVW == 2) pv_wait();\n  if constexpr (MASK) {\n#pragma unroll\n    for (int i = 0; i < 64; ++i) {\n      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);\n      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);\n      if (bad) sacc[i] = -INFINITY;\n    }\n  }\n  const float c = cx.p.c;\n#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))\n  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));\n  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));\n#undef MX4\n  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));\n  float nmA = st.mA, nmB = st.mB;\n  float scA = 1.f, scB = 1.f;\n  if (!ATTN_VOTEMAX || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));\n    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);\n    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);\n    st.mA = nmA; st.mB = nmB;\n  }\n  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;\n  if constexpr (ATTN_P3_PVW >= 1) {\n    if constexpr (ATTN_P3_PVW == 1) pv_wait();\n    rescale_o(st, scA, scB);\n  }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#ifdef ATTN_PROF\n  const long long tq0 = clock64();\n#endif\n  if constexpr (RR > 1) named_bar_sync(4 + cx.wg, 256);  // my turn\n#ifdef ATTN_PROF\n  st.pt += clock64() - tq0;\n#endif\n  fence_f<64>(sacc);\n#endif\n#if ATTN_P3_DIRECT\n  // exps packed straight into P (S is only read: nothing written over a wgmma accumulator)\n  static_assert(ATTN_P3_PVW >= 1, "direct packing overwrites P during the exps: wait for P.V(t-1) first");\n  auto pk = [&](int r) -> uint32_t {\n    const int cc = r >> 2, j = r & 3;\n    const int base = 16 * cc + ((j & 2) ? 8 : 0) + ((j & 1) ? 2 : 0);\n    const float off = (j & 1) ? offB : offA;\n    return pack_e4m3x4(exp2f(fmaf(sacc[base], c, -off)), exp2f(fmaf(sacc[base + 1], c, -off)),\n                       exp2f(fmaf(sacc[base + 4], c, -off)), exp2f(fmaf(sacc[base + 5], c, -off)));\n  };\n#pragma unroll\n  for (int r = 0; r < 16; ++r) {\n    pa[r >> 2][r & 3] = pk(r);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    if constexpr (RR > 1) {\n      if (4 * (r + 1) == (ATTN_P3_HAND & ~3)) {\n        fence_u<(ATTN_P3_HAND >> 2)>(&pa[0][0]);\n        named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);\n      }\n    }\n#endif\n  }\n#else\n#pragma unroll\n  for (int i = 0; i < ATTN_P3_HAND; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if constexpr (RR > 1) {\n    fence_f<ATTN_P3_HAND>(sacc);\n    named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);\n  }\n#endif\n#pragma unroll\n  for (int i = ATTN_P3_HAND; i < 64; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));\n  // P.V(t-1) reads P and accumulates into O: it must be done before O is rescaled and P is overwritten\n  if constexpr (ATTN_P3_PVW == 0) {\n    pv_wait();\n    rescale_o(st, scA, scB);\n  }\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const float* x = sacc + 16 * cc;\n    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);\n    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);\n    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);\n    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);\n  }\n#endif\n}\n\ntemplate <int RR, bool PVPEND, bool MORE>\nDEVI void softmax_tile_p3(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pa)[4][4]) {\n  const AttnArgs& p = cx.p;\n  const int k0 = t * NK;\n  const int L = cx.L, nk = cx.nk;\n  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);\n#ifdef ATTN_P3_DBG_NOMASK  // compile experiment only (wrong results on boundary tiles)\n  softmax_core_p3<false, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);\n#else\n  if (need_mask) softmax_core_p3<true, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);\n  else softmax_core_p3<false, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);\n#endif\n}\n\ntemplate <int RR, bool MORE>\nDEVI void pipe3_step(const AttnCtx& cx, AttnState& st, int t, float* s_cur, float* s_next, uint32_t (&pa)[4][4]) {\n  const int sp = stage_of(cx, t - 1);\n#ifdef ATTN_PROF\n  const long long c0 = clock64();\n#endif\n#ifndef ATTN_P3_DBG_NOPV  // compile experiment only: no P.V in the loop\n  issue_pv(cx, st.o, pa, sp);  // P(t-1), V(t-1)\n#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  wg_fence(); wg_commit();\n#endif\n#ifdef ATTN_PROF\n  const long long ca = clock64();\n  long long cb = ca;\n#endif\n  if constexpr (MORE) {\n    const int sn = stage_of(cx, t + 1);\n    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));\n#ifdef ATTN_PROF\n    cb = clock64();\n#endif\n    issue_qk(cx, s_next, sn);\n  }\n#ifdef ATTN_PROF\n  const long long c1 = clock64();\n#endif\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if constexpr (MORE) wg_wait<2>();  // QK(t) is done; P.V(t-1) and QK(t+1) may still run\n  else wg_wait<1>();\n#endif\n#ifdef ATTN_PROF\n  const long long c2 = clock64();\n#endif\n  softmax_tile_p3<RR, true, MORE>(cx, st, s_cur, t, pa);\n#ifdef ATTN_PROF\n  const long long c3 = clock64();\n#endif\n  release_stage(cx, sp);\n#ifdef ATTN_PROF\n#ifdef ATTN_P3_PROF_ISSUE  // "wait" = P.V issue, "qk" = K/V barrier wait, "pv" = QK issue + QK wait + the tail\n  st.pw += ca - c0; st.pq += cb - ca; st.ps += c3 - c2; st.pp += (c2 - cb) + (clock64() - c3);\n#else\n  st.pw += c1 - c0; st.pq += c2 - c1; st.ps += c3 - c2; st.pp += clock64() - c3;\n#endif\n#endif\n}\n\ntemplate <int RR>\nDEVI void attn_pipe3(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {\n  const int tb = cx.t_begin, te = cx.t_end;\n  if (tb > te) return;\n  uint32_t pa[4][4];\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  {\n    // QK(tb + 1) is issued even for a single-tile range (the producer loads a dummy tile): one uniform prologue\n    // (a separate single-tile path makes ptxas serialize every wgmma: C7511)\n    const int s = stage_of(cx, tb), sn = stage_of(cx, tb + 1);\n    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));\n    issue_qk(cx, s0, s);\n    mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));\n    issue_qk(cx, s1, sn);\n    wg_wait<1>();  // QK(tb) is done; QK(tb+1) may still run\n    softmax_tile_p3<RR, false, true>(cx, st, s0, tb, pa);  // O is still zero: nothing pending on it\n  }\n  int t = tb + 1;  // QK(t) in flight, into s1\n  for (; t + 1 < te; t += 2) {\n    pipe3_step<RR, true>(cx, st, t, s1, s0, pa);\n    pipe3_step<RR, true>(cx, st, t + 1, s0, s1, pa);\n  }\n  if (t + 1 == te) {  // two tiles left\n    pipe3_step<RR, true>(cx, st, t, s1, s0, pa);\n    pipe3_step<RR, false>(cx, st, t + 1, s0, s1, pa);\n  } else if (t == te) {  // one tile left\n    pipe3_step<RR, false>(cx, st, t, s1, s0, pa);\n  } else {  // a single-tile range: retire the dummy QK\n    wg_wait<0>();\n  }\n  pipe_last(cx, st, pa);\n#endif\n}\n\n// ---------------- half tiles, software-pipelined (QK of the next 64-key half and P.V of the previous one run on the\n// tensor cores during this half\'s softmax; two S and two P register sets of half size fit three warpgroups) ----------------\ntemplate <bool MASK>\nDEVI void softmax_half(const AttnCtx& cx, AttnState& st, const float* sacc, int k0, uint32_t (&pa)[2][4], float& scA, float& scB) {\n  auto V = [&](int i) -> float {\n    if constexpr (!MASK) {\n      return sacc[i];\n    } else {\n      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);\n      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);\n      return bad ? -INFINITY : sacc[i];\n    }\n  };\n  const float c = cx.p.c;\n#define MX4(o) fmaxf(fmaxf(V(o), V((o) + 1)), fmaxf(V((o) + 4), V((o) + 5)))\n  float tmA = fmaxf(fmaxf(MX4(0), MX4(8)), fmaxf(MX4(16), MX4(24)));\n  float tmB = fmaxf(fmaxf(MX4(2), MX4(10)), fmaxf(MX4(18), MX4(26)));\n#undef MX4\n  float nmA = st.mA, nmB = st.mB;\n  scA = 1.f; scB = 1.f;\n  // exact skip: when no lane\'s local maximum exceeds its row\'s running maximum, every row of this warp keeps\n  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units\n  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));\n    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));\n    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));\n    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);\n    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);\n    st.mA = nmA; st.mB = nmB;\n  }\n  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;\n  auto E = [&](int i) -> float { return exp2f(fmaf(V(i), c, (i & 2) ? -offB : -offA)); };\n#pragma unroll\n  for (int cc = 0; cc < 2; ++cc) {\n    const int o = 16 * cc;\n    pa[cc][0] = pack_e4m3x4(E(o + 0), E(o + 1), E(o + 4), E(o + 5));\n    pa[cc][1] = pack_e4m3x4(E(o + 2), E(o + 3), E(o + 6), E(o + 7));\n    pa[cc][2] = pack_e4m3x4(E(o + 8), E(o + 9), E(o + 12), E(o + 13));\n    pa[cc][3] = pack_e4m3x4(E(o + 10), E(o + 11), E(o + 14), E(o + 15));\n  }\n}\n\nDEVI void softmax_half_tile(const AttnCtx& cx, AttnState& st, const float* sacc, int u, uint32_t (&pa)[2][4], float& scA, float& scB) {\n  const AttnArgs& p = cx.p;\n  const int k0 = (u >> 1) * NK + 64 * (u & 1);\n  const int L = cx.L, nk = cx.nk;\n  const bool need_mask = (k0 + 63 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);\n  if (need_mask) softmax_half<true>(cx, st, sacc, k0, pa, scA, scB);\n  else softmax_half<false>(cx, st, sacc, k0, pa, scA, scB);\n}\n\ntemplate <int H>\nDEVI void issue_pv_h(const AttnCtx& cx, float* o, uint32_t (&pa)[2][4], int stage) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  uint8_t* vst = cx.ring + stage * STAGE + TILE_K;\n  uint64_t dv0 = desc_sw128(smem_u32(vst)) + 4 * H;\n  uint64_t dv1 = dv0 + 2;\n  asm volatile("" : "+l"(dv0), "+l"(dv1));\n  fence_u<8>(&pa[0][0]);\n  fence_f<36>(o);\n  wg_fence();\n  wgmma_fp8_rs_n72(o, pa[0], dv0, 1);\n  wgmma_fp8_rs_n72(o, pa[1], dv1, 1);\n  wg_commit();\n  fence_f<36>(o);\n#endif\n}\n\n// sub-step u = 2 t + h covers keys [128 t + 64 h, +64); H (= u & 1) is a compile-time constant at every call\ntemplate <int H>\nDEVI void issue_qk_u(const AttnCtx& cx, float* s, int u) {\n  const int t = u >> 1;\n  const int st = stage_of(cx, t);\n  if (H == 0) mbar_wait(cx.bars + 8 * st, phase_of(cx, t));\n  issue_qk_h(cx, s, st, H);\n}\n\n// MORE: issue the next half\'s QK (every step but the last; the wgmma groups never depend on a runtime branch)\ntemplate <int HC, bool MORE>\nDEVI void pipe2h_step(const AttnCtx& cx, AttnState& st, int u, float* s_cur, float* s_next, uint32_t (&pin)[2][4],\n                      uint32_t (&pout)[2][4]) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if constexpr (MORE) issue_qk_u<1 - HC>(cx, s_next, u + 1);\n  const int up = u - 1;\n  issue_pv_h<1 - HC>(cx, st.o, pin, stage_of(cx, up >> 1));\n  if constexpr (MORE) wg_wait<2>();  // QK(u) is done\n  else wg_wait<1>();\n  float scA = 1.f, scB = 1.f;\n#if ATTN_BISECT == 1\n  for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) pout[i][j] = __float_as_uint(s_cur[4 * i + j]);\n#else\n  softmax_half_tile(cx, st, s_cur, u, pout, scA, scB);\n#endif\n  wg_wait<0>();  // P.V(u-1) (and QK(u+1), issued before it) are done\n  fence_u<8>(&pin[0][0]);\n  fence_f<36>(st.o);\n  if (HC == 0) release_stage(cx, stage_of(cx, up >> 1));  // u-1 was the second half of its tile\n#if ATTN_BISECT != 2\n  rescale_o(st, scA, scB);\n#endif\n#endif\n}\n\nDEVI void attn_pipe2h(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  const int tb = cx.t_begin, te = cx.t_end;\n  if (tb > te) return;\n  const int u0 = 2 * tb, u_end = 2 * te + 1;\n  uint32_t p0[2][4], p1[2][4];\n  {\n    issue_qk_u<0>(cx, s0, u0);\n    wg_wait<0>();\n    issue_qk_u<1>(cx, s1, u0 + 1);  // u_end >= u0 + 1 always (two halves per tile)\n    float scA, scB;\n    softmax_half_tile(cx, st, s0, u0, p0, scA, scB);\n  }\n  int u = u0 + 1;  // odd\n  for (; u < u_end; u += 2) {\n    pipe2h_step<1, true>(cx, st, u, s1, s0, p0, p1);\n    pipe2h_step<0, true>(cx, st, u + 1, s0, s1, p1, p0);\n  }\n  // u == u_end here (odd: the last tile\'s second half)\n  pipe2h_step<1, false>(cx, st, u, s1, s0, p0, p1);\n  issue_pv_h<1>(cx, st.o, p1, stage_of(cx, te));\n  wg_wait<0>();\n  fence_u<8>(&p1[0][0]);\n  fence_f<36>(st.o);\n  release_stage(cx, stage_of(cx, te));\n#endif\n}\n\n#ifndef ATTN_PADV\n#define ATTN_PADV 0\n#endif\ntemplate <int NWG, int EXPMODE, bool OVL, bool PIPE = false, bool PIPE2 = false, bool RRS = false, bool HALF = false, bool PIPE2H = false,\n          bool PIPE3 = false>\n#ifdef ATTN_DBG_LB  // compile probe only: the register budget ptxas would need (the kernel cannot launch like this)\n__global__ void __launch_bounds__(ATTN_DBG_LB, 1) attn_fwd_kernel(AttnArgs p) {\n#else\n__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_fwd_kernel(AttnArgs p) {\n#endif\n  if constexpr (ATTN_EARLY_Q) pdl_trigger_attn();\n  else pdl_enter_attn();\n  constexpr int QBT = 8 * NWG;\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  const uint32_t raw = smem_u32(smem_raw);\n  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;\n  uint8_t* base = smem_raw + pad;\n  const uint32_t bars = smem_u32(base);           // full[4], empty[4]\n  uint8_t* qs = base + 1024;                      // 64*NWG rows x 64 B (SW64)\n  uint8_t* ring = qs + 4096 * NWG;                // ASTAGES x (K tile, V tile)\n#ifdef ATTN_PROF\n  const size_t cta_id = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;\n  if (threadIdx.x == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 0] = gtimer();\n#endif\n  // okc-kernels/B vjexp hybrid split (p.hyb_s > 1, B == 1): grid.x = 2 (nqb - hyb_nt) whole CTAs (heaviest query block\n  // first, the two heads interleaved), then hyb_nt lightest query blocks x 2 heads x hyb_s key splits, dispatched last so\n  // the last wave is made of short CTAs; only those write partials (ws [hyb_s][QBT hyb_nt][16][66])\n  int qb_ = p.nqb - 1 - (int)blockIdx.x, h_ = blockIdx.y & 1, split_ = blockIdx.y >> 1, ns_ = p.nsplit;\n  if (p.hyb_s > 1) {\n    const int nw = 2 * (p.nqb - p.hyb_nt), x = blockIdx.x;\n    if (x < nw) {\n      qb_ = p.nqb - 1 - (x >> 1); h_ = x & 1; split_ = 0; ns_ = 1;\n    } else {\n      const int y = x - nw, r = y % (2 * p.hyb_s);\n      qb_ = p.hyb_nt - 1 - y / (2 * p.hyb_s); h_ = r & 1; split_ = r >> 1; ns_ = p.hyb_s;\n    }\n  }\n  const int qb = qb_, h = h_, split = split_, b = blockIdx.z, nsplit_cta = ns_;\n  const int L = p.L;\n  const int seq = p.seq_lens[b];\n  const int first = p.window ? max(0, seq - p.window + 1) : 0;\n  const int nk = seq + L - first;\n  const int q_first = qb * QBT;\n  const int q_last = min(q_first + QBT - 1, L - 1);\n  const int kmax_last = nk - L + q_last;\n  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;\n  int t_begin = kmin_first / NK, t_end = kmax_last / NK;\n  if (nsplit_cta > 1) {\n    const int ntiles = t_end - t_begin + 1;\n    const int per = (ntiles + nsplit_cta - 1) / nsplit_cta;\n    const int tb = t_begin + split * per;\n    t_end = min(t_end, tb + per - 1);\n    t_begin = tb;  // may exceed t_end: empty split\n  }\n  const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;\n  if (threadIdx.x == 0) {\n    for (int s = 0; s < ASTAGES; ++s) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n      mbar_init(bars + 8 * s, 1);\n#else\n      mbar_init(bars + 8 * s, 128);\n#endif\n      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);\n    }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n#endif\n  }\n#if ATTN_PADV\n  for (int vector = threadIdx.x; vector < ASTAGES * 64; vector += blockDim.x) {\n    const int stage = vector / 64, offset = vector % 64;\n    const uint32_t fill = offset < 8 ? 0x38383838u : 0u;\n    *reinterpret_cast<uint4*>(ring + stage * STAGE + TILE_K + 8192 + 16 * offset) =\n        make_uint4(fill, fill, fill, fill);\n  }\n  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n#endif\n  __syncthreads();\n  if (threadIdx.x < 128) {\n    // ---------------- producer warpgroup (one thread issues the bulk copies) ----------------\n    const int ptid = threadIdx.x;\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    if constexpr (NWG >= 3 || PIPE2 || PIPE3) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\\n");\n    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");\n    if (ptid == 0) {\n      if constexpr (ATTN_EARLY_Q) pdl_wait_attn();  // the staged K/V tiles\n      if (ATTN_PF && p.pf != nullptr) {\n        // the attention leaves DRAM mostly idle: warm L2 with this CTA\'s slice of the next GEMM\'s weight\n        const unsigned long long nct = (unsigned long long)gridDim.x * gridDim.y * gridDim.z;\n        const unsigned long long cid = ((unsigned long long)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;\n        const unsigned long long per = (p.pf_bytes / nct + 255ull) & ~255ull;\n        const unsigned long long b0 = cid * per, b1 = min(b0 + per, p.pf_bytes);\n        for (unsigned long long off = b0; off < b1; off += 32768ull)\n          prefetch_l2(p.pf + off, (uint32_t)min(32768ull, b1 - off) & ~15u);\n      }\n      int s = 0;\n      uint32_t ph = 0;\n      // PIPE3 always issues QK(t_begin + 1): a single-tile range gets a dummy second load (tile t_end again)\n      constexpr bool DUMMY = PIPE3 || (PIPE && RRS && ATTN_EARLY_QK) ||  // always issue QK(t_begin + 1)\n                             (PIPE && !RRS && !PIPE2 && (ATTN_LEAN & 8) && (EXPMODE == -15 || EXPMODE == -16));\n      const int t_last = (DUMMY && t_begin == t_end) ? t_end + 1 : t_end;\n      for (int t = t_begin; t <= t_last; ++t) {\n        mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);\n        const uint32_t full = bars + 8 * s;\n        const uint32_t dst = smem_u32(ring + s * STAGE);\n        const int tt = min(t, t_end);\n#if ATTN_PADV == 2\n        const uint4 certificate = *reinterpret_cast<const uint4*>(p.vt + (tb0 + tt) * VT_GLOBAL + 65 * NK + 16);\n        *reinterpret_cast<uint4*>(ring + s * STAGE + TILE_K + 65 * NK + 16) = certificate;\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n#endif\n#if ATTN_PADV == 1\n        mbar_expect_tx(full, TILE_K + 8192 + 16);\n#elif ATTN_PADV == 2\n        mbar_expect_tx(full, TILE_K + 8192);\n#else\n        mbar_expect_tx(full, STAGE);\n#endif\n#if ATTN_KV_PACKED\n        bulk_g2s(dst, p.kt + (tb0 + tt) * KT_GLOBAL, TILE_K + 8192, full);\n#else\n        bulk_g2s(dst, p.kt + (tb0 + tt) * KT_GLOBAL, TILE_K, full);\n#if ATTN_PADV\n        bulk_g2s(dst + TILE_K, p.vt + (tb0 + tt) * VT_GLOBAL, 8192, full);\n#if ATTN_PADV == 1\n        bulk_g2s(dst + TILE_K + 65 * NK + 16, p.vt + (tb0 + tt) * VT_GLOBAL + 65 * NK + 16, 16, full);\n#endif\n#else\n        bulk_g2s(dst + TILE_K, p.vt + (tb0 + tt) * VT_GLOBAL, TILE_V, full);\n#endif\n#endif\n        if (++s == ASTAGES) { s = 0; ph ^= 1; }\n      }\n    }\n#else\n    if constexpr (ATTN_EARLY_Q) pdl_wait_attn();\n    int s = 0;\n    uint32_t ph = 0;\n    for (int t = t_begin; t <= t_end; ++t) {\n      mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);\n      const uint32_t dst = smem_u32(ring + s * STAGE);\n      for (int i = ptid; i < STAGE / 16; i += 128) {\n        const uint8_t* src = i < TILE_K / 16 ? p.kt + (tb0 + t) * KT_GLOBAL + i * 16 : p.vt + (tb0 + t) * VT_GLOBAL + (i * 16 - TILE_K);\n        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");\n      }\n      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * s) : "memory");\n      if (++s == ASTAGES) { s = 0; ph ^= 1; }\n    }\n    asm volatile("cp.async.wait_all;" ::: "memory");\n#endif\n    return;\n  }\n  // ---------------- consumers (warpgroups 1 .. NWG) ----------------\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  // setmaxnreg moves registers inside the CTA\'s launch allocation: 640 threads launch with 96 each, and the producer\'s\n  // 72 x 128 freed registers cover at most +16 for each of the 512 consumer threads\n  if constexpr (NWG == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\\n");\n  else if constexpr (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\\n");\n  else if constexpr (PIPE2 || PIPE3) asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\\n");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");\n#endif\n  const int ctid = threadIdx.x - 128;\n  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;\n  const int g = lane >> 2, t4 = lane & 3;\n  // stage Q: row r = (token q_first + r/8, head 8h + r%8) -> smem SW64\n  for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {\n    const int r = i >> 2, c = i & 3;\n    const int tok = q_first + (r >> 3);\n    uint4 v = make_uint4(0, 0, 0, 0);\n    if (tok < L) {\n      const size_t trow = (size_t)b * L + tok;\n      v = *reinterpret_cast<const uint4*>(p.q + (trow * 16 + 8 * h + (r & 7)) * 64 + c * 16);\n    }\n    *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;\n  }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n#endif\n  named_bar_sync(1, 128 * NWG);\n  // this thread\'s rows: A = (token q_first + 8wg + 2w, head g), B = token + 1\n  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;\n  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;\n  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;\n  AttnState stt;\n#pragma unroll\n  for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;\n  stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;\n#if ATTN_LEAN & 3\n  stt.kA = schrf_k0(-1e30f * p.c - ATTN_POFF); stt.kB = stt.kA; stt.resc = 0;\n#endif\n#ifdef ATTN_PROF\n  stt.pw = stt.pq = stt.ps = stt.pp = stt.pt = 0;\n  const long long c_start = clock64();\n  if (ctid == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 1] = gtimer();\n#endif\n  AttnCtx cx{p, qs, ring, bars, wg, w, lane, g, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end,\n             desc_sw64(smem_u32(qs + wg * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K)), t_begin};\n  // the output gate, loaded before the tile loop so that the epilogue does not wait on global loads (variants with\n  // registers to spare only: the pipelined ones would spill)\n  constexpr bool GPF = ATTN_GATE_PF && !PIPE && !PIPE2 && !PIPE2H && !PIPE3 && !HALF && NWG <= 3;\n  uint32_t gpf[2][8];\n#pragma unroll\n  for (int half = 0; half < 2; ++half) {\n    const int tok = half ? tokB : tokA;\n#pragma unroll\n    for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = 0u;\n    if (GPF && nsplit_cta == 1 && tok < L) {\n      const __nv_bfloat16* gp = p.qkv + ((size_t)b * L + tok) * 2304 + 1280 + (8 * h + g) * 64;\n#pragma unroll\n      for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = *reinterpret_cast<const uint32_t*>(gp + 8 * jj + 2 * t4);\n    }\n  }\n  float s0[64];\n  if (OVL && t_begin <= t_end) {\n    mbar_wait(bars, 0);\n    issue_qk(cx, s0, 0);\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    wg_wait<0>();\n#else\n    emul_qk(cx, s0, 0);\n#endif\n  }\n  if constexpr (PIPE2H) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    float s1[32];\n    attn_pipe2h(cx, stt, s0, s1);\n#else\n    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, false>(cx, stt, s0, t);\n#endif\n  } else if constexpr (HALF) {\n    for (int t = t_begin; t <= t_end; ++t) attn_step_h<EXPMODE>(cx, stt, s0, t);\n  } else if constexpr (PIPE3) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts\n    float s1[64];\n#ifndef ATTN_P3_RR\n#define ATTN_P3_RR NWG\n#endif\n    attn_pipe3<ATTN_P3_RR>(cx, stt, s0, s1);\n#else\n    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, false>(cx, stt, s0, t);\n#endif\n  } else if constexpr (PIPE2) {\n    float s1[64];\n    attn_pipe2<EXPMODE>(cx, stt, s0, s1);\n  } else if constexpr (PIPE && RRS) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts\n#endif\n    if constexpr (ATTN_EARLY_QK) attn_pipe_eq<EXPMODE, NWG>(cx, stt, s0);\n    else attn_pipe<EXPMODE, NWG>(cx, stt, s0);\n  } else if constexpr (PIPE) {\n    if constexpr ((ATTN_LEAN & 8) && (EXPMODE == -15 || EXPMODE == -16)) attn_pipe_eq<EXPMODE, 0>(cx, stt, s0);\n    else attn_pipe<EXPMODE>(cx, stt, s0);\n  }\n  else if constexpr (RRS) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts\n#endif\n    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, OVL, NWG>(cx, stt, s0, t);\n  } else\n    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, OVL>(cx, stt, s0, t);\n#ifdef ATTN_PROF\n  if (ctid == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 2] = gtimer();\n  if ((ctid & 127) == 0 && g_attn_prof) {\n    const size_t cta = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;\n    unsigned long long* pr = g_attn_prof + (cta * 4 + wg) * 8;\n    pr[0] = stt.pw; pr[1] = stt.pq; pr[2] = stt.ps; pr[3] = stt.pp; pr[4] = clock64() - c_start;\n    pr[5] = t_end - t_begin + 1;\n    unsigned int sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); pr[6] = sm;\n    pr[7] = stt.pt;\n  }\n#endif\n  float* o = stt.o;\n  const float mA = stt.mA, mB = stt.mB;\n  // the denominator (column 64) sits in the t4 == 0 lane of each quad\n  const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);\n  const int head = 8 * h + g;\n  // ---- epilogue: partials for a split, else O / l, per-head RMSNorm, * sigmoid(gate) ----\n  if (nsplit_cta > 1) {\n#pragma unroll\n    for (int half = 0; half < 2; ++half) {\n      const int tok = half ? tokB : tokA;\n      if (tok >= L) continue;\n      const size_t trow = (size_t)b * L + tok;\n      const size_t T = p.hyb_s > 1 ? (size_t)min(QBT * p.hyb_nt, L) : (size_t)gridDim.z * L;  // vjexp hybrid: tail rows\n      float* wp = p.ws + ((size_t)split * T * 16 + trow * 16 + head) * 66;\n#pragma unroll\n      for (int jj = 0; jj < 8; ++jj)\n        *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);\n      if (t4 == 0) {\n        wp[64] = half ? mB : mA;\n        wp[65] = half ? lB : lA;\n      }\n    }\n#if ATTN_MERGE\n    if (g_attn_cnt != nullptr) {\n      // the last split to finish this (batch, query block, kv head) merges every split\'s partials and writes the output\n      // (the threadfence-reduction pattern: each split\'s stores, fence, then one counter atomic per CTA)\n      __shared__ int s_last;\n      __threadfence();\n      named_bar_sync(1, 128 * NWG);\n      if (ctid == 0) {\n        const int unit = (b * p.nqb + qb) * 2 + h;\n        const int old = atomicAdd(g_attn_cnt + unit, 1);\n        s_last = old == p.nsplit - 1;\n        if (s_last) g_attn_cnt[unit] = 0;  // every split has arrived: ready for the next call\n      }\n      named_bar_sync(1, 128 * NWG);\n      if (s_last) {\n        __threadfence();\n        const size_t T = (size_t)gridDim.z * L;\n#pragma unroll\n        for (int half = 0; half < 2; ++half) {\n          const int tok = half ? tokB : tokA;\n          if (tok >= L) continue;\n          const size_t trow = (size_t)b * L + tok;\n          float M = -1e30f;\n          for (int s2 = 0; s2 < p.nsplit; ++s2) M = fmaxf(M, p.ws[((size_t)s2 * T * 16 + trow * 16 + head) * 66 + 64]);\n          float om[16], lm = 0.f;\n#pragma unroll\n          for (int i = 0; i < 16; ++i) om[i] = 0.f;\n          for (int s2 = 0; s2 < p.nsplit; ++s2) {\n            const float* wq = p.ws + ((size_t)s2 * T * 16 + trow * 16 + head) * 66;\n            const float ls = wq[65], ms = wq[64];\n            if (ls != 0.f) {  // an empty split contributes nothing\n              const float sc = exp2f((ms - M) * p.c);\n#pragma unroll\n              for (int jj = 0; jj < 8; ++jj) {\n                const float2 v = *reinterpret_cast<const float2*>(wq + 8 * jj + 2 * t4);\n                om[2 * jj] += sc * v.x;\n                om[2 * jj + 1] += sc * v.y;\n              }\n              lm += sc * ls;\n            }\n          }\n          const float inv = p.v_scale / lm;\n          float ss = 0.f;\n#pragma unroll\n          for (int i = 0; i < 16; ++i) { om[i] *= inv; ss += om[i] * om[i]; }\n          ss += __shfl_xor_sync(0xffffffffu, ss, 1);\n          ss += __shfl_xor_sync(0xffffffffu, ss, 2);\n          const float rr = rsqrtf(ss / 64.f + 1e-5f);\n          const __nv_bfloat16* gp = p.qkv + trow * 2304 + 1280 + head * 64;\n          __nv_bfloat16* op = p.out + trow * 1024 + head * 64;\n#pragma unroll\n          for (int jj = 0; jj < 8; ++jj) {\n            const int d = 8 * jj + 2 * t4;\n            const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));\n            const float x0 = om[2 * jj] * rr, x1 = om[2 * jj + 1] * rr;\n            const float y0 = x0 / (1.f + __expf(-gv.x)), y1 = x1 / (1.f + __expf(-gv.y));\n            *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);\n          }\n        }\n      }\n    }\n#endif\n#ifdef ATTN_PROF\n    if (ctid == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 3] = gtimer();\n#endif\n    return;\n  }\n  const float iA = p.v_scale / lA, iB = p.v_scale / lB;\n  float ssA = 0.f, ssB = 0.f;\n#pragma unroll\n  for (int jj = 0; jj < 8; ++jj) {\n    o[4 * jj] *= iA; o[4 * jj + 1] *= iA; o[4 * jj + 2] *= iB; o[4 * jj + 3] *= iB;\n    ssA += o[4 * jj] * o[4 * jj] + o[4 * jj + 1] * o[4 * jj + 1];\n    ssB += o[4 * jj + 2] * o[4 * jj + 2] + o[4 * jj + 3] * o[4 * jj + 3];\n  }\n  ssA += __shfl_xor_sync(0xffffffffu, ssA, 1);\n  ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);\n  ssB += __shfl_xor_sync(0xffffffffu, ssB, 1);\n  ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);\n  const float rA = rsqrtf(ssA / 64.f + 1e-5f), rB = rsqrtf(ssB / 64.f + 1e-5f);\n#pragma unroll\n  for (int half = 0; half < 2; ++half) {\n    const int tok = half ? tokB : tokA;\n    if (tok >= L) continue;\n    const size_t trow = (size_t)b * L + tok;\n    const float rr = half ? rB : rA;\n    const __nv_bfloat16* gp = p.qkv + trow * 2304 + 1280 + head * 64;\n    __nv_bfloat16* op = p.out + trow * 1024 + head * 64;\n#pragma unroll\n    for (int jj = 0; jj < 8; ++jj) {\n      const int d = 8 * jj + 2 * t4;\n      float2 gv;\n      if constexpr (GPF) {\n        const uint32_t gbits = gpf[half][jj];\n        gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gbits));\n      } else {\n        gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));\n      }\n      const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;\n      const float y0 = x0 / (1.f + __expf(-gv.x)), y1 = x1 / (1.f + __expf(-gv.y));\n      *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);\n    }\n  }\n#ifdef ATTN_PROF\n  if (ctid == 0 && g_attn_prof) g_attn_prof[1000000 + cta_id * 4 + 3] = gtimer();\n#endif\n}\n\n// ---------------- stream-K attention ----------------\n// The (pair, key tile) space, pair = (batch, query block, kv head) in that order, is cut into gridDim.x equal ranges of W\n// tiles, one per CTA, so every CTA (and SM) gets the same work: a fixed grid of nqb x 2 x B CTAs leaves the last wave\n// part-empty (T=753 full: 128 CTAs on 132 SMs; T=3012 full: 256 CTAs = 1.94 waves). A CTA runs its range as one segment\n// per pair it touches, each writing a partial (O, m, l) for the pair\'s QBT x 8 rows to ws slot pair + cta (unique: every\n// segment starts at a pair or a CTA boundary, so slots run 0 .. npairs + G - 2); attn_combine_sk_kernel merges them. The ring (stage, phase) continues across segments, and the exp-turn\n// hand-off of the last warpgroup at a segment\'s end opens the next segment (no extra start arrive after segment 0).\n#ifndef ATTN_SK_MAXSEG\n#define ATTN_SK_MAXSEG 4\n#endif\n#ifndef ATTN_SK_MAXPAIRS\n#define ATTN_SK_MAXPAIRS 1536\n#endif\nDEVI void sk_pair(const AttnArgs& p, int QBT, int pp, int& b, int& qb, int& h, int& tb, int& te, int& nk) {\n  h = pp & 1;\n  const int bq = pp >> 1;\n  b = bq / p.nqb;\n  qb = bq - b * p.nqb;\n  const int L = p.L, seq = p.seq_lens[b];\n  const int first = p.window ? max(0, seq - p.window + 1) : 0;\n  nk = seq + L - first;\n  const int q_first = qb * QBT, q_last = min(q_first + QBT - 1, L - 1);\n  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;\n  tb = kmin_first / NK;\n  te = (nk - L + q_last) / NK;\n}\n\ntemplate <int NWG, int EXPMODE, bool PIPE, bool RRS>\n__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_fwd_sk_kernel(AttnArgs p) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  pdl_enter_attn();\n  constexpr int QBT = 8 * NWG, NT = 128 * (NWG + 1);\n  constexpr int PER = (ATTN_SK_MAXPAIRS + NT - 1) / NT;\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  const uint32_t raw = smem_u32(smem_raw);\n  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;\n  uint8_t* base = smem_raw + pad;\n  const uint32_t bars = smem_u32(base);\n  uint8_t* qs = base + 1024;\n  uint8_t* ring = qs + 4096 * NWG;\n  __shared__ int s_pre[ATTN_SK_MAXPAIRS + 1];\n  __shared__ int s_wsum[NT / 32];\n  const int npairs = p.nb * p.nqb * 2;\n  // per-pair tile counts -> inclusive prefix s_pre[pp + 1] (thread i owns pairs [i * PER, i * PER + PER))\n  {\n    int cnt[PER];\n    int sum = 0;\n#pragma unroll\n    for (int k = 0; k < PER; ++k) {\n      const int pp = threadIdx.x * PER + k;\n      int n = 0;\n      if (pp < npairs) {\n        int b, qb, h, tb, te, nk;\n        sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);\n        n = max(0, te - tb + 1);\n      }\n      cnt[k] = n;\n      sum += n;\n    }\n    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n    int incl = sum;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) {\n      const int v = __shfl_up_sync(0xffffffffu, incl, o);\n      if (lane >= o) incl += v;\n    }\n    if (lane == 31) s_wsum[wid] = incl;\n    __syncthreads();\n    int wbase = 0;\n    for (int i = 0; i < wid; ++i) wbase += s_wsum[i];\n    int run = wbase + incl - sum;  // exclusive prefix of this thread\'s first pair\n#pragma unroll\n    for (int k = 0; k < PER; ++k) {\n      const int pp = threadIdx.x * PER + k;\n      run += cnt[k];\n      if (pp < npairs) s_pre[pp + 1] = run;\n    }\n    if (threadIdx.x == 0) s_pre[0] = 0;\n  }\n  if (threadIdx.x == 0) {\n    for (int s = 0; s < ASTAGES; ++s) {\n      mbar_init(bars + 8 * s, 1);\n      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  const int total = s_pre[npairs];\n  const int W = (total + (int)gridDim.x - 1) / (int)gridDim.x;\n  const int r0 = min((int)blockIdx.x * W, total), r1 = min(r0 + W, total);\n  // first pair of the range: the last pp with s_pre[pp] <= r0 (binary search)\n  int lo = 0, hi = npairs - 1;\n  while (lo < hi) {\n    const int mid = (lo + hi + 1) >> 1;\n    if (s_pre[mid] <= r0) lo = mid; else hi = mid - 1;\n  }\n  const int pp0 = lo;\n  if (threadIdx.x == 0) {  // for attn_combine_sk_kernel: W, the prefix, each CTA\'s first pair\n    p.skbuf[2 + npairs + blockIdx.x] = pp0;\n    if (blockIdx.x == 0) p.skbuf[0] = W;\n  }\n  if (blockIdx.x == 0)\n    for (int i = threadIdx.x; i <= npairs; i += NT) p.skbuf[1 + i] = s_pre[i];\n  if (threadIdx.x < 128) {\n    // ---------------- producer warpgroup ----------------\n    if constexpr (NWG >= 3) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\\n");\n    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");\n    if (threadIdx.x == 0) {\n      int s = 0;\n      uint32_t ph = 0;\n      for (int pp = pp0; r0 < r1 && pp < npairs && s_pre[pp] < r1; ++pp) {\n        int b, qb, h, tb, te, nk;\n        sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);\n        const int l0 = max(r0, s_pre[pp]) - s_pre[pp], l1 = min(r1, s_pre[pp + 1]) - s_pre[pp];\n        const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;\n        for (int t = tb + l0; t < tb + l1; ++t) {\n          mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);\n          const uint32_t full = bars + 8 * s;\n          mbar_expect_tx(full, STAGE);\n          const uint32_t dst = smem_u32(ring + s * STAGE);\n          bulk_g2s(dst, p.kt + (tb0 + t) * KT_GLOBAL, TILE_K, full);\n          bulk_g2s(dst + TILE_K, p.vt + (tb0 + t) * VT_GLOBAL, TILE_V, full);\n          if (++s == ASTAGES) { s = 0; ph ^= 1; }\n        }\n      }\n    }\n    return;\n  }\n  // ---------------- consumers ----------------\n  if constexpr (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\\n");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");\n  const int ctid = threadIdx.x - 128;\n  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;\n  const int g = lane >> 2, t4 = lane & 3;\n  // the consumers\' loop state (pair, ring position) lives in shared memory, not in registers across the tile loop:\n  // ctid 0 writes the next segment\'s values after the post-staging barrier; everyone reads them after the top barrier\n  __shared__ int s_loop[2];\n  if (ctid == 0) { s_loop[0] = pp0; s_loop[1] = 0; }\n  for (int seg = 0;; ++seg) {\n    named_bar_sync(1, 128 * NWG);  // (also: every consumer warpgroup is done with the previous segment\'s Q)\n    const int pp = reinterpret_cast<volatile int*>(s_loop)[0], ring0 = reinterpret_cast<volatile int*>(s_loop)[1];\n    if (!(r0 < r1 && pp < p.nb * p.nqb * 2 && s_pre[pp] < r1)) break;\n    int b, qb, h, tb, te, nk;\n    sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);\n    const int l0 = max(r0, s_pre[pp]) - s_pre[pp], l1 = min(r1, s_pre[pp + 1]) - s_pre[pp];\n    const int stb = tb + l0, ste = tb + l1 - 1;\n    const int L = p.L;\n    const int q_first = qb * QBT, q_last = min(q_first + QBT - 1, L - 1);\n    for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {\n      const int r = i >> 2, c = i & 3;\n      const int tok = q_first + (r >> 3);\n      uint4 v = make_uint4(0, 0, 0, 0);\n      if (tok < L) {\n        const size_t trow = (size_t)b * L + tok;\n        v = *reinterpret_cast<const uint4*>(p.q + (trow * 16 + 8 * h + (r & 7)) * 64 + c * 16);\n      }\n      *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;\n    }\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    named_bar_sync(1, 128 * NWG);\n    if (ctid == 0) { s_loop[0] = pp + 1; s_loop[1] = ring0 + ste - stb + 1; }  // read after the next top barrier\n    const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;\n    const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;\n    const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;\n    AttnState stt;\n#pragma unroll\n    for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;\n    stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;\n#if ATTN_LEAN & 3\n    stt.kA = schrf_k0(-1e30f * p.c - ATTN_POFF); stt.kB = stt.kA; stt.resc = 0;\n#endif\n#ifdef ATTN_PROF\n    stt.pw = stt.pq = stt.ps = stt.pp = stt.pt = 0;\n#endif\n    AttnCtx cx{p, qs, ring, bars, wg, w, lane, g, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, stb, ste,\n               desc_sw64(smem_u32(qs + wg * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K)),\n               stb - ring0};\n    float s0[64];\n    if constexpr (PIPE && RRS) {\n      if (seg == 0 && wg == NWG - 1) named_bar_arrive(4, 256);  // warpgroup 0 starts (later segments: the last hand-off)\n      attn_pipe<EXPMODE, NWG>(cx, stt, s0);\n    } else {\n      for (int t = stb; t <= ste; ++t) attn_step<EXPMODE, false>(cx, stt, s0, t);\n    }\n    // partial (O unnormalized, m, l) of this segment: slot blockIdx.x * MAXSEG + seg, row (token in block) * 8 + g\n    float* o = stt.o;\n    const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);\n    float* wslot = p.ws + ((size_t)pp + blockIdx.x) * (QBT * 8 * 66);\n#pragma unroll\n    for (int half = 0; half < 2; ++half) {\n      const int tok = half ? tokB : tokA;\n      if (tok >= L) continue;\n      float* wp = wslot + ((tok - q_first) * 8 + g) * 66;\n#pragma unroll\n      for (int jj = 0; jj < 8; ++jj)\n        *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);\n      if (t4 == 0) {\n        wp[64] = half ? stt.mB : stt.mA;\n        wp[65] = half ? lB : lA;\n      }\n    }\n  }\n#else\n  __trap();  // sm_90 only\n#endif\n}\n\n// stream-K merge: one warp per R (token, head) rows (adjacent heads of one kv head), the pair\'s partials from the CTAs\n// whose ranges cover it, then O / l, the per-head RMSNorm and * sigmoid(gate)\ntemplate <int R, int QBT>\n__global__ void __launch_bounds__(256) attn_combine_sk_kernel(const float* __restrict__ ws, const int* __restrict__ skbuf,\n                                                              int T, int L, int nqb, const __nv_bfloat16* __restrict__ qkv,\n                                                              __nv_bfloat16* __restrict__ out, float c, float v_scale) {\n  pdl_enter_attn();\n  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;\n  if (wid >= T * (16 / R)) return;\n  const int r0 = R * wid;\n  const int tok = r0 >> 4, head = r0 & 15;\n  const int b = tok / L, tq = tok - b * L, qb = tq / QBT;\n  const int npairs = (T / L) * nqb * 2;\n  const int pp = (b * nqb + qb) * 2 + (head >> 3);\n  const int W = skbuf[0];\n  const int* pre = skbuf + 1;\n  const int i0 = pre[pp] / W, i1 = (pre[pp + 1] - 1) / W;\n  const int rowp = (tq - qb * QBT) * 8 + (head & 7);\n  float M[R], o0[R], o1[R], l[R];\n#pragma unroll\n  for (int r = 0; r < R; ++r) { M[r] = -1e30f; o0[r] = 0.f; o1[r] = 0.f; l[r] = 0.f; }\n  for (int i = i0; i <= i1; ++i) {\n    const float* wp = ws + (((size_t)pp + i) * (QBT * 8) + rowp) * 66;\n#pragma unroll\n    for (int r = 0; r < R; ++r) M[r] = fmaxf(M[r], wp[66 * r + 64]);\n  }\n  for (int i = i0; i <= i1; ++i) {\n    const float* wp = ws + (((size_t)pp + i) * (QBT * 8) + rowp) * 66;\n    float ls[R], ms[R];\n    float2 v[R];\n#pragma unroll\n    for (int r = 0; r < R; ++r) {\n      ls[r] = wp[66 * r + 65];\n      ms[r] = wp[66 * r + 64];\n      v[r] = *reinterpret_cast<const float2*>(wp + 66 * r + 2 * lane);\n    }\n#pragma unroll\n    for (int r = 0; r < R; ++r) {\n      if (ls[r] != 0.f) {\n        const float sc = exp2f((ms[r] - M[r]) * c);\n        o0[r] += sc * v[r].x; o1[r] += sc * v[r].y; l[r] += sc * ls[r];\n      }\n    }\n  }\n  float ss[R];\n#pragma unroll\n  for (int r = 0; r < R; ++r) {\n    const float inv = v_scale / l[r];\n    o0[r] *= inv; o1[r] *= inv;\n    ss[r] = o0[r] * o0[r] + o1[r] * o1[r];\n  }\n#pragma unroll\n  for (int off = 16; off > 0; off >>= 1) {\n#pragma unroll\n    for (int r = 0; r < R; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], off);\n  }\n  const __nv_bfloat16* gp = qkv + (size_t)tok * 2304 + 1280 + head * 64 + 2 * lane;\n  __nv_bfloat16* op = out + (size_t)tok * 1024 + head * 64 + 2 * lane;\n#pragma unroll\n  for (int r = 0; r < R; ++r) {\n    const float rr = rsqrtf(ss[r] / 64.f + 1e-5f);\n    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 64 * r));\n    *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) =\n        __floats2bfloat162_rn(o0[r] * rr / (1.f + __expf(-gv.x)), o1[r] * rr / (1.f + __expf(-gv.y)));\n  }\n}\n\n// merge key splits and apply the output norm * sigmoid(gate): one warp per (token, head)\n__global__ void __launch_bounds__(256) attn_combine_kernel(const float* __restrict__ ws, int nsplit, int T,\n                                                           const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,\n                                                           float c, float v_scale) {\n  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;\n  if (wid >= T * 16) return;\n  const int tok = wid >> 4, head = wid & 15;\n  float M = -1e30f;\n  for (int s = 0; s < nsplit; ++s) M = fmaxf(M, ws[((size_t)s * T * 16 + wid) * 66 + 64]);\n  float o0 = 0.f, o1 = 0.f, l = 0.f;\n  for (int s = 0; s < nsplit; ++s) {\n    const float* wp = ws + ((size_t)s * T * 16 + wid) * 66;\n    const float ls = wp[65];\n    if (ls == 0.f) continue;  // empty split\n    const float sc = exp2f((wp[64] - M) * c);\n    const float2 v = *reinterpret_cast<const float2*>(wp + 2 * lane);\n    o0 += sc * v.x; o1 += sc * v.y; l += sc * ls;\n  }\n  const float inv = v_scale / l;\n  o0 *= inv; o1 *= inv;\n  float ss = o0 * o0 + o1 * o1;\n#pragma unroll\n  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);\n  const float r = rsqrtf(ss / 64.f + 1e-5f);\n  const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)tok * 2304 + 1280 + head * 64 + 2 * lane));\n  const float y0 = o0 * r / (1.f + __expf(-gv.x)), y1 = o1 * r / (1.f + __expf(-gv.y));\n  *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * 1024 + head * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);\n}\n\n// Same merge, R (token, head) rows per warp (adjacent heads of one token): all R rows\' loads are in flight together.\ntemplate <int R>\n__global__ void __launch_bounds__(256) attn_combine2_kernel(const float* __restrict__ ws, int nsplit, int T,\n                                                            const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,\n                                                            float c, float v_scale) {\n  pdl_enter_attn();\n  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;\n  if (wid >= T * (16 / R)) return;\n  const int r0 = R * wid;  // rows r0 .. r0 + R - 1: token r0 >> 4, heads (r0 & 15) ..\n  const int tok = r0 >> 4, head = r0 & 15;\n  float M[R], o0[R], o1[R], l[R];\n#pragma unroll\n  for (int r = 0; r < R; ++r) { M[r] = -1e30f; o0[r] = 0.f; o1[r] = 0.f; l[r] = 0.f; }\n  for (int s = 0; s < nsplit; ++s) {\n    const float* wp = ws + ((size_t)s * T * 16 + r0) * 66;\n#pragma unroll\n    for (int r = 0; r < R; ++r) M[r] = fmaxf(M[r], wp[66 * r + 64]);\n  }\n  for (int s = 0; s < nsplit; ++s) {\n    const float* wp = ws + ((size_t)s * T * 16 + r0) * 66;\n    float ls[R], ms[R];\n    float2 v[R];\n#pragma unroll\n    for (int r = 0; r < R; ++r) {\n      ls[r] = wp[66 * r + 65];\n      ms[r] = wp[66 * r + 64];\n      v[r] = *reinterpret_cast<const float2*>(wp + 66 * r + 2 * lane);\n    }\n#pragma unroll\n    for (int r = 0; r < R; ++r) {\n      if (ls[r] != 0.f) {  // an empty split contributes nothing\n        const float sc = exp2f((ms[r] - M[r]) * c);\n        o0[r] += sc * v[r].x; o1[r] += sc * v[r].y; l[r] += sc * ls[r];\n      }\n    }\n  }\n  float ss[R];\n#pragma unroll\n  for (int r = 0; r < R; ++r) {\n    const float inv = v_scale / l[r];\n    o0[r] *= inv; o1[r] *= inv;\n    ss[r] = o0[r] * o0[r] + o1[r] * o1[r];\n  }\n#pragma unroll\n  for (int off = 16; off > 0; off >>= 1) {\n#pragma unroll\n    for (int r = 0; r < R; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], off);\n  }\n  const __nv_bfloat16* gp = qkv + (size_t)tok * 2304 + 1280 + head * 64 + 2 * lane;\n  __nv_bfloat16* op = out + (size_t)tok * 1024 + head * 64 + 2 * lane;\n#pragma unroll\n  for (int r = 0; r < R; ++r) {\n    const float rr = rsqrtf(ss[r] / 64.f + 1e-5f);\n    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 64 * r));\n    *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) =\n        __floats2bfloat162_rn(o0[r] * rr / (1.f + __expf(-gv.x)), o1[r] * rr / (1.f + __expf(-gv.y)));\n  }\n}\n\n}  // namespace okc_attn\n\n\n#if ATTN_SAFE_MAP >= 4\nnamespace okc_attn {\n__global__ void __launch_bounds__(256) attn_bound_kernel(const uint8_t* __restrict__ kt,\n                                                         uint8_t* __restrict__ vt,\n                                                         const int* __restrict__ seq_lens,\n                                                         int L, int window, int ntk, int part) {\n  const int tile = blockIdx.x, head = blockIdx.y, batch = blockIdx.z;\n  const int sequence = seq_lens[batch];\n  const int first = window ? max(0, sequence - window + 1) : 0;\n  const int keys = sequence + L - first;\n  if (tile * NK >= keys) return;\n  if (part && ((part == 1) != (tile < (sequence - first) / NK))) return;\n  const size_t index = ((size_t)batch * 2 + head) * ntk + tile;\n  const uint8_t* key_tile = kt + index * KT_GLOBAL;\n  const int chunk = threadIdx.x & 3;\n  float maximum = 0.f;\n  for (int row = threadIdx.x >> 2; row < NK; row += 64) {\n    const uint8_t* values = key_tile + row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);\n    float sum = 0.f;\n#pragma unroll\n    for (int dimension = 0; dimension < 16; ++dimension) {\n      const float value = e4m3_to_float(values[dimension]);\n      sum = __fadd_ru(sum, value * value);\n    }\n    sum = __fadd_ru(sum, __shfl_xor_sync(0xffffffffu, sum, 1));\n    sum = __fadd_ru(sum, __shfl_xor_sync(0xffffffffu, sum, 2));\n    maximum = fmaxf(maximum, sum);\n  }\n#pragma unroll\n  for (int shift = 16; shift > 0; shift >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, shift));\n  __shared__ float warp_maxima[8];\n  if ((threadIdx.x & 31) == 0) warp_maxima[threadIdx.x >> 5] = maximum;\n  __syncthreads();\n  if (threadIdx.x < 32) {\n    maximum = threadIdx.x < 8 ? warp_maxima[threadIdx.x] : 0.f;\n#pragma unroll\n    for (int shift = 16; shift > 0; shift >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, shift));\n    if (threadIdx.x == 0) *reinterpret_cast<float*>(vt + index * VT_GLOBAL + 65 * NK + 16) = __fsqrt_ru(maximum);\n  }\n}\n}\n#endif\n\n// ---- launch glue: vjeux GLUE (okc_launch, qk_prep_launch, k_qk_prep, k_attn_prep, ATTN_CR) verbatim, then\n// okc-kernels/B\'s reduced k_attn_fwd / k_attn_init ----\n#include <cuda_runtime.h>\nusing namespace okc_moe;\n\n// vjeux lines 467-481\n// launch with the programmatic-stream-serialization attribute (OKC_PDL), else a plain launch\ntemplate <typename... KArgs, typename... Args>\nstatic inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {\n#if OKC_PDL\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  at[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = at; cfg.numAttrs = 1;\n  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);\n#else\n  k<<<g, b, smem, st>>>(((KArgs)args)...);\n#endif\n}\n// vjeux lines 535-553\ntemplate <bool R, bool S, typename PT, typename LT>\nstatic void qk_prep_launch(const void* qkv, const void* pos, const void* loc, const float* invf, void* q8, void* kc, void* vc,\n                           const float* ksc, const float* vsc, int T, cudaStream_t st) {\n  okc_launch(qk_prep_kernel<R, S, PT, LT>, dim3(T), dim3(128), 0, st, (const __nv_bfloat16*)qkv, (const PT*)pos, (const LT*)loc, invf,\n             (uint8_t*)q8, (uint8_t*)kc, (uint8_t*)vc, ksc, vsc);\n}\nvoid k_qk_prep(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf, void* q8, void* kc,\n               void* vc, const float* ksc, const float* vsc, int T, bool rope, bool scaled, cudaStream_t st) {\n#define QKP(R, S) \\\n  if (pos64 && loc64) qk_prep_launch<R, S, long long, long long>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st); \\\n  else if (pos64) qk_prep_launch<R, S, long long, int>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st); \\\n  else if (loc64) qk_prep_launch<R, S, int, long long>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st); \\\n  else qk_prep_launch<R, S, int, int>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);\n  if (rope && !scaled) { QKP(true, false) }\n  else if (rope) { QKP(true, true) }\n  else if (!scaled) { QKP(false, false) }\n  else { QKP(false, true) }\n#undef QKP\n}\n// vjeux lines 609-628\n// ---- attention ----\n#ifndef ATTN_HALF_MAX\n#define ATTN_HALF_MAX 640  // per-head prep grids below this use half-tile blocks\n#endif\nvoid k_attn_prep(const void* kc, const void* vc, const int* page_table, int max_pages, int page, const int* seq_lens, int B, int L,\n                 int window, int ntk, void* kt, void* vt, cudaStream_t st, int part) {\n  if (ntk * B >= 264) {  // long contexts: both heads per block (full cache rows, one page-table read per key)\n    dim3 grid((unsigned)ntk, 1, (unsigned)B);\n    okc_launch(okc_attn::attn_prep2_kernel, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,\n               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);\n  } else if (2 * ntk * B >= ATTN_HALF_MAX) {  // one head per block\n    dim3 grid((unsigned)ntk, 2, (unsigned)B);\n    okc_launch(okc_attn::attn_prep_kernel<1>, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,\n               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);\n  } else {  // few tiles (short sliding windows): one head and half a tile per block\n    dim3 grid((unsigned)(2 * ntk), 2, (unsigned)B);\n    okc_launch(okc_attn::attn_prep_kernel<2>, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,\n               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);\n  }\n}\n// vjeux lines 629-631\n#ifndef ATTN_CR\n#define ATTN_CR 2  // (token, head) rows per warp in the split merge (Oct 26 search: 2 +0.03..0.06% over 4)\n#endif\n\n// ---- okc-kernels/B: attention forward launch, adapted from vjeux GLUE k_attn_fwd / k_attn_init: only the shipped\n// variants (ATTN_FIXED: 8 = <3, 0, false> on sliding windows, 43 = <3, 0, false, true, false, true> on full\n// attention), key splits merged by attn_combine2_kernel<ATTN_CR>; no stream-K, no o-proj prefetch, no in-kernel merge.\nvoid k_attn_fwd(const void* q, const void* kt, const void* vt, const int* seq_lens, const void* qkv, void* out, int B, int L,\n                int window, int ntk, float c, float v_scale, int smem, int nsplit, float* ws, int variant, cudaStream_t st) {\n  okc_attn::AttnArgs a;\n  a.q = (const uint8_t*)q; a.kt = (const uint8_t*)kt; a.vt = (const uint8_t*)vt; a.seq_lens = seq_lens;\n  a.qkv = (const __nv_bfloat16*)qkv; a.out = (__nv_bfloat16*)out;\n  const int nwg = (variant == 271 || variant == 272 || variant == 282 || variant == 273) ? 2 : 3;  // okc-kernels/J: NWG 2 variants\n  a.L = L; a.window = window; a.ntk = ntk; a.nqb = (L + 8 * nwg - 1) / (8 * nwg); a.c = c; a.v_scale = v_scale;\n  a.zero = 0;\n  a.pf = nullptr; a.pf_bytes = 0ull;\n  a.sk = 0; a.nb = B; a.skbuf = nullptr;\n  a.hyb_nt = 0; a.hyb_s = 0;\n  if (nsplit >= 10000) {  // okc-kernels/B vjexp hybrid split, nsplit = 10000 S + NT (B == 1, variant 43; binding-checked)\n    const int S = nsplit / 10000, NT = nsplit % 10000, Tt = min(24 * NT, L);\n    a.hyb_s = S; a.hyb_nt = NT; a.nsplit = 1; a.ws = ws;\n    const dim3 hg((unsigned)(2 * (a.nqb - NT) + 2 * NT * S), 1u, 1u);  // okc-kernels/J: variant 43 or 151\n    if (variant == 151) okc_launch(okc_attn::attn_fwd_kernel<3, -3, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 161) okc_launch(okc_attn::attn_fwd_kernel<3, -4, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 171) okc_launch(okc_attn::attn_fwd_kernel<3, -5, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 181) okc_launch(okc_attn::attn_fwd_kernel<3, -6, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 191) okc_launch(okc_attn::attn_fwd_kernel<3, -7, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 172) okc_launch(okc_attn::attn_fwd_kernel<3, -8, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 182) okc_launch(okc_attn::attn_fwd_kernel<3, -9, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 175) okc_launch(okc_attn::attn_fwd_kernel<3, -11, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 185) okc_launch(okc_attn::attn_fwd_kernel<3, -12, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 176) okc_launch(okc_attn::attn_fwd_kernel<3, -13, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 186) okc_launch(okc_attn::attn_fwd_kernel<3, -14, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 177) okc_launch(okc_attn::attn_fwd_kernel<3, -15, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else if (variant == 187) okc_launch(okc_attn::attn_fwd_kernel<3, -16, false, true, false, false>, hg, dim3(512), (size_t)smem, st, a);\n    else okc_launch(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, hg, dim3(512), (size_t)smem, st, a);\n    okc_launch(okc_attn::attn_combine2_kernel<ATTN_CR>, dim3((Tt * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, (const float*)ws, S, Tt,\n               (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, c, v_scale);\n    return;\n  }\n  a.nsplit = nsplit; a.ws = nsplit > 1 ? ws : nullptr;\n  dim3 grid((unsigned)a.nqb, (unsigned)(2 * nsplit), (unsigned)B);\n  if (variant == 43) okc_launch(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 41) okc_launch(okc_attn::attn_fwd_kernel<3, 0, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 108) okc_launch(okc_attn::attn_fwd_kernel<3, -2, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 141) okc_launch(okc_attn::attn_fwd_kernel<3, -2, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 143) okc_launch(okc_attn::attn_fwd_kernel<3, -2, false, true, false, true>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 109) okc_launch(okc_attn::attn_fwd_kernel<3, -3, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 151) okc_launch(okc_attn::attn_fwd_kernel<3, -3, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 153) okc_launch(okc_attn::attn_fwd_kernel<3, -3, false, true, false, true>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 161) okc_launch(okc_attn::attn_fwd_kernel<3, -4, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 171) okc_launch(okc_attn::attn_fwd_kernel<3, -5, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 181) okc_launch(okc_attn::attn_fwd_kernel<3, -6, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 191) okc_launch(okc_attn::attn_fwd_kernel<3, -7, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 172) okc_launch(okc_attn::attn_fwd_kernel<3, -8, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 182) okc_launch(okc_attn::attn_fwd_kernel<3, -9, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 271) okc_launch(okc_attn::attn_fwd_kernel<2, -5, false, true, false, false>, grid, dim3(384), (size_t)smem, st, a);\n  else if (variant == 272) okc_launch(okc_attn::attn_fwd_kernel<2, -5, false, false, true>, grid, dim3(384), (size_t)smem, st, a);\n  else if (variant == 282) okc_launch(okc_attn::attn_fwd_kernel<2, -6, false, false, true>, grid, dim3(384), (size_t)smem, st, a);\n  else if (variant == 274) okc_launch(okc_attn::attn_fwd_kernel<3, -5, false, false, true>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 175) okc_launch(okc_attn::attn_fwd_kernel<3, -11, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 185) okc_launch(okc_attn::attn_fwd_kernel<3, -12, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 176) okc_launch(okc_attn::attn_fwd_kernel<3, -13, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 186) okc_launch(okc_attn::attn_fwd_kernel<3, -14, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 113) okc_launch(okc_attn::attn_fwd_kernel<3, -13, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 273) okc_launch(okc_attn::attn_fwd_kernel<2, -13, false, false, true>, grid, dim3(384), (size_t)smem, st, a);\n  else if (variant == 177) okc_launch(okc_attn::attn_fwd_kernel<3, -15, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 187) okc_launch(okc_attn::attn_fwd_kernel<3, -16, false, true, false, false>, grid, dim3(512), (size_t)smem, st, a);\n  else if (variant == 373) okc_launch(okc_attn::attn_fwd_kernel<3, -13, false, false, true>, grid, dim3(512), (size_t)smem, st, a);\n  else okc_launch(okc_attn::attn_fwd_kernel<3, 0, false>, grid, dim3(512), (size_t)smem, st, a);\n  if (nsplit > 1) {\n    const int T = B * L;\n    okc_launch(okc_attn::attn_combine2_kernel<ATTN_CR>, dim3((T * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, (const float*)ws, nsplit, T,\n               (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, c, v_scale);\n  }\n}\nvoid k_attn_init(int smem) {\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -2, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -2, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -3, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -3, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -3, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -4, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -5, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -6, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -7, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -8, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -9, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, -5, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, -5, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, -6, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -5, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -11, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -12, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -13, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -14, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -13, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, -13, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -15, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -16, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, -13, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n}\n\nint64_t kv_packed_mode() { return ATTN_KV_PACKED; }\n'
_VJP_CPP = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_runtime_api.h>\n// okc-kernels/B vjport bindings (adapted from vjeux CPP: qk_prep / attn_prep / attn_fwd / attn_init), with argument\n// checks and a launch-error check after every launch.\nvoid k_qk_prep(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf, void* q8, void* kc,\n               void* vc, const float* ksc, const float* vsc, int T, bool rope, bool scaled, cudaStream_t st);\nvoid k_attn_prep(const void* kc, const void* vc, const int* page_table, int max_pages, int page, const int* seq_lens, int B, int L,\n                 int window, int ntk, void* kt, void* vt, cudaStream_t st, int part);\nvoid k_attn_fwd(const void* q, const void* kt, const void* vt, const int* seq_lens, const void* qkv, void* out, int B, int L,\n                int window, int ntk, float c, float v_scale, int smem, int nsplit, float* ws, int variant, cudaStream_t st);\nvoid k_attn_init(int smem);\n\nint64_t kv_packed_mode();\nstatic bool stage_layout(torch::Tensor kt, torch::Tensor vt, int64_t batch, int64_t tiles) {\n  if (kt.scalar_type() != at::kByte || vt.scalar_type() != at::kByte || !kt.is_cuda() ||\n      !vt.is_cuda() || kt.device() != vt.device() || !kt.is_contiguous()) return false;\n  if (!kv_packed_mode())\n    return vt.is_contiguous() && kt.numel() == batch * 2 * tiles * 8192 && vt.numel() == batch * 2 * tiles * 9216;\n  if (kt.dim() != 4 || vt.dim() != 4 || kt.size(0) != batch || kt.size(1) != 2 ||\n      kt.size(2) != tiles || kt.size(3) != 17408 || vt.size(0) != batch || vt.size(1) != 2 ||\n      vt.size(2) != tiles || vt.size(3) != 9216) return false;\n  return vt.stride(0) == 2 * tiles * 17408 && vt.stride(1) == tiles * 17408 &&\n         vt.stride(2) == 17408 && vt.stride(3) == 1 &&\n         vt.data_ptr<uint8_t>() == kt.data_ptr<uint8_t>() + 8192;\n}\n\nstatic cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }\n\nvoid qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor invf, torch::Tensor q8, torch::Tensor kc,\n             torch::Tensor vc, torch::Tensor ksc, torch::Tensor vsc, bool rope, bool scaled) {\n  const int64_t T = qkv.size(0);\n  TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == 2304 && qkv.is_contiguous(),\n              "vjp qk_prep: qkv must be contiguous bf16 [T, 2304]");\n  TORCH_CHECK(q8.scalar_type() == at::kByte && q8.is_contiguous() && q8.numel() == T * 1024, "vjp qk_prep: q8 must be uint8 [T, 1024]");\n  TORCH_CHECK(pos.is_contiguous() && loc.is_contiguous() && pos.numel() == T && loc.numel() == T &&\n              (pos.scalar_type() == at::kLong || pos.scalar_type() == at::kInt) &&\n              (loc.scalar_type() == at::kLong || loc.scalar_type() == at::kInt), "vjp qk_prep: positions / cache_loc");\n  TORCH_CHECK(invf.scalar_type() == at::kFloat && invf.numel() == 32, "vjp qk_prep: inv_freq");\n  TORCH_CHECK(kc.scalar_type() == at::kByte && vc.scalar_type() == at::kByte && kc.is_contiguous() && vc.is_contiguous() &&\n              kc.numel() == vc.numel() && kc.numel() % 128 == 0, "vjp qk_prep: caches");\n  TORCH_CHECK(ksc.scalar_type() == at::kFloat && vsc.scalar_type() == at::kFloat, "vjp qk_prep: scales");\n  if (T == 0) return;\n  k_qk_prep(qkv.data_ptr(), pos.data_ptr(), pos.element_size() == 8, loc.data_ptr(), loc.element_size() == 8, invf.data_ptr<float>(),\n            q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), ksc.data_ptr<float>(), vsc.data_ptr<float>(), (int)T, rope, scaled, cur());\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid attn_prep(torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, int64_t page, int64_t L,\n               int64_t window, int64_t ntk, torch::Tensor kt, torch::Tensor vt, int64_t part) {\n  const int64_t B = seq_lens.size(0);\n  TORCH_CHECK(kc.scalar_type() == at::kByte && vc.scalar_type() == at::kByte && kc.is_contiguous() && vc.is_contiguous(),\n              "vjp attn_prep: caches");\n  TORCH_CHECK(page_table.scalar_type() == at::kInt && page_table.dim() == 2 && page_table.size(0) == B && page_table.is_contiguous(),\n              "vjp attn_prep: page_table must be contiguous int32 [B, pages]");\n  TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.dim() == 1 && seq_lens.is_contiguous(), "vjp attn_prep: seq_lens");\n  TORCH_CHECK(stage_layout(kt, vt, B, ntk), "vjp attn_prep: staging buffers");\n  k_attn_prep(kc.data_ptr(), vc.data_ptr(), page_table.data_ptr<int>(), (int)page_table.size(1), (int)page, seq_lens.data_ptr<int>(),\n              (int)B, (int)L, (int)window, (int)ntk, kt.data_ptr(), vt.data_ptr(), cur(), (int)part);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid attn_fwd(torch::Tensor q, torch::Tensor kt, torch::Tensor vt, torch::Tensor seq_lens, torch::Tensor qkv, torch::Tensor out,\n              int64_t L, int64_t window, int64_t ntk, double c, double v_scale, int64_t smem, int64_t nsplit, torch::Tensor ws,\n              int64_t variant) {\n  const int64_t B = seq_lens.size(0), T = B * L;\n  TORCH_CHECK(variant == 8 || variant == 43 || variant == 41 || variant == 108 || variant == 141 || variant == 143 || variant == 109 || variant == 151 || variant == 153 || variant == 161 || variant == 171 || variant == 181 || variant == 191 || variant == 172 || variant == 182 || variant == 271 || variant == 272 || variant == 282 || variant == 274 || variant == 175 || variant == 185 || variant == 176 || variant == 186 || variant == 113 || variant == 273 || variant == 373 || variant == 177 || variant == 187, "vjp attn_fwd: variant");\n  TORCH_CHECK((nsplit >= 1 && nsplit <= 16) || nsplit >= 10000, "vjp attn_fwd: nsplit in 1..16 (or vjexp hybrid 10000 S + NT)");\n  TORCH_CHECK(q.scalar_type() == at::kByte && q.is_contiguous() && q.numel() == T * 1024, "vjp attn_fwd: q must be uint8 [T, 1024]");\n  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.is_contiguous() && qkv.numel() == T * 2304, "vjp attn_fwd: qkv");\n  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == T * 1024, "vjp attn_fwd: out");\n  TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.is_contiguous(), "vjp attn_fwd: seq_lens");\n  TORCH_CHECK(stage_layout(kt, vt, B, ntk), "vjp attn_fwd: staging buffers");\n  if (nsplit >= 10000) {  // okc-kernels/B vjexp hybrid split: 10000 S + NT\n    const int64_t S = nsplit / 10000, NT = nsplit % 10000, Tt = std::min<int64_t>(24 * NT, L);\n    TORCH_CHECK((variant == 43 || variant == 151 || variant == 161 || variant == 171 || variant == 181 || variant == 191 || variant == 172 || variant == 182 || variant == 175 || variant == 185 || variant == 176 || variant == 186 || variant == 177 || variant == 187) && B == 1 && S >= 2 && S <= 16 && NT >= 1 && NT <= (L + 23) / 24, "vjp attn_fwd: hybrid split");\n    TORCH_CHECK(ws.scalar_type() == at::kFloat && ws.is_contiguous() && ws.numel() >= S * Tt * 16 * 66, "vjp attn_fwd: hybrid ws");\n  } else if (nsplit > 1)\n    TORCH_CHECK(ws.scalar_type() == at::kFloat && ws.is_contiguous() && ws.numel() >= nsplit * T * 16 * 66, "vjp attn_fwd: ws");\n  k_attn_fwd(q.data_ptr(), kt.data_ptr(), vt.data_ptr(), seq_lens.data_ptr<int>(), qkv.data_ptr(), out.data_ptr(), (int)B, (int)L,\n             (int)window, (int)ntk, (float)c, (float)v_scale, (int)smem, (int)nsplit, nsplit > 1 ? ws.data_ptr<float>() : nullptr,\n             (int)variant, cur());\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid attn_init(int64_t smem) {\n  k_attn_init((int)smem);\n  C10_CUDA_CHECK(cudaGetLastError());\n}\n\n'
_VJP = {}
# vjeux ATTN_SMEM (ATTN_ASTAGES 4): 1 KB barriers + 1 KB align pad + Q 3 x 4 KB + 4 stages x (8 KB K + 9 KB V^T)
_VJP_ATTN_SMEM = 1024 + 1024 + 4096 * 3 + 4 * (8192 + 72 * 128)
# vjeux ATTN_FIXED: per shape class, the attention variant (8: per-tile loop; 43: pipelined, exp turns)
_VJP_VARIANT = {'slide': 177, 'full_long': 177, 'full_short': 177, 'full_batch': 177}
_VJP_LONG0 = 177  # okc-kernels/J: full_long with no prior context (page capacity <= q_len + 64)
_VJP_HYB = (2, 0.05)  # okc-kernels/J: (S, fraction of query blocks) light-tail hybrid split, full_long with context, B == 1
_VJP_HYB_OK = {}  # device index -> hybrid self-check passed
# which shape classes the port takes (build_vjp.py --take); full_long capacities (page_table width x page_size,
# inclusive ranges) left on the base path (build_vjp.py --skip-long-cap); BFA dropped from the build (--drop-bfa)
_VJP_TAKE = {'slide': True, 'full_short': True, 'full_batch': True, 'full_long': True}
_VJP_LONG_SKIP_CAPS = ()
_VJP_DROP_BFA = True


def _vjp_build(device):
    """Compile the ported kernels (sm_90a) and set the attention kernels' dynamic shared memory."""
    import hashlib
    import tempfile
    from torch.utils.cpp_extension import load_inline
    cap = torch.cuda.get_device_capability(device)
    if cap != (9, 0):
        raise RuntimeError(f"vjport kernels need sm_90a, device has sm_{cap[0]}{cap[1]}")
    name = "okc_vjp_" + hashlib.sha1((_VJP_CUDA_SRC + _VJP_CPP).encode()).hexdigest()[:16]
    build = tempfile.mkdtemp(prefix="okc_vjp_")
    mod = load_inline(name=name, cpp_sources=_VJP_CPP, cuda_sources=_VJP_CUDA_SRC,
                      functions=["qk_prep", "attn_prep", "attn_fwd", "attn_init"],
                      extra_cflags=["-O3", "-std=c++20"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--use_fast_math"],
                      with_cuda=True, verbose=False, build_directory=build)
    with torch.cuda.device(device):
        mod.attn_init(_VJP_ATTN_SMEM)
    inv_freq = (1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return {"mod": mod, "inv_freq": inv_freq, "nsm": torch.cuda.get_device_properties(device).multi_processor_count}


def _vjp_splits(cfg, page_width, nsm):
    """vjeux _attn_splits (ATTN_SPLIT_MODE 1): key-range splits so small batches still fill the GPU (each split keeps
    >= 8 key tiles); 24-token query blocks (variants 8 and 43: 3 consumer warpgroups). Shapes only."""
    B, L, window = cfg["batch"], cfg["q_len"], cfg["window"]
    qb = 24
    base = ((L + qb - 1) // qb) * 2 * B
    if base >= 2 * nsm:
        return 1
    keys = (window + qb) if window else page_width * cfg["page_size"]
    nmax = max(1, min(16, (keys // 128) // 8))
    best = None
    for ns in range(1, nmax + 1):
        cost = -(-base * ns // nsm) / ns + (0.02 if ns > 1 else 0.0)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, ns)
    return best[1]


def _vjp_take(cfg, data, qkv):
    """Shape/config-only dispatch: the shape class when the port takes this call, else None (base attention path).
    Every condition reads config values, dtypes, shapes or strides, never tensor contents."""
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    if (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) != (16, 2, 64) or T != B * L or L < 1:
        return None
    if cfg["kv_scale"] != 1.0 or cfg["rope_theta"] not in (0, ROPE_THETA) or cfg["window"] < 0:
        return None
    window, page = cfg["window"], cfg["page_size"]
    kc, vc, pt, sl = data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"]
    pos, loc = data["positions"], data["cache_loc"]
    if not (qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and tuple(qkv.shape) == (T, 2304)):
        return None
    if not (kc.dtype == FP8 and vc.dtype == FP8 and kc.dim() == 4 and tuple(kc.shape[1:]) == (page, 2, 64)
            and vc.shape == kc.shape and kc.is_contiguous() and vc.is_contiguous()):
        return None
    if not (pt is not None and pt.dtype == torch.int32 and pt.dim() == 2 and pt.shape[0] == B and pt.is_contiguous()
            and sl.dtype == torch.int32 and sl.dim() == 1 and sl.numel() == B and sl.is_contiguous()):
        return None
    if not (pos.numel() == T and loc.numel() == T and pos.is_contiguous() and loc.is_contiguous()
            and pos.dtype in (torch.int32, torch.int64) and loc.dtype in (torch.int32, torch.int64)):
        return None
    if not (data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32):
        return None
    cls = "slide" if window else ("full_long" if T > 4096 else ("full_batch" if B > 1 else "full_short"))
    if not _VJP_TAKE.get(cls, False):
        return None
    if cls == "full_long" and any(lo <= pt.shape[1] * page <= hi for lo, hi in _VJP_LONG_SKIP_CAPS):
        return None
    return cls


def _vjp_packed_buffers(batch, tile_count, device):
    kt = torch.empty((batch, 2, tile_count, 17408), dtype=torch.uint8, device=device)
    vt = kt.as_strided((batch, 2, tile_count, 9216), (2 * tile_count * 17408, tile_count * 17408, 17408, 1), 8192)
    return kt, vt


def _vjp_run(vj, qkv, data, cfg, variant, nsplit):
    """vjeux kernel_fn attention block + _attn_custom: q/k prep (+ cache store), K/V staging, attention with the output
    norm * sigmoid(gate) fused (and the split merge). Returns the gated attention output [T, 1024] bf16."""
    mod = vj["mod"]
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    window, page = cfg["window"], cfg["page_size"]
    dev = qkv.device
    kc8, vc8 = data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8)
    q8 = torch.empty((T, 1024), dtype=torch.uint8, device=dev)
    mod.qk_prep(qkv, data["positions"], data["cache_loc"], vj["inv_freq"], q8, kc8, vc8, data["k_scale"], data["v_scale"],
                bool(cfg["rope_theta"]), cfg["kv_scale"] != 1.0)
    # _attn_stage_buffers: keys attended per request <= window - 1 + L (sliding) or the page-table capacity (full)
    smax = (window - 1 + L) if window else data["page_table"].shape[1] * page
    ntk = (smax + 127) // 128
    kt, vt = _vjp_packed_buffers(B, ntk, dev)
    mod.attn_prep(kc8, vc8, data["page_table"], data["seq_lens"], page, L, window, ntk, kt, vt, 0)
    out = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
    c = cfg["sm_scale"] * cfg["qk_scale_factor"] * cfg["kv_scale"] * 1.4426950408889634
    if nsplit >= 10000:  # okc-kernels/J: hybrid split code 10000 S + NT (B == 1)
        ws = torch.empty((nsplit // 10000, min(24 * (nsplit % 10000), T), 16, 66), dtype=torch.float32, device=dev)
    else:
        ws = torch.empty((nsplit, T, 16, 66), dtype=torch.float32, device=dev) if nsplit > 1 else out
    mod.attn_fwd(q8, kt, vt, data["seq_lens"], qkv, out, L, window, ntk, c, cfg["kv_scale"], _VJP_ATTN_SMEM, nsplit, ws, variant)
    return out


def _vjp_attention(qkv, data, state):
    """kernel_fn hook: the ported attention block for the shapes it takes (None: use the base path)."""
    vj = _VJP.get(qkv.device.index)
    if vj is None:
        return None
    cfg = data["config"]
    cls = _vjp_take(cfg, data, qkv)
    if cls is None:
        return None
    variant = _VJP_VARIANT[cls]
    ns = _vjp_splits(cfg, data["page_table"].shape[1], vj["nsm"])
    if cls == "full_long":  # okc-kernels/J: shape-only choices
        if data["page_table"].shape[1] * cfg["page_size"] <= cfg["q_len"] + 64:
            variant = _VJP_LONG0
        elif cfg["batch"] == 1 and ns == 1 and _VJP_HYB[0] > 1 and _VJP_HYB_OK.get(qkv.device.index, False):
            ns = 10000 * _VJP_HYB[0] + max(1, int(round(_VJP_HYB[1] * ((cfg["q_len"] + 23) // 24))))
    return _vjp_run(vj, qkv, data, cfg, variant, ns)


def _vjp_skip_bfa(device):
    return bool(_VJP_DROP_BFA) and _VJP.get(device.index) is not None


def _vjp_validate(vj, device):
    """Prepare-time check (as vjeux's _validate_attn / QK_PREP self-checks), synthetic inputs only:
    (1) qk_prep against a torch fp32 reference (q and k RMSNorm + interleaved RoPE, e4m3; v bytes exact at cache_loc);
    (2) both attention variants, 1 and 3 key splits, against stock FA3 + output RMSNorm * sigmoid(gate) on full, sliding
    and 64-token-page cases (vjeux's acceptance: worst relative L2 error < 0.03). Raises on any failure."""
    dev = device
    rep = {}
    g = torch.Generator(device=dev)
    g.manual_seed(20261028)
    # (1) q/k prep
    T, rows = 300, 4096
    qkv = (torch.randn((T, 2304), device=dev, generator=g) * 1.7).to(torch.bfloat16)
    pos = (torch.arange(T, device=dev) + 77777).to(torch.int64)
    loc = torch.randperm(rows, device=dev, generator=g)[:T].to(torch.int64)
    one = torch.ones((), dtype=torch.float32, device=dev)
    inv_freq = vj["inv_freq"]
    for rope in (False, True):
        kc = torch.zeros((rows, 1, 2, 64), dtype=FP8, device=dev)
        vc = torch.zeros((rows, 1, 2, 64), dtype=FP8, device=dev)
        q8 = torch.empty((T, 1024), dtype=torch.uint8, device=dev)
        vj["mod"].qk_prep(qkv, pos, loc, inv_freq, q8, kc.view(torch.uint8), vc.view(torch.uint8), one, one, rope, False)
        x = qkv.float()
        q = x[:, :1024].view(T, 16, 64)
        k = x[:, 1024:1152].view(T, 2, 64)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        if rope:
            ang = pos.float()[:, None] * inv_freq
            cs, sn = ang.cos()[:, None, :], ang.sin()[:, None, :]

            def rot(t):
                e, o = t[..., 0::2], t[..., 1::2]
                return torch.stack([e * cs - o * sn, e * sn + o * cs], -1).flatten(-2)
            q, k = rot(q), rot(k)
        q_ref, k_ref = q.to(FP8), k.to(FP8)
        q_got = q8.view(FP8).view(T, 16, 64)
        k_got = kc.view(-1, 2, 64)[loc]
        v_got = vc.view(-1, 2, 64)[loc]
        v_ref = x[:, 1152:1280].view(T, 2, 64).to(FP8)
        eq = float((q_got.view(torch.uint8) == q_ref.view(torch.uint8)).float().mean())
        ek = float((k_got.view(torch.uint8) == k_ref.view(torch.uint8)).float().mean())
        rq = float((q_got.float() - q.float()).norm() / q.float().norm())
        rk = float((k_got.float() - k.float()).norm() / k.float().norm())
        v_exact = bool(torch.equal(v_got.view(torch.uint8), v_ref.view(torch.uint8)))
        rep["qk_prep_rope" if rope else "qk_prep"] = [round(eq, 4), round(ek, 4), round(rq, 4), round(rk, 4), v_exact]
        if not (eq > 0.98 and ek > 0.98 and rq < 0.04 and rk < 0.04 and v_exact):
            raise RuntimeError(f"vjport qk_prep validation failed: {rep}")
    # (2) attention vs stock FA3 + norm * sigmoid(gate)
    worst = {v: 0.0 for v in sorted(set(_VJP_VARIANT.values()) | {_VJP_LONG0})}  # okc-kernels/J: the variants in use
    for i, (B, L, ctx, window, page) in enumerate(((2, 300, 1000, 0, 1), (1, 400, 3000, 256, 1), (2, 100, 200, 0, 64),
                                                    (1, 753, 5000, 2048, 1))):
        S = ctx + L
        npg = (S + page - 1) // page
        T = B * L
        q8 = (torch.randn((T, 16, 64), device=dev, generator=g) * 0.7).to(FP8)
        qkv = torch.randn((T, 2304), device=dev, generator=g).to(torch.bfloat16)
        kc = (torch.randn((B * npg, page, 2, 64), device=dev, generator=g) * 0.8 + 0.3).to(FP8)
        vc = torch.randn((B * npg, page, 2, 64), device=dev, generator=g).to(FP8)
        pt = torch.randperm(B * npg, device=dev, generator=g).to(torch.int32).view(B, npg)
        seq_lens = torch.full((B,), ctx, dtype=torch.int32, device=dev)
        cuq = torch.arange(0, T + 1, L, dtype=torch.int32, device=dev)
        att = flash_attn_with_kvcache(q=q8, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=seq_lens + L,
                                      cu_seqlens_q=cuq, max_seqlen_q=L, softmax_scale=0.125 * 5.4730064863875, causal=True,
                                      window_size=(window - 1, 0) if window else (-1, -1))
        if isinstance(att, tuple):
            att = att[0]
        o = att.float().view(T, 16, 64)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        ref = (o.reshape(T, 1024) * torch.sigmoid(qkv[:, 1280:].float()))
        cfg = {"batch": B, "q_len": L, "tokens": T, "window": window, "page_size": page, "sm_scale": 0.125,
               "qk_scale_factor": 5.4730064863875, "kv_scale": 1.0}
        mod = vj["mod"]
        smax = (window - 1 + L) if window else npg * page
        ntk = (smax + 127) // 128
        kt, vt = _vjp_packed_buffers(B, ntk, dev)
        mod.attn_prep(kc.view(torch.uint8), vc.view(torch.uint8), pt, seq_lens, page, L, window, ntk, kt, vt, 0)
        c = 0.125 * 5.4730064863875 * 1.4426950408889634
        for v in worst:
            for ns in (1, 3, _vjp_splits(cfg, npg, vj["nsm"])):
                out = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
                ws = torch.empty((ns, T, 16, 66), dtype=torch.float32, device=dev) if ns > 1 else out
                mod.attn_fwd(q8.view(torch.uint8), kt, vt, seq_lens, qkv, out, L, window, ntk, c, 1.0, _VJP_ATTN_SMEM, ns, ws, v)
                err = float((out.float() - ref).norm() / ref.norm())
                worst[v] = max(worst[v], err if err == err else 1e9)
    torch.cuda.synchronize()
    rep["attn_worst_rel"] = {str(k): round(e, 4) for k, e in worst.items()}
    if not all(e < 0.03 for e in worst.values()):
        raise RuntimeError(f"vjport attention validation failed: {rep}")
    return rep


def _vjp_hyb_check(vj, device):
    """okc-kernels/J: prepare-time self-check of the light-tail hybrid split (synthetic full-attention case, B == 1, q_len 4608,
    ctx 3000): the hybrid output must match the plain one-split output (relative L2 < 2e-2, finite); else the hybrid stays off."""
    if _VJP_HYB[0] <= 1:
        return "off"
    dev = device
    g = torch.Generator(device=dev)
    g.manual_seed(20261031)
    B, L, ctx = 1, 4608, 3000
    T, S = B * L, ctx + L
    q8 = (torch.randn((T, 16, 64), device=dev, generator=g) * 0.7).to(FP8)
    qkv = torch.randn((T, 2304), device=dev, generator=g).to(torch.bfloat16)
    kc = (torch.randn((S, 1, 2, 64), device=dev, generator=g) * 0.8 + 0.3).to(FP8)
    vc = torch.randn((S, 1, 2, 64), device=dev, generator=g).to(FP8)
    pt = torch.randperm(S, device=dev, generator=g).to(torch.int32).view(1, S)
    seq_lens = torch.full((B,), ctx, dtype=torch.int32, device=dev)
    mod = vj["mod"]
    ntk = (S + 127) // 128
    kt, vt = _vjp_packed_buffers(B, ntk, dev)
    mod.attn_prep(kc.view(torch.uint8), vc.view(torch.uint8), pt, seq_lens, 1, L, 0, ntk, kt, vt, 0)
    c = 0.125 * 5.4730064863875 * 1.4426950408889634
    worst = 0.0
    for v in sorted({_VJP_VARIANT["full_long"]}):
        plain = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
        mod.attn_fwd(q8.view(torch.uint8), kt, vt, seq_lens, qkv, plain, L, 0, ntk, c, 1.0, _VJP_ATTN_SMEM, 1, plain, v)
        NT = max(1, int(round(_VJP_HYB[1] * ((L + 23) // 24))))
        hyb = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
        ws = torch.empty((_VJP_HYB[0], min(24 * NT, T), 16, 66), dtype=torch.float32, device=dev)
        mod.attn_fwd(q8.view(torch.uint8), kt, vt, seq_lens, qkv, hyb, L, 0, ntk, c, 1.0, _VJP_ATTN_SMEM, 10000 * _VJP_HYB[0] + NT, ws, v)
        torch.cuda.synchronize()
        err = float((hyb.float() - plain.float()).norm() / plain.float().norm())
        worst = max(worst, err if err == err else 1e9)
    ok = worst < 2e-2
    _VJP_HYB_OK[device.index] = ok
    return {"worst_rel": round(worst, 6), "on": ok}


_VJP_PREV_PREPARE = prepare


def prepare(weights):
    """okc-kernels/B vjport: build + validate the ported attention first (so the BFA build can be skipped when the port
    takes every full-attention scored shape), then the base entry's prepare."""
    import json
    import time
    device = weights["qkv_gate"].device
    t0 = time.time()
    try:
        vj = _vjp_build(device)
        t1 = time.time()
        rep = _vjp_validate(vj, device)
        _VJP[device.index] = vj
        try:  # okc-kernels/J: a failing hybrid self-check disables only the hybrid split
            rep["hyb"] = _vjp_hyb_check(vj, device)
        except Exception as exc:
            _VJP_HYB_OK[device.index] = False
            rep["hyb"] = {"on": False, "error": (type(exc).__name__ + ": " + str(exc))[:200]}
        print("okc-kernels/B vjport", json.dumps({"build_s": round(t1 - t0, 1), "validate_s": round(time.time() - t1, 1),
                                                   "take": _VJP_TAKE, "long_skip_caps": _VJP_LONG_SKIP_CAPS,
                                                   "drop_bfa": _VJP_DROP_BFA, "checks": rep}), flush=True)
    except Exception as exc:  # keep the base attention path
        _VJP.pop(device.index, None)
        print("okc-kernels/B vjport: port unavailable, base attention kept:", type(exc).__name__, str(exc)[:600], flush=True)
    torch.cuda.synchronize()
    return _VJP_PREV_PREPARE(weights)


def _vjp_base_attention(qkv, data, state):
    """The base entry's (cand_mix) kernel_fn attention block, moved here unchanged by build_vjp.py."""
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    combined = (cfg["page_size"] == 1 and d == 64 and qkv.stride(1) == 1
                and k_cache.is_contiguous() and v_cache.is_contiguous())
    if combined:
        q = _combined_attention_prepare(qkv, data, state)
    else:
        # Preserve the generic baseline path, including page-size 64 inputs.
        if cfg["rope_theta"]:
            q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
        else:
            q, k = state["qk_norm"](qkv)
        v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
        k = k.reshape(tokens, hkv * d)
        if scaled:
            k, v = k / data["k_scale"], v / data["v_scale"]
        store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                    k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                    data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    attn_k_cache, attn_v_cache = k_cache, v_cache
    page_table = data["page_table"]
    scheduler_metadata = data["scheduler_metadata"]
    if window == 0 and cfg["page_size"] == 1:
        # Same current stream: this gather sees the original store_cache writes.
        attn_k_cache, attn_v_cache = _contiguous_page1_kv(
            k_cache, v_cache, page_table, data["cache_seqlens"], batch)
        page_table, scheduler_metadata = None, None
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out, bfa_fused_gate = _bfa_gate_attention(gate=gate,
        q=q.view(tokens, hq, d).to(FP8),
        k_cache=attn_k_cache,
        v_cache=attn_v_cache,
        page_table=page_table,
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=scheduler_metadata,
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    o = out.reshape(tokens, hq * d) if bfa_fused_gate else state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    return o


# ======================================================================
# Worker B 2026-10-28: boundary recompute (T >= 8192). Own NVRTC kernels (w-B/bnd).
#   bnd_attn (attn boundary, MODE 1): SGLang's muse_spark_norm_residual_kernel arithmetic for post_attn_norm
#     (no weight) + channel-wise residual gate + pre_ffn_norm, but writes only h (bf16) and the row's post_rstd
#     (fp32), not the intermediate stream s1.
#   bnd_ffn (ffn boundary, MODE 2): rebuilds s1 = fmaf(alpha1, s0, beta1 * bf16(a * post_rstd1)) from the layer's
#     input stream s0, the o-projection output a and post_rstd1 (the same instructions, so bit-identical), then
#     post_ffn_norm (input-scale, weighted) + gate + next_pre_attn_norm exactly as SGLang's kernel.
# Per row: SGLang's pair moves 96 + 96 KB; bnd_attn 64 KB, bnd_ffn 112 KB (-16 KB/row).
# Arithmetic as SGLang's sm_90 build (512 threads, thread t owns 8-element vectors t and t + 512, fmaf chains in
# (vector, pair, x, y) order, xor-butterfly warp sums then the same butterfly over the 16 warp partials,
# rsqrtf(fmaf(sum, 2^-13, eps)), FMUL beta*normed then FFMA s*alpha + t); explicit _rn intrinsics, --fmad=false.
# ======================================================================
import ctypes as _bnd_ctypes

import torch as _bnd_torch

_BND_MIN_TOKENS = 192
_BND_HIDDEN = 8192
_BND_THREADS = 512

_BND_SRC = r"""
typedef unsigned int u32;
#ifndef BND_MINB
#define BND_MINB 2
#endif
#ifndef BND_ROWLD
#define BND_ROWLD 0
#endif
#ifndef BND_PARLD
#define BND_PARLD 1
#endif
#define BND_T 512
#define BND_RB 1024
#define BND_RF 2048
#define BND_INV_H 0.0001220703125f

#ifndef BND_ST
#define BND_ST 0
#endif
#if BND_ROWLD == 1
#define BND_ROW_OP "ld.global.L1::no_allocate.v4"
#elif BND_ROWLD == 2
#define BND_ROW_OP "ld.global.L1::evict_first.v4"
#elif BND_ROWLD == 3
#define BND_ROW_OP "ld.global.cg.v4"
#elif BND_ROWLD == 4
#define BND_ROW_OP "ld.global.cs.v4"
#else
#define BND_ROW_OP "ld.global.v4"
#endif
#if BND_PARLD == 1
#define BND_PAR_OP "ld.global.nc.L1::evict_last.v4"
#elif BND_PARLD == 2
#define BND_PAR_OP "ld.global.nc.v4"
#else
#define BND_PAR_OP "ld.global.v4"
#endif
#if BND_ST == 1
#define BND_ST_OP "st.global.cs.v4"
#else
#define BND_ST_OP "st.global.v4"
#endif

// bf16 -> f32 is a 16-bit shift; f32x2 -> bf16x2 is cvt.rn.bf16x2.f32 (x in the low half).
__device__ __forceinline__ float bnd_lo(u32 u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bnd_hi(u32 u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ u32 bnd_pack(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u32 bnd_w(const uint4& v, int q) {
  return q == 0 ? v.x : (q == 1 ? v.y : (q == 2 ? v.z : v.w));
}

// Row data is read once: keep it out of L1 so the per-channel parameters stay L1-resident. Coherent loads
// (not .nc), so they are not moved across the reduction barriers.
__device__ __forceinline__ uint4 bnd_row_u4(const uint4* p) {
  uint4 r;
  asm volatile(BND_ROW_OP ".u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void bnd_row_f8(const float4* p, float* d) {
  asm volatile(BND_ROW_OP ".f32 {%0, %1, %2, %3}, [%4];" : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "l"(p));
  asm volatile(BND_ROW_OP ".f32 {%0, %1, %2, %3}, [%4];" : "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]) : "l"(p + 1));
}
__device__ __forceinline__ uint4 bnd_par_u4(const uint4* p) {
  uint4 r;
  asm volatile(BND_PAR_OP ".u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void bnd_par_f8(const float4* p, float* d) {
  asm volatile(BND_PAR_OP ".f32 {%0, %1, %2, %3}, [%4];" : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "l"(p));
  asm volatile(BND_PAR_OP ".f32 {%0, %1, %2, %3}, [%4];" : "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]) : "l"(p + 1));
}

__device__ __forceinline__ void bnd_st_u4(uint4* p, uint4 v) {
  asm volatile(BND_ST_OP ".u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void bnd_st_f4(float4* p, float a, float b, float c, float d) {
  asm volatile(BND_ST_OP ".f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

// new_s = alpha * s + beta * normed as SGLang's build contracts it: FMUL t = beta * normed; FFMA s * alpha + t.
__device__ __forceinline__ float bnd_gate(float ga, float s, float gb, float nb) {
  return __fmaf_rn(ga, s, __fmul_rn(gb, nb));
}

// 512-thread CTA sum: warp xor-butterfly 16..1, lane 0 -> sm[warp], barrier, every warp reduces sm[lane]
// (lanes >= 16 add 0) with the same butterfly. Identical in all threads.
__device__ __forceinline__ float bnd_block_sum(float v, float* sm) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
  const int lane = threadIdx.x & 31;
  if (lane == 0) sm[threadIdx.x >> 5] = v;
  __syncthreads();
  float x = lane < 16 ? sm[lane] : 0.0f;
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, m, 32));
  return x;
}

// out = bf16((v * pre_rstd) * pre_w) for this thread's 16 elements.
__device__ __forceinline__ void bnd_out(const float (&v)[16], const uint4* __restrict__ pre_w, float pre_rstd,
                                        uint4* __restrict__ orow, int t) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    const uint4 qw = bnd_par_u4(pre_w + idx);
    u32 o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const u32 ww = bnd_w(qw, q);
      o[q] = bnd_pack(__fmul_rn(__fmul_rn(v[p * 8 + 2 * q], pre_rstd), bnd_lo(ww)),
                      __fmul_rn(__fmul_rn(v[p * 8 + 2 * q + 1], pre_rstd), bnd_hi(ww)));
    }
    bnd_st_u4(orow + idx, make_uint4(o[0], o[1], o[2], o[3]));
  }
}

// MODE 1: attention boundary without the s1 write. h = pre_ffn_norm(s1), rstd[row] = post_rstd.
extern "C" __global__ void __launch_bounds__(BND_T, BND_MINB)
bnd_attn(const uint4* __restrict__ a, const float4* __restrict__ s0, uint4* __restrict__ h,
         float* __restrict__ rstd, const uint4* __restrict__ pre_w, const float4* __restrict__ alpha,
         const float4* __restrict__ beta, float post_eps, float pre_eps) {
  __shared__ float red[32];
  const int t = threadIdx.x;
  const long long row = blockIdx.x;
  const uint4* ar = a + row * BND_RB;
  const float4* sr = s0 + row * BND_RF;
  uint4 b[2];
  float v[16];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    b[p] = bnd_row_u4(ar + idx);
    bnd_row_f8(sr + 2 * idx, v + 8 * p);
  }
  float sum = 0.0f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const u32 w = bnd_w(b[p], q);
      const float x = bnd_lo(w), y = bnd_hi(w);
      sum = __fmaf_rn(x, x, sum);
      sum = __fmaf_rn(y, y, sum);
    }
  }
  sum = bnd_block_sum(sum, red);
  const float post_rstd = rsqrtf(__fmaf_rn(sum, BND_INV_H, post_eps));
  if (t == 0) rstd[row] = post_rstd;
  float psum = 0.0f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    float al[8], be[8];
    bnd_par_f8(alpha + 2 * idx, al);
    bnd_par_f8(beta + 2 * idx, be);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const u32 w = bnd_w(b[p], q);
      const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), post_rstd), __fmul_rn(bnd_hi(w), post_rstd));
      const float ox = bnd_gate(al[2 * q], v[p * 8 + 2 * q], be[2 * q], bnd_lo(n));
      const float oy = bnd_gate(al[2 * q + 1], v[p * 8 + 2 * q + 1], be[2 * q + 1], bnd_hi(n));
      v[p * 8 + 2 * q] = ox;
      v[p * 8 + 2 * q + 1] = oy;
      psum = __fmaf_rn(ox, ox, psum);
      psum = __fmaf_rn(oy, oy, psum);
    }
  }
  psum = bnd_block_sum(psum, red + 16);
  const float pre_rstd = rsqrtf(__fmaf_rn(psum, BND_INV_H, pre_eps));
  bnd_out(v, pre_w, pre_rstd, h + row * BND_RB, t);
}

// MODE 2: ffn boundary from (s0, a, post_rstd1): rebuild s1, then post_ffn_norm(f) (input-scale) + gate +
// next_pre_attn_norm. Writes out (bf16) and s2 (fp32).
extern "C" __global__ void __launch_bounds__(BND_T, BND_MINB)
bnd_ffn(const float4* __restrict__ s0, const uint4* __restrict__ a, const float* __restrict__ rstd1,
        const uint4* __restrict__ f, uint4* __restrict__ out, float4* __restrict__ s2,
        const float4* __restrict__ alpha1, const float4* __restrict__ beta1, const uint4* __restrict__ post_w,
        const uint4* __restrict__ pre_w, const float4* __restrict__ alpha2, const float4* __restrict__ beta2,
        float post_eps, float pre_eps) {
  __shared__ float red[32];
  const int t = threadIdx.x;
  const long long row = blockIdx.x;
  const uint4* fr = f + row * BND_RB;
  const uint4* ar = a + row * BND_RB;
  const float4* sr = s0 + row * BND_RF;
  uint4 fb[2], ab[2];
  float v[16];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    fb[p] = bnd_row_u4(fr + idx);
    ab[p] = bnd_row_u4(ar + idx);
    bnd_row_f8(sr + 2 * idx, v + 8 * p);
  }
  const float r1 = rstd1[row];
  // post_ffn_norm input (input-scale): bf16(f * post_w), carried packed; its sum of squares.
  uint4 vp[2];
  float sum = 0.0f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    const uint4 pw = bnd_par_u4(post_w + idx);
    u32 r[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const u32 bw = bnd_w(fb[p], q), ww = bnd_w(pw, q);
      r[q] = bnd_pack(__fmul_rn(bnd_lo(bw), bnd_lo(ww)), __fmul_rn(bnd_hi(bw), bnd_hi(ww)));
      const float x = bnd_lo(r[q]), y = bnd_hi(r[q]);
      sum = __fmaf_rn(x, x, sum);
      sum = __fmaf_rn(y, y, sum);
    }
    vp[p] = make_uint4(r[0], r[1], r[2], r[3]);
  }
  // s1, exactly as the attention boundary computed it.
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    float al[8], be[8];
    bnd_par_f8(alpha1 + 2 * idx, al);
    bnd_par_f8(beta1 + 2 * idx, be);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const u32 w = bnd_w(ab[p], q);
      const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), r1), __fmul_rn(bnd_hi(w), r1));
      v[p * 8 + 2 * q] = bnd_gate(al[2 * q], v[p * 8 + 2 * q], be[2 * q], bnd_lo(n));
      v[p * 8 + 2 * q + 1] = bnd_gate(al[2 * q + 1], v[p * 8 + 2 * q + 1], be[2 * q + 1], bnd_hi(n));
    }
  }
  sum = bnd_block_sum(sum, red);
  const float post_rstd = rsqrtf(__fmaf_rn(sum, BND_INV_H, post_eps));
  float psum = 0.0f;
  float4* s2r = s2 + row * BND_RF;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    float al[8], be[8];
    bnd_par_f8(alpha2 + 2 * idx, al);
    bnd_par_f8(beta2 + 2 * idx, be);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const u32 w = bnd_w(vp[p], q);
      const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), post_rstd), __fmul_rn(bnd_hi(w), post_rstd));
      const float ox = bnd_gate(al[2 * q], v[p * 8 + 2 * q], be[2 * q], bnd_lo(n));
      const float oy = bnd_gate(al[2 * q + 1], v[p * 8 + 2 * q + 1], be[2 * q + 1], bnd_hi(n));
      v[p * 8 + 2 * q] = ox;
      v[p * 8 + 2 * q + 1] = oy;
      psum = __fmaf_rn(ox, ox, psum);
      psum = __fmaf_rn(oy, oy, psum);
    }
    bnd_st_f4(s2r + 2 * idx, v[p * 8], v[p * 8 + 1], v[p * 8 + 2], v[p * 8 + 3]);
    bnd_st_f4(s2r + 2 * idx + 1, v[p * 8 + 4], v[p * 8 + 5], v[p * 8 + 6], v[p * 8 + 7]);
  }
  psum = bnd_block_sum(psum, red + 16);
  const float pre_rstd = rsqrtf(__fmaf_rn(psum, BND_INV_H, pre_eps));
  bnd_out(v, pre_w, pre_rstd, out + row * BND_RB, t);
}
"""

_BND_MODS = {}  # (device index, defines) -> {"fns": {...}, "attrs": {...}, "cu": driver}


def _bnd_build(dev_index, defines=()):
    """Compile (NVRTC through cupy) and load bnd_attn / bnd_ffn once per device."""
    key = (int(dev_index), tuple(defines))
    mod = _BND_MODS.get(key)
    if mod is not None:
        return mod
    import cupy
    from cuda.bindings import driver as cu
    from cupy.cuda import compiler as _cc
    from cupy.cuda import function as _cf

    major, minor = _bnd_torch.cuda.get_device_capability(dev_index)
    src = "".join("#define %s %s\n" % (k, v) for k, v in defines) + _BND_SRC
    # No contraction anywhere (every rounding step is an explicit intrinsic); IEEE div/sqrt and no ftz, as
    # SGLang's JIT build (no --use_fast_math).
    opts = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
    cubin, _ = _cc.compile_using_nvrtc(src, options=opts, arch=major * 10 + minor)
    with cupy.cuda.Device(dev_index):
        module = _cf.Module()
        module.load(cubin)
        fns, attrs = {}, {}
        for name in ("bnd_attn", "bnd_ffn"):
            f = module.get_function(name)
            h = cu.CUfunction(f.ptr)
            # Prefer the largest L1: the kernels use 128 B of shared memory and read their parameters through L1.
            cu.cuFuncSetAttribute(h, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 0)
            a = {}
            for label, attr in (("regs", cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS),
                                ("local_bytes", cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)):
                err, val = cu.cuFuncGetAttribute(attr, h)
                a[label] = int(val) if err == cu.CUresult.CUDA_SUCCESS else None
            fns[name] = f
            attrs[name] = a
    mod = {"module": module, "fns": fns, "attrs": attrs, "cu": cu}
    _BND_MODS[key] = mod
    return mod


def _bnd_bind(attn, ffn):
    """Parameters of the two SGLang boundary modules, or None where SGLang would not run the kernel arithmetic
    replicated here (another backend, other norm forms, scalar gates, not sm_90)."""
    try:
        from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
        for m in (attn, ffn):
            if (not isinstance(m, FusedPostNormResidualPreNorm) or m._hidden_size != _BND_HIDDEN
                    or not m.jit_selected() or not m._use_residual_gate or not m._pre_norm.has_weight
                    or m._pre_norm_is_input_scale):
                return None
        if attn._post_norm_is_input_scale or attn._post_norm.has_weight:
            return None  # attn boundary must be the plain (unweighted) post-norm
        if not (ffn._post_norm_is_input_scale and ffn._post_norm.has_weight):
            return None  # ffn boundary must be the input-scale weighted post-norm
        attn._ensure_cached_weights(_bnd_torch.bfloat16)  # what forward_jit does first
        ffn._ensure_cached_weights(_bnd_torch.bfloat16)
        p = {"alpha1": attn._cc_alpha, "beta1": attn._cc_beta, "pre_w1": attn._cc_pre_weight,
             "alpha2": ffn._cc_alpha, "beta2": ffn._cc_beta, "post_w2": ffn._cc_post_weight,
             "pre_w2": ffn._cc_pre_weight}
        dev = p["pre_w1"].device
        if dev.type != "cuda" or _bnd_torch.cuda.get_device_capability(dev)[0] != 9:
            return None
        for k, t in p.items():
            dt = _bnd_torch.float32 if k.startswith(("alpha", "beta")) else _bnd_torch.bfloat16
            if (t.dtype != dt or t.numel() != _BND_HIDDEN or not t.is_contiguous() or t.device != dev
                    or t.data_ptr() % 16):
                return None
        mod = _bnd_build(dev.index)
        c = _bnd_ctypes
        p.update(device=dev, mod=mod,
                 # SGLang passes static_cast<float>(double eps)
                 eps=(c.c_float(float(attn._post_norm.eps)), c.c_float(float(attn._pre_norm.eps)),
                      c.c_float(float(ffn._post_norm.eps)), c.c_float(float(ffn._pre_norm.eps))))
        return p
    except Exception as exc:  # keep SGLang's boundaries
        print("okc-kernels/B: boundary recompute disabled:", type(exc).__name__, str(exc)[:300], flush=True)
        return None


def _bnd_ok(p, stream, *branches):
    """Dtype/shape/layout guard (never values): exactly the calls SGLang runs its JIT kernel for (fp32 stream,
    bf16 branches, contiguous [M, 8192]), on the bound device, 16-byte aligned."""
    if p is None or stream.dtype != _bnd_torch.float32:
        return False
    m = stream.shape[0] if stream.dim() == 2 else -1
    for t in (stream,) + branches:
        if (t.dim() != 2 or t.shape[0] != m or t.shape[1] != _BND_HIDDEN or not t.is_contiguous()
                or t.device != p["device"] or t.data_ptr() % 16):
            return False
        if t is not stream and t.dtype != _bnd_torch.bfloat16:
            return False
    return m > 0


def _bnd_launch(p, name, m, args, mod=None):
    mod = mod or p["mod"]
    cu = mod["cu"]
    vals, types = [], []
    for x in args:
        if isinstance(x, _bnd_torch.Tensor):
            vals.append(x.data_ptr())
            types.append(_bnd_ctypes.c_void_p)
        else:
            vals.append(x.value)
            types.append(_bnd_ctypes.c_float)
    stream = _bnd_torch.cuda.current_stream(p["device"]).cuda_stream
    err, = cu.cuLaunchKernel(cu.CUfunction(mod["fns"][name].ptr), m, 1, 1, _BND_THREADS, 1, 1, 0,
                             cu.CUstream(stream), (tuple(vals), tuple(types)), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernel({name}) failed: {err}")


def _bnd_attn(p, stream, branch, mod=None):
    """(h bf16 [M, 8192], post_rstd fp32 [M]): SGLang attn boundary output without its new stream."""
    m = branch.shape[0]
    h = _bnd_torch.empty_like(branch)
    rstd = _bnd_torch.empty((m,), dtype=_bnd_torch.float32, device=branch.device)
    _bnd_launch(p, "bnd_attn", m, (branch, stream, h, rstd, p["pre_w1"], p["alpha1"], p["beta1"],
                                   p["eps"][0], p["eps"][1]), mod)
    return h, rstd


def _bnd_ffn(p, stream0, attn_branch, rstd, ffn_branch, mod=None):
    """(next_attn_input bf16, new stream fp32) of the ffn boundary applied to the attn boundary's stream."""
    m = ffn_branch.shape[0]
    out = _bnd_torch.empty_like(ffn_branch)
    s2 = _bnd_torch.empty_like(stream0)
    _bnd_launch(p, "bnd_ffn", m, (stream0, attn_branch, rstd, ffn_branch, out, s2, p["alpha1"], p["beta1"],
                                  p["post_w2"], p["pre_w2"], p["alpha2"], p["beta2"], p["eps"][2], p["eps"][3]),
                mod)
    return out, s2


_BND_PREV_PREPARE = prepare


def prepare(weights):
    state = _BND_PREV_PREPARE(weights)
    state["bnd"] = _bnd_bind(state["attn_boundary"], state["ffn_boundary"])
    print("okc-kernels/B bnd:", "on" if state["bnd"] is not None else "off",
          {k: v for k, v in (state["bnd"] or {}).get("mod", {}).get("attrs", {}).items()}, flush=True)
    torch.cuda.synchronize()
    return state



# ======================================================================
# Portions (okc_moe fused NVFP4 MoE: repack, plan, gather, moe_fused_persistent, combine) derived from vjeux/okc-2026
# muse_prefill_layer.py (snapshot 2026-10-27T17:10Z, file sha256 44dffd0a25adb959...), Apache License 2.0
# (http://www.apache.org/licenses/LICENSE-2.0); modified by IRSI okc-kernels/B: only the MoE half of their CUDA source
# (namespace okc_moe) is kept, built with NVRTC (host includes replaced by a fixed-width-type prelude, layout
# static_asserts appended) instead of load_inline; their C++ launch glue (k_moe_route, k_moe_gather_plan, k_moe_fused,
# make_args) is rewritten as Python ctypes launches without PDL; _codes/_CODE_POS/_repack and the Triton _combine_kernel
# are renamed with a _vjm prefix; the block runs for tokens >= _VJM_MIN_T only, on our router logits GEMM, pooler GEMM,
# unpooler and boundaries. Source: team vjeux, https://github.com/vjeux/okc-2026 (Apache-2.0).
# ======================================================================
import ctypes as _vjm_ct
import json as _vjm_json
import time as _vjm_time

_VJM_MIN_T = 2048       # tokens >= this: the ported MoE block (shape-only dispatch); below it our MoE
_VJM_FINE_MIN_T = 2048    # their FINE_MIN_T: plan rounds remainder tiles to 32 rows, expert kernel <1>
assert _VJM_MIN_T >= _VJM_FINE_MIN_T  # only moe_fused_persistent<1> is compiled
_VJM_KS, _VJM_WBLK = 64, 4608  # their KS, WBLK
_VJM_SMEM = 227 * 1024     # their st["smem"] on sm_90
_VJM_ROUTE_WARPS = 16      # ROUTE_WARPS
_VJM_PADFILL_BLOCKS = 32 * 8  # MOE_PADFILL (1): MOE_PADFILL_PARTS (8) pad-fill blocks per local expert
_VJM_COMBINE_PW_EARLY = tl.constexpr(False)  # their COMBINE_PW_EARLY
_VJM_PDL = False           # fused expert kernel launched with PDL after the gather (their default launch mode)
_VJM_NAMES = ("okc_moe::moe_route_kernel", "okc_moe::moe_gather_w<true>", "okc_moe::moe_fused_persistent<1>")  # C2: gather_w

_VJM_CUDA_SRC = r"""#define OKC_PDL 1
// Grouped NVFP4 x BF16 expert GEMM for Muse Spark's MoE (one H200 = 32 local experts).
// out^T[w_rows, tokens] = W_e[w_rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16)
// sm_90: warp-specialized (1 producer warpgroup issuing cp.async.bulk, 2 consumer warpgroups
//        running wgmma m64nNk16 with the weights as the register A operand).
// sm_80: same data flow with cp.async + mma.sync (correctness testing only).
// ---- okc-kernels/B (NVRTC build): fixed-width integer types and INFINITY without host headers ----
typedef signed char int8_t; typedef unsigned char uint8_t; typedef short int16_t; typedef unsigned short uint16_t;
typedef int int32_t; typedef unsigned int uint32_t; typedef long long int64_t; typedef unsigned long long uint64_t;
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
#include <cuda_bf16.h>

#define DEVI __device__ __forceinline__

// ---- programmatic dependent launch (OKC_PDL): every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
#ifndef OKC_PDL
#define OKC_PDL 0
#endif
__device__ __forceinline__ void pdl_enter() {
#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
#ifndef MOE_PROXY_FENCE
#define MOE_PROXY_FENCE 0  // not needed for a WAR on generic reads (free either way)
#endif
// Before lane 0 hands a ring slot back, the whole warp's generic reads of it are ordered before the arrive (a warp
// barrier: the memory model orders the other lanes' LDS before lane 0's release only through it).
#ifndef MOE_SYNCWARP_RELEASE
#define MOE_SYNCWARP_RELEASE 0  // measured: a __syncwarp at the release point costs ~17% of the MoE span (wgmma pipeline)
#endif
// MOE_ALLLANE_RELEASE: every lane arrives on the slot's empty barrier (count 32 per warp), so each lane's own reads are
// ordered before its own arrive without a warp barrier.
#ifndef MOE_ALLLANE_RELEASE
#define MOE_ALLLANE_RELEASE 1  // v70: formally ordered slot release, measured free
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#else
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.test_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#endif
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// L2 prefetch of a weight block a few stages ahead of its TMA load (fire and forget: no smem, no barrier), so the
// weight stream keeps more bytes in flight than the 4-slot ring holds. MOE_L2PF = distance in stages (0: off).
#ifndef MOE_L2PF
#define MOE_L2PF 1  // Oct 26: 1 + ALL = +0.29% (search r21, x24)
#endif
#ifndef MOE_L2PF_ALL
#define MOE_L2PF_ALL 1  // 0: small token tiles only (2+ k-blocks per stage); 1: every item
#endif
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
#endif
}
// A ring slot whose weight codes and scales the consumers read with generic loads (LDS) is about to be overwritten by
// the async proxy (bulk copy): after the empty-barrier acquire, a proxy fence orders those generic reads before the
// async writes (PTX memory model; compute-sanitizer racecheck flags the slot reuse without it).
DEVI void rel_sync() {
#if MOE_SYNCWARP_RELEASE
  __syncwarp();
#endif
}
DEVI void slot_proxy_fence() {
#if MOE_PROXY_FENCE && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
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
#endif

DEVI void keep_alive(const uint32_t (&a)[4]) {
  asm volatile("" ::"r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
}

DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// SwiGLU's x * sigmoid(x) as 0.5 x (1 + tanh(x / 2)): one MUFU op instead of exp + reciprocal (the epilogue is
// MUFU-bound and the tensor cores idle during it)
DEVI float silu_fast(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * x * (1.f + t);
#else
  return x / (1.f + __expf(-x));
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<96>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

template <> DEVI void wgmma_rs<224>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}

#ifndef MOE_XPF256
#define MOE_XPF256 0
#endif
#ifndef MOE_XPFSMALL
#define MOE_XPFSMALL 0
#endif
#ifndef MOE_FINE_TILES
#define MOE_FINE_TILES 1
#endif
#ifndef MOE_FINE_MASK
#define MOE_FINE_MASK 6  // extra widths: 1 = 96, 2 = 160, 4 = 192, 8 = 224 (3+ of them: ptxas C7512, wgmma serialized)
#endif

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
  // okc-kernels/B: keep each half's sign and map +-0 to 0 (the rebias alone drops the sign and turns 0 into 2^-15)
  const uint32_t r = ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
  const uint32_t nz = ((h2 & 0x00007FFFu) ? 0x0000FFFFu : 0u) | ((h2 & 0x7FFF0000u) ? 0xFFFF0000u : 0u);
  return (r & nz) | (h2 & 0x80008000u);
#else
  uint32_t r = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    uint32_t b = (s2 >> (8 * i)) & 0xFF;
    uint32_t e = (b >> 3) & 15, m = b & 7;
    float v = e ? __uint_as_float(((b & 0x7F) << 20) + (120u << 23)) : (float)m * 0.001953125f;
    v *= 6.646139978924579e+35f;  // 2^119
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    r |= (uint32_t)(*reinterpret_cast<uint16_t*>(&h)) << (16 * i);
  }
  return r;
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
// MOE_DQ7 (moe agent's layout, via the scout): 7 integer-pipe ops + 2 IMAD shifts per 8 weights. Two of the shifts
// become multiplies by 16 / 64 held in registers (m16 = 16 + opaque 0, m64 = 64 + opaque 0), which run on the FMA pipe
// as IMAD instead of on the half-rate integer pipe. Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
#ifndef MOE_DQ7
#define MOE_DQ7 1
#endif
DEVI uint32_t opaque_zero() {
  uint32_t z;
  asm volatile("mov.u32 %0, 0;" : "=r"(z));
  return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
#if MOE_DQ7
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
#else
  const uint32_t r0 = q & M;
  const uint32_t r1 = __funnelshift_r(q, q, 6) & M;
  const uint32_t r2 = __funnelshift_r(q, q, 10) & M;
  const uint32_t r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
// sm_80 reference MMA: one warp's 16 rows x N tokens, B fragments read straight from the swizzled tile.
template <int N>
DEVI void mma_sm80(float (&d)[128], const uint32_t (&a)[4], const uint8_t* xs, int j, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int jj = 0; jj < N / 8; ++jj) {
    const int tok = jj * 8 + g;
    const uint8_t* row = xs + tok * 128;
    uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t);
    uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[4 * jj]), "+f"(d[4 * jj + 1]), "+f"(d[4 * jj + 2]), "+f"(d[4 * jj + 3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}
#endif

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
#ifndef MOE_OPAQUE_MUL
#define MOE_OPAQUE_MUL 1
#endif

template <int N, bool GATED>
DEVI void consumer_tile(const Args& p, uint8_t* ring, uint32_t bars, int stride, int nst, int e, int row0,
                        int ntile, int* done = nullptr) {
  const uint32_t zz_ = opaque_zero(), m16 = 16u + zz_, m64 = 64u + zz_;  // opaque multipliers (IMAD shifts)
  const int ctid = threadIdx.x - 128;  // 0..255
  // warp-uniform by construction (shuffled from lane 0), so ptxas keeps the smem descriptor math on the uniform datapath
#ifndef MOE_UNIFORM_WG
#define MOE_UNIFORM_WG 0  // measured: no change in the MoE spans
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint64_t desc = desc_sw128(smem_u32(st));
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
      const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
      convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      wg_fence();
      wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
      wg_commit();
      wg_wait<1>();
#else
      mma_sm80<N>(acc, afrag[j & 1], st, j, lane);
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // steps 0-2 of this stage are complete: every wgmma reading the previous stage is done
    if (ks > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * prev_s); }
#else
    __syncwarp();
    if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * s);
#endif
    prev_s = s;
    if (++s == nst) { s = 0; ph ^= 1; }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<0>();
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
#endif
    for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      const int stride = (n * 128 + WBLK + 1023) & ~1023;
      int nst = ring_bytes / stride;
      nst = nst > MAX_STAGES ? MAX_STAGES : nst;
      if (threadIdx.x == 0) {
        for (int s = 0; s < nst; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          mbar_init(bars + 8 * s, 1);
#else
          mbar_init(bars + 8 * s, 128);
#endif
          mbar_init(bars + 8 * MAX_STAGES + 8 * s, 8 * REL_LANES);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
      }
      __syncthreads();
      const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
      const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
      const uint32_t xbytes = n * 128;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#else
      const int nchunk = (xbytes + WBLK) / 16;
      for (int ks = 0; ks < KS; ++ks) {
        const int s = ks % nst;
        const uint32_t ph = (ks / nst) & 1;
        mbar_wait(bars + 8 * MAX_STAGES + 8 * s, ph ^ 1);
        const uint32_t dst = smem_u32(ring + s * stride);
        for (int i = threadIdx.x; i < nchunk; i += 128) {
          const uint8_t* src = i * 16 < (int)xbytes ? xsrc + (size_t)ks * xbytes + i * 16
                                                    : wsrc + (size_t)ks * WBLK + (i * 16 - xbytes);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * s) : "memory");
      }
      asm volatile("cp.async.wait_all;" ::: "memory");
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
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
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
        case 96: consumer_tile<96, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 2
        case 160: consumer_tile<160, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 4
        case 192: consumer_tile<192, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 8
        case 224: consumer_tile<224, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#endif
        default: consumer_tile<256, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
      }
      __syncthreads();
      __syncthreads();
    }
  }
}

// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 43008;     // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
constexpr int NSLOT = 2;        // sm_80 testing: 163 KB of shared memory
#else
constexpr int NSLOT = 4;
#endif
constexpr int STG_BYTES = 45056; // epilogue staging

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N=256 1)
#ifndef MOE_KPS32
#define MOE_KPS32 4
#endif
#ifndef MOE_KPS64
#define MOE_KPS64 2
#endif
#ifndef MOE_KPS128
#define MOE_KPS128 2
#endif
#ifndef MOE_GROUP4_MAX
#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
#endif
// tile widths: 32, 64 (small: weight-conversion-bound), 96, 128 (two k-blocks a stage), 160..256 in steps of 32 (one
// k-block a stage; MOE_FINE_TILES: an expert's last tile is its remaining rows rounded up to 32, not to 128/256)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
#endif
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
DEVI void wait_staging_free(volatile long long* pubq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
#endif
}

// pubq (fused sm_90 kernel): instead of fencing and bumping `done` itself, the consumers hand the GEMM1 n-tile's
// completion to the producer warpgroup's publisher warp (smem queue at pubq = base + 256, published count at base + 240,
// consumer thread 0's running count at base + 244), so the next item's main loop does not wait for the store fence.
#ifndef MOE_CONS_FIRST
#define MOE_CONS_FIRST 0  // fused kernel: consumers at threads 0..255, producer + publisher warps at 256..319 (320
                          // threads: 200 registers for every thread at launch, no setmaxnreg)
#endif
#define MOE_CB (MOE_CONS_FIRST ? 0 : 128)  // first consumer thread
#define MOE_PB (MOE_CONS_FIRST ? 256 : 0)  // first producer thread
#define MOE_FUSED_THREADS (MOE_CONS_FIRST ? 320 : 384)
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
                        volatile long long* pubq = nullptr, int nreal = 256) {
#ifndef MOE_IMAD_MAXN
#define MOE_IMAD_MAXN 64  // IMAD shifts only for small token tiles (N=128 measured 2-3% slower with them)
#endif
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe
  const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
  const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - CB;
  // warp-uniform by construction (shuffled from lane 0), so ptxas keeps the smem descriptor math on the uniform datapath
#ifndef MOE_UNIFORM_WG
#define MOE_UNIFORM_WG 0  // measured: no change in the MoE spans
#endif
  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  // small token tiles: the wgmma is short, so one commit group carries a whole k-stage (4 x k16) and the next
  // stage's conversions overlap it (one group in flight, double-buffered A fragments)
#ifndef MOE_G4_96
#define MOE_G4_96 0  // 96-row tiles in the grouped path compile to wgmma serialization for the whole kernel (C7512)
#endif
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);
  // small token tiles: a commit group's MMAs are shorter than the wgmma latency, so consecutive groups accumulate into
  // two independent register sets (summed before the epilogue) instead of one dependency chain
#ifndef MOE_NACC2
#define MOE_NACC2 1
#endif
  // MOE_NACC2 = 0: one accumulator everywhere, so a row's sums do not depend on its tile size (bitwise-deterministic
  // outputs even though the router places rows with atomics)
  // MOE_NACC4 (tiles up to MOE_NACC4_MAXN tokens): the k16 steps of a group also alternate between two sets, so each
  // group is two short dependency chains instead of one of four (four accumulator sets in all)
#ifndef MOE_NACC4
#define MOE_NACC4 1
#endif
#ifndef MOE_NACC4_MAXN
#define MOE_NACC4_MAXN 32
#endif
  // MOE_TRI (N=32 tiles): three A-fragment buffers and three accumulator sets rotate with the k-block index, so a
  // k-block's conversion runs while the two previous k-blocks' MMA groups are in flight (wait<2> instead of wait<1>)
#ifndef MOE_TRI
#define MOE_TRI 0  // 13:50: C7511 (wgmma serialized, register pressure in the fused kernel) -> 15.5 vs 12.2 us per N=32 item
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define MOE_TRI_ARCH 1
#else
#define MOE_TRI_ARCH 0
#endif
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
#ifndef MOE_SMALL_WAIT
#define MOE_SMALL_WAIT 1
#endif
  constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;
#ifndef MOE_MMA32
#define MOE_MMA32 0  // N=32 tiles: mma.sync m16n8k16 per warp instead of wgmma, skipping the 8-token groups past the
                     // tile's real rows (tiles[].w): the tensor work follows the tokens, not the 32-row tile
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#endif
  } else {
#ifndef MOE_HOIST
#define MOE_HOIST 1  // per-stage descriptor base and weight/scale base pointers (constant per-k-block offsets)
#endif
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint64_t dbase = desc_sw128(smem_u32(st));
#endif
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
#ifdef MOE_DBG_NOLDS  // timing experiment only (wrong results): no per-k-block weight/scale loads inside a stage
        if (false) {
#else
        if (MOE_HOIST) {
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = MOE_HOIST ? dbase + (uint64_t)((kk * XB) >> 4) : desc_sw128(smem_u32(xs));
#endif
      if constexpr (GROUP4) {
#ifdef MOE_DBG_NOCONV  // timing experiment only (wrong results): A fragments from the codes without conversion
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          uint32_t* af = afrag[(DEEP ? kk : (kk & 1)) * 4 + j];
          af[0] = q; af[1] = q ^ sc.x; af[2] = q ^ sc.y; af[3] = q + 1;
        }
#else
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#ifdef MOE_DBG_NOLDS
          const uint32_t q = (j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w) ^ (uint32_t)(kk * 0x01010101);
#else
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
#endif
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
#ifdef MOE_DBG_CONSTSCALE  // timing experiment only (wrong results): no scale decode
          (void)sw;
          convert8(q, 0x77807780u + (uint32_t)(kk * 4 + j), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
#else
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
#endif
        }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#else
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_sm80<N>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], xs, j, lane);
#endif
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
#else
          mma_sm80<N>(acc, afrag[j & 1], xs, j, lane);
#endif
        }
      }
    }
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
    __syncwarp();
    if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * slot);
#endif
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  wg_wait<0>();
  rel_sync();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#else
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
#endif
    if (pubq) {  // fused sm_90: the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#else
#pragma unroll
      for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const int tl = 8 * jj + 2 * t + b;  // token within this half
          const int ai = 4 * (jj + half * 16) + b;
          __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
          r[c0] = __float2bfloat16_rn(acc[ai] * cs);
          r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
        }
      }
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      mbar_init(bars + 8 * s, 1);
#else
      mbar_init(bars + 8 * s, 128);
#endif
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#else
    int k = 0;
    uint32_t iph = 0;
    while (true) {
      mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
      if (threadIdx.x == 0) iring[k] = atomicAdd(p.counter, 1);
      named_bar_sync(3, 128);
      const int item = iring[k];
      named_bar_sync(3, 128);
      if (threadIdx.x == 0) mbar_arrive(ibar + 8 * k);
      if (item >= nitems) break;
      const int tile = item / p.NT, ntile = item - tile * p.NT;
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      const int kps = kps_for(n);
      const int xb = n * 128;
      const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
      const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
      for (int it = 0; it < KS / kps; ++it) {
        mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
        const uint32_t dst = smem_u32(ring + slot * SLOT);
        const int nx = kps * xb / 16, nw = kps * WBLK / 16;
        for (int i = threadIdx.x; i < nx + nw; i += 128) {
          const uint8_t* src = i < nx ? xsrc + (size_t)it * kps * xb + i * 16 : wsrc + (size_t)it * kps * WBLK + (i - nx) * 16;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * slot) : "memory");
        if (++slot == NSLOT) { slot = 0; ph ^= 1; }
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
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
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
        case 96: consumer_item<96>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 2
        case 160: consumer_item<160>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 4
        case 192: consumer_item<192>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 8
        case 224: consumer_item<224>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#endif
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

#ifndef MOE_FINE_NOINLINE
#define MOE_FINE_NOINLINE 0  // 1: the extra widths as separate functions -> ptxas C7510 (wgmma pipeline crossing a call): whole kernel serialized
#endif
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
#ifndef MOE_CIT
#define MOE_CIT 0  // combine in the tail (Oct 26: measured 2.5-3x slower than the combine kernel; TRICKS 5.16): compiled out
#endif
#ifndef CIT_BACKOFF_NS
#define CIT_BACKOFF_NS 500
#endif
#ifndef CIT_SPIN_NS
#define CIT_SPIN_NS 200000000ull  // 200 ms: a queue slot never written sets the error flag (fa.qctl[2]) instead of hanging
#endif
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
DEVI uint4 ldcg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void cit_combine_token(const FusedArgs& fa, int tok, const float (&g)[16], float (*red)[8], int ctid) {
  // routes in order k = 0..7 (compile-time indices: no local-memory arrays), one double-buffered block reduction each
  const int lane = ctid & 31, warp = ctid >> 5;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  int b = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int l = fa.lid[tok * 8 + k];
    if (l >= 0) {  // uniform across the CTA (one token)
      const int row = fa.rrow[tok * 8 + k];
      const float wt = fa.topw[tok * 8 + k];
      const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)row * 4096 + ctid * 16;
      const uint4 v0 = ldcg16(src), v1 = ldcg16(src + 8);
      const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
      const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
      float x[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
        x[2 * i] = f.x * g[2 * i]; x[2 * i + 1] = f.y * g[2 * i + 1];
        x[8 + 2 * i] = q.x * g[8 + 2 * i]; x[8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) red[b][warp] = ss;
      named_bar_sync(1, 256);  // (double buffer: a buffer is rewritten only after the next route's barrier)
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += red[b][w];
      const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wt;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += x[i] * sc;
      b ^= 1;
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
  uint4* dst = reinterpret_cast<uint4*>(fa.out + (size_t)tok * 4096 + ctid * 16);
  dst[0] = o0;
  dst[1] = o1;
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
#ifndef MOE_EARLY_INIT
#define MOE_EARLY_INIT 0  // 1: shared-memory barrier setup before the PDL wait (overlaps the gather's tail)
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      mbar_init(bars + 8 * s, 1);
#else
      mbar_init(bars + 8 * s, 128);
#endif
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();
  if constexpr (MOE_EARLY_INIT) pdl_enter();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (MOE_CONS_FIRST ? threadIdx.x >= 256 : threadIdx.x < 128) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#if MOE_ALLLANE_RELEASE  // every lane acquires the count itself, so its own entry and staging reads are ordered after it
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
#else
        if (lane == 0) asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);
#endif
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
#if MOE_ALLLANE_RELEASE  // every lane releases the staging buffer itself (same value), after its own reads
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
#endif
          int old = -1;
          if (lane == 0) {
#if !MOE_ALLLANE_RELEASE
            asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
#endif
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
#else
    int k = 0;
    uint32_t iph = 0;
    while (true) {
      mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
      if (threadIdx.x == 0) iring[k] = atomicAdd(fa.g1.counter, 1);
      named_bar_sync(3, 128);
      const int item = iring[k];
      named_bar_sync(3, 128);
      if (threadIdx.x == 0) mbar_arrive(ibar + 8 * k);
      if (item >= nitems) break;
      const bool second = item >= n1;
      const Args& p = second ? fa.g2 : fa.g1;
      const int it2 = second ? item - n1 : item;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      const int e = ti.x, row0 = ti.y, n = ti.z;
      if (second) {
        if (threadIdx.x == 0) {
          while (atomicAdd(fa.done + tile, 0) < fa.g1.NT) __nanosleep(64);
          __threadfence();
        }
        named_bar_sync(3, 128);
      }
      const int kps = kps_for(n);
      const int xb = n * 128;
      const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
      const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
      for (int it = 0; it < KS / kps; ++it) {
        mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
        const uint32_t dst = smem_u32(ring + slot * SLOT);
        const int nx = kps * xb / 16, nw = kps * WBLK / 16;
        for (int i = threadIdx.x; i < nx + nw; i += 128) {
          const uint8_t* src = i < nx ? xsrc + (size_t)it * kps * xb + i * 16 : wsrc + (size_t)it * kps * WBLK + (i - nx) * 16;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * slot) : "memory");
        if (++slot == NSLOT) { slot = 0; ph ^= 1; }
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
    int k = 0;
    uint32_t iph = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    volatile long long* pq = pubq;
#else
    volatile long long* pq = nullptr;
#endif
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read
      if (item >= nitems) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
#endif
#ifndef CIT_DBG_NOCOMBINE
#define CIT_DBG_NOCOMBINE 0  // timing experiment only: the per-item release path without the tail combine
#endif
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
#ifndef MOE_ONLY_SMALL  // experiment: a fused kernel with only the small-tile paths (registers for N <= 64 only)
        case 128: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
        case 96:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<96>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<96, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
#endif
#if MOE_FINE_MASK & 2
        case 160:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
#endif
#if MOE_FINE_MASK & 4
        case 192:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
#endif
#if MOE_FINE_MASK & 8
        case 224:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<224>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<224, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
#endif
#endif
        default: consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
#endif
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
// an expert's last (remainder) tile: 32 or 64 rows when it fits, else (MOE_FINE_TILES) the rows rounded up to 32
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
#if MOE_FINE_TILES
  if (!fine) return r <= 128 ? 128 : 256;
  if ((MOE_FINE_MASK & 1) && r <= 96) return 96;
  if (r <= 128) return 128;
  if ((MOE_FINE_MASK & 2) && r <= 160) return 160;
  if ((MOE_FINE_MASK & 4) && r <= 192) return 192;
  if ((MOE_FINE_MASK & 8) && r <= 224) return 224;
  return 256;
#else
  return r <= 128 ? 128 : 256;
#endif
}
#ifndef MOE_SPLIT_REM
#define MOE_SPLIT_REM 1
#endif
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
#ifndef MOE_GATHER_MINB
#define MOE_GATHER_MINB 1
#endif
#ifndef MOE_PADFILL_PARTS
#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)
#endif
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
#ifndef MOE_GATHER_GPRE
#define MOE_GATHER_GPRE 0  // 1: the norm weight (1 + w, a constant) is loaded before the PDL wait
#endif
#if MOE_GATHER_GPRE
  float4 gpre[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) gpre[i] = g1p4(gw + threadIdx.x * 16 + 4 * i);
#endif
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
#if MOE_GATHER_GPRE
    const float4 gg = gpre[i];
#else
    const float4 gg = g1p4(gw + tid * 16 + 4 * i);
#endif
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
#ifndef ROUTE_WARPS
#define ROUTE_WARPS 16  // v69: 16 measured +0.06% over 32
#endif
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
#ifndef ROUTE_REDUX
#define ROUTE_REDUX 1  // (Oct 26: bit-identical, route 7.6 -> 6.4 us at 753) 1: warp argmax by two REDUX reductions (max of order-preserving keys, then the lowest expert)
#endif
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bvv = bv[0];
      int be = lane;
#pragma unroll
      for (int j = 1; j < 8; ++j) {  // ascending expert index within the lane: strict > keeps the lowest on ties
        if (bv[j] > bvv) { bvv = bv[j]; be = lane + 32 * j; }
      }
#if ROUTE_REDUX
      {
        const uint32_t u = __float_as_uint(bvv);
        const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // unsigned order == float order
        const uint32_t mk = __reduce_max_sync(0xffffffffu, key);
        be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (uint32_t)be : 0xffffffffu);  // lowest expert on ties
      }
#else
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bvv, off);
        const int oe = __shfl_xor_sync(0xffffffffu, be, off);
        if (ov > bvv || (ov == bvv && oe < be)) { bvv = ov; be = oe; }
      }
#endif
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
#ifndef COMB_GROUP
#define COMB_GROUP 2
#endif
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


// okc-kernels/C 2026-10-31 C2: moe_gather_w (warp per token) replaces moe_gather_kernel in the prefill vjm path
// ---- okc-kernels/C 2026-10-31 gather_w: moe_gather_kernel with one warp per token (8 tokens per block) ----
// Same outputs (xt tile layout, rrow, pad fill, plan) and the same norm arithmetic per element (fp32 sum of squares of
// the BF16 row, rsqrt(mean + 1e-5), x * rr * (1 + w) rounded to BF16). Lane l of the warp holds 16-byte chunks
// i = 0..15 at row bytes 512 i + 16 l: stage 4 i + l / 8, chunk l % 8, so each load instruction reads 512 contiguous
// bytes and each store instruction fills four whole 128-byte stage segments of a route's tile row.
template <bool PLAN>
__global__ void __launch_bounds__(256) moe_gather_w(const __nv_bfloat16* __restrict__ p,
                                                    const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
                                                    const int* __restrict__ pos, const int* __restrict__ offsets_in,
                                                    const int* __restrict__ counts, uint8_t* __restrict__ xt,
                                                    int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,
                                                    int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,
                                                    int* __restrict__ rows_out = nullptr, int order = 0,
                                                    int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,
                                                    int* __restrict__ qtail = nullptr) {
  pdl_enter();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int fine = order >> 8;
  __shared__ int off_s[32];
  const int nbt = (T + 7) >> 3;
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
    __syncthreads();
    offsets = off_s;
  }
  if ((int)blockIdx.x >= nbt) {
    const int idx = blockIdx.x - nbt, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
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
  const int tok = blockIdx.x * 8 + warp;
  if (tok >= T) return;
  const uint8_t* src = reinterpret_cast<const uint8_t*>(p + (size_t)tok * 4096) + lane * 16;
  uint4 v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = *reinterpret_cast<const uint4*>(src + 512 * i);
  long long mrow = 0;
  int mn = 0, mlr = 0;
  if (lane < 8) {
    const int k = lane;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      mrow = (long long)row0 * 8192 + lr * 128;
      mn = n;
      mlr = lr;
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(h[q]);
      ss += f.x * f.x + f.y * f.y;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rr = rsqrtf(ss / 4096.f + 1e-5f);
  const uint8_t* gsrc = reinterpret_cast<const uint8_t*>(gw) + lane * 16;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint4 gq = *reinterpret_cast<const uint4*>(gsrc + 512 * i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gq);
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(h[q]), g2 = __bfloat1622float2(gh[q]);
      o[q] = bf162_u32(__floats2bfloat162_rn(f.x * rr * (1.f + g2.x), f.y * rr * (1.f + g2.y)));
    }
    v[i] = make_uint4(o[0], o[1], o[2], o[3]);
  }
  const int sub = lane >> 3, ch = lane & 7;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = __shfl_sync(0xffffffffu, mn, k);
    if (n == 0) continue;
    const int lr = __shfl_sync(0xffffffffu, mlr, k);
    const long long rb = __shfl_sync(0xffffffffu, mrow, k);
    uint8_t* rowp = xt + rb + (((ch ^ (lr & 7))) << 4);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int stg = 4 * i + sub;
      *reinterpret_cast<uint4*>(rowp + (size_t)stg * n * 128) = v[i];
    }
  }
}

}  // namespace okc_moe

// ---- okc-kernels/B: the host side builds FusedArgs/Args with ctypes (k_moe_fused's make_args, in Python): size check
// (members are 4- and 8-byte scalars and pointers in declaration order, so equal sizes mean equal offsets)
static_assert(sizeof(okc_moe::Args) == 80, "Args layout");
static_assert(sizeof(okc_moe::FusedArgs) == 272, "FusedArgs layout");
"""


@triton.jit
def _vjm_combine_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, H: tl.constexpr, PDL: tl.constexpr = False):
    offs = tl.arange(0, H)
    if _VJM_COMBINE_PW_EARLY:  # the norm weight is a constant: load it before waiting for the expert kernel
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    if not _VJM_COMBINE_PW_EARLY:
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)  # BF16 weight, applied as 1 + w
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):
        lid = tl.load(lid_ptr + t * 8 + k)
        if lid >= 0:
            row = tl.load(rrow_ptr + t * 8 + k)
            y = tl.load(y_ptr + row.to(tl.int64) * H + offs).to(tl.float32) * (tl.load(gs_ptr + lid) * pw)
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-8)
            acc += y * (rr * tl.load(w_ptr + t * 8 + k))
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


def _vjm_codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


# nibble slot i (the old layout's 4i..4i+3) -> bit positions of (m0, m1, m2, sign) in the 32-bit word (see convert8)
_VJM_CODE_POS = {3: (6, 7, 8, 15), 7: (22, 23, 24, 31), 2: (2, 3, 4, 11), 6: (18, 19, 20, 27),
             1: (28, 29, 30, 5), 5: (12, 13, 14, 21), 0: (0, 1, 26, 9), 4: (16, 17, 10, 25)}  # MOE_DQ7 layout


def _vjm_repack(w, sf, gated):
    """w: uint8 [E, N, 2048]; sf: e4m3 [E, N, 256] -> uint8 [E, N/128, _VJM_KS, _VJM_WBLK]."""
    E, N, _ = w.shape
    NT = N // 128
    dev = w.device
    if gated:
        nt = torch.arange(NT, device=dev).view(NT, 1, 1)
        q = torch.arange(8, device=dev).view(1, 8, 1)
        lr = torch.arange(16, device=dev).view(1, 1, 16)
        perm = torch.where(lr < 8, 64 * nt + 8 * q + lr, 4096 + 64 * nt + 8 * q + lr - 8).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    out = torch.empty((E, NT, _VJM_KS, _VJM_WBLK), dtype=torch.uint8, device=dev)
    sfu = sf.view(torch.uint8)
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)  # (half, hk, b) order below
    pos = torch.tensor([_VJM_CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev)  # [8, 4]
    for e in range(E):
        c = _vjm_codes(w[e][perm]).to(torch.int32)  # [N, 4096]
        # rows: [nt, wg, w, half, g]; k: [ks, j, hk, t, b]
        c = c.view(NT, 2, 4, 2, 8, _VJM_KS, 4, 2, 4, 2)
        # -> [nt, ks, wg, w, g, t, j, half, hk, b]
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(NT, _VJM_KS, 2, 4, 8, 4, 4, 8)
        # nibble index for (half, hk, b): i = 3 - (half + 2*hk) + 4*b; flattened order (half, hk, b):
        # (0,0,0)->3 (0,0,1)->7 (0,1,0)->1 (0,1,1)->5 (1,0,0)->2 (1,0,1)->6 (1,1,0)->0 (1,1,1)->4
        # bit layout read by convert8 (rotate + mask per register): code bit b of the code in nibble slot i goes to
        # bit _VJM_CODE_POS[i][b] (b: m0, m1, m2, sign)
        cb = (c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)) & 1  # [..., 8, 4]
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        out[e, :, :, :4096] = wbytes.reshape(NT, _VJM_KS, 4096)
        s = sfu[e][perm].view(NT, 2, 4, 2, 8, _VJM_KS, 4)  # rows [nt, wg, w, half, g]; cols [ks, j]
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(NT, _VJM_KS, 512)  # [nt, ks, wg, w, g, j, half]
        out[e, :, :, 4096:] = s
    return out


class _VjmArgs(_vjm_ct.Structure):  # okc_moe::Args
    _fields_ = [("wrep", _vjm_ct.c_void_p), ("xt", _vjm_ct.c_void_p), ("tiles", _vjm_ct.c_void_p),
                ("ntiles", _vjm_ct.c_void_p), ("gscale", _vjm_ct.c_void_p), ("out", _vjm_ct.c_void_p),
                ("NT", _vjm_ct.c_int), ("smem_bytes", _vjm_ct.c_int), ("counter", _vjm_ct.c_void_p),
                ("flags", _vjm_ct.c_int), ("mul16", _vjm_ct.c_uint32), ("mul64", _vjm_ct.c_uint32)]


class _VjmFusedArgs(_vjm_ct.Structure):  # okc_moe::FusedArgs
    _fields_ = [("g1", _VjmArgs), ("g2", _VjmArgs), ("done", _vjm_ct.c_void_p), ("dbg", _vjm_ct.c_void_p),
                ("flags", _vjm_ct.c_int), ("cit", _vjm_ct.c_void_p), ("qctl", _vjm_ct.c_void_p),
                ("tok_left", _vjm_ct.c_void_p), ("cq", _vjm_ct.c_void_p), ("row_tok", _vjm_ct.c_void_p),
                ("rrow", _vjm_ct.c_void_p), ("lid", _vjm_ct.c_void_p), ("topw", _vjm_ct.c_void_p),
                ("pw", _vjm_ct.c_void_p), ("out", _vjm_ct.c_void_p), ("T", _vjm_ct.c_int)]


assert _vjm_ct.sizeof(_VjmArgs) == 80 and _vjm_ct.sizeof(_VjmFusedArgs) == 272


def _vjm_make_args(wrep, xt, tiles, ntiles, gscale, out, NT, smem, counter, flags):
    """Their make_args (a.flags = flags as k_moe_fused sets it; mul16/mul64 = 16/64 from the host)."""
    return _VjmArgs(wrep, xt, tiles, ntiles, gscale, out, NT, smem, counter, flags, 16, 64)


_VJM_MOD = {}


def _vjm_nvrtc_include():
    """The CUDA toolkit include directory holding cuda_bf16.h (NVRTC has no default search path here)."""
    import glob
    import os
    roots = []
    try:
        from torch.utils.cpp_extension import CUDA_HOME
        roots.append(CUDA_HOME)
    except Exception:  # noqa: BLE001
        pass
    roots += [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"]
    for r in roots:
        if r and os.path.isfile(os.path.join(r, "include", "cuda_bf16.h")):
            return os.path.join(r, "include")
    for d in sorted(glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "*", "include"))):
        if os.path.isfile(os.path.join(d, "cuda_bf16.h")):
            return d
    raise RuntimeError("vjm: cuda_bf16.h not found for the NVRTC build")


def _vjm_module(didx, fast_scales):
    """NVRTC build of the MoE kernels (their nvcc flags: -O3 sm_90a c++20 --use_fast_math); fast_scales False builds
    their exact E4M3 scale decode (MOE_FAST_SCALE 0)."""
    key = (didx, bool(fast_scales))
    m = _VJM_MOD.get(key)
    if m is None:
        src = ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + _VJM_CUDA_SRC
        opts = ("--std=c++20", "--gpu-architecture=sm_90a", "--use_fast_math", "-I" + _vjm_nvrtc_include())
        cubin, mapping = _cc.compile_using_nvrtc(src, options=opts, name_expressions=list(_VJM_NAMES))
        with cupy.cuda.Device(didx):
            mod = _cf.Module()
            mod.load(cubin)
            fns = {k: mod.get_function(mapping[n]) for k, n in zip(("route", "gather", "fused"), _VJM_NAMES)}
            err, = cu.cuFuncSetAttribute(cu.CUfunction(fns["fused"].ptr),
                                         cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _VJM_SMEM)
            assert err == cu.CUresult.CUDA_SUCCESS, err
        m = (mod, fns)
        _VJM_MOD[key] = m
    return m[1]


def _vjm_launch(fn, grid, block, smem, sp, vals, pdl=False):
    """pdl: launch with programmatic stream serialization (their okc_launch with OKC_PDL); the ported kernels call
    griddepcontrol.wait (pdl_enter) before touching global memory."""
    params = (_vjm_ct.c_void_p * len(vals))(*[_vjm_ct.addressof(v) for v in vals])
    if pdl:
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(sp)
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [at]
        cfg.numAttrs = 1
        err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), _vjm_ct.addressof(params), 0)
    else:
        err, = cu.cuLaunchKernel(cu.CUfunction(fn.ptr), grid, 1, 1, block, 1, 1, smem, cu.CUstream(sp),
                                 _vjm_ct.addressof(params), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"vjm cuLaunchKernel failed: {err}")


def _vjm_p(t):
    return _vjm_ct.c_void_p(t.data_ptr())


def _vjm_prepare(weights, state):
    dev = weights["w13"].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    t0 = _vjm_time.time()
    # their prepare: the fast block-scale decode is exact only for positive normal E4M3 scales (bytes 0x08..0x7E: no
    # zero, subnormal, negative or NaN encodings); otherwise build the exact decode
    fast = all(bool(((weights[k].view(torch.uint8) >= 0x08) & (weights[k].view(torch.uint8) <= 0x7E)).all())
               for k in ("w13_sf", "w2_sf"))
    _vjm_module(didx, fast)
    t1 = _vjm_time.time()
    st = {"fast_scales": fast,
          "w13r": _vjm_repack(weights["w13"], weights["w13_sf"], True),
          "w2r": _vjm_repack(weights["w2"], weights["w2_sf"], False),
          "w13_gs": weights["w13_gs"].float().contiguous(), "w2_gs": weights["w2_gs"].float().contiguous(),
          "bias": weights["router_bias"].float().contiguous(),
          "g_pre": weights["pre_expert_norm"].contiguous(), "g_post": weights["post_expert_norm"].contiguous(),
          "ones32": torch.ones(LOCAL_EXPERTS, dtype=torch.float32, device=dev),
          "nsm": torch.cuda.get_device_properties(dev).multi_processor_count, "didx": didx}
    torch.cuda.synchronize()
    t2 = _vjm_time.time()
    info = {"compile_s": round(t1 - t0, 1), "repack_s": round(t2 - t1, 1), "fast_scales": fast, "min_t": _VJM_MIN_T,
            "pdl": _VJM_PDL}
    if "moe_wg" in state and "xs_norm_w" in state:
        err, routes, finite = _vjm_selftest(st, state)
        info.update(selftest_rel_l2_vs_own_moe=round(err, 5), selftest_routes=routes, selftest_s=round(_vjm_time.time() - t2, 1))
        if not (finite and routes > 0 and err < 0.03):  # (expected ~0.007: different bf16 roundings of the same math)
            raise RuntimeError(f"vjm self-test failed: {info} finite={finite}")
    print("okc-kernels/B vjm_moe", _vjm_json.dumps(info), flush=True)
    return st


def _vjm_selftest(st, state, T=2048):
    """One synthetic T-token MoE through the port (their route kernel on random logits with graded hot experts, gather+plan,
    fused k1+k2, combine) and through our MoE (_b_route_plan + _b_route_gemm) on the same routing: (relative L2
    difference, local routes, port output finite)."""
    dev = st["w13r"].device
    fns = _vjm_module(st["didx"], st["fast_scales"])
    gen = torch.Generator(device=dev).manual_seed(20261028)
    x = (torch.randn((T, D_EXPERT), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    logits = torch.randn((T, 2 * N_EXPERTS), device=dev, generator=gen) * 4.0
    for e, boost in ((0, 14.0), (1, 11.0), (2, 4.0), (3, 2.5)):  # full 256-row tiles and remainder tiles of all widths
        logits[:, e] += boost
    ls = torch.zeros((1,), dtype=torch.int32, device=dev)
    zb = torch.zeros((LOCAL_EXPERTS + 1 + T * TOP_K // 32 + 64,), dtype=torch.int32, device=dev)
    ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    topw = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
    lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    null = _vjm_ct.c_void_p(0)
    _vjm_launch(fns["route"], (T + _VJM_ROUTE_WARPS - 1) // _VJM_ROUTE_WARPS, _VJM_ROUTE_WARPS * 32, 0,
                torch.cuda.current_stream(dev).cuda_stream,
                [_vjm_p(logits), _vjm_p(st["bias"]), _vjm_p(ls), _vjm_p(ids), _vjm_p(topw), _vjm_p(lid), _vjm_p(pos),
                 _vjm_p(zb), _vjm_ct.c_int(T), null, null])
    port = _vjm_experts(x, lid, pos, topw, zb, st, fns)
    plan = _b_route_plan((ids.long() % N_EXPERTS).to(torch.int32), topw, state)  # local_start 0
    ours = _b_route_gemm(x, plan, state, (state["xs_norm_w"], RMS_EPS))
    torch.cuda.synchronize()
    err = float((port.float() - ours.float()).norm() / ours.float().norm().clamp_min(1e-30))
    return err, int((lid >= 0).sum()), bool(torch.isfinite(port).all())


def _vjm_moe_block(ffn_input, data, state, vjm):
    """The MoE block for tokens >= _VJM_MIN_T: (expert_output bf16 [T, 4096], topk_ids int32 [T, 8]).
    Side stream: router logits [T, 512] (hi | lo, our GEMM) -> zero counters -> moe_route_kernel (top-8 ids/weights,
    local ids, per-expert row positions). Main: pooler GEMM -> _vjm_experts."""
    T = ffn_input.shape[0]
    dev = ffn_input.device
    fns = _vjm_module(vjm["didx"], vjm["fast_scales"])
    maxtiles = T * TOP_K // 32 + 64
    i32 = torch.int32
    zb = torch.empty((LOCAL_EXPERTS + 1 + maxtiles,), dtype=i32, device=dev)  # counts | work counter | tile done
    ids = torch.empty((T, TOP_K), dtype=i32, device=dev)
    topw = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
    lid = torch.empty((T, TOP_K), dtype=i32, device=dev)
    pos = torch.empty((T, TOP_K), dtype=i32, device=dev)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    with torch.cuda.stream(side_stream):
        logits = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)  # [T, 512]: hi | lo halves
        zb.zero_()
        null = _vjm_ct.c_void_p(0)
        _vjm_launch(fns["route"], (T + _VJM_ROUTE_WARPS - 1) // _VJM_ROUTE_WARPS, _VJM_ROUTE_WARPS * 32, 0,
                    side_stream.cuda_stream,
                    [_vjm_p(logits), _vjm_p(vjm["bias"]), _vjm_p(data["local_start"]), _vjm_p(ids), _vjm_p(topw),
                     _vjm_p(lid), _vjm_p(pos), _vjm_p(zb), _vjm_ct.c_int(T), null, null])
    expert_input = _lt_gemm("pooler", ffn_input, state["dense"]).contiguous()
    main_stream.wait_stream(side_stream)
    return _vjm_experts(expert_input, lid, pos, topw, zb, vjm, fns), ids


def _vjm_experts(p, lid, pos, topw, zb, vjm, fns):
    """Their _moe_forward ("fused", order 1, FINE) + combine on the current stream: p = pooler output [T, 4096] bf16;
    lid/pos [T, 8] (local expert or -1, row within the expert); zb = counts [32] | work counter | tile done (zeroed)."""
    T = p.shape[0]
    dev = p.device
    maxrows = T * TOP_K + LOCAL_EXPERTS * 256
    maxtiles = T * TOP_K // 32 + 64
    fine = 1 if T >= _VJM_FINE_MIN_T else 0
    assert fine == 1 and zb.numel() == LOCAL_EXPERTS + 1 + maxtiles
    i32, bf16 = torch.int32, torch.bfloat16
    sp = torch.cuda.current_stream(dev).cuda_stream
    offsets = torch.empty((LOCAL_EXPERTS,), dtype=i32, device=dev)
    rows = torch.empty((LOCAL_EXPERTS,), dtype=i32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=i32, device=dev)
    ntiles = torch.empty((1,), dtype=i32, device=dev)
    xt = torch.empty((maxrows, D_EXPERT), dtype=bf16, device=dev)
    rrow = torch.empty((T, TOP_K), dtype=i32, device=dev)
    null = _vjm_ct.c_void_p(0)
    order = 1 | (fine << 8)  # their MOE_ORDER (1: biggest tiles first) | FINE bit
    _vjm_launch(fns["gather"], (T + 7) // 8 + _VJM_PADFILL_BLOCKS, 256, 0, sp,  # C2: moe_gather_w, 8 tokens per block
                [_vjm_p(p), _vjm_p(vjm["g_pre"]), _vjm_p(lid), _vjm_p(pos), null, _vjm_p(zb), _vjm_p(xt),
                 _vjm_p(rrow), _vjm_ct.c_int(T), _vjm_p(offsets), _vjm_p(tiles), _vjm_p(ntiles), _vjm_p(rows),
                 _vjm_ct.c_int(order), null, null, null])
    inter = torch.empty((maxrows, D_EXPERT), dtype=bf16, device=dev)
    y = torch.empty((maxrows, D_EXPERT), dtype=bf16, device=dev)
    flags = fine << 8
    ctr = zb.data_ptr() + 4 * LOCAL_EXPERTS
    fa = _VjmFusedArgs()
    fa.g1 = _vjm_make_args(vjm["w13r"].data_ptr(), xt.data_ptr(), tiles.data_ptr(), ntiles.data_ptr(), vjm["w13_gs"].data_ptr(),
                           inter.data_ptr(), 64, _VJM_SMEM, ctr, flags)
    fa.g2 = _vjm_make_args(vjm["w2r"].data_ptr(), inter.data_ptr(), tiles.data_ptr(), ntiles.data_ptr(), vjm["w2_gs"].data_ptr(),
                           y.data_ptr(), 32, _VJM_SMEM, ctr, flags)
    fa.done = ctr + 4
    fa.dbg = None
    fa.flags = flags
    fa.cit = fa.qctl = fa.tok_left = fa.cq = fa.row_tok = None
    fa.rrow, fa.lid, fa.topw = rrow.data_ptr(), lid.data_ptr(), topw.data_ptr()
    fa.pw, fa.out, fa.T = vjm["g_post"].data_ptr(), None, T
    _vjm_launch(fns["fused"], vjm["nsm"], 384, _VJM_SMEM, sp, [fa], pdl=_VJM_PDL)
    moe = torch.empty((T, D_EXPERT), dtype=bf16, device=dev)
    _vjm_combine_kernel[(T,)](y, rrow, lid, topw, vjm["ones32"], vjm["g_post"], moe, H=D_EXPERT, num_warps=8)
    return moe


_VJM_PREV_PREPARE = prepare


def prepare(weights):
    state = _VJM_PREV_PREPARE(weights)
    try:
        state["vjm"] = _vjm_prepare(weights, state)
    except Exception as exc:  # keep our MoE at every token count
        print("okc-kernels/B: vjm MoE port unavailable, own MoE kept:", type(exc).__name__, str(exc)[:600], flush=True)
    torch.cuda.synchronize()
    return state


# ======================================================================
# okc-kernels/C 2026-10-31 C1: kfz (the fused NVFP4 MoE below 2048 tokens) streams each item's weight codes and scales
# as one contiguous block per ring stage (1D cp.async.bulk of 9216 / 18432 B, L2 evict_first) instead of 2D TMA boxes
# made of 512 B / 64 B pieces 32 KB / 4 KB apart. Lossless re-layout of the same repacked bytes, done in prepare();
# the shared-memory stage contents and all kernel arithmetic are unchanged except the k2b scale offset.
# ======================================================================
_C1_HELPER = r"""
#ifndef C1_EVF
#define C1_EVF 0   /* PROBE1/2 H200: evict_first loses 2.5% at T3012, noEVF best at T753 */
#endif
__device__ __forceinline__ void c1_bulk(unsigned int dst, const void* src, unsigned int bytes, unsigned int bar) {
#if C1_EVF
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
"""


def _c1_patch_src(src):
    i_ii = src.index('__device__ __forceinline__ void issue_item')
    i_tp = src.rfind('template <int MODE>', 0, i_ii)
    i_pf = src.index('__device__ __forceinline__ void producer_fz')
    seg = src[i_tp:i_pf]
    old_k2b = ("            tma_3d(c.tmW, st + 8192 + kb * 8192, full0 + stage * 8, 0, 2 * kc + kb, (int)tb);\n"
               "            tma_3d(c.tmS, st + 24576 + kb * 1024, full0 + stage * 8, 0, 2 * kc + kb, (int)tb);\n"
               "          }\n")
    new_k2b = ("          }\n"
               "          c1_bulk(st + 8192, (const char*)c.Wr + ((unsigned long long)(tb >> 4) * 64ull"
               " + (unsigned long long)(2 * kc)) * 9216ull, 18432u, full0 + stage * 8);\n")
    assert seg.count(old_k2b) == 1
    seg = seg.replace(old_k2b, new_k2b)
    old_1 = ("          tma_3d(c.tmW, st + 16384, full0 + stage * 8, 0, kc, (int)tb);\n"
             "          tma_3d(c.tmS, st + 16384 + 8192, full0 + stage * 8, 0, kc, (int)tb);\n")
    new_1 = ("          c1_bulk(st + 16384, (const char*)c.Wr + ((unsigned long long)(tb >> 4) * 64ull"
             " + (unsigned long long)kc) * 9216ull, 9216u, full0 + stage * 8);\n")
    assert seg.count(old_1) == 1
    seg = seg.replace(old_1, new_1)
    src = src[:i_tp] + _C1_HELPER + seg + src[i_pf:]
    i_cf = src.index('__device__ __forceinline__ void consume_tile_fz')
    i_rn = src.index('__device__ __forceinline__ void run(', i_cf)
    seg = src[i_cf:i_rn]
    old_c = ("    const u32 wst = KPS == 2 ? stg + 8192 + kb * 8192 : stg + 16384;\n"
             "    const u32 sst = KPS == 2 ? stg + 24576 + kb * 1024 : stg + 16384 + 8192;\n")
    new_c = ("    const u32 wst = KPS == 2 ? stg + 8192 + kb * 9216 : stg + 16384;\n"
             "    const u32 sst = wst + 8192;\n")
    assert seg.count(old_c) == 1
    seg = seg.replace(old_c, new_c)
    return src[:i_cf] + seg + src[i_rn:]


_wg_SRC = _c1_patch_src(_wg_SRC)


def _c1_contig(w, s):
    """[E, T, 64, 512 B codes] + [E, T, 64, 64 B scales] (T = 16-row tiles) -> [E, T/16, 64, 9216 B]: per 256-row item and
    k-block, the 16 tiles' codes then their scales (the order the stage holds them in)."""
    E, T = w.shape[0], w.shape[1]
    J = T // 16
    wb = w.contiguous().view(torch.uint8).view(E, J, 16, 64, 512).permute(0, 1, 3, 2, 4).reshape(E, J, 64, 8192)
    sb = s.contiguous().view(torch.uint8).view(E, J, 16, 64, 64).permute(0, 1, 3, 2, 4).reshape(E, J, 64, 1024)
    return torch.cat((wb, sb), dim=-1).contiguous()


def _c1_buf(st, name):
    """the contiguous kfz stream of st's weights, built on first use (prepare-time self-tests run kfz before C1's
    prepare wrapper has built it; graph-captured calls always find it built)."""
    b = st.get(name + '_c')
    if b is None:
        b = _c1_contig(st[name + '_w'], st[name + '_s'])
        st[name + '_c'] = b
    return b


_c1_prev_prepare = prepare


def prepare(weights):
    state = _c1_prev_prepare(weights)
    mw = state.get("moe_wg")
    if mw is not None:
        st = mw['_sdn'] if '_sdn' in mw else mw
        for name in ('w13', 'w2'):
            mw[name + '_c'] = _c1_buf(st, name)
        torch.cuda.synchronize()
    return state


# ======================================================================================================================
# B big1 2026-10-31 (w-B/big1/build_k1f2.py --fix PPUB+PACKF+PW; port of B's w-B/k1gap 10-28 fixes): kfz (fused NVFP4 MoE,
# T < 2048) with the k1 done publish moved to the producer thread (PPUB v2), packed bf16x2 epilogue conversions
# (PACKF), pre-wave queue order (PW). Applied to the final _wg_SRC after every other patch; outputs bit-identical.
# ======================================================================================================================
def _k1f2_patch_src(src, fix):
    PK_HDR = '\n__device__ __forceinline__ u32 cvt_bf16x2_(float hi, float lo) {   // B k1f: both halves rounded exactly like f2bf\n  u32 d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }\n'
    PK1_OLD = '#pragma unroll\n      for (int jj = 0; jj < TN / 8; ++jj) {\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const int rl = 8 * jj + 2 * t + qq;\n          const float gt = bf2f(f2bf(ac[4 * jj + qq] * sc)), up = bf2f(f2bf(ac[4 * jj + 2 + qq] * sc));\n          *(u16*)(sa + rl * 128 + ((lw ^ (rl & 7)) << 4) + g * 2) = (u16)f2bf(silu(gt) * up);\n        }\n      }\n'
    PK1_NEW = '#pragma unroll\n      for (int jj = 0; jj < TN / 8; ++jj) {\n        float o_[2];\n#pragma unroll\n        for (int qq = 0; qq < 2; ++qq) {\n          const u32 gu = cvt_bf16x2_(ac[4 * jj + 2 + qq] * sc, ac[4 * jj + qq] * sc);   // B k1f: hi = up, lo = gate\n          const float gt = __uint_as_float(gu << 16), up = __uint_as_float(gu & 0xffff0000u);\n          o_[qq] = silu(gt) * up;\n        }\n        const u32 ob = cvt_bf16x2_(o_[1], o_[0]);\n        const int rl0 = 8 * jj + 2 * t, rl1 = rl0 + 1;\n        *(u16*)(sa + rl0 * 128 + ((lw ^ (rl0 & 7)) << 4) + g * 2) = (u16)(ob & 0xffffu);\n        *(u16*)(sa + rl1 * 128 + ((lw ^ (rl1 & 7)) << 4) + g * 2) = (u16)(ob >> 16);\n      }\n'
    PK2_OLD = '          const u32 yb0 = f2bf(ac[4 * jj + qq] * sc), yb1 = f2bf(ac[4 * jj + 2 + qq] * sc);\n'
    PK2_NEW = '          const u32 yb_ = cvt_bf16x2_(ac[4 * jj + 2 + qq] * sc, ac[4 * jj + qq] * sc);   // B k1f: one F2FP for both\n          const u32 yb0 = yb_ & 0xffffu, yb1 = yb_ >> 16;\n'
    PW_FETCH = "\n// B k1f: pre-wave. The first 2h hand-outs of the fused queue alternate the front (largest experts' TN128 tiles) and the\n// back (smallest tiles) of the k1 item list, so the first wave mixes ~46-us and ~20-us items and the SMs leave the\n// synchronised start (no all-SM epilogue/store/fence storm, no second synchronised TN128 wave); afterwards the original\n// order (big first, small last: short k1 and k2 tails). Item ids, outputs and done counters are unchanged.\n__device__ __forceinline__ int prewave_(int q, int t1, int h) {\n  h = min(h, t1 >> 1);\n  if (q < 2 * h) return (q & 1) ? t1 - 1 - (q >> 1) : (q >> 1);\n  return q < t1 ? q - h : q;\n}\n"
    PP_HDR = '\n// B k1f: k1 done publish by the producer. The consumer WGs only arrive on a per-WG mbarrier after their epilogue\'s\n// final named barrier (release.cta); producer thread 0 waits for both WGs (acquire.cta), then fence.acq_rel.gpu and\n// one atomicAdd of 2 to the tile\'s done counter (target unchanged: 64 = 32 items x 2). It does so where it would block\n// anyway: before the empty-slot wait of the next item\'s stage NS (which the consumers free only after that epilogue),\n// before a k2 item\'s dependency wait, and before exiting. The fence latency leaves the wgmma critical path.\n// (pend/pubph are tracked by every producer thread but only thread 0 waits, fences and adds: its state is the one used)\n__device__ __forceinline__ void pub_flush_(int& pend, int* done, u32 pubb, u32& pubph, int p) {\n  if (p == 0) {\n    mbar_wait(pubb, pubph); mbar_wait(pubb + 8, pubph);\n    asm volatile("fence.acq_rel.gpu;" ::: "memory");\n    atomicAdd(done + pend / 32, 2);\n  }\n  pubph ^= 1; pend = -1;\n}\n'
    PP_CONS_OLD = '      if (first && (threadIdx.x & 127) == 0) {\n        // this warpgroup\'s inter stores of the item are all issued (epilogue\'s final named barrier): publish them\n        asm volatile("fence.acq_rel.gpu;" ::: "memory");\n        atomicAdd(done + item / 32, 1);\n      }\n'
    PP_CONS_NEW = '      if (first && (threadIdx.x & 127) == 0) mbar_arrive(bars + NS * 16 + 16 + 8 * (threadIdx.x >> 7));   // B k1f: producer publishes\n'
    ORDER = ['PPUB', 'PW', 'PACKF']
    def rep(s, old, new, count=1):
        n = s.count(old)
        assert n == count, ('anchor count', n, 'expected', count, old[:160])
        return s.replace(old, new)
    def t_ppub(s):
        s = rep(s, "// MODE 1: B = gathered x rows (row_tok), weights w13 (512 tiles/expert), out inter\n",
                PP_HDR + "// MODE 1: B = gathered x rows (row_tok), weights w13 (512 tiles/expert), out inter\n")
        s = rep(s, "__device__ __forceinline__ void issue_item(const Ctx& c, const Meta& m, u32& stage, u32& phase) {",
                "__device__ __forceinline__ void issue_item(const Ctx& c, const Meta& m, u32& stage, u32& phase,\n"
                "    int& pend_, int* done_, u32 pubb_, u32& pubph_) {")
        i0 = s.index("void issue_item(")
        w = "      mbar_wait(empty0 + stage * 8, phase ^ 1);\n"
        i = s.index(w, i0)
        assert i < s.index("void producer_fz(")   # the wait inside issue_item itself
        s = s[:i] + "      if (kc == NS && pend_ >= 0) pub_flush_(pend_, done_, pubb_, pubph_, p);   // B k1f\n" + s[i:]
        s = rep(s, "__device__ __forceinline__ void producer_fz(const Ctx& c1, const int total2, const int* done,",
                "__device__ __forceinline__ void producer_fz(const Ctx& c1, const int total2, int* done,")
        s = rep(s, "  const int total = c1.total + total2;\n",
                "  const int total = c1.total + total2;\n  int pend_ = -1; u32 pubph_ = 0; const u32 pubb_ = c1.bars + NS * 16 + 16;   // B k1f\n")
        s = rep(s, "    if (item >= total) break;  // publish the same termination ID to consumers\n    work_phase ^= 1;\n    if (item < c1.total) {\n",
                "    if (item >= total) { if (pend_ >= 0) pub_flush_(pend_, done, pubb_, pubph_, p); break; }  // publish the same termination ID to consumers\n"
                "    work_phase ^= 1;\n    if (item < c1.total) {\n")
        s = rep(s, "      issue_item<1>(c1, m, stage, phase);\n", "      issue_item<1>(c1, m, stage, phase, pend_, done, pubb_, pubph_);\n      pend_ = item;\n")
        s = rep(s, "      const Meta m = mkm<2>(c2, it2);\n      if (p == 0) {\n",
                "      const Meta m = mkm<2>(c2, it2);\n      if (p == 0) {\n"
                "        { int v0_; asm volatile(\"ld.acquire.gpu.global.b32 %0, [%1];\" : \"=r\"(v0_) : \"l\"(done + it2 / 16) : \"memory\");\n"
                "          if (v0_ < 64 && pend_ >= 0) pub_flush_(pend_, done, pubb_, pubph_, p); }   // B k1f\n")
        s = rep(s, "      issue_item<2>(c2, m, stage, phase);\n", "      issue_item<2>(c2, m, stage, phase, pend_, done, pubb_, pubph_);\n")
        s = rep(s, PP_CONS_OLD, PP_CONS_NEW)
        ini = "    mbar_init(bars + NS * 16 + 8, 8);   // one acknowledgement per consumer warp\n"
        assert s.count(ini) == 2
        j = s.index(ini, s.index("void run_fz("))
        s = s[:j] + ini + "    mbar_init(bars + NS * 16 + 16, 1); mbar_init(bars + NS * 16 + 24, 1);   // B k1f: per-WG k1 publish requests\n" + s[j + len(ini):]
        return s
    def t_packf(s):
        """every SiLU / y conversion block of the FUSED kernel (from the first consume_tile_fz definition on; the plain k1/k2
        kernels' consume_tile comes before it and keeps its epilogue). Tolerates extra fused consume functions."""
        s = rep(s, "struct Meta {", PK_HDR + "struct Meta {")
        i0 = s.index("void consume_tile_fz(")
        for old, new in ((PK1_OLD, PK1_NEW), (PK2_OLD, PK2_NEW)):
            head, tail = s[:i0], s[i0:]
            n = tail.count(old)
            assert n >= 1, ('PACKF: no fused epilogue block found', old[:120])
            s = head + tail.replace(old, new)
        return s
    def t_prewave(s, hexpr="(int)(gridDim.x >> 1)"):
        s = rep(s, "#define FZ_C2(cc, base_)", PW_FETCH + "#define FZ_C2(cc, base_)")
        s = rep(s, "  const int total = c1.total + total2;\n", "  const int total = c1.total + total2;\n  const int pwh_ = %s;\n" % hexpr)
        s = rep(s, "    if (p == 0) *c1.work_item = atomicAdd(c1.queue, 1);\n",
                "    if (p == 0) *c1.work_item = prewave_(atomicAdd(c1.queue, 1), c1.total, pwh_);\n")
        return s
    T = {'PPUB': t_ppub, 'PW': t_prewave, 'PACKF': t_packf}
    for name in sorted(fix.split('+'), key=ORDER.index):
        src = T[name](src)
    return src


_wg_SRC = _k1f2_patch_src(_wg_SRC, 'PPUB+PACKF+PW')


# ======================================================================
# Worker B 2026-10-28 (w-B/bndbw): the boundary-recompute pair with more bytes in flight (own NVRTC kernels).
#   bbw_attn / bbw_ffn: the same per-thread arithmetic as bnd_attn / bnd_ffn above (thread t of 512 owns the 8-element
#   vectors t and t + 512 of a row, identical instruction sequence, identical reduction tree), so the outputs are
#   bit-identical. Only data movement / scheduling differ:
#     - persistent grid (one 512-thread CTA per SM, rows b, b + G, b + 2G, ...),
#     - each row's inputs arrive by cp.async.bulk (TMA 1D bulk copies, one per tensor row) into a ring of BBW_SA /
#       BBW_SF shared-memory stages completed through mbarriers; a stage is refilled with the row S ahead right after
#       the first block reduction (all its reads are done there), so S - 1 rows per SM stay in flight while one row is
#       computed,
#     - the per-channel parameters (alpha, beta, norm weights) are loaded once per thread (registers, or the thread's
#       own shared-memory slots) instead of once per row through L1.
# This block is appended after the bnd block and reuses its device helpers (_BND_SRC).
# ======================================================================
_BBW_EXTRA_SRC = r"""
typedef unsigned long long u64;
#ifndef BBW_SA
#define BBW_SA 4
#endif
#ifndef BBW_SF
#define BBW_SF 3
#endif
#ifndef BBW_HINT
#define BBW_HINT 0
#endif
#ifndef BBW_FA2S
#define BBW_FA2S 0
#endif
#ifndef BBW_FWS
#define BBW_FWS 1
#endif
#ifndef BBW_AWS
#define BBW_AWS 0
#endif
#ifndef BBW_CHUNK  // TMA: rows split into BBW_CHUNK interleaved pieces per tensor (1: one bulk copy per tensor row)
#define BBW_CHUNK 1
#endif
#ifndef BBW_TS     // 1: outputs staged in smem and written by cp.async.bulk (TMA) stores
#define BBW_TS 0
#endif
#ifndef BBW_CPA   // 1: each thread cp.async's its own 16-byte pieces (thread-major stage layout, no mbarriers)
#define BBW_CPA 0
#endif
#define BBW_ASTAGE 49152
#define BBW_FSTAGE 65536

__device__ __forceinline__ u32 bbw_sa(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bbw_bar_init(u32 bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void bbw_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void bbw_fence_proxy() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bbw_expect(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ u64 bbw_policy() {
  u64 pol = 0;
#if BBW_HINT
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
  return pol;
}
__device__ __forceinline__ void bbw_bulk(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
#if BBW_HINT
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ bool bbw_try(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0u;
}
__device__ __forceinline__ void bbw_wait(u32 bar, u32 parity) {
  while (!bbw_try(bar, parity)) {
  }
}
__device__ __forceinline__ void bbw_bulk_st(void* dst, u32 src, u32 bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bbw_bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bbw_bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bbw_bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void bbw_cp16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void bbw_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void bbw_cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// shared-memory slot of this thread's p-th 8-float parameter vector, half hf (conflict-free: stride 16 B per thread)
#define BBW_PSLOT(p, hf, t) (((p) * 2 + (hf)) * BND_T + (t))

__device__ __forceinline__ void bbw_issue_attn(unsigned char* dyn, u32 bar0, int s, long long row, const uint4* a,
                                               const float4* s0, u64 pol) {
#if BBW_CPA
  // thread-major: slot j of thread t at uint4 index j * 512 + t (j: a p0, a p1, s0 2*p0, 2*p0+1, 2*p1, 2*p1+1)
  const int t = threadIdx.x;
  const u32 dst = bbw_sa(dyn + s * BBW_ASTAGE) + 16u * t;
  const uint4* ar = a + row * BND_RB;
  const float4* sr = s0 + row * BND_RF;
  bbw_cp16(dst, ar + t);
  bbw_cp16(dst + 8192u, ar + t + BND_T);
  bbw_cp16(dst + 16384u, sr + 2 * t);
  bbw_cp16(dst + 24576u, sr + 2 * t + 1);
  bbw_cp16(dst + 32768u, sr + 2 * (t + BND_T));
  bbw_cp16(dst + 40960u, sr + 2 * (t + BND_T) + 1);
#else
  const u32 bar = bar0 + 8u * (u32)s;
  const u32 dst = bbw_sa(dyn + s * BBW_ASTAGE);
  bbw_expect(bar, BBW_ASTAGE);
#pragma unroll
  for (int c = 0; c < BBW_CHUNK; ++c) {
    bbw_bulk(dst + c * (16384u / BBW_CHUNK), (const unsigned char*)(a + row * BND_RB) + c * (16384u / BBW_CHUNK),
             16384u / BBW_CHUNK, bar, pol);
    bbw_bulk(dst + 16384u + c * (32768u / BBW_CHUNK), (const unsigned char*)(s0 + row * BND_RF) + c * (32768u / BBW_CHUNK),
             32768u / BBW_CHUNK, bar, pol);
  }
#endif
}

// MODE 1 (attn boundary), persistent + TMA ring. Same arithmetic as bnd_attn.
extern "C" __global__ void __launch_bounds__(BND_T, 1)
bbw_attn(const uint4* __restrict__ a, const float4* __restrict__ s0, uint4* __restrict__ h,
         float* __restrict__ rstd, const uint4* __restrict__ pre_w, const float4* __restrict__ alpha,
         const float4* __restrict__ beta, float post_eps, float pre_eps, int m) {
  extern __shared__ __align__(128) unsigned char bbw_dyn[];
  __shared__ __align__(8) u64 full[BBW_SA];
  __shared__ float red[32];
  const int t = threadIdx.x;
  const int G = gridDim.x;
  const int b = blockIdx.x;
  const int nk = (m - b + G - 1) / G;
  const u32 bar0 = bbw_sa(&full[0]);
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < BBW_SA; ++s) bbw_bar_init(bar0 + 8u * s);
    bbw_fence_init();
  }
  __syncthreads();
  const u64 pol = bbw_policy();
#if BBW_CPA
  for (int k = 0; k < BBW_SA; ++k) {
    if (k < nk) bbw_issue_attn(bbw_dyn, bar0, k, b + (long long)k * G, a, s0, pol);
    bbw_cp_commit();
  }
#else
  if (t == 0) {
    for (int k = 0; k < BBW_SA && k < nk; ++k) bbw_issue_attn(bbw_dyn, bar0, k, b + (long long)k * G, a, s0, pol);
  }
#endif
  // this thread's parameters, fixed for all rows
  float al[16], be[16];
#if BBW_AWS
  uint4* pws = (uint4*)(bbw_dyn + BBW_SA * BBW_ASTAGE);
#else
  uint4 pwr[2];
#endif
#if BBW_TS
  uint4* hst = (uint4*)(bbw_dyn + BBW_SA * BBW_ASTAGE + (BBW_AWS ? 16384 : 0));
#endif
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    bnd_par_f8(alpha + 2 * idx, al + 8 * p);
    bnd_par_f8(beta + 2 * idx, be + 8 * p);
#if BBW_AWS
    pws[idx] = bnd_par_u4(pre_w + idx);
#else
    pwr[p] = bnd_par_u4(pre_w + idx);
#endif
  }
  for (int k = 0; k < nk; ++k) {
    const int s = k % BBW_SA;
    const long long row = b + (long long)k * G;
    const uint4* sa = (const uint4*)(bbw_dyn + s * BBW_ASTAGE);
    const float4* ss = (const float4*)(bbw_dyn + s * BBW_ASTAGE + 16384);
#if BBW_CPA
    bbw_cp_wait<BBW_SA - 1>();
    const uint4* stg = (const uint4*)(bbw_dyn + s * BBW_ASTAGE) + t;
#else
    bbw_wait(bar0 + 8u * s, (u32)((k / BBW_SA) & 1));
#endif
    uint4 bb[2];
    float v[16];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#if BBW_CPA
      bb[p] = stg[p * 512];
      const float4 x0 = *(const float4*)(stg + 1024 + p * 1024), x1 = *(const float4*)(stg + 1536 + p * 1024);
#else
      const int idx = t + p * BND_T;
      bb[p] = sa[idx];
      const float4 x0 = ss[2 * idx], x1 = ss[2 * idx + 1];
#endif
      v[8 * p + 0] = x0.x; v[8 * p + 1] = x0.y; v[8 * p + 2] = x0.z; v[8 * p + 3] = x0.w;
      v[8 * p + 4] = x1.x; v[8 * p + 5] = x1.y; v[8 * p + 6] = x1.z; v[8 * p + 7] = x1.w;
    }
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 w = bnd_w(bb[p], q);
        const float x = bnd_lo(w), y = bnd_hi(w);
        sum = __fmaf_rn(x, x, sum);
        sum = __fmaf_rn(y, y, sum);
      }
    }
#if BBW_TS
    if (t == 0) bbw_bulk_wait_read0();  // the previous row's h store has read the staging buffer
#endif
    sum = bnd_block_sum(sum, red);
    // every thread has read stage s (barrier inside bnd_block_sum): refill it with the row BBW_SA ahead
#if BBW_CPA
    if (k + BBW_SA < nk) bbw_issue_attn(bbw_dyn, bar0, s, b + (long long)(k + BBW_SA) * G, a, s0, pol);
    bbw_cp_commit();
#else
    if (t == 0 && k + BBW_SA < nk) {
      bbw_fence_proxy();
      bbw_issue_attn(bbw_dyn, bar0, s, b + (long long)(k + BBW_SA) * G, a, s0, pol);
    }
#endif
    const float post_rstd = rsqrtf(__fmaf_rn(sum, BND_INV_H, post_eps));
    if (t == 0) rstd[row] = post_rstd;
    float psum = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 w = bnd_w(bb[p], q);
        const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), post_rstd), __fmul_rn(bnd_hi(w), post_rstd));
        const float ox = bnd_gate(al[8 * p + 2 * q], v[p * 8 + 2 * q], be[8 * p + 2 * q], bnd_lo(n));
        const float oy = bnd_gate(al[8 * p + 2 * q + 1], v[p * 8 + 2 * q + 1], be[8 * p + 2 * q + 1], bnd_hi(n));
        v[p * 8 + 2 * q] = ox;
        v[p * 8 + 2 * q + 1] = oy;
        psum = __fmaf_rn(ox, ox, psum);
        psum = __fmaf_rn(oy, oy, psum);
      }
    }
    psum = bnd_block_sum(psum, red + 16);
    const float pre_rstd = rsqrtf(__fmaf_rn(psum, BND_INV_H, pre_eps));
    uint4* orow = h + row * BND_RB;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
#if BBW_AWS
      const uint4 qw = pws[idx];
#else
      const uint4 qw = pwr[p];
#endif
      u32 o[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 ww = bnd_w(qw, q);
        o[q] = bnd_pack(__fmul_rn(__fmul_rn(v[p * 8 + 2 * q], pre_rstd), bnd_lo(ww)),
                        __fmul_rn(__fmul_rn(v[p * 8 + 2 * q + 1], pre_rstd), bnd_hi(ww)));
      }
#if BBW_TS
      hst[idx] = make_uint4(o[0], o[1], o[2], o[3]);
#else
      bnd_st_u4(orow + idx, make_uint4(o[0], o[1], o[2], o[3]));
#endif
    }
#if BBW_TS
    bbw_fence_proxy();
    __syncthreads();
    if (t == 0) {
      bbw_bulk_st(orow, bbw_sa(hst), 16384u);
      bbw_bulk_commit();
    }
#endif
  }
#if BBW_TS
  if (t == 0) bbw_bulk_wait0();
#endif
}

__device__ __forceinline__ void bbw_issue_ffn(unsigned char* dyn, u32 bar0, int s, long long row, const uint4* f,
                                              const uint4* a, const float4* s0, u64 pol) {
#if BBW_CPA
  // thread-major: slots f p0, f p1, a p0, a p1, s0 2*p0, 2*p0+1, 2*p1, 2*p1+1 (8 KB each)
  const int t = threadIdx.x;
  const u32 dst = bbw_sa(dyn + s * BBW_FSTAGE) + 16u * t;
  const uint4* fr = f + row * BND_RB;
  const uint4* ar = a + row * BND_RB;
  const float4* sr = s0 + row * BND_RF;
  bbw_cp16(dst, fr + t);
  bbw_cp16(dst + 8192u, fr + t + BND_T);
  bbw_cp16(dst + 16384u, ar + t);
  bbw_cp16(dst + 24576u, ar + t + BND_T);
  bbw_cp16(dst + 32768u, sr + 2 * t);
  bbw_cp16(dst + 40960u, sr + 2 * t + 1);
  bbw_cp16(dst + 49152u, sr + 2 * (t + BND_T));
  bbw_cp16(dst + 57344u, sr + 2 * (t + BND_T) + 1);
#else
  const u32 bar = bar0 + 8u * (u32)s;
  const u32 dst = bbw_sa(dyn + s * BBW_FSTAGE);
  bbw_expect(bar, BBW_FSTAGE);
#pragma unroll
  for (int c = 0; c < BBW_CHUNK; ++c) {
    bbw_bulk(dst + c * (16384u / BBW_CHUNK), (const unsigned char*)(f + row * BND_RB) + c * (16384u / BBW_CHUNK),
             16384u / BBW_CHUNK, bar, pol);
    bbw_bulk(dst + 16384u + c * (16384u / BBW_CHUNK), (const unsigned char*)(a + row * BND_RB) + c * (16384u / BBW_CHUNK),
             16384u / BBW_CHUNK, bar, pol);
    bbw_bulk(dst + 32768u + c * (32768u / BBW_CHUNK), (const unsigned char*)(s0 + row * BND_RF) + c * (32768u / BBW_CHUNK),
             32768u / BBW_CHUNK, bar, pol);
  }
#endif
}

// MODE 2 (ffn boundary), persistent + TMA ring. Same arithmetic as bnd_ffn.
extern "C" __global__ void __launch_bounds__(BND_T, 1)
bbw_ffn(const float4* __restrict__ s0, const uint4* __restrict__ a, const float* __restrict__ rstd1,
        const uint4* __restrict__ f, uint4* __restrict__ out, float4* __restrict__ s2,
        const float4* __restrict__ alpha1, const float4* __restrict__ beta1, const uint4* __restrict__ post_w,
        const uint4* __restrict__ pre_w, const float4* __restrict__ alpha2, const float4* __restrict__ beta2,
        float post_eps, float pre_eps, int m) {
  extern __shared__ __align__(128) unsigned char bbw_dyn[];
  __shared__ __align__(8) u64 full[BBW_SF];
  __shared__ float red[32];
  const int t = threadIdx.x;
  const int G = gridDim.x;
  const int b = blockIdx.x;
  const int nk = (m - b + G - 1) / G;
  const u32 bar0 = bbw_sa(&full[0]);
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < BBW_SF; ++s) bbw_bar_init(bar0 + 8u * s);
    bbw_fence_init();
  }
  __syncthreads();
  const u64 pol = bbw_policy();
#if BBW_CPA
  for (int k = 0; k < BBW_SF; ++k) {
    if (k < nk) bbw_issue_ffn(bbw_dyn, bar0, k, b + (long long)k * G, f, a, s0, pol);
    bbw_cp_commit();
  }
#else
  if (t == 0) {
    for (int k = 0; k < BBW_SF && k < nk; ++k) bbw_issue_ffn(bbw_dyn, bar0, k, b + (long long)k * G, f, a, s0, pol);
  }
#endif
  unsigned char* pbase = bbw_dyn + BBW_SF * BBW_FSTAGE;
  float a1[16], b1[16];
#if BBW_FA2S
  float4* a2s = (float4*)pbase;
  float4* b2s = a2s + 4 * BND_T;
  pbase += 65536;
#else
  float a2[16], b2[16];
#endif
#if BBW_FWS
  uint4* pows = (uint4*)pbase;
  uint4* prws = pows + 2 * BND_T;
  pbase += 32768;
#else
  uint4 powr[2], prwr[2];
#endif
#if BBW_TS
  float4* s2st = (float4*)pbase;          // 32 KB: s2 row staging
  uint4* ost = (uint4*)(pbase + 32768);   // 16 KB: out row staging
#endif
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    bnd_par_f8(alpha1 + 2 * idx, a1 + 8 * p);
    bnd_par_f8(beta1 + 2 * idx, b1 + 8 * p);
#if BBW_FA2S
    a2s[BBW_PSLOT(p, 0, t)] = alpha2[2 * idx];
    a2s[BBW_PSLOT(p, 1, t)] = alpha2[2 * idx + 1];
    b2s[BBW_PSLOT(p, 0, t)] = beta2[2 * idx];
    b2s[BBW_PSLOT(p, 1, t)] = beta2[2 * idx + 1];
#else
    bnd_par_f8(alpha2 + 2 * idx, a2 + 8 * p);
    bnd_par_f8(beta2 + 2 * idx, b2 + 8 * p);
#endif
#if BBW_FWS
    pows[idx] = bnd_par_u4(post_w + idx);
    prws[idx] = bnd_par_u4(pre_w + idx);
#else
    powr[p] = bnd_par_u4(post_w + idx);
    prwr[p] = bnd_par_u4(pre_w + idx);
#endif
  }
  // post_rstd1 of the next row is loaded one row ahead (its DRAM latency would otherwise be exposed once per row)
  float r1n = nk > 0 ? rstd1[b] : 0.0f;
  for (int k = 0; k < nk; ++k) {
    const int s = k % BBW_SF;
    const long long row = b + (long long)k * G;
    const uint4* sf = (const uint4*)(bbw_dyn + s * BBW_FSTAGE);
    const uint4* sa = sf + 1024;
    const float4* ss = (const float4*)(bbw_dyn + s * BBW_FSTAGE + 32768);
    const float r1 = r1n;
    if (k + 1 < nk) r1n = rstd1[row + G];
#if BBW_CPA
    bbw_cp_wait<BBW_SF - 1>();
    const uint4* stg = (const uint4*)(bbw_dyn + s * BBW_FSTAGE) + t;
#else
    bbw_wait(bar0 + 8u * s, (u32)((k / BBW_SF) & 1));
#endif
    // post_ffn_norm input (input-scale): bf16(f * post_w), carried packed; its sum of squares.
    uint4 vp[2];
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
#if BBW_CPA
      const uint4 fb = stg[p * 512];
#else
      const uint4 fb = sf[idx];
#endif
#if BBW_FWS
      const uint4 pw = pows[idx];
#else
      const uint4 pw = powr[p];
#endif
      u32 r[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 bw = bnd_w(fb, q), ww = bnd_w(pw, q);
        r[q] = bnd_pack(__fmul_rn(bnd_lo(bw), bnd_lo(ww)), __fmul_rn(bnd_hi(bw), bnd_hi(ww)));
        const float x = bnd_lo(r[q]), y = bnd_hi(r[q]);
        sum = __fmaf_rn(x, x, sum);
        sum = __fmaf_rn(y, y, sum);
      }
      vp[p] = make_uint4(r[0], r[1], r[2], r[3]);
    }
    // s1, exactly as the attention boundary computed it.
    float v[16];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
#if BBW_CPA
      const uint4 ab = stg[1024 + p * 512];
      const float4 x0 = *(const float4*)(stg + 2048 + p * 1024), x1 = *(const float4*)(stg + 2560 + p * 1024);
#else
      const uint4 ab = sa[idx];
      const float4 x0 = ss[2 * idx], x1 = ss[2 * idx + 1];
#endif
      v[8 * p + 0] = x0.x; v[8 * p + 1] = x0.y; v[8 * p + 2] = x0.z; v[8 * p + 3] = x0.w;
      v[8 * p + 4] = x1.x; v[8 * p + 5] = x1.y; v[8 * p + 6] = x1.z; v[8 * p + 7] = x1.w;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 w = bnd_w(ab, q);
        const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), r1), __fmul_rn(bnd_hi(w), r1));
        v[p * 8 + 2 * q] = bnd_gate(a1[8 * p + 2 * q], v[p * 8 + 2 * q], b1[8 * p + 2 * q], bnd_lo(n));
        v[p * 8 + 2 * q + 1] = bnd_gate(a1[8 * p + 2 * q + 1], v[p * 8 + 2 * q + 1], b1[8 * p + 2 * q + 1], bnd_hi(n));
      }
    }
#if BBW_TS
    if (t == 0) bbw_bulk_wait_read0();  // the previous row's s2 / out stores have read the staging buffers
#endif
    sum = bnd_block_sum(sum, red);
#if BBW_CPA
    if (k + BBW_SF < nk) bbw_issue_ffn(bbw_dyn, bar0, s, b + (long long)(k + BBW_SF) * G, f, a, s0, pol);
    bbw_cp_commit();
#else
    if (t == 0 && k + BBW_SF < nk) {
      bbw_fence_proxy();
      bbw_issue_ffn(bbw_dyn, bar0, s, b + (long long)(k + BBW_SF) * G, f, a, s0, pol);
    }
#endif
    const float post_rstd = rsqrtf(__fmaf_rn(sum, BND_INV_H, post_eps));
    float psum = 0.0f;
    float4* s2r = s2 + row * BND_RF;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
      float al[8], be[8];
#if BBW_FA2S
      {
        const float4 c0 = a2s[BBW_PSLOT(p, 0, t)], c1 = a2s[BBW_PSLOT(p, 1, t)];
        const float4 d0 = b2s[BBW_PSLOT(p, 0, t)], d1 = b2s[BBW_PSLOT(p, 1, t)];
        al[0] = c0.x; al[1] = c0.y; al[2] = c0.z; al[3] = c0.w; al[4] = c1.x; al[5] = c1.y; al[6] = c1.z; al[7] = c1.w;
        be[0] = d0.x; be[1] = d0.y; be[2] = d0.z; be[3] = d0.w; be[4] = d1.x; be[5] = d1.y; be[6] = d1.z; be[7] = d1.w;
      }
#else
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        al[j] = a2[8 * p + j];
        be[j] = b2[8 * p + j];
      }
#endif
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 w = bnd_w(vp[p], q);
        const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), post_rstd), __fmul_rn(bnd_hi(w), post_rstd));
        const float ox = bnd_gate(al[2 * q], v[p * 8 + 2 * q], be[2 * q], bnd_lo(n));
        const float oy = bnd_gate(al[2 * q + 1], v[p * 8 + 2 * q + 1], be[2 * q + 1], bnd_hi(n));
        v[p * 8 + 2 * q] = ox;
        v[p * 8 + 2 * q + 1] = oy;
        psum = __fmaf_rn(ox, ox, psum);
        psum = __fmaf_rn(oy, oy, psum);
      }
#if BBW_TS
      s2st[2 * idx] = make_float4(v[p * 8], v[p * 8 + 1], v[p * 8 + 2], v[p * 8 + 3]);
      s2st[2 * idx + 1] = make_float4(v[p * 8 + 4], v[p * 8 + 5], v[p * 8 + 6], v[p * 8 + 7]);
#else
      bnd_st_f4(s2r + 2 * idx, v[p * 8], v[p * 8 + 1], v[p * 8 + 2], v[p * 8 + 3]);
      bnd_st_f4(s2r + 2 * idx + 1, v[p * 8 + 4], v[p * 8 + 5], v[p * 8 + 6], v[p * 8 + 7]);
#endif
    }
#if BBW_TS
    bbw_fence_proxy();  // s2 staging writes -> visible to the bulk store issued after the next barrier
#endif
    psum = bnd_block_sum(psum, red + 16);
#if BBW_TS
    if (t == 0) {
      bbw_bulk_st(s2r, bbw_sa(s2st), 32768u);
      bbw_bulk_commit();
    }
#endif
    const float pre_rstd = rsqrtf(__fmaf_rn(psum, BND_INV_H, pre_eps));
    uint4* orow = out + row * BND_RB;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
#if BBW_FWS
      const uint4 qw = prws[idx];
#else
      const uint4 qw = prwr[p];
#endif
      u32 o[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 ww = bnd_w(qw, q);
        o[q] = bnd_pack(__fmul_rn(__fmul_rn(v[p * 8 + 2 * q], pre_rstd), bnd_lo(ww)),
                        __fmul_rn(__fmul_rn(v[p * 8 + 2 * q + 1], pre_rstd), bnd_hi(ww)));
      }
#if BBW_TS
      ost[idx] = make_uint4(o[0], o[1], o[2], o[3]);
#else
      bnd_st_u4(orow + idx, make_uint4(o[0], o[1], o[2], o[3]));
#endif
    }
#if BBW_TS
    bbw_fence_proxy();
    __syncthreads();
    if (t == 0) {
      bbw_bulk_st(orow, bbw_sa(ost), 16384u);
      bbw_bulk_commit();
    }
#endif
  }
#if BBW_TS
  if (t == 0) bbw_bulk_wait0();
#endif
}

// ---------------- bbp: software-pipelined variants (BBW_PIPE=1) ----------------
// Row k+1's first-pass sum is computed before row k's second reduction, and the two reductions share one barrier
// (bbw_block_sum2: each value goes through exactly bnd_block_sum's tree). Scratch alternates between two 32-float
// halves per iteration (a barrier always separates a half's reads from its next writes); the first row's own
// reduction uses a third area. TMA ring as in bbw_* (stage of row k+1 refilled with row k+1+S after the barrier).
__device__ __forceinline__ void bbw_block_sum2(float& x0, float& x1, float* sm) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    x0 = __fadd_rn(x0, __shfl_xor_sync(0xffffffffu, x0, m, 32));
    x1 = __fadd_rn(x1, __shfl_xor_sync(0xffffffffu, x1, m, 32));
  }
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    sm[threadIdx.x >> 5] = x0;
    sm[16 + (threadIdx.x >> 5)] = x1;
  }
  __syncthreads();
  float y0 = lane < 16 ? sm[lane] : 0.0f;
  float y1 = lane < 16 ? sm[16 + lane] : 0.0f;
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    y0 = __fadd_rn(y0, __shfl_xor_sync(0xffffffffu, y0, m, 32));
    y1 = __fadd_rn(y1, __shfl_xor_sync(0xffffffffu, y1, m, 32));
  }
  x0 = y0;
  x1 = y1;
}

extern "C" __global__ void __launch_bounds__(BND_T, 1)
bbp_attn(const uint4* __restrict__ a, const float4* __restrict__ s0, uint4* __restrict__ h,
         float* __restrict__ rstd, const uint4* __restrict__ pre_w, const float4* __restrict__ alpha,
         const float4* __restrict__ beta, float post_eps, float pre_eps, int m) {
  extern __shared__ __align__(128) unsigned char bbw_dyn[];
  __shared__ __align__(8) u64 full[BBW_SA];
  __shared__ float red[80];
  const int t = threadIdx.x;
  const int G = gridDim.x;
  const int b = blockIdx.x;
  const int nk = (m - b + G - 1) / G;
  const u32 bar0 = bbw_sa(&full[0]);
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < BBW_SA; ++s) bbw_bar_init(bar0 + 8u * s);
    bbw_fence_init();
  }
  __syncthreads();
  const u64 pol = bbw_policy();
  if (t == 0) {
    for (int k = 0; k < BBW_SA && k < nk; ++k) bbw_issue_attn(bbw_dyn, bar0, k, b + (long long)k * G, a, s0, pol);
  }
  float al[16], be[16];
  uint4 pwr[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    bnd_par_f8(alpha + 2 * idx, al + 8 * p);
    bnd_par_f8(beta + 2 * idx, be + 8 * p);
    pwr[p] = bnd_par_u4(pre_w + idx);
  }
  auto load = [&](int kk, uint4 (&bb)[2], float (&v)[16]) {
    const int s = kk % BBW_SA;
    bbw_wait(bar0 + 8u * s, (u32)((kk / BBW_SA) & 1));
    const uint4* sa = (const uint4*)(bbw_dyn + s * BBW_ASTAGE);
    const float4* ss = (const float4*)(bbw_dyn + s * BBW_ASTAGE + 16384);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
      bb[p] = sa[idx];
      const float4 x0 = ss[2 * idx], x1 = ss[2 * idx + 1];
      v[8 * p + 0] = x0.x; v[8 * p + 1] = x0.y; v[8 * p + 2] = x0.z; v[8 * p + 3] = x0.w;
      v[8 * p + 4] = x1.x; v[8 * p + 5] = x1.y; v[8 * p + 6] = x1.z; v[8 * p + 7] = x1.w;
    }
  };
  auto sumsq = [&](const uint4 (&bb)[2]) {
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 w = bnd_w(bb[p], q);
        const float x = bnd_lo(w), y = bnd_hi(w);
        sum = __fmaf_rn(x, x, sum);
        sum = __fmaf_rn(y, y, sum);
      }
    }
    return sum;
  };
  auto refill = [&](int kk) {  // stage of row kk was read by every thread: refill it with row kk + BBW_SA
    if (t == 0 && kk + BBW_SA < nk) {
      bbw_fence_proxy();
      bbw_issue_attn(bbw_dyn, bar0, kk % BBW_SA, b + (long long)(kk + BBW_SA) * G, a, s0, pol);
    }
  };
  uint4 bc[2];
  float vc[16];
  load(0, bc, vc);
  float sc = bnd_block_sum(sumsq(bc), red + 64);
  refill(0);
  for (int k = 0; k < nk; ++k) {
    const long long row = b + (long long)k * G;
    const float post_rstd = rsqrtf(__fmaf_rn(sc, BND_INV_H, post_eps));
    if (t == 0) rstd[row] = post_rstd;
    float psum = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 w = bnd_w(bc[p], q);
        const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), post_rstd), __fmul_rn(bnd_hi(w), post_rstd));
        const float ox = bnd_gate(al[8 * p + 2 * q], vc[p * 8 + 2 * q], be[8 * p + 2 * q], bnd_lo(n));
        const float oy = bnd_gate(al[8 * p + 2 * q + 1], vc[p * 8 + 2 * q + 1], be[8 * p + 2 * q + 1], bnd_hi(n));
        vc[p * 8 + 2 * q] = ox;
        vc[p * 8 + 2 * q + 1] = oy;
        psum = __fmaf_rn(ox, ox, psum);
        psum = __fmaf_rn(oy, oy, psum);
      }
    }
    const bool nxt = k + 1 < nk;
    uint4 bn[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    float vn[16];
    float sn = 0.0f;
    if (nxt) {
      load(k + 1, bn, vn);
      sn = sumsq(bn);
    }
    bbw_block_sum2(psum, sn, red + (k & 1) * 32);
    if (nxt) refill(k + 1);
    const float pre_rstd = rsqrtf(__fmaf_rn(psum, BND_INV_H, pre_eps));
    uint4* orow = h + row * BND_RB;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
      const uint4 qw = pwr[p];
      u32 o[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 ww = bnd_w(qw, q);
        o[q] = bnd_pack(__fmul_rn(__fmul_rn(vc[p * 8 + 2 * q], pre_rstd), bnd_lo(ww)),
                        __fmul_rn(__fmul_rn(vc[p * 8 + 2 * q + 1], pre_rstd), bnd_hi(ww)));
      }
      bnd_st_u4(orow + idx, make_uint4(o[0], o[1], o[2], o[3]));
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) vc[j] = vn[j];
    bc[0] = bn[0];
    bc[1] = bn[1];
    sc = sn;
  }
}

// ffn, pipelined. Parameters: alpha1/beta1 in registers, post_w/pre_w in smem (BBW_FWS layout), alpha2/beta2 in
// registers (BBW_FA2S 0) or smem (BBW_FA2S 1).
extern "C" __global__ void __launch_bounds__(BND_T, 1)
bbp_ffn(const float4* __restrict__ s0, const uint4* __restrict__ a, const float* __restrict__ rstd1,
        const uint4* __restrict__ f, uint4* __restrict__ out, float4* __restrict__ s2,
        const float4* __restrict__ alpha1, const float4* __restrict__ beta1, const uint4* __restrict__ post_w,
        const uint4* __restrict__ pre_w, const float4* __restrict__ alpha2, const float4* __restrict__ beta2,
        float post_eps, float pre_eps, int m) {
  extern __shared__ __align__(128) unsigned char bbw_dyn[];
  __shared__ __align__(8) u64 full[BBW_SF];
  __shared__ float red[80];
  const int t = threadIdx.x;
  const int G = gridDim.x;
  const int b = blockIdx.x;
  const int nk = (m - b + G - 1) / G;
  const u32 bar0 = bbw_sa(&full[0]);
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < BBW_SF; ++s) bbw_bar_init(bar0 + 8u * s);
    bbw_fence_init();
  }
  __syncthreads();
  const u64 pol = bbw_policy();
  if (t == 0) {
    for (int k = 0; k < BBW_SF && k < nk; ++k) bbw_issue_ffn(bbw_dyn, bar0, k, b + (long long)k * G, f, a, s0, pol);
  }
  float r1c = rstd1[b];
  float r1n = nk > 1 ? rstd1[b + G] : 0.0f;
  unsigned char* pbase = bbw_dyn + BBW_SF * BBW_FSTAGE;
  float a1[16], b1[16];
#if BBW_FA2S
  float4* a2s = (float4*)pbase;
  float4* b2s = a2s + 4 * BND_T;
  pbase += 65536;
#else
  float a2[16], b2[16];
#endif
  uint4* pows = (uint4*)pbase;
  uint4* prws = pows + 2 * BND_T;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = t + p * BND_T;
    bnd_par_f8(alpha1 + 2 * idx, a1 + 8 * p);
    bnd_par_f8(beta1 + 2 * idx, b1 + 8 * p);
#if BBW_FA2S
    a2s[BBW_PSLOT(p, 0, t)] = alpha2[2 * idx];
    a2s[BBW_PSLOT(p, 1, t)] = alpha2[2 * idx + 1];
    b2s[BBW_PSLOT(p, 0, t)] = beta2[2 * idx];
    b2s[BBW_PSLOT(p, 1, t)] = beta2[2 * idx + 1];
#else
    bnd_par_f8(alpha2 + 2 * idx, a2 + 8 * p);
    bnd_par_f8(beta2 + 2 * idx, b2 + 8 * p);
#endif
    pows[idx] = bnd_par_u4(post_w + idx);
    prws[idx] = bnd_par_u4(pre_w + idx);
  }
  // pass A + B of row kk: vp = bf16(f * post_w) packed and its sum of squares; v = s1 rebuilt from (a, s0, r1).
  auto front = [&](int kk, float r1, uint4 (&vp)[2], float (&v)[16]) {
    const int s = kk % BBW_SF;
    bbw_wait(bar0 + 8u * s, (u32)((kk / BBW_SF) & 1));
    const uint4* sf = (const uint4*)(bbw_dyn + s * BBW_FSTAGE);
    const uint4* sa = sf + 1024;
    const float4* ss = (const float4*)(bbw_dyn + s * BBW_FSTAGE + 32768);
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
      const uint4 fb = sf[idx];
      const uint4 pw = pows[idx];
      u32 r[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 bw = bnd_w(fb, q), ww = bnd_w(pw, q);
        r[q] = bnd_pack(__fmul_rn(bnd_lo(bw), bnd_lo(ww)), __fmul_rn(bnd_hi(bw), bnd_hi(ww)));
        const float x = bnd_lo(r[q]), y = bnd_hi(r[q]);
        sum = __fmaf_rn(x, x, sum);
        sum = __fmaf_rn(y, y, sum);
      }
      vp[p] = make_uint4(r[0], r[1], r[2], r[3]);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
      const uint4 ab = sa[idx];
      const float4 x0 = ss[2 * idx], x1 = ss[2 * idx + 1];
      v[8 * p + 0] = x0.x; v[8 * p + 1] = x0.y; v[8 * p + 2] = x0.z; v[8 * p + 3] = x0.w;
      v[8 * p + 4] = x1.x; v[8 * p + 5] = x1.y; v[8 * p + 6] = x1.z; v[8 * p + 7] = x1.w;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 w = bnd_w(ab, q);
        const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), r1), __fmul_rn(bnd_hi(w), r1));
        v[p * 8 + 2 * q] = bnd_gate(a1[8 * p + 2 * q], v[p * 8 + 2 * q], b1[8 * p + 2 * q], bnd_lo(n));
        v[p * 8 + 2 * q + 1] = bnd_gate(a1[8 * p + 2 * q + 1], v[p * 8 + 2 * q + 1], b1[8 * p + 2 * q + 1], bnd_hi(n));
      }
    }
    return sum;
  };
  auto refill = [&](int kk) {
    if (t == 0 && kk + BBW_SF < nk) {
      bbw_fence_proxy();
      bbw_issue_ffn(bbw_dyn, bar0, kk % BBW_SF, b + (long long)(kk + BBW_SF) * G, f, a, s0, pol);
    }
  };
  uint4 vpc[2];
  float vc[16];
  float sc = bnd_block_sum(front(0, r1c, vpc, vc), red + 64);
  refill(0);
  for (int k = 0; k < nk; ++k) {
    const long long row = b + (long long)k * G;
    const float post_rstd = rsqrtf(__fmaf_rn(sc, BND_INV_H, post_eps));
    float psum = 0.0f;
    float4* s2r = s2 + row * BND_RF;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
      float al[8], be[8];
#if BBW_FA2S
      {
        const float4 c0 = a2s[BBW_PSLOT(p, 0, t)], c1 = a2s[BBW_PSLOT(p, 1, t)];
        const float4 d0 = b2s[BBW_PSLOT(p, 0, t)], d1 = b2s[BBW_PSLOT(p, 1, t)];
        al[0] = c0.x; al[1] = c0.y; al[2] = c0.z; al[3] = c0.w; al[4] = c1.x; al[5] = c1.y; al[6] = c1.z; al[7] = c1.w;
        be[0] = d0.x; be[1] = d0.y; be[2] = d0.z; be[3] = d0.w; be[4] = d1.x; be[5] = d1.y; be[6] = d1.z; be[7] = d1.w;
      }
#else
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        al[j] = a2[8 * p + j];
        be[j] = b2[8 * p + j];
      }
#endif
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 w = bnd_w(vpc[p], q);
        const u32 n = bnd_pack(__fmul_rn(bnd_lo(w), post_rstd), __fmul_rn(bnd_hi(w), post_rstd));
        const float ox = bnd_gate(al[2 * q], vc[p * 8 + 2 * q], be[2 * q], bnd_lo(n));
        const float oy = bnd_gate(al[2 * q + 1], vc[p * 8 + 2 * q + 1], be[2 * q + 1], bnd_hi(n));
        vc[p * 8 + 2 * q] = ox;
        vc[p * 8 + 2 * q + 1] = oy;
        psum = __fmaf_rn(ox, ox, psum);
        psum = __fmaf_rn(oy, oy, psum);
      }
      bnd_st_f4(s2r + 2 * idx, vc[p * 8], vc[p * 8 + 1], vc[p * 8 + 2], vc[p * 8 + 3]);
      bnd_st_f4(s2r + 2 * idx + 1, vc[p * 8 + 4], vc[p * 8 + 5], vc[p * 8 + 6], vc[p * 8 + 7]);
    }
    const bool nxt = k + 1 < nk;
    uint4 vpn[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    float vn[16];
    float sn = 0.0f;
    if (nxt) {
      const float r1 = r1n;
      if (k + 2 < nk) r1n = rstd1[row + 2 * (long long)G];
      sn = front(k + 1, r1, vpn, vn);
    }
    bbw_block_sum2(psum, sn, red + (k & 1) * 32);
    if (nxt) refill(k + 1);
    const float pre_rstd = rsqrtf(__fmaf_rn(psum, BND_INV_H, pre_eps));
    uint4* orow = out + row * BND_RB;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = t + p * BND_T;
      const uint4 qw = prws[idx];
      u32 o[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const u32 ww = bnd_w(qw, q);
        o[q] = bnd_pack(__fmul_rn(__fmul_rn(vc[p * 8 + 2 * q], pre_rstd), bnd_lo(ww)),
                        __fmul_rn(__fmul_rn(vc[p * 8 + 2 * q + 1], pre_rstd), bnd_hi(ww)));
      }
      bnd_st_u4(orow + idx, make_uint4(o[0], o[1], o[2], o[3]));
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) vc[j] = vn[j];
    vpc[0] = vpn[0];
    vpc[1] = vpn[1];
    sc = sn;
  }
}

// Pattern rooflines (diagnostic only): the same bytes as bnd_attn / bnd_ffn (reads a + s0 -> writes h; reads f + a
// + s0 -> writes out + s2) with no arithmetic dependence between elements, grid-stride, 4 pieces in flight per thread.
__device__ __forceinline__ u32 bbw_fold(float4 x, float4 y) {
  return __float_as_uint(x.x) ^ __float_as_uint(x.y) ^ __float_as_uint(x.z) ^ __float_as_uint(x.w) ^
         __float_as_uint(y.x) ^ __float_as_uint(y.y) ^ __float_as_uint(y.z) ^ __float_as_uint(y.w);
}
extern "C" __global__ void __launch_bounds__(256)
bbw_roof_attn(const uint4* __restrict__ a, const float4* __restrict__ s0, uint4* __restrict__ h, long long n) {
  const long long stride = (long long)gridDim.x * 256;
  for (long long i0 = (long long)blockIdx.x * 256 + threadIdx.x; i0 < n; i0 += 4 * stride) {
    uint4 x[4];
    float4 y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const long long i = i0 + j * stride;
      if (i < n) {
        x[j] = bnd_row_u4(a + i);
        y[2 * j] = s0[2 * i];
        y[2 * j + 1] = s0[2 * i + 1];
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const long long i = i0 + j * stride;
      if (i < n) {
        uint4 o = x[j];
        o.x ^= bbw_fold(y[2 * j], y[2 * j + 1]);
        bnd_st_u4(h + i, o);
      }
    }
  }
}
extern "C" __global__ void __launch_bounds__(256)
bbw_roof_ffn(const uint4* __restrict__ f, const uint4* __restrict__ a, const float4* __restrict__ s0,
             uint4* __restrict__ out, float4* __restrict__ s2, long long n) {
  const long long stride = (long long)gridDim.x * 256;
  for (long long i0 = (long long)blockIdx.x * 256 + threadIdx.x; i0 < n; i0 += 4 * stride) {
    uint4 x[4], z[4];
    float4 y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const long long i = i0 + j * stride;
      if (i < n) {
        x[j] = bnd_row_u4(f + i);
        z[j] = bnd_row_u4(a + i);
        y[2 * j] = s0[2 * i];
        y[2 * j + 1] = s0[2 * i + 1];
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const long long i = i0 + j * stride;
      if (i < n) {
        uint4 o = x[j];
        o.x ^= z[j].x;
        o.y ^= z[j].y;
        o.z ^= z[j].z;
        o.w ^= z[j].w;
        bnd_st_u4(out + i, o);
        float4 u = y[2 * j], w = y[2 * j + 1];
        u.x = __uint_as_float(__float_as_uint(u.x) ^ o.x);
        w.w = __uint_as_float(__float_as_uint(w.w) ^ o.w);
        bnd_st_f4(s2 + 2 * i, u.x, u.y, u.z, u.w);
        bnd_st_f4(s2 + 2 * i + 1, w.x, w.y, w.z, w.w);
      }
    }
  }
}
"""

_BBW_SMEM_MAX = 232448 - 1024  # sm_90 opt-in maximum per block, minus the static shared memory of the kernels
_BBW_MODS = {}  # (device index, defines) -> module dict


def _bbw_cfg(defines):
    d = {"BBW_SA": 4, "BBW_SF": 3, "BBW_FA2S": 0, "BBW_FWS": 1, "BBW_AWS": 0, "BBW_TS": 0}
    d.update({k: int(v) for k, v in defines})
    sm_a = d["BBW_SA"] * 49152 + (16384 if d["BBW_AWS"] else 0) + (16384 if d["BBW_TS"] else 0)
    sm_f = (d["BBW_SF"] * 65536 + (65536 if d["BBW_FA2S"] else 0) + (32768 if d["BBW_FWS"] else 0)
            + (49152 if d["BBW_TS"] else 0))
    return sm_a, sm_f


def _bbw_build(dev_index, defines=()):
    """Compile (NVRTC through cupy) and load bbw_attn / bbw_ffn once per (device, defines)."""
    key = (int(dev_index), tuple(defines))
    mod = _BBW_MODS.get(key)
    if mod is not None:
        return mod
    import cupy
    from cuda.bindings import driver as cu
    from cupy.cuda import compiler as _cc
    from cupy.cuda import function as _cf

    sm_a, sm_f = _bbw_cfg(defines)
    if max(sm_a, sm_f) > _BBW_SMEM_MAX:
        raise ValueError("bbw: shared memory %d / %d > %d" % (sm_a, sm_f, _BBW_SMEM_MAX))
    major, minor = _bnd_torch.cuda.get_device_capability(dev_index)
    src = "".join("#define %s %s\n" % (k, v) for k, v in defines) + _BND_SRC + _BBW_EXTRA_SRC
    opts = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
    cubin, _ = _cc.compile_using_nvrtc(src, options=opts, arch=major * 10 + minor)
    with cupy.cuda.Device(dev_index):
        module = _cf.Module()
        module.load(cubin)
        fns, attrs = {}, {}
        pipe = any(k == "BBW_PIPE" and int(v) for k, v in defines)
        for name, smem in (("bbw_attn", sm_a), ("bbw_ffn", sm_f)):
            f = module.get_function(name.replace("bbw_", "bbp_") if pipe else name)
            hf = cu.CUfunction(f.ptr)
            err, = cu.cuFuncSetAttribute(hf, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError("bbw: cuFuncSetAttribute(%s, smem %d) failed: %s" % (name, smem, err))
            cu.cuFuncSetAttribute(hf, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
            a = {"smem": smem}
            for label, attr in (("regs", cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS),
                                ("local_bytes", cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
                                ("static_smem", cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)):
                err, val = cu.cuFuncGetAttribute(attr, hf)
                a[label] = int(val) if err == cu.CUresult.CUDA_SUCCESS else None
            err, nblk = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(hf, _BND_THREADS, smem)
            a["blocks_per_sm"] = int(nblk) if err == cu.CUresult.CUDA_SUCCESS else None
            fns[name] = (f, smem)
            attrs[name] = a
        for name in ("bbw_roof_attn", "bbw_roof_ffn"):
            fns[name] = (module.get_function(name), 0)
    nsm = _bnd_torch.cuda.get_device_properties(dev_index).multi_processor_count
    mod = {"module": module, "fns": fns, "attrs": attrs, "cu": cu, "nsm": int(nsm), "defines": tuple(defines)}
    _BBW_MODS[key] = mod
    return mod


def _bbw_launch(p, mod, name, m, args):
    cu = mod["cu"]
    f, smem = mod["fns"][name]
    vals, types = [], []
    for x in args:
        if isinstance(x, _bnd_torch.Tensor):
            vals.append(x.data_ptr())
            types.append(_bnd_ctypes.c_void_p)
        elif isinstance(x, int):
            vals.append(x)
            types.append(_bnd_ctypes.c_int)
        else:
            vals.append(x.value)
            types.append(_bnd_ctypes.c_float)
    grid = min(int(m), mod["nsm"])
    stream = _bnd_torch.cuda.current_stream(p["device"]).cuda_stream
    err, = cu.cuLaunchKernel(cu.CUfunction(f.ptr), grid, 1, 1, _BND_THREADS, 1, 1, smem, cu.CUstream(stream),
                             (tuple(vals), tuple(types)), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernel({name}) failed: {err}")


def _bbw_attn(p, stream, branch, mod):
    """bbw_attn: (h, post_rstd) bit-identical to _bnd_attn."""
    m = branch.shape[0]
    h = _bnd_torch.empty_like(branch)
    rstd = _bnd_torch.empty((m,), dtype=_bnd_torch.float32, device=branch.device)
    _bbw_launch(p, mod, "bbw_attn", m, (branch, stream, h, rstd, p["pre_w1"], p["alpha1"], p["beta1"],
                                        p["eps"][0], p["eps"][1], int(m)))
    return h, rstd


def _bbw_ffn(p, stream0, attn_branch, rstd, ffn_branch, mod):
    """bbw_ffn: (next_attn_input, new stream) bit-identical to _bnd_ffn."""
    m = ffn_branch.shape[0]
    out = _bnd_torch.empty_like(ffn_branch)
    s2 = _bnd_torch.empty_like(stream0)
    _bbw_launch(p, mod, "bbw_ffn", m, (stream0, attn_branch, rstd, ffn_branch, out, s2, p["alpha1"], p["beta1"],
                                       p["post_w2"], p["pre_w2"], p["alpha2"], p["beta2"], p["eps"][2], p["eps"][3],
                                       int(m)))
    return out, s2


def _bbw_roof(p, mod, kind, s0, a, f=None, ctas_per_sm=8):
    """Pattern roofline launch (diagnostic): same bytes as the boundary kernel of this kind, outputs are junk."""
    m = a.shape[0]
    n = m * (_BND_HIDDEN // 8)
    grid = mod["nsm"] * ctas_per_sm
    cu = mod["cu"]
    stream = _bnd_torch.cuda.current_stream(p["device"]).cuda_stream
    if kind == "attn":
        h = _bnd_torch.empty_like(a)
        args = ((a.data_ptr(), s0.data_ptr(), h.data_ptr(), n),
                (_bnd_ctypes.c_void_p, _bnd_ctypes.c_void_p, _bnd_ctypes.c_void_p, _bnd_ctypes.c_longlong))
        res = (h,)
    else:
        out = _bnd_torch.empty_like(f)
        s2 = _bnd_torch.empty_like(s0)
        args = ((f.data_ptr(), a.data_ptr(), s0.data_ptr(), out.data_ptr(), s2.data_ptr(), n),
                (_bnd_ctypes.c_void_p,) * 5 + (_bnd_ctypes.c_longlong,))
        res = (out, s2)
    fn = mod["fns"]["bbw_roof_" + kind][0]
    err, = cu.cuLaunchKernel(cu.CUfunction(fn.ptr), grid, 1, 1, 256, 1, 1, 0, cu.CUstream(stream), args, 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernel(roof {kind}) failed: {err}")
    return res


# ---- bbw dispatch (w-B/bndbw/build_bbw.py) ----
_BBW_ATTN_DEFINES = (('BBW_CHUNK', 16),)  # attn variant k16 (None: bnd_attn)
_BBW_FFN_DEFINES = (('BBW_TS', 1), ('BBW_SF', 2))  # ffn variant t2 (None: bnd_ffn)
_BBW_MIN_TOKENS_ATTN = 8192
_BBW_MIN_TOKENS_FFN = 192
_BBW_PREV_BND_ATTN = _bnd_attn
_BBW_PREV_BND_FFN = _bnd_ffn


def _bnd_attn(p, stream, branch, mod=None):
    q = p.get("bbw_a") if mod is None else None
    if q is not None and branch.shape[0] >= _BBW_MIN_TOKENS_ATTN:
        return _bbw_attn(p, stream, branch, q)
    return _BBW_PREV_BND_ATTN(p, stream, branch, mod)


def _bnd_ffn(p, stream0, attn_branch, rstd, ffn_branch, mod=None):
    q = p.get("bbw_f") if mod is None else None
    if q is not None and ffn_branch.shape[0] >= _BBW_MIN_TOKENS_FFN:
        return _bbw_ffn(p, stream0, attn_branch, rstd, ffn_branch, q)
    return _BBW_PREV_BND_FFN(p, stream0, attn_branch, rstd, ffn_branch, mod)


def _bbw_selftest(p, qa, qf):
    """bbw kernels == bnd kernels, bitwise, on random rows (ragged persistent rounds); True if all equal."""
    dev = p["device"]
    ok = True
    for m in (133, 1001):
        g = _bnd_torch.Generator(device=dev).manual_seed(4100 + m)
        s0 = _bnd_torch.randn((m, _BND_HIDDEN), generator=g, device=dev) * 3
        a = (_bnd_torch.randn((m, _BND_HIDDEN), generator=g, device=dev) * 2).to(_bnd_torch.bfloat16)
        f = (_bnd_torch.randn((m, _BND_HIDDEN), generator=g, device=dev) * 0.5).to(_bnd_torch.bfloat16)
        h0, r0 = _BBW_PREV_BND_ATTN(p, s0, a)
        o0, t0 = _BBW_PREV_BND_FFN(p, s0, a, r0, f)
        if qa is not None:
            h1, r1 = _bbw_attn(p, s0, a, qa)
            ok = ok and bool(_bnd_torch.equal(h0.view(_bnd_torch.int16), h1.view(_bnd_torch.int16)))
            ok = ok and bool(_bnd_torch.equal(r0.view(_bnd_torch.int32), r1.view(_bnd_torch.int32)))
        if qf is not None:
            o1, t1 = _bbw_ffn(p, s0, a, r0, f, qf)
            ok = ok and bool(_bnd_torch.equal(o0.view(_bnd_torch.int16), o1.view(_bnd_torch.int16)))
            ok = ok and bool(_bnd_torch.equal(t0.view(_bnd_torch.int32), t1.view(_bnd_torch.int32)))
    return ok


_BBW_PREV_PREPARE = prepare


def prepare(weights):
    state = _BBW_PREV_PREPARE(weights)
    p = state.get("bnd")
    info = None
    if p is not None:
        try:
            qa = _bbw_build(p["device"].index, _BBW_ATTN_DEFINES) if _BBW_ATTN_DEFINES is not None else None
            qf = _bbw_build(p["device"].index, _BBW_FFN_DEFINES) if _BBW_FFN_DEFINES is not None else None
            if _bbw_selftest(p, qa, qf):
                p["bbw_a"], p["bbw_f"] = qa, qf
                info = {"attn": qa["attrs"]["bbw_attn"] if qa else None, "ffn": qf["attrs"]["bbw_ffn"] if qf else None}
            else:
                print("okc-kernels/B bbw: self-test mismatch, keeping the bnd kernels", flush=True)
        except Exception as exc:  # keep the bnd kernels
            print("okc-kernels/B bbw: disabled:", type(exc).__name__, str(exc)[:300], flush=True)
    print("okc-kernels/B bbw:", "on" if info is not None else "off", info, flush=True)
    _bnd_torch.cuda.synchronize()
    return state
