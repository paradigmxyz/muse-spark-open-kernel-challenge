# okc: problem=muse_prefill_layer
"""Muse Spark Open decoder layer at prefill shapes (H200; one TP8/EP8 rank, no comms). SGLang's math (baseline.py) at
SGLang's BF16 / FP8 rounding points. Outside attention FP32 sums may be reordered (the post-expert sums of squares are
32.32 fixed-point sums), RoPE contracts a multiply-add and SwiGLU uses fast-math exp and division; attention
accumulates QK^T in FP16 and computes P = 2^x approximately, as E4M3 (the format SGLang's FP8 attention feeds its PV
MMA). The layer is deterministic.

  qkv GEMM          cuBLAS; at small sliding shapes the output-gate rows run as a second GEMM beside attention
  pre-attention     one Triton pass per token: QK RMS norm, RoPE, FP8 q, FP8 cache store
  attention         fapf: per-call K / V^T tile images, FP8 wgmma with FP16 QK accumulators, P's E4M3 code from one
                    HFMA2 (approximate 2^x), full softmax over every key; 3 or 4 consumer warpgroups, 128- or 256-key
                    stages, split-KV merge
  o, boundaries     SGLang's FusedRMSNormGate; o-proj on QuACK where faster; own boundary kernels from 192 tokens
                    (SGLang's FusedPostNormResidualPreNorm below)
  pooler + router   one FP32-output GEMM with the router's BF16 hi/lo rows (T <= 1024), else a side-stream router
  routing           Triton top-8 with an atomic rank per local expert; at T <= 1024 one kernel also applies the
                    pre-expert norm and writes each route's row (expert e's routes in a fixed region of T rows)
  experts           w4moe: NVFP4 x BF16 wgmma, GEMM1 (SwiGLU) and GEMM2 in one persistent launch, 32.32 fixed-point
                    post-norm sums of squares; Triton post-norm and routing-weighted sum
  unpooler, B2      above 1024 tokens QuACK on only the routed tokens' rows (device-side count), the boundary taking
                    f = 0 for the rest (exactly their unpooler output); below, all rows (QuACK / cuBLAS)
"""

import functools
import math
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import (
    FusedPostNormResidualPreNorm,
)
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
from torch import nn


class Weights(TypedDict):
    qkv_gate: (
        torch.Tensor
    )  # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor  # bfloat16 [8192, 1024]
    attn_residual_gate: (
        torch.Tensor
    )  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor  # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor  # float32 [256, 8192]
    router_bias: (
        torch.Tensor
    )  # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor  # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor  # bfloat16 [4096] (applied as 1 + w)
    w13: (
        torch.Tensor
    )  # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor  # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor  # float32 [32]
    w2: torch.Tensor  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor  # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor  # float32 [32]
    post_expert_norm: (
        torch.Tensor
    )  # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: (
        torch.Tensor
    )  # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: (
        torch.Tensor
    )  # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor  # bfloat16 [8192]
    next_pre_attn_norm: (
        torch.Tensor
    )  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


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
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_FP32_MAX_TOKENS = 8
BND_MIN_TOKENS = 192  # SGLang's boundary op uses the 512-thread kernel (the one bnd matches bit for bit) from here
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0  # cos_sin is built for this theta (config rope_theta is this or 0: no RoPE)
QKV_ROWS = (
    (16 + 2 * 2) * 64
)  # q, k, v rows of qkv_gate (16 query and 2 KV heads of 64); the output-gate rows follow
ROUTER_SCALE = 0.1767766952966369  # the routing logit scale (as FusedMuseSparkRouting)
ROUTE_EPS = 1e-15  # added to the sum of the picked weights before normalizing
# Sliding layers whose attention needs at most this many CTAs without splitting the keys (B * Hkv * ceil(L / 24))
# run it beside the output-gate GEMM, which takes the remaining SMs.
GATE_MAX_ATTN_CTAS = 80
ROUTER_MERGE_MAX_TOKENS = (
    1024  # above this the router GEMM runs beside the pooler on a side stream
)
COMPACT_MIN_TOKENS = (
    ROUTER_MERGE_MAX_TOKENS + 1
)  # the unpooler runs on only the routed tokens from here


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


# ---------------------------------------------------------------------------------------------
# Dense projections: QuACK (CuTe DSL; SM90 wgmma + TMA, cooperative or ping-pong, 2-CTA clusters) GEMMs with
# pinned configs where they are faster than cuBLAS in-layer; cuBLAS through SGLang's dispatch everywhere else.
# Same math as cuBLAS: BF16 operands, FP32 accumulation over K in order, one BF16 rounding (outputs match cuBLAS bit
# for bit). PDL is off: QuACK's early launch_dependents would start the next kernel while the GEMM still runs.
# name: (tile_m, tile_n, pingpong, cluster_m, cluster_n, swap_ab)
QUACK_CFGS = {
    "pp128x208_c12_sw": (128, 208, True, 1, 2, True),
    "pp192x128_c21": (192, 128, True, 2, 1, False),
    "pp128x192_c12_sw": (128, 192, True, 1, 2, True),
    "pp192x128_c12": (192, 128, True, 1, 2, False),
}
# weight -> [(min tokens, max tokens, QuACK config)]; anything else runs cuBLAS. Ranges only where the config is
# faster than cuBLAS across the range; the T = 753 configs win by wave quantization alone, so they stay exact.
# Unpooler on the routed tokens only (QuACK varlen M, a device-side row count) above COMPACT_MIN_TOKENS: tokens with no
# local route have exactly zero expert output, hence an exactly zero unpooler row, which the FFN boundary takes as
# f = 0 without reading it. At T = 753 the full GEMM's exact config is faster, so the compact path starts where the
# router runs beside the pooler.
POOL_GATHER_CFG = (128, 256, False, 1, 1, False)
UNPOOL_VARLEN_CFG = "pp192x128_c12"
DENSE_PLAN = {
    "o": [
        (753, 753, "pp128x192_c12_sw"),
        (2560, 6143, "pp192x128_c21"),
        (6144, 16384, "pp128x208_c12_sw"),
    ],
    "pooler": [(12288, 16384, "pp192x128_c12")],
    "unpooler": [
        (753, 753, "pp128x192_c12_sw")
    ],  # above COMPACT_MIN_TOKENS: UNPOOL_VARLEN_CFG on the routed rows
}


def _quack_setup(device):
    """A plain-epilogue QuACK GEMM launcher (PDL off); every config in DENSE_PLAN is compiled here (the compiled
    kernel takes symbolic M, N, K, so one compile per config)."""
    from quack.epilogue.frontend import gemm_epilogue

    @gemm_epilogue()
    def plain(acc):
        return {"D": acc}

    def run(x, w, out, cfg, cu=None, idx=None):
        """out = x w^T; with cu = [0, count] (device int32) only rows [0, count) (varlen M; no swap_ab there)."""
        tm, tn, pp, cm, cn, sw = cfg
        plain.gemm(
            x,
            w.t() if cu is None else w.t().unsqueeze(0),
            out,
            epi_args={},
            tile_M=tm,
            tile_N=tn,
            cluster_M=cm,
            cluster_N=cn,
            pingpong=pp,
            persistent=True,
            is_dynamic_persistent=False,
            b_kn=True,
            swap_ab=sw,
            cu_seqlens_m=cu,
            A_idx=idx,
            post_init_attrs=(("use_pdl", False),),
        )

    x = torch.zeros((512, 1024), dtype=torch.bfloat16, device=device)
    w = torch.zeros((1024, 1024), dtype=torch.bfloat16, device=device)
    for name in sorted({name for plan in DENSE_PLAN.values() for _, _, name in plan}):
        run(
            x,
            w,
            torch.empty((512, 1024), dtype=torch.bfloat16, device=device),
            QUACK_CFGS[name],
        )
    run(
        x,
        w,
        torch.empty((512, 1024), dtype=torch.bfloat16, device=device),
        QUACK_CFGS[UNPOOL_VARLEN_CFG],
        torch.tensor([0, 512], dtype=torch.int32, device=device),
    )
    run(
        x,
        w,
        torch.empty((512, 1024), dtype=torch.bfloat16, device=device),
        POOL_GATHER_CFG,
        torch.tensor([0, 512], dtype=torch.int32, device=device),
        torch.arange(512, dtype=torch.int32, device=device),
    )
    return run


def _dense(x, name, state):
    w = state["dense"][name]
    tokens = x.shape[0]
    cfg = next(
        (QUACK_CFGS[c] for lo, hi, c in DENSE_PLAN[name] if lo <= tokens <= hi), None
    )
    if cfg is None:
        return _gemm(x, w)
    out = torch.empty((tokens, w.shape[0]), dtype=torch.bfloat16, device=x.device)
    state["quack_run"](x, w, out, cfg)
    return out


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


# ---------------------------------------------------------------------------------------------
# Route bookkeeping: local expert e = (id - local_start) mod 256 when e < 32. Slots are expert-major; inside an
# expert they follow the atomic counts (scheduling order), which changes no value: every route's rows are computed
# independently and the post-norm sums of squares are order-free.


@triton.jit
def _scores(row, idx, multiplier, NE: tl.constexpr):
    """Routing scores of experts idx from a row of hi + lo router logits (hi columns, then lo columns)."""
    return tl.sigmoid((tl.load(row + idx) + tl.load(row + NE + idx)) * multiplier)


@triton.jit
def _top_ids(biased, cols, TOPK: tl.constexpr):
    """The TOPK experts with the largest biased scores, one argmax reduction per pick."""
    ks = tl.arange(0, TOPK)
    ids = tl.zeros((TOPK,), dtype=tl.int32)
    for j in tl.static_range(TOPK):
        idx = tl.argmax(biased, axis=0)
        biased = tl.where(cols == idx, -float("inf"), biased)
        ids = tl.where(ks == j, idx.to(tl.int32), ids)
    return ids


@triton.jit
def _compact_row(local, row_map_ptr, rows_ptr, t):
    """Tokens with a local route get the next compact row (an atomic count; the order changes no value), the rest -1:
    only they have nonzero expert outputs, so only their unpooler rows are computed."""
    routed = tl.sum(local.to(tl.int32), axis=0) > 0
    row = tl.atomic_add(rows_ptr, 1, mask=routed)
    tl.store(row_map_ptr + t, tl.where(routed, row, -1))


@triton.jit
def _route_atomic_kernel(
    logits_ptr,
    logits_stride,
    bias_ptr,
    ls_ptr,
    ids_ptr,
    weights_ptr,
    pos_ptr,
    counts_ptr,
    row_map_ptr,
    rows_ptr,
    multiplier,
    eps,
    NE: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
):
    """MuseSpark routing (as FusedMuseSparkRouting) of one token, plus, for each route to a local expert, its index
    among that expert's routes (an atomic count per expert; the order of routes inside an expert changes no value).
    The picked scores are recomputed from their logits (same expression); one vector atomic covers the local routes."""
    t = tl.program_id(0)
    cols = tl.arange(0, NE)
    row = logits_ptr + t.to(tl.int64) * logits_stride
    biased = _scores(row, cols, multiplier, NE) + tl.load(bias_ptr + cols)
    ls = tl.load(ls_ptr)
    ids = _top_ids(biased, cols, TOPK)
    picked = _scores(row, ids, multiplier, NE)
    total = tl.sum(picked, axis=0)
    e = (ids - ls + NE) % NE
    local = e < E
    pos = tl.atomic_add(
        counts_ptr + tl.where(local, e, 0), tl.full((TOPK,), 1, tl.int32), mask=local
    )
    _compact_row(local, row_map_ptr, rows_ptr, t)
    ks = tl.arange(0, TOPK)
    tl.store(ids_ptr + t * TOPK + ks, ids)
    tl.store(weights_ptr + t * TOPK + ks, picked * (1.0 / (total + eps)))
    tl.store(pos_ptr + t * TOPK + ks, tl.where(local, e * 65536 + pos, -1))


@triton.jit
def _norm_permute_slots_kernel(
    x_ptr,
    x_stride,
    w_ptr,
    pos_ptr,
    counts_ptr,
    slot_of_route_ptr,
    layout_ptr,
    out_ptr,
    ss_ptr,
    n_routes,
    eps,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
):
    """Route slots from the per-expert counts (expert-major, expert e from n_routes - total + prefix[e]),
    then the pre-expert RMSNorm (as F.rms_norm on the BF16 pooler output) written to each local slot.
    x may be the FP32 pooler accumulator: it is rounded to BF16 first, as SGLang's GEMM output is.
    Also zeroes each local route's post-expert-norm sum of squares (the down GEMM adds into it)."""
    t = tl.program_id(0)
    experts = tl.arange(0, E)
    counts = tl.load(counts_ptr + experts)
    offsets = n_routes - tl.sum(counts, axis=0) + tl.cumsum(counts, axis=0) - counts
    if t == 0:
        tl.store(layout_ptr + experts, offsets.to(tl.int64))
        tl.store(layout_ptr + E, n_routes.to(tl.int64))
    cols = tl.arange(0, D)
    x = tl.load(x_ptr + t.to(tl.int64) * x_stride + cols).to(tl.bfloat16).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = ((x * rstd) * tl.load(w_ptr + cols).to(tl.float32)).to(tl.bfloat16)
    ks = tl.arange(0, TOPK)
    codes = tl.load(pos_ptr + t * TOPK + ks)
    local = codes >= 0
    es = tl.where(local, codes // 65536, 0)
    starts = tl.gather(offsets, es, axis=0)
    slots = tl.where(local, starts + codes % 65536, -1)
    tl.store(slot_of_route_ptr + t * TOPK + ks, slots)
    for j in tl.static_range(TOPK):
        slot = tl.sum(tl.where(ks == j, slots, 0), axis=0)
        if slot >= 0:
            tl.store(out_ptr + slot.to(tl.int64) * D + cols, y)
            tl.store(ss_ptr + slot, tl.zeros((), dtype=tl.int64))


@triton.jit
def _route_permute_kernel(
    logits_ptr,
    logits_stride,
    bias_ptr,
    ls_ptr,
    ids_ptr,
    weights_ptr,
    counts_ptr,
    x_ptr,
    x_stride,
    w_ptr,
    slot_of_route_ptr,
    out_ptr,
    ss_ptr,
    row_map_ptr,
    rows_ptr,
    region,
    multiplier,
    eps,
    norm_eps,
    NE: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
):
    """_route_atomic_kernel and _norm_permute_slots_kernel for one token without the expert prefix between them: local
    expert e's routes take rows e * region + (atomic count), so the pre-expert RMSNorm and the slot writes need no other
    token's routing. The norm's loads are independent of the routing and overlap it."""
    t = tl.program_id(0)
    cols = tl.arange(0, NE)
    row = logits_ptr + t.to(tl.int64) * logits_stride
    biased = _scores(row, cols, multiplier, NE) + tl.load(bias_ptr + cols)
    dcols = tl.arange(0, D)
    x = (
        tl.load(x_ptr + t.to(tl.int64) * x_stride + dcols)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    ls = tl.load(ls_ptr)
    ids = _top_ids(biased, cols, TOPK)
    picked = _scores(row, ids, multiplier, NE)
    total = tl.sum(picked, axis=0)
    e = (ids - ls + NE) % NE
    local = e < E
    rank = tl.atomic_add(
        counts_ptr + tl.where(local, e, 0), tl.full((TOPK,), 1, tl.int32), mask=local
    )
    slots = tl.where(local, e * region + rank, -1)
    _compact_row(local, row_map_ptr, rows_ptr, t)
    ks = tl.arange(0, TOPK)
    tl.store(ids_ptr + t * TOPK + ks, ids)
    tl.store(weights_ptr + t * TOPK + ks, picked * (1.0 / (total + eps)))
    tl.store(slot_of_route_ptr + t * TOPK + ks, slots)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + norm_eps)
    y = ((x * rstd) * tl.load(w_ptr + dcols).to(tl.float32)).to(tl.bfloat16)
    for j in tl.static_range(TOPK):
        slot = tl.sum(tl.where(ks == j, slots, 0), axis=0)
        if slot >= 0:
            tl.store(out_ptr + slot.to(tl.int64) * D + dcols, y)
            tl.store(ss_ptr + slot, tl.zeros((), dtype=tl.int64))


@triton.jit
def _norm_sum_kernel(
    y_ptr,
    slot_of_route_ptr,
    weights_ptr,
    norm_w_ptr,
    ss_ptr,
    out_ptr,
    eps,
    counts_ptr,
    row_map_ptr,
    rows_ptr,
    cu_ptr,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
    COMPACT: tl.constexpr,
):
    """Post-expert RMSNorm ((1 + w) folded into norm_w) of each route and the routing-weighted sum per token.
    ss_ptr[slot] = sum_f (bf16(y) * norm_w)^2, accumulated by the down GEMM's epilogue, so no reduction here.
    COMPACT: only routed tokens are written, at their compact rows, and cu_ptr[1] = their count."""
    t = tl.program_id(0)
    if t == 0:
        # The route and row counters are scratch: zero them for the next call (every writer has run by now).
        tl.store(counts_ptr + tl.arange(0, E), tl.zeros((E,), dtype=tl.int32))
        if COMPACT:
            tl.store(cu_ptr + 1, tl.load(rows_ptr))
        tl.store(rows_ptr, 0)
    cols = tl.arange(0, D)
    w = tl.load(norm_w_ptr + cols).to(tl.float32)
    acc = tl.zeros((D,), dtype=tl.float32)
    for j in tl.static_range(TOPK):
        s = tl.load(slot_of_route_ptr + t * TOPK + j)
        if s >= 0:
            ssq = (tl.load(ss_ptr + s).to(tl.float64) * 2.3283064365386963e-10).to(
                tl.float32
            )  # 32.32 fixed: 2^-32
            rstd = tl.rsqrt(ssq / D + eps)
            y = tl.load(y_ptr + s.to(tl.int64) * D + cols).to(tl.float32) * w
            g = tl.load(weights_ptr + t * TOPK + j)
            acc += y * (rstd * g)
    if COMPACT:
        row = tl.load(row_map_ptr + t)
        if row >= 0:
            tl.store(out_ptr + row.to(tl.int64) * D + cols, acc.to(tl.bfloat16))
    else:
        tl.store(out_ptr + t.to(tl.int64) * D + cols, acc.to(tl.bfloat16))


# ---------------------------------------------------------------------------------------------
# CUDA modules. Each comes in two halves: a torch-free .cu with the kernels and their launch (nvcc never parses the
# torch headers, the long pole of a cold build) and a C++ binding with the tensor checks; the ABI header is in both.
_CUDA_FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]


def _cuda_prelude(asm_wait):
    """Device helpers shared by the modules. The mbarrier wait form is chosen per module because the two compile
    differently: a C++ loop over single try_waits (w4moe and fapf: inside their wgmma loops the asm loop costs w4moe
    68 WARPGROUP.ARRIVE + 62 DEPBAR and fapf_fwd ~140 instructions) or the loop inside one asm statement (the
    boundary kernel, which gets an 8-byte stack with the C++ form)."""
    wait = (
        r"""
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
"""
        if asm_wait
        else r"""
DEVI bool mbar_try(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.b32 %0, 1, 0, P1;\n}\n"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok != 0;
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
"""
    )
    return (
        r"""
#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
// Orders this thread's generic shared-memory accesses before its later async-proxy ones (TMA / bulk copies, wgmma).
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
"""
        + wait
    )


# Routed experts (w4moe): one persistent launch runs GEMM1 + SwiGLU, then GEMM2 + the post-expert norm's per-route sum
# of squares (32.32 fixed point, order-free), over an atomic item queue (expert, token tile, 128 weight rows). NVFP4
# weights are repacked losslessly (code words as a GF(2)-linear re-encoding; the E4M3 block scales stay E4M3 bytes) and
# decoded exactly in registers into wgmma A operands; tokens come by TMA. Per CTA: weight and token
# producer threads, two consumer warpgroups (64 weight rows each, FP32 accumulators) and two helper warps that finish
# each tile's epilogue beside the next item's MMAs.
W4_KB = 4096 // 64  # k blocks of 64
W4_CHUNK = (
    2304  # one m64 weight tile's k block: 2048 B of code words, 256 B of E4M3 scales
)


def _wgmma_bf16_def(n):
    """wgmma m64n{n}k16 BF16 x BF16 -> FP32, A from registers, B's descriptor as (lo, hi) words; always accumulates."""
    regs = ", ".join(f"%{i}" for i in range(n // 2))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(n // 2))
    a, k = ", ".join(f"%{n // 2 + i}" for i in range(4)), n // 2 + 4
    return f"""
DEVI void wgmma_n{n}(float* d, const uint32_t* a, uint32_t lo, uint32_t hi) {{
  asm volatile("{{\\n.reg .pred p;\\n.reg .b64 d;\\nsetp.ne.b32 p, %{k + 2}, 0;\\nmov.b64 d, {{%{k}, %{k + 1}}};\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, d, p, 1, 1, 0;\\n}}\\n"
    : {outs}
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(1));
}}
"""


_W4_ABI = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
struct W4Args {
  void* x;                       // [rows, 4096] BF16 routed token rows
  void* act;                     // [arows, 4096] BF16 GEMM1 output
  void* y;                       // [yrows, 4096] BF16 GEMM2 output
  int64_t rows, arows, yrows;
  const uint8_t* w13;
  const float* g13;
  const uint8_t* w2;
  const float* g2;
  const int64_t* layout;         // [33] expert row offsets, or null: fixed regions of `region` rows
  const int* counts;             // [32] routes per expert (regions)
  int region;
  int* ctl;                      // item counter, CTAs done, GEMM1 completions per token tile
  const __nv_bfloat16* wpost;
  unsigned long long* ss;
  int grid;
};
// The fused GEMM1 + SwiGLU + GEMM2 launch on stream.
cudaError_t w4moe_launch(const W4Args& a, cudaStream_t stream);
"""

_W4_CUDA = (
    _W4_ABI
    + r"""
#include <cuda.h>
"""
    + _cuda_prelude(asm_wait=False)
    + r"""
namespace w4moe {
constexpr int K_DIM = 4096, BK = 64, KB = K_DIM / BK, CHUNK = 2304, PAIR = 2 * CHUNK, LDO = 4096;
constexpr int G = 2, WSLOT = G * PAIR;   // a weight slot holds G k blocks of one pair
// An item of weight pair w runs its k blocks from rot_kb(w) on, wrapping (both producers; the consumers follow the
// rings): a token tile's readers start in 2 groups instead of all on the first slot. That spreads the
// start-of-launch requests, while each group's readers still share their token copies under the weight stream
// (8 groups shared too little).
DEVI int rot_kb(int w, int cnt) { return cnt > 128 ? (w & 1) * 32 : 0; }
static_assert(KB == 64, "rot_kb: 2 offsets of 32 k blocks");
constexpr int WS = 5, XS = 3;            // weight slots (10 k blocks), token slots
constexpr int XSLOT = 256 * BK * 2;      // 32 KB: 256 / N k blocks of an N-token tile
constexpr int XESLOT = 32 * BK * 2;      // 4 KB: a 256+r tile's extra rows
constexpr int XSTRIDE = XSLOT + XESLOT;  // 36 KB a token slot: the tile, extra rows at +XSLOT (N = 144: 2 k blocks)
constexpr int NP1 = 64, NP2 = 32;         // weight pairs of GEMM1 / GEMM2
constexpr int STAGE = 32768;             // staging tile per consumer warpgroup: gate + up (2 x 256 x 64 B) / y 256 x 128 B
constexpr int SMEM_X = 0;
constexpr int SMEM_XE = SMEM_X + XSLOT;
constexpr int SMEM_STAGE = SMEM_X + XS * XSTRIDE;
constexpr int SMEM_W = SMEM_STAGE + 2 * STAGE;
constexpr int SMEM_META = SMEM_W + WS * WSLOT;
constexpr int SMEM_BAR = SMEM_META + WS * 16;
constexpr int SMEM_LAYOUT = SMEM_BAR + 2 * (WS + XS) * 8;
constexpr int SMEM_GS = SMEM_LAYOUT + 6 * 34 * 4;     // the experts' global scales: g13 [32], then g2 [32]
constexpr int SMEM_HELP = SMEM_GS + 2 * 32 * 4;       // 2 x int4 helper meta, 2 full + 2 empty barriers
constexpr int SMEM_IQ = SMEM_HELP + 64;               // item queue: 4 x int4, 4 full + 4 empty barriers
constexpr int SMEM_TOTAL = SMEM_IQ + 4 * 16 + 8 * 8 + 1024;
static_assert(SMEM_TOTAL <= 232448, "shared memory");
static_assert(SMEM_HELP % 16 == 0 && SMEM_META % 16 == 0 && SMEM_BAR % 8 == 0 && SMEM_STAGE % 1024 == 0, "alignment");

// One arrive per (converged) warp from its elect.sync leader: no lane predicate for ptxas to see, no extra register.
DEVI void mbar_arrive_warp(uint64_t* bar) {
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
               :: "r"(smem_u32(bar)) : "memory");
}
// The same 16 bytes stored by each warp's leader (every warp of the group stores the same value).
DEVI void sts128_warp(void* dst, int4 v) {
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\n@p st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n}"
               :: "r"(smem_u32(dst)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEVI uint64_t l2_policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t l2_policy_evict_normal() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t l2_policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
      :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// Shared-memory matrix descriptor (128B swizzle, 1024 B stride between 8-row groups), as two words:
// the low word carries the start address (>> 4, 14 bits: never carries for a < 228 KB address).
DEVI uint32_t desc_lo(uint32_t saddr) { return ((saddr & 0x3FFFF) >> 4) | (1u << 16); }
constexpr uint32_t DESC_HI = (1024 >> 4) | (1u << 30);

DEVI uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
DEVI uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}

WGMMA_DEFS
template <int N> DEVI void wgmma_n(float* acc, const uint32_t* a, uint32_t lo) {
  if constexpr (N == 8) wgmma_n8(acc, a, lo, DESC_HI);
  if constexpr (N == 16) wgmma_n16(acc, a, lo, DESC_HI);
  if constexpr (N == 32) wgmma_n32(acc, a, lo, DESC_HI);
  if constexpr (N == 64) wgmma_n64(acc, a, lo, DESC_HI);
  if constexpr (N == 128) wgmma_n128(acc, a, lo, DESC_HI);
  if constexpr (N == 48) wgmma_n48(acc, a, lo, DESC_HI);
  if constexpr (N == 96) wgmma_n96(acc, a, lo, DESC_HI);
  if constexpr (N == 72) wgmma_n72(acc, a, lo, DESC_HI);
  if constexpr (N == 144) wgmma_n144(acc, a, lo, DESC_HI);
  if constexpr (N == 160) wgmma_n160(acc, a, lo, DESC_HI);
  if constexpr (N == 176) wgmma_n176(acc, a, lo, DESC_HI);
  if constexpr (N == 224) wgmma_n224(acc, a, lo, DESC_HI);
  if constexpr (N == 192) wgmma_n192(acc, a, lo, DESC_HI);
  if constexpr (N == 256) wgmma_n256(acc, a, lo, DESC_HI);
}

// Shifts as mul.lo (ptxas: IMAD.SHL, which issues beside the LOP3s).
DEVI uint32_t mul_lo(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.lo.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// The four BF16x2 A registers of one k16 step from its code word (pack_weights stores F^-1 T): each half holds the
// code's sign at bit 15 and its 3 magnitude bits at bits 6-8, i.e. exactly code * 2^-126.
DEVI void decode_word(uint32_t q, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = q & M;
  a[1] = mul_lo(q, 8u) & M;
  a[2] = (mul_lo(q, 2u) ^ mul_lo(q, 64u)) & M;
  a[3] = (mul_lo(q, 4u) ^ (q >> 3)) & M;
}
// x * {h, h}, h = half H of s (ptxas folds the half into the HMUL2 operand selector).
template <int H> DEVI uint32_t bmul2_bc(uint32_t x, uint32_t s) {
  uint32_t r;
  if constexpr (H == 0)
    asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {l, l};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(x), "r"(s));
  else
    asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {h, h};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(x), "r"(s));
  return r;
}
// One k16 step: rows r (registers 0, 2) and r + 8 (1, 3) times their group scales (half H of s0 / s8).
template <int H> DEVI void decode_step(uint32_t q, uint32_t s0, uint32_t s8, uint32_t (&A)[4]) {
  uint32_t t[4];
  decode_word(q, t);
  A[0] = bmul2_bc<H>(t[0], s0); A[1] = bmul2_bc<H>(t[1], s8); A[2] = bmul2_bc<H>(t[2], s0); A[3] = bmul2_bc<H>(t[3], s8);
}

// Four E4M3 block scales (bytes 0..3 of w) -> {bytes 0, 1} and {bytes 2, 3} as BF16x2 of scale * 2^118, the values
// decode_step multiplies by. E4M3 -> f16 is exact (every E4M3 value, subnormals included, is an f16 normal with at most
// 3 mantissa bits), so f16 >> 3 is that value's BF16 pattern times 2^-112 (exponent bias 15 vs 127, mantissa bits
// aligned; the upper half's 3 dropped bits are zero, so nothing crosses halves) and + 230 in each exponent field makes
// it scale * 2^118. prepare() stores every scale non-negative and zeroes the codes of zero-scale blocks (pack_weights),
// so the constant also being added to a zero scale multiplies only zero codes.
DEVI void scales_bf16(uint32_t w, uint32_t& lo, uint32_t& hi) {
  uint32_t a, b;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(a), "=r"(b) : "r"(w));
  lo = (a >> 3) + 0x73007300u;
  hi = (b >> 3) + 0x73007300u;
}
// The BF16x2 scale registers of one k block from its 8 scale bytes (row r: groups 0..3, then row r + 8: groups 0..3):
// x = row r groups 0, 1; y = row r groups 2, 3; z, w = the same for row r + 8.
DEVI uint4 scales_kb(uint2 s8) {
  uint4 sc;
  scales_bf16(s8.x, sc.x, sc.y);
  scales_bf16(s8.y, sc.z, sc.w);
  return sc;
}

// chunk: shared address of this warpgroup's 2304-byte chunk. Codes: thread tid's 4 words at tid * 16 (word s = k16
// step s). Scales at 2048 + (warp * 8 + quad) * 8: the E4M3 bytes for row r (groups 0..3) then row r + 8 (groups 0..3).
// LAST: this is the slot's last k block; the cross-proxy fence goes right after its loads, where the warp waits for the
// loaded values anyway (the fence's MEMBAR then costs no extra stall), before the slot's release.
template <bool LAST = false>
DEVI void decode_kb(uint32_t chunk, int tid, uint32_t (&A)[4][4]) {
  const int warp = tid >> 5, quad = (tid & 31) >> 2;
  const uint4 q = lds128(chunk + tid * 16);
  const uint2 s8 = lds64(chunk + 2048 + (warp * 8 + quad) * 8);
  if constexpr (LAST) fence_proxy_async();
  const uint4 sc = scales_kb(s8);
  decode_step<0>(q.x, sc.x, sc.z, A[0]);
  decode_step<1>(q.y, sc.x, sc.z, A[1]);
  decode_step<0>(q.z, sc.y, sc.w, A[2]);
  decode_step<1>(q.w, sc.y, sc.w, A[3]);
}

template <int N>
DEVI void issue_kb(float* acc, const uint32_t (&A)[4][4], uint32_t xs) {
  const uint32_t d0 = desc_lo(xs);
  wg_fence();
#pragma unroll
  for (int s = 0; s < 4; ++s) wgmma_n<N>(acc, A[s], d0 + 2 * s);
  wg_commit();
}

template <int N>
DEVI void issue_kb_x(float* acc, float* acc2, const uint32_t (&A)[4][4], uint32_t xs, uint32_t xe) {
  const uint32_t d0 = desc_lo(xs), d1 = desc_lo(xe);
  wg_fence();
#pragma unroll
  for (int s = 0; s < 4; ++s) { wgmma_n<N>(acc, A[s], d0 + 2 * s); wgmma_n<32>(acc2, A[s], d1 + 2 * s); }
  wg_commit();
}

struct Rings {
  uint8_t* x; uint8_t* xe; uint8_t* w; uint64_t* fx; uint64_t* ex; uint64_t* fw; uint64_t* ew; int4* meta;
};
struct Pos { int ws; uint32_t wph; int xs; uint32_t xph; };

DEVI void next_w(Pos& p) { if (++p.ws == WS) { p.ws = 0; p.wph ^= 1; } }
DEVI void next_x(Pos& p) { if (++p.xs == XS) { p.xs = 0; p.xph ^= 1; } }

// Token width N; M k blocks per token slot (M = 256 / N, 1 for N = 192). On entry p.ws is the item's first weight
// slot (already waited by the caller), on exit the next item's first slot. A weight slot is released right after
// its last k block is decoded. EXTRA: a 256+r tile (M = 1), whose extra rows' n32 wgmma share each decoded A (acc2).
template <int N, int M, bool EXTRA>
DEVI void mainloop_t(float* acc, float* acc2, const Rings& R, Pos& p, int c, int tid) {
  uint32_t A[2][4][4];
  const uint32_t wbase = smem_u32(R.w) + c * CHUNK, xbase = smem_u32(R.x), xebase = smem_u32(R.xe);
  decode_kb(wbase + p.ws * WSLOT, tid, A[0]);
  int prev_x = -1;
#pragma unroll 1
  for (int kb = 0; kb < KB; kb += 2) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k = kb + h;
      if (k % M == 0) mbar_wait(&R.fx[p.xs], p.xph);
      if constexpr (EXTRA) issue_kb_x<N>(acc, acc2, A[h], xbase + p.xs * XSTRIDE, xebase + p.xs * XSTRIDE);
      else issue_kb<N>(acc, A[h], xbase + p.xs * XSTRIDE + (k % M) * (N * 128));
      wg_wait<1>();
      if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
      prev_x = -1;
      if (k % M == M - 1) { prev_x = p.xs; next_x(p); }
      const int kn = k + 1;
      if (kn < KB) {
        const int gi = kn % G;
        if (gi == 0) mbar_wait(&R.fw[p.ws], p.wph);
        if (gi == G - 1) decode_kb<true>(wbase + p.ws * WSLOT + gi * PAIR, tid, A[h ^ 1]);
        else decode_kb(wbase + p.ws * WSLOT + gi * PAIR, tid, A[h ^ 1]);
        if (gi == G - 1) {
          __syncwarp();
          mbar_arrive_warp(&R.ew[p.ws]);
          next_w(p);
        }
      }
    }
  }
  wg_wait<0>();
  if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
}
// N <= 64 items (M = 8 / 4 k blocks per token slot): one loop iteration per token slot, its M k blocks unrolled. The
// code words and scales of 4 k blocks (2 weight slots) load in one batch as soon as both slots are full; both slots
// are then fenced and released at once and every decode reads registers (a load per k block would queue behind the
// tensor core's shared-memory reads of the group in flight, and the next wgmma.fence would wait for it). Sequence per
// k block: issue k, wait<1>, release the token slot whose last k block was k - 1, then (k + 1 < KB) load the next
// batch if k + 1 starts one, decode k + 1.
struct KbCodes { uint4 q, sc; };
// A value ptxas cannot share with other code: the batch's per-thread offsets are computed here, not reused from the
// wide loops' address math (shared, they change the wide loops' code).
DEVI uint32_t opaque(uint32_t x) { asm volatile("mov.b32 %0, %0;" : "+r"(x)); return x; }
DEVI void decode_codes(const KbCodes& c, uint32_t (&A)[4][4]) {
  decode_step<0>(c.q.x, c.sc.x, c.sc.z, A[0]);
  decode_step<1>(c.q.y, c.sc.x, c.sc.z, A[1]);
  decode_step<0>(c.q.z, c.sc.y, c.sc.w, A[2]);
  decode_step<1>(c.q.w, c.sc.y, c.sc.w, A[3]);
}
// The 4 k blocks of weight slots p.ws and the next (the first already waited when `waited`), then both released.
DEVI void load_batch4(const Rings& R, Pos& p, uint32_t wbase, int tid, KbCodes (&bt)[4], bool waited) {
  // codes: thread tid's 4 words at tid * 16; scales at 2048 + (warp * 8 + quad) * 8 (decode_kb's layout), converted
  // to BF16x2 here, a batch ahead of their decode
  const uint32_t qo = opaque(tid * 16), so = opaque(2048 + ((tid >> 5) * 8 + ((tid & 31) >> 2)) * 8);
  if (!waited) mbar_wait(&R.fw[p.ws], p.wph);
  const int s0 = p.ws;
  uint32_t ch = wbase + p.ws * WSLOT;
  bt[0] = KbCodes{lds128(ch + qo), scales_kb(lds64(ch + so))};
  bt[1] = KbCodes{lds128(ch + PAIR + qo), scales_kb(lds64(ch + PAIR + so))};
  next_w(p);
  mbar_wait(&R.fw[p.ws], p.wph);
  ch = wbase + p.ws * WSLOT;
  bt[2] = KbCodes{lds128(ch + qo), scales_kb(lds64(ch + so))};
  bt[3] = KbCodes{lds128(ch + PAIR + qo), scales_kb(lds64(ch + PAIR + so))};
  fence_proxy_async();   // generic reads of both slots, before the async-proxy refills
  __syncwarp();
  mbar_arrive_warp(&R.ew[s0]);
  mbar_arrive_warp(&R.ew[p.ws]);
  next_w(p);
}
template <int N, int M>
DEVI void mainloop_b(float* acc, const Rings& R, Pos& p, int c, int tid) {
  static_assert(G == 2 && M % 4 == 0 && KB % M == 0, "4-k-block batches in slot-unrolled iterations");
  uint32_t A[2][4][4];
  KbCodes bt[4];
  const uint32_t wbase = smem_u32(R.w) + c * CHUNK, xbase = smem_u32(R.x);
  load_batch4(R, p, wbase, tid, bt, true);   // the item's first weight slot was waited by the caller
  decode_codes(bt[0], A[0]);
  int prev_x = -1;
#pragma unroll 1
  for (int kb = 0; kb < KB; kb += M) {
    mbar_wait(&R.fx[p.xs], p.xph);
    const uint32_t xs = xbase + p.xs * XSTRIDE;
#pragma unroll
    for (int j = 0; j < M; ++j) {
      issue_kb<N>(acc, A[j & 1], xs + j * (N * 128));
      wg_wait<1>();
      if (j == 0 && prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
      if (j == M - 1) { prev_x = p.xs; next_x(p); }
      if (j < M - 1 || kb + M < KB) {
        if (((j + 1) & 3) == 0) load_batch4(R, p, wbase, tid, bt, false);
        decode_codes(bt[(j + 1) & 3], A[(j + 1) & 1]);
      }
    }
  }
  wg_wait<0>();
  if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
}
// Wide items up to MB_MAX_N tokens (M = 1 / 2 k blocks per token slot): code words of 4 k blocks per batch, as
// mainloop_b, so no code load queues behind an MMA group's shared-memory reads; token slots turn over inside the
// 4-k-block iteration. Sequence per k block: (k % M == 0: wait its token slot) issue k, wait<1>, release the token slot
// whose last k block was k - 1, then (k + 1 < KB) load the next batch if k + 1 starts one, decode k + 1.
template <int N, int M>
DEVI void mainloop_m(float* acc, const Rings& R, Pos& p, int c, int tid) {
  static_assert((M == 1 || M == 2) && KB % 4 == 0, "4-k-block batches over 1- / 2-k-block token slots");
  uint32_t A[2][4][4];
  KbCodes bt[4];
  const uint32_t wbase = smem_u32(R.w) + c * CHUNK, xbase = smem_u32(R.x);
  load_batch4(R, p, wbase, tid, bt, true);   // the item's first slot was waited by the caller
  decode_codes(bt[0], A[0]);
  int prev_x = -1;
#pragma unroll 1
  for (int kb = 0; kb < KB; kb += 4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j % M == 0) mbar_wait(&R.fx[p.xs], p.xph);
      issue_kb<N>(acc, A[j & 1], xbase + p.xs * XSTRIDE + (j % M) * (N * 128));
      wg_wait<1>();
      if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
      prev_x = -1;
      if (j % M == M - 1) { prev_x = p.xs; next_x(p); }
      if (j < 3 || kb + 4 < KB) {
        if (j == 3) load_batch4(R, p, wbase, tid, bt, false);
        decode_codes(bt[(j + 1) & 3], A[(j + 1) & 1]);
      }
    }
  }
  wg_wait<0>();
  if (prev_x >= 0) mbar_arrive_warp(&R.ex[prev_x]);
}
// Wider items (N >= 160: one k block a token slot) measured no faster on mainloop_m: their token-slot waits,
// not code loads, limit them.
constexpr int MB_MAX_N = 144;   // widest item on mainloop_m
template <int N, int M>
DEVI void mainloop(float* acc, const Rings& R, Pos& p, int c, int tid) {
  if constexpr (M >= 4) mainloop_b<N, M>(acc, R, p, c, tid);
  else if constexpr (N <= MB_MAX_N) mainloop_m<N, M>(acc, R, p, c, tid);
  else mainloop_t<N, M, false>(acc, nullptr, R, p, c, tid);
}

DEVI int n_variant(int rows) {
  return rows <= 8 ? 8 : rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 48 ? 48 : rows <= 64 ? 64 : rows <= 72 ? 72 : rows <= 96 ? 96 : rows <= 128 ? 128 : rows <= 144 ? 144 : rows <= 160 ? 160 : rows <= 176 ? 176 : rows <= 192 ? 192 : rows <= 224 ? 224 : 256;   // the smallest instantiated width
}
DEVI int kb_per_slot(int nv) { return nv <= 32 ? 8 : nv <= 72 ? 4 : nv <= 144 ? 2 : 1; }   // run_item's M

struct Item { int expert, row0, rows, wtile; };

// Remainder folding: r = cnt % 256 <= 128 rows go to the last a = ceil(r / 32) full tiles (if there are a).
DEVI int absorbed(int cnt) {
  const int q = cnt >> 8, r = cnt & 255, a = (r + 31) >> 5;
  return (r > 0 && r <= 128 && a <= q) ? a : 0;
}
DEVI int n_tiles(int cnt) { return absorbed(cnt) ? (cnt >> 8) : (cnt + 255) >> 8; }
DEVI void tile_rows(int cnt, int t, int& off, int& rows) {
  const int a = absorbed(cnt);
  if (a == 0) { off = t * 256; rows = min(256, cnt - t * 256); return; }
  const int q = cnt >> 8, r = cnt & 255, j = t - (q - a);
  off = t * 256 + 32 * max(0, j);
  rows = 256 + (j < 0 ? 0 : (j < a - 1 ? 32 : r - 32 * (a - 1)));
}

// Item i of a phase with NT weight pairs: experts in s_order (token count, descending), each expert's tiles in
// bands of two, every weight pair of a band in turn (the band's tiles share the pair's weights in L2).
template <int NT>
DEVI Item decode_item(int i, const int* s_start, const int* s_count, const int* s_prefix, const int* s_order) {
  constexpr int BAND = 2;
  int lo = 0;   // the expert slot: largest lo with s_prefix[lo] <= i (callers pass i < s_prefix[32])
#pragma unroll
  for (int step = 16; step > 0; step >>= 1)
    if (s_prefix[lo + step] <= i) lo += step;
  const int e = s_order[lo];
  const int li = i - s_prefix[lo];
  const int tiles = n_tiles(s_count[e]);
  const int band = li / (BAND * NT);
  const int bi = li - band * BAND * NT;
  const int width = min(BAND, tiles - band * BAND);
  const int wtile = bi / width;
  const int tile = band * BAND + (bi - wtile * width);
  int off, nrows;
  tile_rows(s_count[e], tile, off, nrows);
  return Item{e, s_start[e] + off, nrows, wtile};
}

DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEVI void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
               :: "l"(map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
DEVI void stsm_x1_trans(uint32_t addr, uint32_t r) {   // lanes 0-7 give the row addresses
  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};" :: "r"(addr), "r"(r) : "memory");
}
DEVI void stsm_x2_trans(uint32_t addr, const uint32_t (&r)[2]) {   // lanes 0-15 give the row addresses
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");
}
DEVI void stsm_x4_trans(uint32_t addr, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
DEVI uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

// Consumer -> helper handoff of one staged tile: full / empty mbarriers, the tile's meta, the consumer's phase.
struct Help { uint64_t* full; uint64_t* empty; int4* meta; uint32_t ph; };

DEVI uint32_t swiglu2(uint32_t gw, uint32_t uw) {
  float o[2];
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const float gate = __uint_as_float(v ? (gw & 0xFFFF0000u) : (gw << 16));
    const float up = __uint_as_float(v ? (uw & 0xFFFF0000u) : (uw << 16));
    o[v] = gate / (1.f + __expf(-gate)) * up;
  }
  return pack_bf16x2(o[0], o[1]);
}

// GEMM1 consumer epilogue: gate and up rounded to BF16 into the staging tile as token rows of 32 features (64 B,
// 16-byte chunk c at c ^ ((row >> 1) & 3)); gate at +0, up at +16 KB. The helper warp does the rest.
// Weight rows of tile t: gate in row r, up in row r + 8 of feature 32 t + 8 warp + (r & 7).
template <int N>
DEVI void epilogue_gu(const float* acc, int4 m, int tile, float g, int tid, uint32_t stage, Help& hp) {
  const int warp = tid >> 5, lane = tid & 31;
  mbar_wait(hp.empty, hp.ph ^ 1);          // the helper has read the previous item's tiles
#pragma unroll
  for (int s = 0; s < N / 32; ++s) {
    uint32_t wg4[4], wu4[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int jj = 4 * s + k;
      wg4[k] = pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g);
      wu4[k] = pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g);
    }
    const int tok = 32 * s + lane;
    const uint32_t off = tok * 64 + 16 * (warp ^ ((tok >> 1) & 3));
    stsm_x4_trans(stage + off, wg4);
    stsm_x4_trans(stage + 16384 + off, wu4);
  }
  if constexpr (N % 32 >= 16) {   // 16 tokens past the 32-token groups: two 8x8 matrices per register pair
    constexpr int s = N / 32;
    uint32_t wg2[2], wu2[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int jj = 4 * s + k;
      wg2[k] = pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g);
      wu2[k] = pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g);
    }
    const int tok = 32 * s + (lane & 15);
    const uint32_t off = tok * 64 + 16 * (warp ^ ((tok >> 1) & 3));
    stsm_x2_trans(stage + off, wg2);
    stsm_x2_trans(stage + 16384 + off, wu2);
  }
  if constexpr (N % 16 == 8) {    // the last 8 tokens (all of them at N = 8): one 8x8 matrix per register
    constexpr int tail = N - 8, jj = tail / 8;
    const int tok = tail + (lane & 7);
    const uint32_t off = tok * 64 + 16 * (warp ^ ((tok >> 1) & 3));
    stsm_x1_trans(stage + off, pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g));
    stsm_x1_trans(stage + 16384 + off, pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g));
  }
  sts128_warp(hp.meta, make_int4(m.y, m.z, tile, m.x));
  mbar_arrive(hp.full);
  hp.ph ^= 1;
}

// GEMM2 consumer epilogue. Rows i / i + 8 of warp w's 16 rows are features 16w + i / 16w + 8 + i of this m64 tile;
// a thread holds tokens 8 jj + 2q + {0, 1} of each: two m8n8 fragments [8 features x 8 tokens] per jj, written by
// stmatrix.trans as token rows of 8 features into the staging tile (128-byte rows, SWIZZLE_128B: 16-byte chunk c
// at c ^ (row & 7)). The helper warp stores the tile (TMA) and adds the sums of squares. xflag: folded extra rows
// (count << 18) whose y the consumer already stored.
template <int N>
DEVI void epilogue_down(const float* acc, int4 m, int tile, float g, int tid, uint32_t stage, Help& hp, int xflag = 0) {
  const int warp = tid >> 5, lane = tid & 31;
  mbar_wait(hp.empty, hp.ph ^ 1);          // the helper's stores have read the previous tile
#pragma unroll
  for (int s = 0; s < N / 32; ++s) {
    uint32_t wa[4], wb[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int jj = 4 * s + k;
      wa[k] = pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g);
      wb[k] = pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g);
    }
    const int tok = 32 * s + lane;          // matrix (lane >> 3), row (lane & 7)
    stsm_x4_trans(stage + tok * 128 + 16 * ((2 * warp) ^ (tok & 7)), wa);
    stsm_x4_trans(stage + tok * 128 + 16 * ((2 * warp + 1) ^ (tok & 7)), wb);
  }
  if constexpr (N % 32 >= 16) {   // 16 tokens past the 32-token groups
    constexpr int s = N / 32;
    uint32_t wa[2], wb[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int jj = 4 * s + k;
      wa[k] = pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g);
      wb[k] = pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g);
    }
    const int tok = 32 * s + (lane & 15);
    stsm_x2_trans(stage + tok * 128 + 16 * ((2 * warp) ^ (tok & 7)), wa);
    stsm_x2_trans(stage + tok * 128 + 16 * ((2 * warp + 1) ^ (tok & 7)), wb);
  }
  if constexpr (N % 16 == 8) {    // the last 8 tokens
    constexpr int tail = N - 8, jj = tail / 8;
    const int tok = tail + (lane & 7);
    stsm_x1_trans(stage + tok * 128 + 16 * ((2 * warp) ^ (tok & 7)), pack_bf16x2(acc[4 * jj] * g, acc[4 * jj + 1] * g));
    stsm_x1_trans(stage + tok * 128 + 16 * ((2 * warp + 1) ^ (tok & 7)),
                  pack_bf16x2(acc[4 * jj + 2] * g, acc[4 * jj + 3] * g));
  }
  fence_proxy_async();                      // this thread's writes, before the helper's TMA reads them
  sts128_warp(hp.meta, make_int4(m.y, m.z, tile, m.x | (1 << 16) | xflag));
  mbar_arrive(hp.full);
  hp.ph ^= 1;
}

// Order-independent accumulation: each partial sum of squares is converted to 32.32 fixed point and added with an
// integer atomic, so the total is exact and does not depend on which tile finishes first.
DEVI void red_add_fx(unsigned long long* p, float v) {
  const unsigned long long q = (unsigned long long)__float2ll_rn(v * 4294967296.0f);
  asm volatile("red.global.add.u64 [%0], %1;" :: "l"(p), "l"(q) : "memory");
}

// The extra (<= 32) rows of a 256+r tile, stored from registers with the helper's rounding (the helper adds the
// GEMM2 rows' sums of squares from the stored y). GEMM1: gate in row r, up in row r + 8 of feature
// 32 tile + 8 warp + (lane >> 2), the helper's SwiGLU expression. GEMM2: rows r / r + 8 are features
// 64 tile + 16 warp + (lane >> 2) and + 8.
template <bool SWIGLU>
DEVI void epilogue_extra(const float* acc2, int4 mx, int tile, float g, int tid, __nv_bfloat16* __restrict__ out) {
  const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int tok = jj * 8 + 2 * (lane & 3) + v;
      const float a = acc2[4 * jj + v] * g, b = acc2[4 * jj + 2 + v] * g;
      __nv_bfloat16* row = out + (size_t)(mx.y + tok) * LDO;
      if (tok < mx.z) {
        if constexpr (SWIGLU) {
          const float gate = __bfloat162float(__float2bfloat16_rn(a));
          const float up = __bfloat162float(__float2bfloat16_rn(b));
          row[tile * 32 + warp * 8 + (lane >> 2)] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
        } else {
          row[tile * 64 + warp * 16 + (lane >> 2)] = __float2bfloat16_rn(a);
          row[tile * 64 + warp * 16 + 8 + (lane >> 2)] = __float2bfloat16_rn(b);
        }
      }
    }
  }
}

// One lane's partial sum of squares over 8 consecutive features (one 16-byte chunk of a y row), fixed order.
DEVI float ss_chunk(const uint4 v, const float* wf) {
  const uint32_t vq[4] = {v.x, v.y, v.z, v.w};
  float p = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float z0 = __fmul_rn(__uint_as_float(vq[e] << 16), wf[2 * e]);
    const float z1 = __fmul_rn(__uint_as_float(vq[e] & 0xFFFF0000u), wf[2 * e + 1]);
    p = __fmaf_rn(z0, z0, p);
    p = __fmaf_rn(z1, z1, p);
  }
  return p;
}
// The 8-lane tree that turns ss_chunk partials into one partial per token and 64-column tile.
DEVI float ss_tree(float p) {
  p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 1));
  p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 2));
  return __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 4));
}

DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

template <int N, int M>
DEVI void run_item(float* acc, const Rings& R, Pos& p, int c, int ctid, int4 m, int ph, int tile, float g, uint32_t stage,
                   Help& hp) {
  mainloop<N, M>(acc, R, p, c, ctid);
  if (ph) epilogue_down<N>(acc, m, tile, g, ctid, stage, hp);
  else epilogue_gu<N>(acc, m, tile, g, ctid, stage, hp);
}

// x maps xN: token tiles of x for GEMM1, aN: of act for GEMM2 (N-row boxes of 64 columns); ymap: y stores.
// ctl: [0] item counter, [1] CTAs done, [2 ...] GEMM1 completions per token tile (expert e's tiles from s_tile0[e]);
// zero on entry, zero on exit.
__global__ void __launch_bounds__(384, 1)
moe_kernel(const __grid_constant__ CUtensorMap x8, const __grid_constant__ CUtensorMap a8,
           const __grid_constant__ CUtensorMap x16, const __grid_constant__ CUtensorMap a16,
           const __grid_constant__ CUtensorMap x32, const __grid_constant__ CUtensorMap x64,
           const __grid_constant__ CUtensorMap x48, const __grid_constant__ CUtensorMap a48,
           const __grid_constant__ CUtensorMap x96, const __grid_constant__ CUtensorMap a96,
           const __grid_constant__ CUtensorMap x72, const __grid_constant__ CUtensorMap a72,
           const __grid_constant__ CUtensorMap x144, const __grid_constant__ CUtensorMap a144,
           const __grid_constant__ CUtensorMap x160, const __grid_constant__ CUtensorMap a160,
           const __grid_constant__ CUtensorMap x176, const __grid_constant__ CUtensorMap a176,
           const __grid_constant__ CUtensorMap x224, const __grid_constant__ CUtensorMap a224,
           const __grid_constant__ CUtensorMap x128, const __grid_constant__ CUtensorMap x192,
           const __grid_constant__ CUtensorMap x256, const __grid_constant__ CUtensorMap a32,
           const __grid_constant__ CUtensorMap a64, const __grid_constant__ CUtensorMap a128,
           const __grid_constant__ CUtensorMap a192, const __grid_constant__ CUtensorMap a256,
           const __grid_constant__ CUtensorMap ymap,
           const uint8_t* __restrict__ w13, const float* __restrict__ g13,
           const uint8_t* __restrict__ w2, const float* __restrict__ g2,
           const int64_t* __restrict__ layout, const int* __restrict__ counts, int region, int* __restrict__ ctl,
           __nv_bfloat16* __restrict__ act, __nv_bfloat16* __restrict__ y,
           const __nv_bfloat16* __restrict__ wpost, unsigned long long* __restrict__ ssum) {
  int* done = ctl + 2;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // pointer arithmetic keeps it shared
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + SMEM_BAR);
  Rings R;
  R.x = smem + SMEM_X;
  R.xe = smem + SMEM_XE;
  R.w = smem + SMEM_W;
  R.fw = bars;
  R.ew = bars + WS;
  R.fx = bars + 2 * WS;
  R.ex = bars + 2 * WS + XS;
  R.meta = reinterpret_cast<int4*>(smem + SMEM_META);
  int* s_start = reinterpret_cast<int*>(smem + SMEM_LAYOUT);
  int* s_count = s_start + 34;
  int* s_prefix = s_count + 34;
  int* s_order = s_prefix + 34;
  int* s_prefix2 = s_order + 34;
  int* s_tile0 = s_prefix2 + 34;   // [33]: expert e's first token tile (index order), total
  float* s_g = reinterpret_cast<float*>(smem + SMEM_GS);   // [64]: g13, then g2, per expert
  const int tid = threadIdx.x;
  const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);   // provably warp-uniform role (canonical_warp_group_idx)
  volatile int4* iq = reinterpret_cast<volatile int4*>(smem + SMEM_IQ);
  uint64_t* iq_full = reinterpret_cast<uint64_t*>(smem + SMEM_IQ + 4 * 16);
  uint64_t* iq_empty = iq_full + 4;
  int4* h_meta = reinterpret_cast<int4*>(smem + SMEM_HELP);
  uint64_t* h_full = reinterpret_cast<uint64_t*>(smem + SMEM_HELP + 32);
  uint64_t* h_empty = h_full + 2;

  if (tid < 32) {
    // Expert layout, order (token count descending, then index) and per-phase item prefix sums.
    // Experts' rows: contiguous runs (layout prefix), or fixed regions of `region` rows (expert e from e * region).
    const int start = region ? tid * region : (int)layout[tid];
    const int cnt = region ? counts[tid] : (int)(layout[tid + 1] - layout[tid]);
    s_start[tid] = start;
    s_count[tid] = cnt;
    // read by every item's header: from global memory there, the warp-uniform value's register move waited out a
    // full load round trip before the item's first MMA
    s_g[tid] = g13[tid];
    s_g[32 + tid] = g2[tid];
    int t_incl = n_tiles(cnt);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, t_incl, o);
      if (tid >= o) t_incl += a;
    }
    s_tile0[tid + 1] = t_incl;
    if (tid == 0) s_tile0[0] = 0;
    int rank = 0;
#pragma unroll 8   // fully unrolled, ptxas hoists all 32 shuffles and spills (this code shares the producers' 40 registers)
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, cnt, j);
      rank += (cj > cnt) || (cj == cnt && j < tid);
    }
    s_order[rank] = tid;
    __syncwarp();
    const int e = s_order[tid];
    const int tl = n_tiles(__shfl_sync(0xffffffffu, cnt, e));
    int v = tl * NP1, v2 = tl * NP2;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, v, o), b = __shfl_up_sync(0xffffffffu, v2, o);
      if (tid >= o) { v += a; v2 += b; }
    }
    s_prefix[tid + 1] = v;
    s_prefix2[tid + 1] = v2;
    if (tid == 0) { s_prefix[0] = 0; s_prefix2[0] = 0; }
  }
  if (tid == 32) {
    for (int s = 0; s < WS; ++s) { mbar_init(&R.fw[s], 1); mbar_init(&R.ew[s], 8); }
    for (int s = 0; s < XS; ++s) { mbar_init(&R.fx[s], 1); mbar_init(&R.ex[s], 8); }
    for (int s = 0; s < 4; ++s) { mbar_init(&iq_full[s], 1); mbar_init(&iq_empty[s], 1); }
    for (int s = 0; s < 2; ++s) { mbar_init(&h_full[s], 128); mbar_init(&h_empty[s], 32); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int n0 = s_prefix[32];
  const int n_items = n0 + s_prefix2[32];

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    if (tid == 0) {
      // Weight producer: claims items, hands them to the token producer, streams their weight slots.
      Pos p{0, 0, 0, 0};
      int qs = 0;
      uint32_t qph = 0;
      // Weights of an expert with one band of token tiles are read once: evict_first. With more bands each pair is
      // re-read once per band, so its lines keep the normal policy.
      const uint64_t wpol_once = l2_policy_evict_first(), wpol_reread = l2_policy_evict_normal();
      // After a narrow item the next one is claimed while its 4th-last weight slot streams: the round trip stays off
      // the item boundary (narrow items release weight slots in pairs, so the ring's lead there is short).
      int i_next = atomicAdd(ctl, 1);
      while (true) {
        const int i = i_next;
        const int ph = i >= n0 ? 1 : 0;
        Item it{-1, 0, 0, 0};
        if (i < n_items) {
          if (ph == 0) it = decode_item<NP1>(i, s_start, s_count, s_prefix, s_order);
          else it = decode_item<NP2>(i - n0, s_start, s_count, s_prefix2, s_order);
        }
        const int tag = it.wtile | (ph << 16);
        mbar_wait(&iq_empty[qs], qph ^ 1);
        iq[qs].x = it.expert; iq[qs].y = it.row0; iq[qs].z = it.rows; iq[qs].w = tag;
        mbar_arrive(&iq_full[qs]);
        if (++qs == 4) { qs = 0; qph ^= 1; }
        if (it.expert < 0) {
          mbar_wait(&R.ew[p.ws], p.wph ^ 1);
          R.meta[p.ws] = make_int4(-1, 0, 0, 0);
          mbar_arrive(&R.fw[p.ws]);
          break;
        }
        const uint8_t* wsrc = ph == 0 ? w13 + ((size_t)it.expert * NP1 + it.wtile) * KB * PAIR
                                      : w2 + ((size_t)it.expert * NP2 + it.wtile) * KB * PAIR;
        const uint64_t wpol = n_tiles(s_count[it.expert]) <= 2 ? wpol_once : wpol_reread;
        const int rot = rot_kb(it.wtile, s_count[it.expert]);
        const bool claim_early = it.rows <= 64;   // narrow items (wide ones keep the claim at the item's end)
        for (int kb = 0; kb < KB; kb += G) {
          mbar_wait(&R.ew[p.ws], p.wph ^ 1);
          if (kb == 0) R.meta[p.ws] = make_int4(it.expert, it.row0, it.rows, tag);
          mbar_expect_tx(&R.fw[p.ws], (uint32_t)WSLOT);
          bulk_load(R.w + p.ws * WSLOT, wsrc + (size_t)((kb + rot) & (KB - 1)) * PAIR, WSLOT, &R.fw[p.ws], wpol);
          next_w(p);
          if (claim_early && kb == KB - 4 * G) i_next = atomicAdd(ctl, 1);
        }
        if (!claim_early) i_next = atomicAdd(ctl, 1);
      }
    } else if (tid == 32) {
      // Token producer: follows the item queue. A GEMM2 tile waits for its 2 x 64 GEMM1 completions.
      Pos p{0, 0, 0, 0};
      int qs = 0;
      uint32_t qph = 0;
      const uint64_t xpol = l2_policy_evict_last();   // token tiles: re-read by every weight pair of the expert
      while (true) {
        mbar_wait(&iq_full[qs], qph);
        const int expert = iq[qs].x, row0 = iq[qs].y, rows = iq[qs].z, ph = iq[qs].w >> 16,
                  rot = expert < 0 ? 0 : rot_kb(iq[qs].w, s_count[expert]);
        mbar_arrive(&iq_empty[qs]);
        if (++qs == 4) { qs = 0; qph ^= 1; }
        if (expert < 0) break;
        const int extra = rows > 256 ? rows - 256 : 0;
        const int nv = n_variant(rows), m = kb_per_slot(nv);
        if (ph) {
          const int* d = done + s_tile0[expert] + ((row0 - s_start[expert]) >> 8);
          while (ld_acquire(d) < 2 * NP1) __nanosleep(64);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const CUtensorMap* tm = ph == 0 ? (nv == 8 ? &x8 : nv == 16 ? &x16 : nv == 32 ? &x32 : nv == 48 ? &x48 : nv == 64 ? &x64 : nv == 96 ? &x96 : nv == 128 ? &x128 : nv == 72 ? &x72 : nv == 144 ? &x144 : nv == 160 ? &x160 : nv == 176 ? &x176 : nv == 192 ? &x192 : nv == 224 ? &x224 : &x256)
                                        : (nv == 8 ? &a8 : nv == 16 ? &a16 : nv == 32 ? &a32 : nv == 48 ? &a48 : nv == 64 ? &a64 : nv == 96 ? &a96 : nv == 128 ? &a128 : nv == 72 ? &a72 : nv == 144 ? &a144 : nv == 160 ? &a160 : nv == 176 ? &a176 : nv == 192 ? &a192 : nv == 224 ? &a224 : &a256);
        for (int kb = 0; kb < KB; kb += m) {
          mbar_wait(&R.ex[p.xs], p.xph ^ 1);
          mbar_expect_tx(&R.fx[p.xs], (uint32_t)(nv * 128 * m + (extra ? XESLOT : 0)));
          const int kr = (kb + rot) & (KB - 1);
          for (int sub = 0; sub < m; ++sub)
            tma_load_2d(R.x + p.xs * XSTRIDE + sub * nv * 128, tm, &R.fx[p.xs], (kr + sub) * BK, row0, xpol);
          if (extra) tma_load_2d(R.xe + p.xs * XSTRIDE, ph == 0 ? &x32 : &a32, &R.fx[p.xs], kr * BK, row0 + 256, xpol);
          next_x(p);
        }
      }
    } else if (tid >= 64) {
      // Helper warp hc of consumer warpgroup hc. GEMM1 tiles: SwiGLU and global stores, then publish the tile half
      // for GEMM2. GEMM2 tiles: TMA stores, remainder rows and the per-route sums of squares.
      const int hc = (tid >> 5) - 2, lane = tid & 31, ch = lane & 7, tg = lane >> 3;
      const uint32_t stage = smem_u32(smem + SMEM_STAGE + hc * STAGE);
      uint32_t ph = 0;
      while (true) {
        mbar_wait(&h_full[hc], ph);
        ph ^= 1;
        const uint4 hmu = lds128(smem_u32(&h_meta[hc]));
        const int4 hm = make_int4((int)hmu.x, (int)hmu.y, (int)hmu.z, (int)hmu.w);
        if (hm.y < 0) break;
        if (((hm.w >> 16) & 1) == 0) {
          __nv_bfloat16* obase = act + (size_t)hm.x * LDO + hm.z * 32;
          for (int u = lane; u < hm.y * 4; u += 32) {
            const int tok = u >> 2, c4 = u & 3;
            const uint32_t off = tok * 64 + 16 * (c4 ^ ((tok >> 1) & 3));
            const uint4 gv = lds128(stage + off), uv = lds128(stage + 16384 + off);
            uint4 o;
            o.x = swiglu2(gv.x, uv.x); o.y = swiglu2(gv.y, uv.y); o.z = swiglu2(gv.z, uv.z); o.w = swiglu2(gv.w, uv.w);
            *reinterpret_cast<uint4*>(obase + (size_t)tok * LDO + c4 * 8) = o;
          }
          // Publish this warpgroup half of the GEMM1 item (expert hm.w & 0xFFFF, its token tile). A folded item's
          // extra rows were stored by the consumer before its handoff, so this covers them.
          asm volatile("fence.proxy.async.global;" ::: "memory");
          __syncwarp();
          if (lane == 0) {
            const int e = hm.w & 0xFFFF;
            int* d = done + s_tile0[e] + ((hm.x - s_start[e]) >> 8);
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(d) : "memory");
          }
        } else {
          const int row0 = hm.x, rows = hm.y, col0 = 64 * hm.z;
          const int nfull = rows >> 6;
          if (lane == 0) {
            for (int k = 0; k < nfull; ++k) tma_store_2d(&ymap, stage + k * 64 * 128, col0, row0 + 64 * k);
            bulk_commit();
          }
          for (int idx = 64 * nfull * 8 + lane; idx < rows * 8; idx += 32) {
            const int row = idx >> 3, c8 = idx & 7;
            const uint4 v = lds128(stage + row * 128 + 16 * (c8 ^ (row & 7)));
            *reinterpret_cast<uint4*>(y + (size_t)(row0 + row) * LDO + col0 + c8 * 8) = v;
          }
          const uint4 wv = *reinterpret_cast<const uint4*>(wpost + col0 + ch * 8);
          const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};
          float wf[8];
#pragma unroll
          for (int e = 0; e < 4; ++e) { wf[2 * e] = __uint_as_float(wq[e] << 16); wf[2 * e + 1] = __uint_as_float(wq[e] & 0xFFFF0000u); }
          for (int t0 = 0; t0 < rows; t0 += 8) {
            // Rows t0 + tg and t0 + 4 + tg as two branch-free chains (indices clamped; a row past the tile is
            // computed from a valid row and dropped: all 8 lanes of a row agree, so the tree never mixes them).
            const int ta = t0 + tg, tb = ta + 4, ra = min(ta, rows - 1), rb = min(tb, rows - 1);
            const uint4 va = lds128(stage + ra * 128 + 16 * (ch ^ (ra & 7)));
            const uint4 vb = lds128(stage + rb * 128 + 16 * (ch ^ (rb & 7)));
            float pa = ss_chunk(va, wf), pb = ss_chunk(vb, wf);
            pa = ss_tree(pa);
            pb = ss_tree(pb);
            if (ch == 0 && ta < rows) red_add_fx(ssum + row0 + ta, pa);
            if (ch == 0 && tb < rows) red_add_fx(ssum + row0 + tb, pb);
          }
          // A folded item's extra rows (stored by the consumer before this handoff): the same per-tile partial
          // from the stored y.
          const int ex = (hm.w >> 18) & 63;
          for (int t0 = 0; t0 < ex; t0 += 8) {
            const int ta = t0 + tg, tb = ta + 4, ra = min(ta, ex - 1), rb = min(tb, ex - 1);
            const uint4 va = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(row0 + rows + ra) * LDO + col0 + ch * 8));
            const uint4 vb = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(row0 + rows + rb) * LDO + col0 + ch * 8));
            float pa = ss_chunk(va, wf), pb = ss_chunk(vb, wf);
            pa = ss_tree(pa);
            pb = ss_tree(pb);
            if (ch == 0 && ta < ex) red_add_fx(ssum + row0 + rows + ta, pa);
            if (ch == 0 && tb < ex) red_add_fx(ssum + row0 + rows + tb, pb);
          }
          if (lane == 0) bulk_wait_read0();   // the stores have read the tile
        }
        __syncwarp();
        mbar_arrive(&h_empty[hc]);
      }
      if (lane == 0) bulk_wait0();
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
  const int ctid = tid - 128 * wg;
  const int c = wg - 1;
  const uint32_t stage = smem_u32(smem + SMEM_STAGE + c * STAGE);
  Help hp{&h_full[c], &h_empty[c], &h_meta[c], 0};
  Pos p{0, 0, 0, 0};
  while (true) {
    mbar_wait(&R.fw[p.ws], p.wph);
    int4 m = R.meta[p.ws];
    m.x = __shfl_sync(0xffffffffu, m.x, 0);   // the item fields as provably uniform values
    m.y = __shfl_sync(0xffffffffu, m.y, 0);
    m.z = __shfl_sync(0xffffffffu, m.z, 0);
    m.w = __shfl_sync(0xffffffffu, m.w, 0);
    if (m.x < 0) break;
    const int ph = m.w >> 16;
    const int nv = n_variant(m.z);
    const float g = s_g[32 * ph + m.x];
    const int tile = 2 * (m.w & 0xFFFF) + c;   // this warpgroup's m64 tile of the expert
    float acc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) acc[i] = 0.f;
    if (m.z > 256) {
      // Folded tile: the <= 32 extra rows' outputs from registers first (stored before the main tile's handoff, so
      // the helper's publication / readback covers them), then the main tile through the helper.
      float acc2[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) acc2[i] = 0.f;
      mainloop_t<256, 1, true>(acc, acc2, R, p, c, ctid);
      const int4 mm = make_int4(m.x, m.y, 256, m.w), mx = make_int4(m.x, m.y + 256, m.z - 256, m.w);
      if (ph) {
        epilogue_extra<false>(acc2, mx, tile, g, ctid, y);
        epilogue_down<256>(acc, mm, tile, g, ctid, stage, hp, (m.z - 256) << 18);
      } else {
        epilogue_extra<true>(acc2, mx, tile, g, ctid, act);
        epilogue_gu<256>(acc, mm, tile, g, ctid, stage, hp);
      }
    }
    else if (nv == 256) run_item<256, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 192) run_item<192, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 128) run_item<128, 2>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 64) run_item<64, 4>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 48) run_item<48, 4>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 96) run_item<96, 2>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 72) run_item<72, 4>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 144) run_item<144, 2>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 160) run_item<160, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 176) run_item<176, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 224) run_item<224, 1>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 16) run_item<16, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else if (nv == 8) run_item<8, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
    else run_item<32, 8>(acc, R, p, c, ctid, m, ph, tile, g, stage, hp);
  }
  {   // tell the helper warp to stop once it has finished the last tiles
    mbar_wait(hp.empty, hp.ph ^ 1);
    sts128_warp(hp.meta, make_int4(0, -1, 0, 0));
    mbar_arrive(hp.full);
  }
  if (ctid == 0) bulk_wait0();
  // The last CTA out resets the queue and the completion counters. Every item, poll and publish is done: the
  // helpers published before releasing their staging tiles, which the consumers waited for above.
  asm volatile("bar.sync 3, 256;" ::: "memory");
  if (tid == 128) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    s_count[0] = (atomicAdd(ctl + 1, 1) == (int)gridDim.x - 1);   // s_count's readers, the producers, have exited
  }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  if (s_count[0]) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    for (int i = tid - 128; i < s_tile0[32]; i += 256) done[i] = 0;
    if (tid == 128) { ctl[0] = 0; ctl[1] = 0; }
    __threadfence();
  }
}
}  // namespace w4moe

// box_rows x 64 columns of a [rows, 4096] BF16 matrix, 128-byte swizzle: token loads, and y stores in 64-row boxes
// (the GEMM2 staging layout).
static CUtensorMap moe_map(void* base, int64_t rows, int box_rows, CUtensorMapL2promotion promotion, bool& ok) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)w4moe::K_DIM, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)w4moe::K_DIM * 2};
  cuuint32_t box[2] = {(cuuint32_t)w4moe::BK, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, estr,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, promotion,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  ok = ok && r == CUDA_SUCCESS;
  return map;
}

cudaError_t w4moe_launch(const W4Args& a, cudaStream_t stream) {
  // 128 B: the first token copy of an item (beside every SM's weight stream) arrives sooner than with 256 B
  constexpr CUtensorMapL2promotion L2 = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  bool ok = true;
  CUtensorMap x8 = moe_map(a.x, a.rows, 8, L2, ok), a8 = moe_map(a.act, a.arows, 8, L2, ok);
  CUtensorMap x16 = moe_map(a.x, a.rows, 16, L2, ok), a16 = moe_map(a.act, a.arows, 16, L2, ok);
  CUtensorMap x32 = moe_map(a.x, a.rows, 32, L2, ok), x64 = moe_map(a.x, a.rows, 64, L2, ok);
  CUtensorMap x128 = moe_map(a.x, a.rows, 128, L2, ok), x192 = moe_map(a.x, a.rows, 192, L2, ok);
  CUtensorMap x256 = moe_map(a.x, a.rows, 256, L2, ok);
  CUtensorMap a32 = moe_map(a.act, a.arows, 32, L2, ok), a64 = moe_map(a.act, a.arows, 64, L2, ok);
  CUtensorMap a128 = moe_map(a.act, a.arows, 128, L2, ok), a192 = moe_map(a.act, a.arows, 192, L2, ok);
  CUtensorMap a256 = moe_map(a.act, a.arows, 256, L2, ok);
  CUtensorMap x48 = moe_map(a.x, a.rows, 48, L2, ok), a48 = moe_map(a.act, a.arows, 48, L2, ok);
  CUtensorMap x96 = moe_map(a.x, a.rows, 96, L2, ok), a96 = moe_map(a.act, a.arows, 96, L2, ok);
  CUtensorMap x72 = moe_map(a.x, a.rows, 72, L2, ok), a72 = moe_map(a.act, a.arows, 72, L2, ok);
  CUtensorMap x144 = moe_map(a.x, a.rows, 144, L2, ok), a144 = moe_map(a.act, a.arows, 144, L2, ok);
  CUtensorMap x160 = moe_map(a.x, a.rows, 160, L2, ok), a160 = moe_map(a.act, a.arows, 160, L2, ok);
  CUtensorMap x176 = moe_map(a.x, a.rows, 176, L2, ok), a176 = moe_map(a.act, a.arows, 176, L2, ok);
  CUtensorMap x224 = moe_map(a.x, a.rows, 224, L2, ok), a224 = moe_map(a.act, a.arows, 224, L2, ok);
  CUtensorMap ym = moe_map(a.y, a.yrows, 64, CU_TENSOR_MAP_L2_PROMOTION_NONE, ok);
  if (!ok) return cudaErrorInvalidValue;   // a tensor map the driver would not encode
  constexpr int smem = w4moe::SMEM_TOTAL;
  auto k = w4moe::moe_kernel;
  const cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e != cudaSuccess) return e;
  k<<<a.grid, 384, smem, stream>>>(x8, a8, x16, a16, x32, x64, x48, a48, x96, a96, x72, a72, x144, a144, x160, a160, x176, a176, x224, a224, x128, x192, x256, a32, a64, a128, a192, a256, ym, a.w13, a.g13,
                                    a.w2,
                                    a.g2, a.layout, a.counts, a.region, a.ctl, reinterpret_cast<__nv_bfloat16*>(a.act),
                                    reinterpret_cast<__nv_bfloat16*>(a.y), a.wpost, a.ss);
  return cudaGetLastError();
}
""".replace(
        "WGMMA_DEFS",
        "".join(
            _wgmma_bf16_def(n)
            for n in (8, 16, 32, 48, 64, 72, 96, 128, 144, 160, 176, 192, 224, 256)
        ),
    )
)

_W4_CPP = (
    r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
"""
    + _W4_ABI
    + r"""
// x [rows, 4096] -> act (GEMM1 + SwiGLU) -> y (GEMM2), and ss[r] += sum_f (bf16(y[r, f]) * wpost[f])^2 (32.32 fixed
// point; ss zeroed by the caller). layout: int64 [33] expert row offsets; without it expert e's counts[e] rows start
// at e * (rows / 32). ctl: int32 [>= 2 + rows / 256 + 32], zero before the first launch; the kernel leaves it zeroed.
void w4moe_run(torch::Tensor x, torch::Tensor act, torch::Tensor y, torch::Tensor w13, torch::Tensor w2,
               torch::Tensor g13, torch::Tensor g2, c10::optional<torch::Tensor> layout, torch::Tensor counts,
               torch::Tensor ctl, int64_t grid, torch::Tensor wpost, torch::Tensor ss) {
  TORCH_CHECK(layout.has_value() || x.size(0) % 32 == 0, "w4moe: regions need rows divisible by 32");
  TORCH_CHECK(x.is_contiguous() && x.size(1) == 4096 && x.scalar_type() == at::kBFloat16, "x");
  TORCH_CHECK(act.is_contiguous() && act.size(1) == 4096 && y.is_contiguous() && y.size(1) == 4096, "act / y");
  // One completion counter per token tile: sum_e ceil(count_e / 256) <= rows / 256 + 32 (the experts' rows lie in x).
  TORCH_CHECK(ctl.scalar_type() == at::kInt && ctl.numel() >= 2 + x.size(0) / 256 + 32,
              "w4moe: ctl (int32, ", ctl.numel(), ") must hold 2 + rows / 256 + 32 = ", 2 + x.size(0) / 256 + 32,
              " counters for x with ", x.size(0), " rows");
  TORCH_CHECK(wpost.is_contiguous() && wpost.numel() == 4096 && wpost.scalar_type() == at::kBFloat16, "wpost");
  TORCH_CHECK(ss.is_contiguous() && ss.numel() >= y.size(0) && ss.scalar_type() == at::kLong, "ss");
  W4Args a;
  a.x = x.data_ptr();
  a.act = act.data_ptr();
  a.y = y.data_ptr();
  a.rows = x.size(0);
  a.arows = act.size(0);
  a.yrows = y.size(0);
  a.w13 = w13.data_ptr<uint8_t>();
  a.g13 = g13.data_ptr<float>();
  a.w2 = w2.data_ptr<uint8_t>();
  a.g2 = g2.data_ptr<float>();
  a.region = layout.has_value() ? 0 : (int)(x.size(0) / 32);
  a.layout = layout.has_value() ? layout->data_ptr<int64_t>() : nullptr;
  a.counts = layout.has_value() ? nullptr : counts.data_ptr<int>();
  a.ctl = ctl.data_ptr<int>();
  a.wpost = reinterpret_cast<const __nv_bfloat16*>(wpost.data_ptr());
  a.ss = reinterpret_cast<unsigned long long*>(ss.data_ptr<int64_t>());
  a.grid = (int)grid;
  C10_CUDA_CHECK(w4moe_launch(a, at::cuda::getCurrentCUDAStream()));
}
"""
)


@functools.cache
def _w4_module():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="muse_prefill_swarmhelper_tmaprobe_budget56c224",
        cpp_sources=_W4_CPP,
        cuda_sources=_W4_CUDA,
        functions=["w4moe_run"],
        extra_cuda_cflags=[*_CUDA_FLAGS, "--use_fast_math"],
        extra_ldflags=["-lcuda"],
    )


_BND_ABI = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
struct BndParams {
  const float* s;
  const __nv_bfloat16* a;
  const __nv_bfloat16* f;
  const int* f_map;              // FFN: f row of each row (negative: f = 0, not loaded), or null: the row itself
  float* s_out;
  __nv_bfloat16* out;
  const float* alpha1;
  const float* beta1;
  const float* alpha2;
  const float* beta2;
  const __nv_bfloat16* post_w;
  const __nv_bfloat16* pre_w;
  float eps_a, eps_f, eps_pre;
  int rows;
};
// Launches the attention (ffn false) or FFN boundary for p.rows rows on n_sm SMs.
cudaError_t bnd_launch(const BndParams& p, bool ffn, cudaStream_t stream, int n_sm);
"""

_BND_CUDA = (
    _BND_ABI
    + _cuda_prelude(asm_wait=True)
    + r"""
// Research: FP32 residual coefficients folded across boundaries; not bit-identical to SGLang. Its JIT kernel at
// >= 192 rows is one 512-thread CTA per row: thread t owns columns [8t, 8t+8) and [4096+8t, 4096+8t+8), sums its
// squares as one fmaf chain in column order, then a xor butterfly per warp and one over the 16 warp sums; and
// `ga * s + gb * nb` compiles to fmaf(ga, s, gb * nb). The mid-layer stream s1 is never stored:
//   attn: s1 = a1*s + b1*bf16(a*rstd(a)),                       ffn  = bf16(pre_ffn_norm(s1))
//   ffn:  s1 again from (s, a), s2 = a2*s1 + b2*bf16(fw*rstd(fw)) with fw = bf16(f*w_post),  next = bf16(next_norm(s2))
// Persistent: a cluster of 2 CTAs (one per SM) splits each row by SGLang warps (rank r takes SGLang threads
// [256r, 256r+256): columns [2048r, 2048r+2048) of each 4096-column half) and keeps the per-channel vectors of its
// columns in SMEM. G groups of 256 threads take the cluster's rows in turn, one row slot each: a group copies its
// slot into registers and, once all its threads have (the first reduction's barrier), refills it with its next
// row by TMA. Each reduction's 8 warp sums go to the peer CTA over DSMEM (st.async, counted by an mbarrier).
namespace {  // internal linkage: two builds in one process must not share the launch statics
namespace bnd {
constexpr int H = 8192, TPC = 256, WPC = TPC / 32, NC = 2048;
constexpr int ATTN_GROUPS = 3, FFN_GROUPS = 2;  // the FFN boundary needs more than the 80 registers of 3 groups

DEVI void unpack8(const uint4& u, float* v) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float2 x = __bfloat1622float2(h[i]); v[2 * i] = x.x; v[2 * i + 1] = x.y; }
}
// Rounds to BF16 in pairs (cvt.rn.bf16x2.f32, as SGLang's casts do).
DEVI uint4 pack8(const float* v) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  return u;
}
DEVI float warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
// 8 consecutive floats at p; the two 16-B halves are read in an order that alternates every 4 threads, so a warp's
// LDS.128 phases are bank-conflict-free with 32-B thread strides.
DEVI void lds8(const float* p, int swz, float* v) {
  const float4 x0 = *reinterpret_cast<const float4*>(p + 4 * swz);
  const float4 x1 = *reinterpret_cast<const float4*>(p + 4 * (swz ^ 1));
  const float4 lo = swz ? x1 : x0, hi = swz ? x0 : x1;
  v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
}

DEVI void mbar_wait_cluster(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEVI uint32_t peer_addr(const void* p, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_u32(p)), "r"(rank));
  return r;
}
DEVI void st_peer(uint32_t addr, float2 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(v.x), "f"(v.y), "r"(bar) : "memory");
}
DEVI void st_peer(uint32_t addr, float v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
               :: "r"(addr), "f"(v), "r"(bar) : "memory");
}
DEVI uint32_t sreg_cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI uint32_t sreg_cluster_id() { uint32_t r; asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(r)); return r; }
DEVI uint32_t sreg_num_clusters() { uint32_t r; asm volatile("mov.u32 %0, %%nclusterid.x;" : "=r"(r)); return r; }
DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVI void group_sync(int g) { asm volatile("bar.sync %0, %1;" :: "r"(1 + g), "r"(TPC) : "memory"); }

// This warp's sum into slot sw of the 16 warp sums, here and at the peer (whose mbarrier counts the bytes).
template <typename T>
DEVI void exchange(T (&red)[16], int sw, int lane, int i, T v, uint64_t* bar, uint32_t peer) {
  if (lane == 0) {
    red[sw] = v;
    st_peer(peer_addr(&red[sw], peer), v, peer_addr(bar, peer));
  }
  if (i == 0) mbar_expect_tx(bar, WPC * sizeof(T));
}

template <bool FFN, int G>
struct Layout {
  static constexpr int NV32 = FFN ? 3 : 2, NV16 = FFN ? 2 : 1;  // alpha1, beta1[, alpha2, beta2]; [post_w,] pre_w
  static constexpr uint32_t V32 = 2 * NC * 4, V16 = 2 * NC * 2;  // one vector's two chunks
  static constexpr uint32_t SB = 2 * NC * 4, AB = 2 * NC * 2;    // one row's s chunks, a (then f) chunks
  static constexpr uint32_t SLOT = SB + AB + (FFN ? AB : 0);
  static constexpr uint32_t VEC = NV32 * V32 + NV16 * V16;
  static constexpr uint32_t SMEM = VEC + G * SLOT;
};

template <bool FFN, int G>
__global__ void __launch_bounds__(G * TPC, 1) boundary_kernel(const __grid_constant__ BndParams P) {
  using L = Layout<FFN, G>;
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ __align__(8) uint64_t full[G], vbar, rbar[G][2];
  __shared__ float2 red1[G][16];
  __shared__ float red2[G][16];
  const float* vf = reinterpret_cast<const float*>(smem);  // [vector][half][NC]
  const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(smem + L::NV32 * L::V32);
  const int tid = threadIdx.x, g = tid / TPC, i = tid % TPC, lane = i & 31, swz = (i >> 2) & 1;
  const uint32_t r = sreg_cluster_rank(), peer = r ^ 1;
  const int cid = (int)sreg_cluster_id(), ncl = (int)sreg_num_clusters();
  const int nk = cid < P.rows ? (P.rows - cid + ncl - 1) / ncl : 0;  // this cluster's rows: cid, cid + ncl, ...
  const int sw = WPC * (int)r + (i >> 5);                            // SGLang warp of this warp
  const int c0 = NC * (int)r;                                        // first column of this CTA in each half
  uint8_t* slot = smem + L::VEC + g * L::SLOT;
  // FFN: the f row of the cluster's k-th row (negative: f = 0).
  auto f_row = [&](int k) { const int rr = cid + k * ncl; return P.f_map ? __ldg(P.f_map + rr) : rr; };
  auto load_row = [&](int k, int fr) {  // one thread: this CTA's chunks of the cluster's k-th row into the group's slot
    const int64_t base = (int64_t)(cid + (int64_t)k * ncl) * H + c0;
    mbar_expect_tx(&full[g], FFN && fr < 0 ? L::SLOT - L::AB : L::SLOT);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      bulk_g2s(slot + h * NC * 4, P.s + base + h * (H / 2), NC * 4, &full[g]);
      bulk_g2s(slot + L::SB + h * NC * 2, P.a + base + h * (H / 2), NC * 2, &full[g]);
      if (FFN && fr >= 0)
        bulk_g2s(slot + L::SB + L::AB + h * NC * 2, P.f + (int64_t)fr * H + c0 + h * (H / 2), NC * 2, &full[g]);
    }
  };

  if (tid == 0) {
    for (int q = 0; q < G; ++q) { mbar_init(&full[q], 1); mbar_init(&rbar[q][0], 1); mbar_init(&rbar[q][1], 1); }
    mbar_init(&vbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  if (tid == 0) {
    const float* v32[3] = {P.alpha1, P.beta1, P.beta2};
    const __nv_bfloat16* v16[2] = {FFN ? P.post_w : P.pre_w, P.pre_w};
    mbar_expect_tx(&vbar, L::VEC);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int v = 0; v < L::NV32; ++v) bulk_g2s(smem + v * L::V32 + h * NC * 4, v32[v] + h * (H / 2) + c0, NC * 4, &vbar);
#pragma unroll
      for (int v = 0; v < L::NV16; ++v)
        bulk_g2s(smem + L::NV32 * L::V32 + v * L::V16 + h * NC * 2, v16[v] + h * (H / 2) + c0, NC * 2, &vbar);
    }
  }
  if (i == 0 && g < nk) load_row(g, FFN ? f_row(g) : 0);
  mbar_wait(&vbar, 0);

  for (int m = 0, k = g; k < nk; ++m, k += G) {
    const int64_t row = (int64_t)(cid + (int64_t)k * ncl) * H + 8 * (TPC * (int)r + i);  // this thread's columns
    // Read before the data wait so the loads' latency hides under it: this row's f presence, the next row's f row.
    const bool has_f = FFN && f_row(k) >= 0;
    const int next_fr = FFN && i == 0 && k + G < nk ? f_row(k + G) : 0;
    mbar_wait(&full[g], m & 1);
    uint4 a[2], fw[2];  // fw: bf16(f * w_post)
    float s[2][8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      a[h] = *reinterpret_cast<const uint4*>(slot + L::SB + h * NC * 2 + i * 16);
      if (FFN) fw[h] = has_f ? *reinterpret_cast<const uint4*>(slot + L::SB + L::AB + h * NC * 2 + i * 16)
                             : make_uint4(0u, 0u, 0u, 0u);
      lds8(reinterpret_cast<const float*>(slot) + h * NC + 8 * i, swz, s[h]);
    }
    // Reduction 1: sums of a^2 and of fw^2.
    float sa = 0.f, sf = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v[8];
      unpack8(a[h], v);
#pragma unroll
      for (int e = 0; e < 8; ++e) sa = __fmaf_rn(v[e], v[e], sa);
      if (FFN) {
        float w[8];
        unpack8(fw[h], v);
        unpack8(*reinterpret_cast<const uint4*>(vb + h * NC + 8 * i), w);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = __fmul_rn(v[e], w[e]);
        fw[h] = pack8(v);
        unpack8(fw[h], v);
#pragma unroll
        for (int e = 0; e < 8; ++e) sf = __fmaf_rn(v[e], v[e], sf);
      }
    }
    exchange(red1[g], sw, lane, i, make_float2(warp_sum(sa), FFN ? warp_sum(sf) : 0.f), &rbar[g][0], peer);
    // Each thread orders its generic reads of the slot before the TMA refill (async proxy), then the barrier.
    fence_proxy_async();
    group_sync(g);
    if (i == 0 && k + G < nk) load_row(k + G, next_fr);
    float al1[8], be1[8], be2[8];
    auto load_gates = [&](int h) {
      lds8(vf + h * NC + 8 * i, swz, al1);
      lds8(vf + (2 + h) * NC + 8 * i, swz, be1);
      if (FFN) {
        lds8(vf + (4 + h) * NC + 8 * i, swz, be2);
      }
    };
    if constexpr (!FFN) load_gates(0);  // B1 unchanged; B2 gates loaded after exchange
    mbar_wait_cluster(&rbar[g][0], m & 1);
    const float2 t1 = lane < 16 ? red1[g][lane] : make_float2(0.f, 0.f);
    const float rstd_a = rsqrtf(warp_sum(t1.x) / (float)H + P.eps_a);
    const float rstd_f = FFN ? rsqrtf(warp_sum(t1.y) / (float)H + P.eps_f) : 0.f;
    // New stream (in place in s; stored by the FFN boundary), reduction 2: sum of its squares.
    float ss = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if constexpr (!FFN) { if (h == 1) load_gates(1); }
      float nb[8], nf[8];
      unpack8(a[h], nb);
#pragma unroll
      for (int e = 0; e < 8; ++e) nb[e] = __fmul_rn(nb[e], rstd_a);
      unpack8(pack8(nb), nb);
      if (FFN) {
        unpack8(fw[h], nf);
#pragma unroll
        for (int e = 0; e < 8; ++e) nf[e] = __fmul_rn(nf[e], rstd_f);
        unpack8(pack8(nf), nf);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        // One float4 per coefficient: shorten live ranges after the peer wait.
        const int ee = FFN ? (e) : e;
        if constexpr (FFN) {
          if ((e & 3) == 0) {
            const int c = h * NC + 8 * i + (ee & 4);
            *reinterpret_cast<float4*>(al1) = *reinterpret_cast<const float4*>(vf + c);
            *reinterpret_cast<float4*>(be1) = *reinterpret_cast<const float4*>(vf + 2 * NC + c);
            *reinterpret_cast<float4*>(be2) = *reinterpret_cast<const float4*>(vf + 4 * NC + c);
          }
        }
        float x;
        if constexpr (FFN) x = __fmaf_rn(al1[e & 3], s[h][ee], __fmaf_rn(be1[e & 3], nb[ee], __fmul_rn(be2[e & 3], nf[ee])));
        else x = __fmaf_rn(al1[e], s[h][e], __fmul_rn(be1[e], nb[e]));
        s[h][ee] = x;
        ss = __fmaf_rn(x, x, ss);
      }
      if (FFN) {
        float4* o = reinterpret_cast<float4*>(P.s_out + row + h * (H / 2));
        o[0] = make_float4(s[h][0], s[h][1], s[h][2], s[h][3]);
        o[1] = make_float4(s[h][4], s[h][5], s[h][6], s[h][7]);
      }
    }
    exchange(red2[g], sw, lane, i, warp_sum(ss), &rbar[g][1], peer);
    group_sync(g);
    mbar_wait_cluster(&rbar[g][1], m & 1);
    const float rstd = rsqrtf(warp_sum(lane < 16 ? red2[g][lane] : 0.f) / (float)H + P.eps_pre);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float w[8], o[8];
      unpack8(*reinterpret_cast<const uint4*>(vb + (L::NV16 - 1) * 2 * NC + h * NC + 8 * i), w);
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = __fmul_rn(__fmul_rn(s[h][e], rstd), w[e]);
      *reinterpret_cast<uint4*>(P.out + row + h * (H / 2)) = pack8(o);
    }
  }
  cluster_sync();  // no CTA exits while its peer may still write into its SMEM
}

template <bool FFN, int G>
cudaError_t launch(const BndParams& p, cudaStream_t stream, int n_sm) {
  if (p.rows == 0) return cudaSuccess;
  using L = Layout<FFN, G>;
  auto kern = boundary_kernel<FFN, G>;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(G * TPC);
  cfg.dynamicSmemBytes = L::SMEM;
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  static int clusters = 0;  // co-resident clusters of 2 (66 on H200)
  if (clusters == 0) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
    if (e != cudaSuccess) return e;
    cfg.gridDim = dim3(2 * n_sm);
    e = cudaOccupancyMaxActiveClusters(&clusters, kern, &cfg);
    if (e != cudaSuccess) return e;
    if (clusters == 0) return cudaErrorInvalidConfiguration;   // the kernel does not fit
  }
  cfg.gridDim = dim3(2 * (p.rows < clusters ? p.rows : clusters));
  return cudaLaunchKernelEx(&cfg, kern, p);
}
}  // namespace bnd
}  // namespace

cudaError_t bnd_launch(const BndParams& p, bool ffn, cudaStream_t stream, int n_sm) {
  return ffn ? bnd::launch<true, bnd::FFN_GROUPS>(p, stream, n_sm) : bnd::launch<false, bnd::ATTN_GROUPS>(p, stream, n_sm);
}

"""
)

_BND_CPP = (
    r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
"""
    + _BND_ABI
    + r"""
static const __nv_bfloat16* bf(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()); }
static void check(const torch::Tensor& t, at::ScalarType dt, int64_t rows) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt, "boundary: bad tensor");
  TORCH_CHECK(rows < 0 ? t.numel() == 8192 : (t.dim() == 2 && t.size(0) == rows && t.size(1) == 8192),
              "boundary: bad shape");
}

void attn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor out, torch::Tensor alpha1, torch::Tensor beta1,
                   torch::Tensor pre_w, double eps_a, double eps_pre) {
  const int64_t T = s.size(0);
  check(s, at::kFloat, T); check(a, at::kBFloat16, T); check(out, at::kBFloat16, T);
  check(alpha1, at::kFloat, -1); check(beta1, at::kFloat, -1); check(pre_w, at::kBFloat16, -1);
  BndParams p{};
  p.s = s.data_ptr<float>(); p.a = bf(a);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.alpha1 = alpha1.data_ptr<float>(); p.beta1 = beta1.data_ptr<float>(); p.pre_w = bf(pre_w);
  p.eps_a = (float)eps_a; p.eps_pre = (float)eps_pre; p.rows = (int)T;
  C10_CUDA_CHECK(bnd_launch(p, false, at::cuda::getCurrentCUDAStream(),
                                at::cuda::getCurrentDeviceProperties()->multiProcessorCount));
}

// f_map (optional, int32 [T]): f's row of each row, negative where f is zero (f then holds only the mapped rows).
void ffn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor f, torch::Tensor s_out, torch::Tensor out,
                  torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor alpha2, torch::Tensor beta2,
                  torch::Tensor post_w, torch::Tensor pre_w, double eps_a, double eps_f, double eps_pre,
                  c10::optional<torch::Tensor> f_map) {
  const int64_t T = s.size(0);
  check(s, at::kFloat, T); check(a, at::kBFloat16, T); check(f, at::kBFloat16, T);
  check(s_out, at::kFloat, T); check(out, at::kBFloat16, T);
  check(alpha1, at::kFloat, -1); check(beta1, at::kFloat, -1); check(alpha2, at::kFloat, -1);
  check(beta2, at::kFloat, -1); check(post_w, at::kBFloat16, -1); check(pre_w, at::kBFloat16, -1);
  BndParams p{};
  p.s = s.data_ptr<float>(); p.a = bf(a); p.f = bf(f); p.s_out = s_out.data_ptr<float>();
  if (f_map) {
    TORCH_CHECK(f_map->is_cuda() && f_map->scalar_type() == at::kInt && f_map->numel() == T, "boundary: bad f_map");
    p.f_map = f_map->data_ptr<int>();
  }
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.alpha1 = alpha1.data_ptr<float>(); p.beta1 = beta1.data_ptr<float>();
  p.alpha2 = alpha2.data_ptr<float>(); p.beta2 = beta2.data_ptr<float>();
  p.post_w = bf(post_w); p.pre_w = bf(pre_w);
  p.eps_a = (float)eps_a; p.eps_f = (float)eps_f; p.eps_pre = (float)eps_pre; p.rows = (int)T;
  C10_CUDA_CHECK(bnd_launch(p, true, at::cuda::getCurrentCUDAStream(),
                                at::cuda::getCurrentDeviceProperties()->multiProcessorCount));
}
"""
)


@functools.cache
def _bnd_module():
    from torch.utils.cpp_extension import load_inline

    # No fast-math, as SGLang builds its kernel: IEEE division and rsqrtf as there.
    return load_inline(
        name="muse_bnd_codex_lean2",
        cpp_sources=_BND_CPP,
        cuda_sources=_BND_CUDA,
        functions=["attn_boundary", "ffn_boundary"],
        extra_cuda_cflags=_CUDA_FLAGS,
    )


def _boundary_args(attn, ffn):
    """Vectors and eps values of SGLang's two boundary ops, as its kernel reads them (checks the structure assumed)."""
    for op in (attn, ffn):
        op._ensure_cached_weights(torch.bfloat16)
        assert (
            op._use_residual_gate
            and op._cc_alpha.numel() == HIDDEN
            and op._pre_norm.has_weight
        )
    assert (
        not attn._post_norm.has_weight
        and ffn._post_norm_is_input_scale
        and ffn._post_norm.has_weight
    )
    eps_a = float(attn._post_norm.eps)
    return (
        (
            attn._cc_alpha,
            attn._cc_beta,
            attn._cc_pre_weight,
            eps_a,
            float(attn._pre_norm.eps),
        ),
        (
            attn._cc_alpha * ffn._cc_alpha,
            attn._cc_beta * ffn._cc_alpha,
            ffn._cc_alpha,
            ffn._cc_beta,
            ffn._cc_post_weight,
            ffn._cc_pre_weight,
            eps_a,
            float(ffn._post_norm.eps),
            float(ffn._pre_norm.eps),
        ),
    )


def _unpack_codes(packed):
    p = packed.view(torch.uint8)
    return torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)


# Code words: decode_word computes register r's meaningful bits (_MBITS of each BF16x2 register) as a GF(2)-linear
# map F of the 32-bit word (the views below: shifts, xor-combined). The packer stores w = F^-1 T, T = the target bits.
_MBITS = [6, 7, 8, 15, 22, 23, 24, 31]
_VIEWS = [
    [("shl", 0)],
    [("shl", 3)],
    [("shl", 1), ("shl", 6)],
    [("shl", 2), ("shr", 3)],
]


def _decode_matrix():
    """Rows: output bit j = 8 r + i (register r, bit _MBITS[i]) as a 32-bit mask over input word bits."""
    rows = []
    for vs in _VIEWS:
        for p in _MBITS:
            m = 0
            for kind, k in vs:
                q = p - k if kind == "shl" else p + k
                if 0 <= q < 32:
                    m ^= 1 << q
            rows.append(m)
    return rows


def _gf2_inverse(rows):
    """Inverse of a 32x32 GF(2) matrix given as row masks: returns rows of F^-1 (input bit q = parity(T & inv[q]))."""
    n = len(rows)
    a = [(rows[i], 1 << i) for i in range(n)]
    for col in range(n):
        piv = next(i for i in range(col, n) if a[i][0] >> col & 1)
        a[col], a[piv] = a[piv], a[col]
        for i in range(n):
            if i != col and a[i][0] >> col & 1:
                a[i] = (a[i][0] ^ a[col][0], a[i][1] ^ a[col][1])
    return [a[q][1] for q in range(n)]


_FINV = _gf2_inverse(_decode_matrix())


def _target_bits(lo, hi):
    """lo / hi codes [..., 4 registers] -> T (int64): bit 8 r + i is bit _MBITS[i] of register r's BF16 pair
    (lo: magnitude at 6-8, sign at 15; hi: magnitude at 22-24, sign at 31)."""
    t = 0
    for r in range(4):
        for i in range(4):
            t = (
                t
                + (((lo[..., r] >> i) & 1) << (8 * r + i))
                + (((hi[..., r] >> i) & 1) << (8 * r + 4 + i))
            )
    return t


def _parity(x):
    for sh in (32, 16, 8, 4, 2, 1):
        x = x ^ (x >> sh)
    return x & 1


def _encode(t):
    """w = F^-1 T over GF(2), elementwise on an int64 tensor of 32-bit targets."""
    w = 0
    for q, row in enumerate(_FINV):
        w = w + (_parity(t & row) << q)
    return w


def pack_weights(w, sf, swiglu):
    """w uint8 [E, N, K/2], sf e4m3 [E, N, K/16] -> chunks uint8 [E, NT, W4_KB, W4_CHUNK] (lossless).

    Weight tile t is one m64 tile. Row w*16+i (i < 8) / w*16+8+i of the tile:
      SwiGLU: gate / up of feature 32t + 8w + i     (N rows = gate [0, N/2) then up [N/2, N))
      plain:  features 64t + 16w + i / 64t + 16w + 8 + i
    Per k block: thread tid's 4 code words (k16 steps) at tid * 16, then the E4M3 scale bytes for rows r and r + 8 of
    each (warp, quad). Value-preserving canonicalization for the kernel's scale conversion (scales_bf16): a negative
    scale's sign moves into its block's codes (-s * c = s * -c) and a zero-scale block's codes become +0 (its values are
    0 either way), so every stored scale is a non-negative E4M3 byte.
    """
    E, N, _ = w.shape
    dev = w.device
    codes = _unpack_codes(w)
    wq = torch.arange(4, device=dev)[:, None]
    i8 = torch.arange(8, device=dev)[None, :]
    if swiglu:
        half = N // 2
        NT = half // 32
        t = torch.arange(NT, device=dev)[:, None, None]
        feat = 32 * t + (8 * wq + i8)[None]  # [NT, 4, 8]
        rows = torch.cat((feat, feat + half), dim=2)  # [NT, 4, 16]: i<8 gate, i>=8 up
    else:
        NT = N // 64
        t = torch.arange(NT, device=dev)[:, None, None]
        f0 = 64 * t + (16 * wq + i8)[None]
        rows = torch.cat((f0, f0 + 8), dim=2)
    rows = rows.reshape(NT, 64)  # tile row index -> weight row
    tid = torch.arange(128, device=dev)
    warp, lane = tid // 32, tid % 32
    rr = warp * 16 + lane // 4
    cc = (lane % 4) * 2
    reg_row = torch.tensor([0, 8, 0, 8], device=dev)
    reg_col = torch.tensor([0, 0, 8, 8], device=dev)
    kb = torch.arange(W4_KB, device=dev)
    s = torch.arange(4, device=dev)
    col = (
        kb[:, None, None, None] * 64
        + s[None, :, None, None] * 16
        + cc[None, None, :, None]
        + reg_col
    )  # [kb, s, tid, reg]
    # Gather indices, the same for every expert. Codes: [NT, W4_KB, step, tid, register] weight row and column.
    g = rows[:, rr[:, None] + reg_row[None, :]][:, None, None].expand(
        NT, W4_KB, 4, 128, 4
    )
    cl = col[None].expand(NT, W4_KB, 4, 128, 4)
    # Scales: [NT, W4_KB, (warp, quad), group] weight rows r / r + 8 and scale group.
    grp = (kb[:, None] * 4 + torch.arange(4, device=dev)[None, :])[
        None, :, None, :
    ].expand(NT, W4_KB, 32, 4)
    r0 = rows[:, (wq * 16 + i8).reshape(-1)][:, None, :, None].expand(NT, W4_KB, 32, 4)
    r8 = rows[:, (wq * 16 + i8 + 8).reshape(-1)][:, None, :, None].expand(
        NT, W4_KB, 32, 4
    )
    out = torch.empty((E, NT, W4_KB, W4_CHUNK), dtype=torch.uint8, device=dev)
    if torch.isnan(
        sf.float()
    ).any():  # invalid NVFP4; scales_bf16 would also corrupt the NaN's partner scale
        raise ValueError("NaN block scale in the expert weights")
    for e in range(E):
        sfb = sf[e].view(torch.uint8)
        blocks = codes[e].view(N, -1, 16)
        blocks = torch.where(
            ((sfb & 0x80) != 0)[..., None], blocks ^ 8, blocks
        )  # sign into the codes
        blocks = torch.where(
            ((sfb & 0x7F) == 0)[..., None], torch.zeros_like(blocks), blocks
        )
        ce = blocks.view(N, -1)
        sfe = sfb & 0x7F
        word = _encode(
            _target_bits(ce[g, cl].to(torch.int64), ce[g, cl + 1].to(torch.int64))
        )  # [NT, W4_KB, s, tid]
        wb = (word - (word >= 2**31).to(torch.int64) * 2**32).to(torch.int32)
        out[e, :, :, :2048] = (
            wb.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(NT, W4_KB, 2048)
        )
        sc = torch.stack((sfe[r0, grp], sfe[r8, grp]), dim=-2)
        out[e, :, :, 2048:] = sc.contiguous().reshape(NT, W4_KB, 256)
    return out


def pack_pairs(w, sf, swiglu):
    """Tiles regrouped as pairs: [E, NT/2, W4_KB, 2 * W4_CHUNK] (tile 2t then 2t+1 per k block)."""
    t = pack_weights(w, sf, swiglu)  # [E, NT, W4_KB, W4_CHUNK]
    E, NT = t.shape[:2]
    pairs = t.view(E, NT // 2, 2, W4_KB, W4_CHUNK).permute(0, 1, 3, 2, 4)
    return pairs.contiguous().view(E, NT // 2, W4_KB, 2 * W4_CHUNK)


# QK-norm (+ interleaved RoPE), FP8 q, and the FP8 cache store in one pass over the qkv rows, with the BF16 rounding
# points of SGLang's FusedQKNorm, then .to(FP8) and store_cache.
@triton.jit
def _qk_rope(
    QKV,
    base,
    cols,
    cos,
    sin,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    """RMS-normed (BF16-rounded) and rotated rows [heads, D] of q or k; RoPE pairs are (2i, 2i+1), cos/sin [D/2]."""
    x = tl.load(QKV + base[:, None] + cols[None, :]).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    xn = (x * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
    if (
        HAS_ROPE
    ):  # the pair partner comes from registers: even, odd = columns 2i, 2i + 1
        even, odd = tl.split(tl.reshape(xn, (H, D // 2, 2)))
        xn = tl.reshape(
            tl.join(
                even * cos[None, :] - odd * sin[None, :],
                even * sin[None, :] + odd * cos[None, :],
            ),
            (H, D),
        )
    return xn.to(QKV.dtype.element_ty).to(tl.float32)


@triton.jit
def _pre_attention_tok_kernel(
    QKV,
    Q_OUT,
    POS,
    COS_SIN,
    K_CACHE,
    V_CACHE,
    CACHE_LOC,
    K_SCALE,
    V_SCALE,
    eps,
    stride_qkv,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    """One token per program: q/k RMS norm + RoPE, q to FP8, k/v (optionally scaled) to the FP8 cache."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, D)
    half = tl.arange(0, D // 2)
    cos = tl.zeros((D // 2,), dtype=tl.float32)
    sin = cos
    if HAS_ROPE:
        pos = tl.load(POS + t).to(tl.int64)
        cos = tl.load(COS_SIN + pos * D + half)
        sin = tl.load(COS_SIN + pos * D + D // 2 + half)
    row = t * stride_qkv
    hq = tl.arange(0, NUM_Q_HEADS)
    q = _qk_rope(QKV, row + hq * D, cols, cos, sin, eps, NUM_Q_HEADS, D, HAS_ROPE)
    q8 = tl.minimum(tl.maximum(q, -FP8_MAX), FP8_MAX).to(Q_OUT.dtype.element_ty)
    tl.store(Q_OUT + (t * NUM_Q_HEADS + hq)[:, None] * D + cols[None, :], q8)
    hk = tl.arange(0, NUM_KV_HEADS)
    k = _qk_rope(
        QKV,
        row + (NUM_Q_HEADS + hk) * D,
        cols,
        cos,
        sin,
        eps,
        NUM_KV_HEADS,
        D,
        HAS_ROPE,
    )
    v = tl.load(
        QKV + row + (NUM_Q_HEADS + NUM_KV_HEADS + hk)[:, None] * D + cols[None, :]
    ).to(tl.float32)
    if HAS_SCALE:
        k = (k / tl.load(K_SCALE)).to(QKV.dtype.element_ty).to(tl.float32)
        v = (v / tl.load(V_SCALE)).to(QKV.dtype.element_ty).to(tl.float32)
    loc = tl.load(CACHE_LOC + t).to(tl.int64)
    dst = loc * (NUM_KV_HEADS * D) + hk[:, None] * D + cols[None, :]
    tl.store(
        K_CACHE + dst,
        tl.minimum(tl.maximum(k, -FP8_MAX), FP8_MAX).to(K_CACHE.dtype.element_ty),
    )
    tl.store(
        V_CACHE + dst,
        tl.minimum(tl.maximum(v, -FP8_MAX), FP8_MAX).to(V_CACHE.dtype.element_ty),
    )


# Prefill attention (fapf). Every key of the causal range / window is attended
# with a full softmax; only the exponential is approximate.
#   fapf_gather  per call: reads each cache row a request needs once (page table, cp.async, both KV heads) and writes
#                per (request, KV head, 128-key tile) one 16-KB image: K (128 keys x 64 B, 64-byte swizzle), then V^T
#                (64 dims x 128 keys, 128-byte swizzle, keys in the PV k-step order so P's registers are the PV MMA's
#                A fragments). A copy of the same FP8 bytes.
#   fapf_fwd     CTA = one KV head of one request, 8 NWG query tokens, a range of tiles. One producer thread streams
#                the tile images into an 8-slot ring with cp.async.bulk. NWG = 3 or 4 consumer warpgroups (64 rows = 8
#                tokens x 8 query heads each, PackGQA; 4 when the 3-warpgroup grid fills >= 4 waves: more warps hide
#                each warpgroup's MMA wait and short CTAs pay their prologue less often), per 128-key stage:
#                  S = Q K^T     FP8 wgmma, FP16 accumulators (|S| <= |q| |k| is far inside FP16's range);
#                  mask          causal / window, edge stages only;
#                  row maxima    f16 tree; a warp vote moves a row's reference ref when its maximum passes ref + 8 by
#                                more than TAU = 0.75 (O and l rescaled), so P <= 2^8.75 < 448;
#                  P             E4M3, from one HFMA2: S (8 sc) + (1079.5 - 8 ref) rounds to 1024 + the E4M3 code of
#                                2^(S sc - ref) (Mitchell: E4M3 bits are ~linear in log2), clamped at code 0;
#                  O | l += P [V | 1]  one FP8 wgmma m64n72k32 against V^T and 8 rows of ones per k-step, FP32
#                                accumulators; the 8 row-sum columns are read and zeroed after every stage (summed in
#                                FP32: carried in the MMA accumulator across thousands of keys they would lose small P
#                                terms), the 64 O columns accumulate across stages as in FA3.
#   fapf_combine split-KV merge of the partials (O / l, ref, l).
def _wgmma_def(name, n, hi, ss=False, f16acc=False):
    """wgmma m64n{n}k32 e4m3 x e4m3 (f32 or f16 accumulators), A from registers (or shared memory); B's descriptor
    is its 32-bit low word (start, LBO) or'ed with an immediate high word (SBO, swizzle)."""
    nacc = n // 4 if f16acc else n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    c, ty, dt = ("r", "uint32_t", "f16") if f16acc else ("f", "float", "f32")
    outs = ", ".join(f'"+{c}"(d[{i}])' for i in range(nacc))
    if ss:
        a_decl, a_op, a_in, k = "uint64_t adesc", f"%{nacc}", '"l"(adesc)', nacc + 1
    else:
        a_decl, a_op, k = (
            "const uint32_t (&a)[4]",
            "{" + ", ".join(f"%{nacc + i}" for i in range(4)) + "}",
            nacc + 4,
        )
        a_in = ", ".join(f'"r"(a[{i}])' for i in range(4))
    return f"""
DEVI void {name}({ty} (&d)[{nacc}], {a_decl}, uint32_t dlo, int accumulate) {{
  asm volatile(
      "{{\\n .reg .pred p;\\n .reg .b64 bd;\\n setp.ne.b32 p, %{k + 1}, 0;\\n cvt.u64.u32 bd, %{k};\\n or.b64 bd, bd, {hi};\\n"
      "wgmma.mma_async.sync.aligned.m64n{n}k32.{dt}.e4m3.e4m3 {{{regs}}}, {a_op}, bd, p, 1, 1;\\n}}\\n"
      : {outs}
      : {a_in}, "r"(dlo), "r"(accumulate));
}}
"""


_FAPF_ABI = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
struct FapfArgs {
  const uint8_t* q;              // [T][16][64] e4m3
  const uint8_t* k_cache;        // [rows][2][64] e4m3
  const uint8_t* v_cache;
  const int* page_table;         // [B][max_pages]
  const int* cache_seqlens;      // [B]: cached + L
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;            // [T][16][64]
  float* part_o;                 // [splits][T * 16][64], null with one split
  float* part_ml;                // [splits][T * 16][2]: (ref, l), the partial's weight is l 2^ref; null with one split
  uint8_t* img;                  // [B][2][NT][16384]: K image | V^T image per 128-key tile
  int B, NT, L, page_size, window, max_pages, splits, max_st, nwg;
  int k2;                        // 256-key stages (two tiles a stage; 3 consumer warpgroups only)
  float sc_log2;                 // sm_scale * qk_scale_factor * log2(e)
  // The output's per-head RMSNorm and sigmoid gate, fused (null gate: the plain attention output):
  // out = o * rsqrt(mean_head(o^2) + o_eps) * sigmoid(gate) with o rounded to BF16 first (SGLang's attention output),
  // gate [T][gate_stride] BF16 with head h at h * 64.
  const __nv_bfloat16* gate;
  int gate_stride;
  alignas(64) CUtensorMap gate_map;
  float o_eps;
};
// Gather, forward and (with splits > 1) the split-KV merge on stream.
cudaError_t fapf_launch(const FapfArgs& a, cudaStream_t stream);
"""

_FAPF_SRC = (
    _FAPF_ABI
    + r"""
#include <cuda_fp16.h>
"""
    + _cuda_prelude(asm_wait=False)
    + r"""
namespace fapf {

constexpr int NR = 8;                     // ring slots
constexpr int SK = 128;                   // keys per stage (one tile image)
constexpr int KIB = 8192;                 // K image: 128 keys x 64 B, 64-byte swizzle
constexpr int VIB = 8192;                 // V^T image: 64 dims x 128 keys, 128-byte swizzle
constexpr int SLOT = KIB + VIB;           // one tile image (one bulk copy)
constexpr int RSL = SLOT + 1024;          // ring slot: the tile image, then 8 rows of E4M3 ones (the n72 B operand)
constexpr int PREG = 24;                  // setmaxnreg: producer registers (consumers: see fapf_fwd)
constexpr float PO = 8.f;                 // a new reference puts the row maximum's P at ~2^PO = 256
constexpr float TAU = 0.75f;              // octaves a row maximum may pass ref + PO: P <= 2^(PO + TAU) < 448
constexpr uint32_t H2_1024 = 0x64006400u; // f16x2 (1024, 1024)

DEVI void cp_async16(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEVI void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI bool mbar_test(uint64_t* bar, uint32_t parity) {   // non-blocking: has the phase with this parity completed?
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(r) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return r != 0;
}
DEVI void bulk_copy(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// sigmoid(x) = 1/2 + tanh(x / 2) / 2 for a BF16 pair (tanh.approx.f16x2, which SASS issues as one MUFU.TANH.F16 per
// element; x / 2 is exact in f16 over the gate's range and saturates to +-1 past it). An exp + IEEE division costs two
// MUFU ops and a slow-path call per element: 1.2 us of MUFU per 4-warpgroup CTA in the fused epilogue.
DEVI float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI float2 sigmoid2(__nv_bfloat162 x) {
  const float2 v = __bfloat1622float2(x);
  const __half2 hx = __floats2half2_rn(0.5f * v.x, 0.5f * v.y);
  uint32_t th;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(th) : "r"(*reinterpret_cast<const uint32_t*>(&hx)));
  const float2 t = __half22float2(*reinterpret_cast<const __half2*>(&th));
  return make_float2(fmaf(0.5f, t.x, 0.5f), fmaf(0.5f, t.y, 0.5f));
}
DEVI uint64_t desc_sw64(uint32_t addr) {    // K-major, 64-byte swizzle, 8-row groups 512 B apart
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)32 << 32) | ((uint64_t)2 << 62);
}
DEVI uint32_t desc_lo(uint32_t addr) { return ((addr >> 4) & 0x3FFF) | (1u << 16); }
WGMMA_DEFS
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
// Accumulators are written asynchronously: after the wait, these keep the compiler from moving their uses above it.
template <int N> DEVI void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> DEVI void fence_regs(uint32_t (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
DEVI void fence_regs(uint32_t (&r)[4][4]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(r[i >> 2][i & 3]) :: "memory");
}
DEVI uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
DEVI uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t h2same(float v) { const uint32_t h = __half_as_ushort(__float2half_rn(v)); return h | (h << 16); }

// V^T of 128 keys from 128-byte-swizzled key rows (V of head h in 16-byte chunks 4h .. 4h + 3) into a V^T tile (rows =
// dims, 128 key bytes a row, 128-byte swizzle, PV k-step order: within each 16-key half of a 32-key k-step, position
// kappa = 4 j + i holds key 8 (i / 2) + 2 j + (i % 2)). One warp does 16 dims (block db, source chunk ch).
DEVI void transpose_v(uint32_t src, uint32_t dst, int ch, int db, int lane) {
  const int m = lane >> 3, q = lane & 7;
  const int key_l = 8 * m + q;
  const uint32_t ld_off = key_l * 128 + ((ch ^ (key_l & 7)) << 4);
  const int dim = 16 * db + 2 * q + ((m & 1) ^ (q >= 4 ? 1 : 0));
  const uint32_t sel = lane >= 16 ? 0x7531u : 0x6420u;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src + 32 * r * 128 + ld_off));
    const uint32_t x0 = __byte_perm(r0, r1, sel), y0 = __byte_perm(r0, r1, sel ^ 0x1111u);
    const uint32_t x1 = __byte_perm(r2, r3, sel), y1 = __byte_perm(r2, r3, sel ^ 0x1111u);
    const int chunk = 2 * r + (m >> 1);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(dst + dim * 128 + ((chunk ^ (dim & 7)) << 4)), "r"(x0), "r"(y0), "r"(x1), "r"(y1) : "memory");
  }
}

// Per-call gather: block (tile t, request b), 128 threads (one key each), both KV heads.
__global__ void __launch_bounds__(128) fapf_gather(FapfArgs g) {
  extern __shared__ __align__(1024) uint8_t gsm_raw[];
  uint8_t* gsm = gsm_raw + ((1024u - (smem_u32(gsm_raw) & 1023u)) & 1023u);   // pointer arithmetic keeps it shared
  uint8_t* kbuf = gsm;              // [128 keys][128 B] (both heads), 128-byte swizzle
  uint8_t* vbuf = kbuf + 16384;
  uint8_t* vts = vbuf + 16384;      // [2 heads][64 dims][128 B]
  const int t = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int seq_l = __ldg(g.cache_seqlens + b), seq = seq_l - g.L;
  const int kbase = g.window ? max(0, seq - g.window + 1) : 0;
  const int pos = kbase + SK * t + tid;
  int row = -1;   // keys past the sequence end are zero-filled (masked later; zeros keep 0 * V finite)
  if (pos < seq_l) row = __ldg(g.page_table + (long long)b * g.max_pages + pos / g.page_size) * g.page_size + pos % g.page_size;
  const uint32_t kb_u = smem_u32(kbuf), vb_u = smem_u32(vbuf);
#pragma unroll
  for (int c = 0; c < 8; ++c) {   // warp w: keys 32 w .. 32 w + 31, 4 keys x 8 chunks an instruction
    const int kk = 4 * c + (lane >> 3), ch = lane & 7, key = 32 * warp + kk;
    const int rr = __shfl_sync(0xffffffffu, row, kk);
    const size_t off = (size_t)max(rr, 0) * 128 + ch * 16;
    const uint32_t so = key * 128 + ((ch ^ (key & 7)) << 4);
    cp_async16(kb_u + so, g.k_cache + off, rr >= 0 ? 16 : 0);
    cp_async16(vb_u + so, g.v_cache + off, rr >= 0 ? 16 : 0);
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  const long long tile0 = ((long long)b * 2) * g.NT + t;   // head h's tile: tile0 + h NT
  // K images: key r at r * 64 B, 16-byte chunk c at c ^ ((r >> 1) & 3) (64-byte swizzle)
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + 128 * k, h = idx >> 9, key = (idx >> 2) & 127, c = idx & 3;
    const uint4 v = *reinterpret_cast<const uint4*>(kbuf + key * 128 + (((4 * h + c) ^ (key & 7)) << 4));
    *reinterpret_cast<uint4*>(g.img + (tile0 + (long long)h * g.NT) * SLOT + key * 64 + ((c ^ ((key >> 1) & 3)) << 4)) = v;
  }
  // V^T images: warp w transposes (head, dim block) pairs w and w + 4
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int pr = warp + 4 * k, h = pr >> 2, db = pr & 3;
    transpose_v(vb_u, smem_u32(vts + h * VIB), 4 * h + db, db, lane);
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + 128 * k, h = idx >> 9, off = (idx & 511) * 16;
    *reinterpret_cast<uint4*>(g.img + (tile0 + (long long)h * g.NT) * SLOT + KIB + off) = *reinterpret_cast<const uint4*>(vts + h * VIB + off);
  }
}

// S (m64n128, f16 accumulators): s[2i] = row A (token 2 w4) cols 8i + 2t, + 1; s[2i + 1] row B.
// Edge stages: row A keeps cols [begA, endA), row B [begA + 1, endB); the rest -> -inf (in place: no wgmma is in
// flight during the softmax).

// Half indices 1024+i are exact for 0 <= i <= 128. Their encodings are
// 0x6400+i, so integer arithmetic constructs both halves without conversion.
DEVI uint32_t mask_index(int i) {
  const uint32_t h = 0x6400u + (uint32_t)min(max(i, 0), 128);
  return h | (h << 16);
}
DEVI uint32_t mask_ge(uint32_t a, uint32_t b) {
  uint32_t m;
  asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(m) : "r"(a), "r"(b));
  return m;
}
DEVI uint32_t mask_lt(uint32_t a, uint32_t b) {
  uint32_t m;
  asm("set.lt.u32.f16x2 %0, %1, %2;" : "=r"(m) : "r"(a), "r"(b));
  return m;
}
template <bool LOWER, bool UPPER>
DEVI void mask_packed(uint32_t (&s)[32], int t, int endA, int endB, int begA) {
  const uint32_t la = mask_index(begA), lb = mask_index(begA + 1);
  const uint32_t ea = mask_index(endA), eb = mask_index(endB);
  const uint32_t col = 0x64016400u + (uint32_t)(2 * t) * 0x00010001u;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int rb = j & 1;
    const uint32_t c = col + (uint32_t)(8 * (j >> 1)) * 0x00010001u;
    uint32_t keep = 0xFFFFFFFFu;
    if constexpr (LOWER) keep &= mask_ge(c, rb ? lb : la);
    if constexpr (UPPER) keep &= mask_lt(c, rb ? eb : ea);
    s[j] = (s[j] & keep) | (0xFC00FC00u & ~keep);
  }
}
DEVI void mask_s(uint32_t (&s)[32], int t, int endA, int endB, int begA) {
  // These predicates are uniform within each warp. No MMA is in flight here.
  if (begA + 1 <= 0) mask_packed<false, true>(s, t, endA, endB, begA);
  else if (endA >= 128 && endB >= 128) mask_packed<true, false>(s, t, endA, endB, begA);
  else mask_packed<true, true>(s, t, endA, endB, begA);
}
// Rows A / B of this thread's quad: the per-thread pair trees a / b reduced, then across the quad's 4 lanes.
DEVI void quad_max(uint32_t (&a)[8], uint32_t (&b)[8], float& mA, float& mB) {
#pragma unroll
  for (int i = 0; i < 4; ++i) { a[i] = hmax2(a[i], a[i + 4]); b[i] = hmax2(b[i], b[i + 4]); }
#pragma unroll
  for (int i = 0; i < 2; ++i) { a[i] = hmax2(a[i], a[i + 2]); b[i] = hmax2(b[i], b[i + 2]); }
  a[0] = hmax2(a[0], a[1]);
  b[0] = hmax2(b[0], b[1]);
  uint32_t v = hmax2(__byte_perm(a[0], b[0], 0x5410), __byte_perm(a[0], b[0], 0x7632));   // (max A, max B)
  v = hmax2(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = hmax2(v, __shfl_xor_sync(0xffffffffu, v, 2));
  const __half2 hv = *reinterpret_cast<const __half2*>(&v);
  mA = __low2float(hv);
  mB = __high2float(hv);
}
// Row maxima of S (raw scores) for rows A / B of this thread's quad.
DEVI void row_max(const uint32_t (&s)[32], float& mA, float& mB) {
  uint32_t a[8], b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { a[i] = hmax2(s[4 * i], s[4 * i + 2]); b[i] = hmax2(s[4 * i + 1], s[4 * i + 3]); }
  quad_max(a, b, mA, mB);
}
// Row maxima over two S tiles (256 keys): one more level of the tree, the same two shuffles.
DEVI void row_max2(const uint32_t (&s)[32], const uint32_t (&s2)[32], float& mA, float& mB) {
  uint32_t a[8], b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = hmax2(hmax2(s[4 * i], s[4 * i + 2]), hmax2(s2[4 * i], s2[4 * i + 2]));
    b[i] = hmax2(hmax2(s[4 * i + 1], s[4 * i + 3]), hmax2(s2[4 * i + 1], s2[4 * i + 3]));
  }
  quad_max(a, b, mA, mB);
}
// P as the PV MMA's A fragments; k-step ks takes score pairs i = 4 ks .. 4 ks + 3. t = S (8 sc) + (1079.5 - 8 ref)
// rounds to 1024 + the E4M3 code of 2^(S sc - ref) (Mitchell; -0.5 centres the error), clamped below at code 0
// (masked -inf too); codes packed by byte permutes.
DEVI void make_p(const uint32_t (&s)[32], uint32_t (&pa)[4][4], uint32_t sc2, uint32_t nA, uint32_t nB) {
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    uint32_t e[8];   // pairs (i = 4 ks + u, row A) at 2u, (row B) at 2u + 1
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int rb = 0; rb < 2; ++rb) e[2 * u + rb] = hmax2(hfma2(s[2 * (4 * ks + u) + rb], sc2, rb ? nB : nA), H2_1024);
    pa[ks][0] = __byte_perm(e[0], e[2], 0x6420);
    pa[ks][1] = __byte_perm(e[1], e[3], 0x6420);
    pa[ks][2] = __byte_perm(e[4], e[6], 0x6420);
    pa[ks][3] = __byte_perm(e[5], e[7], 0x6420);
  }
}
DEVI uint32_t addend(float ref) { return h2same(ref == -INFINITY ? 0.f : 1079.5f - 8.f * ref); }
// A new reference for row maximum x (scaled), on the (k + 1/2) / 8 grid (so 1079.5 - 8 ref is an f16 integer).
DEVI float new_ref(float x) { return (ceilf(8.f * (x - PO) - 0.5f) + 0.5f) * 0.125f; }
// Moves the reference of a row whose scaled maximum x passes ref + PO + TAU, rescaling its O columns and l (one warp
// vote skips the block when no row of the warp moves).
DEVI void update_refs(float xA, float xB, float& rA, float& rB, float& lA, float& lB, float (&o)[36]) {
  const bool upA = xA > rA + (PO + TAU), upB = xB > rB + (PO + TAU);
  if (__any_sync(0xffffffffu, upA || upB)) {
    const float nA = upA ? new_ref(xA) : rA, nB = upB ? new_ref(xB) : rB;
    const float aA = upA ? ex2(rA - nA) : 1.f, aB = upB ? ex2(rB - nB) : 1.f;   // 0 from -inf
#pragma unroll
    for (int i = 0; i < 8; ++i) { o[4 * i] *= aA; o[4 * i + 1] *= aA; o[4 * i + 2] *= aB; o[4 * i + 3] *= aB; }
    lA *= aA;
    lB *= aB;
    rA = nA;
    rB = nB;
  }
}

// NWG: consumer warpgroups, one 64-row tile each. K2: 256-key stages (two tiles a stage: one row-max tree, one vote and
// one rescale per 256 keys); its S (64 registers) and P (32) need the 3-warpgroup register budget.
// Edge stages, peeled: a CTA's stages run in three ranges, [0, lo) and [hi, n) through a stage body that tests each
// row for masking (as before) and [lo, hi) through a copy without the test (Masked<false>), where no row of the CTA
// can need it: every row's keys up to the stage's end lie below its causal / split limit (the smallest is the first
// token's, min(pfirst + 1, ke)), and every row's window starts at or before the stage's start (the latest start is the
// last row's, padding rows included). Stages of `span` keys from key kb0, nst of them.
template <bool B> struct Masked { static constexpr bool value = B; };
DEVI int floor_div(int a, int b) { return a >= 0 ? a / b : -((b - 1 - a) / b); }
DEVI void unmasked_range(int kb0, int span, int nst, int lim, int wstart_max, int win, int& lo, int& hi) {
  lo = win ? min(max(-floor_div(kb0 - wstart_max, span), 0), nst) : 0;   // first stage starting at or after wstart_max
  hi = min(max(floor_div(lim - kb0, span), lo), nst);                     // stages ending at or before lim
}


// Two scalar pair reductions cap temporary liveness while all 96 score words
// remain needed for the probability conversion.
DEVI void row_max3_serial(const uint32_t (&s)[32], const uint32_t (&b)[32], const uint32_t (&c)[32], float& mA, float& mB) {
  uint32_t a0 = 0xfc00fc00u, b0 = a0, a1 = a0, b1 = a0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a0 = hmax2(a0, hmax2(s[4*i], hmax2(b[4*i], c[4*i])));
    b0 = hmax2(b0, hmax2(s[4*i+1], hmax2(b[4*i+1], c[4*i+1])));
    a1 = hmax2(a1, hmax2(s[4*i+2], hmax2(b[4*i+2], c[4*i+2])));
    b1 = hmax2(b1, hmax2(s[4*i+3], hmax2(b[4*i+3], c[4*i+3])));
  }
  a0 = hmax2(a0, a1); b0 = hmax2(b0, b1);
  uint32_t v = hmax2(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));
  v = hmax2(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = hmax2(v, __shfl_xor_sync(0xffffffffu, v, 2));
  const __half2 hv = *reinterpret_cast<const __half2*>(&v);
  mA = __low2float(hv); mB = __high2float(hv);
}

DEVI void row_max2_serial(const uint32_t (&s)[32], const uint32_t (&b)[32], float& mA, float& mB) {
  uint32_t a0 = 0xfc00fc00u, b0 = a0, a1 = a0, b1 = a0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a0 = hmax2(a0, hmax2(s[4*i], b[4*i]));
    b0 = hmax2(b0, hmax2(s[4*i+1], b[4*i+1]));
    a1 = hmax2(a1, hmax2(s[4*i+2], b[4*i+2]));
    b1 = hmax2(b1, hmax2(s[4*i+3], b[4*i+3]));
  }
  a0 = hmax2(a0, a1); b0 = hmax2(b0, b1);
  uint32_t v = hmax2(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));
  v = hmax2(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = hmax2(v, __shfl_xor_sync(0xffffffffu, v, 2));
  const __half2 hv = *reinterpret_cast<const __half2*>(&v);
  mA = __low2float(hv); mB = __high2float(hv);
}

template <int NWG, bool K2, int KT = 2, int NQ = 1>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) fapf_fwd(const __grid_constant__ FapfArgs p) {
  constexpr int RN = KT == 3 ? 9 : NR;
  static_assert(!K2 || NWG == 3 || NWG == 2, "256-key stages need the 3-warpgroup register budget");
  static_assert(!K2 || RN % KT == 0, "256-key stages take ring slots in pairs (2 st, 2 st + 1 share a fill parity)");
  constexpr int NTH = 128 * (NWG + 1);     // + the producer warpgroup (one thread issues the copies)
  constexpr int TOK_CTA = 8 * NWG * NQ;
  constexpr int CREG = NWG == 2 ? 240 : NWG == 3 ? 160 : 112;   // setmaxnreg: the consumers' share of the register file
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // pointer arithmetic keeps it shared
  uint8_t* ring = smem;                                    // [RN][K image 8 KB | V^T image 8 KB | ones 1 KB]
  uint8_t* qs = ring + RN * RSL;                           // [NWG][64 rows][64 B], 64-byte swizzle
  uint8_t* gs = qs + NWG * NQ * 4096;                           // fused gate (one split): [TOK_CTA tokens][8 heads x 64] BF16
  uint64_t* full = reinterpret_cast<uint64_t*>(gs + TOK_CTA * 1024);
  uint64_t* empty = full + RN;
  uint64_t* gbar = empty + RN;
  const bool gated = p.gate && p.splits == 1;   // else the merge kernel applies the gate (or there is none)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);

  // work item: (token block descending, request, KV head, split)
  int x = blockIdx.x;
  const int split = x % p.splits; x /= p.splits;
  const int h = x & 1; x >>= 1;
  const int b = x % p.B;
  const int tb = (p.L + TOK_CTA - 1) / TOK_CTA - 1 - x / p.B;   // token blocks in descending order
  const int tok0 = tb * TOK_CTA, ntok = min(TOK_CTA, p.L - tok0);
  const int seq_l = __ldg(p.cache_seqlens + b), seq = seq_l - p.L;
  const int kbase = p.window ? max(0, seq - p.window + 1) : 0;    // key position of image tile 0 of request b
  const int pfirst = seq + tok0, plast = seq + tok0 + ntok - 1;
  const int kstart = p.window ? max(0, pfirst - p.window + 1) : 0;
  const int kend = plast + 1;
  const int ta = (kstart - kbase) >> 7, tz = (kend - kbase + SK - 1) >> 7;
  const int nst = tz - ta;
  const int st0 = (int)((long long)split * nst / p.splits), st1 = (int)((long long)(split + 1) * nst / p.splits);
  const int n = __shfl_sync(0xffffffffu, max(st1 - st0, 1), 0);           // >= 1 (an empty split runs one masked stage)
  const int tile0 = __shfl_sync(0xffffffffu, ta + st0, 0);                // image tile of stage 0
  const int kb0 = __shfl_sync(0xffffffffu, kbase + SK * (ta + st0), 0);   // key position of stage 0's first key
  const int ke = __shfl_sync(0xffffffffu, min(kend, kbase + SK * (ta + st1)), 0);   // keys at or past ke: masked

  if (tid == 0) {
    for (int i = 0; i < RN; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], NWG * 4); }
    mbar_init(gbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < VIB / 16; i += NTH) {  // the first, dummy PV reads slot RN - 1's (K2: and RN - 2's) V^T with P = 0
    reinterpret_cast<uint4*>(ring + (RN - 1) * RSL + KIB)[i] = make_uint4(0u, 0u, 0u, 0u);
    if (K2) reinterpret_cast<uint4*>(ring + (RN - 2) * RSL + KIB)[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  for (int i = tid; i < RN * 64; i += NTH)   // every slot's ones rows (the copies write only the first SLOT bytes)
    reinterpret_cast<uint4*>(ring + (i >> 6) * RSL + SLOT)[i & 63] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_proxy_async();
  __syncthreads();

  if (wg == NWG) {
    // ---- producer: one thread
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(PREG));
    if (tid == 128 * NWG) {
      const uint8_t* src = p.img + ((long long)b * 2 + h) * p.NT * SLOT;
      const uint32_t ring_u = smem_u32(ring);
      const int ncopy = K2 ? ((n + KT - 1) / KT) * KT : n;   // K2: whole tile pairs (a padding tile lies past ke: masked)
      for (int s = 0; s < ncopy; ++s) {
        const int slot = s % RN;
        mbar_wait(&empty[slot], ((s / RN) & 1) ^ 1);
        mbar_expect_tx(&full[slot], SLOT);
        bulk_copy(ring_u + slot * RSL, src + (long long)min(tile0 + s, p.NT - 1) * SLOT, SLOT, &full[slot]);
        if (gated && s + 1 == min(ncopy, RN)) {   // after the ring's first fill: the epilogue's gate rows (1 KB each)
          mbar_expect_tx(gbar, ntok * 1024);
          for (int j = 0; j < ntok; ++j) {
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1, {%2, %3, %4}], [%5];"
                         :: "r"(smem_u32(gs) + j * 1024), "l"(&p.gate_map),
                            "r"(0), "r"(8 * h), "r"(b * p.L + tok0 + j), "r"(smem_u32(gbar)) : "memory");
          }
        }
      }
    }
    return;
  }
  // ---- consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CREG));
  const int w4 = warp & 3, g = lane >> 2, t = lane & 3;
  const int tA = tok0 + 8 * NQ * wg + 2 * w4;            // rows A / B: tokens tA, tA + 1 of head 8 h + g
  const int posA = seq + tA;
#pragma unroll
  for (int qi = 0; qi < NQ; ++qi) {   // this warpgroup's 64 Q rows into shared memory (64-byte swizzle): row r = 16 w4' + 8 rr + g' = token 2 w4' + rr, head 8 h + g'
    const int i = tid & 127, r = i >> 1, half = i & 1;
    const int tok = tok0 + 8 * NQ * wg + 8 * qi + 2 * (r >> 4) + ((r >> 3) & 1);
    uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = v0;
    if (tok < tok0 + ntok) {
      const uint4* src = reinterpret_cast<const uint4*>(p.q + (((long long)b * p.L + tok) * 16 + 8 * h + (r & 7)) * 64 + 32 * half);
      v0 = src[0];
      v1 = src[1];
    }
    uint8_t* qrow = qs + (wg * NQ + qi) * 4096 + r * 64;
    const int sw = (r >> 1) & 3;
    *reinterpret_cast<uint4*>(qrow + (((2 * half) ^ sw) << 4)) = v0;
    *reinterpret_cast<uint4*>(qrow + (((2 * half + 1) ^ sw) << 4)) = v1;
    fence_proxy_async();
    named_sync(2 + wg, 128);
  }
  const uint64_t qdesc = desc_sw64(smem_u32(qs + wg * NQ * 4096));
  const float sc = p.sc_log2 * __ldg(p.k_scale);
  const uint32_t sc2 = h2same(8.f * sc);
  const uint32_t klo = desc_lo(smem_u32(ring)), vlo = desc_lo(smem_u32(ring + KIB));
  uint32_t s[32];
  float o[36];   // O (64 columns) | row sums (the 8 ones columns, restarted every stage)
  uint32_t pa[4][4];
  float rA = -INFINITY, rB = -INFINITY, lA = 0.f, lB = 0.f;
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) pa[i >> 2][i & 3] = 0u;
  fence_regs(o); fence_regs(pa);
  const int win = p.window;
  const int lim = min(pfirst + 1, ke);                    // every row may attend keys below lim
  const int wstart_max = seq + tok0 + TOK_CTA - win;      // no row's window starts after this key (window layers)
  auto finish = [&](float (&o)[36], int tA, float rA, float rB, float lA, float lB) {
  // epilogue
  const float vsc = __ldg(p.v_scale);
  const long long R = (long long)p.B * p.L * 16;
  const bool vA = tA < tok0 + ntok, vB = tA + 1 < tok0 + ntok;
  const long long rowA = ((long long)b * p.L + tA) * 16 + 8 * h + g, rowB = rowA + 16;
  if (p.splits == 1) {
    float iA = lA > 0.f ? vsc / lA : 0.f, iB = lB > 0.f ? vsc / lB : 0.f;
    const __nv_bfloat16* gA = reinterpret_cast<const __nv_bfloat16*>(gs + (tA - tok0) * 1024 + g * 128) + 2 * t;
    if (gated) {    // o in BF16, then the head's RMS over its 64 dims (this quad's 4 x 16)
      mbar_wait(gbar, 0);
      float sA = 0.f, sB = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[4 * i] = bf16r(o[4 * i] * iA); o[4 * i + 1] = bf16r(o[4 * i + 1] * iA);
        o[4 * i + 2] = bf16r(o[4 * i + 2] * iB); o[4 * i + 3] = bf16r(o[4 * i + 3] * iB);
        sA = fmaf(o[4 * i], o[4 * i], fmaf(o[4 * i + 1], o[4 * i + 1], sA));
        sB = fmaf(o[4 * i + 2], o[4 * i + 2], fmaf(o[4 * i + 3], o[4 * i + 3], sB));
      }
      sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
      sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
      iA = rsqrtf(sA * (1.f / 64) + p.o_eps);
      iB = rsqrtf(sB * (1.f / 64) + p.o_eps);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 xA = make_float2(o[4 * i] * iA, o[4 * i + 1] * iA), xB = make_float2(o[4 * i + 2] * iB, o[4 * i + 3] * iB);
      if (gated) {
        const float2 sa = vA ? sigmoid2(*reinterpret_cast<const __nv_bfloat162*>(gA + 8 * (i ^ g))) : make_float2(0.f, 0.f);
        const float2 sb = vB ? sigmoid2(*reinterpret_cast<const __nv_bfloat162*>(gA + 512 + 8 * (i ^ g)))
                             : make_float2(0.f, 0.f);
        xA.x *= sa.x; xA.y *= sa.y; xB.x *= sb.x; xB.y *= sb.y;
      }
      if (vA) *reinterpret_cast<__nv_bfloat162*>(p.out + rowA * 64 + 8 * i + 2 * t) = __floats2bfloat162_rn(xA.x, xA.y);
      if (vB) *reinterpret_cast<__nv_bfloat162*>(p.out + rowB * 64 + 8 * i + 2 * t) = __floats2bfloat162_rn(xB.x, xB.y);
    }
  } else {
    float* po = p.part_o + (long long)split * R * 64;
    float2* pml = reinterpret_cast<float2*>(p.part_ml) + (long long)split * R;
    const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (vA) *reinterpret_cast<float2*>(po + rowA * 64 + 8 * i + 2 * t) = make_float2(o[4 * i] * iA, o[4 * i + 1] * iA);
      if (vB) *reinterpret_cast<float2*>(po + rowB * 64 + 8 * i + 2 * t) = make_float2(o[4 * i + 2] * iB, o[4 * i + 3] * iB);
    }
    if (t == 0) {
      if (vA) pml[rowA] = make_float2(rA, lA);
      if (vB) pml[rowB] = make_float2(rB, lB);
    }
  }
  };
  if constexpr (NQ == 2) {
    static_assert(NWG == 2 && K2 && KT == 2, "Q2 uses two 240-register consumers and two key tiles");
    const uint64_t qdesc1 = desc_sw64(smem_u32(qs + (wg * NQ + 1) * 4096));
    uint32_t s2[32], s3[32], s4[32];
    auto& p0 = *reinterpret_cast<uint32_t (*)[4][4]>(s);
    auto& p1 = *reinterpret_cast<uint32_t (*)[4][4]>(s2);
    auto& p2 = *reinterpret_cast<uint32_t (*)[4][4]>(s3);
    auto& p3 = *reinterpret_cast<uint32_t (*)[4][4]>(s4);
    float o1[36];
    float r1A = -INFINITY, r1B = -INFINITY, l1A = 0.f, l1B = 0.f;
#pragma unroll
    for (int i = 0; i < 36; ++i) o1[i] = 0.f;
    fence_regs(o1);
    const int n2 = (n + 1) / 2;
    int lo, hi;
    unmasked_range(kb0, 2 * SK, n2, lim, wstart_max, win, lo, hi);
    bool ready = false;
    auto stage = [&](int st, auto masked) {
      const int sa = (2 * st) % RN, prev = (sa + RN - 2) % RN;
      const uint32_t par = ((2 * st) / RN) & 1;
      if (!ready) { mbar_wait(&full[sa], par); mbar_wait(&full[sa + 1], par); }
      wg_fence();
      if (st > 0) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p0[ks], vlo + prev * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p1[ks], vlo + (prev + 1) * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) wgmma_pv(o1, p2[ks], vlo + prev * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) wgmma_pv(o1, p3[ks], vlo + (prev + 1) * (RSL >> 4) + 2 * ks, 1);
        wg_commit(); wg_wait0();
        fence_regs(o); fence_regs(o1);
        fence_regs(p0); fence_regs(p1); fence_regs(p2); fence_regs(p3);
        if (lane == 0) { mbar_arrive(&empty[prev]); mbar_arrive(&empty[prev + 1]); }
        lA += o[32]; lB += o[34]; l1A += o1[32]; l1B += o1[34];
        o[32] = o[33] = o[34] = o[35] = 0.f;
        o1[32] = o1[33] = o1[34] = o1[35] = 0.f;
      }
      wg_fence();
      wgmma_qk_init(s, qdesc, klo + sa * (RSL >> 4), 0);
      wgmma_qk(s, qdesc + 2, klo + sa * (RSL >> 4) + 2, 1);
      wgmma_qk_init(s2, qdesc, klo + (sa + 1) * (RSL >> 4), 0);
      wgmma_qk(s2, qdesc + 2, klo + (sa + 1) * (RSL >> 4) + 2, 1);
      wgmma_qk_init(s3, qdesc1, klo + sa * (RSL >> 4), 0);
      wgmma_qk(s3, qdesc1 + 2, klo + sa * (RSL >> 4) + 2, 1);
      wgmma_qk_init(s4, qdesc1, klo + (sa + 1) * (RSL >> 4), 0);
      wgmma_qk(s4, qdesc1 + 2, klo + (sa + 1) * (RSL >> 4) + 2, 1);
      wg_commit();
      if (st + 1 < n2) {
        const uint32_t np = ((2 * st + 2) / RN) & 1;
        ready = mbar_test(&full[(sa + 2) % RN], np) && mbar_test(&full[(sa + 3) % RN], np);
      }
      wg_wait0();
      fence_regs(s); fence_regs(s2); fence_regs(s3); fence_regs(s4);
      if constexpr (decltype(masked)::value) {
        int mask_pos = posA, mask_ke = ke, mask_win = win;
        // Keep per-row endpoints after QK retirement. The empty asm is a value
        // barrier for the compiler and does not change any runtime value.
        asm volatile("" : "+r"(mask_pos), "+r"(mask_ke), "+r"(mask_win));
        const int kb = kb0 + st * 2 * SK;
        const int ea = min(mask_pos + 1, mask_ke) - kb, eb = min(mask_pos + 2, mask_ke) - kb;
        const int ba = mask_win ? mask_pos - mask_win + 1 - kb : -(1 << 30);
        if (ea < SK || ba + 1 > 0) mask_s(s, t, ea, eb, ba);
        if (ea < 2 * SK || ba + 1 > SK) mask_s(s2, t, ea - SK, eb - SK, ba - SK);
        const int e1a = min(mask_pos + 9, mask_ke) - kb, e1b = min(mask_pos + 10, mask_ke) - kb;
        const int b1a = mask_win ? mask_pos + 9 - mask_win - kb : -(1 << 30);
        if (e1a < SK || b1a + 1 > 0) mask_s(s3, t, e1a, e1b, b1a);
        if (e1a < 2 * SK || b1a + 1 > SK) mask_s(s4, t, e1a - SK, e1b - SK, b1a - SK);
      }
      float mA, mB;
      row_max2_serial(s, s2, mA, mB);
      update_refs(mA * sc, mB * sc, rA, rB, lA, lB, o);
      make_p(s, p0, sc2, addend(rA), addend(rB));
      make_p(s2, p1, sc2, addend(rA), addend(rB));
      row_max2_serial(s3, s4, mA, mB);
      update_refs(mA * sc, mB * sc, r1A, r1B, l1A, l1B, o1);
      make_p(s3, p2, sc2, addend(r1A), addend(r1B));
      make_p(s4, p3, sc2, addend(r1A), addend(r1B));
    };
    int st = 0;
    for (int pass = 0; pass < 2; ++pass) {
      const int stop = pass == 0 ? lo : n2;
      for (; st < p.max_st; ++st) { if (st >= stop) break; stage(st, Masked<true>{}); }
      if (pass == 0) for (; st < p.max_st; ++st) { if (st >= hi) break; stage(st, Masked<false>{}); }
    }
    const int la = (2 * n2 - 2) % RN;
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p0[ks], vlo + la * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p1[ks], vlo + (la + 1) * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o1, p2[ks], vlo + la * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o1, p3[ks], vlo + (la + 1) * (RSL >> 4) + 2 * ks, 1);
    wg_commit(); wg_wait0(); fence_regs(o); fence_regs(o1);
    lA += o[32]; lB += o[34]; l1A += o1[32]; l1B += o1[34];
    finish(o, tA, rA, rB, lA, lB);
    finish(o1, tA + 8, r1A, r1B, l1A, l1B);
    return;
  } else if constexpr (K2 && KT == 3) {
    uint32_t s2[32], s3[32];
    auto& p0 = *reinterpret_cast<uint32_t (*)[4][4]>(s);
    auto& p1 = *reinterpret_cast<uint32_t (*)[4][4]>(s2);
    auto& p2 = *reinterpret_cast<uint32_t (*)[4][4]>(s3);
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = s2[i] = s3[i] = 0;
    fence_regs(s); fence_regs(s2); fence_regs(s3);
    const int n3 = (n + 2) / 3;
    int lo, hi;
    unmasked_range(kb0, 3 * SK, n3, lim, wstart_max, win, lo, hi);
    bool ready = false;
    auto stage = [&](int st, auto masked) {
      const int sa = (3 * st) % RN, prev = (sa + RN - 3) % RN;
      const uint32_t par = ((3 * st) / RN) & 1;
      if (!ready) {
        mbar_wait(&full[sa], par); mbar_wait(&full[sa + 1], par); mbar_wait(&full[sa + 2], par);
      }
      wg_fence();
      // Old P occupies the first half of each score array. Retire its PV
      // before current QK reuses those exact registers.
      if (st > 0) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p0[ks], vlo + prev * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p1[ks], vlo + (prev + 1) * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p2[ks], vlo + (prev + 2) * (RSL >> 4) + 2 * ks, 1);
        wg_commit(); wg_wait0();
        fence_regs(o); fence_regs(p0); fence_regs(p1); fence_regs(p2);
        if (lane == 0) { mbar_arrive(&empty[prev]); mbar_arrive(&empty[prev + 1]); mbar_arrive(&empty[prev + 2]); }
        lA += o[32]; lB += o[34];
        o[32] = o[33] = o[34] = o[35] = 0.f;
      }
      wg_fence();
      wgmma_qk_init(s, qdesc, klo + sa * (RSL >> 4), 0);
      wgmma_qk(s, qdesc + 2, klo + sa * (RSL >> 4) + 2, 1);
      wgmma_qk_init(s2, qdesc, klo + (sa + 1) * (RSL >> 4), 0);
      wgmma_qk(s2, qdesc + 2, klo + (sa + 1) * (RSL >> 4) + 2, 1);
      wgmma_qk_init(s3, qdesc, klo + (sa + 2) * (RSL >> 4), 0);
      wgmma_qk(s3, qdesc + 2, klo + (sa + 2) * (RSL >> 4) + 2, 1);
      wg_commit();
      if (st + 1 < n3) {
        const uint32_t np = ((3 * st + 3) / RN) & 1;
        ready = mbar_test(&full[(sa + 3) % RN], np) && mbar_test(&full[(sa + 4) % RN], np) && mbar_test(&full[(sa + 5) % RN], np);
      }
      wg_wait0();
      fence_regs(s); fence_regs(s2); fence_regs(s3);
      if constexpr (decltype(masked)::value) {
        const int kb = kb0 + st * 3 * SK;
        const int ea = min(posA + 1, ke) - kb, eb = min(posA + 2, ke) - kb;
        const int ba = win ? posA - win + 1 - kb : -(1 << 30);
        if (ea < SK || ba + 1 > 0) mask_s(s, t, ea, eb, ba);
        if (ea < 2 * SK || ba + 1 > SK) mask_s(s2, t, ea - SK, eb - SK, ba - SK);
        if (ea < 3 * SK || ba + 1 > 2 * SK) mask_s(s3, t, ea - 2 * SK, eb - 2 * SK, ba - 2 * SK);
      }
      float mA, mB;
      row_max3_serial(s, s2, s3, mA, mB);
      update_refs(mA * sc, mB * sc, rA, rB, lA, lB, o);
      // For each 8 score words, produce 4 P words at a lower index. Stores
      // cannot clobber any score required by a later conversion group.
      make_p(s, p0, sc2, addend(rA), addend(rB));
      make_p(s2, p1, sc2, addend(rA), addend(rB));
      make_p(s3, p2, sc2, addend(rA), addend(rB));
    };
    int st = 0;
    for (int pass = 0; pass < 2; ++pass) {
      const int stop = pass == 0 ? lo : n3;
      for (; st < p.max_st; ++st) { if (st >= stop) break; stage(st, Masked<true>{}); }
      if (pass == 0) for (; st < p.max_st; ++st) { if (st >= hi) break; stage(st, Masked<false>{}); }
    }
    const int la = (3 * n3 - 3) % RN;
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p0[ks], vlo + la * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p1[ks], vlo + (la + 1) * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, p2[ks], vlo + (la + 2) * (RSL >> 4) + 2 * ks, 1);
    wg_commit(); wg_wait0(); fence_regs(o);
    lA += o[32]; lB += o[34];
  } else if constexpr (K2) {
    // Per stage, two tiles (slots 2 st, 2 st + 1; RN is even): QK(st) as two S halves and PV(st - 1) over both previous
    // slots, issued and retired together; then one softmax over the 256 keys. At st = 0, PV(-1) is a dummy (P = 0
    // against the two zeroed V^T halves).
    uint32_t s2[32], pb[4][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) pb[i >> 2][i & 3] = 0u;
    fence_regs(pb);
    const int n2 = (n + 1) >> 1;
    int lo, hi;
    unmasked_range(kb0, 2 * SK, n2, lim, wstart_max, win, lo, hi);
    bool ready = false;   // this stage's two tiles are known to have landed (tested while the previous MMAs ran)
    auto stage = [&](int st, auto masked) {
      const int sa = (2 * st) % RN, sb = sa + 1, psa = (sa + RN - 2) % RN, psb = psa + 1;
      const uint32_t par = ((2 * st) / RN) & 1;
      if (!ready) { mbar_wait(&full[sa], par); mbar_wait(&full[sb], par); }
      wg_fence();
      wgmma_qk(s, qdesc, klo + sa * (RSL >> 4), 0);
      wgmma_qk(s, qdesc + 2, klo + sa * (RSL >> 4) + 2, 1);
      wgmma_qk(s2, qdesc, klo + sb * (RSL >> 4), 0);
      wgmma_qk(s2, qdesc + 2, klo + sb * (RSL >> 4) + 2, 1);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, pa[ks], vlo + psa * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, pb[ks], vlo + psb * (RSL >> 4) + 2 * ks, 1);
      wg_commit();
      if (st + 1 < n2) {
        const uint32_t npar = ((2 * st + 2) / RN) & 1;
        ready = mbar_test(&full[(sa + 2) % RN], npar) && mbar_test(&full[(sa + 3) % RN], npar);
      }
      wg_wait0();
      fence_regs(s); fence_regs(s2); fence_regs(o); fence_regs(pa); fence_regs(pb);
      if (st > 0 && lane == 0) { mbar_arrive(&empty[psa]); mbar_arrive(&empty[psb]); }   // stage st - 1's tiles consumed
      lA += o[32]; lB += o[34];
      o[32] = o[33] = o[34] = o[35] = 0.f;   // nothing is in flight: the row sums restart every stage
      if constexpr (decltype(masked)::value) {
        const int kb = kb0 + st * 2 * SK;
        const int endA = min(posA + 1, ke) - kb, endB = min(posA + 2, ke) - kb;
        const int begA = win ? posA - win + 1 - kb : -(1 << 30);
        if (endA < SK || begA + 1 > 0) mask_s(s, t, endA, endB, begA);
        if (endA < 2 * SK || begA + 1 > SK) mask_s(s2, t, endA - SK, endB - SK, begA - SK);
      }
      float mA, mB;
      row_max2(s, s2, mA, mB);
      update_refs(mA * sc, mB * sc, rA, rB, lA, lB, o);
      make_p(s, pa, sc2, addend(rA), addend(rB));
      make_p(s2, pb, sc2, addend(rA), addend(rB));
    };
    // Bounds from the kernel parameters keep the stage index uniform. Pass 0: the masked head, then the unmasked
    // middle; pass 1: the masked tail (one masked and one unmasked copy of the stage in the binary).
    int st = 0;
    for (int pass = 0; pass < 2; ++pass) {
      const int stop = pass == 0 ? lo : n2;
      for (; st < p.max_st; ++st) { if (st >= stop) break; stage(st, Masked<true>{}); }
      if (pass == 0) for (; st < p.max_st; ++st) { if (st >= hi) break; stage(st, Masked<false>{}); }
    }
    const int la = (2 * n2 - 2) % RN;
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, pa[ks], vlo + la * (RSL >> 4) + 2 * ks, 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, pb[ks], vlo + (la + 1) * (RSL >> 4) + 2 * ks, 1);
    wg_commit();
    wg_wait0();
    fence_regs(o);
    lA += o[32]; lB += o[34];
  } else {
    // Per stage: QK(st) and PV(st - 1) issued together and retired together (nothing in flight during the softmax, so
    // ptxas keeps them asynchronous); one warpgroup's MMAs overlap the other warpgroups' softmax. At st = 0, PV(-1) is
    // a dummy (P = 0 against a zeroed V^T half).
    int lo, hi;
    unmasked_range(kb0, SK, n, lim, wstart_max, win, lo, hi);
    bool ready = false;   // this stage's tile is known to have landed (tested while the previous stage's MMAs ran)
    auto stage = [&](int st, auto masked) {
      const int slot = st % RN, pslot = (st + RN - 1) % RN;
      if (!ready) mbar_wait(&full[slot], (st / RN) & 1);
      wg_fence();
      wgmma_qk(s, qdesc, klo + slot * (RSL >> 4), 0);
      wgmma_qk(s, qdesc + 2, klo + slot * (RSL >> 4) + 2, 1);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, pa[ks], vlo + pslot * (RSL >> 4) + 2 * ks, 1);
      wg_commit();
      ready = st + 1 < n && mbar_test(&full[(st + 1) % RN], ((st + 1) / RN) & 1);
      wg_wait0();
      fence_regs(s); fence_regs(o); fence_regs(pa);
      if (st > 0 && lane == 0) mbar_arrive(&empty[pslot]);   // stage st - 1's tile consumed
      lA += o[32]; lB += o[34];
      o[32] = o[33] = o[34] = o[35] = 0.f;   // nothing is in flight: the row sums restart every stage
      if constexpr (decltype(masked)::value) {
        const int kb = kb0 + st * SK;
        const int endA = min(posA + 1, ke) - kb, endB = min(posA + 2, ke) - kb;
        const int begA = win ? posA - win + 1 - kb : -(1 << 30);
        if (endA < SK || begA + 1 > 0) mask_s(s, t, endA, endB, begA);
      }
      float mA, mB;
      row_max(s, mA, mB);
      update_refs(mA * sc, mB * sc, rA, rB, lA, lB, o);
      make_p(s, pa, sc2, addend(rA), addend(rB));
    };
    // Bounds from the kernel parameters keep the stage index uniform. Pass 0: the masked head, then the unmasked
    // middle; pass 1: the masked tail (one masked and one unmasked copy of the stage in the binary).
    int st = 0;
    for (int pass = 0; pass < 2; ++pass) {
      const int stop = pass == 0 ? lo : n;
      for (; st < p.max_st; ++st) { if (st >= stop) break; stage(st, Masked<true>{}); }
      if (pass == 0) for (; st < p.max_st; ++st) { if (st >= hi) break; stage(st, Masked<false>{}); }
    }
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_pv(o, pa[ks], vlo + ((n - 1) % RN) * (RSL >> 4) + 2 * ks, 1);
    wg_commit();
    wg_wait0();
    fence_regs(o);
    lA += o[32]; lB += o[34];
  }
  finish(o, tA, rA, rB, lA, lB);
}

// Split-KV merge: 16 threads a row (token, head), 4 dims each; a warp merges 2 rows. Two branch-free passes over the
// splits (the references' max, then the weighted sum), unrolled 4 so each pass has its loads in flight together; an
// empty split has l = 0 and zero partials, so it adds exactly nothing.
__global__ void fapf_combine(FapfArgs p) {
  const float2* part_ml = reinterpret_cast<const float2*>(p.part_ml);
  const long long R = (long long)p.B * p.L * 16;
  const long long row = (long long)blockIdx.x * 16 + (threadIdx.x >> 4);
  const int q = threadIdx.x & 15;
  if (row >= R) return;
  float M = -INFINITY;
#pragma unroll 4
  for (int s = 0; s < p.splits; ++s) {
    const float2 ml = part_ml[s * R + row];
    M = ml.y > 0.f ? fmaxf(M, ml.x) : M;
  }
  float L = 0.f;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int s = 0; s < p.splits; ++s) {
    const float2 ml = part_ml[s * R + row];
    const float4 v = *reinterpret_cast<const float4*>(p.part_o + (s * R + row) * 64 + 4 * q);
    const float w = ml.y > 0.f ? ml.y * exp2f(ml.x - M) : 0.f;
    L += w;
    a.x = fmaf(w, v.x, a.x);
    a.y = fmaf(w, v.y, a.y);
    a.z = fmaf(w, v.z, a.z);
    a.w = fmaf(w, v.w, a.w);
  }
  float inv = L > 0.f ? __ldg(p.v_scale) / L : 0.f;
  if (p.gate) {   // o in BF16, then the head's RMS over its 64 dims (this row's 16 lanes) and the sigmoid gate
    const unsigned lanes = 0xffffu << (threadIdx.x & 16);   // this row's half-warp
    a = make_float4(bf16r(a.x * inv), bf16r(a.y * inv), bf16r(a.z * inv), bf16r(a.w * inv));
    float ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(lanes, ss, m);
    inv = rsqrtf(ss * (1.f / 64) + p.o_eps);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(p.gate + (row >> 4) * p.gate_stride + (row & 15) * 64 + 4 * q);
    const float2 g0 = sigmoid2(gp[0]), g1 = sigmoid2(gp[1]);
    a.x *= g0.x; a.y *= g0.y; a.z *= g1.x; a.w *= g1.y;
  }
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(p.out + row * 64 + 4 * q);
  o[0] = __floats2bfloat162_rn(a.x * inv, a.y * inv);
  o[1] = __floats2bfloat162_rn(a.z * inv, a.w * inv);
}

}  // namespace fapf

cudaError_t fapf_launch(const FapfArgs& a, cudaStream_t stream) {
  using namespace fapf;
  const int gsmem = 3 * 16384 + 1024;
  auto smem = [](int w) { return NR * RSL + w * 4096 + 8 * w * 1024 + 2 * NR * 8 + 8 + 1024; };
  constexpr int smem3 = 9 * RSL + 3 * 4096 + 24 * 1024 + 18 * 8 + 8 + 1024;
  constexpr int smemq2 = NR * RSL + 4 * 4096 + 32 * 1024 + 2 * NR * 8 + 8 + 1024;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fapf_gather, cudaFuncAttributeMaxDynamicSharedMemorySize, gsmem);
    cudaFuncSetAttribute(fapf_fwd<3, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem(3));
    cudaFuncSetAttribute(fapf_fwd<3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem(3));
    cudaFuncSetAttribute(fapf_fwd<4, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem(4));
    cudaFuncSetAttribute(fapf_fwd<3, true, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3);
    cudaFuncSetAttribute(fapf_fwd<2, true, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemq2);
    attr = true;
  }
  fapf_gather<<<dim3((unsigned)a.NT, (unsigned)a.B), 128, gsmem, stream>>>(a);
  const int tq = a.k2 == 3 ? 32 : 8 * a.nwg;
  const int ntb = (a.L + tq - 1) / tq;   // token blocks of 8 nwg (as fapf_fwd computes them)
  const unsigned grid = ntb * a.B * 2 * a.splits;
  if (a.k2 == 3) fapf_fwd<2, true, 2, 2><<<grid, 128 * 3, smemq2, stream>>>(a);
  else if (a.k2 == 2) fapf_fwd<3, true, 3><<<grid, 128 * 4, smem3, stream>>>(a);
  else if (a.k2) fapf_fwd<3, true><<<grid, 128 * 4, smem(3), stream>>>(a);
  else if (a.nwg == 4) fapf_fwd<4, false><<<grid, 128 * 5, smem(4), stream>>>(a);
  else fapf_fwd<3, false><<<grid, 128 * 4, smem(3), stream>>>(a);
  if (a.splits > 1) {
    const long long R = (long long)a.B * a.L * 16;
    fapf_combine<<<(unsigned)((R + 15) / 16), 256, 0, stream>>>(a);
  }
  return cudaGetLastError();
}
""".replace(
        "WGMMA_DEFS",
        _wgmma_def("wgmma_qk", 128, "0x8000002000000000", ss=True, f16acc=True)
        + _wgmma_def("wgmma_pv", 72, "0x4000004000000000")
        + _wgmma_def(
            "wgmma_qk_init", 128, "0x8000002000000000", ss=True, f16acc=True
        ).replace('"+r"', '"=r"'),
    )
)
_FAPF_CPP = (
    r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
"""
    + _FAPF_ABI
    + r"""
void fapf_run(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
              torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
              torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor img, int64_t L, int64_t page_size,
              int64_t window, double sc_log2, int64_t splits, int64_t max_st, int64_t nwg, int64_t k2,
              c10::optional<torch::Tensor> gate, double o_eps) {
  FapfArgs a;
  a.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  a.k_cache = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  a.v_cache = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
  a.page_table = page_table.data_ptr<int>();
  a.cache_seqlens = cache_seqlens.data_ptr<int>();
  a.k_scale = k_scale.data_ptr<float>();
  a.v_scale = v_scale.data_ptr<float>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.part_o = splits > 1 ? part_o.data_ptr<float>() : nullptr;
  a.part_ml = splits > 1 ? part_ml.data_ptr<float>() : nullptr;
  a.img = img.data_ptr<uint8_t>();
  a.B = (int)cache_seqlens.size(0);
  a.NT = (int)img.size(2);
  a.L = (int)L;
  a.page_size = (int)page_size;
  a.window = (int)window;
  a.max_pages = (int)page_table.size(1);
  a.splits = (int)splits;
  a.max_st = (int)max_st;
  a.nwg = (int)nwg;
  a.k2 = (int)k2;
  a.sc_log2 = (float)sc_log2;
  a.gate = nullptr;
  if (gate) {
    // The producer bulk-copies 1 KB gate rows: every row must start 16-byte aligned.
    TORCH_CHECK(gate->scalar_type() == at::kBFloat16 && gate->dim() == 2 && gate->size(0) == q.size(0) &&
                gate->size(1) == 1024 && gate->stride(1) == 1 && gate->stride(0) % 8 == 0 &&
                reinterpret_cast<uintptr_t>(gate->data_ptr()) % 16 == 0, "fapf: bad gate");
    a.gate = reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr());
    a.gate_stride = (int)gate->stride(0);
    if (splits == 1) {
      const cuuint64_t dims[3] = {64, 16, (cuuint64_t)a.B * a.L};
      const cuuint64_t strides[2] = {128, (cuuint64_t)a.gate_stride * 2};
      const cuuint32_t box[3] = {64, 8, 1}, steps[3] = {1, 1, 1};
      const CUresult err = cuTensorMapEncodeTiled(&a.gate_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          3, gate->data_ptr(), dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(err == CUDA_SUCCESS, "fapf: gate tensor map failed: ", (int)err);
    }
  }
  a.o_eps = (float)o_eps;
  C10_CUDA_CHECK(fapf_launch(a, at::cuda::getCurrentCUDAStream()));
}
"""
)
_FAPF_TOK = 24  # query tokens per CTA with 3 consumer warpgroups (8 per warpgroup)
_FAPF_SK = 128  # keys per stage (one tile image)
# Attention cost of each kernel variant (nwg, 256-key stages): us per (wave x 128-key stage), us per wave (a CTA's
# fixed cost: Q load, ring setup, pipeline fill, epilogue), fitted to a 48-shape grid of batch 1-4, contexts 0-80000,
# T 300-16384, full and sliding (4% rms).
_FAPF_RATES = {
    (3, False): (0.700, 6.16),
    (4, False): (0.923, 7.03),
    (3, True): (0.650, 6.34),
}
# The model replaces the prior rule's variant only when it predicts at least this gain: smaller predicted gains are
# inside its error and were measured to regress by up to 4% (held-out shapes).
_FAPF_SWITCH = 0.02
# Prior rule: 256-key stages replace a 4-warpgroup choice on full layers from this many 128-key stages an item.
_FAPF_K2_MIN_STAGES = 400
_FAPF_LOG2E = 1.4426950408889634


@functools.cache
def _fapf_module():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="muse_prefill_codex_q2plan",
        cpp_sources=_FAPF_CPP,
        cuda_sources=_FAPF_SRC,
        functions=["fapf_run"],
        extra_ldflags=["-lcuda"],
        extra_cuda_cflags=_CUDA_FLAGS,
    )


def _fapf_plan(cfg, max_ctx, n_sm, split_keys=True, overhead=3.0):
    """(split-KV count, an upper bound on a CTA's 128-key stages, tile images per (request, KV head), consumer
    warpgroups, 256-key stages) from shapes only.

    Variants: 3 or 4 warpgroups with 128-key stages; on full layers also 3 with 256-key stages. Each gets its split
    count from waves x (stages per split + overhead) and a modelled time from _FAPF_RATES. The prior rule picks 4
    warpgroups when the 3-warpgroup grid fills >= 4 waves and, on full layers, 256-key stages unless 4 warpgroups were
    picked and an item averages fewer than _FAPF_K2_MIN_STAGES 128-key stages; the model's best variant replaces it
    when predicted at least _FAPF_SWITCH faster. split_keys=False is the gate-beside path: 3 warpgroups, 128-key
    stages, one split."""
    length, window = cfg["q_len"], cfg["window"]
    n_tiles = (
        -(-((window - 1 + length) if window else (max_ctx + length)) // _FAPF_SK) + 1
    )
    heads = cfg["batch"] * cfg["num_kv_heads"]
    if not split_keys:
        return 1, n_tiles + 2, n_tiles, 3, False
    # Experimental measured region; nearby and full-layer gates qualify it.
    if (
        window == 0
        and cfg["batch"] == 1
        and 8192 <= length <= 16384
        and 32768 <= max_ctx <= 80000
    ):
        return 1, n_tiles + 4, n_tiles, 2, 3
    plans = {}
    for nwg, k2 in [(3, False), (4, False)] + ([(3, True)] if window == 0 else []):
        tok = 8 * nwg
        items = -(-length // tok) * heads
        stages = max(
            1.0,
            ((window + tok + _FAPF_SK) if window else (max_ctx + length / 2))
            / _FAPF_SK,
        )
        best = None
        for sp in range(1, 17):  # minimize waves x (stages per split + overhead)
            cost = -(-(items * sp) // n_sm) * (stages / sp + overhead) + (
                0.5 if sp > 1 else 0.0
            )
            if best is None or cost < best[0] - 1e-9:
                best = (cost, sp)
        sp = best[1]
        per_cta = (
            2 * math.ceil(stages / sp / 2) if k2 else stages / sp
        )  # 256-key stages take whole tile pairs
        alpha, beta = _FAPF_RATES[(nwg, k2)]
        plans[(nwg, k2)] = (-(-(items * sp) // n_sm) * (alpha * per_cta + beta), sp)
    prior_nwg = 4 if -(-length // _FAPF_TOK) * heads >= 4 * n_sm else 3
    prior_k2 = window == 0 and (
        prior_nwg == 3 or (max_ctx + length / 2) / _FAPF_SK >= _FAPF_K2_MIN_STAGES
    )
    choice = (3, True) if prior_k2 else (prior_nwg, False)
    fastest = min(plans, key=lambda v: plans[v][0])
    if plans[fastest][0] < plans[choice][0] * (1 - _FAPF_SWITCH):
        choice = fastest
    nwg, k2 = choice
    sp = plans[choice][1]
    return sp, -(-n_tiles // sp) + 4, n_tiles, nwg, 2 if k2 else 0


def _fapf_attend(q8, data, cfg, mod, n_sm, split_keys=True, gate=None):
    """[tokens, heads, 64] FP8 queries -> BF16 attention output over the paged FP8 cache; with gate ([tokens, 1024]
    BF16, heads of 64) the output gets the per-head RMSNorm and the sigmoid gate in the store. split_keys=False runs
    one 3-warpgroup CTA per (request, KV head, 24 tokens): exactly B * 2 * ceil(L / 24) CTAs."""
    tokens, heads, d = q8.shape
    length, page = cfg["q_len"], cfg["page_size"]
    pt = data["page_table"]
    splits, max_st, n_tiles, nwg, k2 = _fapf_plan(
        cfg, pt.shape[1] * page - length, n_sm, split_keys
    )
    out = torch.empty_like(q8, dtype=torch.bfloat16)
    img = torch.empty(
        (cfg["batch"], cfg["num_kv_heads"], n_tiles, 2 * _FAPF_SK * d),
        dtype=torch.uint8,
        device=q8.device,
    )
    part_o = part_ml = out  # unused unless the KV range is split
    if splits > 1:
        part_o = torch.empty(
            (splits, tokens * heads, d), dtype=torch.float32, device=q8.device
        )
        part_ml = torch.empty(
            (splits, tokens * heads, 2), dtype=torch.float32, device=q8.device
        )
    mod.fapf_run(
        q8,
        data["k_cache"],
        data["v_cache"],
        pt,
        data["cache_seqlens"],
        data["k_scale"],
        data["v_scale"],
        out,
        part_o,
        part_ml,
        img,
        length,
        page,
        cfg["window"],
        cfg["sm_scale"] * cfg["qk_scale_factor"] * _FAPF_LOG2E,
        splits,
        max_st,
        nwg,
        k2,
        gate,
        RMS_EPS,
    )
    return out


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    hilo = torch.cat(
        (hi, (router - hi.float()).to(torch.bfloat16)), dim=0
    ).contiguous()  # the FP32 router as hi + lo
    inv_freq = 1.0 / (
        ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64)
    )
    freqs = torch.einsum(
        "i,j -> ij",
        torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device),
        inv_freq,
    )
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(
        MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS
    )
    post_attn = _norm(
        MuseSpark1xRMSNorm,
        None,
        HIDDEN,
        POST_NORM_EPS,
        is_post_norm=True,
        post_norm_gain_center_type="one",
        residual_id=1,
    )
    post_ffn = _norm(
        MuseSpark1xRMSNormWithInputScale,
        weights["post_ffn_norm"],
        HIDDEN,
        POST_NORM_EPS,
        is_post_norm=True,
        post_norm_gain_center_type="one",
        residual_id=2,
    )
    post_expert = _norm(
        MuseSpark1xRMSNormWithInputScale,
        weights["post_expert_norm"],
        D_EXPERT,
        POST_NORM_EPS,
        is_post_norm=True,
        post_norm_gain_center_type="one",
        residual_id=2,
    )
    pre_expert = _norm(
        MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS
    )
    attn_boundary = FusedPostNormResidualPreNorm(
        post_attn, _residual(weights["attn_residual_gate"]), pre_ffn
    )
    ffn_boundary = FusedPostNormResidualPreNorm(
        post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn
    )
    state = {
        "dense": {
            name: weights[name].contiguous()
            for name in ("qkv_gate", "o", "pooler", "unpooler")
        },
        "router": router.contiguous(),
        "router_hilo": hilo,
        "router_bias": weights["router_bias"].float().contiguous(),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "o_norm_gate": FusedRMSNormGate(
            MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64
        ),
        "attn_boundary": attn_boundary,
        "ffn_boundary": ffn_boundary,
        "bnd": _bnd_module(),
        **dict(
            zip(
                ("bnd_attn", "bnd_ffn"),
                _boundary_args(attn_boundary, ffn_boundary),
                strict=True,
            )
        ),
        "pre_expert_w": pre_expert._get_effective_weight().detach(),
        "post_expert_w": post_expert._get_effective_weight()
        .detach()
        .to(torch.bfloat16)
        .contiguous(),
        "w13p": pack_pairs(weights["w13"], weights["w13_sf"], swiglu=True),
        "w2p": pack_pairs(weights["w2"], weights["w2_sf"], swiglu=False),
        # The decode leaves a 2^-8 factor (see w4moe): folded into the FP32 per-expert scale.
        "g13": (weights["w13_gs"].float() * 256.0).contiguous(),
        "g2": (weights["w2_gs"].float() * 256.0).contiguous(),
        "w4_ctl": torch.zeros(
            2 + 2048, dtype=torch.int32, device=device
        ),  # w4moe's counters (it checks the size)
        "route_counts": torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device),
        "route_rows": torch.zeros(
            1, dtype=torch.int32, device=device
        ),  # routed-token counter, zeroed by norm_sum
        "unpool_cu": torch.zeros(
            2, dtype=torch.int32, device=device
        ),  # [0, routed tokens], set by norm_sum
        # Pooler and router (hi, lo) as one FP32-output GEMM for T <= ROUTER_MERGE_MAX_TOKENS.
        "pooler_router": torch.cat((weights["pooler"], hilo), dim=0).contiguous(),
        "w4": _w4_module(),
        "fapf": _fapf_module(),
        # q/k/v rows and output-gate rows of qkv_gate as two weights (a lossless split), for the gate-beside-attention
        # path at small sliding shapes.
        "qkv_only": weights["qkv_gate"][:QKV_ROWS].contiguous(),
        "gate_only": weights["qkv_gate"][QKV_ROWS:].contiguous(),
        "n_sm": torch.cuda.get_device_properties(device).multi_processor_count,
        "quack_run": _quack_setup(device),
        "side_stream": torch.cuda.Stream(device),
    }
    state["pooler_cu"] = torch.zeros(2, dtype=torch.int32, device=device)
    state["route_rows"] = state["pooler_cu"][1:]
    torch.cuda.synchronize()
    return state


def _expert_gemms(xp, slot_of_route, ss, topk_weights, layout, row_map, compact, state):
    """Routed experts on this GPU from the permuted, normed rows xp: GEMM1 (SwiGLU) and GEMM2 (+ the post-norm sums of
    squares ss, 32.32 fixed point) in one persistent launch, then the post-expert norm and the routing-weighted sum
    per token. layout None: expert e's routes are rows [e R, e R + count) with R = rows / 32. compact: the output
    holds only routed tokens, at their row_map rows (state["unpool_cu"][1] of them)."""
    tokens = topk_weights.shape[0]
    act = torch.empty_like(xp)
    y = torch.empty_like(xp)
    state["w4"].w4moe_run(
        xp,
        act,
        y,
        state["w13p"],
        state["w2p"],
        state["g13"],
        state["g2"],
        layout,
        state["route_counts"],
        state["w4_ctl"],
        state["n_sm"],
        state["post_expert_w"],
        ss,
    )
    out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=xp.device)
    _norm_sum_kernel[(tokens,)](
        y,
        slot_of_route,
        topk_weights,
        state["post_expert_w"],
        ss,
        out,
        POST_NORM_EPS,
        state["route_counts"],
        row_map,
        state["route_rows"],
        state["unpool_cu"],
        D=D_EXPERT,
        TOPK=TOP_K,
        E=LOCAL_EXPERTS,
        COMPACT=compact,
        num_warps=8,
    )
    return out


def _attention(data, cfg, state):
    """qkv GEMM, pre-attention, attention, norm-gate and o-proj: [T, 8192] BF16 attention output."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert (hq + 2 * hkv) * d == QKV_ROWS and cfg["rope_theta"] in (0, ROPE_THETA), (
        "config differs from the model's"
    )
    attn_ctas = batch * hkv * -(-length // _FAPF_TOK)
    split_gate = cfg["window"] != 0 and attn_ctas <= GATE_MAX_ATTN_CTAS
    qkv = _gemm(
        data["attn_input"],
        state["qkv_only"] if split_gate else state["dense"]["qkv_gate"],
    )
    if split_gate:
        # Sliding layers at small T: attention on attn_ctas SMs (no key split, one CTA per SM) beside the output-gate
        # GEMM, which the cuBLAS SM carveout confines to the other SMs. The gate GEMM is the critical path here: it
        # starts when the qkv GEMM ends, and pre-attention runs on attention's SMs meanwhile.
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        side_stream.wait_stream(main_stream)
        with torch.cuda.stream(side_stream):
            torch._C._set_sm_carveout_experimental(
                attn_ctas
            )  # the gate GEMM gets n_sm - attn_ctas SMs
            try:
                gate = _gemm(data["attn_input"], state["gate_only"])
            finally:
                torch._C._set_sm_carveout_experimental(None)
    q8 = torch.empty((tokens, hq * d), dtype=FP8, device=qkv.device)
    has_rope = cfg["rope_theta"] != 0
    _pre_attention_tok_kernel[(tokens,)](
        qkv,
        q8,
        data["positions"],
        state["cos_sin"] if has_rope else qkv,
        data["k_cache"].view(-1, hkv * d),
        data["v_cache"].view(-1, hkv * d),
        data["cache_loc"],
        data["k_scale"],
        data["v_scale"],
        RMS_EPS,
        qkv.stride(0),
        NUM_Q_HEADS=hq,
        NUM_KV_HEADS=hkv,
        D=d,
        HAS_ROPE=has_rope,
        HAS_SCALE=cfg["kv_scale"] != 1.0,
        FP8_MAX=FP8_MAX,
        num_warps=4,
    )
    q8 = q8.view(tokens, hq, d)
    if split_gate:
        out = _fapf_attend(
            q8, data, cfg, state["fapf"], state["n_sm"], split_keys=False
        )
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            gate.record_stream(main_stream)
        out = state["o_norm_gate"](out.reshape(tokens, hq * d), gate)
    else:
        # The gate is ready with q, k, v: the per-head norm and the gate are applied in attention's output store.
        out = _fapf_attend(
            q8, data, cfg, state["fapf"], state["n_sm"], gate=qkv[:, QKV_ROWS:]
        ).reshape(tokens, hq * d)
    return _dense(out, "o", state)


@triton.jit
def _route_gather_kernel(
    logits_ptr,
    logits_stride,
    bias_ptr,
    ls_ptr,
    ids_ptr,
    weights_ptr,
    pos_ptr,
    counts_ptr,
    row_map_ptr,
    rows_ptr,
    idx_ptr,
    multiplier,
    eps,
    NE: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
):
    """MuseSpark routing (as FusedMuseSparkRouting) of one token, plus, for each route to a local expert, its index
    among that expert's routes (an atomic count per expert; the order of routes inside an expert changes no value).
    The picked scores are recomputed from their logits (same expression); one vector atomic covers the local routes."""
    t = tl.program_id(0)
    cols = tl.arange(0, NE)
    row = logits_ptr + t.to(tl.int64) * logits_stride
    biased = _scores(row, cols, multiplier, NE) + tl.load(bias_ptr + cols)
    ls = tl.load(ls_ptr)
    ids = _top_ids(biased, cols, TOPK)
    picked = _scores(row, ids, multiplier, NE)
    total = tl.sum(picked, axis=0)
    e = (ids - ls + NE) % NE
    local = e < E
    pos = tl.atomic_add(
        counts_ptr + tl.where(local, e, 0), tl.full((TOPK,), 1, tl.int32), mask=local
    )
    routed = tl.sum(local.to(tl.int32), axis=0) > 0
    row = tl.atomic_add(rows_ptr, 1, mask=routed)
    tl.store(row_map_ptr + t, tl.where(routed, row, -1))
    tl.store(idx_ptr + row, t, mask=routed)
    ks = tl.arange(0, TOPK)
    tl.store(ids_ptr + t * TOPK + ks, ids)
    tl.store(weights_ptr + t * TOPK + ks, picked * (1.0 / (total + eps)))
    tl.store(pos_ptr + t * TOPK + ks, tl.where(local, e * 65536 + pos, -1))


@triton.jit
def _norm_permute_gather_kernel(
    x_ptr,
    x_stride,
    w_ptr,
    pos_ptr,
    counts_ptr,
    slot_of_route_ptr,
    layout_ptr,
    out_ptr,
    ss_ptr,
    row_map_ptr,
    n_routes,
    eps,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
):
    """Route slots from the per-expert counts (expert-major, expert e from n_routes - total + prefix[e]),
    then the pre-expert RMSNorm (as F.rms_norm on the BF16 pooler output) written to each local slot.
    x may be the FP32 pooler accumulator: it is rounded to BF16 first, as SGLang's GEMM output is.
    Also zeroes each local route's post-expert-norm sum of squares (the down GEMM adds into it)."""
    t = tl.program_id(0)
    experts = tl.arange(0, E)
    counts = tl.load(counts_ptr + experts)
    offsets = n_routes - tl.sum(counts, axis=0) + tl.cumsum(counts, axis=0) - counts
    if t == 0:
        tl.store(layout_ptr + experts, offsets.to(tl.int64))
        tl.store(layout_ptr + E, n_routes.to(tl.int64))
    cols = tl.arange(0, D)
    row = tl.load(row_map_ptr + t)
    x = (
        tl.load(
            x_ptr + tl.maximum(row, 0).to(tl.int64) * x_stride + cols,
            mask=row >= 0,
            other=0,
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = ((x * rstd) * tl.load(w_ptr + cols).to(tl.float32)).to(tl.bfloat16)
    ks = tl.arange(0, TOPK)
    codes = tl.load(pos_ptr + t * TOPK + ks)
    local = codes >= 0
    es = tl.where(local, codes // 65536, 0)
    starts = tl.gather(offsets, es, axis=0)
    slots = tl.where(local, starts + codes % 65536, -1)
    tl.store(slot_of_route_ptr + t * TOPK + ks, slots)
    for j in tl.static_range(TOPK):
        slot = tl.sum(tl.where(ks == j, slots, 0), axis=0)
        if slot >= 0:
            tl.store(out_ptr + slot.to(tl.int64) * D + cols, y)
            tl.store(ss_ptr + slot, tl.zeros((), dtype=tl.int64))


def _experts(ffn_input, router_input, local_start, compact, state):
    """Router, routing and the routed experts: (top-k expert ids [T, 8], [T, 4096] BF16 expert output, row_map [T]:
    each routed token's compact row, else -1). router_input is the boundary's FP32 router input
    (T <= ROUTER_FP32_MAX_TOKENS), else None. compact: the expert output holds only the routed tokens' rows."""
    tokens, dev = ffn_input.shape[0], ffn_input.device
    row_map = torch.empty(tokens, dtype=torch.int32, device=dev)
    topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
    if router_input is None and 12288 <= tokens <= 16384:
        # Routing determines exactly which pooler rows feed a local expert.
        # idx is rebuilt from the current input on every graph replay.
        route_pos = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
        idx = torch.empty(tokens, dtype=torch.int32, device=dev)
        logits = torch.mm(ffn_input, state["router_hilo"].t(), out_dtype=torch.float32)
        _route_gather_kernel[(tokens,)](
            logits,
            logits.stride(0),
            state["router_bias"],
            local_start,
            topk_ids,
            topk_weights,
            route_pos,
            state["route_counts"],
            row_map,
            state["route_rows"],
            idx,
            ROUTER_SCALE,
            ROUTE_EPS,
            NE=N_EXPERTS,
            TOPK=TOP_K,
            E=LOCAL_EXPERTS,
            num_warps=2,
        )
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        state["quack_run"](
            ffn_input,
            state["dense"]["pooler"],
            expert_input,
            POOL_GATHER_CFG,
            state["pooler_cu"],
            idx,
        )
        n_routes = tokens * TOP_K
        slot_of_route = torch.empty(n_routes, dtype=torch.int32, device=dev)
        layout = torch.empty(LOCAL_EXPERTS + 1, dtype=torch.int64, device=dev)
        xp = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
        ss = torch.empty(n_routes, dtype=torch.int64, device=dev)
        _norm_permute_gather_kernel[(tokens,)](
            expert_input,
            expert_input.stride(0),
            state["pre_expert_w"],
            route_pos,
            state["route_counts"],
            slot_of_route,
            layout,
            xp,
            ss,
            row_map,
            n_routes,
            RMS_EPS,
            D=D_EXPERT,
            TOPK=TOP_K,
            E=LOCAL_EXPERTS,
            num_warps=8,
        )
    elif router_input is None and tokens <= ROUTER_MERGE_MAX_TOKENS:
        # One GEMM for the pooler and the router's hi/lo halves (FP32 out): no second GEMM competing for SMs. Then
        # routing, the pre-expert norm and the slot writes in one kernel: expert e's routes in rows [e T, (e + 1) T).
        both = torch.mm(ffn_input, state["pooler_router"].t(), out_dtype=torch.float32)
        xp = torch.empty(
            (LOCAL_EXPERTS * tokens, D_EXPERT), dtype=torch.bfloat16, device=dev
        )
        ss = torch.empty(LOCAL_EXPERTS * tokens, dtype=torch.int64, device=dev)
        slot_of_route = torch.empty(tokens * TOP_K, dtype=torch.int32, device=dev)
        _route_permute_kernel[(tokens,)](
            both[:, D_EXPERT:],
            both.stride(0),
            state["router_bias"],
            local_start,
            topk_ids,
            topk_weights,
            state["route_counts"],
            both,
            both.stride(0),
            state["pre_expert_w"],
            slot_of_route,
            xp,
            ss,
            row_map,
            state["route_rows"],
            tokens,
            ROUTER_SCALE,
            ROUTE_EPS,
            RMS_EPS,
            NE=N_EXPERTS,
            TOPK=TOP_K,
            E=LOCAL_EXPERTS,
            D=D_EXPERT,
            num_warps=2,
        )
        layout = None
    else:
        # The pooler GEMM on the main stream, the router GEMM and routing beside it; then the norm and slot writes.
        route_pos = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        side_stream.wait_stream(main_stream)
        expert_input = _dense(ffn_input, "pooler", state)
        with torch.cuda.stream(side_stream):
            if router_input is None:
                # hi and lo logits side by side in one FP32-accumulated GEMM; summed in the routing kernel.
                logits = torch.mm(
                    ffn_input, state["router_hilo"].t(), out_dtype=torch.float32
                )
            else:
                logits = torch.cat(
                    (
                        F.linear(router_input, state["router"]),
                        torch.zeros(
                            (tokens, N_EXPERTS), dtype=torch.float32, device=dev
                        ),
                    ),
                    1,
                )
            _route_atomic_kernel[(tokens,)](
                logits,
                logits.stride(0),
                state["router_bias"],
                local_start,
                topk_ids,
                topk_weights,
                route_pos,
                state["route_counts"],
                row_map,
                state["route_rows"],
                ROUTER_SCALE,
                ROUTE_EPS,
                NE=N_EXPERTS,
                TOPK=TOP_K,
                E=LOCAL_EXPERTS,
                num_warps=2,
            )
        main_stream.wait_stream(side_stream)
        n_routes = tokens * TOP_K
        slot_of_route = torch.empty(n_routes, dtype=torch.int32, device=dev)
        layout = torch.empty(LOCAL_EXPERTS + 1, dtype=torch.int64, device=dev)
        xp = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
        ss = torch.empty(n_routes, dtype=torch.int64, device=dev)
        _norm_permute_slots_kernel[(tokens,)](
            expert_input,
            expert_input.stride(0),
            state["pre_expert_w"],
            route_pos,
            state["route_counts"],
            slot_of_route,
            layout,
            xp,
            ss,
            n_routes,
            RMS_EPS,
            D=D_EXPERT,
            TOPK=TOP_K,
            E=LOCAL_EXPERTS,
            num_warps=8,
        )
    return (
        topk_ids,
        _expert_gemms(
            xp, slot_of_route, ss, topk_weights, layout, row_map, compact, state
        ),
        row_map,
    )


def kernel_fn(data, state):
    tokens = data["config"]["tokens"]
    attn_output = _attention(data, data["config"], state)
    own_boundaries = tokens >= BND_MIN_TOKENS
    if own_boundaries:
        # The mid-layer stream is not stored: the FFN boundary recomputes it from (stream, attn_output).
        ffn_input = torch.empty_like(attn_output)
        state["bnd"].attn_boundary(
            data["stream"], attn_output, ffn_input, *state["bnd_attn"]
        )
        router_input = None
    else:
        ffn_input, stream, router_input = state["attn_boundary"](
            data["stream"],
            attn_output,
            branch_dtype=torch.bfloat16,
            router_dtype=torch.float32 if tokens <= ROUTER_FP32_MAX_TOKENS else None,
        )
    compact = tokens >= COMPACT_MIN_TOKENS
    topk_ids, expert_output, row_map = _experts(
        ffn_input, router_input, data["local_start"], compact, state
    )
    if compact:
        # Only the routed tokens' unpooler rows (compact; the count stays on the device); the boundary reads f through
        # row_map and takes f = 0 for the rest, which is exactly their unpooler output.
        ffn_output = torch.empty(
            (tokens, HIDDEN), dtype=torch.bfloat16, device=expert_output.device
        )
        state["quack_run"](
            expert_output,
            state["dense"]["unpooler"],
            ffn_output,
            QUACK_CFGS[UNPOOL_VARLEN_CFG],
            state["unpool_cu"],
        )
    elif tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, state["dense"]["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))
    else:
        ffn_output = _dense(expert_output, "unpooler", state)
    if own_boundaries:
        next_attn_input, stream = (
            torch.empty_like(ffn_output),
            torch.empty_like(data["stream"]),
        )
        state["bnd"].ffn_boundary(
            data["stream"],
            attn_output,
            ffn_output,
            stream,
            next_attn_input,
            *state["bnd_ffn"],
            row_map if compact else None,
        )
    else:
        next_attn_input, stream, _ = state["ffn_boundary"](
            stream, ffn_output, branch_dtype=torch.bfloat16
        )
    return next_attn_input, stream, topk_ids
