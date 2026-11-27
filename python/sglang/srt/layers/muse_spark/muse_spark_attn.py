"""Muse Spark attention for target-verify steps (8-token DFLASH blocks) on the FA3 backend.

With ``SGLANG_ENABLE_MUSE_SPARK_VERIFY_ATTENTION``, replaces per layer and only on verify
forwards with a page-size-1 FP8 E4M3 KV cache:

- FusedQKNorm + set_kv_buffer + q.to(fp8) by FusedQKNorm's own KV-store variant (the stock
  Triton kernel, also used by the TRT-LLM backend): it stores the normed / roped K and the raw V
  in the cache and emits the E4M3 query. Cache and query bytes equal the stock path's.
- FA3 + FusedRMSNormGate by JIT-built verify kernels on Hopper
  (``kernels/jit/csrc/muse_spark/verify_attn.cu``), from
  ``SGLANG_MUSE_SPARK_VERIFY_ATTENTION_MIN_BATCH`` requests: a split-K one-head kernel with a
  Triton combine that applies the output RMSNorm and sigmoid gate, and for full-attention layers
  from ``FV6_MIN_BATCH`` requests one kernel that also merges the splits and applies the norm and
  gate.

Numerics follow FA3's FP8 path: E4M3 Q and K with FP32 scores, the softmax scale constant FA3
derives from the same argument, an FP32 softmax whose normalizer sums the unrounded FP32
probabilities, FP32 output accumulators and a BF16 attention output before the norm and gate.
The P operand of the P V product is FP16 where FA3 rounds it to E4M3, with V widened exactly.

Before their first use on a device the kernels run a self-check: every kernel family the device
has, on a synthetic verify step, against a float64 reference. A failure keeps FA3 for the process.

Every other forward (prefill / extend, decode, other backends, KV scales, page sizes, layouts),
other GPUs and any failed build or self-check keep the stock path.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import math
import threading
from pathlib import Path
from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.spec import KernelBackend
from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.muse_spark.muse_spark_jit import load_inline_once
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_memory
from sglang.srt.speculative.ragged_verify import resolve_ragged_verify_layout
from sglang.srt.utils.common import is_cuda

logger = logging.getLogger(__name__)

# Shapes the kernels are built for: 8-token verify blocks (one 64-row MMA tile = 8 tokens x 8 query
# heads per KV head), head dim 64, KV heads in pairs.
VERIFY_TOKENS = 8
HEAD_DIM = 64
GQA_GROUP = 8
# Largest verify batch (requests) the launch plans were measured for on H200; larger batches keep
# FA3, which also bounds the split-K workspace (requests x KV heads x splits x 16 KiB).
MAX_VERIFY_BATCH = 32
# Hopper only (sm_90a, wgmma). Tests on other GPUs add their capability here to run the mma.sync
# build of the same kernels.
SUPPORTED_CAPABILITIES = {(9, 0)}

_CSRC = Path(__file__).resolve().parents[3] / "kernels/jit/csrc/muse_spark"
_CPP = """
void muse_verify_attn(torch::Tensor q8, torch::Tensor seqlens, torch::Tensor pt, torch::Tensor kc,
                      torch::Tensor vc, torch::Tensor ws, torch::Tensor ml,
                      double softmax_scale, int64_t B, int64_t hq, int64_t hkv, int64_t window, int64_t chunk,
                      int64_t nsplit_grid, int64_t seq_sub);
int64_t muse_verify_attn_smem(int64_t chunk);
void muse_verify_fv6(torch::Tensor q8, torch::Tensor qkv, torch::Tensor seqlens, torch::Tensor pt, torch::Tensor kc,
                     torch::Tensor vc, torch::Tensor out, torch::Tensor ws, torch::Tensor ml,
                     torch::Tensor cnt, double softmax_scale, double eps, int64_t B, int64_t hq, int64_t hkv,
                     int64_t nsplit, int64_t seq_sub, int64_t variant);
int64_t muse_verify_fv6_smem(int64_t variant);
"""


class AttnConfig:
    """Init-static switches, read once from the environment."""

    def __init__(self):
        self.enabled = envs.SGLANG_ENABLE_MUSE_SPARK_VERIFY_ATTENTION.get()
        self.max_tokens = MAX_VERIFY_BATCH * VERIFY_TOKENS
        self.min_batch = max(1, int(envs.SGLANG_MUSE_SPARK_VERIFY_ATTENTION_MIN_BATCH.get()))


_CONFIG: Optional[AttnConfig] = None


def config() -> AttnConfig:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = AttnConfig()
    return _CONFIG


# ===== JIT build =====


def _compile(capability: tuple[int, int]):
    major, minor = capability
    cc = f"{major}{minor}" + ("a" if capability == (9, 0) else "")
    src = (_CSRC / "verify_attn.cu").read_text(encoding="utf-8")
    # An explicit arch keeps torch from adding TORCH_CUDA_ARCH_LIST targets.
    flags = ["-O3", f"-gencode=arch=compute_{cc},code=sm_{cc}"]
    digest = hashlib.sha1((src + _CPP + " ".join(flags)).encode()).hexdigest()[:12]
    return load_inline_once(
        name=f"muse_verify_attn_{digest}",
        cpp_sources=[_CPP],
        cuda_sources=[src],
        functions=["muse_verify_attn", "muse_verify_attn_smem", "muse_verify_fv6", "muse_verify_fv6_smem"],
        extra_cuda_cflags=flags,
        verbose=False,
    )


_BUILD_LOCK = threading.Lock()
_BUILD: Optional[concurrent.futures.Future] = None
_LOGGED: set[str] = set()


def _log_once(level: int, message: str, *args) -> None:
    """Log a message once per distinct text (format string with its arguments)."""
    text = message % args if args else message
    if text not in _LOGGED:
        _LOGGED.add(text)
        logger.log(level, message, *args)


_DEVICE_SUPPORTED: Optional[bool] = None


def _device_supported() -> bool:
    """A CUDA device of a supported capability (ROCm devices also report (9, 0)); checked once."""
    global _DEVICE_SUPPORTED
    if _DEVICE_SUPPORTED is None:
        _DEVICE_SUPPORTED = is_cuda() and torch.cuda.get_device_capability() in SUPPORTED_CAPABILITIES
    return _DEVICE_SUPPORTED


def start_build() -> None:
    """Compile the kernels in the background (overlaps checkpoint loading)."""
    global _BUILD
    if not (config().enabled and _device_supported()):
        return
    capability = torch.cuda.get_device_capability()
    with _BUILD_LOCK:
        if _BUILD is None:
            pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="muse-attn-jit"
            )
            _BUILD = pool.submit(_compile, capability)
            pool.shutdown(wait=False)


def _ext():
    """The built extension, or None (not built here, or the build failed: FA3 is used)."""
    if _BUILD is None:
        return None
    try:
        ext = _BUILD.result()
    except Exception as error:  # noqa: BLE001 - any build failure keeps FA3
        _log_once(logging.ERROR, "Muse verify attention build failed, using FA3: %s", repr(error))
        return None
    return ext


# ===== Combine: merge the split partials, output RMSNorm x sigmoid(gate) =====


@triton.jit
def _combine_kernel(
    qkv_ptr,  # [T, (2 * HQ + 2 * HKV) * 64] projection: q, k, v, output gate
    seqlens_ptr,  # [B] FA3 cache_seqlens (cached tokens + the block)
    out_ptr,  # [T, HQ * 64] BF16
    ws_ptr,  # [B * HKV, NSPLIT, 64 rows, 64] partial outputs
    ml_ptr,  # [B * HKV, NSPLIT, 2, 64 rows] running max (log2 units), running sum
    eps,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    WINDOW: tl.constexpr,
    CHUNK: tl.constexpr,
    NSPLIT: tl.constexpr,
    NSP2: tl.constexpr,
    MC: tl.constexpr,
    SCH: tl.constexpr,
    SEQ_SUB: tl.constexpr,
    PDL: tl.constexpr,
):
    D: tl.constexpr = 64
    G: tl.constexpr = 8
    M: tl.constexpr = 8 * G  # rows: block token * 8 + query head of the kv head
    QS: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    grp = tl.program_id(0)
    mb = tl.program_id(1)
    b = grp // HKV
    hg = grp % HKV
    rm = mb * MC + tl.arange(0, MC)
    jm = rm // G
    rr = rm % G
    tok = b * 8 + jm
    d = tl.arange(0, D)
    gp = qkv_ptr + tok[:, None] * QS + (HQ + 2 * HKV) * D + (hg * G + rr)[:, None] * D + d[None, :]
    gt = tl.load(gp).to(tl.float32)
    seq = tl.maximum(tl.load(seqlens_ptr + b) - SEQ_SUB, 0)
    if WINDOW > 0:
        kstart = tl.maximum(seq - (WINDOW - 1), 0)
    else:
        kstart = seq * 0
    # Never past the grid's splits (ws holds NSPLIT per group), even if a length exceeded the plan.
    nsplit = tl.minimum(tl.maximum(tl.cdiv(seq - kstart, CHUNK), 1), NSPLIT)
    if PDL:
        tl.extra.cuda.gdc_wait()
    si = tl.arange(0, NSP2)
    smask = si < nsplit
    mbase = ml_ptr + (grp * NSPLIT + si)[:, None] * (2 * M) + rm[None, :]
    ms = tl.load(mbase, mask=smask[:, None], other=-1e30)
    ls = tl.load(mbase + M, mask=smask[:, None], other=0.0)
    mx = tl.max(ms, 0)
    w = tl.exp2(ms - mx[None, :])
    lt = tl.sum(ls * w, 0)
    o = tl.zeros([MC, D], tl.float32)
    for s0 in range(0, nsplit, SCH):
        sj = s0 + tl.arange(0, SCH)
        sm_ = sj < nsplit
        mj = tl.load(
            ml_ptr + (grp * NSPLIT + sj)[:, None] * (2 * M) + rm[None, :],
            mask=sm_[:, None],
            other=-1e30,
        )
        wj = tl.exp2(mj - mx[None, :])
        a = tl.load(
            ws_ptr + ((grp * NSPLIT + sj)[:, None, None] * M + rm[None, :, None]) * D + d[None, None, :],
            mask=sm_[:, None, None],
            other=0.0,
        )
        o += tl.sum(a * wj[:, :, None], 0)
    # The stock path rounds the attention output to BF16 before the norm-gate kernel.
    o = (o / lt[:, None]).to(tl.bfloat16).to(tl.float32)
    r2 = 1.0 / tl.sqrt(tl.sum(o * o, 1) / D + eps)
    y = o * r2[:, None] * tl.sigmoid(gt)
    tl.store(out_ptr + tok[:, None] * (HQ * D) + (hg * G + rr)[:, None] * D + d[None, :], y.to(tl.bfloat16))


# ===== Launch plan =====


def _next_pow2(x: int) -> int:
    return 1 << max(0, (int(x) - 1).bit_length())


class VerifyPlan(msgspec.Struct, frozen=True, kw_only=True):
    """One launch shape: ``splits`` key splits per (request, KV head) of the split-K kernel with
    ``chunk`` keys each, or of fv6 (``fv6_variant``, equal key shares, in-kernel combine)."""

    splits: int
    chunk: int = 0
    fv6_variant: Optional[int] = None

    @property
    def units(self) -> int:
        """Partials per (request, KV head): fv6 keeps one per split and stage parity."""
        return self.splits * (2 if self.fv6_variant is not None else 1)


# (max requests, keys per split) of the split-K kernel, from H200 sweeps (131072-wide page table;
# 30K-token sliding, 10K / 40K / 80K-token full contexts): few requests need short splits for
# parallelism, more requests longer ones.
_SLIDING_PLANS = ((2, 64), (10, 128), (14, 256), (1 << 30, 512))
_FULL_PLANS = ((8, 512), (23, 1024), (1 << 30, 2048))

# Full layers from this many requests run fv6 (two producer warpgroups gather K / V, four consumer
# warpgroups, one wave of equal-share splits, in-kernel combine). Measured on H200 with 80K-token
# contexts: 1.18x / 1.26x / 1.30x faster than split-K kernels + combine at 8 / 16 / 32 requests.
FV6_MIN_BATCH = 8
# fv6 variants by position in verify_attn.cu's FV6_VARIANTS, tried in order until one fits the
# device's shared memory: an 8-slot K / V ring (sm_90), a 2-slot ring (smaller GPUs, tests).
FV6_RING8, FV6_RING2 = 0, 1
_FV6_VARIANTS = (FV6_RING8, FV6_RING2)
# fv6's split counters, one per (request, KV-head pair) of a launch.
_FV6_MAX_GROUPS = 1024

_PLANS: dict[tuple, VerifyPlan] = {}
_OPTIN: dict[int, int] = {}
_SMS: dict[int, int] = {}
_FV6_COUNTERS: dict[str, torch.Tensor] = {}


def _smem_optin(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _OPTIN:
        _OPTIN[index] = torch.cuda.get_device_properties(index).shared_memory_per_block_optin
    return _OPTIN[index]


def _sm_count(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SMS:
        _SMS[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _SMS[index]


def _fv6_counters(device: torch.device) -> Optional[torch.Tensor]:
    """fv6's per-(request, kv-head pair) split counters: zero, reset by the kernel. Created on first (eager) use."""
    key = str(device)
    counters = _FV6_COUNTERS.get(key)
    if counters is None and not torch.cuda.is_current_stream_capturing():
        counters = torch.zeros(_FV6_MAX_GROUPS, dtype=torch.int32, device=device)
        _FV6_COUNTERS[key] = counters
    return counters


def _fv6_plan(*, batch: int, num_kv_heads: int, device: torch.device, ext) -> Optional[VerifyPlan]:
    if batch < FV6_MIN_BATCH or batch * (num_kv_heads // 2) > _FV6_MAX_GROUPS or _fv6_counters(device) is None:
        return None
    variant = next((v for v in _FV6_VARIANTS if ext.muse_verify_fv6_smem(v) <= _smem_optin(device)), None)
    if variant is None:
        return None
    # One wave: the SMs shared equally by the (request, KV-head pair) groups.
    splits = max(1, _sm_count(device) // (batch * (num_kv_heads // 2)))
    return VerifyPlan(splits=splits, fv6_variant=variant)


def plan_for(*, batch: int, window: int, width: int, device: torch.device, ext, num_kv_heads: int = 2) -> VerifyPlan:
    """Shape-only plan (batch, layer kind, page-table width): fixed for a captured graph.

    The grid covers the most keys a request can have (the window, or the table width rounded up
    to a power of two, so eager steps reuse a few plans); splits past a request's length exit.
    """
    keys = window - 1 if window else _next_pow2(max(width, 4096))
    key = (batch, window, keys, num_kv_heads, str(device))
    plan = _PLANS.get(key)
    if plan is not None:
        return plan
    if not window:
        plan = _fv6_plan(batch=batch, num_kv_heads=num_kv_heads, device=device, ext=ext)
    if plan is None:
        plan = _split_k_plan(batch=batch, window=window, keys=keys, device=device, ext=ext)
    _PLANS[key] = plan
    return plan


def _split_k_plan(*, batch: int, window: int, keys: int, device: torch.device, ext) -> VerifyPlan:
    chunk = next(p[1] for p in (_SLIDING_PLANS if window else _FULL_PLANS) if batch <= p[0])
    while ext.muse_verify_attn_smem(chunk) > _smem_optin(device) and chunk > 64:
        chunk //= 2
    return VerifyPlan(splits=max(1, triton.cdiv(keys, chunk)), chunk=chunk)


def _partials(count: int, device: torch.device, *, cleared: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Buffers for ``count`` (request, KV head, split) partials of a launch, float32 and flat: outputs
    [count, 64 rows, 64] and running max (log2 units) | sum [count, 2, 64 rows]. ``cleared``: a split
    its kernel leaves unwritten (past a request's keys) then reads as empty."""
    ws = torch.empty((count * 64 * HEAD_DIM,), dtype=torch.float32, device=device)
    ml = torch.empty((count * 2 * 64,), dtype=torch.float32, device=device)
    if cleared:
        ws.zero_()
        ml.view(count, 2, 64)[:, 0] = -1e30
        ml.view(count, 2, 64)[:, 1] = 0.0
    return ws, ml


def verify_attention(
    *,
    ext,
    q8: torch.Tensor,
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    page_table: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    softmax_scale: float,
    window: int,
    num_kv_heads: int,
    eps: float,
    plan: Optional[VerifyPlan] = None,
    partials: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Gated attention of 8-token verify blocks whose K / V are already in the cache.

    q8: E4M3 [B * 8, Hq * 64]; qkv: the projection (for the gate); cache_seqlens: int32 [B]
    (cached tokens + 8); page_table: int32 [B, width] slots (page size 1); k_cache / v_cache:
    [slots, Hkv, 64] E4M3; window: keys a token sees (0 = all); partials: the launch's ``_partials``
    buffers, when the caller wants to read them. Returns BF16 [B * 8, Hq * 64]:
    rms_norm(attention) * sigmoid(gate) per head.
    """
    tokens = q8.shape[0]
    batch = tokens // VERIFY_TOKENS
    hq = num_kv_heads * GQA_GROUP
    if plan is None:
        plan = plan_for(batch=batch, window=window, width=page_table.shape[1], device=q8.device, ext=ext,
                        num_kv_heads=num_kv_heads)
    groups = batch * num_kv_heads
    ws, ml = partials if partials is not None else _partials(groups * plan.units, q8.device)
    if plan.fv6_variant is not None:
        # One launch: the kernel merges its splits and applies the norm / gate itself.
        out = torch.empty((tokens, hq * HEAD_DIM), dtype=torch.bfloat16, device=q8.device)
        ext.muse_verify_fv6(
            q8, qkv, cache_seqlens, page_table, k_cache, v_cache, out, ws, ml,
            _fv6_counters(q8.device), softmax_scale, eps, batch, hq, num_kv_heads, plan.splits,
            VERIFY_TOKENS, plan.fv6_variant,
        )  # fmt: skip
        return out
    ext.muse_verify_attn(
        q8, cache_seqlens, page_table, k_cache, v_cache, ws, ml,
        softmax_scale, batch, hq, num_kv_heads, window, plan.chunk, plan.splits,
        VERIFY_TOKENS,
    )  # fmt: skip
    out = torch.empty((tokens, hq * HEAD_DIM), dtype=torch.bfloat16, device=q8.device)
    mc = 1 if plan.splits > 4 else 8
    nsp2 = _next_pow2(plan.splits)
    pdl = q8.device.type == "cuda" and torch.cuda.get_device_capability(q8.device)[0] >= 9
    _combine_kernel[(groups, 64 // mc)](
        qkv, cache_seqlens, out, ws, ml, eps,
        HQ=hq, HKV=num_kv_heads, WINDOW=window, CHUNK=plan.chunk, NSPLIT=plan.splits, NSP2=nsp2,
        MC=mc, SCH=max(1, min(nsp2, 4096 // (mc * HEAD_DIM))), SEQ_SUB=VERIFY_TOKENS, PDL=pdl,
        num_warps=4, launch_pdl=pdl,
    )  # fmt: skip
    return out


# ===== Self-check: every kernel family against a float64 reference, once per device =====

# Cached tokens of the synthetic requests: a few keys, the 64-key stage boundary, several splits, the
# window edge and beyond it. FV6_MIN_BATCH requests, so fv6 runs where the device has it.
SELF_CHECK_LENS = (3, 64, 65, 700, 1100, 2047, 2048, 2600)
SELF_CHECK_WINDOW = 2048
# Limits on the relative errors against the reference: normalizer and pre-norm attention (worst query
# row), gated output (all rows). About ten times what the sm_89 build measures where Q K^T runs on FP8
# tensor cores, as it does on sm_90 (3.7e-3, 2.1e-3, 1.4e-3; with FP16 operands 4.1e-6, 4.1e-4, 8.5e-4).
SELF_CHECK_MAX_REL = (3e-2, 3e-2, 1e-2)

_SELF_CHECKS: dict[str, bool] = {}


def _self_check_case(device: torch.device, num_kv_heads: int) -> dict[str, torch.Tensor]:
    """A verify step on random E4M3 queries and caches with scattered slots (local generator)."""
    gen = torch.Generator(device=device).manual_seed(0)
    batch, hq = len(SELF_CHECK_LENS), num_kv_heads * GQA_GROUP
    slots = sum(SELF_CHECK_LENS) + batch * VERIFY_TOKENS
    order = torch.randperm(slots, generator=gen, device=device).to(torch.int32)
    page_table = torch.zeros((batch, max(SELF_CHECK_LENS) + VERIFY_TOKENS), dtype=torch.int32, device=device)
    start = 0
    for b, cached in enumerate(SELF_CHECK_LENS):
        page_table[b, : cached + VERIFY_TOKENS] = order[start : start + cached + VERIFY_TOKENS]
        start += cached + VERIFY_TOKENS

    def normal(*shape):
        return torch.randn(shape, generator=gen, device=device)

    # Query magnitudes from 1 down to 1/4: peaked attention on the short requests, flat on the long ones.
    spread = torch.linspace(1.0, 0.25, batch, device=device).repeat_interleave(VERIFY_TOKENS)[:, None]
    q8 = (normal(batch * VERIFY_TOKENS, hq * HEAD_DIM) * spread).to(torch.float8_e4m3fn)
    keys = normal(slots, num_kv_heads, HEAD_DIM)
    # Window edge: each block token of a request longer than the window gets a key that dominates one of
    # its rows at its first visible position (KV head 0) and at its last invisible one (KV head 1).
    dominant = 4.0 * q8.float().view(batch, VERIFY_TOKENS, num_kv_heads, GQA_GROUP, HEAD_DIM).sign()
    for b, cached in enumerate(SELF_CHECK_LENS):
        if cached >= SELF_CHECK_WINDOW:
            first_visible = cached - SELF_CHECK_WINDOW + 1 + torch.arange(VERIFY_TOKENS, device=device)
            keys[page_table[b, first_visible].long(), 0] = dominant[b, :, 0, 0]
            keys[page_table[b, first_visible - 1].long(), 1] = dominant[b, :, 1, 0]
    return {
        "q8": q8,
        "qkv": normal(batch * VERIFY_TOKENS, (2 * hq + 2 * num_kv_heads) * HEAD_DIM).bfloat16(),
        "cache_seqlens": torch.tensor(SELF_CHECK_LENS, dtype=torch.int32, device=device) + VERIFY_TOKENS,
        "page_table": page_table,
        "k_cache": keys.to(torch.float8_e4m3fn),
        "v_cache": normal(slots, num_kv_heads, HEAD_DIM).to(torch.float8_e4m3fn),
    }


def _reference(case: dict[str, torch.Tensor], *, softmax_scale: float, window: int, num_kv_heads: int, eps: float):
    """Float64 attention of the case from its FP8 values, per (token, query head): the pre-norm output
    [T, Hq, 64], the largest log2 score and the sum of 2^(score - largest) [T, Hq]; and the gated
    output [T, Hq * 64], rounded to BF16 where the stock path rounds (attention, result)."""
    device, hq = case["q8"].device, num_kv_heads * GQA_GROUP
    queries = case["q8"].float().double().view(-1, VERIFY_TOKENS, num_kv_heads, GQA_GROUP, HEAD_DIM)
    scale_log2 = softmax_scale * math.log2(math.e)
    outputs, largest, sums = [], [], []
    for b, cached in enumerate(SELF_CHECK_LENS):
        slots = case["page_table"][b, : cached + VERIFY_TOKENS].long()
        keys, values = case["k_cache"][slots].float().double(), case["v_cache"][slots].float().double()
        position = cached + torch.arange(VERIFY_TOKENS, device=device)[:, None]
        key = torch.arange(cached + VERIFY_TOKENS, device=device)[None, :]
        visible = (key <= position) & (key > position - window if window else key >= 0)
        scores = torch.einsum("tkgd,skd->tkgs", queries[b], keys) * scale_log2
        scores = scores.masked_fill(~visible[:, None, None, :], float("-inf"))
        top = scores.amax(-1)
        probabilities = torch.exp2(scores - top[..., None])
        total = probabilities.sum(-1)
        outputs.append(torch.einsum("tkgs,skd->tkgd", probabilities, values) / total[..., None])
        largest.append(top)
        sums.append(total)
    attention = torch.cat(outputs).view(-1, hq, HEAD_DIM)
    rounded = attention.to(torch.bfloat16).float()
    normed = rounded * torch.rsqrt(rounded.pow(2).mean(-1, keepdim=True) + eps)
    gate = case["qkv"][:, -hq * HEAD_DIM :].float().view(-1, hq, HEAD_DIM)
    gated = (normed * torch.sigmoid(gate)).to(torch.bfloat16).view(-1, hq * HEAD_DIM)
    return attention, torch.cat(largest).view(-1, hq), torch.cat(sums).view(-1, hq), gated


def _merge_partials(ws: torch.Tensor, ml: torch.Tensor, *, batch: int, num_kv_heads: int):
    """A launch's partials merged per (token, query head): the pre-norm attention [T, Hq, 64], the
    normalizer and the log2 maximum it is relative to [T, Hq]."""
    top_of_split, sum_of_split = ml.view(batch, num_kv_heads, -1, 2, 64).double().unbind(3)
    top = top_of_split.amax(2)
    weight = torch.exp2(top_of_split - top[:, :, None])
    normalizer = (weight * sum_of_split).sum(2)
    outputs = ws.view(batch, num_kv_heads, -1, 64, HEAD_DIM).double()
    attention = (outputs * weight[..., None]).sum(2) / normalizer[..., None]

    def per_token(x):  # the kernels' rows are block token * 8 + query head of the KV head
        x = x.unflatten(2, (VERIFY_TOKENS, GQA_GROUP)).transpose(1, 2)
        return x.reshape(batch * VERIFY_TOKENS, num_kv_heads * GQA_GROUP, *x.shape[4:])

    return per_token(attention), per_token(normalizer), per_token(top)


def _self_check(ext, *, device: torch.device, num_kv_heads: int, softmax_scale: float, eps: float):
    """Relative errors (normalizer, pre-norm attention, gated output) of each kernel family the device
    runs, by family name. The normalizer and the pre-norm attention come from the kernels' partials:
    the output RMSNorm would hide a wrong normalizer."""
    case = _self_check_case(device, num_kv_heads)
    batch, width = len(SELF_CHECK_LENS), case["page_table"].shape[1]
    sliding, full = SELF_CHECK_WINDOW, 0
    keys = {sliding: sliding - 1, full: _next_pow2(width)}
    launches = {
        name: (window, _split_k_plan(batch=batch, window=window, keys=keys[window], device=device, ext=ext))
        for name, window in (("sliding split-K", sliding), ("full split-K", full))
    }
    fv6 = _fv6_plan(batch=batch, num_kv_heads=num_kv_heads, device=device, ext=ext)
    if fv6 is not None:
        launches["fv6"] = (full, fv6)
    shared = {"softmax_scale": softmax_scale, "num_kv_heads": num_kv_heads, "eps": eps}
    references = {window: _reference(case, window=window, **shared) for window in (sliding, full)}
    errors = {}
    for name, (window, plan) in launches.items():
        partials = _partials(batch * num_kv_heads * plan.units, device, cleared=True)
        gated = verify_attention(ext=ext, plan=plan, partials=partials, window=window, **case, **shared)
        attention, normalizer, top = _merge_partials(*partials, batch=batch, num_kv_heads=num_kv_heads)
        want_attention, want_top, want_sum, want_gated = references[window]
        want_normalizer = want_sum * torch.exp2(want_top - top)
        errors[name] = (
            float(((normalizer - want_normalizer).abs() / want_normalizer).max()),
            float(((attention - want_attention).norm(dim=-1) / want_attention.norm(dim=-1)).max()),
            float((gated.double() - want_gated.double()).norm() / want_gated.double().norm()),
        )
    return errors


def _self_check_passed(ext, *, device: torch.device, num_kv_heads: int, softmax_scale: float, eps: float) -> bool:
    """Whether the kernels passed their self-check on this device; the first call outside a graph
    capture runs it (it syncs with the host), and a failure keeps FA3 for the process."""
    key = str(device)
    if key in _SELF_CHECKS:
        return _SELF_CHECKS[key]
    if torch.cuda.is_current_stream_capturing():
        # Graph runners warm up before they capture, so a capture normally finds the check done.
        _log_once(logging.WARNING, "Muse verify attention: no self-check before a graph capture, that graph keeps FA3")
        return False
    try:
        errors = _self_check(ext, device=device, num_kv_heads=num_kv_heads, softmax_scale=softmax_scale, eps=eps)
    except Exception as error:  # noqa: BLE001 - kernels that cannot run keep FA3
        logger.error("Muse verify attention self-check failed, using FA3: %s", repr(error))
        _SELF_CHECKS[key] = False
        return False
    passed = all(value <= limit for values in errors.values() for value, limit in zip(values, SELF_CHECK_MAX_REL))
    report = "; ".join(
        f"{name}: normalizer {values[0]:.2e}, attention {values[1]:.2e}, gated output {values[2]:.2e}"
        for name, values in errors.items()
    )
    limits = "limits %.0e, %.0e, %.0e" % SELF_CHECK_MAX_REL
    if passed:
        logger.info("Muse verify attention self-check passed: %s (relative to float64, %s)", report, limits)
        logger.info("Muse verify attention on: <= %d tokens, batch >= %d", config().max_tokens, config().min_batch)
    else:
        logger.error("Muse verify attention self-check failed, using FA3: %s (%s)", report, limits)
    _SELF_CHECKS[key] = passed
    return passed


# ===== Model hook =====


class _VerifyInputs(msgspec.Struct, frozen=True, kw_only=True):
    """What one layer's verify step needs from the backend metadata and the KV pool."""

    # [slots, num_kv_heads, 64], fp8 e4m3, page size 1.
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    # [>= tokens] slots the block's K / V are written to.
    write_loc: torch.Tensor
    # int32 [>= requests, width] slots per position.
    page_table: torch.Tensor
    # int32 [requests], cached tokens plus the block.
    cache_seqlens: torch.Tensor
    # Keys a token sees, 0 = all.
    window: int


def _layer_ineligible(attention, qkv: torch.Tensor, forward_batch) -> Optional[str]:
    """Why this layer / step cannot take the verify hook, or None."""
    layer = attention.attn
    checks = (
        # Unified pools interleave the layers in each token row; the stock writer handles those strides.
        (get_memory().enable_unified_memory, "unified memory"),
        (layer.k_scale is not None or layer.v_scale is not None, "kv scales"),
        (bool(layer.logit_cap), "logit cap"),
        (layer.is_cross_attention, "cross attention"),
        (layer.head_dim != HEAD_DIM, "head dim"),
        (layer.tp_q_head_num != GQA_GROUP * layer.tp_k_head_num or layer.tp_k_head_num % 2, "head layout"),
        (attention._fused_qk_norm is None, "no fused qk-norm"),
        (not (attention.use_o_gate and attention.use_o_norm), "no output gate / norm"),
        (qkv.dtype != torch.bfloat16 or not qkv.is_contiguous(), "qkv dtype / layout"),
        (qkv.shape[1] != (2 * layer.tp_q_head_num + 2 * layer.tp_k_head_num) * HEAD_DIM, "qkv width"),
        (forward_batch.dcp_kv_mask is not None or is_cp_active(forward_batch), "context parallel"),
        # DSpark's ragged verify blocks; DFLASH blocks are uniform.
        (resolve_ragged_verify_layout(forward_batch) is not None, "ragged verify"),
    )
    return next((reason for failed, reason in checks if failed), None)


def _backend_ineligible(backend) -> Optional[str]:
    """Why the attention backend cannot take the verify hook, or None (checks in order)."""
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    # The exact class: subclasses override the forward paths this hook replaces.
    if type(backend) is not FlashAttentionBackend:
        return f"backend {type(backend).__name__}"
    width = backend.speculative_num_draft_tokens
    checks = (
        (lambda: backend.fa_impl_ver != 3, "fa_impl_ver"),
        (lambda: backend.page_size != 1, "page size"),
        (lambda: backend.use_mla, "mla"),
        (lambda: backend.topk > 1, "topk"),
        # The reason names the width, so each other width logs once.
        (lambda: width != VERIFY_TOKENS, f"verify width {width}"),
        (lambda: backend.kv_cache_dtype != torch.float8_e4m3fn, "kv cache dtype"),
        (lambda: backend.kv_cache_is_mxfp8, "mxfp8 kv cache"),
        (lambda: backend.kv_index_translator.is_translating, "kv index translator"),
        (lambda: backend.local_attn_builder is not None, "local attention"),
        (lambda: backend._kv_shard_pool is not None, "kv shard pool"),
        (lambda: backend.fa_skip_kv_cache, "fa_skip_kv_cache"),
        (lambda: backend.forward_metadata is None, "no forward metadata"),
        (lambda: backend.forward_metadata.swa_spec_metadata is not None, "swa spec metadata"),
    )
    return next((reason for failed, reason in checks if failed()), None)


def _verify_inputs(attention, qkv: torch.Tensor, forward_batch) -> _VerifyInputs | str:
    """The layer's cache, write slots, page table and lengths, or why it keeps the stock path."""
    tokens = qkv.shape[0]
    if tokens > config().max_tokens:
        return f"more than {config().max_tokens} tokens"
    if tokens == 0 or tokens % VERIFY_TOKENS:
        return f"token count not a multiple of {VERIFY_TOKENS}"
    layer = attention.attn
    reason = _layer_ineligible(attention, qkv, forward_batch)
    if reason is not None:
        return reason
    backend = get_attn_backend()
    reason = _backend_ineligible(backend)
    if reason is not None:
        return reason
    metadata = backend.forward_metadata
    sliding = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    if sliding and backend.use_sliding_window_kv_pool:
        page_table, write_loc = metadata.swa_page_table, metadata.swa_out_cache_loc
    else:
        page_table, write_loc = metadata.page_table, forward_batch.out_cache_loc
    batch = tokens // VERIFY_TOKENS
    seqlens = metadata.cache_seqlens_int32
    if (
        page_table is None
        or write_loc is None
        or seqlens is None
        or seqlens.shape[0] != batch
        or page_table.dtype != torch.int32
        or page_table.shape[0] < batch
        or page_table.stride(1) != 1
        or write_loc.shape[0] < tokens
    ):
        return "backend metadata"
    k_cache, v_cache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    if not (
        k_cache.dtype == torch.float8_e4m3fn
        and v_cache.dtype == torch.float8_e4m3fn
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and k_cache.shape[1:] == (layer.tp_k_head_num, HEAD_DIM)
        and v_cache.shape == k_cache.shape
    ):
        return "kv cache layout"
    return _VerifyInputs(
        k_cache=k_cache,
        v_cache=v_cache,
        write_loc=write_loc,
        page_table=page_table,
        cache_seqlens=seqlens,
        # SGLang stores the window minus one (keys strictly after position - window).
        window=layer.sliding_window_size + 1 if sliding else 0,
    )


def verify_gated_attention(
    *, attention, positions: torch.Tensor, qkv: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """The gated attention output of a verify step (the input of o_proj); None runs the stock path."""
    if not (config().enabled and forward_batch.forward_mode.is_target_verify() and _device_supported()):
        return None
    inputs = _verify_inputs(attention, qkv, forward_batch)
    if isinstance(inputs, str):
        _log_once(logging.INFO, "Muse verify attention: stock path (%s)", inputs)
        return None
    store = (
        inputs.k_cache.view(inputs.k_cache.shape[0], -1),
        inputs.v_cache.view(inputs.v_cache.shape[0], -1),
        inputs.write_loc,
    )
    rope = attention.rotary_emb
    rope_args = (positions, rope.cos_sin_cache) if rope is not None else ()
    qk_norm = attention._fused_qk_norm
    # The KV-store variant of the stock Triton kernel (the TRT-LLM backend's fused store).
    if not qk_norm.backend_eligible(KernelBackend.TRITON, qkv, *rope_args, kv_store=store):
        _log_once(logging.INFO, "Muse verify attention: stock path (%s)", "fused kv-store not eligible")
        return None
    q8, k = qk_norm._forward_triton(qkv, *rope_args, kv_store=store)
    layer = attention.attn
    # Below min_batch the step keeps FA3 after the fused store, which is bitwise the stock path.
    big_enough = qkv.shape[0] >= config().min_batch * VERIFY_TOKENS
    ext = _ext() if big_enough else None
    if ext is not None and _self_check_passed(
        ext, device=qkv.device, num_kv_heads=layer.tp_k_head_num, softmax_scale=layer.scaling, eps=attention.norm_eps
    ):
        return verify_attention(
            ext=ext,
            q8=q8,
            qkv=qkv,
            cache_seqlens=inputs.cache_seqlens,
            page_table=inputs.page_table,
            k_cache=inputs.k_cache,
            v_cache=inputs.v_cache,
            softmax_scale=layer.scaling,
            window=inputs.window,
            num_kv_heads=layer.tp_k_head_num,
            eps=attention.norm_eps,
        )
    # FA3 on the stored cache with the E4M3 query (its own FP8 cast is then a no-op).
    v = qkv[:, attention.q_size + attention.kv_size : attention.q_size + 2 * attention.kv_size]
    o_gate = qkv[:, attention.q_size + 2 * attention.kv_size :]
    output = layer(q8, k, v, forward_batch, save_kv_cache=False)
    return attention._fused_o_norm_gate(output, o_gate)


__all__ = ["config", "start_build", "verify_attention", "verify_gated_attention"]
