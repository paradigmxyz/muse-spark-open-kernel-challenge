"""Muse Spark verify attention in two Triton launches: QK RMSNorm (+ interleaved RoPE), the FP8 KV store,
split-KV attention over the page-1 FP8 cache and the output RMSNorm x sigmoid(gate).

It replaces FusedQKNorm, the FP8 casts, store_kvcache, FA3 (with its prepare and combine) and FusedRMSNormGate
for uniform speculative TARGET_VERIFY blocks:
- Splits are planned from shapes (CTA budget), and full layers size each split from the request's own
  cache_seqlens on the device (DYN), so the max_context_len-wide CUDA-graph page table costs nothing.
- Sliding layers read FA3's SWA page table and write FA3's SWA slots (the caller passes them).
- RoPE reads rotary_emb.cos_sin_cache at `positions`, and q / k are rounded to BF16 after the norm and
  after RoPE exactly where FusedQKNorm rounds them, so the FP8 q and the cached K/V rows match stock's.
The attention output is rounded to BF16 before the norm-gate, as FA3's output is.
"""

import logging

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import is_cp_active

ENABLED = True  # False: the stock FusedQKNorm -> FA3 -> FusedRMSNormGate path
SMALL_BATCH_PDL = envs.SGLANG_MUSE_SPARK_SMALL_BATCH_PDL.get()
# Largest batch * q_len, per layer kind, at which _attn_split launches with PDL (waits for the qkv GEMM) / _combine
# triggers o_proj early. Paired A/B on H200, all bitwise: the PDL launch gains ~1 us on sliding layers
# at T = 8 but costs +2.7 / +5 / +9 us on full layers at T = 8 / 24 / 32 (the early-launched, under-filled
# full_small grid runs slower), so full layers never take it; T = 16-32 sliding and the trigger above T = 8: no gain.
PDL_WAIT_MAX = {"sliding": 8, "full": 0}
PDL_TRIGGER_MAX = {"sliding": 8, "full": 8}
# Verify tokens per request: the [8 * q_len, 64] query tile was validated up to 8; larger blocks spill registers.
MAX_Q_LEN = 8
_launched = False
logger = logging.getLogger(__name__)

LOG2E = 1.4426950408889634
_IS_CUDA = torch.version.hip is None
_SMS = {}
_RES = {}  # compiled-kernel key -> resident CTAs per SM
# Launch configs per layer kind (swept on H200).
CFG = {
    "sliding": dict(bn=64, warps=4, stages=5, waves=1, peel=False, os=True, dyn=False),
    "sliding_small": dict(bn=64, warps=8, stages=5, waves=1, peel=True, os=True, dyn=False),
    # maxnreg: DYN would take these from 128 to 134 registers (one CTA less per SM); 0 spills at 128
    "full": dict(bn=64, warps=4, stages=7, waves=1, peel=True, os=False, dyn=True, maxnreg=128),
    "full_small": dict(bn=64, warps=4, stages=7, waves=0.75, peel=True, os=False, dyn=True, maxnreg=128),
}
_SMALL_UNITS = 8  # the *_small configs serve at most this many (request, KV head) units
_MIN_SPLITS_FULL = 4


@triton.jit
def _rms(x, eps):
    """fp32 RMSNorm of [R, 64] rows, FusedQKNorm's op order."""
    return x * tl.rsqrt(tl.sum(x * x, 1) / 64.0 + eps)[:, None]


@triton.jit
def _rope(x, POS, COS_SIN, tok, rmask, R: tl.constexpr):
    """Interleaved RoPE of [R, 64] rows of tokens tok from cos_sin_cache[positions] (cos | sin halves), on the
    BF16-rounded normed row and rounded to BF16 again, as FusedQKNorm does."""
    pos = tl.load(POS + tok, mask=rmask, other=0).to(tl.int64)
    i = tl.arange(0, 32)
    cs = tl.load(COS_SIN + pos[:, None] * 64 + i[None, :], mask=rmask[:, None], other=1.0)
    sn = tl.load(COS_SIN + pos[:, None] * 64 + 32 + i[None, :], mask=rmask[:, None], other=0.0)
    x = x.to(tl.bfloat16).to(tl.float32)
    xe, xo = tl.split(tl.reshape(x, (R, 32, 2)))
    return tl.reshape(tl.join(xe * cs - xo * sn, xe * sn + xo * cs), (R, 64))


@triton.jit
def _qk(q, k, FP8Q: tl.constexpr):
    if FP8Q:
        return tl.dot(q, tl.trans(k))
    else:
        return tl.dot(q, tl.trans(k.to(tl.float16)))


@triton.jit
def _tile(q, m_i, l_i, acc, pt, t, end, wlo, scale, K_CACHE, V_CACHE, off, KV_ROW: tl.constexpr,
          MASK: tl.constexpr, WMASK: tl.constexpr, FP8Q: tl.constexpr):
    """One tile of keys t for one KV head's (token, head) rows; scale is applied in the exponent.
    WMASK: per-row sliding-window lower bound wlo."""
    nmask = t < end
    if MASK:
        row = tl.load(pt + t, mask=nmask, other=0).to(tl.int64)
    else:
        row = tl.load(pt + t).to(tl.int64)
    kp = K_CACHE + row[:, None] * KV_ROW + off[None, :]
    vp = V_CACHE + row[:, None] * KV_ROW + off[None, :]
    if MASK:
        k = tl.load(kp, mask=nmask[:, None], other=0.0)
        v = tl.load(vp, mask=nmask[:, None], other=0.0)
    else:
        k = tl.load(kp)
        v = tl.load(vp)
    s = _qk(q, k, FP8Q)
    if MASK:
        if WMASK:
            s = tl.where(nmask[None, :] & (t[None, :] >= wlo[:, None]), s, float("-inf"))
        else:
            s = tl.where(nmask[None, :], s, float("-inf"))
    elif WMASK:
        s = tl.where(t[None, :] >= wlo[:, None], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1) * scale)
    p = tl.exp2(s * scale - m_new[:, None])
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    return m_new, l_i, acc


@triton.jit
def _attn_split(
    QKV, CACHE_SEQLENS, POS, COS_SIN, CACHE_LOC, PAGE_TABLE, K_CACHE, V_CACHE, O_PART, LSE_PART,
    stride_qkv, stride_pt, chunk, n_split, sm_scale_log2, eps,
    HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
    BLOCK_N: tl.constexpr, M: tl.constexpr, LN: tl.constexpr, FP8Q: tl.constexpr, USE_PDL: tl.constexpr,
    PEEL: tl.constexpr, DYN: tl.constexpr, OS: tl.constexpr, PDL_WAIT: tl.constexpr = False,
):
    """Grid (2 * splits, batch, KV-head pairs); a CTA covers one KV head, rows = (token j, head i) -> j * 8 + i.
    The CTA owning the last cached keys (or the extra OS split) also builds, stores and attends the block's
    new K/V rows from registers."""
    pid_s = tl.program_id(0) // 2
    kvh = 2 * tl.program_id(2) + tl.program_id(0) % 2
    b = tl.program_id(1)
    if PDL_WAIT:  # launched with PDL: wait for the qkv GEMM first, so _combine (launched at the trigger) sees qkv too
        tl.extra.cuda.gdc_wait()
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    KV_ROW: tl.constexpr = HKV * 64
    s_len = tl.load(CACHE_SEQLENS + b) - L  # FA3's verify lengths include the block
    if WINDOW > 0:
        lo = tl.maximum(s_len - (WINDOW - 1), 0)
    else:
        lo = s_len * 0
    n_keys = n_split
    if OS:  # the last split has no cached keys (n_keys * chunk >= s_len - lo), only the new rows
        n_keys = n_split - 1
    if DYN:  # every split of a request gets an equal share of its own length: no idle CTAs on short requests
        chunk = tl.multiple_of(tl.maximum(tl.cdiv(tl.cdiv(s_len - lo, n_keys), BLOCK_N) * BLOCK_N, BLOCK_N), BLOCK_N)
    start = lo + pid_s * chunk
    end = tl.minimum(start + chunk, s_len)
    if OS:
        owner = pid_s == n_keys
    else:
        owner = pid_s == tl.maximum(tl.cdiv(s_len - lo, chunk) - 1, 0)
    tok0 = b * L
    pt = PAGE_TABLE + b.to(tl.int64) * stride_pt
    offs_n = tl.arange(0, BLOCK_N)

    r = tl.arange(0, M)
    d = tl.arange(0, 64)
    j = r // 8
    rmask = j < L
    qb = (tok0 + j).to(tl.int64) * stride_qkv + (kvh * 8 + r % 8) * 64
    x = _rms(tl.load(QKV + qb[:, None] + d[None, :], mask=rmask[:, None], other=0.0).to(tl.float32), eps)
    if ROPE:
        x = _rope(x, POS, COS_SIN, tok0 + j, rmask, M)
    x = x.to(tl.bfloat16)
    if FP8Q:
        q = x.to(K_CACHE.dtype.element_ty)  # FA3 casts the BF16 q to FP8 E4M3
    else:  # non-CUDA logic tests: FP16 q (FP8 dots are Hopper-only)
        q = x.to(tl.float16)

    m_i = tl.full([M], -1e30, tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, 64], tl.float32)
    off = kvh * 64 + d
    wlo = s_len + j - (WINDOW - 1)  # sliding: token j sees keys >= its position - (WINDOW - 1)
    WM: tl.constexpr = WINDOW > 0
    if PEEL:  # mask-free full tiles, then one masked tail tile
        n_main = tl.maximum(end - start, 0) // BLOCK_N * BLOCK_N
        for n0 in range(start, start + n_main, BLOCK_N):
            m_i, l_i, acc = _tile(q, m_i, l_i, acc, pt, n0 + offs_n, end, wlo, sm_scale_log2, K_CACHE, V_CACHE,
                                  off, KV_ROW, False, WM, FP8Q)
        if start + n_main < end:
            m_i, l_i, acc = _tile(q, m_i, l_i, acc, pt, start + n_main + offs_n, end, wlo, sm_scale_log2,
                                  K_CACHE, V_CACHE, off, KV_ROW, True, WM, FP8Q)
    else:
        for n0 in range(start, end, BLOCK_N):
            m_i, l_i, acc = _tile(q, m_i, l_i, acc, pt, n0 + offs_n, end, wlo, sm_scale_log2, K_CACHE, V_CACHE,
                                  off, KV_ROW, True, WM, FP8Q)
    if owner:
        jn = tl.arange(0, LN)
        jmask = jn < L
        loc = tl.load(CACHE_LOC + tok0 + jn, mask=jmask, other=0).to(tl.int64)
        kbase = (tok0 + jn).to(tl.int64) * stride_qkv + HQ * 64 + kvh * 64
        kn = _rms(tl.load(QKV + kbase[:, None] + d[None, :], mask=jmask[:, None], other=0.0).to(tl.float32), eps)
        vx = tl.load(QKV + kbase[:, None] + KV_ROW + d[None, :], mask=jmask[:, None], other=0.0)
        if ROPE:
            kn = _rope(kn, POS, COS_SIN, tok0 + jn, jmask, LN)
        k8 = kn.to(tl.bfloat16).to(K_CACHE.dtype.element_ty)
        v8 = vx.to(V_CACHE.dtype.element_ty)
        tl.store(K_CACHE + loc[:, None] * KV_ROW + off[None, :], k8, mask=jmask[:, None])
        tl.store(V_CACHE + loc[:, None] * KV_ROW + off[None, :], v8, mask=jmask[:, None])
        s = _qk(q, k8, FP8Q) * sm_scale_log2
        s = tl.where((jn[None, :] <= j[:, None]) & jmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v8.to(tl.float16))
        m_i = m_new
    seen = l_i > 0.0
    o = acc / tl.where(seen, l_i, 1.0)[:, None]
    # Every CTA stores its slot, even with an empty range: the combine reads all n_split slots.
    idx = ((tok0 + j) * HQ + kvh * 8 + r % 8) * n_split + pid_s
    tl.store(O_PART + idx.to(tl.int64)[:, None] * 64 + d[None, :], o, mask=rmask[:, None])
    tl.store(LSE_PART + idx, tl.where(seen, m_i + tl.log2(tl.where(seen, l_i, 1.0)), float("-inf")), mask=rmask)


@triton.jit
def _combine(
    O_PART, LSE_PART, QKV, OUT, stride_qkv, eps,
    NS: tl.constexpr, SC: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, USE_PDL: tl.constexpr,
    TRIGGER: tl.constexpr = False,
):
    """One (token, head) row per program: merge its NS split partials, round to BF16 (FA3's output), then
    RMSNorm x sigmoid(gate)."""
    h = tl.program_id(0)  # flat token * HQ + head
    tok = h // HQ
    d = tl.arange(0, 64)
    gate = tl.load(QKV + tok.to(tl.int64) * stride_qkv + (HQ + 2 * HKV) * 64 + (h % HQ) * 64 + d).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if TRIGGER:  # the dependent (o_proj) waits for this grid before reading OUT; it may prefetch weights meanwhile
        tl.extra.cuda.gdc_launch_dependents()
    mx = tl.full([1], -1e30, tl.float32)
    tot = tl.zeros([1], tl.float32)
    acc = tl.zeros([64], tl.float32)
    for s0 in range(0, NS, SC):
        ss = s0 + tl.arange(0, SC)
        sm = ss < NS
        lse = tl.load(LSE_PART + h * NS + ss, mask=sm, other=float("-inf"))
        o = tl.load(O_PART + (h * NS + ss).to(tl.int64)[:, None] * 64 + d[None, :], mask=sm[:, None], other=0.0)
        m_new = tl.maximum(mx, tl.max(lse, 0))
        w = tl.exp2(lse - m_new)
        alpha = tl.exp2(mx - m_new)
        tot = tot * alpha + tl.sum(w, 0)
        acc = acc * alpha + tl.sum(o * w[:, None], 0)
        mx = m_new
    a = (acc / tot).to(tl.bfloat16).to(tl.float32)
    y = a * tl.rsqrt(tl.sum(a * a, 0) / 64.0 + eps) * tl.sigmoid(gate)
    tl.store(OUT + h.to(tl.int64) * 64 + d, y.to(tl.bfloat16))


def _plan(units, cap, length, window, block_n, ctas, min_splits=1):
    """(splits, tokens per split) from shapes only, so one CUDA graph serves every input."""
    rng = max(cap - length, 1)
    if window:
        rng = min(rng, window - 1)
    ns = max(1, min(triton.cdiv(rng, block_n), max(ctas // units, min_splits)))
    chunk = triton.cdiv(triton.cdiv(rng, ns), block_n) * block_n
    return triton.cdiv(rng, chunk), chunk


def supported(qkv, cos_sin_cache, num_q_heads, num_kv_heads, q_len):
    """Whether forward's layout contract holds (Hopper CUDA, 8 query heads per KV head in pairs of KV heads,
    q/k/v/gate qkv rows, fp32 [*, 64] cos/sin); anything else keeps the stock path."""
    return (
        ENABLED
        and _IS_CUDA
        and qkv.is_cuda
        and torch.cuda.get_device_capability(qkv.device)[0] == 9
        and num_q_heads == 8 * num_kv_heads
        and num_kv_heads % 2 == 0
        and 1 <= q_len <= MAX_Q_LEN
        and qkv.shape[-1] == (2 * num_q_heads + 2 * num_kv_heads) * 64
        and (cos_sin_cache is None or (cos_sin_cache.dtype == torch.float32 and cos_sin_cache.shape[-1] == 64))
    )


def _resident(kernel, warps, device):
    """CTAs of a compiled kernel that fit on one SM (32 CTAs per SM and 1 KB reserved smem per CTA: sm_90)."""
    kernel._init_handles()
    props = torch.cuda.get_device_properties(device)
    regs = (kernel.n_regs + 7) // 8 * 8 * 32 * warps
    smem = kernel.metadata.shared
    sm_smem = props.shared_memory_per_multiprocessor
    max_warps = props.max_threads_per_multi_processor // 32
    return max(1, min(props.regs_per_multiprocessor // regs, (sm_smem // (smem + 1024)) if smem else 32,
                      max_warps // warps, 32))


def _num_sms(device):
    key = str(device)
    if key not in _SMS:
        _SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[key]


def forward(qkv, positions, cos_sin_cache, page_table, cache_seqlens, cache_loc, k_cache, v_cache, *, window,
            sm_scale, eps, num_q_heads, num_kv_heads, q_len, use_pdl):
    """Norm-gated attention output [T, Hq * 64] bf16 of uniform q_len-token verify blocks; stores the block's
    K/V rows at cache_loc. cache_seqlens includes the block; window = keys per query on sliding layers, else 0;
    cos_sin_cache None = no RoPE (full layers). Unit KV scales only. Callers check supported() first; None if
    this Triton cannot build or launch the kernels (then the stock path runs)."""
    global _launched, ENABLED
    hq, hkv, length = num_q_heads, num_kv_heads, q_len
    batch = cache_seqlens.shape[0]
    # Layout contract (metadata only, graph-safe); supported() covers the model-dependent part.
    assert hq == 8 * hkv and hkv % 2 == 0 and qkv.shape == (batch * length, (2 * hq + 2 * hkv) * 64)
    assert qkv.is_contiguous() and k_cache.is_contiguous() and v_cache.is_contiguous()
    assert k_cache.shape[-1] * k_cache.shape[-2] == hkv * 64 and page_table.stride(-1) == 1
    assert cache_seqlens.is_contiguous() and cache_loc.is_contiguous() and positions.is_contiguous()
    dev = qkv.device
    kind = "sliding" if window else "full"
    kc = CFG[kind + "_small"] if batch * hkv <= _SMALL_UNITS else CFG[kind]
    rope = cos_sin_cache is not None
    if rope:
        assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
        assert cos_sin_cache.shape[-1] == 64
    m = max(16, triton.next_power_of_2(8 * length))
    ln = max(16, triton.next_power_of_2(length))
    rows = batch * length * hq
    pdl_wait = use_pdl and SMALL_BATCH_PDL and batch * length <= PDL_WAIT_MAX[kind]
    trigger = use_pdl and SMALL_BATCH_PDL and batch * length <= PDL_TRIGGER_MAX[kind]
    out = torch.empty((batch * length, hq * 64), dtype=torch.bfloat16, device=dev)
    meta = dict(HQ=hq, HKV=hkv, L=length, WINDOW=window, ROPE=rope, BLOCK_N=kc["bn"], M=m, LN=ln,
                FP8Q=_IS_CUDA, USE_PDL=use_pdl, PEEL=kc["peel"], DYN=kc["dyn"], PDL_WAIT=pdl_wait,
                num_warps=kc["warps"], num_stages=kc["stages"],
                **({"maxnreg": kc["maxnreg"]} if _IS_CUDA and kc.get("maxnreg") else {}))
    args = [qkv, cache_seqlens, positions, cos_sin_cache if rope else qkv, cache_loc, page_table, k_cache, v_cache,
            None, None, qkv.stride(0), page_table.stride(0), 0, 1, sm_scale * LOG2E, eps]
    key = tuple(sorted(meta.items())) + (str(dev),)
    if key not in _RES:
        try:  # compile once and read its register / shared-memory use
            f32 = torch.empty(1, dtype=torch.float32, device=dev)
            _RES[key] = _resident(_attn_split.warmup(*args[:8], f32, f32, *args[10:12], 64, 3, *args[14:],
                                                     OS=False, grid=(1,), **meta), kc["warps"], dev)
        except Exception:
            _RES[key] = 2
    units = batch * hkv
    sms = _num_sms(dev)
    ns, chunk = _plan(units, page_table.shape[1], length, window, kc["bn"], int(kc["waves"] * _RES[key] * sms),
                      1 if window else _MIN_SPLITS_FULL)
    meta["OS"] = False
    if kc["os"] and units * (ns + 1) <= triton.cdiv(units * ns, sms) * sms:
        ns += 1  # one extra split for the new rows, only where it fills otherwise empty CTA slots
        meta["OS"] = True
    o_part = torch.empty((rows, ns, 64), dtype=torch.float32, device=dev)
    lse_part = torch.empty((rows, ns), dtype=torch.float32, device=dev)
    args[8], args[9], args[12], args[13] = o_part, lse_part, chunk, ns
    sc = min(256, triton.next_power_of_2(ns))
    try:
        _attn_split[(ns * 2, batch, hkv // 2)](*args, **meta, **({"launch_pdl": True} if meta["PDL_WAIT"] else {}))
        _combine[(rows,)](
            o_part, lse_part, qkv, out, qkv.stride(0), eps, NS=ns, SC=sc, HQ=hq, HKV=hkv,
            USE_PDL=use_pdl, TRIGGER=trigger, num_warps=max(1, sc // 32),
            **({"launch_pdl": True} if use_pdl else {}),
        )
    except Exception as e:  # e.g. TypeError from a Triton without launch_pdl= / maxnreg=, or no gdc_* intrinsics
        if _launched:
            raise
        # A stored K/V row, if _attn_split ran, holds the values the stock path writes again.
        logger.warning("Muse Spark fused verify attention disabled, using the stock path: %r", e)
        ENABLED = False
        return None
    _launched = True
    return out


def forward_fa3(backend, layer, qkv, positions, cos_sin_cache, eps, forward_batch):
    """forward() for a TARGET_VERIFY batch on FlashAttentionBackend (FA3, page-1 FP8 KV), reading its metadata;
    None keeps the stock path (backend.forward_muse_gated_verify is the entry point)."""
    md = backend.forward_metadata
    if not (
        forward_batch.forward_mode.is_target_verify()
        and backend.fa_impl_ver == 3
        and backend.topk <= 1
        and backend.page_size == 1
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and not backend.kv_cache_is_mxfp8
        and not backend.fa_skip_kv_cache
        and backend._kv_shard_pool is None
        and not backend.kv_index_translator.is_translating
        and backend.local_attn_builder is None
        # No swa_spec_metadata check: only topk > 1 builds it (excluded above). With has_swa the topk<=1
        # capture/replay metadata carries the static page_table, swa_page_table and swa_out_cache_loc read below.
        # Ragged blocks change cu_seqlens_q; the kernel assumes uniform blocks.
        and getattr(forward_batch.spec_info, "ragged_verify_layout", None) is None
        and layer.k_scale is None
        and layer.v_scale is None
        and not layer.logit_cap
        and not layer.is_cross_attention
        and layer.head_dim == 64
        and not is_cp_active(forward_batch)
        and supported(qkv, cos_sin_cache, layer.tp_q_head_num, layer.tp_k_head_num,
                      backend.speculative_num_draft_tokens)
    ):
        return None
    is_swa = layer.sliding_window_size > -1
    page_table, cache_loc = md.page_table, forward_batch.out_cache_loc
    if is_swa and backend.use_sliding_window_kv_pool:
        page_table = md.swa_page_table
        if page_table is None:
            page_table = backend.token_to_kv_pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)
        cache_loc = md.swa_out_cache_loc
        if cache_loc is None:
            return None
    # The pool getters wait for hierarchical-cache layer loads.
    key_cache, value_cache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    return forward(
        qkv, positions, cos_sin_cache, page_table, md.cache_seqlens_int32, cache_loc, key_cache, value_cache,
        # FA3's window (left, 0) covers sliding_window_size + 1 keys.
        window=layer.sliding_window_size + 1 if is_swa else 0,
        sm_scale=layer.scaling,
        eps=eps,
        num_q_heads=layer.tp_q_head_num,
        num_kv_heads=layer.tp_k_head_num,
        q_len=backend.speculative_num_draft_tokens,
        use_pdl=is_arch_support_pdl(),
    )
