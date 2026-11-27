# okc: problem=muse_attention_decode
"""Shape-selected split attention and FA3, with complete cache coverage.

Online FP32 softmax, native FP8 tensor-core products, and a fused split reduction,
output normalization and gate. Each live key participates in the softmax.
"""

import torch
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate


RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
ROPE_POSITIONS = 1 << 21
_COS_SIN = {}

# Initial launch configuration matches the baseline's small-row QK kernel.
# Finite first-pilot sweep: (BLOCK_M, NUM_WARPS) = (4, 4), (4, 8), (8, 4), (8, 8).
# Change these source constants between experiments, not while a graph is replaying.
BLOCK_M = 4
NUM_WARPS = 4


@triton.jit
def _preprocess_kernel(
    QKV,
    Q_OUT,
    POSITIONS,
    COS_SIN,
    K_CACHE,
    V_CACHE,
    CACHE_LOC,
    K_SCALE,
    V_SCALE,
    qkv_stride,
    n_rows,
    cache_capacity,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    EPS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    PAIRED: tl.constexpr,
):
    """One row is one Q, K, or V head; gate logits remain in the source tensor."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BD)
    row_mask = rows < n_rows
    mask = row_mask[:, None] & (cols < D)[None, :]
    heads: tl.constexpr = H_Q + 2 * H_KV
    token = rows // heads
    head = rows % heads
    is_q = head < H_Q
    is_k = (head >= H_Q) & (head < H_Q + H_KV)
    is_v = head >= H_Q + H_KV

    src = token * qkv_stride + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    values = raw.to(tl.float32)
    variance = tl.sum(values * values, axis=1) / D
    rstd = tl.rsqrt(variance + EPS)
    normed = values * rstd[:, None]

    # FusedQKNorm first rounds normalized Q/K to BF16 before applying RoPE.
    normed = normed.to(QKV.dtype.element_ty).to(tl.float32)
    if HAS_ROPE:
        partner = tl.load(
            QKV + src[:, None] + (cols ^ 1)[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        partner = (partner * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        position = tl.load(POSITIONS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cosine = tl.load(
            COS_SIN + position[:, None] * D + freq[None, :], mask=mask, other=1.0
        )
        sine = tl.load(
            COS_SIN + position[:, None] * D + D // 2 + freq[None, :],
            mask=mask,
            other=0.0,
        )
        normed = tl.where(
            (cols % 2 == 0)[None, :],
            normed * cosine - partner * sine,
            partner * sine + normed * cosine,
        )
        # The baseline materializes the rotated rows as BF16 before FP8 conversion.
        normed = normed.to(QKV.dtype.element_ty).to(tl.float32)

    if PAIRED:
        half = (head // (H_Q // H_KV)) % 2
        q_dst = (token * H_Q + tl.where(is_q, head, 0)) * (2 * D) + half * D
        zero_dst = (token * H_Q + tl.where(is_q, head, 0)) * (2 * D) + (1 - half) * D
        tl.store(Q_OUT + zero_dst[:, None] + cols[None, :], 0., mask=mask & is_q[:, None])
    else:
        q_dst = (token * H_Q + tl.where(is_q, head, 0)) * D
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], normed, mask=mask & is_q[:, None])

    # Scalar tensors remain live inputs to every replay. Q is never cache-scaled.
    k_scale = tl.load(K_SCALE).to(tl.float32)
    v_scale = tl.load(V_SCALE).to(tl.float32)
    kv_values = tl.where(is_v[:, None], values, normed)
    scale = tl.where(is_v, v_scale, k_scale)
    kv_values = kv_values / scale[:, None]
    # Tensor/scalar division in the baseline produces BF16 before the FP8 cast.
    kv_values = kv_values.to(QKV.dtype.element_ty).to(tl.float32)

    location = tl.load(CACHE_LOC + token, mask=row_mask, other=-1).to(tl.int64)
    live = (location >= 0) & (location < cache_capacity)
    kv_head = tl.where(is_v, head - H_Q - H_KV, head - H_Q)
    kv_dst = location * (H_KV * D) + kv_head * D
    tl.store(
        K_CACHE + kv_dst[:, None] + cols[None, :],
        kv_values,
        mask=mask & live[:, None] & is_k[:, None],
    )
    tl.store(
        V_CACHE + kv_dst[:, None] + cols[None, :],
        kv_values,
        mask=mask & live[:, None] & is_v[:, None],
    )


def _cos_sin(theta, head_dim, device):
    """Cache only static RoPE constants, exactly as the baseline constructs them."""
    key = (theta, head_dim, device.type, device.index)
    cache = _COS_SIN.get(key)
    if cache is None:
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )
        positions = torch.arange(ROPE_POSITIONS, dtype=torch.float32, device=device)
        angles = torch.einsum("i,j -> ij", positions, inv_freq)
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
        _COS_SIN[key] = cache
    return cache


def preprocess(data, query_dtype=FP8, paired=False):
    """Return FP8 [B*L, Hq, D] queries and write every supplied K/V cache slot."""
    cfg = data["config"]
    tokens = cfg["batch"] * cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"].view(tokens, -1)
    queries = torch.empty((tokens, hq, d * (2 if paired else 1)), dtype=query_dtype, device=qkv.device)
    has_rope = bool(cfg["rope_theta"])
    cosine_sine = _cos_sin(cfg["rope_theta"], d, qkv.device) if has_rope else qkv
    rows = tokens * (hq + 2 * hkv)
    # cache_loc already includes page * page_size + offset for both page sizes.
    cache_capacity = data["k_cache"].numel() // (hkv * d)
    _preprocess_kernel[(triton.cdiv(rows, BLOCK_M),)](
        qkv,
        queries,
        data["positions"],
        cosine_sine,
        data["k_cache"],
        data["v_cache"],
        data["cache_loc"],
        data["k_scale"],
        data["v_scale"],
        qkv.stride(0),
        rows,
        cache_capacity,
        H_Q=hq,
        H_KV=hkv,
        D=d,
        BD=triton.next_power_of_2(d),
        EPS=RMS_EPS,
        HAS_ROPE=has_rope,
        BLOCK_ROWS=BLOCK_M,
        PAIRED=paired,
        num_warps=NUM_WARPS,
    )
    return queries


@triton.jit
def _attn_partials(Q, K, V, PAGE, SEQ, KSCALE, PART, PMAX, PSUM,
                   L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                   D: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                   WINDOW: tl.constexpr, SCALE: tl.constexpr, SPLITS: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, FP8_MMA: tl.constexpr):
    pid = tl.program_id(0)
    split = pid % SPLITS
    h = pid // SPLITS % HKV
    b = pid // (SPLITS * HKV)
    group: tl.constexpr = HQ // HKV
    rows = tl.arange(0, BM)
    dims = tl.arange(0, D)
    qi = rows // group
    qhead = h * group + rows % group
    q = tl.load(Q + ((b * L + qi[:, None]) * HQ + qhead[:, None]) * D + dims[None, :],
                rows[:, None] < L * group, 0.)
    seq = tl.load(SEQ + b)
    total = seq + L
    base = tl.maximum(seq - WINDOW + 1, 0) if WINDOW else 0
    span = tl.cdiv(total - base, SPLITS * BN) * BN
    first = base + split * span
    finish = tl.minimum(first + span, total)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BM,), tl.float32)
    accumulator = tl.zeros((BM, D), tl.float32)
    scale = SCALE * 1.4426950408889634 * tl.load(KSCALE)
    qpos = seq + qi
    for start in range(first, finish, BN):
        keys = start + tl.arange(0, BN)
        page = tl.load(PAGE + b * PAGE_STRIDE + keys // PAGE_SIZE, keys < total, 0)
        physical = page * PAGE_SIZE + keys % PAGE_SIZE
        k = tl.load(K + (physical[None, :] * HKV + h) * D + dims[:, None],
                    keys[None, :] < finish, 0.0)
        v = tl.load(V + (physical[:, None] * HKV + h) * D + dims[None, :],
                    keys[:, None] < finish, 0.0)
        if not FP8_MMA:
            k, v = k.to(tl.bfloat16), v.to(tl.bfloat16)
        scores = tl.dot(q, k) * scale
        live = (keys[None, :] < finish) & (keys[None, :] <= qpos[:, None])
        if WINDOW:
            live = live & (keys[None, :] >= qpos[:, None] - WINDOW + 1)
        scores = tl.where(live, scores, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        # A split can be completely masked for the first queries in a verify block.
        safe_maximum = tl.where(new_maximum == -float("inf"), 0., new_maximum)
        correction = tl.exp2(maximum - safe_maximum)
        # Match FA3's FP8 probability scaling: exp2(logit - max + 8).
        # https://github.com/Dao-AILab/flash-attention/blob/main/hopper/softmax.h
        # No key is skipped or filtered by its score.
        probability = tl.exp2(scores - safe_maximum[:, None] + (8. if FP8_MMA else 0.))
        normalizer = normalizer * correction + tl.sum(probability, 1)
        accumulator *= correction[:, None]
        if FP8_MMA:
            accumulator = tl.dot(probability.to(tl.float8e4nv), v, accumulator)
        else:
            accumulator = tl.dot(probability.to(tl.bfloat16), v, accumulator)
        maximum = new_maximum
    offset = ((b * HKV + h) * SPLITS + split) * BM + rows
    tl.store(PMAX + offset, maximum)
    tl.store(PSUM + offset, normalizer)
    tl.store(PART + offset[:, None] * D + dims[None, :], accumulator)


@triton.jit
def _attn_finish(PART, PMAX, PSUM, QKV, VSCALE, OUT,
                 L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                 D: tl.constexpr, QKV_STRIDE: tl.constexpr, SPLITS: tl.constexpr,
                 BM: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0)
    token = row // HQ
    head = row % HQ
    b = token // L
    qi = token % L
    group: tl.constexpr = HQ // HKV
    h = head // group
    inner_row = qi * group + head % group
    splits = tl.arange(0, BS)
    dims = tl.arange(0, D)
    offset = ((b * HKV + h) * SPLITS + splits) * BM + inner_row
    maxima = tl.load(PMAX + offset, splits < SPLITS, -float("inf"))
    sums = tl.load(PSUM + offset, splits < SPLITS, 0)
    maximum = tl.max(maxima, 0)
    scale = tl.exp2(maxima - maximum)
    denominator = tl.sum(sums * scale, 0)
    partial = tl.load(PART + offset[:, None] * D + dims[None, :], splits[:, None] < SPLITS, 0)
    value = tl.sum(partial * scale[:, None], 0) / denominator
    value *= tl.load(VSCALE)
    # Preserve the BF16 attention-output boundary before normalization.
    value = value.to(tl.bfloat16).to(tl.float32)
    norm = tl.rsqrt(tl.sum(value * value, 0) / D + 1.e-5)
    gate = tl.load(QKV + token * QKV_STRIDE + (HQ + 2 * HKV + head) * D + dims).to(tl.float32)
    output = value * norm / (1. + tl.exp(-gate))
    tl.store(OUT + row * D + dims, output)


@triton.jit
def _paired_finish(A, QKV, OUT, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    head = row % HQ
    half = (head // (HQ // HKV)) % 2
    dim = tl.arange(0, D)
    value = tl.load(A + row * (2 * D) + half * D + dim).to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(value * value, 0) / D + 1.e-5)
    gate = tl.load(QKV + (row // HQ) * STRIDE + (HQ + 2 * HKV + head) * D + dim).to(tl.float32)
    tl.store(OUT + row * D + dim, value * inv / (1. + tl.exp(-gate)))


@triton.jit
def _paired_reduce(PART, PMAX, PSUM, QKV, VSCALE, OUT,
                 L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                 D: tl.constexpr, QKV_STRIDE: tl.constexpr, SPLITS: tl.constexpr,
                 BM: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0)
    token = row // HQ
    head = row % HQ
    b = token // L
    qi = token % L
    group: tl.constexpr = HQ // HKV
    h = head // group
    inner_row = qi * group + head % group
    splits = tl.arange(0, BS)
    dims = tl.arange(0, D // 2)
    offset = ((b * HKV + h) * SPLITS + splits) * BM + inner_row
    maxima = tl.load(PMAX + offset, splits < SPLITS, -float("inf"))
    sums = tl.load(PSUM + offset, splits < SPLITS, 0)
    maximum = tl.max(maxima, 0)
    scale = tl.exp2(maxima - maximum)
    denominator = tl.sum(sums * scale, 0)
    partial = tl.load(PART + offset[:, None] * D + (head % group // (group // 2)) * (D // 2) + dims[None, :], splits[:, None] < SPLITS, 0)
    value = tl.sum(partial * scale[:, None], 0) / denominator
    value *= tl.load(VSCALE)
    # Preserve the BF16 attention-output boundary before normalization.
    value = value.to(tl.bfloat16).to(tl.float32)
    norm = tl.rsqrt(tl.sum(value * value, 0) / (D // 2) + 1.e-5)
    gate = tl.load(QKV + token * QKV_STRIDE + (HQ + 4 * HKV + head) * (D // 2) + dims).to(tl.float32)
    output = value * norm / (1. + tl.exp(-gate))
    tl.store(OUT + row * (D // 2) + dims, output)


def _paired_kernel(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    use_split = length == 1 or batch * hkv <= 8
    fp8_mma = length == 1
    paired = ((not use_split and not cfg["window"]) or (length == 1 and batch * hkv >= 16)) and hkv % 2 == 0
    q = preprocess(data, FP8 if fp8_mma or not use_split else torch.bfloat16, paired)
    if not use_split:
        cache_heads, cache_dim = (hkv // 2, 2 * d) if paired else (hkv, d)
        k_cache = data["k_cache"].view(-1, cfg["page_size"], cache_heads, cache_dim)
        v_cache = data["v_cache"].view(-1, cfg["page_size"], cache_heads, cache_dim)
        out = flash_attn_with_kvcache(
            q=q, k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
            window_size=(cfg["window"] - 1, 0) if cfg["window"] else (-1, -1),
            scheduler_metadata=data["scheduler_metadata"],
            k_descale=data["k_scale"].reshape(1, 1).expand(batch, cache_heads),
            v_descale=data["v_scale"].reshape(1, 1).expand(batch, cache_heads))
        if isinstance(out, tuple):
            out = out[0]
        qkv = data["qkv"].view(batch * length, -1)
        if paired:
            output = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=q.device)
            _paired_finish[(batch * length * hq,)](out, qkv, output, hq, hkv, d, qkv.stride(0), num_warps=4)
            return output
        gate = qkv[:, (hq + 2 * hkv) * d:]
        return rms_norm_gate(out.reshape(batch * length, hq * d).to(torch.bfloat16), gate,
                             None, head_dim=d, eps=RMS_EPS, has_norm=True).view(batch, length, hq * d)
    if paired:
        paired_hkv, wide_d = hkv // 2, 2 * d
        rows = max(16, triton.next_power_of_2(hq // paired_hkv))
        splits = min(128, max(1, triton.next_power_of_2(triton.cdiv(256, batch * paired_hkv))))
        partial = torch.empty((batch, paired_hkv, splits, rows, wide_d), dtype=torch.float32, device=q.device)
        maxima = torch.empty((batch, paired_hkv, splits, rows), dtype=torch.float32, device=q.device)
        sums = torch.empty_like(maxima)
        output = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=q.device)
        _attn_partials[(batch * paired_hkv * splits,)](
            q, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["k_scale"],
            partial, maxima, sums, length, hq, paired_hkv, wide_d, cfg["page_size"], data["page_table"].stride(0),
            cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"], splits, rows, 128, True,
            num_warps=4, num_stages=2)
        qkv = data["qkv"].view(batch * length, -1)
        _paired_reduce[(batch * length * hq,)](
            partial, maxima, sums, qkv, data["v_scale"], output, length, hq, paired_hkv, wide_d,
            qkv.stride(0), splits, rows, triton.next_power_of_2(splits), num_warps=4)
        return output
    rows = max(16, triton.next_power_of_2(length * (hq // hkv)))
    # Keep enough independent CTAs to occupy H200, without large split buffers.
    target = 256 if length == 1 or cfg["window"] else 1024
    block_n = (128 if batch * hkv <= 8 or cfg["window"] else 256) if length == 1 else 64
    stages = (4 if batch * hkv <= 8 else 3) if length == 1 and not cfg["window"] else 2
    splits = min(128, max(1, triton.next_power_of_2(triton.cdiv(target, batch * hkv))))
    partials = torch.empty((batch, hkv, splits, rows, d), device=q.device, dtype=torch.float32)
    maxima = torch.empty((batch, hkv, splits, rows), device=q.device, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    output = torch.empty((batch, length, hq * d), device=q.device, dtype=torch.bfloat16)
    _attn_partials[(batch * hkv * splits,)](
        q, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["k_scale"],
        partials, maxima, sums, length, hq, hkv, d, cfg["page_size"], data["page_table"].stride(0),
        cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"], splits, rows, block_n, fp8_mma,
        num_warps=4, num_stages=stages)
    qkv = data["qkv"].view(batch * length, -1)
    _attn_finish[(batch * length * hq,)](
        partials, maxima, sums, qkv, data["v_scale"], output,
        length, hq, hkv, d, qkv.stride(0), splits, rows, triton.next_power_of_2(splits),
        num_warps=4)
    return output


@triton.jit
def _fresh_norm(QKV, POS, CS, token, head, valid, STRIDE: tl.constexpr, D: tl.constexpr, ROPE: tl.constexpr):
    dims = tl.arange(0, D)
    raw = tl.load(QKV + token[:, None] * STRIDE + head[:, None] * D + dims[None, :], valid[:, None], 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(raw * raw, 1) / D + 1.e-5)
    norm = (raw * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        other = tl.load(QKV + token[:, None] * STRIDE + head[:, None] * D + (dims ^ 1)[None, :], valid[:, None], 0.).to(tl.float32)
        other = (other * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(POS + token, valid, 0).to(tl.int64)
        co = tl.load(CS + pos[:, None] * D + (dims // 2)[None, :], valid[:, None], 1.)
        si = tl.load(CS + pos[:, None] * D + D // 2 + (dims // 2)[None, :], valid[:, None], 0.)
        norm = tl.where((dims % 2 == 0)[None, :], norm * co - other * si, other * si + norm * co)
    return norm.to(tl.bfloat16)


@triton.jit
def _fused_partials(QKV, K, V, PAGE, SEQ, KSCALE, PART, PMAX, PSUM, POS, CS, LOC, VSCALE, OUT,
                   L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                   D: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                   WINDOW: tl.constexpr, SCALE: tl.constexpr, SPLITS: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, FP8_MMA: tl.constexpr, STRIDE: tl.constexpr, ROPE: tl.constexpr, CAPACITY: tl.constexpr):
    pid = tl.program_id(0)
    h = pid % HKV
    split = pid // HKV % SPLITS
    b = pid // (SPLITS * HKV)
    group: tl.constexpr = HQ // HKV
    rows = tl.arange(0, BM)
    dims = tl.arange(0, D)
    qi = rows // group
    qhead = h * group + rows % group
    q = _fresh_norm(QKV, POS, CS, b * L + qi, qhead, qi < L, STRIDE, D, ROPE)
    if FP8_MMA:
        q = q.to(tl.float8e4nv)
    seq = tl.load(SEQ + b)
    total = seq + L
    base = tl.maximum(seq - WINDOW + 1, 0) if WINDOW else 0
    span = tl.cdiv(total - base, SPLITS * BN) * BN
    first = base + split * span
    finish = tl.minimum(first + span, total)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BM,), tl.float32)
    accumulator = tl.zeros((BM, D), tl.float32)
    scale = SCALE * 1.4426950408889634 * tl.load(KSCALE)
    qpos = seq + qi
    old_finish = tl.minimum(finish, seq)
    for start in range(first, old_finish, BN):
        keys = start + tl.arange(0, BN)
        page = tl.load(PAGE + b * PAGE_STRIDE + keys // PAGE_SIZE, keys < total, 0)
        physical = page * PAGE_SIZE + keys % PAGE_SIZE
        k = tl.load(K + (physical[None, :] * HKV + h) * D + dims[:, None],
                    (keys[None, :] < finish) & (keys[None, :] < seq), 0.0)
        v = tl.load(V + (physical[:, None] * HKV + h) * D + dims[None, :],
                    (keys[:, None] < finish) & (keys[:, None] < seq), 0.0)
        if not FP8_MMA:
            k, v = k.to(tl.bfloat16), v.to(tl.bfloat16)
        scores = tl.dot(q, k) * scale
        live = (keys[None, :] < old_finish) & (keys[None, :] <= qpos[:, None])
        if WINDOW:
            live = live & (keys[None, :] >= qpos[:, None] - WINDOW + 1)
        scores = tl.where(live, scores, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        # A split can be completely masked for the first queries in a verify block.
        safe_maximum = tl.where(new_maximum == -float("inf"), 0., new_maximum)
        correction = tl.exp2(maximum - safe_maximum)
        # Match FA3's FP8 probability scaling: exp2(logit - max + 8).
        # https://github.com/Dao-AILab/flash-attention/blob/main/hopper/softmax.h
        # No key is skipped or filtered by its score.
        probability = tl.exp2(scores - safe_maximum[:, None] + (8. if FP8_MMA else 0.))
        normalizer = normalizer * correction + tl.sum(probability, 1)
        accumulator *= correction[:, None]
        if FP8_MMA:
            accumulator = tl.dot(probability.to(tl.float8e4nv), v, accumulator)
        else:
            accumulator = tl.dot(probability.to(tl.bfloat16), v, accumulator)
        maximum = new_maximum
    # Treat the newly projected entries as a separate attention tile. No CTA
    # reads another CTA's freshly written cache rows, so no global barrier is needed.
    if (first < total) & (finish > seq):
        new_rows = tl.arange(0, 32)
        keys = seq + new_rows
        new = (new_rows < L) & (keys >= first) & (keys < finish)
        tokens = b * L + new_rows
        heads = tl.full((32,), HQ + h, tl.int32)
        nk = _fresh_norm(QKV, POS, CS, tokens, heads, new, STRIDE, D, ROPE).to(tl.float32)
        nv = tl.load(QKV + tokens[:, None] * STRIDE + (HQ + HKV + h) * D + dims[None, :], new[:, None], 0.).to(tl.float32)
        nk = (nk / tl.load(KSCALE)).to(tl.bfloat16).to(tl.float8e4nv)
        nv = (nv / tl.load(VSCALE)).to(tl.bfloat16).to(tl.float8e4nv)
        location = tl.load(LOC + tokens, new, -1).to(tl.int64)
        cache_live = new & (location >= 0) & (location < CAPACITY)
        tl.store(K + (location[:, None] * HKV + h) * D + dims[None, :], nk, cache_live[:, None])
        tl.store(V + (location[:, None] * HKV + h) * D + dims[None, :], nv, cache_live[:, None])
        if not FP8_MMA:
            nk, nv = nk.to(tl.bfloat16), nv.to(tl.bfloat16)
        scores = tl.dot(q, tl.trans(nk)) * scale
        live = new[None, :] & (keys[None, :] <= qpos[:, None])
        scores = tl.where(live, scores, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(new_maximum == -float("inf"), 0., new_maximum)
        correction = tl.exp2(maximum - safe_maximum)
        probability = tl.exp2(scores - safe_maximum[:, None] + (8. if FP8_MMA else 0.))
        normalizer = normalizer * correction + tl.sum(probability, 1)
        accumulator *= correction[:, None]
        if FP8_MMA:
            accumulator = tl.dot(probability.to(tl.float8e4nv), nv, accumulator)
        else:
            accumulator = tl.dot(probability.to(tl.bfloat16), nv, accumulator)
        maximum = new_maximum
    if SPLITS == 1:
        value = accumulator / normalizer[:, None] * tl.load(VSCALE)
        value = value.to(tl.bfloat16).to(tl.float32)
        norm = tl.rsqrt(tl.sum(value * value, 1) / D + 1.e-5)
        gates = tl.load(QKV + (b * L + qi[:, None]) * STRIDE + (HQ + 2 * HKV + qhead[:, None]) * D + dims[None, :], qi[:, None] < L, 0.).to(tl.float32)
        value = value * norm[:, None] / (1. + tl.exp(-gates))
        tl.store(OUT + ((b * L + qi[:, None]) * HQ + qhead[:, None]) * D + dims[None, :], value, qi[:, None] < L)
    else:
        offset = ((b * HKV + h) * SPLITS + split) * BM + rows
        tl.store(PMAX + offset, maximum)
        tl.store(PSUM + offset, normalizer)
        tl.store(PART + offset[:, None] * D + dims[None, :], accumulator)


@triton.jit
def _fused_finish(PART, PMAX, PSUM, QKV, VSCALE, OUT,
                 L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                 D: tl.constexpr, QKV_STRIDE: tl.constexpr, SPLITS: tl.constexpr,
                 BM: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0)
    token = row // HQ
    head = row % HQ
    b = token // L
    qi = token % L
    group: tl.constexpr = HQ // HKV
    h = head // group
    inner_row = qi * group + head % group
    splits = tl.arange(0, BS)
    dims = tl.arange(0, D)
    offset = ((b * HKV + h) * SPLITS + splits) * BM + inner_row
    maxima = tl.load(PMAX + offset, splits < SPLITS, -float("inf"))
    sums = tl.load(PSUM + offset, splits < SPLITS, 0)
    maximum = tl.max(maxima, 0)
    scale = tl.exp2(maxima - maximum)
    denominator = tl.sum(sums * scale, 0)
    partial = tl.load(PART + offset[:, None] * D + dims[None, :], splits[:, None] < SPLITS, 0)
    value = tl.sum(partial * scale[:, None], 0) / denominator
    value *= tl.load(VSCALE)
    # Preserve the BF16 attention-output boundary before normalization.
    value = value.to(tl.bfloat16).to(tl.float32)
    norm = tl.rsqrt(tl.sum(value * value, 0) / D + 1.e-5)
    gate = tl.load(QKV + token * QKV_STRIDE + (HQ + 2 * HKV + head) * D + dims).to(tl.float32)
    output = value * norm / (1. + tl.exp(-gate))
    tl.store(OUT + row * D + dims, output)


def _fused_kernel(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    use_split = length == 1 or batch * hkv <= 8
    fp8_mma = length == 1
    if not use_split:
        q = preprocess(data)
        out = flash_attn_with_kvcache(
            q=q, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
            window_size=(cfg["window"] - 1, 0) if cfg["window"] else (-1, -1),
            scheduler_metadata=data["scheduler_metadata"],
            k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
            v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
        if isinstance(out, tuple):
            out = out[0]
        qkv = data["qkv"].view(batch * length, -1)
        gate = qkv[:, (hq + 2 * hkv) * d:]
        return rms_norm_gate(out.reshape(batch * length, hq * d).to(torch.bfloat16), gate,
                             None, head_dim=d, eps=RMS_EPS, has_norm=True).view(batch, length, hq * d)
    qkv = data["qkv"].view(batch * length, -1)
    cs = _cos_sin(cfg["rope_theta"], d, qkv.device) if cfg["rope_theta"] else qkv
    rows = max(16, triton.next_power_of_2(length * (hq // hkv)))
    # Keep enough independent CTAs to occupy H200, without large split buffers.
    target = 256 if length == 1 or cfg["window"] else 1024
    block_n = (128 if batch * hkv <= 8 or cfg["window"] else 256) if length == 1 else 64
    stages = (4 if batch * hkv <= 8 else 3) if length == 1 and not cfg["window"] else 2
    splits = min(128, max(1, triton.next_power_of_2(triton.cdiv(target, batch * hkv))))
    if cfg["window"]:
        splits = min(16, max(4, triton.next_power_of_2(triton.cdiv(256, batch * hkv))))
    partials = torch.empty((batch, hkv, splits, rows, d), device=qkv.device, dtype=torch.float32)
    maxima = torch.empty((batch, hkv, splits, rows), device=qkv.device, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    output = torch.empty((batch, length, hq * d), device=qkv.device, dtype=torch.bfloat16)
    _fused_partials[(batch * hkv * splits,)](
        qkv, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["k_scale"],
        partials, maxima, sums, data["positions"], cs, data["cache_loc"], data["v_scale"], output, length, hq, hkv, d, cfg["page_size"], data["page_table"].stride(0),
        cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"], splits, rows, block_n, fp8_mma, qkv.stride(0), bool(cfg["rope_theta"]), data["k_cache"].numel() // (hkv * d),
        num_warps=4, num_stages=stages)
    qkv = data["qkv"].view(batch * length, -1)
    if splits == 1:
        return output
    _fused_finish[(batch * length * hq,)](
        partials, maxima, sums, qkv, data["v_scale"], output,
        length, hq, hkv, d, qkv.stride(0), splits, rows, triton.next_power_of_2(splits),
        num_warps=4)
    return output


def _previous_kernel(data):
    cfg = data["config"]
    if cfg["batch"] * cfg["num_kv_heads"] <= 8:
        return _fused_kernel(data)
    return _paired_kernel(data)



CHUNK = 1024
CHUNK_BN = 128
CHUNK_STAGES = 4

@triton.jit
def _chunk_partials(Q, K, V, PAGE, SEQ, KSCALE, PART, PMAX, PSUM,
                   L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                   D: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                   WINDOW: tl.constexpr, SCALE: tl.constexpr, SPLITS: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, FP8_MMA: tl.constexpr, CHUNK: tl.constexpr):
    pid = tl.program_id(0)
    split = pid % SPLITS
    h = pid // SPLITS % HKV
    b = pid // (SPLITS * HKV)
    group: tl.constexpr = HQ // HKV
    rows = tl.arange(0, BM)
    dims = tl.arange(0, D)
    qi = rows // group
    qhead = h * group + rows % group
    q = tl.load(Q + ((b * L + qi[:, None]) * HQ + qhead[:, None]) * D + dims[None, :],
                rows[:, None] < L * group, 0.)
    seq = tl.load(SEQ + b)
    total = seq + L
    base = tl.maximum(seq - WINDOW + 1, 0) if WINDOW else 0
    span = CHUNK
    first = base + split * span
    finish = tl.minimum(first + span, total)
    if first < total:
        maximum = tl.full((BM,), -float("inf"), tl.float32)
        normalizer = tl.zeros((BM,), tl.float32)
        accumulator = tl.zeros((BM, D), tl.float32)
        scale = SCALE * 1.4426950408889634 * tl.load(KSCALE)
        qpos = seq + qi
        for start in range(first, finish, BN):
            keys = start + tl.arange(0, BN)
            page = tl.load(PAGE + b * PAGE_STRIDE + keys // PAGE_SIZE, keys < total, 0)
            physical = page * PAGE_SIZE + keys % PAGE_SIZE
            k = tl.load(K + (physical[None, :] * HKV + h) * D + dims[:, None],
                        keys[None, :] < finish, 0.0)
            v = tl.load(V + (physical[:, None] * HKV + h) * D + dims[None, :],
                        keys[:, None] < finish, 0.0)
            if not FP8_MMA:
                k, v = k.to(tl.bfloat16), v.to(tl.bfloat16)
            scores = tl.dot(q, k) * scale
            live = (keys[None, :] < finish) & (keys[None, :] <= qpos[:, None])
            if WINDOW:
                live = live & (keys[None, :] >= qpos[:, None] - WINDOW + 1)
            scores = tl.where(live, scores, -float("inf"))
            new_maximum = tl.maximum(maximum, tl.max(scores, 1))
            # A split can be completely masked for the first queries in a verify block.
            safe_maximum = tl.where(new_maximum == -float("inf"), 0., new_maximum)
            correction = tl.exp2(maximum - safe_maximum)
            # Match FA3's FP8 probability scaling: exp2(logit - max + 8).
            # https://github.com/Dao-AILab/flash-attention/blob/main/hopper/softmax.h
            # No key is skipped or filtered by its score.
            probability = tl.exp2(scores - safe_maximum[:, None] + (8. if FP8_MMA else 0.))
            normalizer = normalizer * correction + tl.sum(probability, 1)
            accumulator *= correction[:, None]
            if FP8_MMA:
                accumulator = tl.dot(probability.to(tl.float8e4nv), v, accumulator)
            else:
                accumulator = tl.dot(probability.to(tl.bfloat16), v, accumulator)
            maximum = new_maximum
        offset = ((b * HKV + h) * SPLITS + split) * BM + rows
        tl.store(PMAX + offset, maximum)
        tl.store(PSUM + offset, normalizer)
        tl.store(PART + offset[:, None] * D + dims[None, :], accumulator)



@triton.jit
def _chunk_reduce(PART, PMAX, PSUM, QKV, VSCALE, SEQ, OUT,
                 L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                 D: tl.constexpr, QKV_STRIDE: tl.constexpr, SPLITS: tl.constexpr,
                 BM: tl.constexpr, BS: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    token = row // HQ
    head = row % HQ
    b = token // L
    qi = token % L
    group: tl.constexpr = HQ // HKV
    h = head // group
    inner_row = qi * group + head % group
    active = tl.cdiv(tl.load(SEQ + b) + L, CHUNK)
    splits = tl.arange(0, BS)
    dims = tl.arange(0, D // 2)
    offset = ((b * HKV + h) * SPLITS + splits) * BM + inner_row
    maxima = tl.load(PMAX + offset, splits < active, -float("inf"))
    sums = tl.load(PSUM + offset, splits < active, 0)
    maximum = tl.max(maxima, 0)
    scale = tl.exp2(maxima - maximum)
    denominator = tl.sum(sums * scale, 0)
    partial = tl.load(PART + offset[:, None] * D + (head % group // (group // 2)) * (D // 2) + dims[None, :], splits[:, None] < active, 0)
    value = tl.sum(partial * scale[:, None], 0) / denominator
    value *= tl.load(VSCALE)
    # Preserve the BF16 attention-output boundary before normalization.
    value = value.to(tl.bfloat16).to(tl.float32)
    norm = tl.rsqrt(tl.sum(value * value, 0) / (D // 2) + 1.e-5)
    gate = tl.load(QKV + token * QKV_STRIDE + (HQ + 4 * HKV + head) * (D // 2) + dims).to(tl.float32)
    output = value * norm / (1. + tl.exp(-gate))
    tl.store(OUT + row * (D // 2) + dims, output)


def _chunked(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, original_hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    chunk = 2048 if batch >= 32 else 1024
    hkv, wide_d = original_hkv // 2, d * 2
    q = preprocess(data, FP8, True)
    rows = max(16, triton.next_power_of_2(hq // hkv))
    splits = triton.cdiv(data["page_table"].shape[1] * cfg["page_size"], chunk)
    partial = torch.empty((batch, hkv, splits, rows, wide_d), dtype=torch.float32, device=q.device)
    maxima = torch.empty((batch, hkv, splits, rows), dtype=torch.float32, device=q.device)
    sums = torch.empty_like(maxima)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=q.device)
    _chunk_partials[(batch * hkv * splits,)](
        q, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["k_scale"],
        partial, maxima, sums, length, hq, hkv, wide_d, cfg["page_size"], data["page_table"].stride(0),
        0, cfg["sm_scale"] * cfg["qk_scale_factor"], splits, rows, CHUNK_BN, True, chunk,
        num_warps=4, num_stages=CHUNK_STAGES)
    qkv = data["qkv"].view(batch * length, -1)
    _chunk_reduce[(batch * length * hq,)](
        partial, maxima, sums, qkv, data["v_scale"], data["seq_lens"], out,
        length, hq, hkv, wide_d, qkv.stride(0), splits, rows, triton.next_power_of_2(splits), chunk,
        num_warps=4)
    return out



def kernel_fn(data):
    cfg = data["config"]
    if (cfg["q_len"] == 1 and not cfg["window"]
            and cfg["batch"] * cfg["num_kv_heads"] > 8 and cfg["num_kv_heads"] % 2 == 0):
        return _chunked(data)
    return _previous_kernel(data)


@triton.jit
def _verify_tile_partials(QKV, K, V, PAGE, SEQ, KSCALE, PART, PMAX, PSUM, POS, CS, LOC, VSCALE, OUT,
                   L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                   D: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                   WINDOW: tl.constexpr, SCALE: tl.constexpr, SPLITS: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, FP8_MMA: tl.constexpr, STRIDE: tl.constexpr, ROPE: tl.constexpr, CAPACITY: tl.constexpr, BT:tl.constexpr):
    pid = tl.program_id(0)
    h = pid % HKV
    split = pid // HKV % SPLITS
    b = pid // (SPLITS * HKV)
    group: tl.constexpr = HQ // HKV
    rows = tl.program_id(1)*BT+tl.arange(0,BT)
    dims = tl.arange(0, D)
    qi = rows // group
    qhead = h * group + rows % group
    q = _fresh_norm(QKV, POS, CS, b * L + qi, qhead, qi < L, STRIDE, D, ROPE)
    if FP8_MMA:
        q = q.to(tl.float8e4nv)
    seq = tl.load(SEQ + b)
    total = seq + L
    base = tl.maximum(seq - WINDOW + 1, 0) if WINDOW else 0
    span = tl.cdiv(total - base, SPLITS * BN) * BN
    first = base + split * span
    finish = tl.minimum(first + span, total)
    maximum = tl.full((BT,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BT,), tl.float32)
    accumulator = tl.zeros((BT, D), tl.float32)
    scale = SCALE * 1.4426950408889634 * tl.load(KSCALE)
    qpos = seq + qi
    old_finish = tl.minimum(finish, seq)
    for start in range(first, old_finish, BN):
        keys = start + tl.arange(0, BN)
        page = tl.load(PAGE + b * PAGE_STRIDE + keys // PAGE_SIZE, keys < total, 0)
        physical = page * PAGE_SIZE + keys % PAGE_SIZE
        k = tl.load(K + (physical[None, :] * HKV + h) * D + dims[:, None],
                    (keys[None, :] < finish) & (keys[None, :] < seq), 0.0)
        v = tl.load(V + (physical[:, None] * HKV + h) * D + dims[None, :],
                    (keys[:, None] < finish) & (keys[:, None] < seq), 0.0)
        if not FP8_MMA:
            k, v = k.to(tl.bfloat16), v.to(tl.bfloat16)
        scores = tl.dot(q, k) * scale
        live = (keys[None, :] < old_finish) & (keys[None, :] <= qpos[:, None])
        if WINDOW:
            live = live & (keys[None, :] >= qpos[:, None] - WINDOW + 1)
        scores = tl.where(live, scores, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        # A split can be completely masked for the first queries in a verify block.
        safe_maximum = tl.where(new_maximum == -float("inf"), 0., new_maximum)
        correction = tl.exp2(maximum - safe_maximum)
        # Match FA3's FP8 probability scaling: exp2(logit - max + 8).
        # https://github.com/Dao-AILab/flash-attention/blob/main/hopper/softmax.h
        # No key is skipped or filtered by its score.
        probability = tl.exp2(scores - safe_maximum[:, None] + (8. if FP8_MMA else 0.))
        normalizer = normalizer * correction + tl.sum(probability, 1)
        accumulator *= correction[:, None]
        if FP8_MMA:
            accumulator = tl.dot(probability.to(tl.float8e4nv), v, accumulator)
        else:
            accumulator = tl.dot(probability.to(tl.bfloat16), v, accumulator)
        maximum = new_maximum
    # Treat the newly projected entries as a separate attention tile. No CTA
    # reads another CTA's freshly written cache rows, so no global barrier is needed.
    if (first < total) & (finish > seq):
        new_rows = tl.arange(0, 32)
        keys = seq + new_rows
        new = (new_rows < L) & (keys >= first) & (keys < finish)
        tokens = b * L + new_rows
        heads = tl.full((32,), HQ + h, tl.int32)
        nk = _fresh_norm(QKV, POS, CS, tokens, heads, new, STRIDE, D, ROPE).to(tl.float32)
        nv = tl.load(QKV + tokens[:, None] * STRIDE + (HQ + HKV + h) * D + dims[None, :], new[:, None], 0.).to(tl.float32)
        nk = (nk / tl.load(KSCALE)).to(tl.bfloat16).to(tl.float8e4nv)
        nv = (nv / tl.load(VSCALE)).to(tl.bfloat16).to(tl.float8e4nv)
        location = tl.load(LOC + tokens, new, -1).to(tl.int64)
        cache_live = new & (location >= 0) & (location < CAPACITY) & (tl.program_id(1)==0)
        tl.store(K + (location[:, None] * HKV + h) * D + dims[None, :], nk, cache_live[:, None])
        tl.store(V + (location[:, None] * HKV + h) * D + dims[None, :], nv, cache_live[:, None])
        if not FP8_MMA:
            nk, nv = nk.to(tl.bfloat16), nv.to(tl.bfloat16)
        scores = tl.dot(q, tl.trans(nk)) * scale
        live = new[None, :] & (keys[None, :] <= qpos[:, None])
        scores = tl.where(live, scores, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(new_maximum == -float("inf"), 0., new_maximum)
        correction = tl.exp2(maximum - safe_maximum)
        probability = tl.exp2(scores - safe_maximum[:, None] + (8. if FP8_MMA else 0.))
        normalizer = normalizer * correction + tl.sum(probability, 1)
        accumulator *= correction[:, None]
        if FP8_MMA:
            accumulator = tl.dot(probability.to(tl.float8e4nv), nv, accumulator)
        else:
            accumulator = tl.dot(probability.to(tl.bfloat16), nv, accumulator)
        maximum = new_maximum
    if SPLITS == 1:
        value = accumulator / normalizer[:, None] * tl.load(VSCALE)
        value = value.to(tl.bfloat16).to(tl.float32)
        norm = tl.rsqrt(tl.sum(value * value, 1) / D + 1.e-5)
        gates = tl.load(QKV + (b * L + qi[:, None]) * STRIDE + (HQ + 2 * HKV + qhead[:, None]) * D + dims[None, :], qi[:, None] < L, 0.).to(tl.float32)
        value = value * norm[:, None] / (1. + tl.exp(-gates))
        tl.store(OUT + ((b * L + qi[:, None]) * HQ + qhead[:, None]) * D + dims[None, :], value, qi[:, None] < L)
    else:
        offset = ((b * HKV + h) * SPLITS + split) * BM + rows
        tl.store(PMAX + offset, maximum)
        tl.store(PSUM + offset, normalizer)
        tl.store(PART + offset[:, None] * D + dims[None, :], accumulator)


VERIFY_TILE_CONFIG=(16,128,512,4,2)
_verify_tile_previous=kernel_fn


def kernel_fn(data):
    cfg=data['config'];batch=cfg['batch'];length=cfg['q_len']
    if length!=8 or not cfg['window'] or batch*cfg['num_kv_heads']>8:
        return _verify_tile_previous(data)
    hq=cfg['num_q_heads'];hkv=cfg['num_kv_heads'];d=cfg['head_dim']
    tile,block_n,target,warps,stages=VERIFY_TILE_CONFIG
    rows=max(16,triton.next_power_of_2(length*(hq//hkv)))
    tile=min(tile,rows)
    tiles=triton.cdiv(rows,tile)
    splits=min(128,max(1,triton.next_power_of_2(triton.cdiv(target,batch*hkv*tiles))))
    if cfg['window']:
        splits=min(32,splits)
    qkv=data['qkv'].view(batch*length,-1)
    cs=_cos_sin(cfg['rope_theta'],d,qkv.device) if cfg['rope_theta'] else qkv
    partial=torch.empty((batch,hkv,splits,rows,d),device=qkv.device,dtype=torch.float32)
    maxima=torch.empty((batch,hkv,splits,rows),device=qkv.device,dtype=torch.float32)
    sums=torch.empty_like(maxima)
    output=torch.empty((batch,length,hq*d),device=qkv.device,dtype=torch.bfloat16)
    _verify_tile_partials[(batch*hkv*splits,tiles)](qkv,data['k_cache'],data['v_cache'],
        data['page_table'],data['seq_lens'],data['k_scale'],partial,maxima,sums,
        data['positions'],cs,data['cache_loc'],data['v_scale'],output,
        length,hq,hkv,d,cfg['page_size'],data['page_table'].stride(0),
        cfg['window'],cfg['sm_scale']*cfg['qk_scale_factor'],splits,rows,block_n,True,
        qkv.stride(0),bool(cfg['rope_theta']),data['k_cache'].numel()//(hkv*d),tile,
        num_warps=warps,num_stages=stages)
    if splits>1:
        _fused_finish[(batch*length*hq,)](partial,maxima,sums,qkv,data['v_scale'],output,
            length,hq,hkv,d,qkv.stride(0),splits,rows,triton.next_power_of_2(splits),num_warps=4)
    return output

import functools
import hashlib
from pathlib import Path
import tempfile
from sglang.kernels.jit.utils import load_jit

_NATIVE_WGMMA_SOURCE = '#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <cuda.h>\n#include <cuda_fp8.h>\n#include <cmath>\n#include <type_traits>\n\nnamespace sglang {\n// Paired cache reads with independent per-head matrix products.\n// Both matrix products retain FP32 accumulators and visit every causal key.\n__device__ __forceinline__ int openk_head_addr(int row, int word) {\n  return row * 16 + (word ^ (((row >> 1) & 3) * 4));\n}\n__device__ __forceinline__ int openk_head_vaddr(int dim, int word) {\n  const int swizzle = (((dim >> 1) & 3) * 4) ^ (((dim >> 4) & 1) * 2)\n                      ^ (((dim >> 5) & 1) * 8);\n  return dim * 16 + (word ^ swizzle);\n}\n__device__ __forceinline__ unsigned long long openk_head_desc(const unsigned* ptr) {\n  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));\n  return (2ull << 62) | (32ull << 32) | ((addr & 0x3ffffu) >> 4);\n}\n__device__ __forceinline__ void openk_head_copy(unsigned* dst,\n                                            const unsigned char* src, bool valid) {\n  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"\n               :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");\n}\n__device__ __forceinline__ void openk_head_ss(float* c, unsigned long long a, unsigned long long b) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "\n               "{%0,%1,%2,%3}, %4, %5, 1, 1, 1;"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "l"(a), "l"(b) : "memory");\n}\n__device__ __forceinline__ void openk_head_rs(float* c, const unsigned* a, unsigned long long b) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "\n               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");\n}\n__device__ __forceinline__ void openk_head_wait() {\n  asm volatile("wgmma.commit_group.sync.aligned;\\n"\n               "wgmma.wait_group.sync.aligned 0;" ::: "memory");\n}\n// Shift the second head by one shared-memory bank inside each 16-word row.\n// The paired global-read transpose otherwise sends two lanes to each bank.\n__device__ __forceinline__ int openk_pair_vaddr(int head, int dim, int word) {\n  return openk_head_vaddr(dim, word) ^ head;\n}\n\ntemplate<int PageSize>\n__global__ __launch_bounds__(128) void openk_dense_wgmma_attn(\n    const unsigned char* __restrict__ q, const unsigned char* __restrict__ k,\n    const unsigned char* __restrict__ v, const int* __restrict__ pages,\n    const int* __restrict__ seqlens, const float* __restrict__ kscale,\n    float* __restrict__ partial, float* __restrict__ maxima, float* __restrict__ sums,\n    int splits, int chunk, int page_stride, float scale) {\n  const int batch = blockIdx.y, split = blockIdx.x;\n  const int total = seqlens[batch] + 1;\n  const int first = split * chunk, finish = min(first + chunk, total);\n  if (first >= total) return;\n  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;\n  const int row = lane / 4, col = lane % 4;\n  __shared__ __align__(512) unsigned sk[2 * 2 * 64 * 16], sv[2 * 64 * 16];\n  __shared__ __align__(512) unsigned sp[2 * 8 * 16], sq[2 * 8 * 16];\n  __shared__ float block_max[2][4 * 8], block_sum[2][4 * 8];\n  if (tid < 64) {\n    const int kvhead = tid / 32, query = (tid % 32) / 4, dim = (tid % 4) * 16;\n    const int qoffset = (batch * 16 + kvhead * 8 + query) * 64 + dim;\n    openk_head_copy(sq + kvhead * 8 * 16 + openk_head_addr(query, dim / 4), q + qoffset, true);\n  }\n  asm volatile("cp.async.commit_group;" ::: "memory");\n  float maximum[2][2], normalizer[2][2] = {}, accum[2][4] = {};\n  #pragma unroll\n  for (int kvhead = 0; kvhead < 2; ++kvhead)\n    #pragma unroll\n    for (int h = 0; h < 2; ++h) maximum[kvhead][h] = -INFINITY;\n  scale *= kscale[0] * 1.4426950408889634f;\n  uint4 gathered[4];\n  // Read both adjacent KV heads together. Matrix products remain independent\n  // m64n8 operations, avoiding cross-head padding and unused output channels.\n  const auto prefetch = [&](int start, int slot) {\n    #pragma unroll\n    for (int tile = 0; tile < 4; ++tile) {\n      const int key = tid / 8 + tile * 16, token = start + key;\n      const int kvhead = (tid % 8) / 4, dim = (tid % 4) * 16;\n      const bool valid = token < finish;\n      int physical = 0;\n      if (valid) physical = pages[batch * page_stride + token / PageSize] * PageSize\n                            + token % PageSize;\n      const size_t offset = size_t(physical) * 128 + kvhead * 64 + dim;\n      openk_head_copy(sk + (slot * 2 + kvhead) * 64 * 16\n                        + openk_head_addr(key, dim / 4), k + offset, valid);\n      gathered[tile] = valid ? *(const uint4*)(v + offset) : make_uint4(0,0,0,0);\n    }\n    asm volatile("cp.async.commit_group;" ::: "memory");\n  };\n  prefetch(first, 0);\n  int slot = 0;\n  for (int start = first; start < finish; start += 64, slot ^= 1) {\n    #pragma unroll\n    for (int tile = 0; tile < 4; ++tile) {\n      const int r = lane / 8, kvhead = (lane / 4) % 2, base = (lane % 4) * 16;\n      #pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        unsigned word = reinterpret_cast<unsigned*>(&gathered[tile])[j];\n        unsigned other = __shfl_xor_sync(0xffffffff, word, 8);\n        word = __byte_perm(word, other, (r & 1) ? 0x3726 : 0x5140);\n        other = __shfl_xor_sync(0xffffffff, word, 16);\n        word = __byte_perm(word, other, (r & 2) ? 0x3276 : 0x5410);\n        const int dim = base + j * 4 + (r & 1) * 2 + (r >> 1);\n        sv[kvhead * 64 * 16 + openk_pair_vaddr(kvhead, dim, warp + tile * 4)] = word;\n      }\n    }\n    asm volatile("cp.async.wait_group 0;" ::: "memory");\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    __syncthreads();\n    if (start + 64 < finish) prefetch(start + 64, slot ^ 1);\n\n    float scores[2][4] = {};\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead)\n      #pragma unroll\n      for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(scores[kvhead][i]) :: "memory");\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead)\n      #pragma unroll\n      for (int kk = 0; kk < 2; ++kk)\n        openk_head_ss(scores[kvhead],\n                      openk_head_desc(sk + (slot * 2 + kvhead) * 64 * 16 + kk * 8),\n                      openk_head_desc(sq + kvhead * 8 * 16 + kk * 8));\n    openk_head_wait();\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead)\n      #pragma unroll\n      for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(scores[kvhead][i]) :: "memory");\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        float mx = -INFINITY;\n        #pragma unroll\n        for (int r = 0; r < 2; ++r) {\n          const int i = h + r * 2;\n          const int key = start + warp * 16 + row + r * 8;\n          scores[kvhead][i] = key < finish ? scores[kvhead][i] * scale : -INFINITY;\n          mx = fmaxf(mx, scores[kvhead][i]);\n        }\n        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));\n        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));\n        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));\n        const int query = col * 2 + h;\n        if (row == 0) block_max[kvhead][warp * 8 + query] = mx;\n      }\n    }\n    __syncthreads();\n    float correction[2][2];\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int query = col * 2 + h;\n        float mx = maximum[kvhead][h];\n        #pragma unroll\n        for (int w = 0; w < 4; ++w) mx = fmaxf(mx, block_max[kvhead][w * 8 + query]);\n        const float safe_maximum = mx == -INFINITY ? 0.f : mx;\n        correction[kvhead][h] = exp2f(maximum[kvhead][h] - safe_maximum);\n        maximum[kvhead][h] = mx;\n        float sum = 0.f;\n        #pragma unroll\n        for (int r = 0; r < 2; ++r) {\n          const int i = h + r * 2;\n          accum[kvhead][i] *= correction[kvhead][h];\n          const float prob = exp2f(scores[kvhead][i] - safe_maximum + 8.f);\n          sum += prob;\n          unsigned packed = __nv_cvt_float_to_fp8(prob, __NV_SATFINITE, __NV_E4M3);\n          packed |= __shfl_xor_sync(0xffffffff, packed, 4) << 8;\n          packed |= __shfl_xor_sync(0xffffffff, packed, 8) << 16;\n          const int key = warp * 16 + row + r * 8;\n          if ((row & 3) == 0)\n            sp[kvhead * 8 * 16 + openk_head_addr(query, key / 4)] = packed;\n        }\n        sum += __shfl_xor_sync(0xffffffff, sum, 4);\n        sum += __shfl_xor_sync(0xffffffff, sum, 8);\n        sum += __shfl_xor_sync(0xffffffff, sum, 16);\n        if (row == 0) block_sum[kvhead][warp * 8 + query] = sum;\n      }\n    }\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    __syncthreads();\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int query = col * 2 + h;\n        normalizer[kvhead][h] *= correction[kvhead][h];\n        #pragma unroll\n        for (int w = 0; w < 4; ++w) normalizer[kvhead][h] += block_sum[kvhead][w * 8 + query];\n      }\n    }\n    unsigned va[2][2][4];\n    const int dim = warp * 16 + row;\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int kk = 0; kk < 2; ++kk) {\n        const unsigned* source = sv + kvhead * 64 * 16;\n        va[kvhead][kk][0] = source[openk_pair_vaddr(kvhead, dim, kk * 8 + col)];\n        va[kvhead][kk][1] = source[openk_pair_vaddr(kvhead, dim + 8, kk * 8 + col)];\n        va[kvhead][kk][2] = source[openk_pair_vaddr(kvhead, dim, kk * 8 + col + 4)];\n        va[kvhead][kk][3] = source[openk_pair_vaddr(kvhead, dim + 8, kk * 8 + col + 4)];\n        #pragma unroll\n        for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(va[kvhead][kk][i]) :: "memory");\n      }\n      #pragma unroll\n      for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(accum[kvhead][i]) :: "memory");\n    }\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead)\n      #pragma unroll\n      for (int kk = 0; kk < 2; ++kk)\n        openk_head_rs(accum[kvhead], va[kvhead][kk],\n                      openk_head_desc(sp + kvhead * 8 * 16 + kk * 8));\n    openk_head_wait();\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int kk = 0; kk < 2; ++kk)\n        #pragma unroll\n        for (int i = 0; i < 4; ++i) asm volatile("" :: "r"(va[kvhead][kk][i]) : "memory");\n      #pragma unroll\n      for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(accum[kvhead][i]) :: "memory");\n    }\n    __syncthreads();\n  }\n  #pragma unroll\n  for (int kvhead = 0; kvhead < 2; ++kvhead) {\n    #pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int query = col * 2 + h;\n      const int offset = ((batch * 2 + kvhead) * splits + split) * 8 + query;\n      if (warp == 0 && row == 0) { maxima[offset] = maximum[kvhead][h]; sums[offset] = normalizer[kvhead][h]; }\n      #pragma unroll\n      for (int r = 0; r < 2; ++r) {\n        const int i = h + r * 2;\n        partial[offset * 64 + warp * 16 + row + r * 8] = accum[kvhead][i];\n      }\n    }\n  }\n}\nvoid dense_wgmma_attention(tvm::ffi::TensorView q, tvm::ffi::TensorView k,\n    tvm::ffi::TensorView v, tvm::ffi::TensorView pages, tvm::ffi::TensorView seq,\n    tvm::ffi::TensorView ks, tvm::ffi::TensorView partial, tvm::ffi::TensorView maxima,\n    tvm::ffi::TensorView sums, int64_t batch, int64_t splits, int64_t chunk,\n    int64_t page_size, int64_t page_stride, double scale) {\n  auto stream = host::LaunchKernel::resolve_device(q.device());\n  const auto launch = [&](auto page_tag) {\n    openk_dense_wgmma_attn<decltype(page_tag)::value><<<dim3(splits, batch), 128, 0, stream>>>(\n        static_cast<const unsigned char*>(q.data_ptr()),\n        static_cast<const unsigned char*>(k.data_ptr()),\n        static_cast<const unsigned char*>(v.data_ptr()),\n        static_cast<const int*>(pages.data_ptr()), static_cast<const int*>(seq.data_ptr()),\n        static_cast<const float*>(ks.data_ptr()), static_cast<float*>(partial.data_ptr()),\n        static_cast<float*>(maxima.data_ptr()), static_cast<float*>(sums.data_ptr()),\n        splits, chunk, page_stride, scale);\n  };\n  if (page_size == 1) launch(std::integral_constant<int, 1>{});\n  else launch(std::integral_constant<int, 64>{});\n  host::RuntimeDeviceCheck(cudaGetLastError());\n}\n}\n'

@functools.lru_cache(None)
def _load_native_head():
    digest = hashlib.sha256(_NATIVE_WGMMA_SOURCE.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ('openk_native_head_pipe_' + digest + '.cuh')
    source.write_text(_NATIVE_WGMMA_SOURCE)
    return load_jit('openk_native_head_pipe', digest, cuda_files=[str(source)],
                    cuda_wrappers=[('run', 'dense_wgmma_attention')],
                    extra_cuda_cflags=['-O3', '-ftz=false'])


@triton.jit
def _native_head_reduce(PART, PMAX, PSUM, QKV, VSCALE, SEQ, OUT,
                          STRIDE: tl.constexpr, SPLITS: tl.constexpr,
                          BS: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    token, head = row // 16, row % 16
    batch = token
    h, inner = head // 8, head % 8
    active = tl.cdiv(tl.load(SEQ + batch) + 1, CHUNK)
    split, dim = tl.arange(0, BS), tl.arange(0, 64)
    offset = ((batch * 2 + h) * SPLITS + split) * 8 + inner
    maximum = tl.load(PMAX + offset, split < active, -float('inf'))
    sums = tl.load(PSUM + offset, split < active, 0.)
    shift = tl.exp2(maximum - tl.max(maximum, 0))
    denominator = tl.sum(sums * shift, 0)
    part = tl.load(PART + offset[:, None] * 64 + dim[None, :], split[:, None] < active, 0.)
    value = tl.sum(part * shift[:, None], 0) / denominator * tl.load(VSCALE)
    value = value.to(tl.bfloat16).to(tl.float32)
    norm = tl.rsqrt(tl.sum(value * value, 0) / 64 + 1.e-5)
    gate = tl.load(QKV + token * STRIDE + (20 + head) * 64 + dim).to(tl.float32)
    tl.store(OUT + row * 64 + dim, value * norm / (1. + tl.exp(-gate)))


_native_head_previous = kernel_fn


def kernel_fn(data):
    cfg = data['config']
    if (cfg['q_len'] != 1 or cfg['window'] or cfg['batch'] <= 1 or cfg['num_q_heads'] != 16
            or cfg['num_kv_heads'] != 2 or cfg['head_dim'] != 64
            or cfg['page_size'] not in (1, 64)):
        return _native_head_previous(data)
    batch = cfg['batch']
    capacity = data['page_table'].shape[1] * cfg['page_size']
    chunk = max(2048 if batch >= 32 else 1024, triton.cdiv(capacity, 128 * 64) * 64)
    q = preprocess(data, FP8, False)
    splits = triton.cdiv(capacity, chunk)
    partial = torch.empty((batch, 2, splits, 8, 64), dtype=torch.float32, device=q.device)
    maxima = torch.empty((batch, 2, splits, 8), dtype=torch.float32, device=q.device)
    sums = torch.empty_like(maxima)
    out = torch.empty((batch, 1, 1024), dtype=torch.bfloat16, device=q.device)
    _load_native_head().run(q, data['k_cache'], data['v_cache'], data['page_table'],
        data['seq_lens'], data['k_scale'], partial, maxima, sums, batch, splits, chunk,
        cfg['page_size'], data['page_table'].stride(0), cfg['sm_scale'] * cfg['qk_scale_factor'])
    qkv = data['qkv'].view(batch, -1)
    _native_head_reduce[(batch * 16,)](partial, maxima, sums, qkv, data['v_scale'],
        data['seq_lens'], out, qkv.stride(0), splits, triton.next_power_of_2(splits), chunk,
        num_warps=4)
    return out

# Experimental raw-value matrix-load path.
_NATIVE_WGMMA_SOURCE = '#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <cuda.h>\n#define openk_dense_wgmma_attn openk_matrix_load_attn\n#include <cuda_fp8.h>\n#include <cmath>\n#include <type_traits>\n\nnamespace sglang {\n// Paired cache reads with independent per-head matrix products.\n// Both matrix products retain FP32 accumulators and visit every causal key.\n__device__ __forceinline__ int openk_head_addr(int row, int word) {\n  return row * 16 + (word ^ (((row >> 1) & 3) * 4));\n}\n__device__ __forceinline__ int openk_head_vaddr(int dim, int word) {\n  const int swizzle = (((dim >> 1) & 3) * 4) ^ (((dim >> 4) & 1) * 2)\n                      ^ (((dim >> 5) & 1) * 8);\n  return dim * 16 + (word ^ swizzle);\n}\n__device__ __forceinline__ unsigned long long openk_head_desc(const unsigned* ptr) {\n  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));\n  return (2ull << 62) | (32ull << 32) | ((addr & 0x3ffffu) >> 4);\n}\n__device__ __forceinline__ void openk_head_copy(unsigned* dst,\n                                            const unsigned char* src, bool valid) {\n  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"\n               :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");\n}\n__device__ __forceinline__ void openk_head_ss(float* c, unsigned long long a, unsigned long long b) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "\n               "{%0,%1,%2,%3}, %4, %5, 1, 1, 1;"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "l"(a), "l"(b) : "memory");\n}\n__device__ __forceinline__ void openk_head_rs(float* c, const unsigned* a, unsigned long long b) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "\n               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");\n}\n__device__ __forceinline__ void openk_head_wait() {\n  asm volatile("wgmma.commit_group.sync.aligned;\\n"\n               "wgmma.wait_group.sync.aligned 0;" ::: "memory");\n}\n// Shift the second head by one shared-memory bank inside each 16-word row.\n// The paired global-read transpose otherwise sends two lanes to each bank.\n__device__ __forceinline__ int openk_pair_vaddr(int head, int dim, int word) {\n  return openk_head_vaddr(dim, word) ^ head;\n}\n\n// Each 16-byte copy stays contiguous. Eight consecutive key rows select\n// distinct 16-byte shared-memory bank groups for the matrix-load rows.\n__device__ __forceinline__ int openk_raw_vaddr(int key, int head, int word) {\n  return key * 32 + ((head * 16 + word) ^ ((key & 7) * 4));\n}\n__device__ __forceinline__ void openk_value_matrix_load(\n    unsigned* out, const unsigned* raw, int head, int kk, int lane, int warp) {\n  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(\n      raw + openk_raw_vaddr(kk * 32 + lane, head, warp * 4)));\n  unsigned x[4];\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"\n               : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])\n               : "r"(address) : "memory");\n  // Matrix-load bytes are [key0/dim0, key0/dim1, key1/dim0, key1/dim1].\n  // Exchange neighboring key pairs and keep one dimension in each lane.\n  #pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const unsigned other = __shfl_xor_sync(0xffffffff, x[j], 1);\n    x[j] = __byte_perm(x[j], other, (lane & 1) ? 0x3175 : 0x6420);\n  }\n  // Exchange the high dimension bit in the lane with the low key-tile bit\n  // in the register number. The final shuffle only permutes lane ownership.\n  const int source_lane = ((lane & 2) << 3) | ((lane & 24) >> 1)\n                          | ((lane & 1) << 1) | ((lane & 4) >> 2);\n  #pragma unroll\n  for (int j = 0; j < 4; j += 2) {\n    const unsigned send = (lane & 16) ? x[j] : x[j + 1];\n    const unsigned other = __shfl_xor_sync(0xffffffff, send, 16);\n    const unsigned lo = (lane & 16) ? other : x[j];\n    const unsigned hi = (lane & 16) ? x[j + 1] : other;\n    out[j] = __shfl_sync(0xffffffff, lo, source_lane);\n    out[j + 1] = __shfl_sync(0xffffffff, hi, source_lane);\n  }\n}\n\ntemplate<int PageSize>\n__global__ __launch_bounds__(128) void openk_dense_wgmma_attn(\n    const unsigned char* __restrict__ q, const unsigned char* __restrict__ k,\n    const unsigned char* __restrict__ v, const int* __restrict__ pages,\n    const int* __restrict__ seqlens, const float* __restrict__ kscale,\n    float* __restrict__ partial, float* __restrict__ maxima, float* __restrict__ sums,\n    int splits, int chunk, int page_stride, float scale) {\n  const int batch = blockIdx.y, split = blockIdx.x;\n  const int total = seqlens[batch] + 1;\n  const int first = split * chunk, finish = min(first + chunk, total);\n  if (first >= total) return;\n  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;\n  const int row = lane / 4, col = lane % 4;\n  __shared__ __align__(512) unsigned sk[2 * 2 * 64 * 16], sv[2 * 2 * 64 * 16];\n  __shared__ __align__(512) unsigned sp[2 * 8 * 16], sq[2 * 8 * 16];\n  __shared__ float block_max[2][4 * 8], block_sum[2][4 * 8];\n  if (tid < 64) {\n    const int kvhead = tid / 32, query = (tid % 32) / 4, dim = (tid % 4) * 16;\n    const int qoffset = (batch * 16 + kvhead * 8 + query) * 64 + dim;\n    openk_head_copy(sq + kvhead * 8 * 16 + openk_head_addr(query, dim / 4), q + qoffset, true);\n  }\n  asm volatile("cp.async.commit_group;" ::: "memory");\n  float maximum[2][2], normalizer[2][2] = {}, accum[2][4] = {};\n  #pragma unroll\n  for (int kvhead = 0; kvhead < 2; ++kvhead)\n    #pragma unroll\n    for (int h = 0; h < 2; ++h) maximum[kvhead][h] = -INFINITY;\n  scale *= kscale[0] * 1.4426950408889634f;\n  // Read both adjacent KV heads together. Matrix products remain independent\n  // m64n8 operations, avoiding cross-head padding and unused output channels.\n  const auto prefetch = [&](int start, int slot) {\n    #pragma unroll\n    for (int tile = 0; tile < 4; ++tile) {\n      const int key = tid / 8 + tile * 16, token = start + key;\n      const int kvhead = (tid % 8) / 4, dim = (tid % 4) * 16;\n      const bool valid = token < finish;\n      int physical = 0;\n      if (valid) physical = pages[batch * page_stride + token / PageSize] * PageSize\n                            + token % PageSize;\n      const size_t offset = size_t(physical) * 128 + kvhead * 64 + dim;\n      openk_head_copy(sk + (slot * 2 + kvhead) * 64 * 16\n                        + openk_head_addr(key, dim / 4), k + offset, valid);\n      openk_head_copy(sv + slot * 2 * 64 * 16\n                            + openk_raw_vaddr(key, kvhead, dim / 4), v + offset, valid);\n    }\n    asm volatile("cp.async.commit_group;" ::: "memory");\n  };\n  prefetch(first, 0);\n  int slot = 0;\n  for (int start = first; start < finish; start += 64, slot ^= 1) {\n    // Wait and join all raw-value writers before matrix loads. The alternate\n    // stage is refilled only after the preceding iteration\'s matrix retirement.\n    asm volatile("cp.async.wait_group 0;" ::: "memory");\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    __syncthreads();\n    if (start + 64 < finish) prefetch(start + 64, slot ^ 1);\n\n    float scores[2][4] = {};\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead)\n      #pragma unroll\n      for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(scores[kvhead][i]) :: "memory");\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead)\n      #pragma unroll\n      for (int kk = 0; kk < 2; ++kk)\n        openk_head_ss(scores[kvhead],\n                      openk_head_desc(sk + (slot * 2 + kvhead) * 64 * 16 + kk * 8),\n                      openk_head_desc(sq + kvhead * 8 * 16 + kk * 8));\n    openk_head_wait();\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead)\n      #pragma unroll\n      for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(scores[kvhead][i]) :: "memory");\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        float mx = -INFINITY;\n        #pragma unroll\n        for (int r = 0; r < 2; ++r) {\n          const int i = h + r * 2;\n          const int key = start + warp * 16 + row + r * 8;\n          scores[kvhead][i] = key < finish ? scores[kvhead][i] * scale : -INFINITY;\n          mx = fmaxf(mx, scores[kvhead][i]);\n        }\n        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));\n        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));\n        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));\n        const int query = col * 2 + h;\n        if (row == 0) block_max[kvhead][warp * 8 + query] = mx;\n      }\n    }\n    __syncthreads();\n    float correction[2][2];\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int query = col * 2 + h;\n        float mx = maximum[kvhead][h];\n        #pragma unroll\n        for (int w = 0; w < 4; ++w) mx = fmaxf(mx, block_max[kvhead][w * 8 + query]);\n        const float safe_maximum = mx == -INFINITY ? 0.f : mx;\n        correction[kvhead][h] = exp2f(maximum[kvhead][h] - safe_maximum);\n        maximum[kvhead][h] = mx;\n        float sum = 0.f;\n        #pragma unroll\n        for (int r = 0; r < 2; ++r) {\n          const int i = h + r * 2;\n          accum[kvhead][i] *= correction[kvhead][h];\n          const float prob = exp2f(scores[kvhead][i] - safe_maximum + 8.f);\n          sum += prob;\n          unsigned packed = __nv_cvt_float_to_fp8(prob, __NV_SATFINITE, __NV_E4M3);\n          packed |= __shfl_xor_sync(0xffffffff, packed, 4) << 8;\n          packed |= __shfl_xor_sync(0xffffffff, packed, 8) << 16;\n          const int key = warp * 16 + row + r * 8;\n          if ((row & 3) == 0)\n            sp[kvhead * 8 * 16 + openk_head_addr(query, key / 4)] = packed;\n        }\n        sum += __shfl_xor_sync(0xffffffff, sum, 4);\n        sum += __shfl_xor_sync(0xffffffff, sum, 8);\n        sum += __shfl_xor_sync(0xffffffff, sum, 16);\n        if (row == 0) block_sum[kvhead][warp * 8 + query] = sum;\n      }\n    }\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    __syncthreads();\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int query = col * 2 + h;\n        normalizer[kvhead][h] *= correction[kvhead][h];\n        #pragma unroll\n        for (int w = 0; w < 4; ++w) normalizer[kvhead][h] += block_sum[kvhead][w * 8 + query];\n      }\n    }\n    unsigned va[2][2][4];\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int kk = 0; kk < 2; ++kk) {\n        openk_value_matrix_load(va[kvhead][kk],\n            sv + slot * 2 * 64 * 16, kvhead, kk, lane, warp);\n        #pragma unroll\n        for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(va[kvhead][kk][i]) :: "memory");\n      }\n      #pragma unroll\n      for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(accum[kvhead][i]) :: "memory");\n    }\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead)\n      #pragma unroll\n      for (int kk = 0; kk < 2; ++kk)\n        openk_head_rs(accum[kvhead], va[kvhead][kk],\n                      openk_head_desc(sp + kvhead * 8 * 16 + kk * 8));\n    openk_head_wait();\n    #pragma unroll\n    for (int kvhead = 0; kvhead < 2; ++kvhead) {\n      #pragma unroll\n      for (int kk = 0; kk < 2; ++kk)\n        #pragma unroll\n        for (int i = 0; i < 4; ++i) asm volatile("" :: "r"(va[kvhead][kk][i]) : "memory");\n      #pragma unroll\n      for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(accum[kvhead][i]) :: "memory");\n    }\n    __syncthreads();\n  }\n  #pragma unroll\n  for (int kvhead = 0; kvhead < 2; ++kvhead) {\n    #pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int query = col * 2 + h;\n      const int offset = ((batch * 2 + kvhead) * splits + split) * 8 + query;\n      if (warp == 0 && row == 0) { maxima[offset] = maximum[kvhead][h]; sums[offset] = normalizer[kvhead][h]; }\n      #pragma unroll\n      for (int r = 0; r < 2; ++r) {\n        const int i = h + r * 2;\n        partial[offset * 64 + warp * 16 + row + r * 8] = accum[kvhead][i];\n      }\n    }\n  }\n}\nvoid dense_wgmma_attention(tvm::ffi::TensorView q, tvm::ffi::TensorView k,\n    tvm::ffi::TensorView v, tvm::ffi::TensorView pages, tvm::ffi::TensorView seq,\n    tvm::ffi::TensorView ks, tvm::ffi::TensorView partial, tvm::ffi::TensorView maxima,\n    tvm::ffi::TensorView sums, int64_t batch, int64_t splits, int64_t chunk,\n    int64_t page_size, int64_t page_stride, double scale) {\n  auto stream = host::LaunchKernel::resolve_device(q.device());\n  const auto launch = [&](auto page_tag) {\n    openk_dense_wgmma_attn<decltype(page_tag)::value><<<dim3(splits, batch), 128, 0, stream>>>(\n        static_cast<const unsigned char*>(q.data_ptr()),\n        static_cast<const unsigned char*>(k.data_ptr()),\n        static_cast<const unsigned char*>(v.data_ptr()),\n        static_cast<const int*>(pages.data_ptr()), static_cast<const int*>(seq.data_ptr()),\n        static_cast<const float*>(ks.data_ptr()), static_cast<float*>(partial.data_ptr()),\n        static_cast<float*>(maxima.data_ptr()), static_cast<float*>(sums.data_ptr()),\n        splits, chunk, page_stride, scale);\n  };\n  if (page_size == 1) launch(std::integral_constant<int, 1>{});\n  else launch(std::integral_constant<int, 64>{});\n  host::RuntimeDeviceCheck(cudaGetLastError());\n}\n}\n'
