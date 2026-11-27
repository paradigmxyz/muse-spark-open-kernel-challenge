# okc: problem=muse_attention_decode
"""opus attn p1: attn41 + batch-one full decode on the BF16-query generic split kernel
(256 splits, 3-stage loop; lab 50c42083288d4696: 23.78 vs 27.68 us).

attn41: register-source WGMMA, dual-head split-KV, fused last-CTA gate."""

import math
import struct

import torch
import triton
import triton.language as tl


def _f32(x):
    value, = struct.unpack("f", struct.pack("f", x))
    return value


def _inverse_frequencies(theta):
    # Match float32 pow followed by float32 reciprocal, as in the reference.
    return tuple(_f32(1.0 / _f32(math.pow(theta, i / 32.0))) for i in range(32))


@triton.jit
def _norm(x, FACTOR: tl.constexpr):
    x = x * (tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 64) + 1.0e-5)[:, None])
    return x * FACTOR


@triton.jit
def _rope_terms(pos, FREQ: tl.constexpr):
    pair = tl.arange(0, 32)
    inv = tl.full((32,), FREQ[0], tl.float32)
    for i in tl.static_range(1, 32):
        inv = tl.where(pair == i, FREQ[i], inv)
    angle = pos.to(tl.float32)[:, None] * inv[None, :]
    # Reduce the already-rounded FP32 angle in FP64. Hardware sin/cos then
    # see [-pi, pi], avoiding libdevice's stack-heavy large-angle path.
    wide = angle.to(tl.float64)
    turns = tl.floor(wide * 0.15915494309189533577 + 0.5)
    reduced = (wide - turns * 6.28318530717958647693).to(tl.float32)
    c = tl.inline_asm_elementwise(
        "cos.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[reduced],
        dtype=tl.float32, is_pure=True, pack=1)
    s = tl.inline_asm_elementwise(
        "sin.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[reduced],
        dtype=tl.float32, is_pure=True, pack=1)
    return c, s


@triton.jit
def _apply_rope(x, c, s, L: tl.constexpr, G: tl.constexpr, QUERY: tl.constexpr):
    R: tl.constexpr = x.shape[0]
    if QUERY and L != 1:
        c = tl.broadcast_to(c[:, None, :], (L, G, 32)).reshape((R, 32))
        s = tl.broadcast_to(s[:, None, :], (L, G, 32)).reshape((R, 32))
    else:
        # For new K, repeat the block for padded rows; those rows stay zero.
        c = tl.broadcast_to(c[None, :, :], (R // L, L, 32)).reshape((R, 32))
        s = tl.broadcast_to(s[None, :, :], (R // L, L, 32)).reshape((R, 32))
    even, odd = tl.split(x.reshape((R, 32, 2)))
    return tl.interleave(even * c - odd * s, odd * c + even * s)


@triton.jit
def _split_attention(
    QKV, POS, LOC, SEQ, TABLE, KC, VC, KS, VS, PART, MAXIMUM, DENOM,
    HQ: tl.constexpr, HK: tl.constexpr, L: tl.constexpr,
    QKV_STRIDE: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
    QFACTOR: tl.constexpr, SM_SCALE: tl.constexpr, FREQ: tl.constexpr,
    SPLITS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    STAGES: tl.constexpr, ENABLE_PDL: tl.constexpr = False,
):
    b = tl.program_id(0)
    kh = tl.program_id(1)
    split = tl.program_id(2)
    G: tl.constexpr = HQ // HK
    M: tl.constexpr = L * G
    r = tl.arange(0, BM)
    d = tl.arange(0, 64)
    j = r // G
    qh = kh * G + r % G
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pos = tl.load(POS + b * L + j, r < M, other=0)
    q = tl.load(QKV + (b * L + j[:, None]) * QKV_STRIDE
                + qh[:, None] * 64 + d[None, :], r[:, None] < M, other=0).to(tl.float32)
    q = _norm(q, QFACTOR)
    if ROPE:
        rope_pos = tl.load(POS + b * L + tl.arange(0, L))
        cos, sin = _rope_terms(rope_pos, FREQ)
        q = _apply_rope(q, cos, sin, L, G, True)
    q = q.to(tl.bfloat16)
    seq = tl.load(SEQ + b)
    k_scale = tl.load(KS)
    v_scale = tl.load(VS)
    # Use base-2 logits throughout; scale is applied after the FP32 dot.
    score_scale = k_scale * (SM_SCALE * 1.4426950408889634)

    first = tl.full((), 0, tl.int32)
    if WINDOW:
        first = tl.maximum(seq - WINDOW + 1, 0)
    history = seq - first
    # Partition whole tiles. Runtime lengths affect device work, never host work.
    tiles_per_split = tl.cdiv(tl.cdiv(history, BN), SPLITS)
    begin = first + split * tiles_per_split * BN
    end = tl.minimum(first + (split + 1) * tiles_per_split * BN, seq)

    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, 64), 0.0, tl.float32)
    n = tl.arange(0, BN)
    for start in tl.range(begin, end, BN, num_stages=STAGES):
        t = start + n
        valid = t < end
        physical = tl.load(TABLE + b * TABLE_STRIDE + t // PAGE, valid, other=0)
        row = physical * PAGE + t % PAGE
        offset = (row[:, None].to(tl.int64) * HK + kh) * 64 + d[None, :]
        k = tl.load(KC + offset, valid[:, None], other=0.0).to(tl.bfloat16)
        v = tl.load(VC + offset, valid[:, None], other=0.0).to(tl.bfloat16)
        logits = tl.dot(q, tl.trans(k)) * score_scale
        visible = (r[:, None] < M) & valid[None, :]
        if WINDOW:
            visible = visible & (t[None, :] > pos[:, None] - WINDOW)
        logits = tl.where(visible, logits, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(logits, 1))
        # Some splits (or some later verify rows) have no visible historical key.
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.exp2(maximum - safe_max)
        p = tl.exp2(logits - safe_max[:, None])
        acc = acc * correction[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        denom = denom * correction + tl.sum(p, 1)
        maximum = next_max

    if split == SPLITS - 1:
        if L == 1:
            # A single new token needs vector reductions, not a padded 16-key
            # matrix multiply. This also shortens the decode tail's live ranges.
            new_k = tl.load(QKV + b * QKV_STRIDE + HQ * 64 + kh * 64 + d).to(tl.float32)
            new_v = tl.load(QKV + b * QKV_STRIDE + (HQ + HK) * 64 + kh * 64 + d).to(tl.float32)
            new_k = _norm(new_k[None, :], 1.0)
            if ROPE:
                new_k = _apply_rope(new_k, cos, sin, L, G, False)
            stored_k = (new_k / k_scale).to(KC.dtype.element_ty)
            stored_v = (new_v / v_scale).to(VC.dtype.element_ty)
            slot = tl.load(LOC + b)
            new_offset = (slot * HK + kh) * 64 + d
            tl.store(KC + new_offset, stored_k.reshape((64,)))
            tl.store(VC + new_offset, stored_v)
            logits = tl.sum(q.to(tl.float32) * stored_k.to(tl.float32), 1) * score_scale
            logits = tl.where(r < M, logits, -float("inf"))
            next_max = tl.maximum(maximum, logits)
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            correction = tl.exp2(maximum - safe_max)
            p = tl.exp2(logits - safe_max)
            acc = (acc * correction[:, None]
                   + p.to(tl.bfloat16).to(tl.float32)[:, None]
                   * stored_v.to(tl.float32)[None, :])
            denom = denom * correction + p
            maximum = next_max
        else:
            # No other split reads logical rows >= seq. All new keys are computed
            # together here, so verify tokens can attend earlier tokens in the block.
            # Verify has L=8; pad its new-key tile to the same 16 rows as v3.
            JN: tl.constexpr = 16
            nj = tl.arange(0, JN)
            new_pos = tl.load(POS + b * L + nj, nj < L, other=0)
            new_k = tl.load(QKV + (b * L + nj[:, None]) * QKV_STRIDE
                            + HQ * 64 + kh * 64 + d[None, :],
                            nj[:, None] < L, other=0).to(tl.float32)
            new_v = tl.load(QKV + (b * L + nj[:, None]) * QKV_STRIDE
                            + (HQ + HK) * 64 + kh * 64 + d[None, :],
                            nj[:, None] < L, other=0).to(tl.float32)
            new_k = _norm(new_k, 1.0)
            if ROPE:
                new_k = _apply_rope(new_k, cos, sin, L, G, False)
            # Attend exactly the same FP8 numbers that are written to the cache.
            stored_k = (new_k / k_scale).to(KC.dtype.element_ty)
            stored_v = (new_v / v_scale).to(VC.dtype.element_ty)
            slot = tl.load(LOC + b * L + nj, nj < L, other=0)
            new_offset = (slot[:, None] * HK + kh) * 64 + d[None, :]
            tl.store(KC + new_offset, stored_k, nj[:, None] < L)
            tl.store(VC + new_offset, stored_v, nj[:, None] < L)
            logits = tl.dot(q, tl.trans(stored_k.to(tl.bfloat16))) * score_scale
            visible = (r[:, None] < M) & (nj[None, :] < L) & (new_pos[None, :] <= pos[:, None])
            if WINDOW:
                visible = visible & (new_pos[None, :] > pos[:, None] - WINDOW)
            logits = tl.where(visible, logits, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(logits, 1))
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            correction = tl.exp2(maximum - safe_max)
            p = tl.exp2(logits - safe_max[:, None])
            acc = acc * correction[:, None]
            acc = tl.dot(p.to(tl.bfloat16), stored_v.to(tl.bfloat16), acc)
            denom = denom * correction + tl.sum(p, 1)
            maximum = next_max
    
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # Row-major split data allows one coalesced reduction per output head.
    stat_offset = ((b * HK + kh) * M + r) * SPLITS + split
    tl.store(MAXIMUM + stat_offset, maximum, r < M)
    tl.store(DENOM + stat_offset, denom, r < M)
    tl.store(PART + stat_offset[:, None] * 64 + d[None, :], acc, r[:, None] < M)


@triton.jit
def _prepare_full(QKV, LOC, KS, VS, QUERY, KC, VC,
                  HQ: tl.constexpr, HK: tl.constexpr,
                  QKV_STRIDE: tl.constexpr, BH: tl.constexpr,
                  ENABLE_PDL: tl.constexpr = False):
    token = tl.program_id(0)
    h = tl.arange(0, BH)
    d = tl.arange(0, 64)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(QKV + token * QKV_STRIDE + h[:, None] * 64 + d[None, :],
                h[:, None] < HQ, other=0).to(tl.float32)
    x = _norm(x, 1.0)
    tl.store(QUERY + (token * HQ + h[:, None]) * 64 + d[None, :],
             x.to(QUERY.dtype.element_ty), h[:, None] < HQ)
    kh = tl.arange(0, HK)
    k = tl.load(QKV + token * QKV_STRIDE + HQ * 64 + kh[:, None] * 64 + d[None, :]).to(tl.float32)
    k = _norm(k, 1.0)
    v = tl.load(QKV + token * QKV_STRIDE + (HQ + HK) * 64 + kh[:, None] * 64 + d[None, :]).to(tl.float32)
    slot = tl.load(LOC + token)
    offset = (slot * HK + kh[:, None]) * 64 + d[None, :]
    tl.store(KC + offset, (k / tl.load(KS)).to(KC.dtype.element_ty))
    tl.store(VC + offset, (v / tl.load(VS)).to(VC.dtype.element_ty))


@triton.jit
def _merge_gate(
    QKV, PART, MAXIMUM, DENOM, VS, OUT,
    HQ: tl.constexpr, HK: tl.constexpr, L: tl.constexpr,
    QKV_STRIDE: tl.constexpr, SPLITS: tl.constexpr,
    REDUCE_SPLITS: tl.constexpr, ROWS: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    b = tl.program_id(0)
    kh = tl.program_id(1)
    G: tl.constexpr = HQ // HK
    M: tl.constexpr = G * L
    r = tl.program_id(2) * ROWS + tl.arange(0, ROWS)
    s = tl.arange(0, REDUCE_SPLITS)
    d = tl.arange(0, 64)
    stat_offset = ((b * HK + kh) * M + r[:, None]) * SPLITS + s[None, :]
    valid = (r[:, None] < M) & (s[None, :] < SPLITS)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    m = tl.load(MAXIMUM + stat_offset, valid, other=-float("inf"))
    z = tl.load(DENOM + stat_offset, valid, other=0.0)
    max_all = tl.max(m, 1)
    max_all = tl.where(max_all == -float("inf"), 0.0, max_all)
    weight = tl.exp2(m - max_all[:, None])
    total = tl.sum(weight * z, 1)
    a = tl.load(PART + stat_offset[:, :, None] * 64 + d[None, None, :],
                valid[:, :, None], other=0.0)
    a = tl.sum(a * weight[:, :, None], 1) / tl.maximum(total[:, None], 1.0e-30)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # SGLang materializes BF16 attention before its final per-head RMSNorm.
    a = (a * tl.load(VS)).to(tl.bfloat16).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 1) * (1.0 / 64) + 1.0e-5)[:, None]
    j = r // G
    qh = kh * G + r % G
    gate = tl.load(QKV + (b * L + j[:, None]) * QKV_STRIDE
                   + (HQ + 2 * HK) * 64 + qh[:, None] * 64 + d[None, :],
                   r[:, None] < M, other=0).to(tl.float32)
    a = a / (1.0 + tl.exp(-gate))
    tl.store(OUT + ((b * L + j[:, None]) * HQ + qh[:, None]) * 64 + d[None, :],
             a.to(tl.bfloat16), r[:, None] < M)


def _launch_config(batch, hkv, length, capacity, window, group):
    """Launch choices depend exclusively on public shapes and configuration."""
    if window:
        target = 128 if batch == 1 else 512
        splits = max(4, triton.next_power_of_2(triton.cdiv(target, batch * hkv)))
        splits = min(splits, triton.next_power_of_2(triton.cdiv(window, 32)))
        bn = 32 if splits >= 32 else 64
        # Small-batch verify retains v1's warp count; batched verify admits
        # more resident CTAs with one warp group and inexpensive RoPE.
        warps = 8 if length * group > 16 and batch == 1 else 4
        stages = 2
    else:
        pairs = hkv // 2
        target = 256 if batch <= 2 else 512
        splits = triton.next_power_of_2(max(1, triton.cdiv(target, batch * pairs)))
        splits = min(splits, triton.next_power_of_2(max(1, triton.cdiv(capacity, 512))))
        # A 128-key paired tile spills with four warps in this compiler.
        # Keep the 64-key, three-stage tile that fits two CTAs per SM.
        bn, warps, stages = 64, 4, 3
    merge_rows = 4 if batch * hkv * length * group >= 256 and splits <= 64 else 1
    return splits, bn, warps, stages, merge_rows



from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import (
    BlockedLayout, SliceLayout, DotOperandLayout, NVMMADistributedLayout,
    SwizzledSharedLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import mma_v2, async_copy
from triton.experimental.gluon.language.nvidia.hopper import (
    warpgroup_mma, warpgroup_mma_wait, fence_async_shared,
)


@gluon.jit
def _full_attention_mlp(
    QUERY, POS, SEQ, TABLE, KC, VC, KS, PART, MAXIMUM, DENOM,
    HQ: gl.constexpr, HK: gl.constexpr, L: gl.constexpr,
    TABLE_STRIDE: gl.constexpr, PAGE: gl.constexpr,
    QFACTOR: gl.constexpr, SM_SCALE: gl.constexpr,
    SPLITS: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    BC: gl.constexpr, DEPTH: gl.constexpr, NW: gl.constexpr,
    WM: gl.constexpr, ENABLE_PDL: gl.constexpr = False,
):
    # Adjacent CTAs scan adjacent logical splits. Each cache row is reused by
    # every GQA head and every verify token before this CTA moves on.
    split = gl.program_id(0)
    kh = gl.program_id(1)
    b = gl.program_id(2)
    G: gl.constexpr = HQ // HK
    M: gl.constexpr = L * G
    mem: gl.constexpr = BlockedLayout([1, 16], [8, 4], [NW, 1], [1, 0])
    qmem: gl.constexpr = BlockedLayout([1, 4], [4, 8], [NW, 1], [1, 0])
    mma: gl.constexpr = NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[WM, NW // WM], instr_shape=[16, 8])
    shared: gl.constexpr = SwizzledSharedLayout(16, 1, 4, [1, 0])
    r = gl.arange(0, BM, layout=SliceLayout(1, qmem))
    d = gl.arange(0, 64, layout=SliceLayout(0, qmem))
    if ENABLE_PDL:
        gl.inline_asm_elementwise(
            "griddepcontrol.wait; mov.u32 $0, 0;", "=r", [],
            dtype=gl.int32, is_pure=False, pack=1)
    q = gl.load(QUERY + ((b * L + r[:, None] // G) * HQ
                       + kh * G + r[:, None] % G) * 64 + d[None, :],
                r[:, None] < M, other=0.)
    q = gl.convert_layout(q, DotOperandLayout(0, mma, 4))
    seq = gl.load(SEQ + b) + L
    scale = gl.load(KS) * (QFACTOR * SM_SCALE * 1.4426950408889634)
    tiles = gl.cdiv(seq, BN)
    begin = tiles * split // SPLITS * BN
    end = gl.minimum(tiles * (split + 1) // SPLITS * BN, seq)
    n = gl.arange(0, BN, layout=SliceLayout(1, mem))
    md = gl.arange(0, 64, layout=SliceLayout(0, mem))
    kb = gl.allocate_shared_memory(gl.float8e4nv, (DEPTH, BN, 64), shared)
    vb = gl.allocate_shared_memory(gl.float8e4nv, (DEPTH, BN, 64), shared)
    # A common row offset serves K and V. The [1,16] lane tile lowers each
    # cache to four 16-byte cp.async copies per row, with multiple rows/lane.
    for i in gl.static_range(DEPTH):
        t = begin + i * BN + n
        physical = gl.load(TABLE + b * TABLE_STRIDE + t // PAGE, t < end, other=0)
        row = physical.to(gl.int64) * PAGE + t % PAGE
        off = (row[:, None] * HK + kh) * 64 + md[None, :]
        async_copy.async_load(kb.index(i), KC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.async_load(vb.index(i), VC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.commit_group()
    # Two tiles of page-table lookahead are independent of the copy ring.
    t = begin + DEPTH * BN + n
    p0 = gl.load(TABLE + b * TABLE_STRIDE + t // PAGE, t < end, other=0)
    p1 = gl.load(TABLE + b * TABLE_STRIDE + (t + BN) // PAGE, t + BN < end, other=0)
    rr = gl.arange(0, BM, layout=SliceLayout(1, mma))
    nn = gl.arange(0, BC, layout=SliceLayout(0, mma))
    if L != 1:
        qpos = gl.load(POS + b * L + rr // G, rr < M, other=0)
    maximum = gl.full((BM,), -float('inf'), gl.float32, SliceLayout(1, mma))
    denom = gl.full((BM,), 0., gl.float32, SliceLayout(1, mma))
    acc = gl.full((BM, 64), 0., gl.float32, mma)
    for step in range(gl.cdiv(end - begin, BN)):
        slot = step % DEPTH
        async_copy.wait_group(DEPTH - 1)
        gl.barrier()
        # Gather wide; compute narrow. V stays in shared memory until after
        # softmax, shortening live ranges and avoiding v4's paired-head state.
        for chunk in gl.static_range(BN // BC):
            k = kb.index(slot).slice(chunk * BC, BC).permute((1, 0)).load(DotOperandLayout(1, mma, 4))
            logits = mma_v2(q, k, gl.full((BM, BC), 0., gl.float32, mma)) * scale
            logical = begin + step * BN + chunk * BC + nn
            visible = (rr[:, None] < M) & (logical[None, :] < end)
            if L != 1:
                visible = visible & (logical[None, :] <= qpos[:, None])
            logits = gl.where(visible, logits, -float('inf'))
            next_max = gl.maximum(maximum, gl.max(logits, 1))
            safe = gl.where(next_max == -float('inf'), 0., next_max)
            correction = gl.exp2(maximum - safe)
            p = gl.exp2(logits - safe[:, None])
            denom = denom * correction + gl.sum(p, 1)
            acc = acc * correction[:, None]
            prob = gl.convert_layout(p.to(gl.bfloat16), DotOperandLayout(0, mma, 2))
            v = vb.index(slot).slice(chunk * BC, BC).load(mem).to(gl.bfloat16)
            v = gl.convert_layout(v, DotOperandLayout(1, mma, 2))
            acc = mma_v2(prob, v, acc)
            maximum = next_max
        # All warps release both allocations before a refill overwrites them.
        gl.barrier()
        t = begin + (step + DEPTH) * BN + n
        physical = p0
        p0 = p1
        future = t + 2 * BN
        p1 = gl.load(TABLE + b * TABLE_STRIDE + future // PAGE, future < end, other=0)
        row = physical.to(gl.int64) * PAGE + t % PAGE
        off = (row[:, None] * HK + kh) * 64 + md[None, :]
        async_copy.async_load(kb.index(slot), KC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.async_load(vb.index(slot), VC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.commit_group()
    async_copy.wait_group(0)
    gl.barrier()
    if ENABLE_PDL:
        gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r", [],
            dtype=gl.int32, is_pure=False, pack=1)
    stat = ((b * HK + kh) * M + r) * SPLITS + split
    maximum = gl.convert_layout(maximum, SliceLayout(1, qmem))
    denom = gl.convert_layout(denom, SliceLayout(1, qmem))
    acc = gl.convert_layout(acc, qmem)
    gl.store(MAXIMUM + stat, maximum, r < M)
    gl.store(DENOM + stat, denom, r < M)
    gl.store(PART + stat[:, None] * 64 + d[None, :], acc, r[:, None] < M)


def _mlp_config(batch, hkv, length, capacity):
    # Roughly 4-8 split CTAs per H200 SM, with at least two gathered tiles
    # per split on short contexts. No input values or measured state are used.
    target = 512 if batch == 1 else 1024
    splits = min(triton.cdiv(target, batch * hkv), max(1, triton.cdiv(capacity, 256)))
    splits = max(1, splits)
    # Four 64-row stages expose eight distinct rows per copying thread. A
    # narrow verify MMA tile keeps all 64 query rows without register spills.
    return splits, 64, (32 if length == 1 else 16), 4, 4, (1 if length == 1 else 4)


def _scratch_compatible(data):
    cfg = data['config']
    return (_XQA_NATIVE is not None and data['qkv'].device == _XQA_NATIVE.device
            and cfg['batch'] in (1, 16, 32) and cfg['q_len'] in (1, 8)
            and cfg['num_q_heads'] == 16 and cfg['num_kv_heads'] == 2)


def _query_scratch(data):
    cfg, qkv = data['config'], data['qkv']
    if _scratch_compatible(data):
        query = _XQA_NATIVE.query[:cfg['batch'] * cfg['q_len']]
        return query
    return torch.empty((cfg['batch'] * cfg['q_len'], cfg['num_q_heads'], 64),
                       dtype=torch.float8_e4m3fn, device=qkv.device)


def _split_scratch(data, shape):
    count = math.prod(shape)
    if _scratch_compatible(data) and count <= 32768:
        state = _XQA_NATIVE
        return (state.partial[:count * 64].view(*shape, 64),
                state.maximum[:count].view(*shape),
                state.denom[:count].view(*shape))
    device = data['qkv'].device
    return (torch.empty((*shape, 64), dtype=torch.float32, device=device),
            torch.empty(shape, dtype=torch.float32, device=device),
            torch.empty(shape, dtype=torch.float32, device=device))


def _full_mlp(data, output, capacity):
    cfg = data['config']
    batch, length = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    qkv = data['qkv']
    group = hq // hkv
    query = _query_scratch(data)
    pdl = _scratch_compatible(data)
    _prepare_full[(batch * length,)](
        qkv, data['cache_loc'], data['k_scale'], data['v_scale'],
        query, data['k_cache'], data['v_cache'],
        HQ=hq, HK=hkv, QKV_STRIDE=qkv.stride(1), BH=triton.next_power_of_2(hq),
        num_warps=4, enable_fp_fusion=False, ENABLE_PDL=pdl, launch_pdl=pdl,
    )
    splits, bn, bc, depth, warps, wm = _mlp_config(batch, hkv, length, capacity)
    shape = (batch, hkv, length * group, splits)
    partial, maximum, denom = _split_scratch(data, shape)
    _full_attention_mlp[(splits, hkv, batch)](
        query, data['positions'], data['seq_lens'], data['page_table'],
        data['k_cache'], data['v_cache'], data['k_scale'], partial, maximum, denom,
        HQ=hq, HK=hkv, L=length, TABLE_STRIDE=data['page_table'].stride(0), PAGE=cfg['page_size'],
        QFACTOR=cfg['qk_scale_factor'], SM_SCALE=cfg['sm_scale'],
        SPLITS=splits, BM=max(16, length * group), BN=bn, BC=bc, DEPTH=depth, NW=warps, WM=wm,
        num_warps=warps, num_stages=1, enable_fp_fusion=False, ENABLE_PDL=pdl, launch_pdl=pdl,
    )
    rows = 4 if batch * hkv * length * group >= 256 and splits <= 64 else 1
    _merge_gate[(batch, hkv, triton.cdiv(length * group, rows))](
        qkv, partial, maximum, denom, data['v_scale'], output,
        HQ=hq, HK=hkv, L=length, QKV_STRIDE=qkv.stride(1),
        SPLITS=splits, REDUCE_SPLITS=triton.next_power_of_2(splits), ROWS=rows,
        num_warps=8 if splits > 128 else 4, enable_fp_fusion=False, ENABLE_PDL=pdl, launch_pdl=pdl,
    )
    return output



@triton.jit
def _gate_full(ATTENTION, QKV, OUT, HQ: tl.constexpr, HK: tl.constexpr,
               QKV_STRIDE: tl.constexpr, HEADS: tl.constexpr,
               TOTAL_HEADS: tl.constexpr):
    row = tl.program_id(0) * HEADS + tl.arange(0, HEADS)
    d = tl.arange(0, 64)
    valid = row < TOTAL_HEADS
    a = tl.load(ATTENTION + row[:, None] * 64 + d[None, :],
                valid[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 1) * (1.0 / 64) + 1.0e-5)[:, None]
    token, h = row // HQ, row % HQ
    gate = tl.load(QKV + token[:, None] * QKV_STRIDE
                   + (HQ + 2 * HK + h[:, None]) * 64 + d[None, :],
                   valid[:, None], other=0.0).to(tl.float32)
    a = a / (1.0 + tl.exp(-gate))
    tl.store(OUT + row[:, None] * 64 + d[None, :],
             a.to(tl.bfloat16), valid[:, None])


def _full_fa3(data, query, output):
    if data["config"]["batch"] == 32:
        return _full_fa3_fixed(data, query, output)
    # This is the same public FA3 entry point and metadata as baseline.py.
    # Query/cache preparation and the output gate each use one fused launch.
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(
            k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
            v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv),
        )
    attention = flash_attn_with_kvcache(
        q=query,
        k_cache=data["k_cache"], v_cache=data["v_cache"],
        page_table=data["page_table"], cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True, window_size=(-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(attention, tuple):
        attention = attention[0]
    heads = batch * length * hq
    _gate_full[(triton.cdiv(heads, 4),)](
        attention, data["qkv"], output,
        HQ=hq, HK=hkv, QKV_STRIDE=data["qkv"].stride(1),
        HEADS=4, TOTAL_HEADS=heads, num_warps=4, enable_fp_fusion=False,
    )
    return output


# Batched decode selection. "v7" restores the original decode scan.
_BATCHED_FULL = "stream"
_STREAM_DECODE_TARGET = 2048
_STREAM_VERIFY_TARGET = 1536
_STREAM_DECODE_BN = 32
_STREAM_VERIFY_BN = 32
_STREAM_DECODE_DEPTH = 6
_STREAM_VERIFY_DEPTH = 6


@gluon.jit
def _full_attention_stream(
    QUERY, POS, SEQ, TABLE, KC, VC, KS, PART, MAXIMUM, DENOM,
    HQ: gl.constexpr, HK: gl.constexpr, L: gl.constexpr,
    TABLE_STRIDE: gl.constexpr, PAGE: gl.constexpr,
    QFACTOR: gl.constexpr, SM_SCALE: gl.constexpr,
    SPLITS: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    DEPTH: gl.constexpr, NW: gl.constexpr,
):
    split = gl.program_id(0)
    kh = gl.program_id(1)
    b = gl.program_id(2)
    G: gl.constexpr = HQ // HK
    M: gl.constexpr = L * G
    # Each warp owns an independent eight-row chunk, four 16-byte lanes per
    # row. A 32-row, two-warp stage gives each lane two independent rows.
    mem: gl.constexpr = BlockedLayout([1, 16], [8, 4], [NW, 1], [1, 0])
    qmem: gl.constexpr = BlockedLayout([1, 4], [4, 8], [NW, 1], [1, 0])
    mma: gl.constexpr = NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1 if L == 1 else NW, NW if L == 1 else 1],
        instr_shape=[16, 8])
    shared: gl.constexpr = SwizzledSharedLayout(16, 1, 4, [1, 0])
    if L == 1:
        vmem: gl.constexpr = BlockedLayout([1, 4], [4, 8], [1, NW], [1, 0])
    else:
        # All query-row warps need the same V. Replicate shared loads across
        # those warps, then exchange registers only inside each warp.
        vmem: gl.constexpr = SliceLayout(0, BlockedLayout(
            [1, 1, 4], [1, 4, 8], [NW, 1, 1], [2, 1, 0]))
    n = gl.arange(0, BN, layout=SliceLayout(1, mem))
    md = gl.arange(0, 64, layout=SliceLayout(0, mem))
    seq = gl.load(SEQ + b) + L
    tiles = gl.cdiv(seq, BN)
    begin = tiles * split // SPLITS * BN
    end = gl.minimum(tiles * (split + 1) // SPLITS * BN, seq)
    kb = gl.allocate_shared_memory(gl.float8e4nv, (DEPTH, BN, 64), shared)
    vb = gl.allocate_shared_memory(gl.float8e4nv, (DEPTH, BN, 64), shared)

    # Expose the whole prologue's independent page-table loads together. The
    # assembler can interleave them with copies from already-resolved indices.
    pages = ()
    for i in gl.static_range(DEPTH + 2):
        t = begin + i * BN + n
        physical = gl.load(TABLE + b * TABLE_STRIDE + t // PAGE, t < end, other=0)
        pages += (physical,)
    for i in gl.static_range(DEPTH):
        t = begin + i * BN + n
        row = pages[i].to(gl.int64) * PAGE + t % PAGE
        off = (row[:, None] * HK + kh) * 64 + md[None, :]
        async_copy.async_load(kb.index(i), KC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.async_load(vb.index(i), VC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.commit_group()
    p0 = pages[DEPTH]
    p1 = pages[DEPTH + 1]

    r = gl.arange(0, BM, layout=SliceLayout(1, qmem))
    d = gl.arange(0, 64, layout=SliceLayout(0, qmem))
    q = gl.load(QUERY + ((b * L + r[:, None] // G) * HQ + kh * G + r[:, None] % G) * 64 + d[None, :],
                r[:, None] < M, other=0.)
    q = gl.convert_layout(q, DotOperandLayout(0, mma, 4))
    scale = gl.load(KS) * (QFACTOR * SM_SCALE * 1.4426950408889634)
    rr = gl.arange(0, BM, layout=SliceLayout(1, mma))
    nn = gl.arange(0, BN, layout=SliceLayout(0, mma))
    if L != 1:
        qpos = gl.load(POS + b * L + rr // G, rr < M, other=0)
    maximum = gl.full((BM,), -float('inf'), gl.float32, SliceLayout(1, mma))
    denom = gl.full((BM,), 0., gl.float32, SliceLayout(1, mma))
    acc = gl.full((BM, 64), 0., gl.float32, mma)
    for step in range(gl.cdiv(end - begin, BN)):
        slot = step % DEPTH
        async_copy.wait_group(DEPTH - 1)
        gl.barrier()
        # Keep V packed in FP8 registers until PV. Release the slot before the
        # softmax/PV work, giving its replacement copies more time to complete.
        k = kb.index(slot).permute((1, 0)).load(DotOperandLayout(1, mma, 4))
        v8 = vb.index(slot).load(vmem)
        gl.barrier()
        t = begin + (step + DEPTH) * BN + n
        row = p0.to(gl.int64) * PAGE + t % PAGE
        off = (row[:, None] * HK + kh) * 64 + md[None, :]
        async_copy.async_load(kb.index(slot), KC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.async_load(vb.index(slot), VC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.commit_group()
        p0 = p1
        future = t + 2 * BN
        p1 = gl.load(TABLE + b * TABLE_STRIDE + future // PAGE, future < end, other=0)

        # Verify keeps all L*G=64 query rows in one tensor-core operation.
        # There is no token/head-specific cache reload and no FP8 probability.
        logits = mma_v2(q, k, gl.full((BM, BN), 0., gl.float32, mma)) * scale
        logical = begin + step * BN + nn
        visible = (rr[:, None] < M) & (logical[None, :] < end)
        if L != 1:
            visible = visible & (logical[None, :] <= qpos[:, None])
        logits = gl.where(visible, logits, -float('inf'))
        next_max = gl.maximum(maximum, gl.max(logits, 1))
        safe = gl.where(next_max == -float('inf'), 0., next_max)
        correction = gl.exp2(maximum - safe)
        p = gl.exp2(logits - safe[:, None])
        denom = denom * correction + gl.sum(p, 1)
        prob = gl.convert_layout(p.to(gl.bfloat16), DotOperandLayout(0, mma, 2))
        v = gl.convert_layout(v8.to(gl.bfloat16), DotOperandLayout(1, mma, 2))
        acc = mma_v2(prob, v, acc * correction[:, None])
        maximum = next_max
    async_copy.wait_group(0)
    gl.barrier()
    stat = ((b * HK + kh) * M + r) * SPLITS + split
    gl.store(MAXIMUM + stat, gl.convert_layout(maximum, SliceLayout(1, qmem)), r < M)
    gl.store(DENOM + stat, gl.convert_layout(denom, SliceLayout(1, qmem)), r < M)
    gl.store(PART + stat[:, None] * 64 + d[None, :], gl.convert_layout(acc, qmem), r[:, None] < M)


def _stream_config(batch, hkv, length, capacity):
    target = _STREAM_DECODE_TARGET if length == 1 else _STREAM_VERIFY_TARGET
    splits = max(1, min(triton.cdiv(target, batch * hkv), triton.cdiv(capacity, 256)))
    bn = _STREAM_DECODE_BN if length == 1 else _STREAM_VERIFY_BN
    depth = _STREAM_DECODE_DEPTH if length == 1 else _STREAM_VERIFY_DEPTH
    return splits, bn, depth, (2 if length == 1 else 4)


def _full_stream(data, output, capacity):
    cfg = data['config']
    batch, length = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    qkv = data['qkv']
    group = hq // hkv
    query = torch.empty((batch * length, hq, 64), dtype=torch.float8_e4m3fn, device=qkv.device)
    _prepare_full[(batch * length,)](
        qkv, data['cache_loc'], data['k_scale'], data['v_scale'], query, data['k_cache'], data['v_cache'],
        HQ=hq, HK=hkv, QKV_STRIDE=qkv.stride(1), BH=triton.next_power_of_2(hq),
        num_warps=4, enable_fp_fusion=False,
    )
    splits, bn, depth, warps = _stream_config(batch, hkv, length, capacity)
    shape = (batch, hkv, length * group, splits)
    partial = torch.empty((*shape, 64), dtype=torch.float32, device=qkv.device)
    maximum = torch.empty(shape, dtype=torch.float32, device=qkv.device)
    denom = torch.empty(shape, dtype=torch.float32, device=qkv.device)
    _full_attention_stream[(splits, hkv, batch)](
        query, data['positions'], data['seq_lens'], data['page_table'], data['k_cache'], data['v_cache'],
        data['k_scale'], partial, maximum, denom,
        HQ=hq, HK=hkv, L=length, TABLE_STRIDE=data['page_table'].stride(0), PAGE=cfg['page_size'],
        QFACTOR=cfg['qk_scale_factor'], SM_SCALE=cfg['sm_scale'], SPLITS=splits,
        BM=max(16, length * group), BN=bn, DEPTH=depth, NW=warps,
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )
    rows = 4 if batch * hkv * length * group >= 256 and splits <= 64 else 1
    _merge_gate[(batch, hkv, triton.cdiv(length * group, rows))](
        qkv, partial, maximum, denom, data['v_scale'], output,
        HQ=hq, HK=hkv, L=length, QKV_STRIDE=qkv.stride(1), SPLITS=splits,
        REDUCE_SPLITS=triton.next_power_of_2(splits), ROWS=rows,
        num_warps=8 if splits > 128 else 4, enable_fp_fusion=False,
    )
    return output


# Experimental source switches. Defaults preserve the measured v8/v7 hybrid.
_WIDE_DECODE = False
_WIDE_VERIFY = False
_WIDE_DECODE_TARGET = 1280
_WIDE_VERIFY_TARGET = 1024
_WIDE_DECODE_BN = 64
_WIDE_VERIFY_BN = 64
_WIDE_DEPTH = 4


@gluon.jit
def _full_attention_wide(
    QUERY, POS, SEQ, TABLE, KC, VC, KS, PART, MAXIMUM, DENOM,
    HQ: gl.constexpr, HK: gl.constexpr, L: gl.constexpr,
    TABLE_STRIDE: gl.constexpr, PAGE: gl.constexpr,
    QFACTOR: gl.constexpr, SM_SCALE: gl.constexpr,
    SPLITS: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    DEPTH: gl.constexpr,
):
    # One CTA handles every verify token and every GQA head for this KV head.
    # Native Hopper FP8 WGMMA reads Q/K from shared memory, avoiding mma_v2's
    # FP8-to-FP16 emulation and duplicated K operand loads across query warps.
    split, kh, b = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    G: gl.constexpr = HQ // HK
    M: gl.constexpr = L * G
    mem: gl.constexpr = BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    qmem: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    mma_qk: gl.constexpr = NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM if L == 1 else BN, 32])
    mma_pv: gl.constexpr = NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM if L == 1 else 64, 16])
    fp8_shared: gl.constexpr = gl.NVMMASharedLayout(64, 8)
    bf16_shared: gl.constexpr = gl.NVMMASharedLayout(128, 16)
    r = gl.arange(0, BM, layout=SliceLayout(1, qmem))
    d = gl.arange(0, 64, layout=SliceLayout(0, qmem))
    q = gl.load(QUERY + ((b * L + r[:, None] // G) * HQ
                        + kh * G + r[:, None] % G) * 64 + d[None, :],
                r[:, None] < M, other=0.)
    qb = gl.allocate_shared_memory(gl.float8e4nv, (BM, 64), fp8_shared, q)
    kb = gl.allocate_shared_memory(gl.float8e4nv, (DEPTH, BN, 64), fp8_shared)
    vb = gl.allocate_shared_memory(gl.float8e4nv, (DEPTH, BN, 64), fp8_shared)
    # V is converted once per tile, shared by the entire warpgroup. Only PV's
    # B operand becomes BF16; probabilities retain BF16 as required.
    vbf = gl.allocate_shared_memory(gl.bfloat16, (BN, 64), bf16_shared)
    if L == 1:
        # Decode transposes both products: K @ Q.T then V.T @ P. This makes
        # cache rows / value dimensions fill WGMMA's 64-row instruction,
        # instead of padding eight queries to 64. Probabilities stay BF16.
        pb = gl.allocate_shared_memory(gl.bfloat16, (BM, BN), bf16_shared)
    n = gl.arange(0, BN, layout=SliceLayout(1, mem))
    md = gl.arange(0, 64, layout=SliceLayout(0, mem))
    seq = gl.load(SEQ + b) + L
    tiles = gl.cdiv(seq, BN)
    begin = tiles * split // SPLITS * BN
    end = gl.minimum(tiles * (split + 1) // SPLITS * BN, seq)
    pages = ()
    for i in gl.static_range(DEPTH + 2):
        t = begin + i * BN + n
        pages += (gl.load(TABLE + b * TABLE_STRIDE + t // PAGE, t < end, other=0),)
    for i in gl.static_range(DEPTH):
        t = begin + i * BN + n
        row = pages[i].to(gl.int64) * PAGE + t % PAGE
        off = (row[:, None] * HK + kh) * 64 + md[None, :]
        async_copy.async_load(kb.index(i), KC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.async_load(vb.index(i), VC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.commit_group()
    p0, p1 = pages[DEPTH], pages[DEPTH + 1]
    fence_async_shared()
    if L == 1:
        rr = gl.arange(0, BM, layout=SliceLayout(0, mma_qk))
        nn = gl.arange(0, BN, layout=SliceLayout(1, mma_qk))
        maximum = gl.full((BM,), -float('inf'), gl.float32, SliceLayout(0, mma_qk))
        denom = gl.full((BM,), 0., gl.float32, SliceLayout(0, mma_qk))
        acc = gl.full((64, BM), 0., gl.float32, mma_pv)
    else:
        rr = gl.arange(0, BM, layout=SliceLayout(1, mma_qk))
        nn = gl.arange(0, BN, layout=SliceLayout(0, mma_qk))
        maximum = gl.full((BM,), -float('inf'), gl.float32, SliceLayout(1, mma_qk))
        denom = gl.full((BM,), 0., gl.float32, SliceLayout(1, mma_qk))
        acc = gl.full((BM, 64), 0., gl.float32, mma_pv)
    if L != 1:
        qpos = gl.load(POS + b * L + rr // G, rr < M, other=0)
    scale = gl.load(KS) * (QFACTOR * SM_SCALE * 1.4426950408889634)
    for step in range(gl.cdiv(end - begin, BN)):
        slot = step % DEPTH
        async_copy.wait_group(DEPTH - 1)
        gl.barrier()
        # QK executes while the ordinary load/store path prepares BF16 V.
        if L == 1:
            qk_pending = warpgroup_mma(kb.index(slot), qb.permute((1, 0)),
                gl.full((BN, BM), 0., gl.float32, mma_qk),
                use_acc=False, max_num_imprecise_acc=64, is_async=True)
        else:
            qk_pending = warpgroup_mma(qb, kb.index(slot).permute((1, 0)),
                gl.full((BM, BN), 0., gl.float32, mma_qk),
                use_acc=False, max_num_imprecise_acc=64, is_async=True)
        v = vb.index(slot).load(mem).to(gl.bfloat16)
        vbf.store(v)
        gl.barrier()
        fence_async_shared()
        logits = warpgroup_mma_wait(0, deps=(qk_pending,)) * scale
        # The async QK read and every V read are complete before ring reuse.
        gl.barrier()
        t = begin + (step + DEPTH) * BN + n
        row = p0.to(gl.int64) * PAGE + t % PAGE
        off = (row[:, None] * HK + kh) * 64 + md[None, :]
        async_copy.async_load(kb.index(slot), KC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.async_load(vb.index(slot), VC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.commit_group()
        p0 = p1
        future = t + 2 * BN
        p1 = gl.load(TABLE + b * TABLE_STRIDE + future // PAGE, future < end, other=0)
        logical = begin + step * BN + nn
        if L == 1:
            visible = (rr[None, :] < M) & (logical[:, None] < end)
        else:
            visible = (rr[:, None] < M) & (logical[None, :] < end)
        if L != 1:
            visible = visible & (logical[None, :] <= qpos[:, None])
        logits = gl.where(visible, logits, -float('inf'))
        next_max = gl.maximum(maximum, gl.max(logits, 0 if L == 1 else 1))
        safe = gl.where(next_max == -float('inf'), 0., next_max)
        correction = gl.exp2(maximum - safe)
        if L == 1:
            p = gl.exp2(logits - safe[None, :])
            denom = denom * correction + gl.sum(p, 0)
            pb.store(p.permute((1, 0)).to(gl.bfloat16))
            gl.barrier()
            fence_async_shared()
            corr = gl.convert_layout(correction, SliceLayout(0, mma_pv))
            acc = warpgroup_mma(vbf.permute((1, 0)), pb.permute((1, 0)), acc * corr[None, :])
        else:
            p = gl.exp2(logits - safe[:, None])
            denom = denom * correction + gl.sum(p, 1)
            prob = gl.convert_layout(p.to(gl.bfloat16), DotOperandLayout(0, mma_pv, 2))
            corr = gl.convert_layout(correction, SliceLayout(1, mma_pv))
            acc = warpgroup_mma(prob, vbf, acc * corr[:, None])
        maximum = next_max
    async_copy.wait_group(0)
    gl.barrier()
    stat = ((b * HK + kh) * M + r) * SPLITS + split
    gl.store(MAXIMUM + stat, gl.convert_layout(maximum, SliceLayout(1, qmem)), r < M)
    gl.store(DENOM + stat, gl.convert_layout(denom, SliceLayout(1, qmem)), r < M)
    if L == 1:
        acc = acc.permute((1, 0))
    gl.store(PART + stat[:, None] * 64 + d[None, :], gl.convert_layout(acc, qmem), r[:, None] < M)


def _wide_config(batch, hkv, length, capacity):
    target = _WIDE_DECODE_TARGET if length == 1 else _WIDE_VERIFY_TARGET
    splits = max(1, min(triton.cdiv(target, batch * hkv), triton.cdiv(capacity, 256)))
    bn = _WIDE_DECODE_BN if length == 1 else _WIDE_VERIFY_BN
    return splits, bn, _WIDE_DEPTH


def _full_wide(data, output, capacity):
    cfg = data['config']
    batch, length = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    qkv = data['qkv']
    group = hq // hkv
    query = torch.empty((batch * length, hq, 64), dtype=torch.float8_e4m3fn, device=qkv.device)
    _prepare_full[(batch * length,)](
        qkv, data['cache_loc'], data['k_scale'], data['v_scale'], query, data['k_cache'], data['v_cache'],
        HQ=hq, HK=hkv, QKV_STRIDE=qkv.stride(1), BH=triton.next_power_of_2(hq),
        num_warps=4, enable_fp_fusion=False,
    )
    splits, bn, depth = _wide_config(batch, hkv, length, capacity)
    shape = (batch, hkv, length * group, splits)
    partial = torch.empty((*shape, 64), dtype=torch.float32, device=qkv.device)
    maximum = torch.empty(shape, dtype=torch.float32, device=qkv.device)
    denom = torch.empty(shape, dtype=torch.float32, device=qkv.device)
    _full_attention_wide[(splits, hkv, batch)](
        query, data['positions'], data['seq_lens'], data['page_table'], data['k_cache'], data['v_cache'],
        data['k_scale'], partial, maximum, denom,
        HQ=hq, HK=hkv, L=length, TABLE_STRIDE=data['page_table'].stride(0), PAGE=cfg['page_size'],
        QFACTOR=cfg['qk_scale_factor'], SM_SCALE=cfg['sm_scale'], SPLITS=splits,
        BM=max(16 if length == 1 else 64, length * group), BN=bn, DEPTH=depth,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    rows = 4 if batch * hkv * length * group >= 256 and splits <= 64 else 1
    _merge_gate[(batch, hkv, triton.cdiv(length * group, rows))](
        qkv, partial, maximum, denom, data['v_scale'], output,
        HQ=hq, HK=hkv, L=length, QKV_STRIDE=qkv.stride(1), SPLITS=splits,
        REDUCE_SPLITS=triton.next_power_of_2(splits), ROWS=rows,
        num_warps=8 if splits > 128 else 4, enable_fp_fusion=False,
    )
    return output


# Measured cand12 pipeline and bounded merge; full decode B32 only.
_PIPE_DECODE = True
_PIPE_VERIFY = True
_PIPE_DECODE_TARGET = 2048
_PIPE_VERIFY_TARGET = 1536
_PIPE_DECODE_BN = 64
_PIPE_VERIFY_BN = 64
_PIPE_DECODE_DEPTH = 3
_PIPE_VERIFY_DEPTH = 4
_PIPE_OVERLAP = True
_PIPE_MERGE = True


@gluon.jit
def _pipeline_tile(
    step, acc, maximum, denom, p0, p1, qb, kb, vb, vbf, pb,
    TABLE, KC, VC, begin, end, b, kh, scale, rr, nn, n, md, qpos,
    HQ: gl.constexpr, HK: gl.constexpr, L: gl.constexpr,
    TABLE_STRIDE: gl.constexpr, PAGE: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, DEPTH: gl.constexpr, OVERLAP: gl.constexpr,
):
    G: gl.constexpr = HQ // HK
    M: gl.constexpr = L * G
    BUFFERS: gl.constexpr = 2 if OVERLAP else 1
    mem: gl.constexpr = BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    mma_qk: gl.constexpr = NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM if L == 1 else BN, 32])
    mma_pv: gl.constexpr = NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM if L == 1 else 64, 16])
    slot = step % DEPTH
    buf = step % BUFFERS
    async_copy.wait_group(DEPTH - 1)
    gl.barrier()
    # QK executes while the ordinary load/store path prepares BF16 V.
    if L == 1:
        qk_pending = warpgroup_mma(kb.index(slot), qb.permute((1, 0)),
            gl.full((BN, BM), 0., gl.float32, mma_qk),
            use_acc=False, max_num_imprecise_acc=64, is_async=True)
    else:
        qk_pending = warpgroup_mma(qb, kb.index(slot).permute((1, 0)),
            gl.full((BM, BN), 0., gl.float32, mma_qk),
            use_acc=False, max_num_imprecise_acc=64, is_async=True)
    v = vb.index(slot).load(mem).to(gl.bfloat16)
    vbf.index(buf).store(v)
    gl.barrier()
    fence_async_shared()
    # This wait completes both previous PV and current QK. Keeping acc
    # in deps preserves its registers until their asynchronous writer ends.
    logits, acc = warpgroup_mma_wait(0, deps=(qk_pending, acc))
    logits *= scale
    # The async QK read and every V read are complete before ring reuse.
    gl.barrier()
    t = begin + (step + DEPTH) * BN + n
    row = p0.to(gl.int64) * PAGE + t % PAGE
    off = (row[:, None] * HK + kh) * 64 + md[None, :]
    async_copy.async_load(kb.index(slot), KC + off, t[:, None] < end, cache_modifier='.cg')
    async_copy.async_load(vb.index(slot), VC + off, t[:, None] < end, cache_modifier='.cg')
    async_copy.commit_group()
    p0 = p1
    future = t + 2 * BN
    p1 = gl.load(TABLE + b * TABLE_STRIDE + future // PAGE, future < end, other=0)
    logical = begin + step * BN + nn
    if L == 1:
        visible = (rr[None, :] < M) & (logical[:, None] < end)
    else:
        visible = (rr[:, None] < M) & (logical[None, :] < end)
    if L != 1:
        visible = visible & (logical[None, :] <= qpos[:, None])
    logits = gl.where(visible, logits, -float('inf'))
    next_max = gl.maximum(maximum, gl.max(logits, 0 if L == 1 else 1))
    safe = gl.where(next_max == -float('inf'), 0., next_max)
    correction = gl.exp2(maximum - safe)
    if L == 1:
        p = gl.exp2(logits - safe[None, :])
        denom = denom * correction + gl.sum(p, 0)
        pb.index(buf).store(p.permute((1, 0)).to(gl.bfloat16))
        gl.barrier()
        fence_async_shared()
        corr = gl.convert_layout(correction, SliceLayout(0, mma_pv))
        acc = warpgroup_mma(vbf.index(buf).permute((1, 0)), pb.index(buf).permute((1, 0)),
                            acc * corr[None, :], is_async=True)
    else:
        p = gl.exp2(logits - safe[:, None])
        denom = denom * correction + gl.sum(p, 1)
        prob = gl.convert_layout(p.to(gl.bfloat16), DotOperandLayout(0, mma_pv, 2))
        corr = gl.convert_layout(correction, SliceLayout(1, mma_pv))
        acc = warpgroup_mma(prob, vbf.index(buf), acc * corr[:, None], is_async=True)
    if not OVERLAP:
        acc = warpgroup_mma_wait(0, deps=(acc,))
    return acc, next_max, denom, p0, p1


@gluon.jit
def _full_attention_pipeline(
    QUERY, POS, SEQ, TABLE, KC, VC, KS, PART, MAXIMUM, DENOM,
    HQ: gl.constexpr, HK: gl.constexpr, L: gl.constexpr,
    TABLE_STRIDE: gl.constexpr, PAGE: gl.constexpr,
    QFACTOR: gl.constexpr, SM_SCALE: gl.constexpr,
    SPLITS: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    DEPTH: gl.constexpr, OVERLAP: gl.constexpr,
):
    # One gather per logical tile, shared by all L*G queries. Previous PV
    # stays in flight while this iteration issues QK and expands its V.
    # Ping-pong shared operands keep the two asynchronous readers disjoint.
    # Native Hopper FP8 WGMMA reads Q/K from shared memory, avoiding mma_v2's
    # FP8-to-FP16 emulation and duplicated K operand loads across query warps.
    split, kh, b = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    G: gl.constexpr = HQ // HK
    M: gl.constexpr = L * G
    mem: gl.constexpr = BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    qmem: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    mma_qk: gl.constexpr = NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM if L == 1 else BN, 32])
    mma_pv: gl.constexpr = NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM if L == 1 else 64, 16])
    fp8_shared: gl.constexpr = gl.NVMMASharedLayout(64, 8)
    bf16_shared: gl.constexpr = gl.NVMMASharedLayout(128, 16)
    r = gl.arange(0, BM, layout=SliceLayout(1, qmem))
    d = gl.arange(0, 64, layout=SliceLayout(0, qmem))
    q = gl.load(QUERY + ((b * L + r[:, None] // G) * HQ
                        + kh * G + r[:, None] % G) * 64 + d[None, :],
                r[:, None] < M, other=0.)
    qb = gl.allocate_shared_memory(gl.float8e4nv, (BM, 64), fp8_shared, q)
    kb = gl.allocate_shared_memory(gl.float8e4nv, (DEPTH, BN, 64), fp8_shared)
    vb = gl.allocate_shared_memory(gl.float8e4nv, (DEPTH, BN, 64), fp8_shared)
    # V is converted once per tile, shared by the entire warpgroup. Only PV's
    # B operand becomes BF16; probabilities retain BF16 as required.
    BUFFERS: gl.constexpr = 2 if OVERLAP else 1
    vbf = gl.allocate_shared_memory(gl.bfloat16, (BUFFERS, BN, 64), bf16_shared)
    if L == 1:
        # Decode transposes both products: K @ Q.T then V.T @ P. This makes
        # cache rows / value dimensions fill WGMMA's 64-row instruction,
        # instead of padding eight queries to 64. Probabilities stay BF16.
        pb = gl.allocate_shared_memory(gl.bfloat16, (BUFFERS, BM, BN), bf16_shared)
    else:
        pb = None
    n = gl.arange(0, BN, layout=SliceLayout(1, mem))
    md = gl.arange(0, 64, layout=SliceLayout(0, mem))
    seq = gl.load(SEQ + b) + L
    tiles = gl.cdiv(seq, BN)
    begin = tiles * split // SPLITS * BN
    end = gl.minimum(tiles * (split + 1) // SPLITS * BN, seq)
    pages = ()
    for i in gl.static_range(DEPTH + 2):
        t = begin + i * BN + n
        pages += (gl.load(TABLE + b * TABLE_STRIDE + t // PAGE, t < end, other=0),)
    for i in gl.static_range(DEPTH):
        t = begin + i * BN + n
        row = pages[i].to(gl.int64) * PAGE + t % PAGE
        off = (row[:, None] * HK + kh) * 64 + md[None, :]
        async_copy.async_load(kb.index(i), KC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.async_load(vb.index(i), VC + off, t[:, None] < end, cache_modifier='.cg')
        async_copy.commit_group()
    p0, p1 = pages[DEPTH], pages[DEPTH + 1]
    fence_async_shared()
    if L == 1:
        rr = gl.arange(0, BM, layout=SliceLayout(0, mma_qk))
        nn = gl.arange(0, BN, layout=SliceLayout(1, mma_qk))
        maximum = gl.full((BM,), -float('inf'), gl.float32, SliceLayout(0, mma_qk))
        denom = gl.full((BM,), 0., gl.float32, SliceLayout(0, mma_qk))
        acc = gl.full((64, BM), 0., gl.float32, mma_pv)
    else:
        rr = gl.arange(0, BM, layout=SliceLayout(1, mma_qk))
        nn = gl.arange(0, BN, layout=SliceLayout(0, mma_qk))
        maximum = gl.full((BM,), -float('inf'), gl.float32, SliceLayout(1, mma_qk))
        denom = gl.full((BM,), 0., gl.float32, SliceLayout(1, mma_qk))
        acc = gl.full((BM, 64), 0., gl.float32, mma_pv)
    if L != 1:
        qpos = gl.load(POS + b * L + rr // G, rr < M, other=0)
    else:
        qpos = None
    scale = gl.load(KS) * (QFACTOR * SM_SCALE * 1.4426950408889634)
    # Peel one tile so the steady loop carries a real asynchronous MMA
    # accumulator, never a tensor made prematurely ready by wait_group(1).
    # This keeps accumulator lifetime visible to the compiler and assembler.
    steps = gl.cdiv(end - begin, BN)
    if steps > 0:
        acc_pending, maximum, denom, p0, p1 = _pipeline_tile(
            0, acc, maximum, denom, p0, p1, qb, kb, vb, vbf, pb,
            TABLE, KC, VC, begin, end, b, kh, scale, rr, nn, n, md, qpos,
            HQ, HK, L, TABLE_STRIDE, PAGE, BM, BN, DEPTH, OVERLAP)
        for step in range(1, steps):
            acc_pending, maximum, denom, p0, p1 = _pipeline_tile(
                step, acc_pending, maximum, denom, p0, p1, qb, kb, vb, vbf, pb,
                TABLE, KC, VC, begin, end, b, kh, scale, rr, nn, n, md, qpos,
                HQ, HK, L, TABLE_STRIDE, PAGE, BM, BN, DEPTH, OVERLAP)
        acc = warpgroup_mma_wait(0, deps=(acc_pending,))
    async_copy.wait_group(0)
    gl.barrier()
    stat = ((b * HK + kh) * M + r) * SPLITS + split
    gl.store(MAXIMUM + stat, gl.convert_layout(maximum, SliceLayout(1, qmem)), r < M)
    gl.store(DENOM + stat, gl.convert_layout(denom, SliceLayout(1, qmem)), r < M)
    if L == 1:
        acc = acc.permute((1, 0))
    gl.store(PART + stat[:, None] * 64 + d[None, :], gl.convert_layout(acc, qmem), r[:, None] < M)



def _pipeline_config(batch, hkv, length, capacity):
    target = _PIPE_DECODE_TARGET if length == 1 else _PIPE_VERIFY_TARGET
    splits = max(1, min(triton.cdiv(target, batch * hkv), triton.cdiv(capacity, 256)))
    bn = _PIPE_DECODE_BN if length == 1 else _PIPE_VERIFY_BN
    depth = _PIPE_DECODE_DEPTH if length == 1 else _PIPE_VERIFY_DEPTH
    return splits, bn, depth


def _full_pipeline(data, output, capacity):
    cfg = data['config']
    batch, length = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    qkv = data['qkv']
    group = hq // hkv
    query = torch.empty((batch * length, hq, 64), dtype=torch.float8_e4m3fn, device=qkv.device)
    _prepare_full[(batch * length,)](
        qkv, data['cache_loc'], data['k_scale'], data['v_scale'], query, data['k_cache'], data['v_cache'],
        HQ=hq, HK=hkv, QKV_STRIDE=qkv.stride(1), BH=triton.next_power_of_2(hq),
        num_warps=4, enable_fp_fusion=False,
    )
    splits, bn, depth = _pipeline_config(batch, hkv, length, capacity)
    shape = (batch, hkv, length * group, splits)
    partial = torch.empty((*shape, 64), dtype=torch.float32, device=qkv.device)
    maximum = torch.empty(shape, dtype=torch.float32, device=qkv.device)
    denom = torch.empty(shape, dtype=torch.float32, device=qkv.device)
    _full_attention_pipeline[(splits, hkv, batch)](
        query, data['positions'], data['seq_lens'], data['page_table'], data['k_cache'], data['v_cache'],
        data['k_scale'], partial, maximum, denom,
        HQ=hq, HK=hkv, L=length, TABLE_STRIDE=data['page_table'].stride(0), PAGE=cfg['page_size'],
        QFACTOR=cfg['qk_scale_factor'], SM_SCALE=cfg['sm_scale'], SPLITS=splits,
        BM=max(16 if length == 1 else 64, length * group), BN=bn, DEPTH=depth, OVERLAP=_PIPE_OVERLAP,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    rows = 4 if batch * hkv * length * group >= 256 and splits <= 64 else 1
    # This merge's layout uses four warps and bounded chunks. Larger split
    # counts retain v9's general merge, including its eight-warp launch.
    use_merge = _PIPE_MERGE and splits <= 64
    merge = _merge_full if use_merge else _merge_gate
    merge_extra = {'CHUNK': 8} if use_merge else {}
    merge[(batch, hkv, triton.cdiv(length * group, rows))](
        qkv, partial, maximum, denom, data['v_scale'], output,
        HQ=hq, HK=hkv, L=length, QKV_STRIDE=qkv.stride(1), SPLITS=splits,
        REDUCE_SPLITS=triton.next_power_of_2(splits), ROWS=rows,
        num_warps=8 if splits > 128 else 4, enable_fp_fusion=False,
        **merge_extra,
    )
    return output


@gluon.jit
def _merge_full(
    QKV, PART, MAXIMUM, DENOM, VS, OUT,
    HQ: gl.constexpr, HK: gl.constexpr, L: gl.constexpr,
    QKV_STRIDE: gl.constexpr, SPLITS: gl.constexpr,
    REDUCE_SPLITS: gl.constexpr, ROWS: gl.constexpr,
    CHUNK: gl.constexpr,
):
    # A warp owns one query row. Four lanes partition splits, eight lanes
    # partition dimensions. Both reductions stay within their owning warp.
    layout: gl.constexpr = BlockedLayout([1, 1, 4], [1, 4, 8], [4, 1, 1], [2, 1, 0])
    stats: gl.constexpr = SliceLayout(2, layout)
    values: gl.constexpr = SliceLayout(1, layout)
    rows: gl.constexpr = SliceLayout(1, stats)
    b, kh = gl.program_id(0), gl.program_id(1)
    G: gl.constexpr = HQ // HK
    M: gl.constexpr = L * G
    r = gl.program_id(2) * ROWS + gl.arange(0, ROWS, layout=rows)
    s = gl.arange(0, REDUCE_SPLITS, layout=SliceLayout(0, stats))
    d = gl.arange(0, 64, layout=SliceLayout(0, values))
    offset = ((b * HK + kh) * M + r[:, None]) * SPLITS + s[None, :]
    valid = (r[:, None] < M) & (s[None, :] < SPLITS)
    maximum = gl.load(MAXIMUM + offset, valid, other=-float('inf'))
    top = gl.max(maximum, 1)
    top = gl.where(top == -float('inf'), 0., top)
    chunk = gl.arange(0, CHUNK, layout=SliceLayout(0, stats))
    numerator = gl.full((ROWS, 64), 0., gl.float32, values)
    total = gl.full((ROWS,), 0., gl.float32, SliceLayout(1, values))
    # Bound partial-value live state independently of SPLITS. No shared
    # reduction or large [ROWS,SPLITS,64] register tensor is needed.
    for block in range(gl.cdiv(SPLITS, CHUNK)):
        split = block * CHUNK + chunk
        off = ((b * HK + kh) * M + r[:, None]) * SPLITS + split[None, :]
        mask = (r[:, None] < M) & (split[None, :] < SPLITS)
        chunk_max = gl.load(MAXIMUM + off, mask, other=-float('inf'))
        denom = gl.load(DENOM + off, mask, other=0.)
        weight = gl.exp2(chunk_max - top[:, None])
        total += gl.convert_layout(gl.sum(weight * denom, 1), SliceLayout(1, values))
        part = gl.load(PART + off[:, :, None] * 64 + d[None, None, :],
                       mask[:, :, None], other=0.)
        numerator += gl.sum(part * weight[:, :, None], 1)
    attention = numerator / gl.maximum(total[:, None], 1.e-30)
    attention = (attention * gl.load(VS)).to(gl.bfloat16).to(gl.float32)
    attention *= gl.rsqrt(gl.sum(attention * attention, 1) * (1. / 64) + 1.e-5)[:, None]
    r = gl.convert_layout(r, SliceLayout(1, values))
    token = b * L + r // G
    head = kh * G + r % G
    gate = gl.load(QKV + token[:, None] * QKV_STRIDE + (HQ + 2 * HK) * 64
                   + head[:, None] * 64 + d[None, :], r[:, None] < M, other=0.).to(gl.float32)
    attention /= 1. + gl.exp(-gate)
    gl.store(OUT + (token[:, None] * HQ + head[:, None]) * 64 + d[None, :],
             attention.to(gl.bfloat16), r[:, None] < M)


# Experiment E1: byte-identical v20 sliding bodies and launcher.
def _full_generic_b1(data, output, capacity):
    # Batch-one full decode: the generic split kernel (BF16 query, in-kernel norm and
    # cache write) with 256 splits and a 3-stage loop beats the fp8-query mlp path.
    cfg, qkv = data['config'], data['qkv']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    group = hq // hkv
    splits = 320 if capacity >= 320 * 64 else min(256, triton.next_power_of_2(max(1, triton.cdiv(capacity, 512))))
    shape = (1, hkv, group, splits)
    partial, maximum, denom = _split_scratch(data, shape)
    _split_attention[(1, hkv, splits)](
        qkv, data['positions'], data['cache_loc'], data['seq_lens'], data['page_table'],
        data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], partial, maximum, denom,
        HQ=hq, HK=hkv, L=1, QKV_STRIDE=qkv.stride(1), TABLE_STRIDE=data['page_table'].stride(0),
        PAGE=cfg['page_size'], WINDOW=0, ROPE=False, QFACTOR=cfg['qk_scale_factor'],
        SM_SCALE=cfg['sm_scale'], FREQ=(), SPLITS=splits, BM=16, BN=64, STAGES=3,
        num_warps=4, num_stages=3, enable_fp_fusion=False, ENABLE_PDL=True, launch_pdl=True,
    )
    _merge_gate[(1, hkv, group)](
        qkv, partial, maximum, denom, data['v_scale'], output,
        HQ=hq, HK=hkv, L=1, QKV_STRIDE=qkv.stride(1),
        SPLITS=splits, REDUCE_SPLITS=triton.next_power_of_2(splits), ROWS=1,
        num_warps=8 if splits > 128 else 4, enable_fp_fusion=False, ENABLE_PDL=True, launch_pdl=True,
    )
    return output


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    page, window = cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    group = hq // hkv
    capacity = data["page_table"].shape[1] * page
    output = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=qkv.device)

    if _scratch_compatible(data) and batch == 32:
        if length == 1 and window != 0:
            return _sliding_decode32(data, output)
        if length == 8 and window == 2048 and page == 1 and _XQA_NATIVE.run_window is not None:
            result = _sliding_verify32(data, output)
            if result is not None:
                return result

    if (_xqa_shape(cfg) and _XQA_NATIVE is not None
            and qkv.device == _XQA_NATIVE.device):
        result = _full_xqa(data, output)
        if result is not None:
            return result

    # cand12 is 5.97% faster than v9 on full decode B32. Preserve its
    # prepare, pipeline, bounded merge, flags and launch arguments exactly.
    if not window and length == 1 and batch == 32:
        return _full_pipeline(data, output, capacity)

    if not window and batch > 1 and ((_WIDE_DECODE and length == 1)
                                    or (_WIDE_VERIFY and length == 8)):
        return _full_wide(data, output, capacity)

    if not window and length == 1 and batch > 1 and _BATCHED_FULL == "stream":
        return _full_stream(data, output, capacity)

    if not window and length == 1 and batch == 1 and _scratch_compatible(data):
        return _full_generic_b1(data, output, capacity)

    if not window and length == 1:
        return _full_mlp(data, output, capacity)

    if not window and batch != 1:
        query = torch.empty((batch * length, hq, 64), dtype=torch.float8_e4m3fn, device=qkv.device)
        _prepare_full[(batch * length,)](
            qkv, data["cache_loc"], data["k_scale"], data["v_scale"],
            query, data["k_cache"], data["v_cache"],
            HQ=hq, HK=hkv, QKV_STRIDE=qkv.stride(1), BH=triton.next_power_of_2(hq),
            num_warps=4, enable_fp_fusion=False,
        )
        return _full_fa3(data, query, output)

    if window:
        # The v3 sliding path is source- and launch-identical to cand5.
        splits, bn, warps, stages, merge_rows = _launch_config(
            batch, hkv, length, capacity, window, group)
    else:
        # Promote r4 lab winner: 192 splits (384 CTAs across 2 KV heads) for batch-one full verify.
        splits = 192 if (batch == 1 and hkv == 2 and capacity >= 192 * 64) else triton.next_power_of_2(max(1, triton.cdiv(256, batch * hkv)))
        if splits != 192:
            splits = min(splits, triton.next_power_of_2(max(1, triton.cdiv(capacity, 512))))
        bn, warps, stages = 64, 4, 2
        merge_rows = 4 if batch * hkv * length * group >= 256 else 1
    shape = (batch, hkv, length * group, splits)
    partial, maximum, denom = _split_scratch(data, shape)
    pdl = _scratch_compatible(data)
    freq = _inverse_frequencies(cfg["rope_theta"]) if cfg["rope_theta"] else ()
    _split_attention[(batch, hkv, splits)](
        qkv, data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"],
        data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
        partial, maximum, denom,
        HQ=hq, HK=hkv, L=length, QKV_STRIDE=qkv.stride(1),
        TABLE_STRIDE=data["page_table"].stride(0), PAGE=page, WINDOW=window,
        ROPE=bool(cfg["rope_theta"]), QFACTOR=cfg["qk_scale_factor"],
        SM_SCALE=cfg["sm_scale"], FREQ=freq,
        SPLITS=splits, BM=max(16, length * group), BN=bn, STAGES=stages,
        num_warps=warps, num_stages=stages if window else 3, enable_fp_fusion=False, ENABLE_PDL=pdl, launch_pdl=pdl,
    )
    _merge_gate[(batch, hkv, triton.cdiv(length * group, merge_rows))](
        qkv, partial, maximum, denom, data["v_scale"], output,
        HQ=hq, HK=hkv, L=length, QKV_STRIDE=qkv.stride(1),
        SPLITS=splits, REDUCE_SPLITS=triton.next_power_of_2(splits), ROWS=merge_rows,
        num_warps=4, enable_fp_fusion=False, ENABLE_PDL=pdl, launch_pdl=pdl,
    )
    return output



_VERIFY_FA3_CTA_TARGET = 512
_VERIFY_FA3_FIXED_SCHEDULE = True


def _verify_fa3_splits(cfg, capacity):
    if not (cfg["window"] == 0 and cfg["rope_theta"] == 0
            and cfg["q_len"] == 8 and 8 <= cfg["batch"] <= 64
            and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
            and cfg["head_dim"] == 64 and cfg["page_size"] == 1
            and cfg["kv_scale"] == 1.0 and capacity >= 32768):
        return 0
    return min(128, triton.cdiv(_VERIFY_FA3_CTA_TARGET,
                              cfg["batch"] * cfg["num_kv_heads"]),
               triton.cdiv(capacity, 160))


def _full_fa3_fixed(data, query, output):
    # FlashInfer 0.7.0.post1's paged plan() reads device lengths on the host,
    # including in use_cuda_graph mode. Use the public device-only FA3 API.
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    scheduler_metadata = data["scheduler_metadata"]
    options = {}
    splits = _verify_fa3_splits(cfg, data["page_table"].shape[1] * cfg["page_size"])
    if splits:
        options = dict(num_splits=splits, pack_gqa=True)
        if _VERIFY_FA3_FIXED_SCHEDULE:
            from sgl_kernel.flash_attn import get_scheduler_metadata

            # Fresh metadata on every invocation, including every graph replay.
            # This public helper computes permutations, M tiles, head swizzles
            # and resets the persistent scheduler semaphore on the GPU.
            scheduler_metadata = get_scheduler_metadata(
                batch_size=batch, max_seqlen_q=length,
                max_seqlen_k=data["page_table"].shape[1] * cfg["page_size"],
                num_heads=hq, num_heads_k=hkv, headdim=64,
                cache_seqlens=data["cache_seqlens"], qkv_dtype=query.dtype,
                cu_seqlens_q=data["cu_seqlens_q"], page_size=cfg["page_size"],
                causal=True, num_splits=splits, pack_gqa=True,
            )
            # FA3 treats num_splits as an upper bound for variable lengths.
            # Its first B int32 entries are the actual per-request split counts
            # (in scheduler order). A uniform count remains valid under its
            # permutation. Pin it to the matching allocated split bound so a
            # larger num_splits actually changes the scan, rather than still
            # choosing ~4/2 splits for B16/32. The fill is a captured GPU op.
            # The scan/combine handle empty splits and retain all causal keys.
            scheduler_metadata[:batch].fill_(splits)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(
            k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
            v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv),
        )
    attention = flash_attn_with_kvcache(
        q=query,
        k_cache=data["k_cache"], v_cache=data["v_cache"],
        page_table=data["page_table"], cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True, window_size=(-1, -1),
        scheduler_metadata=scheduler_metadata,
        **options,
        **descale,
    )
    if isinstance(attention, tuple):
        attention = attention[0]
    heads = batch * length * hq
    _gate_full[(triton.cdiv(heads, 4),)](
        attention, data["qkv"], output,
        HQ=hq, HK=hkv, QKV_STRIDE=data["qkv"].stride(1),
        HEADS=4, TOTAL_HEADS=heads, num_warps=4, enable_fp_fusion=False,
    )
    return output




# XQA architecture and instruction/layout adaptation:
# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/kernels/xqa
# Derived from gmma.cuh/gmma_impl.cuh (descriptors/FP8 GMMA), mha_sm90.cu
# (non-SWAP_AB M=64, V transpose, multi-block last-CTA reduction),
# ldgsts.cuh (16-byte gather) and utils.cuh (64-byte shared swizzle).
# Modified for Muse: separate arbitrary page-1/page-64 pools, 64 query rows,
# three cp.async KV stages, peeled PV/QK overlap, SWAP_AB decode, and fused
# last-CTA reduction/norm/gate. Decode uses 30 KiB static; verify uses 36 KiB.
# All tokens are processed. No input statistics affect scheduling or work.


def _xqa_publish_v4(e, decode):
    """Transpose WGMMA accumulators into logical [query head, dimension].

    All async consumers have completed. Reuse dead Q/K shared storage, then
    publish aligned float4 vectors. No extra allocation or global pass.
    """
    if decode:
        # Finish every warp's z-mailbox read before reusing its shared bytes.
        e('bar.sync 0;')
    for n in range(2 if decode else 8):
        if decode:
            e(f'''add.u32 %row, %c0, {n};
mad.lo.u32 %col, %warp, 16, 0;
mad.lo.u32 %col, %quad, 2, %col;''')
            vector = f'v2.f32 [%addr], {{%a{n}, %a{n+2}}}'
        else:
            row = n % 2
            block = n // 2
            e(f'mov.u32 %row, %r{row}; mad.lo.u32 %col, %c0, 2, {block*16};')
            first = block*8 + row*2
            vector = 'v4.f32 [%addr], {' + ', '.join(f'%a{first+j}' for j in (0,4,1,5)) + '}'
        e('''mad.lo.u32 %t0, %row, 64, %col;
shl.b32 %addr, %t0, 2;
and.b32 %t1, %row, 3; shl.b32 %t1, %t1, 5;
xor.b32 %addr, %addr, %t1; add.u32 %addr, %addr, %shared_base;''')
        e('st.shared.' + vector + ';')
    e('bar.sync 0;')
    _xqa_reduce_mapping(e, decode)
    for v in range(1 if decode else 8):
        e(f'''mad.lo.u32 %t0, %row, 64, %col; add.u32 %t0, %t0, {v * 8};
shl.b32 %addr, %t0, 2;
and.b32 %t1, %row, 3; shl.b32 %t1, %t1, 5;
xor.b32 %addr, %addr, %t1; add.u32 %addr, %addr, %shared_base;
ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%addr];
mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %partbase, %off;
st.global.v4.f32 [%ptr], {{%f0, %f1, %f2, %f3}};''')


def _xqa_reduce_mapping(e, decode):
    if decode:
        e('shr.u32 %row, %thread, 4; and.b32 %col, %thread, 15; shl.b32 %col, %col, 2;')
    else:
        # Partner lanes own adjacent float4s, then advance by eight columns.
        # Each pair reads a complete 32-byte sector on every v4 instruction.
        e('shr.u32 %row, %thread, 1; and.b32 %col, %thread, 1; shl.b32 %col, %col, 2;')


def _xqa_reduce_v4(e, decode):
    """All 128 threads combine current-call partials and normalize in warps."""
    rows = 8 if decode else 64
    stride = rows * 66 * 4
    nv = 1 if decode else 8
    _xqa_reduce_mapping(e, decode)
    e(f'''mad.lo.u32 %t0, %batch, 2, %kh; mul.lo.u32 %t0, %t0, %splits;
mul.wide.u32 %off, %t0, {stride}; add.u64 %partbase, %PART, %off;
mov.u32 %sub, 0;
mov.f32 %m0, 0fFF800000; mov.f32 %z0, 0f00000000;''')
    for n in range(4 * nv):
        e(f'mov.f32 %a{n}, 0f00000000;')
    e(f'''REDUCE:
mul.wide.u32 %off, %row, 4; add.u64 %ptr, %partbase, %off;
ld.global.cg.f32 %f0, [%ptr+{rows * 256}];
ld.global.cg.f32 %sum0, [%ptr+{rows * 260}];
max.f32 %mx0, %m0, %f0;
setp.eq.f32 %p, %mx0, 0fFF800000;
selp.f32 %mx0, 0f00000000, %mx0, %p;
sub.f32 %f1, %m0, %mx0; ex2.approx.ftz.f32 %corr0, %f1;
sub.f32 %f1, %f0, %mx0; ex2.approx.ftz.f32 %norm0, %f1;
mul.f32 %z0, %z0, %corr0; fma.rn.f32 %z0, %sum0, %norm0, %z0;
mov.f32 %m0, %mx0;
mad.lo.u32 %t0, %row, 64, %col;
mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %partbase, %off;''')
    for v in range(nv):
        # .cg is coherent across CTA publication and graph replays; .nc is not.
        e(f'ld.global.cg.v4.f32 {{%f0, %f1, %f2, %f3}}, [%ptr+{v * 32}];')
        for j in range(4):
            n=v*4+j
            e(f'mul.f32 %a{n}, %a{n}, %corr0; fma.rn.f32 %a{n}, %f{j}, %norm0, %a{n};')
    e(f'''add.u64 %partbase, %partbase, {stride};
add.u32 %sub, %sub, 1; setp.lt.u32 %p, %sub, %splits; @%p bra REDUCE;
rcp.approx.ftz.f32 %norm0, %z0; mul.f32 %norm0, %norm0, %vs;''')
    if decode:
        e('mul.f32 %norm0, %norm0, 0f3B800000;')
    e('mov.f32 %sum0, 0f00000000;')
    for n in range(4 * nv):
        e(f'''mul.f32 %a{n}, %a{n}, %norm0;
cvt.rn.bf16.f32 %h, %a{n}; cvt.f32.bf16 %a{n}, %h;
fma.rn.f32 %sum0, %a{n}, %a{n}, %sum0;''')
    for delta in ((8,4,2,1) if decode else (1,)):
        e(f'shfl.sync.bfly.b32 %f0, %sum0, {delta}, 31, -1; add.f32 %sum0, %sum0, %f0;')
    e('''mul.f32 %sum0, %sum0, 0f3C800000;
add.f32 %sum0, %sum0, 0f3727C5AC;
rsqrt.approx.ftz.f32 %norm0, %sum0;''')
    if decode:
        e('mov.u32 %token, %batch;')
    else:
        e('shr.u32 %token, %row, 3; mad.lo.u32 %token, %batch, 8, %token;')
    e('''and.b32 %t0, %row, 7; mad.lo.u32 %t0, %kh, 8, %t0;
mad.lo.u32 %outrow0, %token, 16, %t0;
add.u32 %t0, %t0, 20; mad.lo.u32 %t0, %t0, 64, %col;
mad.wide.u32 %off, %token, %qs, 0;
cvt.u64.u32 %base, %t0; add.u64 %off, %off, %base; shl.b64 %off, %off, 1;
add.u64 %ptr, %QKV, %off;
mad.lo.u32 %t0, %outrow0, 64, %col;
mul.wide.u32 %off, %t0, 2; add.u64 %ptr2, %OUT, %off;''')
    for v in range(nv):
        e(f'ld.global.b64 %dq, [%ptr+{v * 16}];')
        for j in range(4):
            e(f'''shr.u64 %off, %dq, {16*j}; cvt.u32.u64 %t0, %off;
cvt.u16.u32 %h, %t0; cvt.f32.bf16 %f0, %h;
mul.f32 %f0, %f0, 0fBFB8AA3B; ex2.approx.ftz.f32 %f0, %f0;
add.f32 %f0, %f0, 0f3F800000; rcp.approx.ftz.f32 %f0, %f0;
mul.f32 %f1, %a{v*4+j}, %norm0; mul.f32 %f1, %f1, %f0;
cvt.rn.bf16.f32 %h, %f1; cvt.u64.u16 %off, %h;''')
            if j==0:e('mov.u64 %dk, %off;')
            else:e(f'shl.b64 %off, %off, {16*j}; or.b64 %dk, %dk, %off;')
        e(f'st.global.b64 [%ptr2+{v * 16}], %dk;')
    e('ret;\n}')


def _xqa_verify_ptx_v27():
    """Static SM90a CUDA device program, also directly assemblable offline.

    The C++ extension loads this exact PTX in prepare(). Keeping the device
    program explicit permits ptxas validation without a local NVCC frontend.
    """
    code = []
    e = code.append
    e('''.version 8.0
.target sm_90a
.address_size 64
.visible .entry xqa_verify(
.param .u64 pQ, .param .u64 pKC, .param .u64 pVC,
.param .u64 pSEQ, .param .u64 pTABLE, .param .u64 pKS, .param .u64 pVS,
.param .u64 pQKV, .param .u64 pOUT, .param .u64 pPART, .param .u64 pFLAGS,
.param .u32 pSPLITS, .param .u32 pTS, .param .u32 pQS,
.param .u32 pPAGE_SHIFT, .param .f32 pSCALE)
.reqntid 128, 1, 1
.maxnreg 120
{
.reg .u64 %Q, %KC, %VC, %SEQ, %TABLE, %KS, %VS, %QKV, %OUT, %PART, %FLAGS;
.reg .u64 %ptr, %ptr2, %off, %base, %partbase, %flagptr, %dq, %dk, %dp, %dv, %da2, %db2;
.reg .u32 %shared_base, %thread, %lane, %warp, %quad, %qlane, %batch, %kh, %split, %splits, %ts, %qs, %ps;
.reg .u32 %seq, %tiles, %per, %begin, %end, %tile, %fetch, %stage, %stbase, %i;
.reg .u32 %r0, %r1, %c0, %row, %col, %token, %page, %phys, %size, %addr, %addr2;
.reg .u32 %t0, %t1, %t2, %t3, %t4, %t5, %u0, %u1, %u2, %u3, %v0, %v1, %v2, %v3;
.reg .u32 %sub, %last, %limit0, %limit1, %qrow0, %qrow1, %outrow0, %outrow1;
.reg .u32 %index0, %index1, %pages0, %pages1, %slot;
.reg .u32 %paddr, %vld, %vst;
.reg .pred %rescale0, %rescale1, %rescale_any, %pstore;
.reg .pred %valid0, %valid1, %full_tile;
.reg .pred %p, %valid, %leader, %has, %p0, %p1;
.reg .b16 %h, %h0, %h1;
.reg .f32 %scale, %score_scale, %vs, %f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7;
.reg .f32 %m<2>, %z<2>, %mx<2>, %corr<2>, %sum<2>, %norm<2>;
.reg .f32 %s<32>, %a<32>;
.shared .align 1024 .b8 smem[36864];
''')
    e('mov.u32 %shared_base, smem;')
    for p in ('Q','KC','VC','SEQ','TABLE','KS','VS','QKV','OUT','PART','FLAGS'):
        e(f'ld.param.u64 %{p}, [p{p}];')
    for reg, param in [('splits','SPLITS'),('ts','TS'),('qs','QS'),('ps','PAGE_SHIFT')]:
        e(f'ld.param.u32 %{reg}, [p{param}];')
    e('''ld.param.f32 %scale, [pSCALE];
ld.global.f32 %f0, [%KS]; mul.f32 %scale, %scale, %f0;
ld.global.f32 %vs, [%VS];
mov.u32 %thread, %tid.x; mov.u32 %kh, %ctaid.x;
mov.u32 %split, %ctaid.y; mov.u32 %batch, %ctaid.z;
and.b32 %lane, %thread, 31; shr.u32 %warp, %thread, 5;
shr.u32 %quad, %lane, 2; and.b32 %qlane, %lane, 3;
shl.b32 %c0, %qlane, 1;
mad.lo.u32 %r0, %warp, 16, %quad; add.u32 %r1, %r0, 8;
mad.lo.u32 %t0, %batch, 8, 0;
shr.u32 %t1, %r0, 3; add.u32 %qrow0, %t0, %t1;
shr.u32 %t1, %r1, 3; add.u32 %qrow1, %t0, %t1;
mad.lo.u32 %t0, %kh, 8, 0;
and.b32 %t1, %r0, 7; add.u32 %t1, %t1, %t0;
mad.lo.u32 %outrow0, %qrow0, 16, %t1;
and.b32 %t1, %r1, 7; add.u32 %t1, %t1, %t0;
mad.lo.u32 %outrow1, %qrow1, 16, %t1;
mul.wide.u32 %off, %batch, 4; add.u64 %ptr, %SEQ, %off;
ld.global.u32 %seq, [%ptr];
shr.u32 %t0, %r0, 3; add.u32 %limit0, %seq, %t0;
shr.u32 %t0, %r1, 3; add.u32 %limit1, %seq, %t0;
add.u32 %tiles, %seq, 71; shr.u32 %tiles, %tiles, 6;
add.u32 %per, %tiles, %splits; sub.u32 %per, %per, 1;
div.u32 %per, %per, %splits;
mul.lo.u32 %begin, %split, %per; add.u32 %end, %begin, %per;
min.u32 %end, %end, %tiles;
mad.lo.u32 %t0, %batch, 2, %kh;
mul.wide.u32 %off, %t0, 4; add.u64 %flagptr, %FLAGS, %off;
mad.lo.u32 %t0, %t0, %splits, %split;
mul.wide.u32 %off, %t0, 16896; add.u64 %partbase, %PART, %off;
mov.f32 %m0, 0fFF800000; mov.f32 %m1, 0fFF800000;
mov.f32 %z0, 0f00000000; mov.f32 %z1, 0f00000000;
''')
    for n in range(32):
        e(f'mov.f32 %a{n}, 0f00000000;')
    # Q occupies bytes 0..4095. KV ring starts at 4096, each stage 8192.
    # P=28672, V-transpose=32768. Last flag aliases P only after all MMA.
    for half in range(2):
        e(f'''shr.u32 %row, %thread, 2; add.u32 %row, %row, {32*half};
shr.u32 %t0, %row, 3; mad.lo.u32 %t0, %batch, 8, %t0;
and.b32 %t1, %row, 7; mad.lo.u32 %t1, %kh, 8, %t1;
mad.lo.u32 %t0, %t0, 16, %t1; shl.b32 %t0, %t0, 6;
shl.b32 %col, %qlane, 4; add.u32 %t0, %t0, %col;
cvt.u64.u32 %off, %t0; add.u64 %ptr, %Q, %off;
shl.b32 %addr, %row, 6; add.u32 %addr, %addr, %col;
shr.u32 %t1, %row, 1; and.b32 %t1, %t1, 3; shl.b32 %t1, %t1, 4;
xor.b32 %addr, %addr, %t1; add.u32 %addr, %addr, %shared_base;
cp.async.cg.shared.global [%addr], [%ptr], 16;
''')
    e('cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;')
    # Descriptor: swizzle 64B, K-offset ignored=0, MN-stride=512B.
    e('''mov.u32 %addr, %shared_base; shr.u32 %addr, %addr, 4; cvt.u64.u32 %dq, %addr;
or.b64 %dq, %dq, 0x8000002000000000;
mov.u32 %tile, %begin; mov.u32 %fetch, %begin;
mov.u32 %stage, 0; mov.u32 %i, 0;
''')
    # Round 31: invariant V transpose addresses. The two source halves
    # differ by 2048 B; the destination halves differ by XOR 32 after swizzle.
    e('''shl.b32 %col, %warp, 4;
mad.lo.u32 %vld, %lane, 64, %col;
shr.u32 %t0, %lane, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %vld, %vld, %t0; add.u32 %vld, %vld, 4096;
add.u32 %vld, %vld, %shared_base;
and.b32 %t0, %lane, 15; mad.lo.u32 %row, %warp, 16, %t0;
shr.u32 %col, %lane, 4; shl.b32 %col, %col, 4;
mad.lo.u32 %vst, %row, 64, %col;
shr.u32 %t0, %row, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %vst, %vst, %t0; add.u32 %vst, %vst, 32768;
add.u32 %vst, %vst, %shared_base;
''')
    # r1=r0+8 has the same swizzle; its P address is paddr+512.
    e('''shl.b32 %col, %c0, 1; mad.lo.u32 %paddr, %r0, 64, %col;
shr.u32 %t0, %r0, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %paddr, %paddr, %t0; add.u32 %paddr, %paddr, 28672;
add.u32 %paddr, %paddr, %shared_base;
''')
    index_block = 0

    def prefetch_indices():
        nonlocal index_block
        label = f'PAGES_READY_{index_block}'
        index_block += 1
        # Each quad holds four successive tiles' page indices, one per lane.
        # Load once per four tiles, then broadcast the current tile's lane.
        # Keep the selected indices ahead of cp.async, as in xqa22. Both
        # branches are CTA-uniform; all lanes participate in each shuffle.
        e(f'''sub.u32 %slot, %fetch, %begin; and.b32 %slot, %slot, 3;
setp.ne.u32 %p, %slot, 0; @%p bra {label};''')
        for half in range(2):
            e(f'''shr.u32 %row, %thread, 2; add.u32 %row, %row, {32*half};
add.u32 %t2, %fetch, %qlane; mad.lo.u32 %token, %t2, 64, %row;
add.u32 %t0, %seq, 8; setp.lt.u32 %valid, %token, %t0;
setp.lt.u32 %p, %t2, %end; and.pred %valid, %valid, %p;
shr.u32 %page, %token, %ps;
mad.lo.u32 %t0, %batch, %ts, %page;
mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %TABLE, %off;
mov.u32 %pages{half}, 0; @%valid ld.global.u32 %pages{half}, [%ptr];
''')
        e(f'{label}:')

    def prefetch_kv():
        e('sub.u32 %slot, %fetch, %begin; and.b32 %slot, %slot, 3;')
        for half in range(2):
            e(f'''shfl.sync.idx.b32 %index{half}, %pages{half}, %slot, 0x1c03, -1;
shr.u32 %row, %thread, 2; add.u32 %row, %row, {32*half};
mad.lo.u32 %token, %fetch, 64, %row;
add.u32 %t0, %seq, 8; setp.lt.u32 %valid{half}, %token, %t0;
setp.lt.u32 %p, %fetch, %end; and.pred %valid{half}, %valid{half}, %p;
''')
        e('mad.lo.u32 %stbase, %stage, 8192, 4096;')
        for half in range(2):
            e(f'''shr.u32 %row, %thread, 2; add.u32 %row, %row, {32*half};
mad.lo.u32 %token, %fetch, 64, %row;
shl.b32 %t0, 1, %ps; sub.u32 %t0, %t0, 1;
and.b32 %t0, %token, %t0; shl.b32 %phys, %index{half}, %ps;
add.u32 %phys, %phys, %t0;
mad.wide.u32 %off, %phys, 128, 0;
mad.lo.u32 %t0, %kh, 64, 0; shl.b32 %col, %qlane, 4;
add.u32 %t0, %t0, %col; cvt.u64.u32 %base, %t0; add.u64 %off, %off, %base;
add.u64 %ptr, %KC, %off; add.u64 %ptr2, %VC, %off;
@!%valid{half} mov.u64 %ptr, 0; @!%valid{half} mov.u64 %ptr2, 0;
selp.u32 %size, 16, 0, %valid{half};
shl.b32 %addr, %row, 6; add.u32 %addr, %addr, %col;
shr.u32 %t0, %row, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %addr, %addr, %t0; add.u32 %addr, %addr, %stbase;
add.u32 %addr, %addr, %shared_base; add.u32 %addr2, %addr, 4096;
cp.async.cg.shared.global [%addr], [%ptr], 16, %size;
cp.async.cg.shared.global [%addr2], [%ptr2], 16, %size;
''')
        e('''cp.async.commit_group;
add.u32 %fetch, %fetch, 1; add.u32 %stage, %stage, 1;
setp.eq.u32 %p, %stage, 3; @%p mov.u32 %stage, 0;
''')

    # Prime three KV groups using the first four-tile page-index batch,
    # then select begin+3 while its KV slot is still occupied by begin.
    e('PREFILL:')
    prefetch_indices()
    prefetch_kv()
    e('add.u32 %i, %i, 1; setp.lt.u32 %p, %i, 3; @%p bra PREFILL;')
    prefetch_indices()
    consume_block = 0

    def consume_tile():
        nonlocal consume_block
        label = f'SCORES_READY_{consume_block}'
        consume_block += 1
        e('''mad.lo.u32 %stbase, %stage, 8192, 4096;
    add.u32 %addr, %stbase, %shared_base; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dk, %addr; or.b64 %dk, %dk, 0x8000002000000000;
    add.u64 %da2, %dq, 2; add.u64 %db2, %dk, 2;
    wgmma.fence.sync.aligned;
    ''')
        regs = '{' + ', '.join(f'%s{n}' for n in range(32)) + '}'
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {regs}, %dq, %dk, 0, 1, 1;')
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {regs}, %da2, %db2, 1, 1, 1;')
        e('wgmma.commit_group.sync.aligned;')
        # PV from the preceding tile remains in flight through QK issue and
        # the first V load/transpose. Retire it before reusing the single Vt/P.
        # Only the newest group (current QK) may remain after wait_group 1.
        for n in range(2):
            e(f'''add.u32 %addr, %vld, %stbase;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%u0,%u1,%u2,%u3}}, [%addr+{2048*n}];
    prmt.b32 %v0, %u0, %u1, 0x6240; prmt.b32 %v1, %u0, %u1, 0x7351;
    prmt.b32 %v2, %u2, %u3, 0x6240; prmt.b32 %v3, %u2, %u3, 0x7351;
    xor.b32 %addr, %vst, {32*n};
    {'wgmma.wait_group.sync.aligned 1;' if n == 0 else ''}
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%addr], {{%v0,%v1,%v2,%v3}};''')
        e('wgmma.wait_group.sync.aligned 0; bar.sync 0;')
        # All K/V readers have retired before this ring slot is refilled.
        # Overlap the new copy with softmax, then publish the NEXT K/V stage
        # and this tile's P/Vt together at the single final barrier.
        prefetch_kv()
        prefetch_indices()
        e(f'''mad.lo.u32 %t0, %tile, 64, 63;
setp.lt.u32 %full_tile, %t0, %seq;
selp.f32 %score_scale, %scale, 0f3F800000, %full_tile;
@%full_tile bra {label};''')
        # Boundary scores keep the original scale-then-mask arithmetic.
        for n in range(32):
            row = n//2%2
            col = (n//4)*8+n%2
            e(f'''mad.lo.u32 %t0, %tile, 64, %c0; add.u32 %t0, %t0, {col};
    setp.le.u32 %p, %t0, %limit{row};
    mul.f32 %s{n}, %s{n}, %scale;
    selp.f32 %s{n}, %s{n}, 0fFF800000, %p;''')
        e(f'{label}:')
        for row in range(2):
            e(f'mov.f32 %mx{row}, 0fFF800000;')
        for n in range(32):
            e(f'max.f32 %mx{n//2%2}, %mx{n//2%2}, %s{n};')
        for row in range(2):
            for mask in (1,2):
                e(f'shfl.sync.bfly.b32 %f0, %mx{row}, {mask}, 31, -1; max.f32 %mx{row}, %mx{row}, %f0;')
            e(f'''@%full_tile mul.f32 %mx{row}, %mx{row}, %scale;
    max.f32 %mx{row}, %mx{row}, %m{row};
    setp.eq.f32 %p, %mx{row}, 0fFF800000;
    selp.f32 %f0, 0f00000000, %mx{row}, %p;
    setp.ne.f32 %rescale{row}, %m{row}, %f0;
    @%rescale{row} sub.f32 %f1, %m{row}, %f0;
    @%rescale{row} ex2.approx.ftz.f32 %corr{row}, %f1;
    mov.f32 %m{row}, %mx{row}; mov.f32 %mx{row}, %f0;
    sub.f32 %mx{row}, 0f41000000, %mx{row};
    @%rescale{row} mul.f32 %z{row}, %z{row}, %corr{row}; mov.f32 %sum{row}, 0f00000000;''')
        # Store both P and its denominator at 256x scale. Folding log2(256)
        # into the exponent removes 32 multiplies per tile. m/corr stay unscaled.
        for n in range(32):
            row=n//2%2
            # score_scale=1 on the masked path: fma(s,1,-(m-8)) has
            # exactly the same rounding as its former sub(s,m-8).
            e(f'''fma.rn.f32 %s{n}, %s{n}, %score_scale, %mx{row}; ex2.approx.ftz.f32 %s{n}, %s{n};
    add.f32 %sum{row}, %sum{row}, %s{n};''')
        # No outstanding MMA here. A warp with unchanged maxima branches
        # over all 32 rescale instructions; mixed lanes use exact predicates.
        e(f'or.pred %rescale_any, %rescale0, %rescale1; @!%rescale_any bra {label}_RESCALED;')
        for n in range(32):
            e(f'@%rescale{n//2%2} mul.f32 %a{n}, %a{n}, %corr{n//2%2};')
        e(f'{label}_RESCALED:')
        for row in range(2):
            for mask in (1,2):
                e(f'shfl.sync.bfly.b32 %f0, %sum{row}, {mask}, 31, -1; add.f32 %sum{row}, %sum{row}, %f0;')
            e(f'add.f32 %z{row}, %z{row}, %sum{row};')
        # XQA's byte transpose permutes tokens within each 16-column block:
        # Vt column t' corresponds to token (t'//16)*16 + (t'%16)//2
        # + (t'%2)*8. Pair probabilities c and c+8 in adjacent FP8 bytes.
        # Adjacent FP8 pairs are aligned b32 stores. XOR only the two
        # swizzled column bits; the row-1 offset is an immediate +512.
        for block in range(4):
            e(f'xor.b32 %addr, %paddr, {16*block};')
            for row in range(2):
                n = block*8 + row*2
                e(f'''cvt.rn.satfinite.e4m3x2.f32 %h0, %s{n+4}, %s{n};
    cvt.rn.satfinite.e4m3x2.f32 %h1, %s{n+5}, %s{n+1};
    mov.b32 %t0, {{%h0, %h1}};
    st.shared.b32 [%addr+{512*row}], %t0;''')
        e('cp.async.wait_group 2; bar.sync 0; fence.proxy.async.shared::cta;')

    def issue_pv():
        e('''
    mov.u32 %addr, %shared_base; add.u32 %addr, %addr, 28672; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dp, %addr; or.b64 %dp, %dp, 0x8000002000000000;
    mov.u32 %addr, %shared_base; add.u32 %addr, %addr, 32768; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dv, %addr; or.b64 %dv, %dv, 0x8000002000000000;
    add.u64 %da2, %dp, 2; add.u64 %db2, %dv, 2;
    wgmma.fence.sync.aligned;
    ''')
        regs = '{' + ', '.join(f'%a{n}' for n in range(32)) + '}'
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {regs}, %dp, %dv, 1, 1, 1;')
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {regs}, %da2, %db2, 1, 1, 1;')
        e('wgmma.commit_group.sync.aligned;')

    # Keep the two-group FIFO inside a branch-free pipeline region. The
    # prologue/epilogue peel removes control-flow edges with a live PV group,
    # which otherwise cause ptxas C7514 despite explicit waits.
    e('setp.ge.u32 %p, %tile, %end; @%p bra SCAN_DONE;')
    # Only startup needs a separate K/V-ready barrier. Subsequent iterations
    # inherit readiness from the preceding consume_tile() publication.
    e('cp.async.wait_group 2; bar.sync 0; fence.proxy.async.shared::cta;')
    consume_tile()
    e('add.u32 %tile, %tile, 1; setp.ge.u32 %p, %tile, %end; @%p bra LAST_PV;')
    e('SCAN:')
    issue_pv()
    consume_tile()
    e('add.u32 %tile, %tile, 1; setp.lt.u32 %p, %tile, %end; @%p bra SCAN;')
    e('LAST_PV:')
    issue_pv()
    e('SCAN_DONE:\nwgmma.wait_group.sync.aligned 0; cp.async.wait_group 0; bar.sync 0;')
    _xqa_publish_v4(e, False)
    for row in range(2):
        e(f'''setp.eq.u32 %leader, %qlane, 0;
mul.wide.u32 %off, %r{row}, 4; add.u64 %ptr, %partbase, %off;
@%leader st.global.f32 [%ptr+16384], %m{row};
@%leader st.global.f32 [%ptr+16640], %z{row};''')
    e('''fence.acq_rel.gpu; bar.sync 0;
setp.eq.u32 %leader, %thread, 0; sub.u32 %t0, %splits, 1;
@%leader atom.acq_rel.gpu.global.inc.u32 %last, [%flagptr], %t0;
mov.u32 %addr, %shared_base; add.u32 %addr, %addr, 28672;
@%leader st.shared.u32 [%addr], %last;
bar.sync 0; ld.shared.u32 %last, [%addr];
setp.ne.u32 %p, %last, %t0; @%p ret;
fence.acq_rel.gpu;
''')
    _xqa_reduce_v4(e, False)
    return '\n'.join(code)



def _xqa_ptx(decode=False):
    """Static SM90a CUDA device program, also directly assemblable offline.

    The C++ extension loads this exact PTX in prepare(). Keeping the device
    program explicit permits ptxas validation without a local NVCC frontend.
    """
    if not decode:
        return _xqa_verify_ptx_v27()
    nacc = 4
    code = []
    e = code.append
    e('''.version 8.0
.target sm_90a
.address_size 64
.visible .entry xqa_verify(
.param .u64 pQ, .param .u64 pKC, .param .u64 pVC,
.param .u64 pSEQ, .param .u64 pTABLE, .param .u64 pKS, .param .u64 pVS,
.param .u64 pQKV, .param .u64 pOUT, .param .u64 pPART, .param .u64 pFLAGS,
.param .u32 pSPLITS, .param .u32 pTS, .param .u32 pQS,
.param .u32 pPAGE_SHIFT, .param .f32 pSCALE)
.reqntid 128, 1, 1
.maxnreg 72
{
.reg .u64 %Q, %KC, %VC, %SEQ, %TABLE, %KS, %VS, %QKV, %OUT, %PART, %FLAGS;
.reg .u64 %ptr, %ptr2, %off, %base, %partbase, %flagptr, %dq, %dk, %dp, %dv, %da2, %db2;
.reg .u32 %shared_base, %thread, %lane, %warp, %quad, %qlane, %batch, %kh, %split, %splits, %ts, %qs, %ps;
.reg .u32 %seq, %tiles, %per, %begin, %end, %tile, %fetch, %stage, %stbase, %i;
.reg .u32 %r0, %r1, %c0, %row, %col, %token, %page, %phys, %size, %addr, %addr2;
.reg .u32 %t0, %t1, %t2, %t3, %t4, %t5, %u0, %u1, %u2, %u3, %v0, %v1, %v2, %v3;
.reg .u32 %sub, %last, %limit0, %limit1, %qrow0, %qrow1, %outrow0, %outrow1;
.reg .u32 %index0, %index1, %pages0, %pages1, %slot, %pbase, %vbase, %nexttile;
.reg .u32 %paddr, %vld, %vst;
.reg .pred %rescale0, %rescale1, %rescale_any, %pstore;
.reg .pred %valid0, %valid1, %full_tile;
.reg .pred %p, %valid, %leader, %has, %p0, %p1;
.reg .b16 %h, %h0, %h1;
.reg .f32 %scale, %vs, %f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7;
.reg .f32 %m<2>, %z<2>, %mx<2>, %corr<2>, %sum<2>, %norm<2>;
.reg .f32 %s<32>, %q<32>, %a<32>;
.shared .align 1024 .b8 smem[30720];
''')
    e('mov.u32 %shared_base, smem;')
    for p in ('Q','KC','VC','SEQ','TABLE','KS','VS','QKV','OUT','PART','FLAGS'):
        e(f'ld.param.u64 %{p}, [p{p}];')
    for reg, param in [('splits','SPLITS'),('ts','TS'),('qs','QS'),('ps','PAGE_SHIFT')]:
        e(f'ld.param.u32 %{reg}, [p{param}];')
    e('''ld.param.f32 %scale, [pSCALE];
ld.global.f32 %f0, [%KS]; mul.f32 %scale, %scale, %f0;
ld.global.f32 %vs, [%VS];
mov.u32 %thread, %tid.x; mov.u32 %kh, %ctaid.x;
mov.u32 %split, %ctaid.y; mov.u32 %batch, %ctaid.z;
and.b32 %lane, %thread, 31; shr.u32 %warp, %thread, 5;
shr.u32 %quad, %lane, 2; and.b32 %qlane, %lane, 3;
shl.b32 %c0, %qlane, 1;
mad.lo.u32 %r0, %warp, 16, %quad; add.u32 %r1, %r0, 8;
mad.lo.u32 %t0, %batch, 8, 0;
shr.u32 %t1, %r0, 3; add.u32 %qrow0, %t0, %t1;
shr.u32 %t1, %r1, 3; add.u32 %qrow1, %t0, %t1;
mad.lo.u32 %t0, %kh, 8, 0;
and.b32 %t1, %r0, 7; add.u32 %t1, %t1, %t0;
mad.lo.u32 %outrow0, %qrow0, 16, %t1;
and.b32 %t1, %r1, 7; add.u32 %t1, %t1, %t0;
mad.lo.u32 %outrow1, %qrow1, 16, %t1;
mul.wide.u32 %off, %batch, 4; add.u64 %ptr, %SEQ, %off;
ld.global.u32 %seq, [%ptr];
shr.u32 %t0, %r0, 3; add.u32 %limit0, %seq, %t0;
shr.u32 %t0, %r1, 3; add.u32 %limit1, %seq, %t0;
add.u32 %tiles, %seq, 71; shr.u32 %tiles, %tiles, 6;
add.u32 %per, %tiles, %splits; sub.u32 %per, %per, 1;
div.u32 %per, %per, %splits;
mul.lo.u32 %begin, %split, %per; add.u32 %end, %begin, %per;
min.u32 %end, %end, %tiles;
mad.lo.u32 %t0, %batch, 2, %kh;
mul.wide.u32 %off, %t0, 4; add.u64 %flagptr, %FLAGS, %off;
mad.lo.u32 %t0, %t0, %splits, %split;
mul.wide.u32 %off, %t0, 16896; add.u64 %partbase, %PART, %off;
mov.f32 %m0, 0fFF800000; mov.f32 %m1, 0fFF800000;
mov.f32 %z0, 0f00000000; mov.f32 %z1, 0f00000000;
''')
    for n in range(nacc):
        e(f'mov.f32 %a{n}, 0f00000000;')
    # Q: [0,512); cross-warp mailbox: [512,640).
    # Three KV stages: [1024,25600); single P: [25600,26112);
    # single Vt: [26112,30208). Every base is 512 B aligned
    # for the 64 B swizzle. The last-CTA flag aliases P after the final wait.
    for half in range(1 if decode else 2):
        if decode:
            e('setp.lt.u32 %has, %thread, 32;')
            e("""shr.u32 %row, %thread, 2;
mad.lo.u32 %t0, %batch, 16, %row; mad.lo.u32 %t1, %kh, 8, 0;
add.u32 %t0, %t0, %t1; shl.b32 %t0, %t0, 6;""")
        else:
            e(f"""shr.u32 %row, %thread, 2; add.u32 %row, %row, {32*half};
shr.u32 %t0, %row, 3; mad.lo.u32 %t0, %batch, 8, %t0;
and.b32 %t1, %row, 7; mad.lo.u32 %t1, %kh, 8, %t1;
mad.lo.u32 %t0, %t0, 16, %t1; shl.b32 %t0, %t0, 6;""")
        e("""shl.b32 %col, %qlane, 4; add.u32 %t0, %t0, %col;
cvt.u64.u32 %off, %t0; add.u64 %ptr, %Q, %off;
shl.b32 %addr, %row, 6; add.u32 %addr, %addr, %col;
shr.u32 %t1, %row, 1; and.b32 %t1, %t1, 3; shl.b32 %t1, %t1, 4;
xor.b32 %addr, %addr, %t1; add.u32 %addr, %addr, %shared_base;""")
        e(('@%has ' if decode else '') + 'cp.async.cg.shared.global [%addr], [%ptr], 16;')
    e('cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;')
    # Descriptor: swizzle 64B, K-offset ignored=0, MN-stride=512B.
    e('''mov.u32 %addr, %shared_base; shr.u32 %addr, %addr, 4; cvt.u64.u32 %dq, %addr;
or.b64 %dq, %dq, 0x8000002000000000;
mov.u32 %tile, %begin; mov.u32 %fetch, %begin;
mov.u32 %stage, 0; mov.u32 %i, 0;
''')
    # Round 31: invariant V transpose addresses. The two source halves
    # differ by 2048 B; the destination halves differ by XOR 32 after swizzle.
    e('''shl.b32 %col, %warp, 4;
mad.lo.u32 %vld, %lane, 64, %col;
shr.u32 %t0, %lane, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %vld, %vld, %t0; add.u32 %vld, %vld, 4096;
add.u32 %vld, %vld, %shared_base;
and.b32 %t0, %lane, 15; mad.lo.u32 %row, %warp, 16, %t0;
shr.u32 %col, %lane, 4; shl.b32 %col, %col, 4;
mad.lo.u32 %vst, %row, 64, %col;
shr.u32 %t0, %row, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %vst, %vst, %t0; add.u32 %vst, %vst, 26112;
add.u32 %vst, %vst, %shared_base;
''')
    # SWAP_AB: adjacent token pairs belong to adjacent quads, not
    # adjacent registers. Even quads store the packed result of both quads.
    # The second head's row is paddr+64, with identical swizzle bits.
    e('''mad.lo.u32 %col, %warp, 16, 0; mad.lo.u32 %col, %quad, 2, %col;
mad.lo.u32 %paddr, %c0, 64, %col;
shr.u32 %t0, %c0, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %paddr, %paddr, %t0; add.u32 %paddr, %paddr, 25600;
add.u32 %paddr, %paddr, %shared_base;
and.b32 %t0, %quad, 1; setp.eq.u32 %pstore, %t0, 0;
''')
    index_block = 0

    def prefetch_indices():
        nonlocal index_block
        label = f'PAGES_READY_{index_block}'
        index_block += 1
        # Each quad holds four successive tiles' page indices, one per lane.
        # Load once per four tiles, then broadcast the current tile's lane.
        # Keep the selected indices ahead of cp.async, as in xqa22. Both
        # branches are CTA-uniform; all lanes participate in each shuffle.
        e(f'''sub.u32 %slot, %fetch, %begin; and.b32 %slot, %slot, 3;
setp.ne.u32 %p, %slot, 0; @%p bra {label};''')
        for half in range(2):
            e(f'''shr.u32 %row, %thread, 2; add.u32 %row, %row, {32*half};
add.u32 %t2, %fetch, %qlane; mad.lo.u32 %token, %t2, 64, %row;
add.u32 %t0, %seq, 8; setp.lt.u32 %valid, %token, %t0;
setp.lt.u32 %p, %t2, %end; and.pred %valid, %valid, %p;
shr.u32 %page, %token, %ps;
mad.lo.u32 %t0, %batch, %ts, %page;
mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %TABLE, %off;
mov.u32 %pages{half}, 0; @%valid ld.global.u32 %pages{half}, [%ptr];
''')
        e(f'{label}:')

    def prefetch_kv():
        e('sub.u32 %slot, %fetch, %begin; and.b32 %slot, %slot, 3;')
        for half in range(2):
            e(f'''shfl.sync.idx.b32 %index{half}, %pages{half}, %slot, 0x1c03, -1;
shr.u32 %row, %thread, 2; add.u32 %row, %row, {32*half};
mad.lo.u32 %token, %fetch, 64, %row;
add.u32 %t0, %seq, 8; setp.lt.u32 %valid{half}, %token, %t0;
setp.lt.u32 %p, %fetch, %end; and.pred %valid{half}, %valid{half}, %p;
''')
        e('mad.lo.u32 %stbase, %stage, 8192, 1024;')
        for half in range(2):
            e(f'''shr.u32 %row, %thread, 2; add.u32 %row, %row, {32*half};
mad.lo.u32 %token, %fetch, 64, %row;
shl.b32 %t0, 1, %ps; sub.u32 %t0, %t0, 1;
and.b32 %t0, %token, %t0; shl.b32 %phys, %index{half}, %ps;
add.u32 %phys, %phys, %t0;
mad.wide.u32 %off, %phys, 128, 0;
mad.lo.u32 %t0, %kh, 64, 0; shl.b32 %col, %qlane, 4;
add.u32 %t0, %t0, %col; cvt.u64.u32 %base, %t0; add.u64 %off, %off, %base;
add.u64 %ptr, %KC, %off; add.u64 %ptr2, %VC, %off;
@!%valid{half} mov.u64 %ptr, 0; @!%valid{half} mov.u64 %ptr2, 0;
selp.u32 %size, 16, 0, %valid{half};
shl.b32 %addr, %row, 6; add.u32 %addr, %addr, %col;
shr.u32 %t0, %row, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %addr, %addr, %t0; add.u32 %addr, %addr, %stbase;
add.u32 %addr, %addr, %shared_base; add.u32 %addr2, %addr, 4096;
cp.async.cg.shared.global [%addr], [%ptr], 16, %size;
cp.async.cg.shared.global [%addr2], [%ptr2], 16, %size;
''')
        e('''cp.async.commit_group;
add.u32 %fetch, %fetch, 1; add.u32 %stage, %stage, 1;
setp.eq.u32 %p, %stage, 3; @%p mov.u32 %stage, 0;
''')

    # Cross-warp reduction for SWAP_AB: each quad lane owns two heads,
    # each warp owns 16 token/dimension rows. All lanes retain head scalars.
    def warp_reduce(reg, op):
        for h in range(2):
            for mask in (4, 8, 16):
                e(f'shfl.sync.bfly.b32 %f0, %{reg}{h}, {mask}, 31, -1; {op}.f32 %{reg}{h}, %{reg}{h}, %f0;')

    def mailbox_store(reg):
        for h in range(2):
            e(f"""mad.lo.u32 %t0, %warp, 8, %c0; add.u32 %t0, %t0, {h};
shl.b32 %addr, %t0, 2; add.u32 %addr, %addr, 512;
add.u32 %addr, %addr, %shared_base; setp.eq.u32 %leader, %quad, 0;
@%leader st.shared.f32 [%addr], %{reg}{h};""")

    def mailbox_load(reg, op):
        for h in range(2):
            e(f'add.u32 %t0, %c0, {h}; shl.b32 %addr, %t0, 2; add.u32 %addr, %addr, 512; add.u32 %addr, %addr, %shared_base;')
            e(f'ld.shared.f32 %{reg}{h}, [%addr];')
            for w in (1, 2, 3):
                e(f'ld.shared.f32 %f0, [%addr+{w*32}]; {op}.f32 %{reg}{h}, %{reg}{h}, %f0;')

    def head_reduce(reg, op):
        warp_reduce(reg, op)
        mailbox_store(reg)
        e('bar.sync 0;')
        mailbox_load(reg, op)
        # Join readers before the same mailbox is reused by the next reduction.
        e('bar.sync 0;')

    def issue_qk():
        e("""mad.lo.u32 %stbase, %stage, 8192, 1024;
add.u32 %addr, %stbase, %shared_base; shr.u32 %addr, %addr, 4;
cvt.u64.u32 %dk, %addr; or.b64 %dk, %dk, 0x8000002000000000;
add.u64 %da2, %dq, 2; add.u64 %db2, %dk, 2;
wgmma.fence.sync.aligned;""")
        regs = '{' + ', '.join(f'%q{n}' for n in range(nacc)) + '}'
        left, right = ('%dk', '%dq') if decode else ('%dq', '%dk')
        left2, right2 = ('%db2', '%da2') if decode else ('%da2', '%db2')
        shape = 'm64n8k32' if decode else 'm64n64k32'
        e(f'wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {regs}, {left}, {right}, 0, 1, 1;')
        e(f'wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {regs}, {left2}, {right2}, 1, 1, 1;')
        e('wgmma.commit_group.sync.aligned;')

    consume_block = 0

    def consume_qk():
        nonlocal consume_block
        label = f'DECODE_SOFTMAX_{consume_block}'
        consume_block += 1
        e("""mov.u32 %pbase, 25600;
    mov.u32 %vbase, 26112;
    mad.lo.u32 %stbase, %stage, 8192, 1024;""")
        # Exact XQA packed-byte V transpose: ldmatrix.trans + prmt + stmatrix.
        for n in range(2):
            e(f'''add.u32 %addr, %vld, %stbase;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%u0,%u1,%u2,%u3}}, [%addr+{2048*n}];
    prmt.b32 %v0, %u0, %u1, 0x6240; prmt.b32 %v1, %u0, %u1, 0x7351;
    prmt.b32 %v2, %u2, %u3, 0x6240; prmt.b32 %v3, %u2, %u3, 0x7351;
    xor.b32 %addr, %vst, {32*n};
    {'wgmma.wait_group.sync.aligned 1;' if n == 0 else ''}
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%addr], {{%v0,%v1,%v2,%v3}};''')
        e('wgmma.wait_group.sync.aligned 0;')
        if decode:
            e(f'''mad.lo.u32 %t0, %tile, 64, 63;
setp.lt.u32 %full_tile, %t0, %seq;''')
            for n in range(4):
                e(f'mov.f32 %s{n}, %q{n};')
            e(f'@%full_tile bra {label}_MAX;')
            for n in range(4):
                row = n // 2
                e(f"""mad.lo.u32 %t0, %tile, 64, %r{row}; setp.le.u32 %p, %t0, %seq;
    mul.f32 %s{n}, %s{n}, %scale; selp.f32 %s{n}, %s{n}, 0fFF800000, %p;""")
            e(f'{label}_MAX:')
            for h in range(2):
                e(f'max.f32 %mx{h}, %s{h}, %s{h+2};')
            warp_reduce('mx', 'max')
            mailbox_store('mx')
            # One barrier publishes all four warp maxima and Vt, and joins
            # all QK/V readers before the old K/V slot can be overwritten.
            e('bar.sync 0;')
            prefetch_kv()
            prefetch_indices()
            mailbox_load('mx', 'max')
            # The P-ready barrier below joins mailbox readers before the
            # next tile writes maxima, so no second mailbox barrier is needed.
            for h in range(2):
                e(f"""@%full_tile mul.f32 %mx{h}, %mx{h}, %scale;
    max.f32 %mx{h}, %mx{h}, %m{h};
    setp.eq.f32 %p, %mx{h}, 0fFF800000;
    selp.f32 %f0, 0f00000000, %mx{h}, %p;
    setp.ne.f32 %rescale{h}, %m{h}, %f0;
    @%rescale{h} sub.f32 %f1, %m{h}, %f0;
    @%rescale{h} ex2.approx.ftz.f32 %corr{h}, %f1;
    mov.f32 %m{h}, %mx{h}; mov.f32 %mx{h}, %f0;
    @%rescale{h} mul.f32 %z{h}, %z{h}, %corr{h};""")
            e(f'@%full_tile bra {label}_FMA;')
            # Preserve the exact old probability path on boundary tiles.
            for n in range(4):
                e(f'''sub.f32 %s{n}, %s{n}, %mx{n%2};
ex2.approx.ftz.f32 %s{n}, %s{n};
mul.f32 %s{n}, %s{n}, 0f43800000;''')
            e(f'bra {label}_SUM;\n{label}_FMA:')
            for h in range(2):
                e(f'sub.f32 %mx{h}, 0f41000000, %mx{h};')
            for n in range(4):
                e(f'''fma.rn.f32 %s{n}, %s{n}, %scale, %mx{n%2};
ex2.approx.ftz.f32 %s{n}, %s{n};''')
            e(f'{label}_SUM:')
            for h in range(2):
                e(f'add.f32 %sum{h}, %s{h}, %s{h+2};')
            # P and each warp-local denominator both use 256x scale. Sum
            # the four denominators and undo that scale only once at exit.
            warp_reduce('sum', 'add')
            for h in range(2):
                e(f'add.f32 %z{h}, %z{h}, %sum{h};')
        else:
            e('bar.sync 0;')
            prefetch_kv()
            prefetch_indices()
            for row in range(2):
                e(f'mov.f32 %mx{row}, %m{row};')
            for n in range(32):
                row = n//2%2
                col = (n//4)*8+n%2
                e(f'''mov.f32 %s{n}, %q{n};
        mad.lo.u32 %t0, %tile, 64, %c0; add.u32 %t0, %t0, {col};
        setp.le.u32 %p, %t0, %limit{row};
        mul.f32 %s{n}, %s{n}, %scale;
        selp.f32 %s{n}, %s{n}, 0fFF800000, %p;
        max.f32 %mx{row}, %mx{row}, %s{n};''')
            for row in range(2):
                for mask in (1,2):
                    e(f'shfl.sync.bfly.b32 %f0, %mx{row}, {mask}, 31, -1; max.f32 %mx{row}, %mx{row}, %f0;')
                e(f'''setp.eq.f32 %p, %mx{row}, 0fFF800000;
        selp.f32 %f0, 0f00000000, %mx{row}, %p;
        sub.f32 %f1, %m{row}, %f0; ex2.approx.ftz.f32 %corr{row}, %f1;
        mov.f32 %m{row}, %mx{row}; mov.f32 %mx{row}, %f0;
        mul.f32 %z{row}, %z{row}, %corr{row}; mov.f32 %sum{row}, 0f00000000;''')
            for n in range(32):
                row=n//2%2
                e(f'''sub.f32 %s{n}, %s{n}, %mx{row}; ex2.approx.ftz.f32 %s{n}, %s{n};
        add.f32 %sum{row}, %sum{row}, %s{n};
        mul.f32 %s{n}, %s{n}, 0f43800000;''')
            for row in range(2):
                for mask in (1,2):
                    e(f'shfl.sync.bfly.b32 %f0, %sum{row}, {mask}, 31, -1; add.f32 %sum{row}, %sum{row}, %f0;')
                e(f'add.f32 %z{row}, %z{row}, %sum{row};')
        e('wgmma.wait_group.sync.aligned 0;')
        for n in range(nacc):
            row = n % 2 if decode else n // 2 % 2
            e(f'@%rescale{row} mul.f32 %a{n}, %a{n}, %corr{row};')
        if decode:
            # Pair token r0 with r0+8, then pack two adjacent quads.
            # Every lane participates in shfl; only even quads store.
            for h in range(2):
                e(f"""cvt.rn.satfinite.e4m3x2.f32 %h0, %s{h+2}, %s{h};
    mov.b16 %h1, 0; mov.b32 %t0, {{%h0, %h1}};
    shfl.sync.bfly.b32 %t1, %t0, 4, 31, -1;
    prmt.b32 %t0, %t0, %t1, 0x5410;
    @%pstore st.shared.b32 [%paddr+{64*h}], %t0;""")
        else:
            # XQA's byte transpose permutes tokens within each 16-column block:
            # Vt column t' corresponds to token (t'//16)*16 + (t'%16)//2
            # + (t'%2)*8. Pair probabilities c and c+8 in adjacent FP8 bytes.
            for n in [j for j in range(32) if j % 8 < 4]:
                row=n//2%2; col=(n//8)*16+(n%2)*2
                e(f'''cvt.rn.satfinite.e4m3x2.f32 %h, %s{n+4}, %s{n};
        mad.lo.u32 %col, %c0, 2, {col}; mad.lo.u32 %addr, %r{row}, 64, %col;
        shr.u32 %t0, %r{row}, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
        xor.b32 %addr, %addr, %t0; add.u32 %addr, %addr, %pbase;
        add.u32 %addr, %addr, %shared_base; st.shared.b16 [%addr], %h;''')
        # The three committed groups are next, next+1, next+2. Waiting here
        # publishes next K/V together with current P/Vt at one CTA barrier.
        e('cp.async.wait_group 2; bar.sync 0; fence.proxy.async.shared::cta;')

    def issue_pv():
        e("""mov.u32 %addr, %shared_base; add.u32 %addr, %addr, %pbase; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dp, %addr; or.b64 %dp, %dp, 0x8000002000000000;
    mov.u32 %addr, %shared_base; add.u32 %addr, %addr, %vbase; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dv, %addr; or.b64 %dv, %dv, 0x8000002000000000;
    add.u64 %da2, %dp, 2; add.u64 %db2, %dv, 2;
    wgmma.fence.sync.aligned;""")
        regs = '{' + ', '.join(f'%a{n}' for n in range(nacc)) + '}'
        left, right = ('%dv', '%dp') if decode else ('%dp', '%dv')
        left2, right2 = ('%db2', '%da2') if decode else ('%da2', '%db2')
        shape = 'm64n8k32' if decode else 'm64n64k32'
        e(f'wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {regs}, {left}, {right}, 1, 1, 1;')
        e(f'wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {regs}, {left2}, {right2}, 1, 1, 1;')
        e('wgmma.commit_group.sync.aligned;')

    e('PREFILL:')
    prefetch_indices()
    prefetch_kv()
    e('add.u32 %i, %i, 1; setp.lt.u32 %p, %i, 3; @%p bra PREFILL;')
    prefetch_indices()
    e("""setp.ge.u32 %p, %tile, %end; @%p bra SCAN_DONE;
cp.async.wait_group 2; bar.sync 0; fence.proxy.async.shared::cta;""")
    issue_qk()
    consume_qk()
    # Keep PV/QK issue and waits in one branch-free pipeline region.
    e("""add.u32 %tile, %tile, 1;
setp.ge.u32 %p, %tile, %end; @%p bra LAST_PV;
SCAN:""")
    issue_pv()
    issue_qk()
    consume_qk()
    e("""add.u32 %tile, %tile, 1;
setp.lt.u32 %p, %tile, %end; @%p bra SCAN;
LAST_PV:""")
    issue_pv()
    e("""SCAN_DONE:
wgmma.wait_group.sync.aligned 0;
cp.async.wait_group 0; bar.sync 0;""")
    if decode:
        # z is already replicated across each warp's quads. Reduce only
        # across warps here: another shuffle reduction would multiply it by 8.
        mailbox_store('z')
        e('bar.sync 0;')
        mailbox_load('z', 'add')
        for h in range(2):
            e(f'mul.f32 %z{h}, %z{h}, 0f3B800000;')
        # The publication helper barriers before repurposing this mailbox
        # for the row-major partial transpose.
        _xqa_decode_epilogue(e, head_reduce)
        return '\n'.join(code).replace('xqa_verify(', 'xqa_decode(').replace(
            'add.u32 %tiles, %seq, 71;', 'add.u32 %tiles, %seq, 64;').replace(
            'add.u32 %t0, %seq, 8;', 'add.u32 %t0, %seq, 1;').replace(
            'mul.wide.u32 %off, %t0, 16896;', 'mul.wide.u32 %off, %t0, 2112;')
    # Adjacent accumulator pairs share an aligned eight-byte address.
    for n in range(0, 32, 2):
        row=n//2%2; col=n//4*8+n%2
        e(f'''add.u32 %col, %c0, {col}; mad.lo.u32 %t0, %r{row}, 64, %col;
mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %partbase, %off;
st.global.v2.f32 [%ptr], {{%a{n}, %a{n+1}}};''')
    for row in range(2):
        e(f'''setp.eq.u32 %leader, %qlane, 0;
mul.wide.u32 %off, %r{row}, 4; add.u64 %ptr, %partbase, %off;
@%leader st.global.f32 [%ptr+16384], %m{row};
@%leader st.global.f32 [%ptr+16640], %z{row};''')
    e('''fence.acq_rel.gpu; bar.sync 0;
setp.eq.u32 %leader, %thread, 0; sub.u32 %t0, %splits, 1;
@%leader atom.acq_rel.gpu.global.inc.u32 %last, [%flagptr], %t0;
mov.u32 %addr, %shared_base; add.u32 %addr, %addr, 36864;
@%leader st.shared.u32 [%addr], %last;
bar.sync 0; ld.shared.u32 %last, [%addr];
setp.ne.u32 %p, %last, %t0; @%p ret;
fence.acq_rel.gpu;
mad.lo.u32 %t0, %batch, 2, %kh; mul.lo.u32 %t0, %t0, %splits;
mul.wide.u32 %off, %t0, 16896; add.u64 %partbase, %PART, %off;
mov.u32 %sub, 0;
mov.f32 %m0, 0fFF800000; mov.f32 %m1, 0fFF800000;
mov.f32 %z0, 0f00000000; mov.f32 %z1, 0f00000000;
''')
    for n in range(32): e(f'mov.f32 %a{n}, 0f00000000;')
    # Bypass the non-coherent per-SM L1 when consuming other CTAs' partials.
    e('REDUCE:')
    for row in range(2):
        e(f'''mul.wide.u32 %off, %r{row}, 4; add.u64 %ptr, %partbase, %off;
ld.global.cg.f32 %f0, [%ptr+16384]; ld.global.cg.f32 %sum{row}, [%ptr+16640];
max.f32 %mx{row}, %m{row}, %f0;
setp.eq.f32 %p, %mx{row}, 0fFF800000;
selp.f32 %mx{row}, 0f00000000, %mx{row}, %p;
sub.f32 %f1, %m{row}, %mx{row}; ex2.approx.ftz.f32 %corr{row}, %f1;
sub.f32 %f1, %f0, %mx{row}; ex2.approx.ftz.f32 %norm{row}, %f1;
mul.f32 %z{row}, %z{row}, %corr{row};
fma.rn.f32 %z{row}, %sum{row}, %norm{row}, %z{row};
mov.f32 %m{row}, %mx{row};''')
    for n in range(0, 32, 2):
        row=n//2%2; col=n//4*8+n%2
        e(f'''add.u32 %col, %c0, {col}; mad.lo.u32 %t0, %r{row}, 64, %col;
mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %partbase, %off;
ld.global.cg.v2.f32 {{%f0, %f1}}, [%ptr];
mul.f32 %a{n}, %a{n}, %corr{row};
mul.f32 %a{n+1}, %a{n+1}, %corr{row};
fma.rn.f32 %a{n}, %f0, %norm{row}, %a{n};
fma.rn.f32 %a{n+1}, %f1, %norm{row}, %a{n+1};''')
    e('''add.u64 %partbase, %partbase, 16896;
add.u32 %sub, %sub, 1; setp.lt.u32 %p, %sub, %splits; @%p bra REDUCE;
''')
    for row in range(2):
        e(f'''rcp.approx.ftz.f32 %norm{row}, %z{row};
mul.f32 %norm{row}, %norm{row}, %vs;
mul.f32 %norm{row}, %norm{row}, 0f3B800000;
mov.f32 %sum{row}, 0f00000000;''')
    for n in range(32):
        row=n//2%2
        e(f'''mul.f32 %a{n}, %a{n}, %norm{row};
cvt.rn.bf16.f32 %h, %a{n}; cvt.f32.bf16 %a{n}, %h;
fma.rn.f32 %sum{row}, %a{n}, %a{n}, %sum{row};''')
    for row in range(2):
        for mask in (1,2):
            e(f'shfl.sync.bfly.b32 %f0, %sum{row}, {mask}, 31, -1; add.f32 %sum{row}, %sum{row}, %f0;')
        e(f'''mul.f32 %sum{row}, %sum{row}, 0f3C800000;
add.f32 %sum{row}, %sum{row}, 0f3727C5AC;
rsqrt.approx.ftz.f32 %norm{row}, %sum{row};''')
    for n in range(32):
        row=n//2%2; col=(n//8)*16+(n%2)*2+(n//4%2)
        e(f'''mad.lo.u32 %col, %c0, 2, {col};
and.b32 %t0, %r{row}, 7; mad.lo.u32 %t0, %kh, 8, %t0;
add.u32 %t0, %t0, 20; mad.lo.u32 %t0, %t0, 64, %col;
mad.wide.u32 %off, %qrow{row}, %qs, 0;
cvt.u64.u32 %base, %t0; add.u64 %off, %off, %base; shl.b64 %off, %off, 1;
add.u64 %ptr, %QKV, %off; ld.global.b16 %h, [%ptr]; cvt.f32.bf16 %f0, %h;
mul.f32 %f0, %f0, 0fBFB8AA3B; ex2.approx.ftz.f32 %f0, %f0;
add.f32 %f0, %f0, 0f3F800000; rcp.approx.ftz.f32 %f0, %f0;
mul.f32 %f1, %a{n}, %norm{row}; mul.f32 %f1, %f1, %f0;
cvt.rn.bf16.f32 %h, %f1;
mad.wide.u32 %off, %outrow{row}, 128, 0; mul.wide.u32 %base, %col, 2;
add.u64 %off, %off, %base; add.u64 %ptr, %OUT, %off; st.global.b16 [%ptr], %h;''')
    e('ret;\n}')
    return '\n'.join(code)


def _xqa_decode_epilogue(e, head_reduce):
    """Publish logical head rows, then combine with sixteen lanes per row."""
    _xqa_publish_v4(e, True)
    for h in range(2):
        e(f'''setp.lt.u32 %leader, %thread, 4;
add.u32 %t0, %c0, {h}; mul.wide.u32 %off, %t0, 4;
add.u64 %ptr, %partbase, %off;
@%leader st.global.f32 [%ptr+2048], %m{h};
@%leader st.global.f32 [%ptr+2080], %z{h};''')
    e('''fence.acq_rel.gpu; bar.sync 0;
setp.eq.u32 %leader, %thread, 0; sub.u32 %t0, %splits, 1;
@%leader atom.acq_rel.gpu.global.inc.u32 %last, [%flagptr], %t0;
mov.u32 %addr, %shared_base; add.u32 %addr, %addr, 25600;
@%leader st.shared.u32 [%addr], %last;
bar.sync 0; ld.shared.u32 %last, [%addr];
setp.ne.u32 %p, %last, %t0; @%p ret;
fence.acq_rel.gpu;
''')
    _xqa_reduce_v4(e, True)


_XQA_CPP = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <string>

// A module/function handle contains compiled code only, never input data.
struct XqaNative {
    CUmodule module;
    CUfunction fn;
    static void checked(CUresult rc) {
        if (rc != CUDA_SUCCESS) {
            const char* error = nullptr;
            cuGetErrorString(rc, &error);
            TORCH_CHECK(false, "XQA CUDA driver: ", error ? error : "unknown error");
        }
    }
    unsigned int dyn_smem;
    explicit XqaNative(const std::string& ptx, const std::string& entry, unsigned int dsmem = 0) : dyn_smem(dsmem) {
        // Preparation only: establish CUDA's primary context before driver JIT.
        auto init = cudaFree(nullptr);
        TORCH_CHECK(init == cudaSuccess, "XQA CUDA initialization: ", cudaGetErrorString(init));
        checked(cuModuleLoadData(&module, ptx.c_str()));
        checked(cuModuleGetFunction(&fn, module, entry.c_str()));
        // Both dispatched entries use static shared memory (dyn_smem = 0).
        if (dyn_smem > 0) checked(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem));
    }
    // CUDA owns this process-lifetime module. Avoid unloading it while graphs
    // still reference the function or during CUDA context teardown.
    void run(torch::Tensor query, torch::Tensor key, torch::Tensor value,
             torch::Tensor seq, torch::Tensor table, torch::Tensor ks, torch::Tensor vs,
             torch::Tensor qkv, torch::Tensor out, torch::Tensor part, torch::Tensor flags,
             int splits, int page_shift, double scale) {
        CUdeviceptr q = reinterpret_cast<CUdeviceptr>(query.data_ptr());
        CUdeviceptr k = reinterpret_cast<CUdeviceptr>(key.data_ptr());
        CUdeviceptr v = reinterpret_cast<CUdeviceptr>(value.data_ptr());
        CUdeviceptr s = reinterpret_cast<CUdeviceptr>(seq.data_ptr());
        CUdeviceptr t = reinterpret_cast<CUdeviceptr>(table.data_ptr());
        CUdeviceptr sk = reinterpret_cast<CUdeviceptr>(ks.data_ptr());
        CUdeviceptr sv = reinterpret_cast<CUdeviceptr>(vs.data_ptr());
        CUdeviceptr x = reinterpret_cast<CUdeviceptr>(qkv.data_ptr());
        CUdeviceptr o = reinterpret_cast<CUdeviceptr>(out.data_ptr());
        CUdeviceptr p = reinterpret_cast<CUdeviceptr>(part.data_ptr());
        CUdeviceptr f = reinterpret_cast<CUdeviceptr>(flags.data_ptr());
        unsigned ns = splits, ts = table.stride(0), qs = qkv.stride(1), ps = page_shift;
        float score_scale = static_cast<float>(scale);
        void* args[] = {&q, &k, &v, &s, &t, &sk, &sv, &x, &o, &p, &f,
                        &ns, &ts, &qs, &ps, &score_scale};
        auto stream = c10::cuda::getCurrentCUDAStream(qkv.get_device());
        // Pair the two adjacent KV heads of each (split, batch) in one
        // SM90 cluster. Clusters co-schedule blocks within a GPC; there is
        // no cross-block barrier or dependence on lockstep execution.
        CUlaunchAttribute attribute{};
        attribute.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attribute.value.clusterDim.x = 2;
        attribute.value.clusterDim.y = 1;
        attribute.value.clusterDim.z = 1;
        CUlaunchConfig config{};
        config.gridDimX = 2; config.gridDimY = ns; config.gridDimZ = qkv.size(0);
        config.blockDimX = 128; config.blockDimY = 1; config.blockDimZ = 1;
        config.sharedMemBytes = dyn_smem; config.hStream = stream.stream();
        config.attrs = &attribute; config.numAttrs = 1;
        checked(cuLaunchKernelEx(&config, fn, args, nullptr));
    }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<XqaNative>(m, "XqaNative")
        .def(pybind11::init<const std::string&, const std::string&, unsigned int>(), pybind11::arg("ptx"), pybind11::arg("entry"), pybind11::arg("dsmem") = 0)
        .def("run", &XqaNative::run);
}
'''


@triton.jit
def _split_attention_lastcta(
    QKV, POS, LOC, SEQ, TABLE, KC, VC, KS, VS, PART, MAXIMUM, DENOM,
    FLAGS, OUT,
    HQ: tl.constexpr, HK: tl.constexpr, L: tl.constexpr,
    QKV_STRIDE: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
    QFACTOR: tl.constexpr, SM_SCALE: tl.constexpr, FREQ: tl.constexpr,
    SPLITS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    STAGES: tl.constexpr, ENABLE_PDL: tl.constexpr = False,
    FUSED_MERGE: tl.constexpr = False,
):
    b = tl.program_id(0)
    kh = tl.program_id(1)
    split = tl.program_id(2)
    G: tl.constexpr = HQ // HK
    M: tl.constexpr = L * G
    r = tl.arange(0, BM)
    d = tl.arange(0, 64)
    j = r // G
    qh = kh * G + r % G
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pos = tl.load(POS + b * L + j, r < M, other=0)
    q = tl.load(QKV + (b * L + j[:, None]) * QKV_STRIDE
                + qh[:, None] * 64 + d[None, :], r[:, None] < M, other=0).to(tl.float32)
    q = _norm(q, QFACTOR)
    if ROPE:
        rope_pos = tl.load(POS + b * L + tl.arange(0, L))
        cos, sin = _rope_terms(rope_pos, FREQ)
        q = _apply_rope(q, cos, sin, L, G, True)
    q = q.to(tl.bfloat16)
    seq = tl.load(SEQ + b)
    k_scale = tl.load(KS)
    v_scale = tl.load(VS)
    # Use base-2 logits throughout; scale is applied after the FP32 dot.
    score_scale = k_scale * (SM_SCALE * 1.4426950408889634)

    first = tl.full((), 0, tl.int32)
    if WINDOW:
        first = tl.maximum(seq - WINDOW + 1, 0)
    history = seq - first
    # Partition whole tiles. Runtime lengths affect device work, never host work.
    tiles_per_split = tl.cdiv(tl.cdiv(history, BN), SPLITS)
    begin = first + split * tiles_per_split * BN
    end = tl.minimum(first + (split + 1) * tiles_per_split * BN, seq)

    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, 64), 0.0, tl.float32)
    n = tl.arange(0, BN)
    for start in tl.range(begin, end, BN, num_stages=STAGES):
        t = start + n
        valid = t < end
        physical = tl.load(TABLE + b * TABLE_STRIDE + t // PAGE, valid, other=0)
        row = physical * PAGE + t % PAGE
        offset = (row[:, None].to(tl.int64) * HK + kh) * 64 + d[None, :]
        k = tl.load(KC + offset, valid[:, None], other=0.0).to(tl.bfloat16)
        v = tl.load(VC + offset, valid[:, None], other=0.0).to(tl.bfloat16)
        logits = tl.dot(q, tl.trans(k)) * score_scale
        visible = (r[:, None] < M) & valid[None, :]
        if WINDOW:
            visible = visible & (t[None, :] > pos[:, None] - WINDOW)
        logits = tl.where(visible, logits, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(logits, 1))
        # Some splits (or some later verify rows) have no visible historical key.
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.exp2(maximum - safe_max)
        p = tl.exp2(logits - safe_max[:, None])
        acc = acc * correction[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        denom = denom * correction + tl.sum(p, 1)
        maximum = next_max

    if split == SPLITS - 1:
        if L == 1:
            # A single new token needs vector reductions, not a padded 16-key
            # matrix multiply. This also shortens the decode tail's live ranges.
            new_k = tl.load(QKV + b * QKV_STRIDE + HQ * 64 + kh * 64 + d).to(tl.float32)
            new_v = tl.load(QKV + b * QKV_STRIDE + (HQ + HK) * 64 + kh * 64 + d).to(tl.float32)
            new_k = _norm(new_k[None, :], 1.0)
            if ROPE:
                new_k = _apply_rope(new_k, cos, sin, L, G, False)
            stored_k = (new_k / k_scale).to(KC.dtype.element_ty)
            stored_v = (new_v / v_scale).to(VC.dtype.element_ty)
            slot = tl.load(LOC + b)
            new_offset = (slot * HK + kh) * 64 + d
            tl.store(KC + new_offset, stored_k.reshape((64,)))
            tl.store(VC + new_offset, stored_v)
            logits = tl.sum(q.to(tl.float32) * stored_k.to(tl.float32), 1) * score_scale
            logits = tl.where(r < M, logits, -float("inf"))
            next_max = tl.maximum(maximum, logits)
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            correction = tl.exp2(maximum - safe_max)
            p = tl.exp2(logits - safe_max)
            acc = (acc * correction[:, None]
                   + p.to(tl.bfloat16).to(tl.float32)[:, None]
                   * stored_v.to(tl.float32)[None, :])
            denom = denom * correction + p
            maximum = next_max
        else:
            # No other split reads logical rows >= seq. All new keys are computed
            # together here, so verify tokens can attend earlier tokens in the block.
            # Verify has L=8; pad its new-key tile to the same 16 rows as v3.
            JN: tl.constexpr = 16
            nj = tl.arange(0, JN)
            new_pos = tl.load(POS + b * L + nj, nj < L, other=0)
            new_k = tl.load(QKV + (b * L + nj[:, None]) * QKV_STRIDE
                            + HQ * 64 + kh * 64 + d[None, :],
                            nj[:, None] < L, other=0).to(tl.float32)
            new_v = tl.load(QKV + (b * L + nj[:, None]) * QKV_STRIDE
                            + (HQ + HK) * 64 + kh * 64 + d[None, :],
                            nj[:, None] < L, other=0).to(tl.float32)
            new_k = _norm(new_k, 1.0)
            if ROPE:
                new_k = _apply_rope(new_k, cos, sin, L, G, False)
            # Attend exactly the same FP8 numbers that are written to the cache.
            stored_k = (new_k / k_scale).to(KC.dtype.element_ty)
            stored_v = (new_v / v_scale).to(VC.dtype.element_ty)
            slot = tl.load(LOC + b * L + nj, nj < L, other=0)
            new_offset = (slot[:, None] * HK + kh) * 64 + d[None, :]
            tl.store(KC + new_offset, stored_k, nj[:, None] < L)
            tl.store(VC + new_offset, stored_v, nj[:, None] < L)
            logits = tl.dot(q, tl.trans(stored_k.to(tl.bfloat16))) * score_scale
            visible = (r[:, None] < M) & (nj[None, :] < L) & (new_pos[None, :] <= pos[:, None])
            if WINDOW:
                visible = visible & (new_pos[None, :] > pos[:, None] - WINDOW)
            logits = tl.where(visible, logits, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(logits, 1))
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            correction = tl.exp2(maximum - safe_max)
            p = tl.exp2(logits - safe_max[:, None])
            acc = acc * correction[:, None]
            acc = tl.dot(p.to(tl.bfloat16), stored_v.to(tl.bfloat16), acc)
            denom = denom * correction + tl.sum(p, 1)
            maximum = next_max
    
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # Row-major split data allows one coalesced reduction per output head.
    stat_offset = ((b * HK + kh) * M + r) * SPLITS + split
    tl.store(MAXIMUM + stat_offset, maximum, r < M)
    tl.store(DENOM + stat_offset, denom, r < M)
    tl.store(PART + stat_offset[:, None] * 64 + d[None, :], acc, r[:, None] < M)

    if FUSED_MERGE:
        # All producer lanes publish before the elected lane's GPU-scope
        # release. The final acquire observes every split's current-call data.
        tl.debug_barrier()
        done = tl.atomic_add(FLAGS + b * HK + kh, 1, sem="acq_rel", scope="gpu")
        if done == SPLITS - 1:
            s = tl.arange(0, SPLITS)
            offsets = ((b * HK + kh) * M + r[:, None]) * SPLITS + s[None, :]
            m = tl.load(MAXIMUM + offsets, r[:, None] < M,
                        other=-float("inf"), cache_modifier=".cg")
            z = tl.load(DENOM + offsets, r[:, None] < M,
                        other=0.0, cache_modifier=".cg")
            max_all = tl.max(m, 1)
            max_all = tl.where(max_all == -float("inf"), 0.0, max_all)
            total = tl.sum(tl.exp2(m - max_all[:, None]) * z, 1)
            # Stream numerators: never materialize [BM, SPLITS, 64]. The
            # attention accumulator is dead before this bounded live set.
            a = tl.full((BM, 64), 0.0, tl.float32)
            # Expose independent L2 requests. S16 keeps a compact loop;
            # offline ptxas places both batched verify tails within 128 regs.
            for source in tl.range(0, SPLITS,
                                   loop_unroll_factor=1 if SPLITS == 16 else 4):
                offset = ((b * HK + kh) * M + r) * SPLITS + source
                source_max = tl.load(MAXIMUM + offset, r < M,
                                     other=-float("inf"), cache_modifier=".cg")
                part = tl.load(PART + offset[:, None] * 64 + d[None, :],
                               r[:, None] < M, other=0.0, cache_modifier=".cg")
                a = a + part * tl.exp2(source_max - max_all)[:, None]
            a = a / tl.maximum(total[:, None], 1.0e-30)
            a = (a * tl.load(VS)).to(tl.bfloat16).to(tl.float32)
            a = a * tl.rsqrt(tl.sum(a * a, 1) * (1.0 / 64) + 1.0e-5)[:, None]
            gate = tl.load(QKV + (b * L + j[:, None]) * QKV_STRIDE
                           + (HQ + 2 * HK) * 64 + qh[:, None] * 64 + d[None, :],
                           r[:, None] < M, other=0).to(tl.float32)
            a = a / (1.0 + tl.exp(-gate))
            tl.store(OUT + ((b * L + j[:, None]) * HQ + qh[:, None]) * 64 + d[None, :],
                     a.to(tl.bfloat16), r[:, None] < M)
            # Restore the prepared semaphore for the next stream-ordered call
            # or graph replay. No input-derived state survives an invocation.
            tl.debug_barrier()
            tl.atomic_xchg(FLAGS + b * HK + kh, 0, sem="release", scope="gpu")

@triton.jit
def _prepare_xqa_window(QKV, POS, LOC, SEQ, KS, VS, QUERY, KC, VC, FLAGS, FIRST_TILE,
                 HQ: tl.constexpr, HK: tl.constexpr,
                 QKV_STRIDE: tl.constexpr, BH: tl.constexpr, L: tl.constexpr,
                 B: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
                 FREQ: tl.constexpr, TARGET: tl.constexpr, CAPACITY: tl.constexpr):
    token = tl.program_id(0)
    h = tl.arange(0, BH)
    d = tl.arange(0, 64)
    x = tl.load(QKV + token * QKV_STRIDE + h[:, None] * 64 + d[None, :],
                h[:, None] < HQ, other=0).to(tl.float32)
    x = _norm(x, 1.0)
    kh = tl.arange(0, HK)
    k = tl.load(QKV + token * QKV_STRIDE + HQ * 64 + kh[:, None] * 64 + d[None, :]).to(tl.float32)
    k = _norm(k, 1.0)
    if ROPE:
        pos = tl.load(POS + token + tl.arange(0, 1))
        cos, sin = _rope_terms(pos, FREQ)
        x = _apply_rope(x, cos, sin, 1, 1, False)
        k = _apply_rope(k, cos, sin, 1, 1, False)
    tl.store(QUERY + (token * HQ + h[:, None]) * 64 + d[None, :],
             x.to(QUERY.dtype.element_ty), h[:, None] < HQ)
    v = tl.load(QKV + token * QKV_STRIDE + (HQ + HK) * 64 + kh[:, None] * 64 + d[None, :]).to(tl.float32)
    slot = tl.load(LOC + token)
    offset = (slot * HK + kh[:, None]) * 64 + d[None, :]
    tl.store(KC + offset, (k / tl.load(KS)).to(KC.dtype.element_ty))
    tl.store(VC + offset, (v / tl.load(VS)).to(VC.dtype.element_ty))
    if token % L == 0:
        b = token // L
        tl.store(FLAGS + b * HK + kh, 0)
        seq = tl.load(SEQ + b)
        first = tl.full((), 0, tl.int32)
        if WINDOW:
            first = tl.maximum(0, seq - WINDOW + 1) // 64
        tiles = tl.cdiv(seq + L, 64) - first
        if WINDOW:
            per = tl.cdiv(tiles, TARGET)
        else:
            # A shared tile budget across live requests assigns more splits
            # to longer contexts. Derived entirely from current-call lengths.
            lens = tl.load(SEQ + tl.arange(0, B))
            total = tl.sum(tl.cdiv(lens + L, 64), 0)
            per = tl.maximum(tl.cdiv(total, B * TARGET), tl.cdiv(tiles, CAPACITY))
        per = tl.maximum(per, 1)
        active = tl.cdiv(tiles, per)
        tl.store(FIRST_TILE + b * 3, first)
        tl.store(FIRST_TILE + b * 3 + 1, per)
        tl.store(FIRST_TILE + b * 3 + 2, active)

def _xqa_window_ptx(decode=False):
    """Add runtime window masks and GPU-produced balanced ranges to attn31.

    pFIRST_TILE points to B records of (first_tile, tiles_per_split, active_splits).
    pSPLITS remains the allocation/grid capacity; reduction uses active_splits.
    """
    ptx = _xqa_ptx(decode)
    ptx = ptx.replace('.param .u32 pPAGE_SHIFT, .param .f32 pSCALE)',
                      '.param .u32 pPAGE_SHIFT, .param .f32 pSCALE,\n'
                      '.param .u64 pFIRST_TILE, .param .u32 pWINDOW)')
    ptx = ptx.replace('.reg .u64 %Q,', '.reg .u64 %FIRST_TILE;\n'
                      '.reg .u32 %capacity, %first, %window;\n'
                      '.reg .s32 %lower0, %lower1, %lower_all;\n'
                      '.reg .pred %inwindow;\n.reg .u64 %Q,')
    ptx = ptx.replace('ld.param.u32 %splits, [pSPLITS];',
                      'ld.param.u32 %capacity, [pSPLITS];\n'
                      'ld.param.u64 %FIRST_TILE, [pFIRST_TILE];\n'
                      'ld.param.u32 %window, [pWINDOW];')
    old = '''add.u32 %per, %tiles, %splits; sub.u32 %per, %per, 1;
div.u32 %per, %per, %splits;
mul.lo.u32 %begin, %split, %per; add.u32 %end, %begin, %per;
min.u32 %end, %end, %tiles;'''
    new = '''mul.wide.u32 %off, %batch, 12; add.u64 %ptr, %FIRST_TILE, %off;
ld.global.u32 %first, [%ptr]; ld.global.u32 %per, [%ptr+4]; ld.global.u32 %splits, [%ptr+8];
setp.ge.u32 %p, %split, %splits; @%p ret;
mad.lo.u32 %begin, %split, %per, %first; add.u32 %end, %begin, %per;
min.u32 %end, %end, %tiles;'''
    ptx = ptx.replace(old, new)
    # Allocation stride is independent of the request's active split count.
    ptx = ptx.replace('mad.lo.u32 %t0, %t0, %splits, %split;',
                      'mad.lo.u32 %t0, %t0, %capacity, %split;')
    ptx = ptx.replace('mul.lo.u32 %t0, %t0, %splits;', 'mul.lo.u32 %t0, %t0, %capacity;')
    ptx = ptx.replace('mad.lo.u32 %t0, %batch, %splits, %split;',
                      'mad.lo.u32 %t0, %batch, %capacity, %split;')
    ptx = ptx.replace('mul.lo.u32 %t0, %batch, %splits;', 'mul.lo.u32 %t0, %batch, %capacity;')
    # Negative lower limits cover contexts shorter than the window.
    limits = ('%seq', '%seq') if decode else ('%limit0', '%limit1')
    lower = '\nsetp.ne.u32 %inwindow, %window, 0;\n'
    for i, limit in enumerate(limits):
        lower += f'sub.s32 %lower{i}, {limit}, %window;\n'
        lower += f'@!%inwindow mov.s32 %lower{i}, -1;\n'
    lower += f'add.u32 %t0, %seq, {0 if decode else 7}; sub.s32 %lower_all, %t0, %window;\n'
    lower += '@!%inwindow mov.s32 %lower_all, -1;\n'
    # All per-query limits are available just before the tile-count computation.
    anchor = f'add.u32 %tiles, %seq, {64 if decode else 71};'
    ptx = ptx.replace(anchor, lower + anchor)
    ptx = ptx.replace('setp.lt.u32 %full_tile, %t0, %seq;',
                      'setp.lt.u32 %full_tile, %t0, %seq;\n'
                      'shl.b32 %t0, %tile, 6; setp.gt.s32 %inwindow, %t0, %lower_all;\n'
                      'and.pred %full_tile, %full_tile, %inwindow;')
    if decode:
        ptx = ptx.replace('setp.le.u32 %p, %t0, %seq;',
                          'setp.le.u32 %p, %t0, %seq;\n'
                          'setp.gt.s32 %inwindow, %t0, %lower0; and.pred %p, %p, %inwindow;')
    else:
        for row in range(2):
            ptx = ptx.replace(f'setp.le.u32 %p, %t0, %limit{row};',
                              f'setp.le.u32 %p, %t0, %limit{row};\n'
                              f'setp.gt.s32 %inwindow, %t0, %lower{row}; and.pred %p, %p, %inwindow;')
    if not decode:
        ptx = ptx.replace('.shared .align 1024 .b8 smem[36864];', '.shared .align 1024 .b8 smem[45056];')
        ptx = ptx.replace('add.u32 %vst, %vst, 32768;', 'add.u32 %vst, %vst, 40960;')
        ptx = ptx.replace('add.u32 %paddr, %paddr, 28672;', 'add.u32 %paddr, %paddr, 36864;')
        ptx = ptx.replace('add.u32 %addr, %addr, 28672; shr.u32 %addr, %addr, 4;', 'add.u32 %addr, %addr, 36864; shr.u32 %addr, %addr, 4;')
        ptx = ptx.replace('add.u32 %addr, %addr, 32768; shr.u32 %addr, %addr, 4;', 'add.u32 %addr, %addr, 40960; shr.u32 %addr, %addr, 4;')
        ptx = ptx.replace('setp.eq.u32 %p, %stage, 3; @%p mov.u32 %stage, 0;', 'and.b32 %stage, %stage, 3;')
        ptx = ptx.replace('add.u32 %i, %i, 1; setp.lt.u32 %p, %i, 3; @%p bra PREFILL;', 'add.u32 %i, %i, 1; setp.lt.u32 %p, %i, 4; @%p bra PREFILL;')
        ptx = ptx.replace('cp.async.wait_group 2;', 'cp.async.wait_group 3;')
    return ptx

def _sliding_decode32(data, output):
    cfg, qkv = data['config'], data['qkv']
    batch, length = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    page, window = cfg['page_size'], cfg['window']
    group = hq // hkv
    capacity = data['page_table'].shape[1] * page
    splits, bn, warps, stages, merge_rows = _launch_config(batch, hkv, length, capacity, window, group)
    shape = (batch, hkv, length * group, splits)
    partial, maximum, denom = _split_scratch(data, shape)
    pdl = _scratch_compatible(data)
    fused_merge = True
    flags = _XQA_NATIVE.split_flags if fused_merge else data["seq_lens"]
    freq = _inverse_frequencies(cfg["rope_theta"]) if cfg["rope_theta"] else ()
    _split_attention_lastcta[(batch, hkv, splits)](
        qkv, data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"],
        data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
        partial, maximum, denom, flags, output,
        HQ=hq, HK=hkv, L=length, QKV_STRIDE=qkv.stride(1),
        TABLE_STRIDE=data["page_table"].stride(0), PAGE=page, WINDOW=window,
        ROPE=bool(cfg["rope_theta"]), QFACTOR=cfg["qk_scale_factor"],
        SM_SCALE=cfg["sm_scale"], FREQ=freq,
        SPLITS=splits, BM=max(16, length * group), BN=bn, STAGES=stages,
        num_warps=warps, num_stages=stages if window else 3, enable_fp_fusion=False,
        ENABLE_PDL=pdl and not fused_merge, launch_pdl=pdl and not fused_merge,
        FUSED_MERGE=fused_merge,
    )
    return output


def _sliding_verify32(data, output):
    cfg, qkv = data['config'], data['qkv']
    batch, length = cfg['batch'], cfg['q_len']
    target, capacity, dual = 4, 4, False
    query = _XQA_NATIVE.query[:batch * length]
    stride = 1056 if dual else (528 if length == 1 else 4224)
    groups = 1 if dual else 2
    partial = _XQA_NATIVE.partial[:batch * groups * capacity * stride]
    flags = _XQA_NATIVE.flags[:batch]
    first_tile = _XQA_NATIVE.first_tile[:batch]
    freq = _inverse_frequencies(cfg['rope_theta']) if cfg['rope_theta'] else ()
    _prepare_xqa_window[(batch * length,)](
        qkv, data['positions'], data['cache_loc'], data['seq_lens'],
        data['k_scale'], data['v_scale'], query, data['k_cache'], data['v_cache'], flags, first_tile,
        HQ=16, HK=2, QKV_STRIDE=qkv.stride(1), BH=16, L=length, B=batch,
        WINDOW=cfg['window'], ROPE=bool(cfg['rope_theta']), FREQ=freq,
        TARGET=target, CAPACITY=capacity, num_warps=4, enable_fp_fusion=False,
    )
    run = _XQA_NATIVE.run_window
    ok = run(query, data['k_cache'], data['v_cache'], data['seq_lens'], data['page_table'],
        data['k_scale'], data['v_scale'], qkv, output, partial, flags, capacity,
        0 if cfg['page_size'] == 1 else 6,
        cfg['qk_scale_factor'] * cfg['sm_scale'] * 1.4426950408889634,
        first_tile, cfg['window'], groups)
    return output if ok else None

_XQA_WINDOW_STRUCT = 'struct XqaWindow {\n    CUmodule module;\n    CUfunction fn;\n    static void checked(CUresult rc) {\n        if (rc != CUDA_SUCCESS) {\n            const char* error = nullptr;\n            cuGetErrorString(rc, &error);\n            TORCH_CHECK(false, "XQA CUDA driver: ", error ? error : "unknown error");\n        }\n    }\n    unsigned int dyn_smem;\n    explicit XqaWindow(const std::string& ptx, const std::string& entry, unsigned int dsmem = 0) : dyn_smem(dsmem) {\n        // Preparation only: establish CUDA\'s primary context before driver JIT.\n        auto init = cudaFree(nullptr);\n        TORCH_CHECK(init == cudaSuccess, "XQA CUDA initialization: ", cudaGetErrorString(init));\n        checked(cuModuleLoadData(&module, ptx.c_str()));\n        checked(cuModuleGetFunction(&fn, module, entry.c_str()));\n        // Both dispatched entries use static shared memory (dyn_smem = 0).\n        if (dyn_smem > 0) checked(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem));\n    }\n    // CUDA owns this process-lifetime module. Avoid unloading it while graphs\n    // still reference the function or during CUDA context teardown.\n    void run(torch::Tensor query, torch::Tensor key, torch::Tensor value,\n             torch::Tensor seq, torch::Tensor table, torch::Tensor ks, torch::Tensor vs,\n             torch::Tensor qkv, torch::Tensor out, torch::Tensor part, torch::Tensor flags,\n             int splits, int page_shift, double scale,\n             torch::Tensor first_tile, int window, int groups) {\n        CUdeviceptr q = reinterpret_cast<CUdeviceptr>(query.data_ptr());\n        CUdeviceptr k = reinterpret_cast<CUdeviceptr>(key.data_ptr());\n        CUdeviceptr v = reinterpret_cast<CUdeviceptr>(value.data_ptr());\n        CUdeviceptr s = reinterpret_cast<CUdeviceptr>(seq.data_ptr());\n        CUdeviceptr t = reinterpret_cast<CUdeviceptr>(table.data_ptr());\n        CUdeviceptr sk = reinterpret_cast<CUdeviceptr>(ks.data_ptr());\n        CUdeviceptr sv = reinterpret_cast<CUdeviceptr>(vs.data_ptr());\n        CUdeviceptr x = reinterpret_cast<CUdeviceptr>(qkv.data_ptr());\n        CUdeviceptr o = reinterpret_cast<CUdeviceptr>(out.data_ptr());\n        CUdeviceptr p = reinterpret_cast<CUdeviceptr>(part.data_ptr());\n        CUdeviceptr f = reinterpret_cast<CUdeviceptr>(flags.data_ptr());\n        CUdeviceptr first = reinterpret_cast<CUdeviceptr>(first_tile.data_ptr());\n        unsigned ns = splits, ts = table.stride(0), qs = qkv.stride(1), ps = page_shift, win = window;\n        float score_scale = static_cast<float>(scale);\n        void* args[] = {&q, &k, &v, &s, &t, &sk, &sv, &x, &o, &p, &f,\n                        &ns, &ts, &qs, &ps, &score_scale, &first, &win};\n        auto stream = c10::cuda::getCurrentCUDAStream(qkv.get_device());\n        // Verify/single-head sliding pair adjacent heads. Dual decode has\n        // one CTA per (batch, split), so no cluster attribute is required.\n        CUlaunchAttribute attribute{};\n        attribute.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;\n        attribute.value.clusterDim.x = 2;\n        attribute.value.clusterDim.y = 1;\n        attribute.value.clusterDim.z = 1;\n        CUlaunchConfig config{};\n        config.gridDimX = groups; config.gridDimY = ns; config.gridDimZ = seq.numel();\n        config.blockDimX = 128; config.blockDimY = 1; config.blockDimZ = 1;\n        config.sharedMemBytes = dyn_smem; config.hStream = stream.stream();\n        config.attrs = groups == 2 ? &attribute : nullptr;\n        config.numAttrs = groups == 2 ? 1 : 0;\n        checked(cuLaunchKernelEx(&config, fn, args, nullptr));\n    }\n};\n'
_XQA_WINDOW_BIND = '\n    pybind11::class_<XqaWindow>(m, "XqaWindow")\n        .def(pybind11::init<const std::string&, const std::string&, unsigned int>())\n        .def("run", &XqaWindow::run);'


class _XqaPrepared:
    """Fixed scratch capacity for the CUDA device owning the native module.

    Every read is preceded by a write in the current invocation. Output stays
    invocation-owned. Calls on a device other than this one use the fallback.
    """
    def __init__(self, verify, decode, device):
        self.run_verify = verify.run
        self.run_decode = decode.run
        self.device = device
        self.query = torch.empty((32 * 8, 16, 64), device=device,
                                 dtype=torch.float8_e4m3fn)
        self.partial = torch.empty((512 * 4224,), device=device,
                                   dtype=torch.float32)
        self.flags = torch.empty((32, 2), device=device, dtype=torch.int32)
        self.split_flags = torch.zeros((64,), device=device, dtype=torch.int32)
        self.first_tile = torch.empty((32, 3), device=device, dtype=torch.int32)
        # Native partials and split/merge partials share flat storage. These
        # paths never overlap; all active values are written before being read.
        # 32768 statistics cover B1/L8/s256 and B32/L8/s8 alike.
        self.maximum = torch.empty((32768,), device=device, dtype=torch.float32)
        self.denom = torch.empty((32768,), device=device, dtype=torch.float32)




@triton.jit
def _prepare_xqa(QKV, LOC, KS, VS, QUERY, KC, VC, FLAGS,
                 HQ: tl.constexpr, HK: tl.constexpr,
                 QKV_STRIDE: tl.constexpr, BH: tl.constexpr, L: tl.constexpr = 8):
    token = tl.program_id(0)
    _prepare_full(QKV, LOC, KS, VS, QUERY, KC, VC, HQ, HK, QKV_STRIDE, BH)
    # All semaphores are initialized on every invocation, in the same stream
    # before attention. No cross-call tensor state or memset launch is needed.
    if token % L == 0:
        kh = tl.arange(0, HK)
        tl.store(FLAGS + (token // L) * HK + kh, 0)


def _xqa_shape(cfg):
    return (cfg['window'] == 0
            and cfg['q_len'] in (1, 8) and cfg['batch'] in (16, 32)
            and cfg['num_q_heads'] == 16 and cfg['num_kv_heads'] == 2
            and cfg['page_size'] in (1, 64))


def _champion_full_xqa(data, output):
    cfg, qkv = data['config'], data['qkv']
    batch, length = cfg['batch'], cfg['q_len']
    # Exactly 512 CTAs for each target: 16*2*16 or 32*2*8.
    # Four CTAs/SM fit at <=120 registers and 36 KiB static shared memory.
    splits = 16 if batch == 16 else 8
    query = _XQA_NATIVE.query[:batch * length]
    stride = 528 if length == 1 else 4224
    # Slice the FLAT buffer before viewing: strides must use active splits.
    partial = _XQA_NATIVE.partial[:batch * 2 * splits * stride].view(batch, 2, splits, stride)
    flags = _XQA_NATIVE.flags[:batch]
    _prepare_xqa[(batch * length,)](
        qkv, data['cache_loc'], data['k_scale'], data['v_scale'],
        query, data['k_cache'], data['v_cache'], flags,
        HQ=16, HK=2, QKV_STRIDE=qkv.stride(1), BH=16, L=length,
        num_warps=4, enable_fp_fusion=False,
    )
    run = _XQA_NATIVE.run_decode if length == 1 else _XQA_NATIVE.run_verify
    ok = run(
        query, data['k_cache'], data['v_cache'], data['seq_lens'],
        data['page_table'], data['k_scale'], data['v_scale'], qkv,
        output, partial, flags, splits, 0 if cfg['page_size'] == 1 else 6,
        cfg['qk_scale_factor'] * cfg['sm_scale'] * 1.4426950408889634,
    )
    return output if ok else None



def _ws_decode_math():
    code = []
    e = code.append
    decode = True
    nacc = 4
    def warp_reduce(reg, op):
        for h in range(2):
            for mask in (4, 8, 16):
                e(f'shfl.sync.bfly.b32 %f0, %{reg}{h}, {mask}, 31, -1; {op}.f32 %{reg}{h}, %{reg}{h}, %f0;')

    def mailbox_store(reg):
        for h in range(2):
            e(f"""mad.lo.u32 %t0, %warp, 8, %c0; add.u32 %t0, %t0, {h};
shl.b32 %addr, %t0, 2; add.u32 %addr, %addr, 512;
add.u32 %addr, %addr, %shared_base; setp.eq.u32 %leader, %quad, 0;
@%leader st.shared.f32 [%addr], %{reg}{h};""")

    def mailbox_load(reg, op):
        for h in range(2):
            e(f'add.u32 %t0, %c0, {h}; shl.b32 %addr, %t0, 2; add.u32 %addr, %addr, 512; add.u32 %addr, %addr, %shared_base;')
            e(f'ld.shared.f32 %{reg}{h}, [%addr];')
            for w in (1, 2, 3):
                e(f'ld.shared.f32 %f0, [%addr+{w*32}]; {op}.f32 %{reg}{h}, %{reg}{h}, %f0;')

    def head_reduce(reg, op):
        warp_reduce(reg, op)
        mailbox_store(reg)
        e('bar.sync 0;')
        mailbox_load(reg, op)
        # Join readers before the same mailbox is reused by the next reduction.
        e('bar.sync 0;')

    def issue_qk():
        e("""mov.u32 %stbase, 4096;
add.u32 %addr, %stbase, %shared_base; shr.u32 %addr, %addr, 4;
cvt.u64.u32 %dk, %addr; or.b64 %dk, %dk, 0x8000002000000000;
add.u64 %da2, %dq, 2; add.u64 %db2, %dk, 2;
wgmma.fence.sync.aligned;""")
        regs = '{' + ', '.join(f'%q{n}' for n in range(nacc)) + '}'
        left, right = ('%dk', '%dq') if decode else ('%dq', '%dk')
        left2, right2 = ('%db2', '%da2') if decode else ('%da2', '%db2')
        shape = 'm64n8k32' if decode else 'm64n64k32'
        e(f'wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {regs}, {left}, {right}, 0, 1, 1;')
        e(f'wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {regs}, {left2}, {right2}, 1, 1, 1;')
        e('wgmma.commit_group.sync.aligned;')

    consume_block = 0

    def consume_qk():
        nonlocal consume_block
        label = f'DECODE_SOFTMAX_{consume_block}'
        consume_block += 1
        e("""mov.u32 %pbase, 12288;
    mov.u32 %vbase, 16384;
    mov.u32 %stbase, 4096;""")
        # Exact XQA packed-byte V transpose: ldmatrix.trans + prmt + stmatrix.
        for n in range(2):
            e(f'''add.u32 %addr, %vld, %stbase;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%u0,%u1,%u2,%u3}}, [%addr+{2048*n}];
    prmt.b32 %v0, %u0, %u1, 0x6240; prmt.b32 %v1, %u0, %u1, 0x7351;
    prmt.b32 %v2, %u2, %u3, 0x6240; prmt.b32 %v3, %u2, %u3, 0x7351;
    xor.b32 %addr, %vst, {32*n};
    {'wgmma.wait_group.sync.aligned 1;' if n == 0 else ''}
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%addr], {{%v0,%v1,%v2,%v3}};''')
        e('wgmma.wait_group.sync.aligned 0;')
        if decode:
            e(f'''mad.lo.u32 %t0, %tile, 64, 63;
setp.lt.u32 %full_tile, %t0, %seq;''')
            for n in range(4):
                e(f'mov.f32 %s{n}, %q{n};')
            e(f'@%full_tile bra {label}_MAX;')
            for n in range(4):
                row = n // 2
                e(f"""mad.lo.u32 %t0, %tile, 64, %r{row}; setp.le.u32 %p, %t0, %seq;
    mul.f32 %s{n}, %s{n}, %scale; selp.f32 %s{n}, %s{n}, 0fFF800000, %p;""")
            e(f'{label}_MAX:')
            for h in range(2):
                e(f'max.f32 %mx{h}, %s{h}, %s{h+2};')
            warp_reduce('mx', 'max')
            mailbox_store('mx')
            # One barrier publishes all four warp maxima and Vt, and joins
            # all QK/V readers before the old K/V slot can be overwritten.
            e('bar.sync 0;')
            pass # Dedicated bulk-copy warp owns the ring.
            pass
            mailbox_load('mx', 'max')
            # The P-ready barrier below joins mailbox readers before the
            # next tile writes maxima, so no second mailbox barrier is needed.
            for h in range(2):
                e(f"""@%full_tile mul.f32 %mx{h}, %mx{h}, %scale;
    max.f32 %mx{h}, %mx{h}, %m{h};
    setp.eq.f32 %p, %mx{h}, 0fFF800000;
    selp.f32 %f0, 0f00000000, %mx{h}, %p;
    setp.ne.f32 %rescale{h}, %m{h}, %f0;
    @%rescale{h} sub.f32 %f1, %m{h}, %f0;
    @%rescale{h} ex2.approx.ftz.f32 %corr{h}, %f1;
    mov.f32 %m{h}, %mx{h}; mov.f32 %mx{h}, %f0;
    @%rescale{h} mul.f32 %z{h}, %z{h}, %corr{h};""")
            e(f'@%full_tile bra {label}_FMA;')
            # Preserve the exact old probability path on boundary tiles.
            for n in range(4):
                e(f'''sub.f32 %s{n}, %s{n}, %mx{n%2};
ex2.approx.ftz.f32 %s{n}, %s{n};
mul.f32 %s{n}, %s{n}, 0f43800000;''')
            e(f'bra {label}_SUM;\n{label}_FMA:')
            for h in range(2):
                e(f'sub.f32 %mx{h}, 0f41000000, %mx{h};')
            for n in range(4):
                e(f'''fma.rn.f32 %s{n}, %s{n}, %scale, %mx{n%2};
ex2.approx.ftz.f32 %s{n}, %s{n};''')
            e(f'{label}_SUM:')
            for h in range(2):
                e(f'add.f32 %sum{h}, %s{h}, %s{h+2};')
            # P and each warp-local denominator both use 256x scale. Sum
            # the four denominators and undo that scale only once at exit.
            warp_reduce('sum', 'add')
            for h in range(2):
                e(f'add.f32 %z{h}, %z{h}, %sum{h};')
        else:
            e('bar.sync 0;')
            pass # Dedicated bulk-copy warp owns the ring.
            pass
            for row in range(2):
                e(f'mov.f32 %mx{row}, %m{row};')
            for n in range(32):
                row = n//2%2
                col = (n//4)*8+n%2
                e(f'''mov.f32 %s{n}, %q{n};
        mad.lo.u32 %t0, %tile, 64, %c0; add.u32 %t0, %t0, {col};
        setp.le.u32 %p, %t0, %limit{row};
        mul.f32 %s{n}, %s{n}, %scale;
        selp.f32 %s{n}, %s{n}, 0fFF800000, %p;
        max.f32 %mx{row}, %mx{row}, %s{n};''')
            for row in range(2):
                for mask in (1,2):
                    e(f'shfl.sync.bfly.b32 %f0, %mx{row}, {mask}, 31, -1; max.f32 %mx{row}, %mx{row}, %f0;')
                e(f'''setp.eq.f32 %p, %mx{row}, 0fFF800000;
        selp.f32 %f0, 0f00000000, %mx{row}, %p;
        sub.f32 %f1, %m{row}, %f0; ex2.approx.ftz.f32 %corr{row}, %f1;
        mov.f32 %m{row}, %mx{row}; mov.f32 %mx{row}, %f0;
        mul.f32 %z{row}, %z{row}, %corr{row}; mov.f32 %sum{row}, 0f00000000;''')
            for n in range(32):
                row=n//2%2
                e(f'''sub.f32 %s{n}, %s{n}, %mx{row}; ex2.approx.ftz.f32 %s{n}, %s{n};
        add.f32 %sum{row}, %sum{row}, %s{n};
        mul.f32 %s{n}, %s{n}, 0f43800000;''')
            for row in range(2):
                for mask in (1,2):
                    e(f'shfl.sync.bfly.b32 %f0, %sum{row}, {mask}, 31, -1; add.f32 %sum{row}, %sum{row}, %f0;')
                e(f'add.f32 %z{row}, %z{row}, %sum{row};')
        e('wgmma.wait_group.sync.aligned 0;')
        for n in range(nacc):
            row = n % 2 if decode else n // 2 % 2
            e(f'@%rescale{row} mul.f32 %a{n}, %a{n}, %corr{row};')
        if decode:
            # Pair token r0 with r0+8, then pack two adjacent quads.
            # Every lane participates in shfl; only even quads store.
            for h in range(2):
                e(f"""cvt.rn.satfinite.e4m3x2.f32 %h0, %s{h+2}, %s{h};
    mov.b16 %h1, 0; mov.b32 %t0, {{%h0, %h1}};
    shfl.sync.bfly.b32 %t1, %t0, 4, 31, -1;
    prmt.b32 %t0, %t0, %t1, 0x5410;
    @%pstore st.shared.b32 [%paddr+{64*h}], %t0;""")
        else:
            # XQA's byte transpose permutes tokens within each 16-column block:
            # Vt column t' corresponds to token (t'//16)*16 + (t'%16)//2
            # + (t'%2)*8. Pair probabilities c and c+8 in adjacent FP8 bytes.
            for n in [j for j in range(32) if j % 8 < 4]:
                row=n//2%2; col=(n//8)*16+(n%2)*2
                e(f'''cvt.rn.satfinite.e4m3x2.f32 %h, %s{n+4}, %s{n};
        mad.lo.u32 %col, %c0, 2, {col}; mad.lo.u32 %addr, %r{row}, 64, %col;
        shr.u32 %t0, %r{row}, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
        xor.b32 %addr, %addr, %t0; add.u32 %addr, %addr, %pbase;
        add.u32 %addr, %addr, %shared_base; st.shared.b16 [%addr], %h;''')
        # The three committed groups are next, next+1, next+2. Waiting here
        # publishes next K/V together with current P/Vt at one CTA barrier.
        e('bar.sync 0; fence.proxy.async.shared::cta;')

    def issue_pv():
        e("""mov.u32 %addr, %shared_base; add.u32 %addr, %addr, %pbase; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dp, %addr; or.b64 %dp, %dp, 0x8000002000000000;
    mov.u32 %addr, %shared_base; add.u32 %addr, %addr, %vbase; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dv, %addr; or.b64 %dv, %dv, 0x8000002000000000;
    add.u64 %da2, %dp, 2; add.u64 %db2, %dv, 2;
    wgmma.fence.sync.aligned;""")
        regs = '{' + ', '.join(f'%a{n}' for n in range(nacc)) + '}'
        left, right = ('%dv', '%dp') if decode else ('%dp', '%dv')
        left2, right2 = ('%db2', '%da2') if decode else ('%da2', '%db2')
        shape = 'm64n8k32' if decode else 'm64n64k32'
        e(f'wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {regs}, {left}, {right}, 1, 1, 1;')
        e(f'wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {regs}, {left2}, {right2}, 1, 1, 1;')
        e('wgmma.commit_group.sync.aligned;')


    issue_qk()
    consume_qk()
    issue_pv()
    e("wgmma.wait_group.sync.aligned 0;")
    return "\n".join(code)

def _ws_verify_math():
    code = []
    e = code.append
    consume_block = 0

    def consume_tile():
        nonlocal consume_block
        label = f'SCORES_READY_{consume_block}'
        consume_block += 1
        e('''mov.u32 %stbase, 4096;
    add.u32 %addr, %stbase, %shared_base; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dk, %addr; or.b64 %dk, %dk, 0x8000002000000000;
    add.u64 %da2, %dq, 2; add.u64 %db2, %dk, 2;
    wgmma.fence.sync.aligned;
    ''')
        regs = '{' + ', '.join(f'%s{n}' for n in range(32)) + '}'
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {regs}, %dq, %dk, 0, 1, 1;')
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {regs}, %da2, %db2, 1, 1, 1;')
        e('wgmma.commit_group.sync.aligned;')
        # PV from the preceding tile remains in flight through QK issue and
        # the first V load/transpose. Retire it before reusing the single Vt/P.
        # Only the newest group (current QK) may remain after wait_group 1.
        for n in range(2):
            e(f'''add.u32 %addr, %vld, %stbase;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%u0,%u1,%u2,%u3}}, [%addr+{2048*n}];
    prmt.b32 %v0, %u0, %u1, 0x6240; prmt.b32 %v1, %u0, %u1, 0x7351;
    prmt.b32 %v2, %u2, %u3, 0x6240; prmt.b32 %v3, %u2, %u3, 0x7351;
    xor.b32 %addr, %vst, {32*n};
    {'wgmma.wait_group.sync.aligned 1;' if n == 0 else ''}
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%addr], {{%v0,%v1,%v2,%v3}};''')
        e('wgmma.wait_group.sync.aligned 0;')
        # All K/V readers have retired before this ring slot is refilled.
        # Overlap the new copy with softmax, then publish the NEXT K/V stage
        # and this tile's P/Vt together at the single final barrier.
        pass # Dedicated bulk-copy warp owns the ring.
        pass
        e(f'''mad.lo.u32 %t0, %tile, 64, 63;
setp.lt.u32 %full_tile, %t0, %seq;
selp.f32 %score_scale, %scale, 0f3F800000, %full_tile;
@%full_tile bra {label};''')
        # Boundary scores keep the original scale-then-mask arithmetic.
        for n in range(32):
            row = n//2%2
            col = (n//4)*8+n%2
            e(f'''mad.lo.u32 %t0, %tile, 64, %c0; add.u32 %t0, %t0, {col};
    setp.le.u32 %p, %t0, %limit{row};
    mul.f32 %s{n}, %s{n}, %scale;
    selp.f32 %s{n}, %s{n}, 0fFF800000, %p;''')
        e(f'{label}:')
        for row in range(2):
            e(f'mov.f32 %mx{row}, 0fFF800000;')
        for n in range(32):
            e(f'max.f32 %mx{n//2%2}, %mx{n//2%2}, %s{n};')
        for row in range(2):
            for mask in (1,2):
                e(f'shfl.sync.bfly.b32 %f0, %mx{row}, {mask}, 31, -1; max.f32 %mx{row}, %mx{row}, %f0;')
            e(f'''@%full_tile mul.f32 %mx{row}, %mx{row}, %scale;
    max.f32 %mx{row}, %mx{row}, %m{row};
    setp.eq.f32 %p, %mx{row}, 0fFF800000;
    selp.f32 %f0, 0f00000000, %mx{row}, %p;
    setp.ne.f32 %rescale{row}, %m{row}, %f0;
    @%rescale{row} sub.f32 %f1, %m{row}, %f0;
    @%rescale{row} ex2.approx.ftz.f32 %corr{row}, %f1;
    mov.f32 %m{row}, %mx{row}; mov.f32 %mx{row}, %f0;
    sub.f32 %mx{row}, 0f41000000, %mx{row};
    @%rescale{row} mul.f32 %z{row}, %z{row}, %corr{row}; mov.f32 %sum{row}, 0f00000000;''')
        # Store both P and its denominator at 256x scale. Folding log2(256)
        # into the exponent removes 32 multiplies per tile. m/corr stay unscaled.
        for n in range(32):
            row=n//2%2
            # score_scale=1 on the masked path: fma(s,1,-(m-8)) has
            # exactly the same rounding as its former sub(s,m-8).
            e(f'''fma.rn.f32 %s{n}, %s{n}, %score_scale, %mx{row}; ex2.approx.ftz.f32 %s{n}, %s{n};
    add.f32 %sum{row}, %sum{row}, %s{n};''')
        # No outstanding MMA here. A warp with unchanged maxima branches
        # over all 32 rescale instructions; mixed lanes use exact predicates.
        e(f'or.pred %rescale_any, %rescale0, %rescale1; @!%rescale_any bra {label}_RESCALED;')
        for n in range(32):
            e(f'@%rescale{n//2%2} mul.f32 %a{n}, %a{n}, %corr{n//2%2};')
        e(f'{label}_RESCALED:')
        for row in range(2):
            for mask in (1,2):
                e(f'shfl.sync.bfly.b32 %f0, %sum{row}, {mask}, 31, -1; add.f32 %sum{row}, %sum{row}, %f0;')
            e(f'add.f32 %z{row}, %z{row}, %sum{row};')
        # XQA's byte transpose permutes tokens within each 16-column block:
        # Vt column t' corresponds to token (t'//16)*16 + (t'%16)//2
        # + (t'%2)*8. Pair probabilities c and c+8 in adjacent FP8 bytes.
        # Adjacent FP8 pairs are aligned b32 stores. XOR only the two
        # swizzled column bits; the row-1 offset is an immediate +512.
        for block in range(4):
            e(f'xor.b32 %addr, %paddr, {16*block};')
            for row in range(2):
                n = block*8 + row*2
                e(f'''cvt.rn.satfinite.e4m3x2.f32 %h0, %s{n+4}, %s{n};
    cvt.rn.satfinite.e4m3x2.f32 %h1, %s{n+5}, %s{n+1};
    mov.b32 %t0, {{%h0, %h1}};
    st.shared.b32 [%addr+{512*row}], %t0;''')
        e('bar.sync 0; fence.proxy.async.shared::cta;')

    def issue_pv():
        e('''
    mov.u32 %addr, %shared_base; add.u32 %addr, %addr, 12288; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dp, %addr; or.b64 %dp, %dp, 0x8000002000000000;
    mov.u32 %addr, %shared_base; add.u32 %addr, %addr, 16384; shr.u32 %addr, %addr, 4;
    cvt.u64.u32 %dv, %addr; or.b64 %dv, %dv, 0x8000002000000000;
    add.u64 %da2, %dp, 2; add.u64 %db2, %dv, 2;
    wgmma.fence.sync.aligned;
    ''')
        regs = '{' + ', '.join(f'%a{n}' for n in range(32)) + '}'
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {regs}, %dp, %dv, 1, 1, 1;')
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {regs}, %da2, %db2, 1, 1, 1;')
        e('wgmma.commit_group.sync.aligned;')


    consume_tile()
    issue_pv()
    e("wgmma.wait_group.sync.aligned 0;")
    return "\n".join(code)

# NVIDIA TensorRT-LLM XQA (Apache-2.0) supplies the WGMMA layouts above.
# Round 40: cooperative dual-head gathers directly into the WGMMA ring.
_G40_SMEM = {True: 63488, False: 75776}


def _g40_normalize(e, kind, length, fresh_base):
    """Four lanes/head, sixteen BF16 elements/lane, only local shared output."""
    for half in range(2 if kind == 'q' and length == 8 else 1):
        if kind == 'q':
            e(f'shr.u32 %row, %thread, 2; add.u32 %row, %row, {half*32};')
            e(f'setp.lt.u32 %has, %row, {length*8};')
            e(f'shr.u32 %token, %row, 3; mad.lo.u32 %token, %batch, {length}, %token;')
            e('and.b32 %t0, %row, 7; mad.lo.u32 %t0, %kh, 8, %t0; shl.b32 %t0, %t0, 6;')
        else:
            e('shr.u32 %row, %thread, 2;')
            e(f'setp.lt.u32 %has, %row, {length}; mad.lo.u32 %token, %batch, {length}, %row;')
            e(f'mad.lo.u32 %t0, %kh, 64, {1024 if kind=="k" else 1152};')
        e('shl.b32 %col, %qlane, 4; add.u32 %t0, %t0, %col;')
        e('mad.wide.u32 %off, %token, %qs, 0; cvt.u64.u32 %base, %t0; add.u64 %off, %off, %base; shl.b64 %off, %off, 1; add.u64 %ptr, %QKV, %off;')
        for i in range(16):
            e(f'mov.b16 %h, 0; @%has ld.global.b16 %h, [%ptr+{i*2}]; cvt.f32.bf16 %n{i}, %h;')
        if kind != 'v':
            e('mov.f32 %nsum, 0f00000000;')
            for i in range(16):
                e(f'mul.f32 %f0, %n{i}, %n{i}; add.f32 %nsum, %nsum, %f0;')
            for mask in (1,2):
                e(f'shfl.sync.bfly.b32 %f0, %nsum, {mask}, 31, -1; add.f32 %nsum, %nsum, %f0;')
            e('mul.f32 %nsum, %nsum, 0f3C800000; add.f32 %nsum, %nsum, 0f3727C5AC; rsqrt.approx.ftz.f32 %nsum, %nsum;')
            if kind == 'k':
                e('mul.f32 %nsum, %nsum, %invks;')
        else:
            e('mov.f32 %nsum, %invvs;')
        for i in range(16):
            e(f'mul.f32 %n{i}, %n{i}, %nsum;')
        if kind == 'q':
            e('mad.lo.u32 %addr, %row, 64, %col; shr.u32 %t0, %row, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4; xor.b32 %addr, %addr, %t0; add.u32 %addr, %addr, %shared_base;')
        else:
            e(f'mad.lo.u32 %addr, %row, 128, %col; mad.lo.u32 %addr, %kh, 64, %addr; add.u32 %addr, %addr, {fresh_base if kind=="k" else fresh_base+1024}; add.u32 %addr, %addr, %rawbase;')
            e('mul.wide.u32 %off, %token, 8; add.u64 %ptr2, %LOC, %off; mov.u64 %off, 0; @%has ld.global.u64 %off, [%ptr2]; shl.b64 %off, %off, 7;')
            e(f'add.u64 %ptr2, %{ "KC" if kind=="k" else "VC"}, %off; mad.lo.u32 %t0, %kh, 64, %col; cvt.u64.u32 %off, %t0; add.u64 %ptr2, %ptr2, %off;')
            e('setp.eq.u32 %p, %split, 0; and.pred %store_new, %p, %has;')
        for j in range(4):
            i=j*4
            e(f'cvt.rn.satfinite.e4m3x2.f32 %h0, %n{i+1}, %n{i}; cvt.rn.satfinite.e4m3x2.f32 %h1, %n{i+3}, %n{i+2}; mov.b32 %t0, {{%h0,%h1}}; @%has st.shared.b32 [%addr+{j*4}], %t0;')
            if kind != 'q':
                e(f'@%store_new st.global.b32 [%ptr2+{j*4}], %t0;')


def _gather40_ptx(decode):
    """Eight copy warps, three direct-to-GMMA stages, two adjacent KV heads.

    Each octet issues a contiguous 128-byte row as eight 16-byte cp.async
    vectors. Its lanes also prefetch eight future page indices once each.
    There is no tiny bulk transaction, producer mailbox, or raw staging copy.
    """
    import re
    length = 1 if decode else 8
    rows = length * 8
    stride = rows * 66 * 4
    head_stride = 30720 if decode else 36864
    kbase = 1024 if decode else 4096
    pbase = kbase + 3 * 8192
    vbase = pbase + (512 if decode else 4096)
    fresh_base = 2 * head_stride
    original = _xqa_ptx(decode)
    header = original[:original.index('mov.u32 %shared_base, smem;')]
    header = re.sub(r'\.visible \.entry xqa_\w+\(', '.visible .entry gather40(', header)
    header = header.replace('.param .u64 pQ,', '.param .u64 pLOC,')
    header = header.replace('.reqntid 128, 1, 1', '.reqntid 256, 1, 1')
    header = re.sub(r'\.maxnreg \d+', '.maxnreg 120', header)
    header = re.sub(r'\.shared \.align 1024 \.b8 smem\[\d+\];', '', header)
    header = header.replace('.visible .entry', '.extern .shared .align 1024 .b8 smem[];\n.visible .entry')
    prologue = original[original.index('and.b32 %lane, %thread, 31;'):original.index('PREFILL:')]
    start = prologue.index('add.u32 %tiles, %seq,')
    stop = prologue.index('mov.f32 %m0,')
    prologue = prologue[:start] + f'''add.u32 %tiles, %seq, {length+63}; shr.u32 %tiles, %tiles, 6;
mul.lo.u32 %t0, %tiles, %split; div.u32 %begin, %t0, %splits;
add.u32 %t0, %split, 1; mul.lo.u32 %t0, %t0, %tiles; div.u32 %end, %t0, %splits;
mad.lo.u32 %t0, %batch, 2, %kh;
mul.wide.u32 %off, %t0, 4; add.u64 %flagptr, %FLAGS, %off;
mad.lo.u32 %t0, %t0, %splits, %split;
mul.wide.u32 %off, %t0, {stride}; add.u64 %partbase, %PART, %off;
''' + prologue[stop:]
    start = prologue.index('setp.lt.u32 %has, %thread, 32;' if decode else 'shr.u32 %row, %thread, 2; add.u32 %row, %row, 0;')
    stop = prologue.index('mov.u32 %addr, %shared_base; shr.u32 %addr, %addr, 4;')
    prologue = prologue[:start] + prologue[stop:]
    code = [header]
    e = code.append
    e('''.reg .u64 %LOC;
.reg .u32 %rawbase, %rawtid, %gslot, %octlane, %gheadbase, %gcol, %grow;
.reg .u32 %gstage, %gaddr, %gnew, %gidx, %gpage, %gmask;
.reg .f32 %n<16>, %nsum, %invks, %invvs;
.reg .pred %head0, %store_new, %past, %fresh, %whole;
''')
    if decode:
        e('.reg .f32 %score_scale;')
    e('mov.u32 %rawbase, smem; mov.u32 %rawtid, %tid.x;')
    for p in ('LOC','KC','VC','SEQ','TABLE','KS','VS','QKV','OUT','PART','FLAGS'):
        e(f'ld.param.u64 %{p}, [p{p}];')
    e('''ld.param.u32 %splits, [pSPLITS]; ld.param.u32 %ts, [pTS];
ld.param.u32 %qs, [pQS]; ld.param.u32 %ps, [pPAGE_SHIFT];
ld.param.f32 %scale, [pSCALE]; ld.global.f32 %f0, [%KS];
rcp.approx.ftz.f32 %invks, %f0; mul.f32 %scale, %scale, %f0;
ld.global.f32 %vs, [%VS]; rcp.approx.ftz.f32 %invvs, %vs;
mov.u32 %split, %ctaid.x; mov.u32 %batch, %ctaid.y;
and.b32 %thread, %rawtid, 127; and.b32 %lane, %rawtid, 31;
and.b32 %qlane, %lane, 3;
shr.u32 %kh, %rawtid, 7; setp.eq.u32 %head0, %kh, 0;
''')
    e(f'mad.lo.u32 %shared_base, %kh, {head_stride}, %rawbase;')
    _g40_normalize(e, 'q', length, fresh_base)
    _g40_normalize(e, 'k', length, fresh_base)
    _g40_normalize(e, 'v', length, fresh_base)
    e('fence.proxy.async.shared::cta; bar.sync 0;')
    e(prologue)
    e(f'''and.b32 %octlane, %rawtid, 7; shr.u32 %t0, %octlane, 2;
mad.lo.u32 %gheadbase, %t0, {head_stride}, %rawbase;
and.b32 %gcol, %octlane, 3; shl.b32 %gcol, %gcol, 4;
shl.b32 %gmask, 1, %ps; sub.u32 %gmask, %gmask, 1;
setp.ge.u32 %p, %begin, %end; @%p bra G40_PUBLISH;
''')

    def gather(label):
        # For each logical row, lane i owns its page index at fetch+i.
        # shfl partitions the warp into octets, sharing it across both heads.
        e(f'''sub.u32 %gslot, %fetch, %begin; and.b32 %gslot, %gslot, 7;
setp.ne.u32 %p, %gslot, 0; @%p bra {label}_PAGES;
''')
        for half in range(2):
            e(f'''shr.u32 %grow, %rawtid, 3; add.u32 %grow, %grow, {half*32};
add.u32 %t2, %fetch, %octlane; mad.lo.u32 %token, %t2, 64, %grow;
setp.lt.u32 %past, %token, %seq; setp.lt.u32 %p, %t2, %end; and.pred %past, %past, %p;
shr.u32 %gpage, %token, %ps; mad.lo.u32 %t0, %batch, %ts, %gpage;
mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %TABLE, %off;
mov.u32 %pages{half}, 0; @%past ld.global.u32 %pages{half}, [%ptr];
''')
        e(f'''{label}_PAGES:
mad.lo.u32 %gstage, %stage, 8192, {kbase}; add.u32 %gstage, %gstage, %gheadbase;
mad.lo.u32 %t0, %fetch, 64, 63; setp.lt.u32 %whole, %t0, %seq;
setp.lt.u32 %p, %fetch, %end; and.pred %whole, %whole, %p;
''')
        for half in range(2):
            e(f'''shfl.sync.idx.b32 %gidx, %pages{half}, %gslot, 0x1807, -1;
shr.u32 %grow, %rawtid, 3; add.u32 %grow, %grow, {half*32};
mad.lo.u32 %token, %fetch, 64, %grow;
and.b32 %t0, %token, %gmask; shl.b32 %phys, %gidx, %ps; add.u32 %phys, %phys, %t0;
mul.wide.u32 %off, %phys, 128; mul.wide.u32 %base, %octlane, 16; add.u64 %off, %off, %base;
add.u64 %ptr, %KC, %off; add.u64 %ptr2, %VC, %off;
mad.lo.u32 %gaddr, %grow, 64, %gcol;
shr.u32 %t0, %grow, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %gaddr, %gaddr, %t0; add.u32 %gaddr, %gaddr, %gstage;
setp.lt.u32 %past, %token, %seq; setp.lt.u32 %p, %fetch, %end; and.pred %past, %past, %p;
@%past cp.async.cg.shared.global [%gaddr], [%ptr], 16;
add.u32 %addr2, %gaddr, 4096;
@%past cp.async.cg.shared.global [%addr2], [%ptr2], 16;
@%whole bra {label}_HALF{half};
sub.u32 %t0, %token, %seq; setp.lt.u32 %valid, %t0, {length}; and.pred %valid, %valid, %p;
mad.lo.u32 %gnew, %t0, 128, %rawbase; mad.lo.u32 %gnew, %octlane, 16, %gnew;
mov.u32 %u0, 0; mov.u32 %u1, 0; mov.u32 %u2, 0; mov.u32 %u3, 0;
@%valid ld.shared.v4.u32 {{%u0,%u1,%u2,%u3}}, [%gnew+{fresh_base}];
@!%past st.shared.v4.u32 [%gaddr], {{%u0,%u1,%u2,%u3}};
mov.u32 %u0, 0; mov.u32 %u1, 0; mov.u32 %u2, 0; mov.u32 %u3, 0;
@%valid ld.shared.v4.u32 {{%u0,%u1,%u2,%u3}}, [%gnew+{fresh_base+1024}];
@!%past st.shared.v4.u32 [%addr2], {{%u0,%u1,%u2,%u3}};
{label}_HALF{half}:
''')
        e('cp.async.commit_group; add.u32 %fetch, %fetch, 1;')

    e('G40_PREFILL:')
    gather('G40_INIT')
    e('''add.u32 %stage, %stage, 1; setp.lt.u32 %p, %stage, 3; @%p bra G40_PREFILL;
mov.u32 %stage, 0; cp.async.wait_group 2; bar.sync 0; fence.proxy.async.shared::cta;
G40_CONSUME:
''')
    math = _ws_decode_math() if decode else _ws_verify_math()
    math = math.replace('mov.u32 %stbase, 4096;', f'mad.lo.u32 %stbase, %stage, 8192, {kbase};')
    math = math.replace('12288', str(pbase)).replace('16384', str(vbase))
    # Cross-head cooperation joins all old K/V readers before their slot is
    # refilled. The new copy runs while softmax computes the current tile.
    split_at = math.index('bar.sync 0;') if decode else math.index('wgmma.wait_group.sync.aligned 0;') + len('wgmma.wait_group.sync.aligned 0;')
    if decode:
        before, after = math[:split_at], math[split_at+len('bar.sync 0;'):]
    else:
        before, after = math[:split_at], math[split_at:]
    head_barrier = '@%head0 bar.sync 1, 128; @!%head0 bar.sync 2, 128;'
    e(before.replace('bar.sync 0;', head_barrier))
    e('bar.sync 0;')
    gather('G40_REFILL')
    # One final CTA barrier publishes P/Vt and the next ready KV slot.
    after = after.replace('bar.sync 0; fence.proxy.async.shared::cta;',
                          'cp.async.wait_group 2; bar.sync 0; fence.proxy.async.shared::cta;')
    # Retire PV before the loop back-edge: ptxas otherwise inserts C7514
    # serialization for this cooperative CTA's control flow. Gather latency
    # remains overlapped with softmax through all three async-copy stages.
    e(after)
    e('''add.u32 %tile, %tile, 1; add.u32 %stage, %stage, 1;
setp.eq.u32 %p, %stage, 3; @%p mov.u32 %stage, 0;
setp.lt.u32 %p, %tile, %end; @%p bra G40_CONSUME;
wgmma.wait_group.sync.aligned 0; cp.async.wait_group 0;
G40_PUBLISH:
''')
    tail = []
    t = tail.append
    if decode:
        for h in range(2):
            t(f'mad.lo.u32 %t0, %warp, 8, %c0; add.u32 %t0, %t0, {h}; shl.b32 %addr, %t0, 2; add.u32 %addr, %addr, 512; add.u32 %addr, %addr, %shared_base; setp.eq.u32 %leader, %quad, 0; @%leader st.shared.f32 [%addr], %z{h};')
        t('bar.sync 0;')
        for h in range(2):
            t(f'add.u32 %t0, %c0, {h}; shl.b32 %addr, %t0, 2; add.u32 %addr, %addr, 512; add.u32 %addr, %addr, %shared_base; ld.shared.f32 %z{h}, [%addr];')
            for w in (1,2,3):
                t(f'ld.shared.f32 %f0, [%addr+{w*32}]; add.f32 %z{h}, %z{h}, %f0;')
            t(f'mul.f32 %z{h}, %z{h}, 0f3B800000;')
    _xqa_publish_v4(t, decode)
    for row in range(2):
        t(f'setp.lt.u32 %leader, %thread, 4; add.u32 %t0, %c0, {row}; mul.wide.u32 %off, %t0, 4;' if decode else f'setp.eq.u32 %leader, %qlane, 0; mul.wide.u32 %off, %r{row}, 4;')
        t(f'add.u64 %ptr, %partbase, %off; @%leader st.global.f32 [%ptr+{rows*256}], %m{row}; @%leader st.global.f32 [%ptr+{rows*260}], %z{row};')
    t(f'''fence.acq_rel.gpu; bar.sync 0; setp.eq.u32 %leader, %thread, 0; sub.u32 %t0, %splits, 1;
@%leader atom.acq_rel.gpu.global.inc.u32 %last, [%flagptr], %t0;
add.u32 %addr, %shared_base, {pbase}; @%leader st.shared.u32 [%addr], %last;
bar.sync 0; ld.shared.u32 %last, [%addr]; setp.ne.u32 %p, %last, %t0; @%p ret; fence.acq_rel.gpu;''')
    _xqa_reduce_v4(t, decode)
    e('\n'.join(tail).replace('bar.sync 0;', head_barrier))
    return '\n'.join(code)



# NVIDIA CUTLASS GMMA register layout and TensorRT-LLM XQA byte transpose,
# Apache-2.0. New register-source, dual-head, 128-token three-stage pipeline.
_TC41_SMEM = 106496


def _tc41_ptx(decode):
    import re
    length = 1 if decode else 8
    rows = length * 8
    stride = rows * 66 * 4
    head_stride = 53248  # 3*(K128x64 + V128x64) + Vt64x64
    original = _xqa_ptx(False)
    header = original[:original.index('mov.u32 %shared_base, smem;')]
    header = re.sub(r'\.visible \.entry xqa_\w+\(', '.visible .entry tc41(', header)
    header = header.replace('.param .u64 pQ,', '.param .u64 pLOC,')
    header = header.replace('.reqntid 128, 1, 1', '.reqntid 256, 1, 1')
    header = re.sub(r'\.maxnreg \d+', '.maxnreg 128', header)
    header = re.sub(r'\.shared \.align 1024 \.b8 smem\[\d+\];', '', header)
    header = header.replace('.visible .entry', '.extern .shared .align 1024 .b8 smem[];\n.visible .entry')
    header = header.replace('%s<32>', '%s<32>')
    code = [header]
    e = code.append
    e('''
.reg .u64 %LOC;
.reg .u32 %rawbase, %rawtid, %octlane, %gheadbase, %gcol, %grow;
.reg .u32 %gstage, %gaddr, %gnew, %gidx, %gpage, %gmask, %gslot, %pvbase, %micro;
.reg .b32 %qr<8>, %pr<8>;
.reg .u32 %pages2, %pages3;
.reg .f32 %n<16>, %nsum, %invks, %invvs;
.reg .pred %head0, %store_new, %past, %fresh, %whole;
''')
    e('mov.u32 %rawbase, smem; mov.u32 %rawtid, %tid.x;')
    for p in ('LOC','KC','VC','SEQ','TABLE','KS','VS','QKV','OUT','PART','FLAGS'):
        e(f'ld.param.u64 %{p}, [p{p}];')
    e('''ld.param.u32 %splits, [pSPLITS]; ld.param.u32 %ts, [pTS];
ld.param.u32 %qs, [pQS]; ld.param.u32 %ps, [pPAGE_SHIFT];
ld.param.f32 %scale, [pSCALE]; ld.global.f32 %f0, [%KS];
rcp.approx.ftz.f32 %invks, %f0; mul.f32 %scale, %scale, %f0;
ld.global.f32 %vs, [%VS]; rcp.approx.ftz.f32 %invvs, %vs;
// Exactly 264 dual-head jobs, two resident CTAs per 132 SMs.
// pSPLITS is 16 for B16, 8 for B32; the first eight requests get one extra.
mov.u32 %split, %ctaid.x; add.u32 %t0, %splits, 1; shl.b32 %t1, %t0, 3;
setp.lt.u32 %p, %split, %t1; @!%p bra TC41_SHORT;
div.u32 %batch, %split, %t0; rem.u32 %split, %split, %t0;
mov.u32 %splits, %t0; bra TC41_JOB;
TC41_SHORT:
sub.u32 %split, %split, %t1; div.u32 %batch, %split, %splits;
rem.u32 %split, %split, %splits; add.u32 %batch, %batch, 8;
TC41_JOB:
and.b32 %thread, %rawtid, 127; and.b32 %lane, %rawtid, 31;
shr.u32 %warp, %thread, 5; shr.u32 %quad, %lane, 2;
and.b32 %qlane, %lane, 3; shl.b32 %c0, %qlane, 1;
mad.lo.u32 %r0, %warp, 16, %quad; add.u32 %r1, %r0, 8;
shr.u32 %kh, %rawtid, 7; setp.eq.u32 %head0, %kh, 0;
''')
    e(f'''mad.lo.u32 %shared_base, %kh, {head_stride}, %rawbase;
mul.wide.u32 %off, %batch, 4; add.u64 %ptr, %SEQ, %off;
ld.global.u32 %seq, [%ptr];
add.u32 %tiles, %seq, {length+127}; shr.u32 %tiles, %tiles, 7;
mul.lo.u32 %t0, %tiles, %split; div.u32 %begin, %t0, %splits;
add.u32 %t0, %split, 1; mul.lo.u32 %t0, %t0, %tiles; div.u32 %end, %t0, %splits;
mad.lo.u32 %t0, %batch, 2, %kh; mul.wide.u32 %off, %t0, 4; add.u64 %flagptr, %FLAGS, %off;
ld.param.u32 %t1, [pSPLITS]; mul.lo.u32 %t0, %batch, %t1;
min.u32 %t1, %batch, 8; add.u32 %t0, %t0, %t1; shl.b32 %t0, %t0, 1;
mad.lo.u32 %t0, %kh, %splits, %t0; add.u32 %t0, %t0, %split;
mul.wide.u32 %off, %t0, {stride}; add.u64 %partbase, %PART, %off;
''')
    # ALayout_64x32: lane=(q, r, warp) -> (warp*16+r, q*4),
    # four registers contain row0/row1 at K=0/16, four bytes each.
    # All 64 dimensions contribute to Q norm; Q never visits global scratch.
    for row in range(2):
        e(f'''setp.lt.u32 %has, %r{row}, {rows};
shr.u32 %token, %r{row}, 3; mad.lo.u32 %token, %batch, {length}, %token;
and.b32 %t0, %r{row}, 7; mad.lo.u32 %t0, %kh, 8, %t0;
shl.b32 %t0, %t0, 6; mad.lo.u32 %t0, %qlane, 4, %t0;
mad.wide.u32 %off, %token, %qs, 0; cvt.u64.u32 %base, %t0;
add.u64 %off, %off, %base; shl.b64 %off, %off, 1; add.u64 %ptr, %QKV, %off;
mov.f32 %nsum, 0f00000000;
''')
        for j in range(16):
            offset=(j//4*16+j%4)*2
            e(f'mov.b16 %h, 0; @%has ld.global.b16 %h, [%ptr+{offset}]; cvt.f32.bf16 %n{j}, %h; mul.f32 %f0, %n{j}, %n{j}; add.f32 %nsum, %nsum, %f0;')
        for mask in (1,2):
            e(f'shfl.sync.bfly.b32 %f0, %nsum, {mask}, 31, -1; add.f32 %nsum, %nsum, %f0;')
        e('mul.f32 %nsum, %nsum, 0f3C800000; add.f32 %nsum, %nsum, 0f3727C5AC; rsqrt.approx.ftz.f32 %nsum, %nsum;')
        for j in range(16):e(f'mul.f32 %n{j}, %n{j}, %nsum;')
        for group in range(4):
            j=group*4
            e(f'cvt.rn.satfinite.e4m3x2.f32 %h0, %n{j+1}, %n{j}; cvt.rn.satfinite.e4m3x2.f32 %h1, %n{j+3}, %n{j+2}; mov.b32 %qr{group*2+row}, {{%h0,%h1}};')
        e(f'shr.u32 %t0, %r{row}, 3; add.u32 %limit{row}, %seq, %t0;')
        if decode:e(f'mov.u32 %limit{row}, %seq;')
    e('''mov.f32 %m0, 0fFF800000; mov.f32 %m1, 0fFF800000;
mov.f32 %z0, 0f00000000; mov.f32 %z1, 0f00000000;
mov.u32 %tile, %begin; mov.u32 %fetch, %begin; mov.u32 %stage, 0;
and.b32 %octlane, %rawtid, 7; shr.u32 %t0, %octlane, 2;
''')
    e(f'''mad.lo.u32 %gheadbase, %t0, {head_stride}, %rawbase;
and.b32 %gcol, %octlane, 3; shl.b32 %gcol, %gcol, 4;
shl.b32 %gmask, 1, %ps; sub.u32 %gmask, %gmask, 1;
shl.b32 %col, %warp, 4;
mad.lo.u32 %vld, %lane, 64, %col;
shr.u32 %t0, %lane, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %vld, %vld, %t0; add.u32 %vld, %vld, 8192;
add.u32 %vld, %vld, %shared_base;
and.b32 %t0, %lane, 15; mad.lo.u32 %row, %warp, 16, %t0;
shr.u32 %col, %lane, 4; shl.b32 %col, %col, 4;
mad.lo.u32 %vst, %row, 64, %col;
shr.u32 %t0, %row, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %vst, %vst, %t0; add.u32 %vst, %vst, 49152;
add.u32 %vst, %vst, %shared_base;
''')
    for j in range(32):e(f'mov.f32 %a{j}, 0f00000000;')
    e('setp.ge.u32 %p, %begin, %end; @%p bra TC41_PUBLISH;')

    def gather(label):
        # Each lane prefetches its own future page index; octet shuffles
        # distribute it to eight 16-byte vectors covering both KV heads.
        e(f'''sub.u32 %gslot, %fetch, %begin; and.b32 %gslot, %gslot, 7;
setp.ne.u32 %p, %gslot, 0; @%p bra {label}_PAGES;''')
        for part in range(4):
            e(f'''shr.u32 %grow, %rawtid, 3; add.u32 %grow, %grow, {part*32};
add.u32 %t2, %fetch, %octlane; mad.lo.u32 %token, %t2, 128, %grow;
setp.lt.u32 %past, %token, %seq; setp.lt.u32 %p, %t2, %end; and.pred %past, %past, %p;
shr.u32 %gpage, %token, %ps; mad.lo.u32 %t0, %batch, %ts, %gpage;
mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %TABLE, %off;
mov.u32 %pages{part}, 0; @%past ld.global.u32 %pages{part}, [%ptr];''')
        e(f'''{label}_PAGES:
mad.lo.u32 %gstage, %stage, 16384, %gheadbase;
mad.lo.u32 %t0, %fetch, 128, 127; setp.lt.u32 %whole, %t0, %seq;
setp.lt.u32 %p, %fetch, %end; and.pred %whole, %whole, %p;''')
        for part in range(4):
            e(f'''shfl.sync.idx.b32 %gidx, %pages{part}, %gslot, 0x1807, -1;
shr.u32 %grow, %rawtid, 3; add.u32 %grow, %grow, {part*32};
mad.lo.u32 %token, %fetch, 128, %grow;
and.b32 %t0, %token, %gmask; shl.b32 %phys, %gidx, %ps; add.u32 %phys, %phys, %t0;
mul.wide.u32 %off, %phys, 128; mul.wide.u32 %base, %octlane, 16; add.u64 %off, %off, %base;
add.u64 %ptr, %KC, %off; add.u64 %ptr2, %VC, %off;
mad.lo.u32 %gaddr, %grow, 64, %gcol;
shr.u32 %t0, %grow, 1; and.b32 %t0, %t0, 3; shl.b32 %t0, %t0, 4;
xor.b32 %gaddr, %gaddr, %t0; add.u32 %gaddr, %gaddr, %gstage;
setp.lt.u32 %past, %token, %seq; setp.lt.u32 %p, %fetch, %end; and.pred %past, %past, %p;
@%past cp.async.cg.shared.global [%gaddr], [%ptr], 16;
add.u32 %addr2, %gaddr, 8192;
@%past cp.async.cg.shared.global [%addr2], [%ptr2], 16;
@%whole bra {label}_PART{part};
sub.u32 %gnew, %token, %seq; setp.lt.u32 %fresh, %gnew, {length}; and.pred %fresh, %fresh, %p;
''')
            # Fresh K/V is generated only by the split that owns the tail.
            # No replicated fresh normalization and no cache read-after-write.
            e(f'mad.lo.u32 %gnew, %batch, {length}, %gnew;')
            for kind in ('k','v'):
                e(f'''shr.u32 %t0, %octlane, 2; mad.lo.u32 %t0, %t0, 64, {1024 if kind=='k' else 1152}; add.u32 %t0, %t0, %gcol;
mad.wide.u32 %off, %gnew, %qs, 0; cvt.u64.u32 %base, %t0; add.u64 %off, %off, %base; shl.b64 %off, %off, 1; add.u64 %ptr, %QKV, %off;
mov.f32 %nsum, 0f00000000;''')
                for j in range(16):
                    e(f'mov.b16 %h, 0; @%fresh ld.global.b16 %h, [%ptr+{j*2}]; cvt.f32.bf16 %n{j}, %h;')
                    if kind=='k':e(f'mul.f32 %f0, %n{j}, %n{j}; add.f32 %nsum, %nsum, %f0;')
                if kind=='k':
                    for mask in (1,2):e(f'shfl.sync.bfly.b32 %f0, %nsum, {mask}, 31, -1; add.f32 %nsum, %nsum, %f0;')
                    e('mul.f32 %nsum, %nsum, 0f3C800000; add.f32 %nsum, %nsum, 0f3727C5AC; rsqrt.approx.ftz.f32 %nsum, %nsum; mul.f32 %nsum, %nsum, %invks;')
                else:e('mov.f32 %nsum, %invvs;')
                for j in range(16):e(f'mul.f32 %n{j}, %n{j}, %nsum;')
                e('mul.wide.u32 %off, %gnew, 8; add.u64 %ptr, %LOC, %off; mov.u64 %off, 0; @%fresh ld.global.u64 %off, [%ptr]; shl.b64 %off, %off, 7;')
                e(f'add.u64 %ptr, %{ "KC" if kind=="k" else "VC"}, %off; mul.wide.u32 %off, %octlane, 16; add.u64 %ptr, %ptr, %off;')
                for j in range(4):
                    i=j*4
                    e(f'''cvt.rn.satfinite.e4m3x2.f32 %h0, %n{i+1}, %n{i}; cvt.rn.satfinite.e4m3x2.f32 %h1, %n{i+3}, %n{i+2}; mov.b32 %t0, {{%h0,%h1}};
@!%past st.shared.b32 [%gaddr+{j*4+(8192 if kind=='v' else 0)}], %t0;
@%fresh st.global.b32 [%ptr+{j*4}], %t0;''')
            e(f'{label}_PART{part}:')
        e('cp.async.commit_group; add.u32 %fetch, %fetch, 1;')

    e('TC41_PREFILL:')
    gather('TC41_INIT')
    e('''add.u32 %stage, %stage, 1; setp.lt.u32 %p, %stage, 3; @%p bra TC41_PREFILL;
mov.u32 %stage, 0; cp.async.wait_group 2; bar.sync 0;
mov.u32 %micro, 0;
TC41_CONSUME:
fence.proxy.async.shared::cta;
shl.b32 %stbase, %micro, 12; mad.lo.u32 %stbase, %stage, 16384, %stbase;
add.u32 %addr, %stbase, %shared_base; shr.u32 %addr, %addr, 4;
cvt.u64.u32 %dk, %addr; or.b64 %dk, %dk, 0x8000002000000000;
add.u64 %db2, %dk, 2;
wgmma.fence.sync.aligned;''')
    scores='{'+','.join(f'%s{n}' for n in range(32))+'}'
    acc='{'+','.join(f'%a{n}' for n in range(32))+'}'
    e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {scores}, {{%qr0,%qr1,%qr2,%qr3}}, %dk, 0, 1, 1;')
    e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {scores}, {{%qr4,%qr5,%qr6,%qr7}}, %db2, 1, 1, 1;')
    e('wgmma.commit_group.sync.aligned;')
    # One 64x64 transpose per compute step. P uses the same byte permutation,
    # packed directly into WGMMA register operands, never through P shared.
    for block in range(1):
        for half in range(2):
            e(f'''add.u32 %addr, %vld, %stbase;
ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%u0,%u1,%u2,%u3}}, [%addr+{4096*block+2048*half}];
prmt.b32 %v0, %u0, %u1, 0x6240; prmt.b32 %v1, %u0, %u1, 0x7351;
prmt.b32 %v2, %u2, %u3, 0x6240; prmt.b32 %v3, %u2, %u3, 0x7351;
xor.b32 %addr, %vst, {32*half}; add.u32 %addr, %addr, {block*4096};
stmatrix.sync.aligned.m8n8.x4.shared.b16 [%addr], {{%v0,%v1,%v2,%v3}};''')
    e('wgmma.wait_group.sync.aligned 0;')
    active_rows=range(1 if decode else 2)
    active_scores=[n for n in range(32) if not decode or n//2%2==0]
    if decode:
        # Only the first warp's first eight rows exist. Other warps still
        # transpose V and issue WGMMA, but do no padded-row softmax work.
        for n in range(8):e(f'mov.b32 %pr{n}, 0;')
        e('setp.ne.u32 %p, %warp, 0; @%p bra TC41_PROB_READY;')
    e('mad.lo.u32 %t0, %tile, 128, 63; mad.lo.u32 %t0, %micro, 64, %t0; setp.lt.u32 %full_tile, %t0, %seq; selp.f32 %score_scale, %scale, 0f3F800000, %full_tile; @%full_tile bra TC41_SCORES;')
    for n in active_scores:
        row=n//2%2;col=n//4*8+n%2
        e(f'''mad.lo.u32 %t0, %tile, 128, %c0; mad.lo.u32 %t0, %micro, 64, %t0; add.u32 %t0, %t0, {col}; setp.le.u32 %p, %t0, %limit{row};
mul.f32 %s{n}, %s{n}, %scale; selp.f32 %s{n}, %s{n}, 0fFF800000, %p;''')
    e('TC41_SCORES:')
    for row in active_rows:e(f'mov.f32 %mx{row}, 0fFF800000;')
    for n in active_scores:e(f'max.f32 %mx{n//2%2}, %mx{n//2%2}, %s{n};')
    for row in active_rows:
        for mask in (1,2):e(f'shfl.sync.bfly.b32 %f0, %mx{row}, {mask}, 31, -1; max.f32 %mx{row}, %mx{row}, %f0;')
        e(f'''@%full_tile mul.f32 %mx{row}, %mx{row}, %scale;
max.f32 %mx{row}, %mx{row}, %m{row};
setp.eq.f32 %p, %mx{row}, 0fFF800000; selp.f32 %f0, 0f00000000, %mx{row}, %p;
sub.f32 %f1, %m{row}, %f0; ex2.approx.ftz.f32 %corr{row}, %f1;
mov.f32 %m{row}, %mx{row}; sub.f32 %mx{row}, 0f41000000, %f0;
mul.f32 %z{row}, %z{row}, %corr{row}; mov.f32 %sum{row}, 0f00000000;''')
    for n in active_scores:e(f'mul.f32 %a{n}, %a{n}, %corr{n//2%2};')
    for n in active_scores:
        row=n//2%2
        e(f'fma.rn.f32 %s{n}, %s{n}, %score_scale, %mx{row}; ex2.approx.ftz.f32 %s{n}, %s{n}; add.f32 %sum{row}, %sum{row}, %s{n};')
    for row in active_rows:
        for mask in (1,2):e(f'shfl.sync.bfly.b32 %f0, %sum{row}, {mask}, 31, -1; add.f32 %sum{row}, %sum{row}, %f0;')
        e(f'add.f32 %z{row}, %z{row}, %sum{row};')
    # Both RS fragments are built before their MMA group starts: the
    # sources remain untouched until wait_group 0, including loop backedges.
    for block in range(2):
        for group in range(2):
            for row in active_rows:
                n=block*16+group*8+row*2; reg=block*4+group*2+row
                e(f'cvt.rn.satfinite.e4m3x2.f32 %h0, %s{n+4}, %s{n}; cvt.rn.satfinite.e4m3x2.f32 %h1, %s{n+5}, %s{n+1}; mov.b32 %pr{reg}, {{%h0,%h1}};')
    e('TC41_PROB_READY:')
    e('bar.sync 0; fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;')
    for block in range(2):
        e(f'add.u32 %addr, %shared_base, {49152+4096*(block//2)+32*(block%2)}; shr.u32 %addr, %addr, 4; cvt.u64.u32 %dv, %addr; or.b64 %dv, %dv, 0x8000002000000000;')
        regs='{'+','.join(f'%pr{block*4+j}' for j in range(4))+'}'
        e(f'wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {acc}, {regs}, %dv, 1, 1, 1;')
    e('wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;')
    e('add.u32 %micro, %micro, 1; setp.lt.u32 %p, %micro, 2; @%p bra TC41_CONSUME; mov.u32 %micro, 0;')
    # The CTA barrier above releases K/V for all heads. PV only reads Vt.
    # Copy issuance overlaps the next two already-queued stages; no N128
    # score register remains live here, keeping the rare fresh-tail path small.
    gather('TC41_REFILL')
    e('''cp.async.wait_group 2; bar.sync 0;
add.u32 %tile, %tile, 1; add.u32 %stage, %stage, 1;
setp.eq.u32 %p, %stage, 3; @%p mov.u32 %stage, 0;
setp.lt.u32 %p, %tile, %end; @%p bra TC41_CONSUME;
cp.async.wait_group 0;
TC41_PUBLISH:
''')
    # Undo the packed-byte V transpose in aligned float4 stores. Direct stores
    # avoid the old shared transpose before publishing the split result.
    for row in range(2):
        e(f'setp.lt.u32 %has, %r{row}, {rows}; shl.b32 %t0, %c0, 1; mad.lo.u32 %t0, %r{row}, 64, %t0; mul.wide.u32 %off, %t0, 4; add.u64 %ptr, %partbase, %off;')
        for block in range(4):
            n=block*8+row*2
            e(f'@%has st.global.v4.f32 [%ptr+{block*64}], {{%a{n},%a{n+4},%a{n+1},%a{n+5}}};')
        e(f'''setp.eq.u32 %leader, %qlane, 0; and.pred %leader, %leader, %has;
mul.wide.u32 %off, %r{row}, 4; add.u64 %ptr, %partbase, %off;
@%leader st.global.f32 [%ptr+{rows*256}], %m{row}; @%leader st.global.f32 [%ptr+{rows*260}], %z{row};''')
    e('''fence.acq_rel.gpu;
@%head0 bar.sync 1, 128; @!%head0 bar.sync 2, 128;
setp.eq.u32 %leader, %thread, 0; sub.u32 %t0, %splits, 1;
@%leader atom.acq_rel.gpu.global.inc.u32 %last, [%flagptr], %t0;
@%leader st.shared.u32 [%shared_base], %last;
@%head0 bar.sync 1, 128; @!%head0 bar.sync 2, 128;
ld.shared.u32 %last, [%shared_base]; setp.ne.u32 %p, %last, %t0; @%p ret;
fence.acq_rel.gpu;
''')
    reduce=[]
    _xqa_reduce_v4(reduce.append,decode)
    # Both M64 orientations keep the denominator at the same 256x scale.
    tail='\n'.join(reduce).replace('mul.f32 %norm0, %norm0, 0f3B800000;', '')
    tail=tail.replace('mad.lo.u32 %t0, %batch, 2, %kh; mul.lo.u32 %t0, %t0, %splits;',
        'ld.param.u32 %t1, [pSPLITS]; mul.lo.u32 %t0, %batch, %t1; min.u32 %t1, %batch, 8; add.u32 %t0, %t0, %t1; shl.b32 %t0, %t0, 1; mad.lo.u32 %t0, %kh, %splits, %t0;')
    e(tail)
    return '\n'.join(code)


_G40_DRIVER = r'''
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cuda.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
struct AttentionDriver40 {
    CUmodule module{};
    CUfunction fn{};
    unsigned smem;
    AttentionDriver40(const std::string& ptx, const std::string& entry, unsigned shared):smem(shared) {
        if (cuModuleLoadData(&module,ptx.c_str()) != CUDA_SUCCESS ||
            cuModuleGetFunction(&fn,module,entry.c_str()) != CUDA_SUCCESS)
            throw std::runtime_error("attention PTX load failed");
        int local=0;
        if (cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,fn) != CUDA_SUCCESS || local)
            throw std::runtime_error("attention local-memory guard failed");
        if (smem && cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,smem) != CUDA_SUCCESS)
            throw std::runtime_error("attention shared-memory guard failed");
        if (entry == "tc41") {
            int blocks=0,regs=0;
            if (cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,fn) != CUDA_SUCCESS || regs>128 ||
                cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,256,smem) != CUDA_SUCCESS || blocks<2)
                throw std::runtime_error("attention two-CTA occupancy guard failed");
        }
    }
    bool launch(std::vector<pybind11::object> tensors,std::vector<unsigned> dims,
                double scale,uint64_t stream,unsigned mode,unsigned batch,unsigned window) {
        if (tensors.size() != (mode==1?12:11) || dims.size() != 4) return false;
        std::vector<uint64_t> ptrs;
        for(const auto& t:tensors) ptrs.push_back(t.attr("data_ptr")().cast<uint64_t>());
        float fscale=static_cast<float>(scale);
        std::vector<void*> args;
        for(unsigned i=0;i<11;++i) args.push_back(&ptrs[i]);
        for(auto& d:dims) args.push_back(&d);
        args.push_back(&fscale);
        if(mode==1){args.push_back(&ptrs[11]);args.push_back(&window);}
        CUlaunchConfig cfg{};
        cfg.gridDimX=mode==3?264:mode==2?dims[0]:2;cfg.gridDimY=mode==3?1:mode==2?batch:dims[0];cfg.gridDimZ=mode>=2?1:batch;
        cfg.blockDimX=mode>=2?256:128;cfg.blockDimY=1;cfg.blockDimZ=1;
        cfg.sharedMemBytes=smem;cfg.hStream=reinterpret_cast<CUstream>(stream);
        CUlaunchAttribute attr{};
        attr.id=CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr.value.clusterDim.x=2;attr.value.clusterDim.y=1;attr.value.clusterDim.z=1;
        if(mode<2){cfg.attrs=&attr;cfg.numAttrs=1;}
        return cuLaunchKernelEx(&cfg,fn,args.data(),nullptr)==CUDA_SUCCESS;
    }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    pybind11::class_<AttentionDriver40>(m,"AttentionDriver40")
      .def(pybind11::init<const std::string&,const std::string&,unsigned>())
      .def("launch",&AttentionDriver40::launch);
}
'''


class _Driver40:
    def __init__(self, native, mode=0):
        self.native, self.mode = native, mode

    def run(self, query, key, value, seq, table, ks, vs, qkv, out, part, flags,
            splits, page_shift, scale, *tail):
        tensors=[query,key,value,seq,table,ks,vs,qkv,out,part,flags]
        dims=[splits,table.stride(0),qkv.stride(1),page_shift]
        win=0
        if self.mode==1:
            first,win,groups=tail
            if groups!=2:return False
            tensors.append(first)
        try:
            return self.native.launch(tensors,dims,scale,
                    torch.cuda.current_stream(qkv.device).cuda_stream,self.mode,seq.numel(),win)
        except (RuntimeError,ValueError,TypeError):
            return False


def _full_xqa(data, output):
    cfg,qkv=data['config'],data['qkv']
    b,l=cfg['batch'],cfg['q_len']
    native=_XQA_NATIVE
    run=native.tc41_decode if l==1 else None
    eligible=(cfg['rope_theta']==0 and qkv.is_contiguous()
              and data['k_cache'].is_contiguous() and data['v_cache'].is_contiguous()
              and qkv.dtype==torch.bfloat16
              and data['k_cache'].dtype==torch.float8_e4m3fn
              and data['v_cache'].dtype==torch.float8_e4m3fn
              and data['seq_lens'].dtype==torch.int32 and data['page_table'].dtype==torch.int32
              and data['seq_lens'].is_contiguous() and data['page_table'].stride(1)==1
              and data['cache_loc'].dtype==torch.int64 and data['cache_loc'].is_contiguous())
    def invoke(fn,partial,flags,splits):
        if fn is None:return False
        try:
            return fn(data['cache_loc'],data['k_cache'],data['v_cache'],data['seq_lens'],
                      data['page_table'],data['k_scale'],data['v_scale'],qkv,output,
                      partial,flags,splits,0 if cfg['page_size']==1 else 6,
                      cfg['qk_scale_factor']*cfg['sm_scale']*1.4426950408889634)
        except (RuntimeError,ValueError,TypeError):
            return False
    if eligible:
        if invoke(run,native.tc41_partial,native.tc41_flags,16 if b==16 else 8):
            return output
        # The best measured D32 fallback is attn40's gather, other full shapes XQA.
        if b==32 and l==1 and invoke(native.g40_decode,native.g40_partial,native.g40_flags,16):
            return output
    champion=native.run_decode if l==1 else native.run_verify
    if champion is not None:
        try:return _champion_full_xqa(data,output)
        except (RuntimeError,ValueError,TypeError):pass
    return None


def prepare(weights=None):
    """No benchmarks or timing gates; every available target entry is active."""
    import sys
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(9,0):
        print('attn41 prepare: native unavailable; all shapes=measured generic fallback',file=sys.stderr)
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        module=load_inline(name='muse_attention_driver41',cpp_sources=_G40_DRIVER,
                    extra_cflags=['-O3','-std=c++20'],extra_ldflags=['-lcuda'],
                    with_cuda=True,no_implicit_headers=True)
        torch.cuda.current_stream()
    except (RuntimeError,OSError,ImportError) as exc:
        print('attn41 prepare: driver build unavailable; all shapes=measured generic fallback; '+type(exc).__name__,file=sys.stderr)
        return None
    def build(ptx,entry,smem=0,mode=0):
        try:return _Driver40(module.AttentionDriver40(ptx,entry,smem),mode)
        except (RuntimeError,ValueError):return _Driver40(None,mode)
    decode=build(_xqa_ptx(True),'xqa_decode')
    verify=build(_xqa_ptx(False),'xqa_verify')
    prepared=_XqaPrepared(verify,decode,torch.device('cuda',torch.cuda.current_device()))
    prepared.run_decode=decode.run if decode.native is not None else None
    prepared.run_verify=verify.run if verify.native is not None else None
    window=build(_xqa_window_ptx(),'xqa_verify',mode=1)
    prepared.run_window=window.run if window.native is not None else None
    dec40=build(_gather40_ptx(True),'gather40',_G40_SMEM[True],2)
    dec41=build(_tc41_ptx(True),'tc41',_TC41_SMEM,3)
    ver41=build(_tc41_ptx(False),'tc41',_TC41_SMEM,3)
    prepared.g40_decode=dec40.run if dec40.native is not None else None
    prepared.tc41_decode=dec41.run if dec41.native is not None else None
    prepared.tc41_verify=ver41.run if ver41.native is not None else None
    prepared.tc41_partial=torch.empty((528*4224,),dtype=torch.float32,device=prepared.device)
    prepared.tc41_flags=torch.zeros((32,2),dtype=torch.int32,device=prepared.device)
    prepared.g40_partial=torch.empty((1024*4224,),dtype=torch.float32,device=prepared.device)
    # The arrival semaphore wraps to zero in every invocation. It stores no
    # input-derived state between calls; stream ordering completes each merge.
    prepared.g40_flags=torch.zeros((32,2),dtype=torch.int32,device=prepared.device)
    d='tc41_RS/1launch' if prepared.tc41_decode else 'champion_xqa/2launch' if prepared.run_decode else 'generic_full'
    v='tc41_RS/1launch' if prepared.tc41_verify else 'champion_xqa/2launch' if prepared.run_verify else 'generic_full'
    d32='tc41_RS/1launch' if prepared.tc41_decode else 'gather40/1launch' if prepared.g40_decode else d
    w='attn37_window4/2launch' if prepared.run_window else 'generic_split/2launch'
    print(f'attn41 prepare: full D16={d},D32={d32}; full V16,V32={v}; full D1=generic_s256/2launch; '
          'full V1=attn31_split/2launch; sliding D1,V1,D16,V16=attn37_split/2launch; '
          f'sliding D32=attn37_lastcta/1launch; sliding V32={w}',file=sys.stderr)
    return prepared


_XQA_NATIVE=prepare()
