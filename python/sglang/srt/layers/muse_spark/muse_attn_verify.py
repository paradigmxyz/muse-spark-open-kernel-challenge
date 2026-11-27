"""Split-KV attention for Muse Spark's speculative verify blocks, in place of FA3.

Same inputs and output as FlashAttentionBackend.forward_extend's flash_attn_with_kvcache call on
TARGET_VERIFY steps: FP8 E4M3 queries [T, Hq, D] (as prepare_paged_mha_query rounds them), the
paged FP8 cache, the page table and cache_seqlens (seq_len + block), causal inside the block,
optionally a sliding window; output [T, Hq, D] BF16. QK-norm, RoPE, the cache write and the gated
output norm stay stock.

Numerics: FP8 queries, keys and values convert exactly to FP16; QK and PV run as FP16 dots with
FP32 accumulation and an FP32 online softmax. FA3's FP8 path keeps P in FP8 for PV, so P here is
at least as precise. Every key in range is read; only the order of the FP32 sums differs.

One program per (request, KV head, split) loads each key/value tile once for the KV head's Hq/Hkv
query heads and every token of the block (rows = token x group head). Split counts depend only on
shapes (batch, heads, page-table width, window), and each program bounds its keys by the device
lengths, so a captured graph serves every length.
"""

import torch
import triton
import triton.language as tl

HEAD_DIM = 64
SMS = 132
BLOCK_N = 64
MAX_SPLITS = 256
FULL_WAVES = 16
COMBINE_ROWS_BIG = 4
# Full-attention blocks from this batch stay on FA3: it streams long caches faster than this kernel
# there (kernel track diag35); at batch 1-2 this kernel is faster.
FULL_MAX_BATCH = 2


@triton.jit
def _attend_kernel(q_ptr, k_cache_ptr, v_cache_ptr, k_scale_ptr, v_scale_ptr, page_table_ptr, seqlens_ptr,
                   out_ptr, part_acc_ptr, part_ml_ptr, max_pages, sm_scale,
                   L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, QM: tl.constexpr,
                   PAGE: tl.constexpr, WINDOW: tl.constexpr, NSPLIT: tl.constexpr, BN: tl.constexpr,
                   ONE: tl.constexpr):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    d = tl.arange(0, D)

    # Rows of the query tile: r = j * G + g (block token j, group head g).
    r = tl.arange(0, QM)
    rmask = r < L * G
    j = r // G
    head = kvh * G + r % G
    tok = b * L + j

    hi = tl.load(seqlens_ptr + b)  # seq_len + L
    seq = hi - L
    pos = seq + j  # each row's position
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    span = hi - lo
    chunk = tl.cdiv(tl.cdiv(span, NSPLIT), BN) * BN
    start = lo + split * chunk
    end = tl.minimum(hi, start + chunk)
    k_scale = tl.load(k_scale_ptr)

    n = tl.arange(0, BN)
    pt = page_table_ptr + b.to(tl.int64) * max_pages
    # Page indices are loaded one tile ahead, so the gather never waits on its own index load.
    page = tl.load(pt + (start + n) // PAGE, mask=start + n < end, other=0)
    q = tl.load(q_ptr + tok[:, None].to(tl.int64) * (HQ * D) + head[:, None] * D + d[None, :],
                mask=rmask[:, None], other=0.0).to(tl.float16)

    scale = sm_scale * k_scale * 1.4426950408889634  # base-2 softmax
    m_i = tl.full((QM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((QM,), dtype=tl.float32)
    acc = tl.zeros((QM, D), dtype=tl.float32)
    if ONE:
        t = start + n
        tmask = t < end
        rows = page.to(tl.int64) * PAGE + t % PAGE
        kv_off = rows[:, None] * (HKV * D) + kvh * D + d[None, :]
        k = tl.load(k_cache_ptr + kv_off, mask=tmask[:, None], other=0.0).to(tl.float16)
        v = tl.load(v_cache_ptr + kv_off, mask=tmask[:, None], other=0.0).to(tl.float16)
        s = tl.dot(q, tl.trans(k)) * scale  # [QM, BN]
        vis = tmask[None, :] & (t[None, :] <= pos[:, None])
        if WINDOW > 0:
            vis = vis & (t[None, :] > pos[:, None] - WINDOW)
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.max(s, axis=1)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        l_i = tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.float16), v)
        m_i = m_new
    else:
        for s0 in range(start, end, BN):
            t = s0 + n
            tmask = t < end
            rows = page.to(tl.int64) * PAGE + t % PAGE
            page = tl.load(pt + (t + BN) // PAGE, mask=t + BN < end, other=0)
            kv_off = rows[:, None] * (HKV * D) + kvh * D + d[None, :]
            k = tl.load(k_cache_ptr + kv_off, mask=tmask[:, None], other=0.0).to(tl.float16)
            v = tl.load(v_cache_ptr + kv_off, mask=tmask[:, None], other=0.0).to(tl.float16)
            s = tl.dot(q, tl.trans(k)) * scale  # [QM, BN]
            vis = tmask[None, :] & (t[None, :] <= pos[:, None])
            if WINDOW > 0:
                vis = vis & (t[None, :] > pos[:, None] - WINDOW)
            s = tl.where(vis, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_new

    tl.extra.cuda.gdc_launch_dependents()
    if NSPLIT == 1:
        o = acc * (tl.load(v_scale_ptr) / tl.where(l_i > 0, l_i, 1.0))[:, None]
        tl.store(out_ptr + tok[:, None].to(tl.int64) * (HQ * D) + head[:, None] * D + d[None, :],
                 o.to(tl.bfloat16), mask=rmask[:, None])
    else:
        # Partials at [token, head, split]: acc [D], then (max, sum).
        slot = (tok.to(tl.int64) * HQ + head) * NSPLIT + split
        tl.store(part_acc_ptr + slot[:, None] * D + d[None, :], acc, mask=rmask[:, None])
        tl.store(part_ml_ptr + slot * 2, m_i, mask=rmask)
        tl.store(part_ml_ptr + slot * 2 + 1, l_i, mask=rmask)


@triton.jit
def _combine_kernel(part_acc_ptr, part_ml_ptr, v_scale_ptr, out_ptr, ns,
                    D: tl.constexpr, NSPLIT: tl.constexpr, ROWS: tl.constexpr):
    """ROWS (token, head) rows per program; ns splits each, NSPLIT = ns rounded up to a power of 2."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)  # flat token * HQ + head
    sp = tl.arange(0, NSPLIT)
    d = tl.arange(0, D)
    v_scale = tl.load(v_scale_ptr)
    tl.extra.cuda.gdc_wait()  # the attend kernel's partials
    slot = r.to(tl.int64)[:, None] * ns + sp[None, :]  # [ROWS, NSPLIT]
    live = (sp < ns)[None, :]
    m = tl.load(part_ml_ptr + slot * 2, mask=live, other=float("-inf"))
    l = tl.load(part_ml_ptr + slot * 2 + 1, mask=live, other=0.0)
    m_max = tl.max(m, axis=1)
    m_max = tl.where(m_max == float("-inf"), 0.0, m_max)
    w = tl.exp2(m - m_max[:, None])  # empty splits: exp2(-inf) = 0
    denom = tl.sum(w * l, axis=1)
    acc = tl.load(part_acc_ptr + slot[:, :, None] * D + d[None, None, :], mask=live[:, :, None], other=0.0)
    o = tl.sum(acc * w[:, :, None], axis=1) * (v_scale / tl.where(denom > 0, denom, 1.0))[:, None]
    tl.store(out_ptr + r.to(tl.int64)[:, None] * D + d[None, :], o.to(tl.bfloat16))


_ONES: dict = {}


def _one(device) -> torch.Tensor:
    key = str(device)
    if key not in _ONES:
        _ONES[key] = torch.ones((), dtype=torch.float32, device=device)
    return _ONES[key]


def _num_splits(batch, hkv, capacity, window, length):
    """Splits per (request, KV head): about two waves of programs on sliding layers, FULL_WAVES on
    full layers, whose long random-row gathers need more programs per SM in flight."""
    span = min(capacity, window + length - 1) if window else capacity
    most = max(1, triton.cdiv(span, BLOCK_N))
    want = triton.cdiv((2 if window else FULL_WAVES) * SMS, batch * hkv)
    nsplit = min(triton.next_power_of_2(want), triton.next_power_of_2(most), MAX_SPLITS)
    if window:
        # The window plus the block is 33 tiles: keep the most tiles per split at floor(tiles / nsplit)
        # and drop the splits that would be empty.
        tiles = triton.cdiv(span, BLOCK_N)
        nsplit = triton.cdiv(tiles, max(1, tiles // nsplit))
    return nsplit


def supported(*, q_len: int, batch: int, window: int, head_dim: int, num_q_heads: int,
              num_kv_heads: int, page_size: int) -> bool:
    return (
        head_dim == HEAD_DIM
        and 1 <= q_len <= 8
        and num_q_heads % num_kv_heads == 0
        and q_len * (num_q_heads // num_kv_heads) <= 128
        and page_size >= 1
        and (window > 0 or batch <= FULL_MAX_BATCH)
    )


def attend(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor,
           cache_seqlens: torch.Tensor, *, q_len: int, window: int, sm_scale: float,
           k_scale: torch.Tensor = None, v_scale: torch.Tensor = None,
           out: torch.Tensor = None) -> torch.Tensor:
    """q [batch * q_len, Hq, D] FP8 or BF16; caches [pages, page_size, Hkv, D] FP8; page_table
    int32 [batch, max_pages]; cache_seqlens int32 [batch] (keys including the block). window: keys
    a token sees, itself included (0 = all). Returns out, [batch * q_len, Hq, D] BF16 contiguous."""
    tokens, hq, d = q.shape
    batch = tokens // q_len
    page, hkv = k_cache.shape[1], k_cache.shape[2]
    device = q.device
    k_scale = _one(device) if k_scale is None else k_scale
    v_scale = _one(device) if v_scale is None else v_scale
    q = q.contiguous()
    nsplit = _num_splits(batch, hkv, page_table.shape[1] * page, window, q_len)
    group = hq // hkv
    qm = max(16, triton.next_power_of_2(q_len * group))
    if out is None:
        out = torch.empty((tokens, hq, d), device=device, dtype=torch.bfloat16)
    if nsplit > 1:
        part_acc = torch.empty((tokens * hq * nsplit, d), device=device, dtype=torch.float32)
        part_ml = torch.empty((tokens * hq * nsplit, 2), device=device, dtype=torch.float32)
    else:
        part_acc = part_ml = out  # unused
    _attend_kernel[(batch, hkv, nsplit)](
        q, k_cache, v_cache, k_scale, v_scale, page_table, cache_seqlens, out, part_acc, part_ml,
        page_table.shape[1], sm_scale,
        L=q_len, HQ=hq, HKV=hkv, D=d, QM=qm, PAGE=page, WINDOW=window, NSPLIT=nsplit, BN=BLOCK_N,
        ONE=bool(window) and triton.cdiv(window + q_len - 1, nsplit) <= BLOCK_N,
        num_warps=4, num_stages=1 if window and q_len > 1 else 3)
    if nsplit > 1:
        rows = COMBINE_ROWS_BIG if batch >= 16 and (tokens * hq) % COMBINE_ROWS_BIG == 0 else 1
        _combine_kernel[(tokens * hq // rows,)](
            part_acc, part_ml, v_scale, out, nsplit,
            D=d, NSPLIT=triton.next_power_of_2(nsplit), ROWS=rows, num_warps=2 if rows > 1 else 4,
            launch_pdl=True)
    return out
