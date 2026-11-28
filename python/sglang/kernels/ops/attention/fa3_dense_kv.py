"""Dense ``[batch, page-table width]`` copies of page-1 FP8 K/V, read by FA3 with TMA.
FP8 head_dim 64 keeps FA3's tile, key-block order and splits: same bits as the paged call."""

import torch
import triton
import triton.language as tl

_BLOCK_N = 160  # FA3's key block for FP8 head_dim 64 (tile_size_fwd_sm90)
_PAD = 256  # finite rows past each request for FA3's last key block
SCRATCH_BYTES = 192 << 20  # per K and V
# H200 FP8 TMA savings per million (query, key) pairs, at 16 query heads.
# Charge cold, scattered HBM reads conservatively; a small resident pool
# underestimates the copy cost when short queries attend long contexts.
_SAVED_US_PER_M_PAIRS = 0.33, 0.6
_COPY_US, _COPY_US_PER_K_ROWS, _MARGIN_US = 3.5, 0.8, 5.0


def dense_kv_span(extend_lens, seq_lens, window_left, width, row_bytes, q_heads):
    pairs = rows = span = 0
    for new, keys in zip(extend_lens, seq_lens):
        if window_left < 0:
            pairs += new * (keys - (new - 1) / 2)
            n = keys + _PAD
        else:
            pairs += new * min(keys, window_left + 1)
            n = min(keys, new + window_left + _BLOCK_N) + _PAD
        rows, span = rows + n, max(span, n)
    saved = _SAVED_US_PER_M_PAIRS[window_left >= 0] * pairs / 1e6 * q_heads / 16
    copy = _COPY_US + _COPY_US_PER_K_ROWS * rows / 1e3 * row_bytes / 128 + _MARGIN_US
    fits = len(seq_lens) * width * row_bytes <= SCRATCH_BYTES
    return span if fits and saved > copy else 0


@triton.jit(do_not_specialize=["pt_stride", "width"])
def _dense_kv_kernel(
    K, V, KD, VD, PT, SEQ, CU_Q, pt_stride, k_stride, v_stride, width,
    WINDOW: tl.constexpr, BLOCK_N: tl.constexpr, PAD: tl.constexpr, WORDS: tl.constexpr,
):  # fmt: skip
    b = tl.program_id(1)
    seq = tl.load(SEQ + b)
    lo = 0
    if WINDOW >= 0:
        new = tl.load(CU_Q + b + 1) - tl.load(CU_Q + b)
        lo = tl.maximum(seq - new - WINDOW, 0) // BLOCK_N * BLOCK_N
    rows = lo + tl.program_id(0) * 64 + tl.arange(0, 64)
    keep = (rows < tl.minimum(seq + PAD, width))[:, None]
    src = tl.load(PT + b * pt_stride + rows, mask=rows < seq, other=0).to(tl.int64)
    w = tl.arange(0, WORDS)[None, :]
    src = src[:, None]
    dst = (b * width + rows).to(tl.int64)[:, None] * WORDS + w
    real = (rows < seq)[:, None]
    tl.store(KD + dst, tl.load(K + src * k_stride + w, mask=real, other=0), mask=keep)
    tl.store(VD + dst, tl.load(V + src * v_stride + w, mask=real, other=0), mask=keep)


def stage_dense_kv(k_pool, v_pool, page_table, seq_lens, cu_q, scratch, window, span):
    batch, width = page_table.shape
    shape = (batch, width, *k_pool.shape[2:])
    kd, vd = scratch[:, : batch * width * k_pool[0].numel()].unflatten(1, shape)
    _dense_kv_kernel[(triton.cdiv(span, 64), batch)](
        *(t.view(torch.int32) for t in (k_pool, v_pool, kd, vd)),
        page_table, seq_lens, cu_q, page_table.stride(0),
        k_pool.stride(0) // 4, v_pool.stride(0) // 4, width,
        WINDOW=window, BLOCK_N=_BLOCK_N, PAD=_PAD, WORDS=k_pool[0].numel() // 4,
    )  # fmt: skip
    return kd, vd
