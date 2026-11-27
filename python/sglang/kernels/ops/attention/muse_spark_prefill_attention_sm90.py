"""Muse Spark sm_90a prefill attention on the FP8 paged KV cache."""

import math

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 64
_TOKENS_PER_BLOCK = 24
_KEYS_PER_TILE = 128
_TILE_BYTES = 2 * _KEYS_PER_TILE * HEAD_DIM
_MAX_BLOCKS = 4096
_MAX_GRID = 160
# Fewest (request, KV head, 24-row) blocks of a sliding-window batch the kernel takes.
_MIN_WINDOW_BLOCKS = 32
_PARTIAL_FLOATS = 2 * 3 * 128 * 36
_TILE_BUDGET_BYTES = 256 << 20


@cache_once
def _jit_module():
    return load_jit(
        "muse_spark_prefill_attention_sm90",
        cuda_files=["muse_spark/prefill_attention_sm90.cuh"],
        cuda_wrappers=[("forward", "sglang::muse_spark_prefill_attention_sm90")],
    )


@cache_once
def is_supported(head_dim, q_heads, kv_heads, device):
    """Page size 1 and the FP8 e4m3 KV cache are checked by the caller."""
    shape_ok = (head_dim, q_heads, kv_heads) == (HEAD_DIM, Q_HEADS, KV_HEADS)
    return shape_ok and torch.cuda.get_device_capability(device) == (9, 0)


@cache_once
def _workspace(device):
    grid = min(
        torch.cuda.get_device_properties(device).multi_processor_count, _MAX_GRID
    )
    return (
        grid,
        torch.empty(grid * _PARTIAL_FLOATS, dtype=torch.float32, device=device),
        torch.zeros(_MAX_BLOCKS * 3 + 2, dtype=torch.int32, device=device),
        torch.ones(1, dtype=torch.float32, device=device),
    )


def muse_spark_prefill_attention_sm90(
    q,
    k_cache,
    v_cache,
    page_table,
    cache_seqlens,
    cu_seqlens_q,
    max_seqlen_q,
    window,
    softmax_scale,
    out=None,
):
    batch = cache_seqlens.shape[0]
    n_qblocks = -(-max_seqlen_q // _TOKENS_PER_BLOCK)
    blocks = batch * KV_HEADS * n_qblocks
    grid, part, counter, ones = _workspace(q.device)
    # Smaller sliding-window batches run stock FlashAttention.
    if blocks > _MAX_BLOCKS or (window and blocks < _MIN_WINDOW_BLOCKS):
        return None
    ws_blocks = (
        (max_seqlen_q + window) // _KEYS_PER_TILE + 2
        if window
        else -(-page_table.shape[1] // _KEYS_PER_TILE)
    )
    stream_k = not window and page_table.shape[1] > max_seqlen_q
    q = q.view(-1, Q_HEADS, HEAD_DIM)
    if out is None or out.dtype != torch.bfloat16:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    group = max(1, _TILE_BUDGET_BYTES // (KV_HEADS * ws_blocks * _TILE_BYTES))
    tiles = torch.empty(
        min(group, batch) * KV_HEADS * ws_blocks * _TILE_BYTES,
        dtype=torch.uint8,
        device=q.device,
    )
    for b0 in range(0, batch, group):
        b1 = min(batch, b0 + group)
        _jit_module().forward(
            q,
            k_cache,
            v_cache,
            page_table[b0:b1],
            cache_seqlens[b0:b1],
            cu_seqlens_q[b0 : b1 + 1],
            ones,
            out.view(-1, Q_HEADS, HEAD_DIM),
            tiles,
            part,
            counter,
            window,
            ws_blocks,
            n_qblocks,
            softmax_scale * math.log2(math.e),
            grid,
            stream_k,
        )
    return out
