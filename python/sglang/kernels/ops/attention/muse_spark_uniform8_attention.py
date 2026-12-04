"""Fixed DFlash-eight SWA attention. The custom path fuses the original output norm/gate math.

Construction provenance excludes DSPARK and mixed algorithm history. The DFLASH
worker and graph runner publish uniform offsets. Full and large-batch verify
retain public FA3. The direct core also permits bounded wider-batch research.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _attention_partial_kernel(
    QUERY, POS, K_CACHE, V_CACHE, PAGE_TABLE, CACHE_SEQLENS, K_SCALE: tl.constexpr,
    PART_ACC, PART_MAX, PART_SUM,
    BATCH: tl.constexpr, LENGTH: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
    D: tl.constexpr, PAGE: tl.constexpr, TABLE_COLS: tl.constexpr,
    WINDOW: tl.constexpr, SPAN: tl.constexpr, SPLITS: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
    SM_SCALE: tl.constexpr,
):
    batch = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    GROUP: tl.constexpr = HQ // HKV
    N_ROWS: tl.constexpr = BATCH * LENGTH * HQ
    rr = tl.arange(0, BM)
    dd = tl.arange(0, D)
    nn = tl.arange(0, BK)
    token = rr // GROUP
    head = kv_head * GROUP + rr % GROUP
    valid_row = rr < LENGTH * GROUP
    row = (batch * LENGTH + token) * HQ + head
    query = tl.load(QUERY + row[:, None] * D + dd[None, :], valid_row[:, None], 0.0)
    end = tl.load(CACHE_SEQLENS + batch)
    position = end - LENGTH + token
    if WINDOW > 0:
        start = tl.maximum(0, end - LENGTH - WINDOW + 1)
    else:
        start = 0
    scale = K_SCALE * SM_SCALE * 1.4426950408889634
    maximum = tl.full((BM,), -float('inf'), tl.float32)
    normalizer = tl.full((BM,), 0.0, tl.float32)
    accumulator = tl.full((BM, D), 0.0, tl.float32)
    for iteration in range(tl.cdiv(tl.minimum(end - start, SPAN), SPLITS * BK)):
        times = start + (iteration * SPLITS + split) * BK + nn
        valid_time = (times < end) & (times >= 0) & (times // PAGE < TABLE_COLS)
        physical_page = tl.load(PAGE_TABLE + batch * TABLE_COLS + times // PAGE, valid_time, 0)
        valid_time = valid_time & (physical_page >= 0)
        physical_row = physical_page.to(tl.int64) * PAGE + times % PAGE
        offsets = (physical_row * HKV + kv_head) * D
        keys = tl.load(K_CACHE + offsets[None, :] + dd[:, None], valid_time[None, :], 0.0)
        values = tl.load(V_CACHE + offsets[:, None] + dd[None, :], valid_time[:, None], 0.0)
        scores = tl.dot(query, keys, out_dtype=tl.float32, max_num_imprecise_acc=32) * scale
        visible = valid_row[:, None] & valid_time[None, :]
        visible = visible & (times[None, :] <= position[:, None])
        if WINDOW > 0:
            visible = visible & (times[None, :] > position[:, None] - WINDOW)
        scores = tl.where(visible, scores, -float('inf'))
        new_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
        safe_maximum = tl.where(new_maximum == -float('inf'), 0.0, new_maximum)
        alpha = tl.where(normalizer > 0.0, tl.exp2(maximum - safe_maximum), 0.0)
        # FA3 scales probabilities and their FP32 denominator by 2^8 before the FP8 cast.
        probabilities = tl.exp2(scores - safe_maximum[:, None] + 8.0)
        accumulator = accumulator * alpha[:, None]
        accumulator = tl.dot(probabilities.to(tl.float8e4nv), values, accumulator,
                             out_dtype=tl.float32, max_num_imprecise_acc=32)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        maximum = new_maximum
    tl.store(PART_ACC + split * N_ROWS * D + row[:, None] * D + dd[None, :], accumulator, valid_row[:, None])
    tl.store(PART_MAX + split * N_ROWS + row, maximum, valid_row)
    tl.store(PART_SUM + split * N_ROWS + row, normalizer, valid_row)


@triton.jit
def _sliding_reduce_norm_gate_kernel(
    PART_ACC, PART_MAX, PART_SUM, V_SCALE: tl.constexpr, QKV, OUT,
    N_ROWS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    STRIDE_QKV: tl.constexpr, SPLITS: tl.constexpr, RM: tl.constexpr,
):
    rows = tl.program_id(0) * RM + tl.arange(0, RM)
    splits = tl.arange(0, SPLITS)
    dd = tl.arange(0, D)
    valid_row = rows < N_ROWS
    maxima = tl.load(PART_MAX + splits[:, None] * N_ROWS + rows[None, :], valid_row[None, :], -float('inf'))
    maximum = tl.max(maxima, axis=0)
    maximum = tl.where(valid_row & (maximum != -float('inf')), maximum, 0.0)
    alpha = tl.exp2(maxima - maximum[None, :])
    sums = tl.load(PART_SUM + splits[:, None] * N_ROWS + rows[None, :], valid_row[None, :], 0)
    denominator = tl.sum(sums * alpha, axis=0)
    denominator = tl.where(valid_row & (denominator > 0.0), denominator, 1.0)
    values = tl.load(
        PART_ACC + splits[:, None, None] * N_ROWS * D + rows[None, :, None] * D + dd[None, None, :],
        valid_row[None, :, None], 0,
    )
    combined = tl.sum(values * alpha[:, :, None], axis=0) / denominator[:, None]
    # FA3 presents BF16 attention output to the final normalization.
    rounded = (combined * V_SCALE).to(tl.bfloat16).to(tl.float32)
    inverse_rms = tl.rsqrt(tl.sum(rounded * rounded, axis=1) / D + 1e-5)
    gate_offset = (rows // HQ) * STRIDE_QKV + (HQ + 2 * HKV) * D + (rows % HQ) * D
    gate = tl.load(QKV + gate_offset[:, None] + dd[None, :], valid_row[:, None], 0).to(tl.float32)
    result = rounded * inverse_rms[:, None] * tl.sigmoid(gate)
    tl.store(OUT + rows[:, None] * D + dd[None, :], result, valid_row[:, None])


def fixed_dflash8_target(algorithm, is_draft_runner, draft_tokens, topk):
    """Bind eligibility once, during construction of a fresh target backend."""
    return (
        algorithm.is_dflash() and not is_draft_runner
        and draft_tokens == 8 and topk in (0, 1)
    )


def gated_uniform8_attention(query, qkv, positions, k_cache, v_cache, page_table,
                       cache_seqlens, *, page_size, softmax_scale):
    """Retain the BF16 attention boundary and every visible SWA key."""
    batch = cache_seqlens.numel()
    tokens = batch * 8
    if not (
        0 < batch <= 32 and page_size in (1, 64)
        and query.is_cuda and query.dtype == torch.float8_e4m3fn
        and query.shape == (tokens, 1024) and query.is_contiguous()
        and qkv.shape == (tokens, 2304) and qkv.dtype == torch.bfloat16
        and qkv.stride(1) == 1 and qkv.stride(0) >= 2304
        and positions.shape == (tokens,)
        and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
        and cache_seqlens.dtype == torch.int32
        and cache_seqlens.is_contiguous()
        and page_table.dtype == torch.int32 and page_table.ndim == 2
        and page_table.shape[0] == batch and page_table.is_contiguous()
    ):
        return None
    for cache in (k_cache, v_cache):
        if not (cache.dtype == torch.float8_e4m3fn and cache.ndim == 2
                and cache.shape[1] == 128 and cache.is_contiguous()):
            return None
    if k_cache.shape != v_cache.shape:
        return None
    tensors = (qkv, positions, k_cache, v_cache, page_table, cache_seqlens)
    if any(t.device != query.device for t in tensors):
        return None
    splits = min(128, triton.next_power_of_2(triton.cdiv(512, batch * 2)))
    acc = torch.empty((splits, tokens * 16, 64), dtype=torch.float32, device=query.device)
    maxima = torch.empty((splits, tokens * 16), dtype=torch.float32, device=query.device)
    sums = torch.empty_like(maxima)
    out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=query.device)
    _attention_partial_kernel[(batch, 2, splits)](
        query, positions, k_cache, v_cache, page_table, cache_seqlens, 1.0,
        acc, maxima, sums, batch, 8, 16, 2, 64, page_size, page_table.shape[1],
        2048, 2055, splits, 64, 64, softmax_scale, num_warps=4, num_stages=2,
    )
    rm = 1 if splits >= 64 else 4
    _sliding_reduce_norm_gate_kernel[(triton.cdiv(tokens * 16, rm),)](
        acc, maxima, sums, 1.0, qkv, out, tokens * 16, 16, 2, 64, qkv.stride(0),
        splits, rm, num_warps=4,
    )
    return out


def try_dflash_uniform8_gated_attention(
    instance,
    backend,
    forward_batch,
    query,
    qkv,
    positions,
    *,
    attn_cp_size,
    attn_dcp_size,
    cp_active,
):
    """Return gated attention after successful production preparation, or None.

    The caller must first complete `_fused_fa3_qk_norm`. Its query and cache
    writes are prerequisites. This adapter does not run preparation again.
    """
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang.srt.speculative.spec_info import SpecInputType

    if not getattr(backend, "muse_fixed_dflash8_target", False):
        return None
    layer = instance.attn
    metadata = backend.forward_metadata
    spec_info = forward_batch.spec_info
    batch = forward_batch.batch_size
    if not (
        isinstance(backend, FlashAttentionBackend)
        and backend.fa_impl_ver == 3
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and backend.kv_cache_dtype_str != "auto"
        and not backend.kv_cache_is_mxfp8
        and not backend.use_mla
        and not backend.fa_skip_kv_cache
        and backend._kv_shard_pool is None
        and not backend.is_draft_runner
        and backend.local_attn_builder is None
        and not backend.is_prefill_aware_swa
        and metadata is not None
        and forward_batch.forward_mode.is_target_verify()
        and spec_info is not None
        and spec_info.spec_input_type == SpecInputType.DFLASH_VERIFY
        and getattr(spec_info, "ragged_verify_layout", None) is None
        and getattr(spec_info, "custom_mask", None) is None
        and getattr(spec_info, "topk", 1) == 1
        and spec_info.draft_token_num == 8
        and spec_info.num_tokens_per_req == 8
        and backend.topk in (0, 1)
        and 0 < batch <= 4
        and qkv.shape[0] == batch * 8
        and instance.use_qk_norm
        and instance.use_o_norm
        and instance.use_o_gate
        and instance.norm_eps == 1e-5
        and (instance.num_heads, instance.num_kv_heads, instance.head_dim)
        == (16, 2, 64)
        and layer.attn_type == AttentionType.DECODER
        and not layer.is_cross_attention
        and layer.sliding_window_size == 2047
        and layer.logit_cap == 0.0
        and layer.k_scale is None
        and layer.v_scale is None
        and forward_batch.dcp_kv_mask is None
        and attn_cp_size == 1
        and attn_dcp_size == 1
        and not cp_active
        and not getattr(forward_batch, "mha_return_lse", False)
        and getattr(forward_batch, "_attn_output", None) is None
        and metadata.local_attn_metadata is None
        and metadata.swa_spec_metadata is None
        and metadata.swa_page_table is not None
        and metadata.swa_out_cache_loc is not None

    ):
        return None
    pool = backend.token_to_kv_pool
    if not (
        isinstance(pool, SWAKVPool)
        and backend.use_sliding_window_kv_pool
        and pool.dtype == torch.float8_e4m3fn
        and pool.layers_mapping.get(instance.layer_idx, (None, False))[1]
        and isinstance(pool.swa_kv_pool, MHATokenToKVPool)
        and not pool.swa_kv_pool.is_quantized_kv_cache
        and not pool.swa_kv_pool.use_hnd
        and pool.swa_kv_pool.kv_cache_layout in ("nhd", "page_major")
    ):
        return None
    # Pool accessors retain hierarchical-cache transfer synchronization.
    key_cache, value_cache = pool.get_kv_buffer(instance.layer_idx)
    for cache in (key_cache, value_cache):
        if not (
            cache.ndim == 3
            and cache.shape[1:] == (2, 64)
            and cache.is_contiguous()
        ):
            return None
    return gated_uniform8_attention(
        query,
        qkv,
        positions,
        key_cache.view(key_cache.shape[0], 128),
        value_cache.view(value_cache.shape[0], 128),
        metadata.swa_page_table,
        metadata.cache_seqlens_int32,
        page_size=backend.page_size,
        softmax_scale=layer.scaling,
    )
