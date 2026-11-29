"""Integer metadata for ordinary, page-size-one FA3 EXTEND.

The host mirrors are authoritative only on the ordinary EXTEND path. This
operator does not support a GPU-only/speculative or full-graph metadata plan.
"""

import torch


def extend_geometry_supported(seq_cpu, extend_cpu, prefix_cpu, batch_size, width):
    """Conservative host-only overflow/geometry gate; never reads a CUDA tensor."""
    if (
        not isinstance(seq_cpu, torch.Tensor)
        or seq_cpu.device.type != "cpu"
        or seq_cpu.dtype not in (torch.int32, torch.int64)
        or seq_cpu.ndim != 1
        or seq_cpu.numel() != batch_size
        or batch_size <= 0
        or not isinstance(extend_cpu, (list, tuple))
        or not isinstance(prefix_cpu, (list, tuple))
        or len(extend_cpu) != batch_size
        or len(prefix_cpu) != batch_size
        or width <= 0
    ):
        return False
    seq = seq_cpu.tolist()
    if any(type(x) is not int for x in (*extend_cpu, *prefix_cpu)):
        return False
    if any(
        e < 0 or p < 0 or s != e + p for s, e, p in zip(seq, extend_cpu, prefix_cpu)
    ):
        return False
    return max(seq) == width and sum(seq) <= 2**31 - 1


def can_use_fused_prefill_metadata(backend, batch, width):
    """No device-value branch, synchronization, environment flag, or collective."""
    if (
        backend.fa_impl_ver != 3
        or backend.page_size != 1
        or backend.use_mla
        or backend.is_encoder_decoder
        or backend.is_draft_runner
        or backend.attn_cp_size != 1
        or backend.local_attn_builder is not None
        or backend.is_prefill_aware_swa
        or backend._kv_shard_pool is not None
        or backend.kv_index_translator.is_translating
        or batch.encoder_lens is not None
        or batch.spec_info is not None
        or not extend_geometry_supported(
            batch.seq_lens_cpu,
            batch.extend_seq_lens_cpu,
            batch.extend_prefix_lens_cpu,
            batch.batch_size,
            width,
        )
    ):
        return False
    table = backend.req_to_token_pool.req_to_token
    vectors = (batch.seq_lens, batch.extend_seq_lens, batch.req_pool_indices)
    if (
        table.device.type != "cuda"
        or table.ndim != 2
        or table.dtype != torch.int32
        or table.shape[0] == 0
        or table.shape[1] < width
        or any(s <= 0 for s in table.stride())
    ):
        return False
    for tensor in vectors:
        if (
            tensor is None
            or tensor.device != table.device
            or tensor.dtype not in (torch.int32, torch.int64)
            or tensor.ndim != 1
            or tensor.numel() != batch.batch_size
            or tensor.stride(0) <= 0
        ):
            return False
    if backend.use_sliding_window_kv_pool:
        mapping = backend.token_to_kv_pool.full_to_swa_index_mapping
        if (
            mapping is None
            or mapping.device != table.device
            or mapping.dtype not in (torch.int32, torch.int64)
            or mapping.ndim != 1
            or mapping.numel() == 0
            or mapping.stride(0) <= 0
        ):
            return False
    return True


def fused_prefill_metadata(
    table, req_ids, seq_lens, extend_lens, width, mapping, has_prefix
):
    """Call only after the geometry gate; input indices obey PyTorch bounds.

    Rectangular tails are copied too. Negative indices (notably the allocator's
    -1 sentinel) use PyTorch's wraparound rule. Outputs are fresh, except for
    the two aliases that stock explicitly preserves. No write slots are touched.
    """
    from ._prefill_metadata import _prefill_metadata_kernel

    batch_size = req_ids.numel()
    full = torch.empty((batch_size, width), dtype=table.dtype, device=table.device)
    swa = torch.empty_like(full) if mapping is not None else None
    cache = (
        seq_lens
        if seq_lens.dtype == torch.int32
        else torch.empty_like(seq_lens, dtype=torch.int32)
    )
    cu_k = torch.empty(batch_size + 1, dtype=torch.int32, device=table.device)
    cu_q = torch.empty_like(cu_k) if has_prefix else cu_k
    _prefill_metadata_kernel[(batch_size, (width + 255) // 256)](
        table,
        req_ids,
        seq_lens,
        extend_lens,
        mapping,
        full,
        swa,
        cache,
        cu_k,
        cu_q,
        table.stride(0),
        table.stride(1),
        req_ids.stride(0),
        seq_lens.stride(0),
        extend_lens.stride(0),
        cache.stride(0),
        mapping.stride(0) if mapping is not None else 0,
        table.shape[0],
        mapping.numel() if mapping is not None else 0,
        width,
        batch_size,
        HAS_SWA=mapping is not None,
        HAS_PREFIX=has_prefix,
        WRITE_CACHE=cache is not seq_lens,
        BLOCK=256,
        num_warps=4,
        # Keep index assertions enabled, like the stock advanced-index gathers.
        debug=True,
    )
    return cache, cu_k, cu_q, full, swa
