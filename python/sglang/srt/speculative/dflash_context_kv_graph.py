# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

"""Pointer tables that let the DFlash drafter write its context K/V straight into the target's KV pool from one kernel
(the direct store in fused_kv_materialize.py). Only BF16, unquantized MHA pools (or an SWA pool's full pool) without
layer-transfer counters qualify; for any other pool it returns None and the per-layer store runs."""

import torch


def direct_cache_metadata(pool, layers):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    kv_pool = pool
    if isinstance(pool, SWAKVPool):
        if pool.layer_transfer_counter is not None or any(
            pool.layers_mapping[layer.self_attn.attn.layer_id][1] for layer in layers
        ):
            return None
        kv_pool = pool.full_kv_pool
    if not (
        isinstance(kv_pool, MHATokenToKVPool)
        and kv_pool.dtype == torch.bfloat16
        and kv_pool.store_dtype == torch.bfloat16
        and not kv_pool.is_quantized_kv_cache
        and kv_pool.layer_transfer_counter is None
    ):
        return None
    buffers = []
    for layer in layers:
        attn = layer.self_attn
        if any(
            s is not None and float(s) != 1.0
            for s in (attn.attn.k_scale, attn.attn.v_scale)
        ):
            return None
        buffers.extend(pool.get_kv_buffer(attn.attn.layer_id))
        for buf in buffers[-2:]:
            if (
                not buf.is_cuda
                or buf.dtype != torch.bfloat16
                or buf.ndim != 3
                or tuple(buf.shape[1:]) != (attn.num_kv_heads, attn.head_dim)
                or buf.stride(2) != 1
                or buf.stride(1) != attn.head_dim
            ):
                return None
    return kv_pointer_table(buffers), buffers


def kv_pointer_table(buffers):
    rows = [
        [k.data_ptr(), v.data_ptr(), k.stride(0), v.stride(0)]
        for k, v in zip(buffers[::2], buffers[1::2])
    ]
    return torch.tensor(rows, dtype=torch.int64, device=buffers[0].device)
