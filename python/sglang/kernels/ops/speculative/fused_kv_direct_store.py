# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Direct DFlash context-KV writes for small updates to plain MHA pools.

The stacked projection remains in FusedKVMaterializeHelper. Destination pointer
metadata is built after pool allocation, outside capture. Public getters are
called again for every update to preserve layer-transfer readiness waits.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool


class DirectKVStoreError(RuntimeError):
    """A direct launch failed; the worker must not retry possibly partial writes."""


def _unit_or_absent_scale(value):
    # Tensor scales must never cause a device scalar read on the dispatch path.
    return value is None or (type(value) in (int, float) and value == 1)


def _pool_supported(pool):
    return (
        type(pool) is MHATokenToKVPool
        and not pool.is_quantized_kv_cache
        and pool.kv_cache_layout == "nhd"
        and pool.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and not torch.version.hip
    )


def _layer_ids(attn_layers):
    ids = []
    for attn in attn_layers:
        if not (
            _unit_or_absent_scale(attn.k_scale)
            and _unit_or_absent_scale(attn.v_scale)
        ):
            return None
        ids.append(attn.layer_id)
    return tuple(ids) if ids and len(set(ids)) == len(ids) else None


def _tensor_signature(value):
    return (
        value.data_ptr(),
        tuple(value.shape),
        tuple(value.stride()),
        value.dtype,
        value.device,
    )


class DirectKVStorePlan:
    def __init__(self, pool, layer_ids, k_caches, v_caches, metadata):
        self.pool = pool
        self.layer_ids = layer_ids
        self.k_caches = tuple(k_caches)
        self.v_caches = tuple(v_caches)
        self.signatures = tuple(
            (_tensor_signature(k), _tensor_signature(v))
            for k, v in zip(k_caches, v_caches)
        )
        self.metadata = metadata
        first = k_caches[0]
        self.device = first.device
        self.dtype = first.dtype
        self.num_layers = len(layer_ids)
        self.num_kv_heads, self.head_dim = first.shape[1:]


def prepare_direct_kv_store_plan(pool, attn_layers, *, num_kv_heads, head_dim):
    """Prepare stable destinations after allocation; unsupported pools use stock."""
    if not _pool_supported(pool) or not (num_kv_heads > 0 and 2 <= head_dim <= 256):
        return None
    layer_ids = _layer_ids(attn_layers)
    if layer_ids is None:
        return None
    k_caches, v_caches, rows = [], [], []
    for layer_id in layer_ids:
        if not pool.start_layer <= layer_id <= pool.end_layer:
            return None
        k = pool.get_key_buffer(layer_id)
        v = pool.get_value_buffer(layer_id)
        for value in (k, v):
            if not (
                value.is_cuda
                and value.dtype == pool.dtype
                and value.ndim == 3
                and tuple(value.shape[1:]) == (num_kv_heads, head_dim)
                and value.shape[0] > 0
                and value.stride(2) == 1
                and value.stride(1) == head_dim
                and value.stride(0) == num_kv_heads * head_dim
            ):
                return None
        if k.device != v.device or k.shape[0] != v.shape[0]:
            return None
        if k_caches and k.device != k_caches[0].device:
            return None
        k_caches.append(k)
        v_caches.append(v)
        rows.append([k.data_ptr(), v.data_ptr(), k.stride(0), v.stride(0), k.shape[0]])
    if torch.cuda.is_current_stream_capturing():
        return None
    metadata = torch.tensor(rows, device=k_caches[0].device, dtype=torch.int64)
    return DirectKVStorePlan(pool, layer_ids, k_caches, v_caches, metadata)


def _on_device(value, device, dtypes):
    return (
        isinstance(value, torch.Tensor)
        and value.device == device
        and value.dtype in dtypes
    )


def get_ready_direct_kv_store(
    plan,
    pool,
    attn_layers,
    cache_loc,
    commit_lens=None,
    *,
    k_norm_weights,
    eps_values,
    rotary_dim,
):
    """Return a three-tensor callback or None, without allocating device metadata.

    Locations already index this pool. Prefix commits write location zero;
    ordinary writes skip zero. Invalidated plans fall back, never rebuild here.
    """
    if plan is None or pool is not plan.pool or not _pool_supported(pool):
        return None
    if _layer_ids(attn_layers) != plan.layer_ids:
        return None
    device = plan.device
    integer_types = (torch.int32, torch.int64)
    if not _on_device(cache_loc, device, integer_types):
        return None
    tokens = cache_loc.numel()
    if tokens > 256:
        return None
    if commit_lens is None:
        if cache_loc.ndim != 1:
            return None
    elif not (
        _on_device(commit_lens, device, integer_types)
        and cache_loc.ndim == 2
        and cache_loc.shape[1] > 0
        and tuple(commit_lens.shape) == (cache_loc.shape[0],)
    ):
        return None
    if not (
        type(rotary_dim) is int
        and 0 < rotary_dim <= plan.head_dim
        and rotary_dim % 2 == 0
        and _on_device(k_norm_weights, device, (torch.bfloat16, torch.float32))
        and tuple(k_norm_weights.shape) == (plan.num_layers, plan.head_dim)
        and k_norm_weights.stride(1) == 1
        and _on_device(eps_values, device, (torch.float32,))
        and tuple(eps_values.shape) == (plan.num_layers,)
    ):
        return None
    # These getters enqueue HiCache waits on the current stream. Do not replace
    # them with cached views, private getters, or tensor object-identity checks.
    for index, layer_id in enumerate(plan.layer_ids):
        k = pool.get_key_buffer(layer_id)
        v = pool.get_value_buffer(layer_id)
        if (_tensor_signature(k), _tensor_signature(v)) != plan.signatures[index]:
            return None

    # VMM-backed views keep their reserved shape after backing finalization.
    # The pool's serving size can change while pointers and layouts stay fixed.
    capacity = min(pool.size + pool.page_size, plan.k_caches[0].shape[0])

    def direct_store(proj_out, cos_sin_cache, positions):
        if not (
            _on_device(proj_out, device, (torch.bfloat16,))
            and tuple(proj_out.shape)
            == (tokens, plan.num_layers, 2 * plan.num_kv_heads * plan.head_dim)
            and proj_out.stride(2) == 1
            and _on_device(cos_sin_cache, device, (torch.bfloat16, torch.float32))
            and cos_sin_cache.ndim == 2
            and cos_sin_cache.shape[1] == rotary_dim
            and cos_sin_cache.stride(1) == 1
            and _on_device(positions, device, integer_types)
            and tuple(positions.shape) == (tokens,)
        ):
            return False
        if tokens == 0:
            return True
        prefix = commit_lens is not None
        block = cache_loc.shape[1] if prefix else 1
        try:
            _direct_norm_rope_store[(tokens, plan.num_kv_heads, plan.num_layers)](
                proj_out,
                k_norm_weights,
                eps_values,
                cos_sin_cache,
                positions,
                plan.metadata,
                cache_loc,
                commit_lens if prefix else positions,
                proj_out.stride(0),
                proj_out.stride(1),
                k_norm_weights.stride(0),
                eps_values.stride(0),
                cos_sin_cache.stride(0),
                positions.stride(0),
                cache_loc.stride(0) if prefix else 0,
                cache_loc.stride(1) if prefix else cache_loc.stride(0),
                commit_lens.stride(0) if prefix else 0,
                capacity,
                HKV=plan.num_kv_heads,
                D=plan.head_dim,
                ROTARY=rotary_dim,
                BLOCK_HD=triton.next_power_of_2(plan.head_dim),
                BLOCK_SIZE=block,
                PREFIX=prefix,
                FP8_CACHE=plan.dtype == torch.float8_e4m3fn,
                num_warps=4,
            )
        except Exception as exc:
            raise DirectKVStoreError("DFlash direct KV launch failed") from exc
        return True

    return direct_store


@triton.jit
def _direct_norm_rope_store(
    KV, WEIGHT, EPS, COS_SIN, POS, DEST, LOC, COMMIT,
    kv_ctx_stride, kv_layer_stride, weight_layer_stride, eps_stride,
    cos_pos_stride, pos_stride, loc_batch_stride, loc_row_stride, commit_stride,
    pool_capacity,
    HKV: tl.constexpr, D: tl.constexpr, ROTARY: tl.constexpr,
    BLOCK_HD: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    PREFIX: tl.constexpr, FP8_CACHE: tl.constexpr,
):
    ctx = tl.program_id(0)
    head = tl.program_id(1)
    layer = tl.program_id(2)
    if PREFIX:
        batch = ctx // BLOCK_SIZE
        row = ctx % BLOCK_SIZE
        length = tl.load(COMMIT + batch * commit_stride)
        if row >= length:
            return
        loc = tl.load(LOC + batch * loc_batch_stride + row * loc_row_stride)
    else:
        loc = tl.load(LOC + ctx * loc_row_stride)
        if loc == 0:
            return
    loc = loc.to(tl.int64)
    capacity = tl.minimum(tl.load(DEST + layer * 5 + 4), pool_capacity)
    if (loc < 0) | (loc >= capacity):
        return

    if FP8_CACHE:
        k_cache = tl.load(DEST + layer * 5).to(tl.pointer_type(tl.float8e4nv))
        v_cache = tl.load(DEST + layer * 5 + 1).to(tl.pointer_type(tl.float8e4nv))
    else:
        k_cache = tl.load(DEST + layer * 5).to(tl.pointer_type(tl.bfloat16))
        v_cache = tl.load(DEST + layer * 5 + 1).to(tl.pointer_type(tl.bfloat16))
    k_stride = tl.load(DEST + layer * 5 + 2)
    v_stride = tl.load(DEST + layer * 5 + 3)
    k_write = k_cache + loc * k_stride + head * D
    v_write = v_cache + loc * v_stride + head * D

    # Match the existing stacked helper: weighted norm and NeoX rotation use
    # FP32, with one final BF16 rounding before any FP8 pool conversion.
    pos = tl.load(POS + ctx * pos_stride)
    epsilon = tl.load(EPS + layer * eps_stride).to(tl.float32)
    base = KV + ctx * kv_ctx_stride + layer * kv_layer_stride
    k_base = base + head * D
    v_base = base + HKV * D + head * D
    offs = tl.arange(0, BLOCK_HD)
    mask_hd = offs < D
    half: tl.constexpr = ROTARY // 2
    mask_half = offs < half
    k_raw = tl.load(k_base + offs, mask_hd, other=0.0).to(tl.float32)
    v_raw = tl.load(v_base + offs, mask_hd, other=0.0)
    inv_rms = tl.rsqrt(tl.sum(k_raw * k_raw) / D + epsilon)
    weight = tl.load(
        WEIGHT + layer * weight_layer_stride + offs, mask_hd, other=1.0
    ).to(tl.float32)
    k_normed = k_raw * inv_rms * weight

    table = COS_SIN + pos * cos_pos_stride
    cos = tl.load(table + offs, mask_half, other=1.0).to(tl.float32)
    sin = tl.load(table + half + offs, mask_half, other=0.0).to(tl.float32)
    first = tl.where(mask_half, k_normed, 0.0)
    second_raw = tl.load(k_base + half + offs, mask_half, other=0.0).to(tl.float32)
    second_weight = tl.load(
        WEIGHT + layer * weight_layer_stride + half + offs, mask_half, other=1.0
    ).to(tl.float32)
    second = second_raw * inv_rms * second_weight
    first_rotated = first * cos - second * sin
    second_rotated = second * cos + first * sin

    tl.store(v_write + offs, v_raw, mask_hd)
    tl.store(k_write + offs, first_rotated.to(tl.bfloat16), mask_half)
    tl.store(k_write + half + offs, second_rotated.to(tl.bfloat16), mask_half)
    mask_pass = (offs >= ROTARY) & (offs < D)
    tl.store(k_write + offs, k_normed.to(tl.bfloat16), mask_pass)
