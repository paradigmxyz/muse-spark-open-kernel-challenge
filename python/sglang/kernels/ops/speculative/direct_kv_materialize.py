# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations
from typing import Optional
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.cache_move import _saturate_to_fp8_range

@triton.jit
def cache_cast(value, scale, CACHE_DTYPE: tl.constexpr, FP8: tl.constexpr, SCALE_IS_TENSOR: tl.constexpr):
    if FP8:
        source_dtype = value.dtype
        value = value.to(tl.float32)
        if SCALE_IS_TENSOR:
            scale = scale.to(source_dtype).to(tl.float32)
            value = tl.div_rn(value, scale)
        else:
            value = value * tl.div_rn(1.0, scale)
        value = value.to(source_dtype)
        value = _saturate_to_fp8_range(value, 448.0, source_dtype)
    return value.to(CACHE_DTYPE)

@triton.jit
def direct_norm_rope_cache(
    kv_ptr,  # [total_ctx, n_layers, kv_size * 2]
    k_norm_weight_ptr,  # [n_layers, head_dim]
    eps_ptr,  # [n_layers]
    cos_sin_cache_ptr,  # [max_pos, rotary_dim]
    positions_ptr,  # [total_ctx]
    k_cache_table,
    v_cache_table,
    loc_2d_ptr,
    commit_lens_ptr,
    k_scales_ptr,
    v_scales_ptr,
    kv_stride_ctx,
    kv_stride_layer,
    k_norm_weight_stride_layer,
    cos_sin_stride_pos,
    cache_row_stride,
    cache_head_stride,
    block_size,
    CACHE_DTYPE: tl.constexpr,
    FP8: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr,
    V_SCALE_IS_TENSOR: tl.constexpr,
    total_ctx,
    n_layers: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    kv_size: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary_dim: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    """Fused RMSNorm(K) + RoPE(K) materialization. Grid: (total_ctx, num_kv_heads, n_layers)."""
    ctx_id = tl.program_id(0)
    head_id = tl.program_id(1)
    layer_id = tl.program_id(2)
    if ctx_id >= total_ctx or layer_id >= n_layers:
        return

    position = tl.load(positions_ptr + ctx_id)
    eps = tl.load(eps_ptr + layer_id).to(tl.float32)
    kv_base = kv_ptr + ctx_id * kv_stride_ctx + layer_id * kv_stride_layer
    k_base = kv_base + head_id * head_dim
    v_base = kv_base + kv_size + head_id * head_dim
    # Keep every source row's norm/RoPE arithmetic; only stores are prefix-masked.
    request = ctx_id // block_size
    in_request = ctx_id % block_size
    committed = in_request < tl.load(commit_lens_ptr + request)
    loc = tl.load(loc_2d_ptr + ctx_id)
    k_cache = tl.load(k_cache_table + layer_id).to(tl.pointer_type(CACHE_DTYPE))
    v_cache = tl.load(v_cache_table + layer_id).to(tl.pointer_type(CACHE_DTYPE))
    k_write = k_cache + loc * cache_row_stride + head_id * cache_head_stride
    v_write = v_cache + loc * cache_row_stride + head_id * cache_head_stride
    k_scale = tl.load(k_scales_ptr + layer_id)
    v_scale = tl.load(v_scales_ptr + layer_id)

    offs = tl.arange(0, BLOCK_HD)
    mask_hd = offs < head_dim
    mask_half = offs < half_rotary_dim

    k_raw = tl.load(k_base + offs, mask=mask_hd, other=0.0).to(tl.float32)
    v_raw = tl.load(v_base + offs, mask=mask_hd, other=0.0)

    inv_rms = tl.rsqrt(tl.sum(k_raw * k_raw) / head_dim + eps)
    norm_w = tl.load(
        k_norm_weight_ptr + layer_id * k_norm_weight_stride_layer + offs,
        mask=mask_hd,
        other=1.0,
    ).to(tl.float32)
    k_normed = k_raw * inv_rms * norm_w

    cos_sin_base = cos_sin_cache_ptr + position * cos_sin_stride_pos
    cos_v = tl.load(cos_sin_base + offs, mask=mask_half, other=1.0).to(tl.float32)
    sin_v = tl.load(
        cos_sin_base + half_rotary_dim + offs, mask=mask_half, other=0.0
    ).to(tl.float32)

    k_first = tl.where(mask_half, k_normed, 0.0)
    k_second_raw = tl.load(
        k_base + half_rotary_dim + offs, mask=mask_half, other=0.0
    ).to(tl.float32)
    norm_w_second = tl.load(
        k_norm_weight_ptr
        + layer_id * k_norm_weight_stride_layer
        + half_rotary_dim
        + offs,
        mask=mask_half,
        other=1.0,
    ).to(tl.float32)
    k_second = k_second_raw * inv_rms * norm_w_second

    k_rot_first = k_first * cos_v - k_second * sin_v
    k_rot_second = k_second * cos_v + k_first * sin_v

    # Retain the exact BF16 cut the old temporary tensors supplied.
    cache_v = cache_cast(v_raw, v_scale, CACHE_DTYPE, FP8, V_SCALE_IS_TENSOR)
    cache_k_first = cache_cast(k_rot_first.to(v_raw.dtype), k_scale, CACHE_DTYPE, FP8, K_SCALE_IS_TENSOR)
    cache_k_second = cache_cast(k_rot_second.to(v_raw.dtype), k_scale, CACHE_DTYPE, FP8, K_SCALE_IS_TENSOR)
    tl.store(v_write + offs, cache_v, mask=mask_hd & committed)
    tl.store(k_write + offs, cache_k_first, mask=mask_half & committed)
    tl.store(k_write + half_rotary_dim + offs, cache_k_second, mask=mask_half & committed)
    mask_pass = (offs >= rotary_dim) & (offs < head_dim)
    cache_k_pass = cache_cast(k_normed.to(v_raw.dtype), k_scale, CACHE_DTYPE, FP8, K_SCALE_IS_TENSOR)
    tl.store(k_write + offs, cache_k_pass, mask=mask_pass & committed)



"""Host admission appended to the source-bound direct prefix kernel module."""
import logging

logger = logging.getLogger(__name__)


class DirectBF16PrefixPlan:
    def __init__(self, buffers, helper):
        self.buffers = buffers
        self.device = buffers[0][0].device
        self.layers = helper.n_layers
        self.heads = helper.num_kv_heads
        self.head_dim = helper.head_dim
        self.rotary_dim = helper.rotary_dim
        self.row_stride = buffers[0][0].stride(0)
        self.head_stride = buffers[0][0].stride(1)
        self.k_table = torch.tensor([pair[0].data_ptr() for pair in buffers], dtype=torch.int64, device=self.device)
        self.v_table = torch.tensor([pair[1].data_ptr() for pair in buffers], dtype=torch.int64, device=self.device)
        self.unit_scales = torch.ones(self.layers, dtype=torch.float32, device=self.device)

    def can_write(self, hidden, locations, commits):
        supported = (
            hidden.is_cuda and hidden.device == self.device and hidden.dtype == torch.bfloat16
            and hidden.ndim == 2 and locations is not None and commits is not None
            and locations.device == self.device and commits.device == self.device
            and locations.dtype == torch.int64 and commits.dtype == torch.int32
            and locations.ndim == 2 and locations.shape[1] > 0 and commits.ndim == 1
            and locations.shape[0] == commits.shape[0] and locations.numel() == hidden.shape[0]
            and locations.is_contiguous() and commits.is_contiguous()
        )
        if not supported and not getattr(self, "_direct_metadata_fallback_logged", False):
            _prefix_log_once(
                self, "_direct_metadata_fallback_logged",
                "DFLASH direct prefix KV fallback: incompatible prefix tensor metadata; hidden=%s locations=%s commits=%s",
                _prefix_tensor_metadata(hidden), _prefix_tensor_metadata(locations), _prefix_tensor_metadata(commits),
            )
        return supported

    def materialize(self, proj, norm_weights, eps, rope, positions, locations, commits):
        rows = proj.shape[0]
        direct_norm_rope_cache[(rows, self.heads, self.layers)](
            proj, norm_weights, eps, rope, positions,
            self.k_table, self.v_table, locations, commits,
            self.unit_scales, self.unit_scales,
            proj.stride(0), proj.stride(1), norm_weights.stride(0), rope.stride(0),
            self.row_stride, self.head_stride, locations.shape[1],
            tl.bfloat16, False, False, False,
            rows, self.layers, self.heads, self.head_dim, self.heads * self.head_dim,
            self.rotary_dim, self.rotary_dim // 2, triton.next_power_of_2(self.head_dim),
            num_warps=4,
        )
        if not getattr(self, "_direct_enqueue_logged", False):
            if torch.cuda.is_current_stream_capturing():
                _prefix_log_once(
                    self, "_direct_capture_record_logged",
                    "DFLASH direct prefix KV kernel recorded in CUDA capture: symbol=direct_norm_rope_cache rows=%d layers=%d heads=%d head_dim=%d; replay/completion not established",
                    rows, self.layers, self.heads, self.head_dim,
                )
            else:
                _prefix_log_once(
                    self, "_direct_enqueue_logged",
                    "DFLASH direct prefix KV kernel enqueued: symbol=direct_norm_rope_cache rows=%d layers=%d heads=%d head_dim=%d; enqueue is not completion",
                    rows, self.layers, self.heads, self.head_dim,
                )


def _make_prefix_plan(pool, layers, helper):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    # The exact class excludes SWA/Unified/PageMajor/striped/quantized adapters.
    if type(pool) is not MHATokenToKVPool:
        return None, "pool type=" + type(pool).__name__
    if pool.dtype != torch.bfloat16 or pool.store_dtype != torch.bfloat16:
        return None, "non-BF16 draft cache"
    if pool.kv_cache_layout != "nhd" or pool.v_head_dim != pool.head_dim:
        return None, "unsupported layout or asymmetric K/V"
    if helper.n_layers != len(layers) or helper.head_dim != pool.head_dim or helper.num_kv_heads != pool.head_num:
        return None, "helper/pool geometry mismatch"
    buffers = []
    intervals = []
    reference_shape = None
    for layer in layers:
        index = layer.self_attn.attn.layer_id - pool.start_layer
        if not 0 <= index < len(pool.k_buffer) or not 0 <= index < len(pool.v_buffer):
            return None, "layer mapping outside plain pool"
        pair = (pool.k_buffer[index], pool.v_buffer[index])
        for value in pair:
            if not value.is_cuda or value.dtype != torch.bfloat16 or value.ndim != 3 or not value.is_contiguous():
                return None, "noncontiguous/untyped NHD destination"
            if value.shape[1:] != (helper.num_kv_heads, helper.head_dim):
                return None, "destination head geometry mismatch"
            if reference_shape is None:
                reference_shape = (value.device, tuple(value.shape), tuple(value.stride()))
            elif reference_shape != (value.device, tuple(value.shape), tuple(value.stride())):
                return None, "heterogeneous destination metadata"
            intervals.append((value.data_ptr(), value.data_ptr() + value.numel() * value.element_size()))
        buffers.append(pair)
    ordered = sorted(intervals)
    if any(right[0] < left[1] for left, right in zip(ordered, ordered[1:])):
        return None, "aliased K/V or layer destinations"
    if not buffers or torch.version.hip is not None or torch.cuda.get_device_capability(buffers[0][0].device) != (9, 0):
        return None, "not a Hopper CUDA destination"
    return DirectBF16PrefixPlan(buffers, helper), "plain BF16 NHD Hopper prefix"


def get_direct_prefix_plan(owner, pool, layers, helper):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        _prefix_log_once(owner, "_direct_backend_fallback_logged",
                         "DFLASH direct prefix KV fallback: backend is not NVIDIA CUDA")
        return None
    # Plain pool construction/rebinding replaces these lists. VA finalization
    # backs the same addresses; CPU HiCache restoration writes existing buffers.
    key = (id(pool), id(getattr(pool, "k_buffer", None)), id(getattr(pool, "v_buffer", None)),
           id(helper), tuple(layer.self_attn.attn.layer_id for layer in layers))
    previous = getattr(owner, "_direct_prefix_plan_cache", None)
    if previous is not None and previous[0] == key:
        return previous[1]
    # Never create a host-fed pointer table on the first captured invocation.
    if torch.cuda.is_current_stream_capturing():
        _prefix_log_once(owner, "_direct_capture_fallback_logged",
                         "DFLASH direct prefix KV fallback: first capture has no prebound plan")
        return None
    plan, reason = _make_prefix_plan(pool, layers, helper)
    # Retain identity owners as well as Tensor views: object ids cannot be
    # recycled into an apparently unchanged binding after a pool rebuild.
    owners = (pool, helper, getattr(pool, "k_buffer", None), getattr(pool, "v_buffer", None))
    owner._direct_prefix_plan_cache = (key, plan, owners)
    logger.info("DFLASH direct prefix KV binding: enabled=%s, reason=%s", plan is not None, reason)
    return plan


def _prefix_log_once(owner, flag, message, *args):
    if not getattr(owner, flag, False):
        logger.info(message, *args)
        setattr(owner, flag, True)


def _prefix_tensor_metadata(value):
    if value is None:
        return None
    return (tuple(value.shape), str(value.dtype), str(value.device), value.is_contiguous())
