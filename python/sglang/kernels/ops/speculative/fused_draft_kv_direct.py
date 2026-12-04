# Copyright 2023-2024 SGLang Team
# Copyright 2026 Training Day contributors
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
"""Prospective all-layer DFlash norm/RoPE plus prefix-valid FP8 writes.

Retains the existing BF16 projection and both BF16 rounding boundaries. One
(context row, KV head, layer) launch replaces final BF16 K/V scratch and the
per-layer pool writes. Cache pointers/scales are ordinary tuple kernel arguments;
there are no device pointer tables, packing copies or added packing kernels.

Serving dispatch is bounded to H200 SM90, PyTorch 2.14.1/CUDA 13.0, five layers,
hidden size 8192, one local KV head and head/NeoX rotary dimension 128.
Prospective row dispatch accepts any nonzero prefix width and consistent
batch/row dimensions, subject to the unchanged capacity and layout guards.
Historical qualification covered width 8 and batches 1/4/16/32 only; it
does not qualify generalized rows or this candidate on a new runtime.
Unsupported calls remain on the worker's stock helper path.
The worker's existing non-unit-scale rejection is deliberately retained before
constructing this adapter. The kernel preserves stock scale dispatch regardless;
this is not permission to broaden the worker's scale or model eligibility.

PyTorch 2.14.1 Copy.cu::ConvertToFloat8E4M3fnOp uses NV_SATFINITE for BF16 on
CUDA >= 13.0 and SM >= 89, matching the stock fused Triton writer. Older runtime
conversion behavior is not admitted. FP8 conversion never bypasses BF16 rounds.

Valid prefix slots are unique in-range physical rows; positions index the
reserved RoPE cache. The caller owns producer completion, streams and lifetimes.
Rejected suffix slots are never read/written. Replay reads live positions, slots,
commit lengths and unresolved tensor scales. Host scales/mirrors are capture
constants like stock. Warm the projection workspace at maximum required capacity
before capture; cold captures stay on stock. Do not share this adapter between
concurrent streams or overlapping graphs. Rebuild/recapture on pool/helper/layout
replacement, and preserve the worker's acceptance and shared-output lifetimes.
"""

from typing import Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_bf16(value, scale, LOAD_SCALE: tl.constexpr,
                   TENSOR_DIVISION: tl.constexpr, APPLY_SCALE: tl.constexpr):
    # First barrier is the stock materializer's BF16 store, even for rotated K.
    value = value.to(tl.bfloat16).to(tl.float32)
    if APPLY_SCALE:
        if LOAD_SCALE:
            scale = tl.load(scale)
        if TENSOR_DIVISION:
            scale = scale.to(tl.bfloat16).to(tl.float32)
            value = tl.div_rn(value, scale)
        else:
            # Matches cache_move.py's host-scalar FP32 reciprocal, not / scale.
            value = value * tl.div_rn(1.0, scale)
    # Second barrier is BF16 div_ output, before E4M3FN conversion by the caller.
    return value.to(tl.bfloat16)


@triton.jit
def _norm_rope_prefix_fp8_layer(
    kv_ptr, norm_ptr, eps_ptr, rope_ptr, positions_ptr,
    dst_k_ptr, dst_v_ptr, loc_ptr, k_scale, v_scale,
    kv_stride_ctx, kv_stride_layer, norm_stride_layer, rope_stride_pos,
    k_stride_ctx, v_stride_ctx,
    LAYER: tl.constexpr, HEAD_DIM: tl.constexpr, KV_SIZE: tl.constexpr,
    ROTARY_DIM: tl.constexpr, HALF_ROTARY: tl.constexpr, BLOCK_HD: tl.constexpr,
    K_LOAD: tl.constexpr, V_LOAD: tl.constexpr,
    K_TENSOR: tl.constexpr, V_TENSOR: tl.constexpr,
    K_APPLY: tl.constexpr, V_APPLY: tl.constexpr,
):
    # The caller already rejected suffix rows before any position/slot load.
    ctx_id = tl.program_id(0)
    head_id = tl.program_id(1)
    # Preserve the stock materializer's arithmetic/reduction and default FMA
    # policy. In particular there is NO BF16 round between RMSNorm and RoPE.
    position = tl.load(positions_ptr + ctx_id)
    eps = tl.load(eps_ptr + LAYER).to(tl.float32)
    kv_base = kv_ptr + ctx_id * kv_stride_ctx + LAYER * kv_stride_layer
    k_base = kv_base + head_id * HEAD_DIM
    v_base = kv_base + KV_SIZE + head_id * HEAD_DIM
    offs = tl.arange(0, BLOCK_HD)
    mask_hd = offs < HEAD_DIM
    mask_half = offs < HALF_ROTARY
    k_raw = tl.load(k_base + offs, mask=mask_hd, other=0.0).to(tl.float32)
    v_raw = tl.load(v_base + offs, mask=mask_hd, other=0.0)
    inv_rms = tl.rsqrt(tl.sum(k_raw * k_raw) / HEAD_DIM + eps)
    norm_w = tl.load(norm_ptr + LAYER * norm_stride_layer + offs,
                     mask=mask_hd, other=1.0).to(tl.float32)
    k_normed = k_raw * inv_rms * norm_w
    cos_sin_base = rope_ptr + position * rope_stride_pos
    cos_v = tl.load(cos_sin_base + offs, mask=mask_half, other=1.0).to(tl.float32)
    sin_v = tl.load(cos_sin_base + HALF_ROTARY + offs,
                    mask=mask_half, other=0.0).to(tl.float32)
    k_first = tl.where(mask_half, k_normed, 0.0)
    k_second_raw = tl.load(k_base + HALF_ROTARY + offs,
                           mask=mask_half, other=0.0).to(tl.float32)
    norm_w_second = tl.load(norm_ptr + LAYER * norm_stride_layer + HALF_ROTARY + offs,
                            mask=mask_half, other=1.0).to(tl.float32)
    k_second = k_second_raw * inv_rms * norm_w_second
    k_rot_first = k_first * cos_v - k_second * sin_v
    k_rot_second = k_second * cos_v + k_first * sin_v

    loc = tl.load(loc_ptr + ctx_id)
    k_write = dst_k_ptr + loc * k_stride_ctx + head_id * HEAD_DIM
    v_write = dst_v_ptr + loc * v_stride_ctx + head_id * HEAD_DIM
    v_quant = _quantize_bf16(v_raw, v_scale, V_LOAD, V_TENSOR, V_APPLY)
    k_first_quant = _quantize_bf16(k_rot_first, k_scale, K_LOAD, K_TENSOR, K_APPLY)
    k_second_quant = _quantize_bf16(k_rot_second, k_scale, K_LOAD, K_TENSOR, K_APPLY)
    tl.store(v_write + offs, v_quant.to(dst_v_ptr.dtype.element_ty), mask=mask_hd)
    tl.store(k_write + offs, k_first_quant.to(dst_k_ptr.dtype.element_ty), mask=mask_half)
    tl.store(k_write + HALF_ROTARY + offs,
             k_second_quant.to(dst_k_ptr.dtype.element_ty), mask=mask_half)
    if ROTARY_DIM < HEAD_DIM:
        k_pass_quant = _quantize_bf16(k_normed, k_scale, K_LOAD, K_TENSOR, K_APPLY)
        mask_pass = (offs >= ROTARY_DIM) & (offs < HEAD_DIM)
        tl.store(k_write + offs, k_pass_quant.to(dst_k_ptr.dtype.element_ty), mask=mask_pass)


@triton.jit
def _norm_rope_prefix_fp8_all_layers(
    kv_ptr, norm_ptr, eps_ptr, rope_ptr, positions_ptr,
    k_caches, v_caches, loc_ptr, commit_ptr, k_scales, v_scales,
    kv_stride_ctx, kv_stride_layer, norm_stride_layer, rope_stride_pos,
    k_strides, v_strides, block_size,
    N_LAYERS: tl.constexpr, HEAD_DIM: tl.constexpr, KV_SIZE: tl.constexpr,
    ROTARY_DIM: tl.constexpr, HALF_ROTARY: tl.constexpr, BLOCK_HD: tl.constexpr,
    K_LOAD: tl.constexpr, V_LOAD: tl.constexpr,
    K_TENSOR: tl.constexpr, V_TENSOR: tl.constexpr,
    K_APPLY: tl.constexpr, V_APPLY: tl.constexpr,
):
    ctx_id = tl.program_id(0)
    bid = ctx_id // block_size
    row = ctx_id % block_size
    if row >= tl.load(commit_ptr + bid):
        return
    layer_id = tl.program_id(2)
    # Tuple indexing is compile-time, but this CTA executes only its own layer.
    # A per-layer branch also preserves heterogeneous pointer/scalar scale types.
    for layer in tl.static_range(N_LAYERS):
        if layer_id == layer:
            _norm_rope_prefix_fp8_layer(
                kv_ptr, norm_ptr, eps_ptr, rope_ptr, positions_ptr,
                k_caches[layer], v_caches[layer], loc_ptr,
                k_scales[layer], v_scales[layer],
                kv_stride_ctx, kv_stride_layer, norm_stride_layer, rope_stride_pos,
                k_strides[layer], v_strides[layer],
                layer, HEAD_DIM, KV_SIZE, ROTARY_DIM, HALF_ROTARY, BLOCK_HD,
                K_LOAD[layer], V_LOAD[layer], K_TENSOR[layer], V_TENSOR[layer],
                K_APPLY[layer], V_APPLY[layer],
            )


def _scale_reason(scale, device):
    if scale is None or isinstance(scale, (float, int)):
        return None
    if not isinstance(scale, torch.Tensor) or scale.ndim != 0:
        return "scales must be None, host numbers or zero-dimensional tensors"
    if scale.dtype not in (torch.bfloat16, torch.float32):
        return "tensor scales require BF16 or FP32 dtype"
    if scale.device.type != "cpu" and scale.device != device:
        return "tensor scales must be on CPU or the helper's CUDA device"
    return None


def _scale_argument(scale, resolved, fused):
    """(argument, load_pointer, tensor_division, apply_scale), matching pool dispatch."""
    cuda_tensor = isinstance(scale, torch.Tensor) and scale.is_cuda
    if fused:
        return resolved, False, cuda_tensor, True
    if scale is None:
        return 1.0, False, False, False
    if cuda_tensor:
        return scale, True, True, True
    if isinstance(scale, torch.Tensor):
        scale = scale.item()  # CPU only; same scalar extraction as the stock resolver.
    return float(scale), False, False, True


class DraftKVDirect:
    """Bound adapter; unsupported setup raises without changing the stock helper.

    The worker constructs this only after its existing fused-helper scale gate.
    Runtime and device queries are setup-only. Per-call eligibility is metadata
    only, plus a capture-state query; physical ID validity remains caller-owned.
    """

    def __init__(self, helper, pool, attn_layers: Sequence):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, _resolve_fused_scale

        if type(pool) is not MHATokenToKVPool:
            raise ValueError("direct draft KV requires the exact ordinary MHATokenToKVPool")
        self.helper = helper
        self.pool = pool
        self.attn_layers = tuple(attn_layers)
        self._resolve_scale = _resolve_fused_scale
        self._projection = None
        self._capacity = 0
        reason = self._static_eligibility_reason()
        if reason is not None:
            raise ValueError(reason)
        if str(torch.__version__).split("+", 1)[0] != "2.14.1" or torch.version.cuda != "13.0":
            raise ValueError("direct draft KV is qualified only for PyTorch 2.14.1/CUDA 13.0")
        props = torch.cuda.get_device_properties(helper.flat_kv_weight_t.device)
        if (props.major, props.minor) != (9, 0) or "H200" not in props.name:
            raise ValueError("direct draft KV is qualified only for H200 SM90")

    def _static_eligibility_reason(self):
        h, p = self.helper, self.pool
        weight = h.flat_kv_weight_t
        if torch.version.hip is not None or weight.device.type != "cuda" or weight.dtype != torch.bfloat16:
            return "direct draft KV requires NVIDIA CUDA BF16 projection weights"
        if not weight.is_contiguous() or weight.ndim != 2:
            return "projection weights must be a contiguous matrix"
        helper_device = torch.device(h.device)
        if (helper_device.type != weight.device.type
                or (helper_device.index is not None and helper_device.index != weight.device.index)):
            return "helper device must match projection weights"
        if (h.n_layers, weight.shape[0], h.num_kv_heads, h.head_dim, h.rotary_dim) != (5, 8192, 1, 128, 128):
            return "direct draft KV requires five 8192-wide layers, one KV head and full 128-dim RoPE"
        if len(self.attn_layers) != h.n_layers or not h.is_neox_style:
            return "requires matching attention layers and NeoX RoPE"
        if h.kv_size != h.num_kv_heads * h.head_dim or h.layer_out_dim != 2 * h.kv_size:
            return "helper projection dimensions are inconsistent"
        if weight.shape[1] != h.n_layers * h.layer_out_dim:
            return "projection weights do not match the stacked helper dimensions"
        if p.dtype != torch.float8_e4m3fn or p.kv_cache_layout != "nhd" or p.use_hnd:
            return "requires an ordinary NHD E4M3FN cache"
        if (p.head_num, p.head_dim, p.v_head_dim) != (h.num_kv_heads, h.head_dim, h.head_dim):
            return "pool K/V heads and dimensions must match the helper"
        if p.row_dim != h.kv_size or p.v_row_dim != h.kv_size:
            return "pool row widths must match projected K/V"
        if getattr(p, "k_scale_buffer", None) is not None or getattr(p, "v_scale_buffer", None) is not None:
            return "per-block cache scale buffers are not supported"
        for tensor, shape in ((h.k_norm_weights, (h.n_layers, h.head_dim)),
                              (h.eps_values, (h.n_layers,))):
            if tensor.device != weight.device or tensor.shape != shape or not tensor.is_contiguous():
                return "norm weights/epsilon must be contiguous helper-device tensors of the stock shape"
        if h.k_norm_weights.dtype != torch.bfloat16 or h.eps_values.dtype != torch.float32:
            return "requires stock BF16 norm weights and FP32 epsilon"
        rope = h.rotary_emb.cos_sin_cache
        if (rope.ndim != 2 or rope.shape[1] != h.rotary_dim or rope.stride(1) != 1
                or rope.device != weight.device or rope.dtype not in (torch.bfloat16, torch.float32)):
            return "requires a helper-device BF16/FP32 contiguous-row RoPE cache"
        ids = [a.layer_id - p.start_layer for a in self.attn_layers]
        if len(set(ids)) != len(ids):
            return "attention layer IDs must address distinct pool layers"
        for attn, index in zip(self.attn_layers, ids):
            if not (0 <= index < len(p.k_buffer) and index < len(p.v_buffer)):
                return "attention layer ID is outside the pool"
            for buf in (p.k_buffer[index], p.v_buffer[index]):
                if (buf.device != weight.device or buf.ndim != 3
                        or buf.shape[1:] != (h.num_kv_heads, h.head_dim)
                        or not buf.is_contiguous() or buf.dtype not in (torch.uint8, p.dtype)):
                    return "pool buffers must be contiguous NHD byte/FP8 rows on the helper device"
            if p.k_buffer[index].shape != p.v_buffer[index].shape:
                return "pool K/V slot counts must agree"
            for scale in (attn.k_scale, attn.v_scale):
                reason = _scale_reason(scale, weight.device)
                if reason is not None:
                    return reason
        return None

    def eligibility_reason(self, ctx_hidden, positions, loc_2d, commit_lens):
        """Return None or a dispatch exclusion reason without reading GPU values."""
        reason = self._static_eligibility_reason()
        if reason is not None:
            return reason
        h = self.helper
        device = h.flat_kv_weight_t.device
        if (ctx_hidden.ndim != 2 or ctx_hidden.shape[1] != h.flat_kv_weight_t.shape[0]
                or ctx_hidden.device != device or ctx_hidden.dtype != torch.bfloat16
                or not ctx_hidden.is_contiguous()):
            return "ctx_hidden must be a contiguous helper-device BF16 projection input"
        if (positions.ndim != 1 or positions.numel() != ctx_hidden.shape[0]
                or positions.device != device or positions.dtype != torch.int64
                or not positions.is_contiguous()):
            return "positions must be contiguous helper-device int64, one per input row"
        if (loc_2d.ndim != 2 or loc_2d.numel() != ctx_hidden.shape[0]
                or loc_2d.device != device or loc_2d.dtype != torch.int64
                or not loc_2d.is_contiguous()):
            return "loc_2d must be contiguous helper-device int64 with one slot per input row"
        if loc_2d.shape[1] == 0:
            return "direct draft KV requires a nonzero prefix width"
        if (commit_lens.ndim != 1 or commit_lens.shape[0] != loc_2d.shape[0]
                or commit_lens.device != device or commit_lens.dtype != torch.int32
                or not commit_lens.is_contiguous()):
            return "commit_lens must be contiguous helper-device int32, one per batch row"
        if torch.cuda.is_current_stream_capturing() and (
            h.max_position_hint is None or ctx_hidden.shape[0] > self._capacity
        ):
            return "capture requires a reserved RoPE hint and warmed projection capacity"
        return None

    def materialize(self, ctx_hidden, positions, loc_2d, commit_lens):
        """Unchanged projection, then one all-layer prefix-valid transform/write.

        Warm outside capture at the largest required row count. Projection-only
        workspace grows geometrically like the qualified arm, without K/V scratch.
        All extra launch packaging below is host-only; unresolved CUDA scalar
        scales are passed as original pointers and loaded on each graph replay.
        """
        reason = self.eligibility_reason(ctx_hidden, positions, loc_2d, commit_lens)
        if reason is not None:
            raise ValueError(reason)
        total_ctx = ctx_hidden.shape[0]
        if total_ctx == 0:
            return
        h, p = self.helper, self.pool
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and (h.max_position_hint is None or total_ctx > self._capacity):
            raise ValueError("capture requires a reserved RoPE hint and warmed projection capacity")
        max_position = h.max_position_hint if h.max_position_hint is not None else int(positions.max().item())
        cos_sin_cache = h._ensure_rope_cache(max_position)
        if total_ctx > self._capacity:
            self._capacity = max(total_ctx, 2 * self._capacity)
            self._projection = torch.empty(
                (self._capacity, h.n_layers * h.layer_out_dim),
                dtype=ctx_hidden.dtype, device=ctx_hidden.device,
            )
        proj_2d = self._projection[:total_ctx]
        # Identical GEMM and BF16 output boundary, not a replacement projection.
        if h._mm_out_supported:
            torch.mm(ctx_hidden, h.flat_kv_weight_t, out=proj_2d)
        else:
            proj_2d = torch.mm(ctx_hidden, h.flat_kv_weight_t)
        proj = proj_2d.view(total_ctx, h.n_layers, h.layer_out_dim)
        k_caches, v_caches, k_args, v_args = [], [], [], []
        for attn in self.attn_layers:
            index = attn.layer_id - p.start_layer
            k_caches.append(p.k_buffer[index].view(p.dtype))
            v_caches.append(p.v_buffer[index].view(p.dtype))
            k_resolved = self._resolve_scale(attn.k_scale, attn.k_scale, getattr(attn, "k_scale_float", None))
            v_resolved = self._resolve_scale(attn.v_scale, attn.v_scale, getattr(attn, "v_scale_float", None))
            fused = k_resolved is not None and v_resolved is not None
            k_args.append(_scale_argument(attn.k_scale, k_resolved, fused))
            v_args.append(_scale_argument(attn.v_scale, v_resolved, fused))
        k_scales, k_load, k_tensor, k_apply = tuple(zip(*k_args))
        v_scales, v_load, v_tensor, v_apply = tuple(zip(*v_args))
        _norm_rope_prefix_fp8_all_layers[(total_ctx, h.num_kv_heads, h.n_layers)](
            proj, h.k_norm_weights, h.eps_values, cos_sin_cache, positions,
            tuple(k_caches), tuple(v_caches), loc_2d, commit_lens, k_scales, v_scales,
            proj.stride(0), proj.stride(1), h.k_norm_weights.stride(0), cos_sin_cache.stride(0),
            tuple(buf.stride(0) for buf in k_caches), tuple(buf.stride(0) for buf in v_caches),
            loc_2d.shape[1], N_LAYERS=h.n_layers, HEAD_DIM=h.head_dim, KV_SIZE=h.kv_size,
            ROTARY_DIM=h.rotary_dim, HALF_ROTARY=h.rotary_dim // 2,
            BLOCK_HD=triton.next_power_of_2(h.head_dim),
            K_LOAD=k_load, V_LOAD=v_load, K_TENSOR=k_tensor, V_TENSOR=v_tensor,
            K_APPLY=k_apply, V_APPLY=v_apply, num_warps=4,
        )
