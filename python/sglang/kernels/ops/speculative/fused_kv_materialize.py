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
"""Fused Triton kernel for DFlash KV materialization.

Combines: KV projection + RMSNorm + RoPE, then pool-managed KV writes.
"""

from typing import Callable, List, Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_norm_rope_kernel_stacked(
    kv_ptr,  # [total_ctx, n_layers, kv_size * 2]
    k_norm_weight_ptr,  # [n_layers, head_dim]
    eps_ptr,  # [n_layers]
    cos_sin_cache_ptr,  # [max_pos, rotary_dim]
    positions_ptr,  # [total_ctx]
    k_out_ptr,  # [n_layers, total_ctx, num_kv_heads, head_dim]
    v_out_ptr,  # [n_layers, total_ctx, num_kv_heads, head_dim]
    kv_stride_ctx,
    kv_stride_layer,
    k_norm_weight_stride_layer,
    cos_sin_stride_pos,
    k_out_stride_layer,
    k_out_stride_ctx,
    k_out_stride_head,
    v_out_stride_layer,
    v_out_stride_ctx,
    v_out_stride_head,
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
    k_write = (
        k_out_ptr
        + layer_id * k_out_stride_layer
        + ctx_id * k_out_stride_ctx
        + head_id * k_out_stride_head
    )
    v_write = (
        v_out_ptr
        + layer_id * v_out_stride_layer
        + ctx_id * v_out_stride_ctx
        + head_id * v_out_stride_head
    )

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

    tl.store(v_write + offs, v_raw, mask=mask_hd)
    tl.store(k_write + offs, k_rot_first.to(v_raw.dtype), mask=mask_half)
    tl.store(
        k_write + half_rotary_dim + offs, k_rot_second.to(v_raw.dtype), mask=mask_half
    )
    mask_pass = (offs >= rotary_dim) & (offs < head_dim)
    tl.store(k_write + offs, k_normed.to(v_raw.dtype), mask=mask_pass)


@triton.jit
def _fused_norm_rope_scatter_pool_kernel(
    kv_ptr,  # [total_ctx, n_layers, kv_size * 2]
    pool_meta_ptr,  # [n_layers, 4] int64: [k_ptr, v_ptr, k_stride0, v_stride0]
    k_norm_weight_ptr,  # [n_layers, head_dim]
    eps_ptr,  # [n_layers]
    cos_sin_cache_ptr,  # [max_pos, rotary_dim]
    positions_ptr,  # [total_ctx]
    locs_ptr,  # [total_ctx] int64
    commit_lens_ptr,  # [bs] int32 when HAS_COMMIT_LENS else unused
    kv_stride_ctx,
    kv_stride_layer,
    k_norm_weight_stride_layer,
    cos_sin_stride_pos,
    total_ctx,
    locs_row_width,
    n_layers: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    kv_size: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary_dim: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    HAS_COMMIT_LENS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    """Fused RMSNorm(K) + RoPE(K) + direct multi-layer KV pool scatter."""
    ctx_id = tl.program_id(0).to(tl.int64)
    head_id = tl.program_id(1).to(tl.int64)
    layer_id = tl.program_id(2).to(tl.int64)
    if ctx_id >= total_ctx or layer_id >= n_layers:
        return

    if HAS_COMMIT_LENS:
        row_b = ctx_id // locs_row_width
        col = ctx_id - row_b * locs_row_width
        if col >= tl.load(commit_lens_ptr + row_b).to(tl.int64):
            return

    loc = tl.load(locs_ptr + ctx_id).to(tl.int64)
    if loc < 0:
        return

    position = tl.load(positions_ptr + ctx_id).to(tl.int64)
    eps = tl.load(eps_ptr + layer_id).to(tl.float32)
    kv_base = kv_ptr + ctx_id * kv_stride_ctx + layer_id * kv_stride_layer
    k_base = kv_base + head_id * head_dim
    v_base = kv_base + kv_size + head_id * head_dim

    k_buf = tl.load(pool_meta_ptr + layer_id * 4 + 0).to(tl.pointer_type(OUT_DTYPE))
    v_buf = tl.load(pool_meta_ptr + layer_id * 4 + 1).to(tl.pointer_type(OUT_DTYPE))
    ks0 = tl.load(pool_meta_ptr + layer_id * 4 + 2)
    vs0 = tl.load(pool_meta_ptr + layer_id * 4 + 3)
    k_write = k_buf + loc * ks0 + head_id * head_dim
    v_write = v_buf + loc * vs0 + head_id * head_dim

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

    if IS_FP8:
        v_store = tl.clamp(v_raw.to(tl.float32), -FP8_MAX, FP8_MAX).to(OUT_DTYPE)
        k1_store = tl.clamp(k_rot_first, -FP8_MAX, FP8_MAX).to(OUT_DTYPE)
        k2_store = tl.clamp(k_rot_second, -FP8_MAX, FP8_MAX).to(OUT_DTYPE)
        kp_store = tl.clamp(k_normed, -FP8_MAX, FP8_MAX).to(OUT_DTYPE)
    else:
        v_store = v_raw.to(OUT_DTYPE)
        k1_store = k_rot_first.to(OUT_DTYPE)
        k2_store = k_rot_second.to(OUT_DTYPE)
        kp_store = k_normed.to(OUT_DTYPE)

    tl.store(v_write + offs, v_store, mask=mask_hd)
    tl.store(k_write + offs, k1_store, mask=mask_half)
    tl.store(k_write + half_rotary_dim + offs, k2_store, mask=mask_half)
    if rotary_dim < head_dim:
        mask_pass = (offs >= rotary_dim) & (offs < head_dim)
        tl.store(k_write + offs, kp_store, mask=mask_pass)


def _fused_norm_rope_stacked(
    kv: torch.Tensor,  # [total_ctx, n_layers, kv_size*2]
    k_norm_weight: torch.Tensor,  # [n_layers, head_dim]
    eps: torch.Tensor,  # [n_layers]
    cos_sin_cache: torch.Tensor,  # [max_pos, rotary_dim]
    positions: torch.Tensor,  # [total_ctx]
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + RoPE materialization for all layers."""
    if kv.ndim != 3:
        raise ValueError(
            "Invalid stacked fused KV projection shape: "
            f"got {tuple(kv.shape)}, expected 3D [total_ctx, n_layers, kv_size*2]."
        )

    total_ctx, n_layers, kv_dim = kv.shape
    if total_ctx == 0:
        empty = torch.empty(
            (n_layers, 0, num_kv_heads, head_dim), dtype=kv.dtype, device=kv.device
        )
        return empty, empty

    kv_size = num_kv_heads * head_dim
    if kv_dim != kv_size * 2:
        raise ValueError(
            "Invalid fused KV projection shape: "
            f"got {tuple(kv.shape)}, expected trailing dim {kv_size * 2}."
        )
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise ValueError(
            "Invalid fused KV rotary/head dim pair: "
            f"rotary_dim={rotary_dim}, head_dim={head_dim}."
        )
    if k_norm_weight.shape != (n_layers, head_dim):
        raise ValueError(
            "Invalid stacked k_norm_weight shape for fused KV materialization: "
            f"got {tuple(k_norm_weight.shape)}, expected {(n_layers, head_dim)}."
        )
    if eps.shape != (n_layers,):
        raise ValueError(
            "Invalid stacked eps shape for fused KV materialization: "
            f"got {tuple(eps.shape)}, expected {(n_layers,)}."
        )

    half_rotary_dim = rotary_dim // 2
    BLOCK_HD = triton.next_power_of_2(head_dim)

    if positions.device != kv.device:
        positions = positions.to(device=kv.device, dtype=torch.int64)
    elif positions.dtype != torch.int64:
        positions = positions.to(torch.int64)

    expected_shape = (n_layers, total_ctx, num_kv_heads, head_dim)
    if k_out is None:
        k_out = torch.empty(expected_shape, dtype=kv.dtype, device=kv.device)
    else:
        if k_out.shape != expected_shape:
            raise ValueError(
                "Invalid k_out shape for fused KV materialization: "
                f"got {tuple(k_out.shape)}, expected {expected_shape}."
            )
        if k_out.device != kv.device or k_out.dtype != kv.dtype:
            raise ValueError(
                "Invalid k_out device/dtype for fused KV materialization: "
                f"got device={k_out.device}, dtype={k_out.dtype}, "
                f"expected device={kv.device}, dtype={kv.dtype}."
            )
    if v_out is None:
        v_out = torch.empty_like(k_out)
    else:
        if v_out.shape != expected_shape:
            raise ValueError(
                "Invalid v_out shape for fused KV materialization: "
                f"got {tuple(v_out.shape)}, expected {expected_shape}."
            )
        if v_out.device != kv.device or v_out.dtype != kv.dtype:
            raise ValueError(
                "Invalid v_out device/dtype for fused KV materialization: "
                f"got device={v_out.device}, dtype={v_out.dtype}, "
                f"expected device={kv.device}, dtype={kv.dtype}."
            )

    _fused_norm_rope_kernel_stacked[(total_ctx, num_kv_heads, n_layers)](
        kv,
        k_norm_weight,
        eps,
        cos_sin_cache,
        positions,
        k_out,
        v_out,
        kv.stride(0),
        kv.stride(1),
        k_norm_weight.stride(0),
        cos_sin_cache.stride(0),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        v_out.stride(0),
        v_out.stride(1),
        v_out.stride(2),
        total_ctx,
        n_layers,
        num_kv_heads,
        head_dim,
        kv_size,
        rotary_dim,
        half_rotary_dim,
        BLOCK_HD,
    )
    return k_out, v_out


class FusedKVMaterializeHelper:
    """Fused KV materialization helper using batched projection.

    Uses a single large GEMM across all layers, then a Triton kernel for fused
    RMSNorm + RoPE materialization across all layers.
    """

    def __init__(
        self,
        layers: List,
        rotary_emb,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        max_position_hint: Optional[int] = None,
    ):
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rotary_emb = rotary_emb
        self.n_layers = len(layers)
        self.device = device
        self.kv_size = self.num_kv_heads * self.head_dim
        self.layer_out_dim = 2 * self.kv_size

        self.rotary_dim = int(getattr(rotary_emb, "rotary_dim", head_dim))
        self.is_neox_style = bool(getattr(rotary_emb, "is_neox_style", True))

        if not self.is_neox_style:
            raise NotImplementedError("Only neox-style RoPE is supported.")
        if self.rotary_dim <= 0 or self.rotary_dim > self.head_dim:
            raise ValueError(
                "Invalid fused KV rotary/head dim pair: "
                f"rotary_dim={self.rotary_dim}, head_dim={self.head_dim}."
            )

        self.max_position_hint = (
            max(int(max_position_hint) - 1, 0)
            if max_position_hint is not None
            else None
        )
        self._reserved_rope_cache_len = int(
            getattr(self.rotary_emb, "cos_sin_cache", torch.empty((0,))).shape[0]
        )
        self._mm_out_supported = True
        self._workspace_capacity = 0
        self._workspace_dtype: Optional[torch.dtype] = None
        self._proj_workspace: Optional[torch.Tensor] = None
        self._k_workspace: Optional[torch.Tensor] = None
        self._v_workspace: Optional[torch.Tensor] = None
        self._pool_meta: Optional[torch.Tensor] = None
        self._pool_meta_key: Optional[tuple] = None

        kv_weights = []
        k_norm_weights = []
        eps_values = []

        for layer_id, layer in enumerate(layers):
            attn = layer.self_attn
            if int(attn.num_kv_heads) != self.num_kv_heads:
                raise ValueError(
                    "num_kv_heads mismatch across layers for fused KV path: "
                    f"expected {self.num_kv_heads}, got {int(attn.num_kv_heads)} at layer {layer_id}."
                )
            if int(attn.head_dim) != self.head_dim:
                raise ValueError(
                    "head_dim mismatch across layers for fused KV path: "
                    f"expected {self.head_dim}, got {int(attn.head_dim)} at layer {layer_id}."
                )
            layer_rotary_dim = int(
                getattr(attn.rotary_emb, "rotary_dim", self.head_dim)
            )
            layer_is_neox = bool(getattr(attn.rotary_emb, "is_neox_style", True))
            if (
                layer_rotary_dim != self.rotary_dim
                or layer_is_neox != self.is_neox_style
            ):
                raise ValueError(
                    "RoPE config mismatch across layers for fused KV path: "
                    f"expected (rotary_dim={self.rotary_dim}, neox={self.is_neox_style}), "
                    f"got (rotary_dim={layer_rotary_dim}, neox={layer_is_neox}) at layer {layer_id}."
                )

            qkv_w = attn.qkv_proj.weight
            kv_weight = qkv_w[attn.q_size : attn.q_size + 2 * attn.kv_size]
            kv_weights.append(kv_weight)
            k_norm_weights.append(attn.k_norm.weight)
            eps_values.append(float(attn.k_norm.variance_epsilon))

        flat_kv_weight = torch.stack(kv_weights).reshape(
            self.n_layers * self.layer_out_dim, -1
        )
        self.flat_kv_weight_t = flat_kv_weight.transpose(0, 1).contiguous()
        self.k_norm_weights = torch.stack(k_norm_weights).contiguous()
        self.eps_values = torch.tensor(
            eps_values, dtype=torch.float32, device=self.device
        )

        if self.max_position_hint is not None:
            self._ensure_rope_cache(self.max_position_hint)

    def _ensure_rope_cache(self, max_position: int) -> torch.Tensor:
        if max_position + 1 > self._reserved_rope_cache_len:
            ensure_cos_sin_cache_length = getattr(
                self.rotary_emb, "_ensure_cos_sin_cache_length", None
            )
            if callable(ensure_cos_sin_cache_length):
                ensure_cos_sin_cache_length(max_position)
                self._reserved_rope_cache_len = int(
                    self.rotary_emb.cos_sin_cache.shape[0]
                )

        cos_sin_cache = self.rotary_emb.cos_sin_cache
        if max_position >= int(cos_sin_cache.shape[0]):
            raise RuntimeError(
                "RoPE cos/sin cache is too short for fused KV materialization: "
                f"max_position={max_position}, cache_len={int(cos_sin_cache.shape[0])}."
            )
        if cos_sin_cache.device != self.device:
            cos_sin_cache = cos_sin_cache.to(self.device)
        return cos_sin_cache

    def _ensure_proj_workspace(self, total_ctx: int, dtype: torch.dtype) -> None:
        if (
            self._workspace_capacity >= total_ctx
            and self._workspace_dtype == dtype
            and self._proj_workspace is not None
        ):
            return

        new_capacity = max(1, total_ctx)
        if self._workspace_capacity > 0:
            new_capacity = max(new_capacity, self._workspace_capacity * 2)

        self._proj_workspace = torch.empty(
            (new_capacity, self.n_layers * self.layer_out_dim),
            dtype=dtype,
            device=self.device,
        )
        self._k_workspace = None
        self._v_workspace = None
        self._workspace_capacity = new_capacity
        self._workspace_dtype = dtype

    def _ensure_workspace(self, total_ctx: int, dtype: torch.dtype) -> None:
        self._ensure_proj_workspace(total_ctx, dtype)
        if (
            self._k_workspace is not None
            and self._v_workspace is not None
            and self._k_workspace.shape[1] >= self._workspace_capacity
            and self._k_workspace.dtype == dtype
        ):
            return
        self._k_workspace = torch.empty(
            (self.n_layers, self._workspace_capacity, self.num_kv_heads, self.head_dim),
            dtype=dtype,
            device=self.device,
        )
        self._v_workspace = torch.empty_like(self._k_workspace)

    def _resolve_pool_meta(
        self, k_buffers: List[torch.Tensor], v_buffers: List[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if len(k_buffers) != self.n_layers or len(v_buffers) != self.n_layers:
            return None
        key_items = []
        for kb, vb in zip(k_buffers, v_buffers):
            if (
                kb.ndim != 3
                or vb.ndim != 3
                or kb.device != self.device
                or vb.device != self.device
                or kb.shape[1:] != (self.num_kv_heads, self.head_dim)
                or vb.shape[1:] != (self.num_kv_heads, self.head_dim)
                or kb.stride(2) != 1
                or vb.stride(2) != 1
                or kb.stride(1) != self.head_dim
                or vb.stride(1) != self.head_dim
            ):
                return None
            kp = ((kb.data_ptr() + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)
            vp = ((vb.data_ptr() + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)
            key_items.append((kp, vp, kb.stride(0), vb.stride(0)))
        key = tuple(key_items)
        if self._pool_meta is not None and self._pool_meta_key == key:
            return self._pool_meta
        self._pool_meta = torch.tensor(key_items, dtype=torch.int64, device=self.device)
        self._pool_meta_key = key
        return self._pool_meta

    def materialize_into_pool(
        self,
        ctx_hidden: torch.Tensor,
        positions: torch.Tensor,
        locs: torch.Tensor,
        k_buffers: List[torch.Tensor],
        v_buffers: List[torch.Tensor],
        pool_dtype: torch.dtype,
        commit_lens: Optional[torch.Tensor] = None,
        locs_row_width: Optional[int] = None,
    ) -> bool:
        """Materialize and scatter KV directly into NHD pool buffers in one kernel."""
        fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
        if pool_dtype == torch.bfloat16:
            out_tl_dtype = tl.bfloat16
            is_fp8 = False
            fp8_max = 0.0
        elif pool_dtype == torch.float16:
            out_tl_dtype = tl.float16
            is_fp8 = False
            fp8_max = 0.0
        elif fp8_e4m3 is not None and pool_dtype == fp8_e4m3:
            out_tl_dtype = tl.float8e4nv
            is_fp8 = True
            fp8_max = float(torch.finfo(fp8_e4m3).max)
        else:
            return False

        pool_meta = self._resolve_pool_meta(k_buffers, v_buffers)
        if pool_meta is None:
            return False

        total_ctx = int(ctx_hidden.shape[0])
        if total_ctx == 0:
            return True

        if positions.ndim != 1:
            positions = positions.reshape(-1)
        if locs.ndim != 1:
            locs = locs.reshape(-1)
        if positions.numel() != total_ctx or locs.numel() != total_ctx:
            return False

        has_commit = commit_lens is not None
        if has_commit:
            if (
                locs_row_width is None
                or locs_row_width <= 0
                or commit_lens.ndim != 1
                or int(commit_lens.numel()) * int(locs_row_width) != total_ctx
            ):
                return False
            if commit_lens.device != self.device:
                commit_lens = commit_lens.to(
                    device=self.device, dtype=torch.int32, non_blocking=True
                )
            elif commit_lens.dtype != torch.int32:
                commit_lens = commit_lens.to(torch.int32)
            commit_arg = (
                commit_lens if commit_lens.is_contiguous() else commit_lens.contiguous()
            )
            row_width_arg = int(locs_row_width)
        else:
            commit_arg = locs
            row_width_arg = 1

        if ctx_hidden.device != self.device:
            ctx_hidden = ctx_hidden.to(self.device, non_blocking=True)
        if ctx_hidden.dtype != self.flat_kv_weight_t.dtype:
            ctx_hidden = ctx_hidden.to(self.flat_kv_weight_t.dtype)
        if positions.device != self.device:
            positions = positions.to(
                device=self.device, dtype=torch.int64, non_blocking=True
            )
        elif positions.dtype != torch.int64:
            positions = positions.to(torch.int64)
        positions_c = positions if positions.is_contiguous() else positions.contiguous()

        if locs.device != self.device:
            locs = locs.to(device=self.device, dtype=torch.int64, non_blocking=True)
        elif locs.dtype != torch.int64:
            locs = locs.to(torch.int64)
        locs_c = locs if locs.is_contiguous() else locs.contiguous()

        max_position = (
            self.max_position_hint
            if self.max_position_hint is not None
            else int(positions_c.max().item())
        )
        cos_sin_cache = self._ensure_rope_cache(max_position)

        self._ensure_proj_workspace(total_ctx, ctx_hidden.dtype)
        assert self._proj_workspace is not None
        proj_out_2d = self._proj_workspace[:total_ctx]
        if self._mm_out_supported:
            try:
                torch.mm(ctx_hidden, self.flat_kv_weight_t, out=proj_out_2d)
            except Exception:
                self._mm_out_supported = False
                proj_out_2d = torch.mm(ctx_hidden, self.flat_kv_weight_t)
        else:
            proj_out_2d = torch.mm(ctx_hidden, self.flat_kv_weight_t)

        proj_out = proj_out_2d.view(total_ctx, self.n_layers, self.layer_out_dim)
        half_rotary_dim = self.rotary_dim // 2
        block_hd = triton.next_power_of_2(self.head_dim)

        _fused_norm_rope_scatter_pool_kernel[(total_ctx, self.num_kv_heads, self.n_layers)](
            proj_out,
            pool_meta,
            self.k_norm_weights,
            self.eps_values,
            cos_sin_cache,
            positions_c,
            locs_c,
            commit_arg,
            proj_out.stride(0),
            proj_out.stride(1),
            self.k_norm_weights.stride(0),
            cos_sin_cache.stride(0),
            total_ctx,
            row_width_arg,
            n_layers=self.n_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            kv_size=self.kv_size,
            rotary_dim=self.rotary_dim,
            half_rotary_dim=half_rotary_dim,
            BLOCK_HD=block_hd,
            HAS_COMMIT_LENS=has_commit,
            OUT_DTYPE=out_tl_dtype,
            IS_FP8=is_fp8,
            FP8_MAX=fp8_max,
        )
        return True

    def materialize(
        self,
        ctx_hidden: torch.Tensor,
        positions: torch.Tensor,
        write_layer_kv: Callable[[int, torch.Tensor, torch.Tensor], None],
    ) -> None:
        """Materialize KV cache for all layers using batched projection."""
        total_ctx = ctx_hidden.shape[0]
        if total_ctx == 0:
            return

        if positions.ndim != 1:
            positions = positions.reshape(-1)
        if positions.numel() != total_ctx:
            raise ValueError(
                "positions must match ctx_hidden token count for fused KV materialization: "
                f"positions={positions.numel()}, total_ctx={total_ctx}."
            )

        if ctx_hidden.device != self.device:
            ctx_hidden = ctx_hidden.to(self.device, non_blocking=True)
        if ctx_hidden.dtype != self.flat_kv_weight_t.dtype:
            ctx_hidden = ctx_hidden.to(self.flat_kv_weight_t.dtype)
        if positions.device != self.device:
            positions = positions.to(
                device=self.device, dtype=torch.int64, non_blocking=True
            )
        elif positions.dtype != torch.int64:
            positions = positions.to(torch.int64)

        max_position = (
            self.max_position_hint
            if self.max_position_hint is not None
            else int(positions.max().item())
        )
        cos_sin_cache = self._ensure_rope_cache(max_position)

        self._ensure_workspace(total_ctx, ctx_hidden.dtype)
        assert self._proj_workspace is not None
        assert self._k_workspace is not None
        assert self._v_workspace is not None

        proj_out_2d = self._proj_workspace[:total_ctx]
        if self._mm_out_supported:
            try:
                torch.mm(ctx_hidden, self.flat_kv_weight_t, out=proj_out_2d)
            except Exception:
                self._mm_out_supported = False
                proj_out_2d = torch.mm(ctx_hidden, self.flat_kv_weight_t)
        else:
            proj_out_2d = torch.mm(ctx_hidden, self.flat_kv_weight_t)

        proj_out = proj_out_2d.view(total_ctx, self.n_layers, self.layer_out_dim)
        tmp_k = self._k_workspace[:, :total_ctx]
        tmp_v = self._v_workspace[:, :total_ctx]
        cache_k, cache_v = _fused_norm_rope_stacked(
            proj_out,
            self.k_norm_weights,
            self.eps_values,
            cos_sin_cache,
            positions,
            self.num_kv_heads,
            self.head_dim,
            self.rotary_dim,
            k_out=tmp_k,
            v_out=tmp_v,
        )
        for layer_idx in range(self.n_layers):
            write_layer_kv(layer_idx, cache_k[layer_idx], cache_v[layer_idx])
