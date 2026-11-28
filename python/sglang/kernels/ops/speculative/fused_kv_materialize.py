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
    DIRECT_POOL: tl.constexpr = False,
    BLOCK_SIZE: tl.constexpr = 8,
    HAS_COMMIT: tl.constexpr = False,
    loc_ptr=None,
    commit_ptr=None,
    k1_ptr=None, k2_ptr=None, k3_ptr=None, k4_ptr=None,
    v1_ptr=None, v2_ptr=None, v3_ptr=None, v4_ptr=None,
):
    """Fused RMSNorm(K) + RoPE(K) materialization. Grid: (total_ctx, num_kv_heads, n_layers)."""
    ctx_id = tl.program_id(0).to(tl.int64)
    head_id = tl.program_id(1)
    layer_id = tl.program_id(2)
    if ctx_id >= total_ctx or layer_id >= n_layers:
        return
    if DIRECT_POOL:
        if HAS_COMMIT and (ctx_id % BLOCK_SIZE) >= tl.load(commit_ptr + (ctx_id // BLOCK_SIZE)):
            return
        slot = tl.load(loc_ptr + ctx_id).to(tl.int64)
        if slot < 0:
            return
        k_off = slot * k_out_stride_ctx + head_id * k_out_stride_head
        v_off = slot * v_out_stride_ctx + head_id * v_out_stride_head
        k_write = tl.where(
            layer_id == 0, k_out_ptr, tl.where(
                layer_id == 1, k1_ptr, tl.where(
                    layer_id == 2, k2_ptr, tl.where(layer_id == 3, k3_ptr, k4_ptr)
                )
            )
        ) + k_off
        v_write = tl.where(
            layer_id == 0, v_out_ptr, tl.where(
                layer_id == 1, v1_ptr, tl.where(
                    layer_id == 2, v2_ptr, tl.where(layer_id == 3, v3_ptr, v4_ptr)
                )
            )
        ) + v_off
    else:
        k_write = (
            k_out_ptr + layer_id * k_out_stride_layer
            + ctx_id * k_out_stride_ctx + head_id * k_out_stride_head
        )
        v_write = (
            v_out_ptr + layer_id * v_out_stride_layer
            + ctx_id * v_out_stride_ctx + head_id * v_out_stride_head
        )
    position = tl.load(positions_ptr + ctx_id).to(tl.int64)
    eps = tl.load(eps_ptr + layer_id).to(tl.float32)
    kv_base = kv_ptr + ctx_id * kv_stride_ctx + layer_id * kv_stride_layer
    k_base = kv_base + head_id * head_dim
    v_base = kv_base + kv_size + head_id * head_dim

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

    def _ensure_workspace(self, total_ctx: int, dtype: torch.dtype) -> None:
        if (
            self._workspace_capacity >= total_ctx
            and self._workspace_dtype == dtype
            and self._proj_workspace is not None
            and self._k_workspace is not None
            and self._v_workspace is not None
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
        self._k_workspace = torch.empty(
            (self.n_layers, new_capacity, self.num_kv_heads, self.head_dim),
            dtype=dtype,
            device=self.device,
        )
        self._v_workspace = torch.empty_like(self._k_workspace)
        self._workspace_capacity = new_capacity
        self._workspace_dtype = dtype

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

ROW_PARALLEL_MIN_ROWS = 128
class FastKVMaterializer:
    def __init__(self, *, draft_model, fused_kv_helper, token_to_kv_pool, block_size: int, device: torch.device):
        import bisect as _b
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.runtime_context import get_parallel
        self._bisect, self.draft_model, self.helper = _b, draft_model, fused_kv_helper
        self.block_size, self.device = int(block_size), device
        h, p = fused_kv_helper, get_parallel()
        self.block_hd = triton.next_power_of_2(int(h.head_dim))
        self.fc_is_row_parallel = isinstance(draft_model.fc, RowParallelLinear)
        self.tp_rank, self.tp_size = int(p.tp_rank), int(p.tp_size)
        full_in = int(draft_model.fc.input_size if hasattr(draft_model.fc, "input_size") else draft_model.fc.in_features)
        self.shard_in = int(draft_model.fc.input_size_per_partition) if self.fc_is_row_parallel else full_in
        self.k_buffers, self.v_buffers = [], []
        for idx in range(5):
            kb, vb = (
                (token_to_kv_pool._get_key_buffer(idx), token_to_kv_pool._get_value_buffer(idx))
                if hasattr(token_to_kv_pool, "_get_key_buffer") else token_to_kv_pool.get_kv_buffer(idx)
            )
            self.k_buffers.append(kb)
            self.v_buffers.append(vb)
        self.cos_sin_cache = h._ensure_rope_cache(h.max_position_hint or 0)
        self.capture_bs, self.graphs = [], {}
        self.max_graph_bs = self.graph_replays = self.eager_calls = self.row_sharded_calls = 0
        self.ag_comm, w = None, getattr(draft_model.fc, "weight", None)
        if not self.fc_is_row_parallel and self.tp_size > 1 and isinstance(w, torch.Tensor):
            from sglang.kernels.ops.communication.muse_spark_all_gather import gemm_ag_supported
            comm = p.tp_group.ca_comm
            if gemm_ag_supported(comm, w.new_empty((1, w.shape[1])), w):
                self.ag_comm = comm
    def _project_shard(self, s_in: torch.Tensor, same_rows: bool = False) -> torch.Tensor:
        comm, fc = self.ag_comm, self.draft_model.fc
        if same_rows and comm is not None and 0 < s_in.shape[0] * fc.weight.shape[0] * 2 <= comm.max_push_size:
            from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag
            return self.draft_model.hidden_norm(gemm_ag(comm, s_in, fc.weight))
        proj = fc(s_in)
        return self.draft_model.hidden_norm(proj[0] if (self.fc_is_row_parallel or self.draft_model.quantizable) else proj)
    def _project_own_rows(self, th: torch.Tensor, rows: int, nt: int) -> torch.Tensor:
        from sglang.srt.runtime_context import get_parallel
        g = get_parallel().tp_group
        r = g.rank_in_group
        matmul = torch.backends.cuda.matmul
        previous = matmul.allow_bf16_reduced_precision_reduction
        matmul.allow_bf16_reduced_precision_reduction = False
        try:
            local = self._project_shard(th[min(r * rows, nt) : min((r + 1) * rows, nt)])
        finally:
            matmul.allow_bf16_reduced_precision_reduction = previous
        if local.shape[0] < rows:
            local = torch.cat([local, local.new_zeros(rows - local.shape[0], local.shape[1])])
        out = local.new_empty((rows * g.world_size, local.shape[1]))
        g.all_gather_into_tensor(out, local.contiguous())
        self.row_sharded_calls += 1
        return out[:nt]
    def _slice_input(self, x: torch.Tensor) -> torch.Tensor:
        return x.narrow(-1, self.tp_rank * self.shard_in, self.shard_in) if (self.fc_is_row_parallel and self.tp_size > 1) else x
    def _run_direct_kernel(self, *, proj_out_2d, positions, cache_loc_flat, commit_lens) -> None:
        h, kb, vb, n = self.helper, self.k_buffers, self.v_buffers, int(proj_out_2d.shape[0])
        p3, hc = proj_out_2d.view(n, 5, h.layer_out_dim), commit_lens is not None
        _fused_norm_rope_kernel_stacked[(n, h.num_kv_heads, 5)](
            p3, h.k_norm_weights, h.eps_values, self.cos_sin_cache, positions, kb[0], vb[0],
            p3.stride(0), p3.stride(1), h.k_norm_weights.stride(0), self.cos_sin_cache.stride(0),
            0, kb[0].stride(0), kb[0].stride(1), 0, vb[0].stride(0), vb[0].stride(1), n,
            n_layers=5, num_kv_heads=h.num_kv_heads, head_dim=h.head_dim, kv_size=h.kv_size,
            rotary_dim=h.rotary_dim, half_rotary_dim=h.rotary_dim // 2, BLOCK_HD=self.block_hd,
            DIRECT_POOL=True, BLOCK_SIZE=self.block_size, HAS_COMMIT=hc,
            loc_ptr=cache_loc_flat, commit_ptr=commit_lens if hc else positions,
            k1_ptr=kb[1], k2_ptr=kb[2], k3_ptr=kb[3], k4_ptr=kb[4],
            v1_ptr=vb[1], v2_ptr=vb[2], v3_ptr=vb[3], v4_ptr=vb[4], num_warps=4,
        )
    def capture_decode_graphs(self, capture_bs) -> None:
        s_bs = sorted(int(b) for b in (capture_bs or ()) if int(b) > 0)
        if not s_bs:
            return
        from sglang.srt.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
        from sglang.srt.distributed.parallel_state import graph_capture
        from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
        from sglang.srt.model_executor.runner_utils.pool import (
            get_or_create_global_graph_capture_stream, get_or_create_global_graph_memory_pool, graph_pool_capture_scope,
        )
        from sglang.srt.runtime_context import get_parallel
        h, max_bs = self.helper, max(s_bs)
        max_tok, dt = max_bs * self.block_size, h.flat_kv_weight_t.dtype
        self.static_target_shard = torch.zeros((max_tok, self.shard_in), dtype=dt, device=self.device)
        self.static_positions = torch.zeros((max_tok,), dtype=torch.int64, device=self.device)
        self.static_cache_loc = torch.full((max_tok,), -1, dtype=torch.int64, device=self.device)
        self.static_commit_lens = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
        self.static_proj_out = torch.empty((max_tok, 5 * h.layer_out_dim), dtype=dt, device=self.device)
        pool = get_or_create_global_graph_memory_pool(torch.cuda)
        set_graph_pool_id(pool)
        tp_grp = get_parallel().tp_group
        with model_capture_mode(), graph_capture(stream=get_or_create_global_graph_capture_stream()) as gc_ctx:
            for bs in reversed(s_bs):
                nt = bs * self.block_size
                si, pi, li = self.static_target_shard[:nt], self.static_positions[:nt], self.static_cache_loc[:nt]
                ci, po = self.static_commit_lens[:bs], self.static_proj_out[:nt]
                for _ in range(2):
                    torch.cuda.synchronize(self.device)
                    if self.tp_size > 1:
                        tp_grp.barrier()
                    torch.mm(self._project_shard(si, same_rows=True), h.flat_kv_weight_t, out=po)
                    self._run_direct_kernel(proj_out_2d=po, positions=pi, cache_loc_flat=li, commit_lens=ci)
                torch.cuda.synchronize(self.device)
                if self.tp_size > 1:
                    tp_grp.barrier()
                g = torch.cuda.CUDAGraph()
                with graph_pool_capture_scope(), torch.cuda.graph(g, pool=pool, stream=gc_ctx.stream):
                    torch.mm(self._project_shard(si, same_rows=True), h.flat_kv_weight_t, out=po)
                    self._run_direct_kernel(proj_out_2d=po, positions=pi, cache_loc_flat=li, commit_lens=ci)
                self.graphs[bs] = g
        torch.cuda.synchronize(self.device)
        self.capture_bs, self.max_graph_bs = s_bs, max_bs
    def append(self, *, target_hidden, cache_loc, positions, cache_loc_2d=None, commit_lens=None) -> bool:
        if cache_loc_2d is not None and (commit_lens is None or int(cache_loc_2d.shape[0]) != int(commit_lens.shape[0])):
            raise ValueError("DFLASH cache_loc_2d batch size mismatch.")
        from sglang.srt.layers.aux_hidden_states import RowShardedTaps
        rows = RowShardedTaps.take()
        nt = int(cache_loc.numel())
        if nt == 0 or target_hidden.numel() == 0:
            return True
        if RowShardedTaps.enabled and nt >= ROW_PARALLEL_MIN_ROWS * self.tp_size \
                and not torch.cuda.is_current_stream_capturing():
            if rows is not None and rows * self.tp_size < nt:
                raise RuntimeError(f"DFLASH row-sharded taps of {rows} rows per rank for a fill of {nt} rows.")
            rows = rows if rows is not None else -(-nt // self.tp_size)
        elif rows is not None:
            raise RuntimeError(f"DFLASH row-sharded taps reached a fill of {nt} rows that cannot read them.")
        if int(target_hidden.shape[0]) > nt:
            target_hidden = target_hidden[:nt]
        if rows is None and cache_loc_2d is not None and commit_lens is not None and self.graphs and int(cache_loc_2d.shape[1]) == self.block_size:
            raw_bs = int(commit_lens.shape[0])
            if 0 < raw_bs <= self.max_graph_bs:
                from sglang.srt.model_executor.runner_utils.pool import graph_pool_replay_scope
                b_bs = self.capture_bs[self._bisect.bisect_left(self.capture_bs, raw_bs)]
                rt = raw_bs * self.block_size
                self.static_target_shard[:rt].copy_(self._slice_input(target_hidden))
                self.static_positions[:rt].copy_(positions.view(-1))
                self.static_cache_loc[:rt].copy_(cache_loc_2d.reshape(-1))
                self.static_commit_lens[:raw_bs].copy_(commit_lens)
                if raw_bs < b_bs:
                    self.static_commit_lens[raw_bs:b_bs].zero_()
                with graph_pool_replay_scope():
                    self.graphs[b_bs].replay()
                self.graph_replays += 1
                return True
        h, dt = self.helper, self.helper.flat_kv_weight_t.dtype
        th = target_hidden.to(device=self.device, dtype=dt, non_blocking=True)
        pos = positions.to(device=self.device, dtype=torch.int64, non_blocking=True).reshape(-1)
        loc = (cache_loc_2d.reshape(-1) if cache_loc_2d is not None else cache_loc).to(device=self.device, dtype=torch.int64, non_blocking=True)
        cl = commit_lens.to(device=self.device, dtype=torch.int32, non_blocking=True) if commit_lens is not None else None
        self.cos_sin_cache = h._ensure_rope_cache(h.max_position_hint or int(pos.max().item()))
        h._ensure_workspace(nt, dt)
        po = h._proj_workspace[:nt]
        proj = self._project_own_rows(th, rows, nt) if rows is not None else self._project_shard(self._slice_input(th), same_rows=True)
        torch.mm(proj, h.flat_kv_weight_t, out=po)
        self._run_direct_kernel(proj_out_2d=po, positions=pos, cache_loc_flat=loc, commit_lens=cl)
        self.eager_calls += 1
        return True
