# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated attention of Muse Spark's target-verify step on one Hopper kernel.

The DFlash verify step runs attention over blocks of 8 query tokens per
sequence. The engine (``kernels/attn_verify_x.py``) does QK RMSNorm, RoPE, the
FP8 KV store, FA3's split-KV attention and the output RMSNorm + gate in two
launches and reproduces stock's bits (same FA3 split plan and rounding). It
reads FA3's step metadata, so it only takes calls FA3 would serve with a
page-size-1 FP8 cache; everything else stays on the stock path.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

from sglang.srt.layers import muse_spark_hopper as hopper

logger = logging.getLogger(__name__)

_WARNED = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning("Muse Spark Hopper attention stays on FA3: %s", msg)


def _backend_ok(backend, forward_batch) -> bool:
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    mode = forward_batch.forward_mode
    return (
        isinstance(backend, FlashAttentionBackend)
        and mode.is_target_verify()
        and backend.page_size == 1
        and backend.topk <= 1
        and not backend.use_mla
        and not getattr(backend, "is_prefill_aware_swa", False)
    )


def _layer_ok(attn) -> bool:
    """The model features the engine implements (checked once per layer)."""
    ok = getattr(attn, "_hopper_attn_ok", None)
    if ok is None:
        eng = hopper.engine("attention")
        rope = attn.rotary_emb
        ok = (
            attn.use_qk_norm
            and attn.use_o_gate
            and attn.use_o_norm
            and attn.head_dim == 64
            and attn.num_heads == 8 * attn.num_kv_heads
            and attn.num_kv_heads % 2 == 0
            and abs(float(attn.norm_eps) - eng.rms_eps) < 1e-12
            and not attn.attn.is_cross_attention
            and (
                rope is None
                or (
                    not rope.is_neox_style
                    and rope.cos_sin_cache.dtype == torch.float32
                    and rope.cos_sin_cache.dim() == 2
                    and rope.cos_sin_cache.shape[1] == 64
                    and rope.cos_sin_cache.is_contiguous()
                )
            )
        )
        if not ok:
            _warn_once(f"layer{attn.layer_idx}", f"layer {attn.layer_idx} has features the engine lacks")
        attn._hopper_attn_ok = ok
    return ok


def _kv_ok(k_cache: torch.Tensor, v_cache: torch.Tensor, hkv: int) -> bool:
    for c in (k_cache, v_cache):
        if (
            c.element_size() != 1
            or c.dim() != 4
            or tuple(c.shape[1:]) != (1, hkv, 64)
            or c.stride(3) != 1
            or c.stride(2) != 64
            or c.stride(1) != hkv * 64
            or c.stride(0) != hkv * 64
        ):
            _warn_once("kv", f"KV cache {c.dtype} {tuple(c.shape)} strides {c.stride()} is not plain FP8 rows")
            return False
    return True


def step_inputs(attn, forward_batch) -> Optional[dict]:
    """The engine's per-layer view of FA3's step metadata, or None to stay on FA3."""
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    if not _backend_ok(backend, forward_batch) or is_dp_attention_enabled():
        return None
    if is_cp_active(forward_batch):
        return None
    md = backend.forward_metadata
    layer = attn.attn
    is_swa = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    if is_swa and backend.use_sliding_window_kv_pool:
        page_table = md.swa_page_table
        if page_table is None:
            page_table = backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                md.page_table
            ).to(torch.int32)
        store_loc = md.swa_out_cache_loc
        if store_loc is None:
            store_loc = backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                forward_batch.out_cache_loc
            )
    else:
        page_table = md.page_table
        store_loc = forward_batch.out_cache_loc
    if page_table.dtype != torch.int32 or page_table.stride(1) != 1:
        _warn_once("pt", f"page table {page_table.dtype} strides {page_table.stride()}")
        return None
    key_cache, value_cache = backend.get_paged_mha_kv_cache(layer)
    if not _kv_ok(key_cache, value_cache, attn.num_kv_heads):
        return None
    return {
        "page_table": page_table,
        "cache_seqlens": md.cache_seqlens_int32,
        "q_len": int(md.max_seq_len_q),
        "k_cache": key_cache,
        "v_cache": value_cache,
        "store_loc": store_loc if store_loc.dtype == torch.int64 else store_loc.to(torch.int64),
        "k_scale": layer.k_scale,
        "v_scale": layer.v_scale,
        "window": layer.sliding_window_size + 1 if is_swa else 0,
    }


def forward(
    attn, positions: torch.Tensor, qkv: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """The gated attention output from the Hopper engine, or None when this call stays on the stock path."""
    if not hopper.enabled("attention") or not _layer_ok(attn):
        return None
    inputs = step_inputs(attn, forward_batch)
    if inputs is None:
        return None
    q_len = inputs.pop("q_len")
    if q_len < 1 or q_len > 8 or qkv.shape[0] % q_len or qkv.stride(1) != 1:
        return None
    if attn.rotary_emb is not None and attn.rotary_emb.cos_sin_cache.dtype != torch.float32:
        _warn_once("rope", "the RoPE cache is no longer float32")
        return None
    eng = hopper.engine("attention")
    if not eng.supports(q_len, attn.num_heads, attn.num_kv_heads, inputs["k_cache"]):
        return None
    return eng.run(
        qkv=qkv,
        positions=positions if positions.dtype == torch.int64 else positions.to(torch.int64),
        rope_cos_sin=(
            attn.rotary_emb.cos_sin_cache if attn.rotary_emb is not None else None
        ),
        sm_scale=attn.scaling,
        q_len=q_len,
        num_q_heads=attn.num_heads,
        num_kv_heads=attn.num_kv_heads,
        **inputs,
    )


class VerifyAttentionEngine:
    """Target-verify attention (kernels/attn_verify_x.py)."""

    name = "attn_verify"
    rms_eps = 1e-5
    _k = None

    def _kernels(self):
        if self._k is None:
            from sglang.srt.layers.muse_spark_hopper.kernels import attn_verify_x

            self._k = attn_verify_x
        return self._k

    def precompile(self, device) -> None:
        k = self._kernels()
        k.build()
        k._one(device)

    def reserve(self, device, num_kv_heads: int) -> None:
        """Allocate the split-KV partial buffers for the largest batch before CUDA
        graph capture (they would otherwise grow during capture)."""
        try:
            from sglang.srt.runtime_context import get_schedule

            max_bs = int(get_schedule().max_running_requests or 0)
        except Exception:  # noqa: BLE001 - unknown here; the buffers grow on first use instead
            max_bs = 0
        if max_bs > 0:
            self._kernels().reserve(device, max_bs, num_kv_heads)

    def supports(self, q_len, num_q_heads, num_kv_heads, k_cache) -> bool:
        return self._kernels().supports(q_len, num_q_heads, num_kv_heads, k_cache)

    def run(self, qkv, positions, page_table, cache_seqlens, k_cache, v_cache, store_loc, k_scale, v_scale, window,
            rope_cos_sin, sm_scale, q_len, num_q_heads, num_kv_heads):
        return self._kernels().run(
            qkv, positions, page_table, cache_seqlens, k_cache, v_cache, store_loc, k_scale, v_scale, window,
            rope_cos_sin, sm_scale, q_len, num_q_heads, num_kv_heads)


class DenseKVExtend:
    """FA3 extends over a dense copy of the paged FP8 KV cache (kernels/fa3_dense.py)."""

    name = "fa3_dense"

    @staticmethod
    def _kernels():
        from sglang.srt.layers.muse_spark_hopper.kernels import fa3_dense

        return fa3_dense

    def precompile(self, device) -> None:
        self._kernels().precompile(device)

    def usable(self, k_cache, page_table, num_tokens) -> bool:
        return self._kernels().usable(k_cache, page_table, num_tokens)

    def extend(self, fa, *args, **kwargs):
        return self._kernels().extend(fa, *args, **kwargs)


def dense_kv_extend(fa, key_cache, page_table, num_tokens):
    """The FA3 backend's extend override (registered by muse_spark_hopper.activate):
    the dense-copy extend when the engine takes this call, else ``fa`` unchanged."""
    if not hopper.enabled("fa3_dense"):
        return fa
    engine = hopper.engine("fa3_dense")
    if not engine.usable(key_cache, page_table, num_tokens):
        return fa
    return functools.partial(engine.extend, fa)


hopper.register("attention", VerifyAttentionEngine())
hopper.register("fa3_dense", DenseKVExtend())
