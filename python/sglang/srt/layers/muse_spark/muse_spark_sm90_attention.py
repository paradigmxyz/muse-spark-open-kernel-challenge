# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright vjeux
# Adapted from https://github.com/vjeux/okc-2026 (commit f35a41e, muse_attention_decode.py): the launch plan and the
# kernel's host interface. Modified for SGLang: FA3 paged-cache inputs, the sliding-window pool, the SM90 gate and
# the FA3 fallback.
"""Muse Spark target verify attention on Hopper in one kernel per layer (kernels/jit/csrc/muse_spark/sm90_attention.cu).

Replaces QK norm (+ RoPE), the FP8 KV store, FA3 over the paged FP8 cache and the output RMSNorm x sigmoid gate
with one fused launch on the target's speculative verify (q_len 8) steps, on both the full and the
sliding-window layers. Prefill, the drafter and every other path stay on FA3. Queries are rounded to FP8 E4M3 as
FA3 does with the FP8 cache; every key in the window (sliding) or the context (full) is attended.

The kernel is derived from vjeux/okc-2026 (Apache License 2.0). Disable with SGLANG_ENABLE_MUSE_SPARK_SM90_ATTN=0.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

from sglang.kernels.ops.attention import muse_spark_sm90_attention as attention_op
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_sm90_jit import (
    build_kernels,
    toolchain_missing,
)
from sglang.srt.runtime_context import get_exec, get_memory
from sglang.srt.utils.common import is_cuda

logger = logging.getLogger(__name__)

_HEAD_DIM = 64
_Q_HEADS_PER_PAIR = 16
# DFlash verify with the drafter's block size of 8 (its config's block_size); one-row decode and other widths run FA3
_Q_LENS = (8,)
_MAX_BATCH = 512
_TILE_KEYS = 64
_WS_ROWS = (
    1 << 15
)  # split workspace rows; a launch needing more than batch * kv pairs * copies * q_len * 16 runs FA3
_MAX_SLOTS = 4096  # (request, KV pair) slots in the kernel's counter workspace
# the kernel indexes K/V cache rows (token slots) with 31 bits
_MAX_CACHE_ROWS = 1 << 31
_LOG2E = 1.4426950408889634
_COOP_BIT = 1
_RMS_EPS = 1e-5  # the kernel's QK and output norm eps
_logged = set()
_build_failed = False


def enabled() -> bool:
    """NVIDIA SM90 only (a ROCm device that reports capability (9, 0) stays on FA3), unless disabled with
    SGLANG_ENABLE_MUSE_SPARK_SM90_ATTN=0 or the kernel failed to build."""
    if (
        _build_failed
        or not envs.SGLANG_ENABLE_MUSE_SPARK_SM90_ATTN.get()
        or not is_cuda()
    ):
        return False
    return torch.cuda.get_device_capability() == (9, 0)


@functools.lru_cache(maxsize=None)
def _shared(device: torch.device):
    """Per-device state shared by every layer: the FP32 split accumulators (the kernel's last CTA zeroes them for
    the next call), unit FP8 cache scales, and the SM count."""
    ws = (
        torch.zeros(_WS_ROWS * _HEAD_DIM, dtype=torch.float32, device=device),
        torch.zeros(_WS_ROWS, dtype=torch.float32, device=device),
        torch.zeros(_WS_ROWS, dtype=torch.int32, device=device),
    )
    one = torch.ones((), dtype=torch.float32, device=device)
    return ws, one, torch.cuda.get_device_properties(device).multi_processor_count


def prepare() -> bool:
    """Build the kernel and its per-device buffers at model init, before CUDA graph capture. Returns False (the
    layer keeps FA3) when the kernel is disabled or the JIT toolchain is missing; a compile error raises."""
    global _build_failed
    if not enabled():
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    missing = toolchain_missing()
    if missing:  # warn once, then every layer runs FA3
        _build_failed = True
        logger.warning(
            "Muse Spark SM90 attention: cannot build the kernel (%s), using FA3",
            missing,
        )
        return False
    build_kernels()
    attention_op.load()
    _shared(device)
    return True


def _plan(B, pairs, L, window, max_pages, P, sms):
    """The launch plan (shape-only): n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; nc workspace copies."""
    target = 2 * sms

    def splits(tiles, quota):
        return max(1, min(tiles, quota))

    def copies(n, cap):
        return max(1, min(n, cap))

    # flat only up to 64 requests: a CTA's segment list holds MAXSEG = 64 requests (.cu), so more could be dropped
    if not window and 1 < B <= 64:
        return dict(n_splits=max(1, target // pairs), flat=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + _TILE_KEYS - 1) // _TILE_KEYS)
    reqs = B * pairs
    if not window:
        if L == 8:
            n = splits(tiles, (target * 21 // 22) // reqs)
            return dict(n_splits=n, flat=0, nc=copies(n, 8))
        n = splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, nc=copies(n, 4), coop=0)
    # sliding: one 2 x SMs budget at every batch
    plan = dict(n_splits=splits(tiles, target // reqs), flat=0, nc=1)
    return dict(plan, coop=1) if L == 8 else plan


@functools.lru_cache(maxsize=None)
def _launch_fields(B, L, pairs, window, max_pages, P, sms):
    if pairs & (
        pairs - 1
    ):  # the kernel indexes K/V cache rows of pairs * 128 bytes by shift: FA3
        return None
    if B * pairs > _MAX_SLOTS:
        return None
    plan = _plan(B, pairs, L, window, max_pages, P, sms)
    n_splits, flat, nc = plan["n_splits"], plan["flat"], plan["nc"]
    if flat:
        coop = int(plan.get("coop", int(L == 8 and n_splits * pairs <= 2 * sms)))
    else:
        coop = int(
            plan.get(
                "coop", 0 if n_splits < 64 else int(n_splits * B * pairs <= 2 * sms)
            )
        )
    if (
        B * pairs * nc * L * _Q_HEADS_PER_PAIR > _WS_ROWS
    ):  # the split workspace is too small: FA3
        return None
    return n_splits, flat, nc, coop << _COOP_BIT


def _cache_ok(k_cache: torch.Tensor, v_cache: torch.Tensor, kv_heads: int) -> bool:
    """FP8 caches the kernel can address: contiguous [..., kv_heads, 64] with fewer than 2^31 token rows."""
    return (
        k_cache.element_size() == 1
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and k_cache.shape[-2:] == (kv_heads, _HEAD_DIM)
        and k_cache.numel() // (kv_heads * _HEAD_DIM) < _MAX_CACHE_ROWS
    )


def _row_view(table: torch.Tensor) -> Optional[torch.Tensor]:
    """The kernel reads a page table row-major with row stride size(1). A column slice of a wider buffer is
    passed widened to its full rows (only the first seq_len + q_len columns of a row are read)."""
    if table.dtype != torch.int32 or table.dim() != 2 or table.stride(1) != 1:
        return None
    if table.stride(0) == table.shape[1]:
        return table
    stride = table.stride(0)
    end = table.storage_offset() + table.shape[0] * stride
    if table.storage_offset() % stride or end > table.untyped_storage().nbytes() // 4:
        return None
    return table.as_strided((table.shape[0], stride), (stride, 1))


_step = [None]  # the current forward's _step_cache entry


def _step_cache(metadata, L: int, layer_idx: int):
    """Per-forward tensors shared by every layer: tokens cached before the block (int32), and per pool kind the page
    table and write rows. Rebuilt at the first layer of every forward (layers run in increasing order), so the
    warmup runs before a CUDA graph capture never leave eager tensors in the graph."""
    cache = _step[0]
    if cache is None or cache[0] is not metadata or layer_idx <= cache[1]:
        seq_lens = (metadata.cache_seqlens_int32 - L).clamp_(min=0).to(torch.int32)
        cache = _step[0] = [metadata, layer_idx, seq_lens, {}]
    cache[1] = layer_idx
    return cache[2], cache[3]


def forward(attn, qkv: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """The fused gated attention for ``attn`` (a MuseSpark1xAttention), or None to run FA3."""
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return None
    # The split merge adds FP32 partials atomically, so its sum order varies run to run: honour
    # --enable-deterministic-inference by leaving every step to FA3's deterministic path.
    if get_exec().deterministic.enable_deterministic_inference:
        return None
    # Unified pools interleave layers in each token row; the kernel stores K/V with per-layer strides.
    if get_memory().enable_unified_memory:
        return None
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_token_to_kv_pool,
    )

    backend = get_attn_backend()
    layer = attn.attn
    if (
        not isinstance(backend, FlashAttentionBackend)
        or backend.use_mla
        or backend.fa_impl_ver != 3
        or (backend.topk or 0) > 1
        or backend.local_attn_builder is not None
        or backend.kv_cache_dtype != torch.float8_e4m3fn
        or layer.k_scale is not None
        or layer.v_scale is not None
        or layer.is_cross_attention
        or forward_batch._attn_output is not None
        or forward_batch.dcp_kv_mask is not None
        # FA3's own KV-store guards: translated or sharded pools, raw-KV embedding runs, encoder offsets, ragged verify
        or backend.kv_index_translator.is_translating
        or get_kv_shard_pool(get_token_to_kv_pool()) is not None
        or backend.fa_skip_kv_cache
        or forward_batch.encoder_lens is not None
        or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None
        or not (attn.use_qk_norm and attn.use_o_gate and attn.use_o_norm)
        or abs(attn.norm_eps - _RMS_EPS) > 1e-12
        or attn.head_dim != _HEAD_DIM
        or attn.num_heads != 8 * attn.num_kv_heads
        or attn.num_kv_heads % 2
        or qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or qkv.shape[1] != 2 * attn.q_size + 2 * attn.kv_size
    ):
        return None
    metadata = backend.forward_metadata
    L = metadata.max_seq_len_q
    if not isinstance(L, int) or L not in _Q_LENS:
        return None
    B = metadata.cache_seqlens_int32.shape[0]
    T = qkv.shape[0]
    P = backend.page_size
    if T != B * L or B > _MAX_BATCH or P <= 0 or P & (P - 1):
        return None
    is_swa = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    swa_pool = is_swa and backend.use_sliding_window_kv_pool
    if backend.is_prefill_aware_swa and metadata.pa_swa_page_table is not None:
        return None
    if is_swa and metadata.swa_spec_metadata is not None:
        return None
    seq_lens, per_kind = _step_cache(metadata, L, attn.layer_idx)
    kind = per_kind.get(swa_pool)
    if kind is None:
        if swa_pool:
            table = metadata.swa_page_table
            if table is None:
                pool = get_token_to_kv_pool()
                table = pool.translate_loc_from_full_to_swa(metadata.page_table).to(
                    torch.int32
                )
            loc = backend.forward_metadata.swa_out_cache_loc
            loc = None if loc is None or loc.shape[0] < T else loc[:T]
        else:
            table, loc = metadata.page_table, forward_batch.out_cache_loc
        table = _row_view(table)
        if loc is not None and loc.dtype != torch.int64:
            loc = loc.to(torch.int64)
        kind = per_kind[swa_pool] = (table, loc)
    table, loc = kind
    if table is None or loc is None or loc.shape[0] != T or table.shape[0] != B:
        return None
    k_cache, v_cache = backend.get_paged_mha_kv_cache(layer)
    if not _cache_ok(k_cache, v_cache, attn.num_kv_heads):
        return None
    device = qkv.device
    ws, one, sms = _shared(device)
    window = layer.sliding_window_size + 1 if is_swa else 0
    rope = attn.rotary_emb
    cos_sin = rope.cos_sin_cache if rope is not None else one
    if (
        rope is not None
        and not (
            cos_sin.dtype == torch.float32
            and cos_sin.is_contiguous()
            and cos_sin.shape[-1] == _HEAD_DIM
            and cos_sin.data_ptr() % 16 == 0
        )
    ):  # the rotary embedding's table, read as is (16-byte copies): FP32 [position, 32 cos + 32 sin]
        return None
    pairs = attn.num_kv_heads // 2
    fields = _launch_fields(B, L, pairs, window, table.shape[1], P, sms)
    if fields is None:
        return None
    n_splits, flat, nc, tma = fields
    out = torch.empty((T, attn.q_size), dtype=torch.bfloat16, device=device)
    attention_op.run(
        qkv,
        seq_lens,
        loc,
        k_cache,
        v_cache,
        table,
        one,
        one,
        cos_sin,
        out,
        *ws,
        B,
        L,
        attn.num_heads,
        attn.num_kv_heads,
        P,
        window,
        1 if rope is not None else 0,
        n_splits,
        flat,
        nc,
        layer.scaling * _LOG2E,
        tma,
    )
    key = (L, is_swa)
    if key not in _logged:
        _logged.add(key)
        logger.info(
            "Muse Spark SM90 attention: fused path on (q_len=%d, sliding=%s), batch %d",
            L,
            is_swa,
            B,
        )
    return out
