"""Fused gated attention for MuseSpark speculative verify on Hopper (sm_90a).

For a TARGET_VERIFY step (8 query tokens per request, causal inside the block) one
kernel per layer replaces the unfused sequence

    FusedQKNorm (+RoPE) -> FP8 KV store -> FA3 (FP8 query) -> FusedRMSNormGate

taking the fused ``[q | k | v | gate]`` projection output and returning the gated
attention output. It keeps the unfused path's precision boundaries: BF16 q/k after
the norm and RoPE, FP8 E4M3 cache entries and query, BF16 attention output before
the output norm. See ``muse_spark/gated_verify_attention.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

QUERY_LEN = 8
HEAD_DIM = 64
MAX_BATCH = 64
_TILE_KEYS = 64
# FP32 partial rows: (request, KV-head pair, workspace copy, token, query head of the pair).
_WORKSPACE_ROWS = 1 << 15
# Merge counters and barrier epochs; the kernel's layout needs 32768 entries.
_WORKSPACE_COUNTERS = 1 << 15


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_gated_verify_attention",
        cuda_files=["muse_spark/gated_verify_attention.cuh"],
        cuda_wrappers=[("run", "MuseSparkGatedVerifyAttention::run")],
    )


def gated_verify_attention_supported(
    num_q_heads: int, num_kv_heads: int, head_dim: int
) -> bool:
    """Head layouts the kernel covers: 16 query heads per pair of KV heads, a power-of-two number of KV heads."""
    return (
        head_dim == HEAD_DIM
        and num_kv_heads >= 2
        and num_kv_heads & (num_kv_heads - 1) == 0
        and num_q_heads == 8 * num_kv_heads
    )


class GatedVerifyAttentionWorkspace:
    """Split-KV partials and merge counters, shared by every layer's launch.

    The kernel re-zeroes the partials and resets the counters itself, so one
    allocation serves every launch as long as launches are stream-ordered (one
    attention layer at a time). Allocate it outside CUDA graph capture.
    """

    def __init__(self, device: torch.device):
        self.acc = torch.zeros(
            _WORKSPACE_ROWS * HEAD_DIM, dtype=torch.float32, device=device
        )
        self.row_sums = torch.zeros(_WORKSPACE_ROWS, dtype=torch.float32, device=device)
        self.counters = torch.zeros(
            _WORKSPACE_COUNTERS, dtype=torch.int32, device=device
        )
        # Stands in for unset KV-cache scales.
        self.unit_scale = torch.ones(1, dtype=torch.float32, device=device)
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count


def _plan(
    batch: int, pairs: int, window: int, max_keys: int, num_sms: int
) -> Tuple[int, bool, int, bool]:
    """``(n_splits, flat, workspace copies, cooperative finalize)`` for one launch.

    Tuned on H200 (132 SMs) with one KV-head pair per GPU and two CTAs per SM.
    Only shapes are used, so a CUDA graph keeps the plan it was captured with.
    """
    target = 2 * num_sms
    if not window and batch > 1:
        # Full attention, several requests: equal shares of all requests' keys.
        return max(1, target // pairs), True, 1, True
    keys = min(window + QUERY_LEN - 1, max_keys) if window else max_keys
    tiles = max(1, -(-keys // _TILE_KEYS))
    reqs = batch * pairs
    if not window:
        # One long request: split-KV just below two CTAs per SM; eight workspace
        # copies spread the merge atomics.
        n = max(1, min(tiles, (target * 21 // 22) // reqs))
        return n, False, min(n, 8), n >= 64 and n * reqs <= target
    if batch >= 32 and pairs == 1:
        return 4, False, 1, True
    budget = num_sms if 16 <= reqs < 24 else target
    return max(1, min(tiles, budget // reqs)), False, 1, True


def gated_verify_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    workspace: GatedVerifyAttentionWorkspace,
    *,
    window: int,
    softmax_scale: float,
    eps: float,
) -> torch.Tensor:
    """Gated attention of one verify step; also stores the step's K/V in the cache.

    :param qkv: ``[B * 8, (2 * Hq + 2 * Hkv) * 64]`` BF16, ``q | k | v | gate``.
    :param positions: ``[B * 8]`` int64 RoPE positions.
    :param cos_sin_cache: ``[max_position, 64]`` FP32 ``cos | sin`` (interleaved
        RoPE), or None for layers without RoPE.
    :param cache_seqlens: ``[B]`` int32, cached tokens plus the 8 new ones.
    :param cache_loc: ``[B * 8]`` int64 cache rows of the new tokens.
    :param k_cache: ``[rows, Hkv, 64]`` FP8 E4M3 pool of this layer; same for ``v_cache``.
    :param page_table: ``[B, width]`` int32 cache row of each position (page size 1).
    :param k_scale: ``[1]`` FP32, stored key = e4m3(k / k_scale); same for ``v_scale``.
    :param window: keys a query attends on sliding-window layers (FA3's left
        window + 1), 0 for full attention.
    :param softmax_scale: scale of ``q . k`` before the softmax.
    :param eps: RMS-norm epsilon of the q/k and output norms.
    :return: ``[B * 8, Hq * 64]`` BF16, ``rms_norm(attention) * sigmoid(gate)``, or
        None, with nothing launched, if the batch does not fit the workspace.
    """
    num_kv_heads = k_cache.shape[1]
    batch = cache_seqlens.shape[0]
    pairs = num_kv_heads // 2
    n_splits, flat, copies, coop = _plan(
        batch, pairs, window, page_table.shape[1], workspace.num_sms
    )
    if batch * pairs * copies * QUERY_LEN * 16 > _WORKSPACE_ROWS:
        return None
    out = qkv.new_empty((qkv.shape[0], 8 * num_kv_heads * HEAD_DIM))
    _jit_module().run(
        qkv,
        positions,
        cos_sin_cache,
        cache_seqlens,
        cache_loc,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        page_table,
        k_scale,
        v_scale,
        out,
        workspace.acc,
        workspace.row_sums,
        workspace.counters,
        int(window),
        n_splits,
        flat,
        copies,
        coop,
        float(softmax_scale),
        float(eps),
    )
    return out
