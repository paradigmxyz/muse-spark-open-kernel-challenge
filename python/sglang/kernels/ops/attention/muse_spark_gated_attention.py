"""Fused gated attention for Muse Spark Open decode and uniform speculative-verify blocks (Hopper, FP8 KV cache).

One launch per attention layer computes everything between the QKV and output projections:

    q, k, v, gate = split(qkv);  q = rmsnorm(q);  k = rmsnorm(k)         (RoPE on sliding layers)
    kv_cache[cache_loc] = e4m3(k, v)
    a = softmax(scaling * q K^T) V     causal inside the q_len-token block, over the window or the whole context
    out = rmsnorm(a) * sigmoid(gate)                                      (bf16)

The page table, sequence lengths and write locations are the ones the FA3 backend already builds once per step; see
``muse_spark/gated_attention_decode.cuh`` for the kernel design. Two kernels cover the shapes: a cluster kernel that
splits every request over a cluster of CTAs, and a stream-K kernel that cuts a batch of full-attention requests into one
equal share per co-resident CTA. ``plan`` below picks between them and their tile sizes from the launch shape only, so
the choice is fixed when a CUDA graph is captured and the kernels adapt to the real lengths at run time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
Q_LENS = (1, 8)
# Largest batch * KV-head pairs the zero-initialised counter array covers (16 words per pair for the cluster kernel).
MAX_BATCH_GROUPS = 4096

# KV pipeline depth per q_len, and of the stream-K kernel.
_STAGES = {1: 4, 8: 3}
_STREAM_K_STAGES = {1: 4, 8: 4}
# Cluster sizes compiled per q_len (the q_len 8 combine needs 16 rows per CTA at most).
_CLUSTERS = {1: (16, 8, 4), 8: (16, 8)}
# Resident CTAs per SM of the stream-K kernel.
_STREAM_K_CTAS_PER_SM = {1: 3, 8: 2}
# Floats per row of a cluster-kernel partial (64 values, m, l, pad).
_PARTIAL_STRIDE = 68
_COUNTER_WORDS = 1 << 16

_workspaces: Dict[Tuple[torch.device, int], torch.Tensor] = {}
_counters: Dict[torch.device, torch.Tensor] = {}
_inv_freqs: Dict[Tuple[float, torch.device], torch.Tensor] = {}
_ones: Dict[torch.device, torch.Tensor] = {}
_num_sms: Dict[torch.device, int] = {}


@cache_once
def _jit_module() -> Module:
    wrappers = []
    for q_len in Q_LENS:
        for cluster in _CLUSTERS[q_len]:
            wrappers.append(
                (
                    f"cluster{q_len}_{cluster}",
                    f"MuseSparkGatedAttentionCluster<{q_len}, {_STAGES[q_len]}, {cluster}>::run",
                )
            )
        wrappers.append(
            (
                f"stream_k{q_len}",
                f"MuseSparkGatedAttentionStreamK<{q_len}, {_STREAM_K_STAGES[q_len]}>::run",
            )
        )
    return load_jit(
        "muse_spark_gated_attention",
        cuda_files=["muse_spark/gated_attention_decode.cuh"],
        cuda_wrappers=wrappers,
        extra_cuda_cflags=["-O3"],
    )


def load_module() -> Module:
    """Compile (or load from the JIT cache) the kernels; call before CUDA graph capture."""
    return _jit_module()


def is_supported(
    *, num_q_heads: int, num_kv_heads: int, head_dim: int, q_len: int, batch: int
) -> bool:
    """Shapes the kernels cover: head_dim 64, 8 query heads per KV head (KV heads in pairs), q_len 1 or 8."""
    return (
        head_dim == HEAD_DIM
        and q_len in Q_LENS
        and num_kv_heads % 2 == 0
        and num_q_heads == 8 * num_kv_heads
        and 0 < batch * (num_kv_heads // 2) <= MAX_BATCH_GROUPS
    )


def plan(*, q_len: int, window: int, batch: int, max_cached: int, num_sms: int) -> Tuple[Optional[int], int]:
    """``(cluster size, tokens per CTA)`` of the cluster kernel, or ``(None, num_ctas)`` for the stream-K kernel.

    ``max_cached`` bounds the cached tokens one request attends: the page-table capacity, or the window. Values were
    tuned on H200 with a cold L2; bigger splits amortise the per-CTA prologue and the combine, and the cluster size
    trades combine width against how many clusters fit at once.
    """
    stream_k_ctas = num_sms * _STREAM_K_CTAS_PER_SM[q_len]
    if window == 0 and batch >= 2 and batch * max_cached >= 2048 * stream_k_ctas:
        return None, stream_k_ctas
    cluster, chunk = _cluster_plan(q_len, window, batch, max_cached)
    if window and batch >= 2:
        # Clusters are placed per GPC, so not every co-resident CTA slot can hold one; when the splits would not fit
        # a single wave, a stream-K schedule over the windows is better.
        splits = -(-max_cached // (cluster * chunk))
        if splits * cluster * batch > 0.9 * stream_k_ctas:
            return None, stream_k_ctas
    return cluster, chunk


def _cluster_plan(q_len: int, window: int, batch: int, max_cached: int) -> Tuple[int, int]:
    work = batch * max_cached
    if window:
        if q_len == 1:
            return (16, 128) if batch <= 16 else (4, 512)
        return (16, 128) if batch == 1 else (8, 256)
    if q_len == 1:
        if batch == 1:
            return 16, 384
        return (8, 1024) if work <= 1_500_000 else (4, 4096)
    if batch == 1:
        return 16, 768
    return (8, 2048) if work <= 1_500_000 else (8, 3072)


def _stream_k_sequence_cost(q_len: int, window: int) -> int:
    """Tokens charged for starting a sequence in a stream-K share (a multiple of 64); tuned on H200, cold L2."""
    if window:
        return 64 * (4 if q_len == 1 else 2)
    return 64 * (12 if q_len == 1 else 14)


def _device_num_sms(device: torch.device) -> int:
    if device not in _num_sms:
        _num_sms[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _num_sms[device]


def _counter_buffer(device: torch.device) -> torch.Tensor:
    # The kernels reset every word they touch, so one array serves all layers and all graphs.
    if device not in _counters:
        _counters[device] = torch.zeros(_COUNTER_WORDS, dtype=torch.int32, device=device)
    return _counters[device]


def _workspace(device: torch.device, num_floats: int) -> torch.Tensor:
    # Kept alive for good: captured graphs hold its address.
    key = (device, max(num_floats, 1))
    if key not in _workspaces:
        _workspaces[key] = torch.empty(key[1], dtype=torch.float32, device=device)
    return _workspaces[key]


def _rope_inv_freq(theta: float, device: torch.device) -> torch.Tensor:
    key = (theta, device)
    if key not in _inv_freqs:
        # The expression RotaryEmbedding uses for its cos / sin cache.
        exponent = torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM
        _inv_freqs[key] = (1.0 / (theta**exponent)).contiguous()
    return _inv_freqs[key]


def _unit_scale(device: torch.device) -> torch.Tensor:
    if device not in _ones:
        _ones[device] = torch.ones(1, dtype=torch.float32, device=device)
    return _ones[device]


def gated_attention(
    qkv: torch.Tensor,
    *,
    cache_seqlens: torch.Tensor,
    positions: torch.Tensor,
    page_table: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_len: int,
    page_size: int,
    window: int,
    rope_theta: float,
    scaling: float,
    eps: float,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gated attention of ``qkv.shape[0] // q_len`` requests of ``q_len`` tokens each; returns bf16 ``[tokens, Hq * 64]``.

    ``qkv`` is the projection output ``[tokens, (2 Hq + 2 Hkv) * 64]`` (q | k | v | gate), a row stride is fine.
    ``cache_seqlens`` (int32 [batch]) counts the cached tokens plus the block; ``positions`` (int64 [tokens]) and
    ``cache_loc`` (int64 [tokens]) are per token; ``page_table`` (int32 [batch, pages]) holds the page of each logical
    page, as FA3 reads it. ``k_cache`` / ``v_cache`` are the layer's e4m3 pool buffers ``[rows, Hkv, 64]``, written in
    place at ``cache_loc``. ``window`` is the sliding window including the token itself (0: full attention);
    ``rope_theta`` 0 disables RoPE; ``scaling`` is the softmax scale with the query scale folded in. ``k_scale`` /
    ``v_scale`` are the cache scales (float32 [1]; None means 1).
    """
    device = qkv.device
    batch = cache_seqlens.shape[0]
    num_kv_heads = k_cache.shape[-2]
    module = _jit_module()
    num_sms = _device_num_sms(device)
    capacity = page_table.shape[1] * page_size
    max_cached = max(0, capacity - q_len)
    if window:
        max_cached = min(max_cached, window - 1)
    cluster, chunk = plan(
        q_len=q_len, window=window, batch=batch, max_cached=max_cached, num_sms=num_sms
    )
    groups = num_kv_heads // 2
    rows = 16 * q_len
    out = torch.empty(
        (qkv.shape[0], num_kv_heads * 8 * HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    if k_scale is None:
        k_scale = v_scale = _unit_scale(device)
    else:
        k_scale, v_scale = k_scale.reshape(1), v_scale.reshape(1)
    inv_freq = _rope_inv_freq(rope_theta if rope_theta else 500000.0, device)
    args = (
        qkv,
        cache_seqlens,
        positions,
        page_table,
        cache_loc,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        inv_freq,
        out,
    )
    counters = _counter_buffer(device)
    if cluster is None:
        # chunk is the CTA count here: one wave of co-resident CTAs, partials of 2 slots per CTA,
        # each row 64 FP32 values then (m, l)
        workspace = _workspace(device, groups * chunk * 2 * rows * 66)
        getattr(module, f"stream_k{q_len}")(
            *args,
            workspace,
            counters,
            page_size,
            window,
            chunk,
            _stream_k_sequence_cost(q_len, window),
            scaling * 1.4426950408889634,
            eps,
            bool(rope_theta),
        )
        return out
    n_super = max(1, -(-max_cached // (cluster * chunk)))
    num_floats = batch * groups * n_super * rows * _PARTIAL_STRIDE if n_super > 1 else 1
    getattr(module, f"cluster{q_len}_{cluster}")(
        *args,
        _workspace(device, num_floats),
        counters,
        page_size,
        window,
        chunk,
        n_super,
        scaling * 1.4426950408889634,
        eps,
        bool(rope_theta),
    )
    return out
