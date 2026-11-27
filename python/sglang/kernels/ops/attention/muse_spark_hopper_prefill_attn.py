"""Muse Spark prefill attention on Hopper (``hopper_prefill_attn.cuh``, which states its precision: FA3's FP8 path).

Provenance: the kernels are ported from vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e, Apache-2.0),
``muse_prefill_layer.py``; ``attention_splits`` is its ``_attn_splits`` (wave-quantisation mode). See the .cuh header
for what was changed.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
KEY_TILE = 128
QUERY_BLOCK = 24
TILE_K_BYTES = KEY_TILE * HEAD_DIM
TILE_V_BYTES = 72 * KEY_TILE
MAX_SPLITS = 16
SPLIT_PENALTY = 0.02
FULL_MIN_TOKENS = 512
SLIDING_MIN_TOKENS = 8192
_LOG2E = 1.4426950408889634


def hopper_prefill_attn_supported(device: torch.device | str) -> bool:
    device = torch.device(device)
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_hopper_prefill_attn",
        cuda_files=["muse_spark/hopper_prefill_attn.cuh"],
        cuda_wrappers=[("run", "MuseSparkHopperPrefillAttn::run")],
    )


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def prepare() -> None:
    """Build the kernel at load: a first nvcc build inside the first prefill would stall every rank for minutes."""
    _jit_module()


def use_for(num_tokens: int, window: int) -> bool:
    """Whether a single-request chunk of ``num_tokens`` on a layer with ``window`` (0: full) takes this kernel."""
    return num_tokens >= (SLIDING_MIN_TOKENS if window else FULL_MIN_TOKENS)


def attention_splits(num_tokens: int, num_keys: int, num_sms: int) -> int:
    """Key-range splits that let a short chunk fill the GPU: fewest waves per split, >= 8 key tiles each."""
    base = math.ceil(num_tokens / QUERY_BLOCK) * NUM_KV_HEADS
    if base >= 2 * num_sms:
        return 1
    nmax = max(1, min(MAX_SPLITS, num_keys // KEY_TILE // 8))
    best_cost, best = None, 1
    for ns in range(1, nmax + 1):
        cost = -(-base * ns // num_sms) / ns + (SPLIT_PENALTY if ns > 1 else 0.0)
        if best_cost is None or cost < best_cost - 1e-9:
            best_cost, best = cost, ns
    return best


def hopper_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_len: torch.Tensor,
    max_cache_len: int,
    page_size: int,
    window: int,
    softmax_scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Causal attention of one request's ``L`` new tokens over its cache: softmax(q k^T * scale) v, bf16 [L, 16, 64].

    ``q`` [L, 16, 64] e4m3; ``k_cache`` / ``v_cache`` [rows, 2, 64] e4m3; ``cache_len`` int32 [1] on the device (keys
    including the new tokens); ``max_cache_len`` a host bound; ``window`` keys per query including itself, 0: full.
    """
    num_tokens = q.shape[0]
    keys = min(max_cache_len, window - 1 + num_tokens) if window else max_cache_len
    ntk = max(1, -(-keys // KEY_TILE))
    nsplit = attention_splits(num_tokens, keys, _num_sms(q.device.index))
    dev = q.device
    kt = torch.empty(NUM_KV_HEADS * ntk * TILE_K_BYTES, dtype=torch.uint8, device=dev)
    vt = torch.empty(NUM_KV_HEADS * ntk * TILE_V_BYTES, dtype=torch.uint8, device=dev)
    ws = torch.empty(
        nsplit * num_tokens * NUM_Q_HEADS * 66 if nsplit > 1 else 1,
        dtype=torch.float32,
        device=dev,
    )
    if out is None:
        out = torch.empty(
            (num_tokens, NUM_Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev
        )
    _jit_module().run(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_len,
        kt,
        vt,
        ws,
        out,
        page_size,
        window,
        ntk,
        nsplit,
        window == 0,
        softmax_scale * _LOG2E,
        1.0,
    )
    return out
