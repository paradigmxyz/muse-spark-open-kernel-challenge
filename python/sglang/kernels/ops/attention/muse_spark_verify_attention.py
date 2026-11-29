"""Muse Spark fused verify attention on Hopper (see csrc/muse_spark/verify_attention.cuh).

One launch per layer for speculative verify (8 query tokens per request) over the
FP8 E4M3 paged KV cache, page size 1; returns the ``o_proj`` input.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

Q_LEN = 8
HEAD_DIM = 64
# Split-merge workspace rows, one per (request, KV pair, merge slot, query row);
# the last CTA of each merge resets its rows, so it stays zero between calls.
# Counter 30022 is the flat kernel's sense word.
_WORKSPACE_ROWS = 1 << 15
# Shared memory that holds the sliding-layer split instances at one CTA per SM,
# by batch x q_len.
_SPLIT_SMEM_PAD = {32: 78848, 128: 118784, 256: 118784}
_FLAT, _SPLIT, _SPLIT_COOP, _CHUNK, _CHUNK_COOP = 0, 1, 3, 5, 7


@cache_once
def _module():
    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=["muse_spark/verify_attention.cuh"],
        cuda_wrappers=[
            ("init", "sglang::muse_verify_attention_init"),
            ("default_smem", "sglang::muse_verify_attention_default_smem"),
            ("run", "sglang::muse_verify_attention_run"),
        ],
    )


class _Device:
    """Per-device state: kernel attributes, occupancies and the merge workspace."""

    def __init__(self, device: torch.device):
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        with torch.cuda.device(device):
            module = _module()
            self.module = module
            self.base_smem = module.default_smem(_SPLIT)
            self.occupancy = {}
            for which in (_FLAT, _SPLIT, _SPLIT_COOP, _CHUNK, _CHUNK_COOP):
                self.occupancy[(which, 0)] = module.init(which, 0)
            for pad in sorted(set(_SPLIT_SMEM_PAD.values())):
                for which in (_SPLIT, _SPLIT_COOP, _CHUNK, _CHUNK_COOP):
                    self.occupancy[(which, pad)] = module.init(which, pad)
        rows = _WORKSPACE_ROWS
        self.ws_acc = torch.zeros(rows * HEAD_DIM, dtype=torch.float32, device=device)
        self.ws_l = torch.zeros(rows, dtype=torch.float32, device=device)
        self.ws_cnt = torch.zeros(rows, dtype=torch.int32, device=device)
        self.one = torch.ones((), dtype=torch.float32, device=device)


_DEVICES: dict = {}


def _device_state(device: torch.device) -> _Device:
    state = _DEVICES.get(device)
    if state is None:
        state = _DEVICES[device] = _Device(device)
    return state


def _plan(batch: int, window: int, max_pages: int, sms: int) -> dict:
    """Grid split for one launch (q_len 8, one KV pair per pair of KV heads)."""
    target = 2 * sms
    if not window and 1 < batch <= 512:
        # Full layers: all keys partitioned over two CTAs per SM.
        return dict(n_splits=target, flat=1, nc=1, coop=1)
    keys_max = min(window + Q_LEN - 1, max_pages) if window else max_pages
    tiles = max(1, (keys_max + 63) // 64)
    if not window:
        n = max(1, min(tiles, (target * 21 // 22) // batch))
        return dict(n_splits=n, flat=0, nc=max(1, min(n, 8)), coop=None)
    if batch == 32:
        return dict(n_splits=4, flat=0, nc=1, coop=1)
    if batch < 16:
        n = max(1, min(tiles, target // batch))
    else:
        n = max(1, min(tiles, (target if batch >= 24 else sms) // batch))
    return dict(n_splits=n, flat=0, nc=1, coop=1)


def muse_spark_verify_attention_supported(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    k_cache: torch.Tensor,
) -> bool:
    return (
        qkv.is_cuda
        and torch.cuda.get_device_capability(qkv.device)[0] == 9
        and qkv.dtype == torch.bfloat16
        and qkv.dim() == 2
        and qkv.is_contiguous()
        and qkv.shape[0] % Q_LEN == 0
        # fits the merge workspace
        and 0 < qkv.shape[0] // Q_LEN * (num_kv_heads // 2) * Q_LEN * 16 <= _WORKSPACE_ROWS
        and head_dim == HEAD_DIM
        and num_q_heads == 8 * num_kv_heads
        and num_kv_heads in (2, 4, 8)
        and qkv.shape[1] >= (2 * num_q_heads + 2 * num_kv_heads) * HEAD_DIM
        and k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        and k_cache.numel() < (1 << 32)
    )


def muse_spark_verify_attention(
    qkv: torch.Tensor,
    seq_lens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    rope_cos_sin: Optional[torch.Tensor],
    *,
    num_q_heads: int,
    num_kv_heads: int,
    window: int,
    softmax_scale: float,
    seq_bias: int = 0,
    out: Optional[torch.Tensor] = None,
    trigger_dependents: bool = False,
) -> torch.Tensor:
    """Fused verify attention.

    qkv: ``[B * 8, >= (2 Hq + 2 Hkv) * 64]`` BF16 rows ``q | k | v | gate``.
    seq_lens: ``[B]`` int32; ``seq_lens[b] - seq_bias`` tokens are cached before
    this step's 8 (e.g. cache lengths including the 8 with ``seq_bias=8``).
    cache_loc: ``[B * 8]`` int64 cache rows of the new tokens. k_cache / v_cache:
    ``[rows, Hkv, 64]`` FP8 E4M3. page_table: ``[B, max_pages]`` int32 cache row of
    every position, the new tokens' included. rope_cos_sin: ``[max_position, 64]``
    FP32 (32 cos then 32 sin, interleaved pairs), None without RoPE. window:
    sliding window in tokens (own token included), 0 for full attention.
    """
    batch = seq_lens.shape[0]
    state = _device_state(qkv.device)
    plan = _plan(batch, window, page_table.shape[1], state.sms)
    pairs = num_kv_heads // 2
    flat = plan["flat"]
    n_splits = plan["n_splits"]
    coop = plan["coop"]
    if coop is None:
        coop = int(n_splits >= 64 and n_splits * batch * pairs <= 2 * state.sms)
    ctas = n_splits * (1 if flat else batch) * pairs
    pad = 0 if flat or not window else _SPLIT_SMEM_PAD.get(batch * Q_LEN, 0)
    if pad <= state.base_smem:  # a pad only ever adds shared memory
        pad = 0
    if flat:
        which = _FLAT
        if coop and batch == 32 and num_kv_heads == 2 and n_splits == 2 * state.sms:
            coop |= 2  # the CTAs of an SM pair split their range unevenly
        if coop and ctas > state.occupancy[(_FLAT, 0)] * state.sms:
            coop = 0
    else:
        keys_max = min(window + Q_LEN - 1, page_table.shape[1]) if window else page_table.shape[1]
        chunked = n_splits * 64 >= keys_max
        which = (_CHUNK_COOP if coop else _CHUNK) if chunked else (_SPLIT_COOP if coop else _SPLIT)
        # Cooperative splits spin on each other: every CTA must be resident.
        if coop and ctas > state.occupancy[(which, pad)] * state.sms:
            coop = 0
            which = _CHUNK if chunked else _SPLIT
    if out is None:
        out = torch.empty(
            (qkv.shape[0], num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
        )
    state.module.run(
        qkv,
        seq_lens,
        cache_loc,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        page_table,
        state.one,
        state.one,
        rope_cos_sin if rope_cos_sin is not None else state.ws_l[:64],
        out,
        state.ws_acc,
        state.ws_l,
        state.ws_cnt,
        num_q_heads,
        num_kv_heads,
        window,
        1 if rope_cos_sin is not None else 0,
        n_splits,
        flat,
        plan["nc"],
        coop,
        which,
        pad,
        seq_bias,
        softmax_scale * math.log2(math.e),
        int(trigger_dependents),
    )
    return out
