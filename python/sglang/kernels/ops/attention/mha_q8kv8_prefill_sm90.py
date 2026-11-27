"""Paged prefill attention for an FP8 E4M3 query over an FP8 E4M3 KV cache on Hopper.

A stream-K FP8 flash-attention kernel for the extend (prefill) step of
full-attention layers with head_dim 64, 8 query heads per KV head and 2 KV
heads per rank, such as Muse Spark's under TP8. It takes the FP8 query
FlashAttention-3 would take, reads the keys and values from the paged cache
after the backend's own store, and writes O / l in BF16, so the attention
backend can swap it in for ``flash_attn_with_kvcache`` with no change to the
rest of the layer.

Scores, the running max, the row sum and the accumulators are FP32 as in FA3;
P enters the P V product as E4M3 as in FA3's FP8 path.
"""

from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
QUERY_HEADS_PER_KV_HEAD = 8
# KV heads per rank: the kernel's stream-K split and its tables are laid out for 2.
NUM_KV_HEADS = 2
# Requests per launch. Bounds the scratch: the partial slots cost 14.6 MB per
# request on 132 SMs and the packed K/V tiles 16 KB per request, KV head and
# 128 keys of context (21 MB per request at 80K tokens). Arbitrary beyond that.
MAX_REQS_PER_LAUNCH = 4
# Cap of the packed-tile scratch: MAX_REQS_PER_LAUNCH requests of 256K tokens at
# 2 KV heads. Arbitrary; a batch that needs more runs in more launches.
MAX_TILE_BYTES = 256 << 20
# Shortest context (prefix + new tokens) the kernel takes; shorter ones stay on
# FA3. Arbitrary, not tuned.
MIN_KV_LEN = 4096

_CUDA_FILES = ["attention/mha_q8kv8_prefill_sm90.cuh"]
_INFO_EXPORTS = (
    "num_ctas",
    "query_blocks",
    "tile_keys",
    "kv_tiles",
    "table_ints",
    "tile_bytes",
    "slot_floats",
)


@cache_once
def _jit_info_module() -> Module:
    # Instantiates no kernel, so it builds in seconds.
    return load_jit(
        "mha_q8kv8_prefill_sm90_info",
        cuda_files=_CUDA_FILES,
        cuda_wrappers=[(name, f"MhaQ8Kv8PrefillSm90::{name}") for name in _INFO_EXPORTS],
    )


@cache_once
def _jit_module(num_kv_heads: int) -> Module:
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("mha_q8kv8_prefill_sm90 needs SM90 (wgmma)")
    args = make_cpp_args(num_kv_heads, is_arch_support_pdl())
    return load_jit(
        "mha_q8kv8_prefill_sm90",
        *args,
        cuda_files=_CUDA_FILES,
        cuda_wrappers=[("run", f"MhaQ8Kv8PrefillSm90::run<{args}>")],
    )


def supports_device(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


class MhaQ8Kv8PrefillSm90:
    """The kernel and its scratch for one device and KV-head count.

    The scratch is allocated here, once, and never grows. It holds
    ``max_reqs_per_launch`` requests of ``max_kv_len`` tokens, the tiles capped at
    ``MAX_TILE_BYTES``, and is shared by every layer and call on the device,
    which must run in stream order. Built before graph capture it comes out of a
    KV pool that is sized after capture (SGLANG_ENABLE_POST_CAPTURE_KV_SIZING,
    Muse Spark's default); otherwise out of the headroom mem_fraction_static leaves.
    """

    HEAD_DIM = HEAD_DIM
    QUERY_HEADS_PER_KV_HEAD = QUERY_HEADS_PER_KV_HEAD
    NUM_KV_HEADS = NUM_KV_HEADS
    MIN_KV_LEN = MIN_KV_LEN

    def __init__(
        self,
        num_kv_heads: int,
        device: torch.device,
        *,
        max_kv_len: Optional[int] = None,
        max_reqs_per_launch: int = MAX_REQS_PER_LAUNCH,
    ):
        if num_kv_heads != NUM_KV_HEADS:
            raise ValueError(
                f"mha_q8kv8_prefill_sm90 covers {NUM_KV_HEADS} KV heads per rank, "
                f"got {num_kv_heads}"
            )
        self.num_kv_heads = num_kv_heads
        self.device = device
        self.max_reqs_per_launch = max_reqs_per_launch
        self._module = _jit_module(num_kv_heads)
        info = self._info = _jit_info_module()
        device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.num_ctas = int(info.num_ctas(device_index))
        tile_bytes = int(info.tile_bytes(1, num_kv_heads, 1))
        # Tiles of one launch, over its requests.
        self._max_tiles = MAX_TILE_BYTES // tile_bytes
        if max_kv_len is not None:
            self._max_tiles = min(
                self._max_tiles, max_reqs_per_launch * int(info.kv_tiles(max_kv_len))
            )
        # Longest cache (prefix + new tokens) of a request that fits the tiles.
        self.max_kv_len = self._max_tiles * int(info.tile_keys())
        max_query_blocks = int(info.query_blocks(self.max_kv_len))
        table_ints = int(
            info.table_ints(max_reqs_per_launch, max_query_blocks, self.num_ctas)
        )
        slot_floats = int(info.slot_floats(max_reqs_per_launch, self.num_ctas))
        self._tables = torch.empty((table_ints,), dtype=torch.int32, device=device)
        self._tiles = torch.empty(
            (self._max_tiles * tile_bytes,), dtype=torch.uint8, device=device
        )
        self._slots = torch.empty((slot_floats,), dtype=torch.float32, device=device)

    def forward(
        self,
        q8: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        out: torch.Tensor,
        *,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float,
        page_size: int = 1,
    ) -> torch.Tensor:
        """Causal attention of every request's queries over its cache."""
        num_reqs = cache_seqlens.shape[0]
        if num_reqs == 0 or max_seqlen_q == 0 or max_seqlen_k == 0:
            return out
        if max_seqlen_k > self.max_kv_len:
            raise ValueError(
                f"max_seqlen_k {max_seqlen_k} is beyond the scratch "
                f"({self.max_kv_len} tokens)"
            )
        q8_u8 = q8.view(torch.uint8) if q8.dtype != torch.uint8 else q8
        k8 = k_cache.view(torch.uint8) if k_cache.dtype != torch.uint8 else k_cache
        v8 = v_cache.view(torch.uint8) if v_cache.dtype != torch.uint8 else v_cache
        k8 = k8.view(k8.shape[0], -1)
        v8 = v8.view(v8.shape[0], -1)
        # A request's queries are among its keys, so the longest cache bounds them too.
        nqb_max = int(self._info.query_blocks(min(max_seqlen_q, max_seqlen_k)))
        nta = int(self._info.kv_tiles(max_seqlen_k))
        reqs = min(self.max_reqs_per_launch, num_reqs, self._max_tiles // nta)
        scale_log2 = log2_softmax_scale(softmax_scale)
        for b0 in range(0, num_reqs, reqs):
            self._module.run(
                q8_u8,
                k8,
                v8,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
                self._tables,
                self._tiles,
                self._slots,
                out,
                b0,
                min(reqs, num_reqs - b0),
                nqb_max,
                nta,
                page_size,
                scale_log2,
            )
        return out


def log2_softmax_scale(scaling: float) -> float:
    """``scaling * log2(e)`` as FA3 forms it: the scale rounded to FP32 first, the product
    in double; the kernel rounds the product to FP32."""
    return struct.unpack("f", struct.pack("f", scaling))[0] * math.log2(math.e)


@cache_once
def device_kernel(
    *, num_kv_heads: int, device: torch.device, max_kv_len: int
) -> MhaQ8Kv8PrefillSm90:
    """One kernel object per device and size: its backends share one scratch."""
    # Sharing is safe while every extend that reaches the kernel is issued on one
    # stream, as the scheduler does; backends on separate streams need their own.
    return MhaQ8Kv8PrefillSm90(num_kv_heads, device, max_kv_len=max_kv_len)


__all__ = [
    "HEAD_DIM",
    "MAX_REQS_PER_LAUNCH",
    "MAX_TILE_BYTES",
    "MIN_KV_LEN",
    "NUM_KV_HEADS",
    "QUERY_HEADS_PER_KV_HEAD",
    "MhaQ8Kv8PrefillSm90",
    "device_kernel",
    "supports_device",
]
