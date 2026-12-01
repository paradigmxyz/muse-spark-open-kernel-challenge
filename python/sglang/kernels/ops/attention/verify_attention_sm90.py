"""Speculative-verify attention on Hopper (SM90): 8 query tokens per request over an FP8 paged KV cache.

A drop-in for the FA3 call the FlashAttention backend makes on target-verify steps when every request
verifies 8 tokens, each KV head serves 8 query heads, ``head_dim`` is 64 and the cache is FP8 E4M3 with
unit scales. Numerics follow FA3's FP8 forward (see ``verify_attention_sm90.cuh``).

* sliding-window layers: one launch; a cluster of 4-16 CTAs per (request, KV head) merges its partials
  through distributed shared memory.
* full layers: equal-size key chunks over a fixed number of split slots, planned on the device from
  ``cache_seqlens`` (CUDA-graph safe for any context length), then a combine kernel.

Launch geometry depends only on the batch size, never on sequence lengths.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Union

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

Q_LEN = 8
GROUP = 8
HEAD_DIM = 64
# Full layers: the device plan never cuts a request into chunks shorter than this (keys).
MIN_CHUNK = 320
# Full layers: split slots per KV head = CTAS_PER_SM * SMs / KV heads (one wave of the 4-CTA/SM kernel).
CTAS_PER_SM = 4


@cache_once
def _jit_module() -> Module:
    pdl = is_arch_support_pdl()
    return load_jit(
        "verify_attention_sm90",
        str(pdl),
        cuda_files=["attention/verify_attention_sm90.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::verify_attention::VerifyAttentionKernel<{str(pdl).lower()}>::run"),
            (
                "sliding_max_clusters",
                f"sglang::verify_attention::VerifyAttentionKernel<{str(pdl).lower()}>::sliding_max_clusters",
            ),
        ],
    )


def is_supported_device(device: Union[str, torch.device]) -> bool:
    device = torch.device(device)
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] == 9
    )


def is_supported_layer(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    kv_dtype: torch.dtype,
) -> bool:
    return (
        head_dim == HEAD_DIM
        and num_kv_heads > 0
        and num_q_heads == GROUP * num_kv_heads
        and kv_dtype == torch.float8_e4m3fn
        and page_size > 0
        and page_size & (page_size - 1) == 0
    )


class VerifyAttentionSM90:
    """Owns the split workspace (fixed address, so CUDA graphs can replay it) and the launch geometry."""

    def __init__(
        self,
        num_kv_heads: int,
        max_batch_size: int,
        device: Union[str, torch.device],
    ):
        device = torch.device(device)
        self.num_kv_heads = num_kv_heads
        self.device = device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.max_batch_size = max_batch_size
        # Split slots per KV head for full layers; the plan needs more slots than requests.
        self.slots = max(CTAS_PER_SM * sms // num_kv_heads, 2 * max_batch_size)
        self.o_part = torch.empty(
            (self.slots, num_kv_heads, Q_LEN * GROUP, HEAD_DIM), dtype=torch.float32, device=device
        )
        self.lse_part = torch.empty(
            (self.slots, num_kv_heads, Q_LEN * GROUP), dtype=torch.float32, device=device
        )
        self.req_slots = torch.empty(max_batch_size, dtype=torch.int32, device=device)
        self._max_clusters: dict[int, int] = {}

    def prepare(self) -> None:
        """Build the module and query cluster occupancy before any CUDA graph capture."""
        self._split_for(self.max_batch_size)

    def _split_for(self, batch_size: int) -> int:
        """Largest sliding cluster (16, 8, 4) whose clusters for the whole batch are co-resident."""
        for split in (16, 8):
            if split not in self._max_clusters:
                self._max_clusters[split] = _jit_module().sliding_max_clusters(split)
            if self._max_clusters[split] >= batch_size * self.num_kv_heads:
                return split
        return 4

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        *,
        page_size: int,
        window_left: int,
        softmax_scale: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Causal attention of ``q`` [B * 8, HQ, 64] (E4M3) against the paged cache.

        :param k_cache: ``[num_pages, page_size, HKV, 64]`` E4M3 (any view whose rows are cache slots).
        :param page_table: ``[B, W]`` int32 pages of each request.
        :param cache_seqlens: ``[B]`` int32 keys per request, the 8 verify tokens included (already in the cache).
        :param window_left: a query at position p attends keys [p - window_left, p]; < 0 for full attention.
        :return: ``[B * 8, HQ, 64]`` bfloat16.
        """
        num_tokens, num_q_heads, _ = q.shape
        batch_size = cache_seqlens.shape[0]
        assert num_tokens == batch_size * Q_LEN
        assert batch_size <= self.max_batch_size
        if out is None:
            out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        row = self.num_kv_heads * HEAD_DIM
        k_rows = k_cache.view(-1, row)
        v_rows = v_cache.view(-1, row)
        scale_log2 = softmax_scale * math.log2(math.e)
        if window_left >= 0:
            split = self._split_for(batch_size)
        else:
            split = self.slots
        _jit_module().run(
            q,
            k_rows,
            v_rows,
            page_table,
            cache_seqlens,
            out,
            self.o_part,
            self.lse_part,
            self.req_slots,
            page_size,
            window_left,
            split,
            MIN_CHUNK,
            scale_log2,
            1.0,
        )
        return out
