"""Fused MuseSpark decode / verify attention over SGLang's paged FP8 KV cache.

One CUDA launch per layer and step replaces the per-head QK RMSNorm (with
RoPE), the FP8 cache write, FA3's split-KV attention and the gated output
RMSNorm. Numerics follow that stock path: q and k are rounded to BF16 after the
norm and after RoPE, queries are rounded to e4m3 as FA3's FP8 path does, and the
attention output is rounded to BF16 before the gated norm.

q_len 1 builds on sm_80+; q_len 8 (speculative verify blocks) needs sm_90a.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
# The kernel hard-codes the per-head RMSNorm epsilon of q, k and the output.
RMS_EPS = 1e-5
MAX_BATCH = 512
# Split-merge workspace rows (request x KV pair x copy x token x head); arbitrary,
# covers 128 requests of 8-token blocks. Larger plans fall back to stock.
_WORKSPACE_ROWS = 1 << 16
# The kernel keeps its split counters at fixed offsets up to 32768.
_COUNTER_SLOTS = 1 << 15
_LOG2E = math.log2(math.e)


@cache_once
def _jit_module(hopper: bool) -> Module:
    return load_jit(
        "muse_spark_decode_attention",
        "sm90" if hopper else "generic",
        cuda_files=["attention/muse_spark_decode/attention.cuh"],
        cuda_wrappers=[("muse_spark_decode_attention", "muse_spark_decode_attention")],
    )


@cache_once
def _workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Zero on entry and left zero by every launch, so all layers share one copy.
    return (
        torch.zeros(_WORKSPACE_ROWS * HEAD_DIM, dtype=torch.float32, device=device),
        torch.zeros(_WORKSPACE_ROWS, dtype=torch.float32, device=device),
        torch.zeros(
            max(_WORKSPACE_ROWS, _COUNTER_SLOTS), dtype=torch.int32, device=device
        ),
    )


def _plan(
    *, batch: int, kv_pairs: int, q_len: int, window: int, max_keys: int, num_sms: int
) -> tuple[int, int, int]:
    """``(n_splits, flat, workspace_copies)``; constants measured on H200."""
    target = 2 * num_sms
    if not window and batch > 1:
        # Full layers, several requests: equal key shares of all requests, two CTAs per SM.
        return max(1, target // kv_pairs), 1, 1
    keys = min(window + q_len - 1, max_keys) if window else max_keys
    tiles = max(1, (keys + 63) // 64)
    reqs = batch * kv_pairs
    if not window:
        # One long request: split-KV over two CTAs per SM, several workspace
        # copies to spread the merge atomics.
        if q_len == 8:
            n = max(1, min(tiles, (target * 21 // 22) // reqs))
            return n, 0, min(n, 8)
        n = max(1, min(tiles, target // reqs))
        return n, 0, min(n, 4)
    return max(1, min(tiles, target // reqs)), 0, 1


class MuseSparkDecodeAttention:
    """The fused op for one attention layer; ``__call__`` returns None to fall back."""

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        scaling: float,
        sliding_window: int,
        device: torch.device,
    ):
        major, _ = torch.cuda.get_device_capability(device)
        self._q_lens = (1, 8) if major == 9 else (1,)
        self._module = _jit_module(major == 9)
        self._num_q_heads = num_q_heads
        self._num_kv_heads = num_kv_heads
        # As FA3 forms it: the fp32 softmax scale times log2(e).
        self._scale_log2 = torch.tensor(scaling, dtype=torch.float32).item() * _LOG2E
        # RadixAttention's window excludes the query token; the kernel's includes it.
        self._window = sliding_window + 1 if sliding_window >= 0 else 0
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._workspace = _workspace(device)
        self._kv_scale = torch.ones(2, dtype=torch.float32, device=device)

    @staticmethod
    def supported(
        *, num_q_heads: int, num_kv_heads: int, head_dim: int, eps: float
    ) -> bool:
        return (
            head_dim == HEAD_DIM
            and eps == RMS_EPS
            and num_q_heads == 8 * num_kv_heads
            and num_kv_heads % 2 == 0
            and num_kv_heads & (num_kv_heads - 1) == 0
            and torch.cuda.get_device_capability()[0] >= 9
        )

    def __call__(
        self,
        qkv: torch.Tensor,
        *,
        q_len: int,
        cache_seqlens: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        page_size: int,
        cos_sin_cache: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Attention output ``[tokens, num_q_heads * 64]`` bf16, already
        normed and gated; writes the new k / v into the caches.

        ``cache_seqlens`` counts each request's cached tokens plus ``q_len``.
        """
        batch = cache_seqlens.shape[0]
        kv_pairs = self._num_kv_heads // 2
        n_splits, flat, copies = _plan(
            batch=batch,
            kv_pairs=kv_pairs,
            q_len=q_len,
            window=self._window,
            max_keys=page_table.shape[1] * page_size,
            num_sms=self._num_sms,
        )
        if not self._eligible(
            qkv=qkv,
            q_len=q_len,
            batch=batch,
            rows=batch * kv_pairs * copies * q_len * 16,
            cache_seqlens=cache_seqlens,
            positions=positions,
            cache_loc=cache_loc,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            page_size=page_size,
            cos_sin_cache=cos_sin_cache,
        ):
            return None
        out = qkv.new_empty((qkv.shape[0], self._num_q_heads * HEAD_DIM))
        ws_acc, ws_l, ws_cnt = self._workspace
        self._module.muse_spark_decode_attention(
            qkv,
            cache_seqlens,
            positions,
            cache_loc,
            k_cache.view(torch.uint8),
            v_cache.view(torch.uint8),
            page_table,
            cos_sin_cache,
            self._kv_scale,
            out,
            ws_acc,
            ws_l,
            ws_cnt,
            q_len,
            self._num_q_heads,
            self._num_kv_heads,
            page_size,
            self._window,
            n_splits,
            flat,
            copies,
            self._scale_log2,
        )
        return out

    def _eligible(
        self,
        *,
        qkv: torch.Tensor,
        q_len: int,
        batch: int,
        rows: int,
        cache_seqlens: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        page_size: int,
        cos_sin_cache: Optional[torch.Tensor],
    ) -> bool:
        """The launcher's host checks, mirrored so a miss takes the stock path."""
        tokens = batch * q_len
        row_bytes = self._num_kv_heads * HEAD_DIM
        cache_rows = k_cache.numel() // row_bytes
        qkv_width = (2 * self._num_q_heads + 2 * self._num_kv_heads) * HEAD_DIM
        return (
            q_len in self._q_lens
            and 0 < batch <= MAX_BATCH
            and rows <= _WORKSPACE_ROWS
            and page_size > 0
            and page_size & (page_size - 1) == 0
            and qkv.dtype == torch.bfloat16
            and qkv.dim() == 2
            and qkv.shape[0] == tokens
            and qkv.shape[1] >= qkv_width
            and qkv.stride(1) == 1
            and qkv.numel() < (1 << 31)
            and cache_seqlens.dtype == torch.int32
            and cache_seqlens.is_contiguous()
            and cache_loc.dtype == torch.int64
            and cache_loc.is_contiguous()
            and cache_loc.shape[0] >= tokens
            and page_table.dtype == torch.int32
            and page_table.dim() == 2
            and page_table.shape[0] == batch
            and page_table.is_contiguous()
            and page_table.numel() < (1 << 31)
            and k_cache.dtype == torch.float8_e4m3fn
            and v_cache.dtype == torch.float8_e4m3fn
            # Slot-major rows only; an HND pool is head-major (see paged_kv_view).
            and k_cache.dim() <= 3
            and v_cache.dim() <= 3
            and k_cache.is_contiguous()
            and v_cache.is_contiguous()
            and k_cache.numel() == v_cache.numel()
            and k_cache.numel() == cache_rows * row_bytes
            and cache_rows < (1 << 31)
            and (
                cos_sin_cache is None
                or (
                    cos_sin_cache.dtype == torch.float32
                    and cos_sin_cache.dim() == 2
                    and cos_sin_cache.shape[1] == HEAD_DIM
                    and cos_sin_cache.is_contiguous()
                    and positions.dtype == torch.int64
                    and positions.is_contiguous()
                    and positions.shape[0] >= tokens
                )
            )
        )
