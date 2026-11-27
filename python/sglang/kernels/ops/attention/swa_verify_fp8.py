"""Sliding-window attention for speculative verify blocks over a paged FP8 KV cache.

The kernels are in ``jit/csrc/attention/swa_verify_fp8.cuh``. A verify block's
tokens share one key window, so a single pass over it serves every query of a KV
head. ``SwaVerifyQualifier`` decides per process whether the kernel replaces the
caller's attention: it has to reproduce the caller's reference on synthetic
blocks and be faster at the batch sizes it will serve.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# Must match swa_verify_fp8.cuh.
HEAD_DIM = 64
QUERY_LEN = 8
GROUP = 8
_SPLITS = 16
_ROWS = QUERY_LEN * GROUP
_PARTIAL = HEAD_DIM + 2
MAX_WINDOW = _SPLITS * 9 * 16 - QUERY_LEN

# Relative L2 bounds against the reference, which may hold its probabilities
# in FP8: loose on few-key blocks, where one probability carries the output.
_SHORT_TOLERANCE = 1e-1
_FULL_TOLERANCE = 3e-2
# Arbitrary margin over the reference's time.
_SPEEDUP_MARGIN = 0.95
_TIMED_REQUESTS = (1, 4, 16, 32)
_TIMING_REPEATS = 20

# (q, page_table, seq_lens, window) -> [tokens, q_heads, head_dim]
ReferenceFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor]


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "swa_verify_fp8",
        cuda_files=["attention/swa_verify_fp8.cuh"],
        cuda_wrappers=[("swa_verify_fp8_attention", "swa_verify_fp8_attention")],
    )


@cache_once
def _e4m3_bf16_bits(device: torch.device) -> torch.Tensor:
    codes = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
    values = codes.view(torch.float8_e4m3fn).to(torch.bfloat16)
    return (values.view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()


def swa_verify_fp8_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    window: int,
    scale: float,
) -> torch.Tensor:
    """``q`` E4M3 ``[requests * 8, q_heads, 64]``; ``k_cache`` / ``v_cache`` E4M3
    ``[slots, kv_heads, 64]``; ``page_table`` int32 ``[requests, width]`` maps key
    positions to slots; ``seq_lens`` int32 ``[requests]`` counts keys with the
    block. Token ``j`` of a request sits at ``seq_len - 8 + j`` and attends
    itself and the ``window`` keys before it. Returns BF16 like ``q``."""
    requests, kv_heads = seq_lens.shape[0], k_cache.shape[1]
    partial = torch.empty(
        (requests, kv_heads, _SPLITS, _ROWS, _PARTIAL),
        dtype=torch.float32,
        device=q.device,
    )
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    _jit_module().swa_verify_fp8_attention(
        q.view(torch.uint8),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        page_table,
        seq_lens,
        _e4m3_bf16_bits(q.device),
        partial,
        out,
        int(window),
        float(scale),
    )
    return out


def _relative_error(output: torch.Tensor, reference: torch.Tensor) -> float:
    output, reference = output.float(), reference.float()
    return ((output - reference).norm() / reference.norm().clamp_min(1e-30)).item()


def _seconds(fn: Callable[[], torch.Tensor]) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(_TIMING_REPEATS):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / _TIMING_REPEATS


class SwaVerifyQualifier:
    """Whether, and from how many requests, the kernel replaces the reference."""

    def __init__(self) -> None:
        self.qualified = False
        # Smallest batch from which the kernel won every timed size.
        self.min_requests: Optional[int] = None

    def accepts(self, requests: int) -> bool:
        return self.min_requests is not None and requests >= self.min_requests

    def qualify(
        self,
        reference: ReferenceFn,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        q_heads: int,
        window: int,
        scale: float,
    ) -> None:
        """Compare on synthetic blocks written into a few cache slots, which are
        restored afterwards. Needs an eager region: it reads results back."""
        if self.qualified:
            return
        self.qualified = True
        num_keys = window + 2 * QUERY_LEN
        if k_cache.shape[0] < num_keys + 2:
            return
        # Slot 0 is the pool's padding slot.
        rows = slice(1, num_keys + 1)
        saved = k_cache[rows].clone(), v_cache[rows].clone()
        try:
            self.min_requests = self._compare(
                reference, k_cache, v_cache, rows, num_keys, q_heads, window, scale
            )
        except Exception:
            logger.exception("Sliding-window verify attention kernel unavailable.")
        finally:
            k_cache[rows] = saved[0]
            v_cache[rows] = saved[1]

    def _compare(
        self,
        reference: ReferenceFn,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        rows: slice,
        num_keys: int,
        q_heads: int,
        window: int,
        scale: float,
    ) -> Optional[int]:
        device = k_cache.device
        shape = k_cache[rows].shape
        k_cache[rows] = torch.randn(shape, device=device).to(k_cache.dtype)
        v_cache[rows] = torch.randn(shape, device=device).to(v_cache.dtype)

        def inputs(seq_lens: list[int]):
            requests = len(seq_lens)
            q = 0.4 * torch.randn(
                (requests * QUERY_LEN, q_heads, HEAD_DIM), device=device
            )
            table = torch.arange(1, num_keys + 1, dtype=torch.int32, device=device)
            return (
                q.to(k_cache.dtype),
                table.repeat(requests, 1).contiguous(),
                torch.tensor(seq_lens, dtype=torch.int32, device=device),
            )

        def kernel(q, table, lens, block_window):
            return swa_verify_fp8_attention(
                q, k_cache, v_cache, table, lens, window=block_window, scale=scale
            )

        # A short window makes the block's first and last keys carry the output.
        short_window = 5
        cases = (
            (short_window, [8, 9, 13, 40], _SHORT_TOLERANCE),
            (window, [num_keys, num_keys - 3, window // 2, 8], _FULL_TOLERANCE),
        )
        for block_window, seq_lens, tolerance in cases:
            q, table, lens = inputs(seq_lens)
            expected = reference(q, table, lens, block_window)
            output = kernel(q, table, lens, block_window)
            error = _relative_error(output, expected)
            if expected.dtype != output.dtype or not error <= tolerance:
                logger.info(
                    "Sliding-window verify attention kernel disabled: relative "
                    "error %.3e at window %d (bound %.1e), reference dtype %s.",
                    error,
                    block_window,
                    tolerance,
                    expected.dtype,
                )
                return None

        min_requests = None
        timings = []
        for requests in _TIMED_REQUESTS:
            q, table, lens = inputs([num_keys] * requests)
            reference_s = _seconds(lambda: reference(q, table, lens, window))
            kernel_s = _seconds(lambda: kernel(q, table, lens, window))
            timings.append(f"{requests}: {kernel_s * 1e6:.1f}/{reference_s * 1e6:.1f}")
            if kernel_s <= _SPEEDUP_MARGIN * reference_s:
                if min_requests is None:
                    min_requests = requests
            else:
                min_requests = None
        logger.info(
            "Sliding-window verify attention kernel vs reference, us per call "
            "by requests (%s): %s.",
            ", ".join(timings),
            "disabled"
            if min_requests is None
            else f"enabled from {min_requests} requests",
        )
        return min_requests
