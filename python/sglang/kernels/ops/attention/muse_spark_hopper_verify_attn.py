"""Muse Spark target-verify attention on Hopper (``hopper_verify_attn.cuh``, which states its precision: FA3's FP8 path).

One launch per layer for the whole verify batch, replayable in a CUDA graph. ``use_for`` gives it the calls where it
beats FA3 on H200 (full-attention layers, 8-token blocks, USE_MIN_BATCH requests or more); FA3 keeps the rest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.muse_spark_hopper_prefill_attn import (
    _LOG2E,
    HEAD_DIM,
    KEY_TILE,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    _num_sms,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TOKENS = 8
MAX_BATCH = 64
USE_MIN_BATCH = 14
CTAS_PER_SM = 2
MIN_TILES = 4
_PARTIAL_FLOATS = 64 * 66


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_hopper_verify_attn",
        cuda_files=["muse_spark/hopper_verify_attn.cuh"],
        cuda_wrappers=[("run", "MuseSparkHopperVerifyAttn::run")],
    )


def use_for(batch: int, window: int) -> bool:
    """Whether a verify batch of ``batch`` requests on a layer with ``window`` (0: full) takes this kernel."""
    return window == 0 and USE_MIN_BATCH <= batch <= MAX_BATCH


class HopperVerifyAttention:
    """Verify attention for blocks of TOKENS per request, with its merge workspace (captured graphs hold it)."""

    def __init__(self, device: torch.device | str):
        device = torch.device(device)
        self.tokens = TOKENS
        self.grid_rows = NUM_KV_HEADS * TOKENS // 8
        index = torch.cuda.current_device() if device.index is None else device.index
        self.max_grid = CTAS_PER_SM * _num_sms(index) // self.grid_rows
        self.workspace = torch.empty(
            (self.max_grid + MAX_BATCH) * self.grid_rows * _PARTIAL_FLOATS,
            dtype=torch.float32,
            device=device,
        )
        self.done = torch.zeros(
            (self.max_grid + 2 * MAX_BATCH) * self.grid_rows,
            dtype=torch.int32,
            device=device,
        )
        _jit_module()

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_len: torch.Tensor,
        window: int,
        softmax_scale: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Causal attention of every request's last ``tokens`` positions over its cache, bf16 [B * tokens, 16, 64].

        ``q`` [B * tokens, 16, 64] e4m3; ``k_cache`` / ``v_cache`` [rows, 2, 64] e4m3; ``page_table`` int32 [B, pages];
        ``cache_len`` int32 [B] on the device (keys including the verify tokens); ``window`` as the prefill kernel's.
        """
        batch, pages = page_table.shape
        keys = min(pages, window - 1 + self.tokens) if window else pages
        grid = min(self.max_grid, batch * -(-keys // KEY_TILE) // MIN_TILES)
        if out is None:
            out = torch.empty(
                (q.shape[0], NUM_Q_HEADS, HEAD_DIM),
                dtype=torch.bfloat16,
                device=q.device,
            )
        _jit_module().run(
            q,
            k_cache,
            v_cache,
            page_table,
            cache_len,
            self.workspace,
            self.done,
            out,
            self.tokens,
            window,
            max(1, grid),
            MIN_TILES,
            softmax_scale * _LOG2E,
        )
        return out
