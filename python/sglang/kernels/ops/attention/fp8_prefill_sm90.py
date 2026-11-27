"""Causal FP8 prefill attention over a paged FP8 KV cache on SM90; see ``fp8_prefill_sm90.cuh``."""

import math

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _jit_module():
    return load_jit(
        "fp8_prefill_sm90",
        cuda_files=["attention/fp8_prefill_sm90.cuh"],
        cuda_wrappers=[("run", "Fp8PrefillSm90::run")],
        extra_dependencies=["cutlass"],
    )


def fp8_prefill_sm90_load() -> None:
    """Compile and load the kernels; must run before graph capture."""
    _jit_module()


def fp8_prefill_sm90_scratch(
    *, max_keys: int, max_seqs: int, device: torch.device
) -> torch.Tensor:
    """Scratch of a call over up to ``max_seqs`` sequences of ``max_keys`` keys in all."""
    # 26624: kTileBytes of fp8_prefill_sm90.cuh.
    return torch.empty(
        (max_keys // 128 + max_seqs, 2, 26624), dtype=torch.uint8, device=device
    )


def fp8_prefill_sm90(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    scratch: torch.Tensor,
    out: torch.Tensor,
    *,
    softmax_scale: float,
) -> torch.Tensor:
    """``out[T, 16, 64]`` bf16 = causal attention of the e4m3 ``q[T, 16, 64]``: the new tokens of B sequences in
    order, rows ``cu_seqlens_q[b]:cu_seqlens_q[b + 1]`` being the last keys of sequence b's ``cache_seqlens[b]``,
    over the page-size-1 e4m3 caches ``[slots, 1, 2, 64]`` through ``page_table[B, width]``; lengths and table
    are int32 on the device. Rows from ``cu_seqlens_q[B]`` on are neither read nor written."""
    _jit_module().run(
        q.view(torch.uint8),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        scratch,
        out,
        softmax_scale * math.log2(math.e),
    )
    return out
