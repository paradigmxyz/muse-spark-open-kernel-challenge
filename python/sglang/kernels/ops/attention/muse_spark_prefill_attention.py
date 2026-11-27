"""FP8 causal prefill attention for Muse Spark's per-rank layout (16 q / 2 kv heads, head dim 64) on sm_90."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_TILE = 128
_TILE_K_BYTES = 8192
_TILE_V_BYTES = 8192
_LOG2E = 1.4426950408889634


@cache_once
def _module(hand: int) -> Module:
    args = make_cpp_args(hand)
    return load_jit(
        "muse_spark_prefill_attention",
        *args,
        cuda_files=["muse_spark/prefill_attention.cuh"],
        cuda_wrappers=[("run", f"muse_spark_prefill_attn::run<{args}>")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def staging_slots(num_reqs: int, total_q: int, seq_lens_sum: int, window: int) -> int:
    """Upper bound on the 128-key tiles (both kv heads) the batch stages."""
    keys = seq_lens_sum if window <= 0 else min(seq_lens_sum, total_q + num_reqs * (window - 1))
    return 2 * ((keys + _TILE - 1) // _TILE + num_reqs)


def muse_spark_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    softmax_scale: float,
    window: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    seq_lens_sum: int,
    out: torch.Tensor,
    hand: int = 8,
    splits: int = 1,
) -> torch.Tensor:
    """Causal attention of fp8 ``q`` [T, 16, 64] over the paged fp8 cache [pages, page, 2, 64] into bf16 ``out``.

    ``cache_seqlens`` include the new tokens; ``window`` keys per query (0: all). ``hand``: exps per thread
    before the next warpgroup's exp2 turn (8 measured best of 8..24 on SM90). ``splits``: key ranges per query
    block, merged in FP32 in split order.
    """
    num_reqs = cache_seqlens.shape[0]
    total_q = q.shape[0]
    page = k_cache.shape[1]
    max_keys = max_seqlen_k if window <= 0 else min(max_seqlen_k, max_seqlen_q + window - 1)
    slots = staging_slots(num_reqs, total_q, seq_lens_sum, window)
    kt = torch.empty((slots, _TILE_K_BYTES), dtype=torch.uint8, device=q.device)
    vt = torch.empty((slots, _TILE_V_BYTES), dtype=torch.uint8, device=q.device)
    rows = k_cache.shape[0] * page
    po = pml = kt  # read only when splits > 1
    if splits > 1:
        po = torch.empty((splits * total_q * 1024,), dtype=torch.float32, device=q.device)
        pml = torch.zeros((splits * total_q * 32,), dtype=torch.float32, device=q.device)
    _module(hand).run(
        q.view(torch.uint8).view(total_q, 16, 64),
        k_cache.view(torch.uint8).view(rows, 2, 64),
        v_cache.view(torch.uint8).view(rows, 2, 64),
        page_table,
        cu_seqlens_q,
        cache_seqlens,
        kt,
        vt,
        out.view(total_q, 16, 64),
        page,
        window,
        max_seqlen_q,
        (max_keys + _TILE - 1) // _TILE,
        softmax_scale * _LOG2E,
        1.0,
        splits,
        po,
        pml,
    )
    return out
