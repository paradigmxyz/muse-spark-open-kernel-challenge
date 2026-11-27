# Derived in part from muse_attention_decode.py of https://github.com/vjeux/okc-2026, commit
# f35a41e (Apache-2.0); modified for SGLang. See the notice in
# muse_spark/verify_attention.cuh.
"""Attention of a Muse Spark speculative verify block over the paged FP8 KV cache.

The kernel (``muse_spark/verify_attention.cuh``) runs in place of
``flash_attn_with_kvcache`` (FlashAttention 3) on SM90 for target verify, 8 tokens per
request, at the token counts the caller picks; FlashAttention runs every other shape.
Its inputs are FlashAttention's: the E4M3 queries, the E4M3 KV cache with the block's
K and V already stored, the page table and the key counts. Its output is BF16.

Operand types, beside FlashAttention 3's forward for an FP8 cache
(sgl-attn ``hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp``):

    step      FlashAttention 3                      this kernel
    Q K^T     E4M3 x E4M3, FP32 accumulate          E4M3 x E4M3, FP32 accumulate
    softmax   FP32, exp2f                           FP32, exp2f
    P V       P converted to E4M3, V in E4M3        P converted to FP16, V converted
              (``make_tensor_like<Element>``,       from its E4M3 bytes to FP16,
              ``convert_type_out``), FP32           FP32 accumulate
              accumulate
    output    BF16                                  BF16

FlashAttention feeds P V with P in E4M3 (4 significant bits); this kernel feeds it with
P in FP16 (11 significant bits).

Each CTA takes a share of the keys; the shares' FP32 partial sums of a row are added in
FP32 and a second kernel divides them by the row's FP32 sum of P.

``startup_check`` runs this kernel, FlashAttention and FP32 torch attention on the same
inputs and keeps the kernel only where its result is at least as close to the FP32
result as FlashAttention's.

Memory: one FP32 workspace per GPU (1 MB), zero between launches: a GPU's verify
forwards do not overlap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The shapes the kernel is built for (mirrors of verify_attention.cuh, whose launcher
# checks them).
BLOCK_TOKENS = 8
QUERY_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 64
# One warp of each CTA lays the requests' key ranges end to end, a request per lane.
_WARP_LANES = 32
MAX_BATCH = _WARP_LANES
MAX_TOKENS = MAX_BATCH * BLOCK_TOKENS
_TILE_KEYS = 64
_ROW_BYTES = KV_HEADS * HEAD_DIM
_MAX_ROWS = MAX_TOKENS * QUERY_HEADS
# The shares of a sliding layer's keys a CTA can take, in tiles.
_SHARE_TILES = (1, 3, 5)

# The output is BF16, 8 significant bits: rounding to it moves a value by at most 2^-8
# of itself. The self-test also fails a kernel whose distance from the FP32 result is
# more than twice that.
_BF16_ROUNDING = 2.0**-8
# Cached keys before the block, per request, in the check: around a 64-key tile and the
# sliding window.
_CHECK_LENGTHS = (0, 5, 63, 64, 65, 500, 2040, 2047, 2048, 2049, 2500)
_CHECK_SOFTMAX_SCALE = 0.5

_WORKSPACES: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=["muse_spark/verify_attention.cuh"],
        cuda_wrappers=[("run", "muse_spark_verify_attention")],
    )


def _workspace(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device not in _WORKSPACES:
        _WORKSPACES[device] = (
            torch.zeros(_MAX_ROWS * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(_MAX_ROWS, dtype=torch.float32, device=device),
        )
    return _WORKSPACES[device]


def allocate(device: torch.device) -> None:
    """Compile the kernel and make ``device``'s workspace.

    Runs at startup: a first compile or allocation inside a forward pass could trip
    the watchdog, and a CUDA graph must not capture the allocation.
    """
    _jit_module()
    _workspace(device)


@cache_once
def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def min_share_keys(batch_size: int, window: int, sm_count: int) -> int:
    """Keys per CTA on a sliding layer, and the fewest on a full one.

    A sliding layer's grid is (splits, requests), a split being one CTA's share of the
    ``window + BLOCK_TOKENS - 1`` keys a block sees. The share is the smallest of
    ``_SHARE_TILES`` whose grid has at most one CTA per SM, else the largest.
    """
    if not window:
        return _TILE_KEYS
    keys = window + BLOCK_TOKENS - 1
    for tiles in _SHARE_TILES:
        share = tiles * _TILE_KEYS
        if batch_size * -(-keys // share) <= sm_count:
            break
    return share


def supported_cache(cache: torch.Tensor) -> bool:
    """A paged FP8 view at page size 1 whose slots are contiguous rows of both KV heads."""
    return (
        cache.dtype == torch.float8_e4m3fn
        and cache.shape[1:] == (1, KV_HEADS, HEAD_DIM)
        and cache.stride() == (_ROW_BYTES, _ROW_BYTES, HEAD_DIM, 1)
    )


def verify_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    window: int,
    softmax_scale: float,
) -> torch.Tensor:
    """``[T, 16, 64]`` BF16 attention output of the FP8 ``q``, ``T = 8 * batch``.

    ``window`` counts the keys a token sees, itself included, 0 for all of them.
    ``allocate`` must have run for this GPU.
    """
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    ws_acc, ws_sum = _workspace(q.device)
    _jit_module().run(
        q,
        k_cache.reshape(-1, _ROW_BYTES),
        v_cache.reshape(-1, _ROW_BYTES),
        page_table,
        cache_seqlens,
        out.view(-1, QUERY_HEADS * HEAD_DIM),
        ws_acc,
        ws_sum,
        window,
        softmax_scale,
        min_share_keys(cache_seqlens.shape[0], window, _sm_count(q.device)),
    )
    return out


def flash_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    window: int,
    softmax_scale: float,
    num_splits: int = 0,
) -> torch.Tensor:
    """FlashAttention 3 on ``verify_attention``'s inputs, called as the FlashAttention
    backend calls it for target verify over an FP8 cache."""
    batch = cache_seqlens.shape[0]
    block_bounds = BLOCK_TOKENS * torch.arange(
        batch + 1, dtype=torch.int32, device=q.device
    )
    key_bounds = torch.nn.functional.pad(
        torch.cumsum(cache_seqlens, dim=0, dtype=torch.int32), (1, 0)
    )
    out = flash_attn_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=block_bounds,
        cu_seqlens_k_new=key_bounds,
        max_seqlen_q=BLOCK_TOKENS,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        num_splits=num_splits,
        ver=3,
    )
    return out[0] if isinstance(out, tuple) else out


def reference_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    window: int,
    softmax_scale: float,
) -> torch.Tensor:
    """The same attention in FP32 torch on the same FP8 Q, K and V: the startup
    check's reference. Token t of a block sees the positions up to its own, at most
    ``window`` of them."""
    keys = k_cache.reshape(-1, KV_HEADS, HEAD_DIM).float()
    values = v_cache.reshape(-1, KV_HEADS, HEAD_DIM).float()
    queries = q.float().view(-1, BLOCK_TOKENS, KV_HEADS, QUERY_HEADS // KV_HEADS, HEAD_DIM)
    out = torch.empty_like(queries)
    steps = torch.arange(BLOCK_TOKENS, device=q.device)
    for request, num_keys in enumerate(cache_seqlens.tolist()):
        slots = page_table[request, :num_keys].long()
        scores = torch.einsum("thgd,nhd->thgn", queries[request], keys[slots])
        position = torch.arange(num_keys, device=q.device)[None, :]
        own = (num_keys - BLOCK_TOKENS + steps)[:, None]
        hidden = position > own
        if window:
            hidden = hidden | (position <= own - window)
        scores = (scores * softmax_scale).masked_fill(hidden[:, None, None, :], float("-inf"))
        probs = scores.softmax(dim=-1)
        out[request] = torch.einsum("thgn,nhd->thgd", probs, values[slots])
    return out.view(-1, QUERY_HEADS, HEAD_DIM)


def check_case(
    lengths: Tuple[int, ...], window: int, generator: torch.Generator
) -> Dict[str, torch.Tensor]:
    """One startup-check input: requests of ``lengths`` cached keys plus their block,
    at shuffled slots of one FP8 cache (slot 0 unused, as in the pool).

    Q, K and V are drawn as E4M3 bytes: the kernel, FlashAttention and the reference
    read the same values. A request's 8 tokens share one query, and the key at each
    token's own position and at the first position of its window is that query's
    first head of each KV group: the top key of those rows. A mask that is off by one
    position adds or drops one of them and moves those rows by tens of percent.
    """
    device = generator.device
    batch = len(lengths)

    def random_bytes(*shape):
        # E4M3 codes 0x28..0x3F with a random sign bit: magnitudes in [0.25, 2).
        code = torch.randint(0x28, 0x40, shape, generator=generator, device=device)
        sign = torch.randint(0, 2, shape, generator=generator, device=device)
        return (code + 0x80 * sign).to(torch.uint8)

    cache_seqlens = torch.tensor(lengths, dtype=torch.int32, device=device) + BLOCK_TOKENS
    num_slots = 1 + int(cache_seqlens.sum())
    order = 1 + torch.randperm(num_slots - 1, generator=generator, device=device)
    page_table = torch.zeros((batch, int(cache_seqlens.max())), dtype=torch.int32, device=device)
    keys = random_bytes(num_slots, KV_HEADS, HEAD_DIM)
    values = random_bytes(num_slots, KV_HEADS, HEAD_DIM)
    queries = random_bytes(batch, 1, QUERY_HEADS, HEAD_DIM).expand(-1, BLOCK_TOKENS, -1, -1)
    start = 0
    for request, num_keys in enumerate(cache_seqlens.tolist()):
        slots = order[start : start + num_keys]
        start += num_keys
        page_table[request, :num_keys] = slots
        own = num_keys - BLOCK_TOKENS + torch.arange(BLOCK_TOKENS, device=device)
        edges = torch.cat([own, own - window + 1]) if window else own
        edges = edges[edges >= 0]
        keys[slots[edges]] = queries[request, 0, :: QUERY_HEADS // KV_HEADS]
    fp8 = torch.float8_e4m3fn
    return dict(
        q=queries.contiguous().view(-1, QUERY_HEADS, HEAD_DIM).view(fp8),
        k_cache=keys.view(fp8).view(num_slots, 1, KV_HEADS, HEAD_DIM),
        v_cache=values.view(fp8).view(num_slots, 1, KV_HEADS, HEAD_DIM),
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        window=window,
        softmax_scale=_CHECK_SOFTMAX_SCALE,
    )


def _distance(out: torch.Tensor, reference: torch.Tensor) -> float:
    """The largest relative L2 distance of a query head's rows from ``reference``."""
    error = (out.float() - reference).norm(dim=-1).square().sum(dim=0).sqrt()
    scale = reference.norm(dim=-1).square().sum(dim=0).sqrt()
    return float((error / scale).nan_to_num(nan=float("inf")).max())


@torch.no_grad()
def startup_check(
    device: torch.device, window: int, num_splits: int = 0
) -> Tuple[float, float, Optional[str]]:
    """Run the kernel, FlashAttention and FP32 torch attention on the same inputs on
    ``device``: one request and ``MAX_BATCH`` requests, a full layer and, with
    ``window``, a sliding one.

    The kernel passes a case if its distance from the FP32 result is no larger than
    FlashAttention's, and within twice the rounding of the BF16 output. Returns the
    kernel's and FlashAttention's largest distances and, if a case failed, where.
    """
    generator = torch.Generator(device=device).manual_seed(1234)
    worst = worst_flash = 0.0
    cycle = _CHECK_LENGTHS * (MAX_BATCH // len(_CHECK_LENGTHS) + 1)
    for lengths in ((_CHECK_LENGTHS[-1],), cycle[:MAX_BATCH]):
        for case_window in (0, window) if window else (0,):
            case = check_case(lengths, case_window, generator)
            reference = reference_attention(**case)
            distance = _distance(verify_attention(**case), reference)
            flash = _distance(flash_attention(num_splits=num_splits, **case), reference)
            worst, worst_flash = max(worst, distance), max(worst_flash, flash)
            if not (distance <= flash and distance <= 2 * _BF16_ROUNDING):
                return worst, worst_flash, (
                    f"{distance:.4f} relative L2 from FP32 attention, FlashAttention "
                    f"{flash:.4f}, at {len(lengths)} requests, window {case_window}"
                )
    return worst, worst_flash, None
