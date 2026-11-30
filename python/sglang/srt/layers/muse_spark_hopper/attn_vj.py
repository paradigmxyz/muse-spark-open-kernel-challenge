"""The verify attention on Hopper (csrc/attn_vj.cu): MuseSpark1xAttention.gated_attention's work in one launch, on
the FA3 backend's verify metadata (page size 1, FP8 cache); None means stock's gated_attention.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch

BLOCK = 8  # query tokens a request (the kernel's only block size)
HEAD_DIM = 64
Q_HEADS = 16  # per rank: 128 query and 16 KV heads over 8 attention-TP ranks
KV_HEADS = 2
WINDOW = 2048  # the sliding layers' window (stock's sliding_window_size is WINDOW - 1)
TILE = 64  # keys a tile
LOG2E = 1.4426950408889634
COOP = 1 << 1  # mode bit: the cooperative merge (dropped if the grid is not resident)
PDL = 1 << 16  # mode bit: launched as a programmatic dependent of the qkv projection
ROWS = 1 << 15  # the workspace's merge rows: requests x copies x BLOCK x Q_HEADS
LOGIT_MAX = 64 * 1.2  # |q . k| under QK-norm (unit RMS over 64 dims), with room for FP8 rounding
MAX_REQUESTS = 4096 // (KV_HEADS // 2)  # the kernel's arrival counters
# Full layers: the per-request grid up to this many requests, then the flat grid (the batch's keys shared evenly)
PER_REQUEST_FULL_MAX = 2
MAX_COPIES = 8  # partial-sum copies a request (fewer atomics on one address)
MAX_SPLITS = 1024  # the launcher's bound on a request's splits

_BUF: list = []
DECLINED: dict = {}  # why calls kept stock's attention, by reason (hooks.status_line)


def _declined(reason: str) -> None:
    DECLINED[reason] = DECLINED.get(reason, 0) + 1
    return None


@dataclass
class AttnInputs:
    k_cache: torch.Tensor  # FP8 [slots, 1, KV_HEADS, HEAD_DIM]
    v_cache: torch.Tensor
    page_table: torch.Tensor  # int32 [B, W] token slots; only [0, cache_seqlens) is valid
    cache_seqlens: torch.Tensor  # int32 [B]: cached + the block's tokens (FA3's convention)
    cache_loc: torch.Tensor  # int64 [T]: the slot each new token's K / V goes to
    window: int  # WINDOW on sliding layers, 0 on full ones
    score_scale: float  # softmax scale x log2(e)
    sliding: bool


def layer_supported(attn: Any) -> bool:
    """Whether attn_vj computes this MuseSpark1xAttention (its shapes, norms, RoPE, window and cache)."""
    inner = getattr(attn, "attn", None)
    rope = getattr(attn, "rotary_emb", None)
    return (
        getattr(attn, "num_heads", 0) == Q_HEADS
        and getattr(attn, "num_kv_heads", 0) == KV_HEADS
        and getattr(attn, "head_dim", 0) == HEAD_DIM
        and getattr(attn, "use_qk_norm", False)
        and getattr(attn, "use_o_gate", False)
        and getattr(attn, "use_o_norm", False)
        and float(getattr(attn, "norm_eps", 0.0)) == 1e-5
        and getattr(inner, "sliding_window_size", None) in (WINDOW - 1, -1, None)
        and (
            rope is None
            or (
                int(getattr(rope, "rotary_dim", 0)) == HEAD_DIM
                and not rope.is_neox_style
                and plain_rope(rope)
            )
        )
        and getattr(inner, "k_scale", None) is None
        and getattr(inner, "v_scale", None) is None
        and not getattr(inner, "logit_cap", 0.0)
        and not getattr(inner, "is_cross_attention", False)
        and getattr(getattr(inner, "attn_type", None), "value", "decoder") == "decoder"
        and getattr(inner, "layer_id", None) == getattr(attn, "layer_idx", None)
        and bounded(attn)
    )


def bounded(attn: Any) -> bool:
    """The layer's softmax scale keeps every logit below the merge's limit (126 in log2 units)."""
    scale = float(getattr(getattr(attn, "attn", None), "scaling", 0.0)) * LOG2E
    return 0.0 < scale * LOGIT_MAX < 126.0


def inv_freq(attn: Any) -> Optional[torch.Tensor]:
    """A sliding layer's RoPE inverse frequencies for the kernel's sincosf, FP32 as RotaryEmbedding's, or None."""
    rope = getattr(attn, "rotary_emb", None)
    if rope is None:
        return None
    exps = (
        torch.arange(
            0, HEAD_DIM, 2, dtype=torch.float, device=rope.cos_sin_cache.device
        )
        / HEAD_DIM
    )
    return (1.0 / (float(rope.base) ** exps)).contiguous()


def plain_rope(rope: Any) -> bool:
    """The cos_sin_cache is plain RoPE, which the kernel recomputes (three rows checked; other RoPE keeps stock's)."""
    cache = getattr(rope, "cos_sin_cache", None)
    if cache is None or cache.dim() != 2 or cache.shape[1] != HEAD_DIM:
        return False
    rows = torch.tensor(
        sorted({1, cache.shape[0] // 2, cache.shape[0] - 1}), device=cache.device
    )
    f = inv_freq(types.SimpleNamespace(rotary_emb=rope))
    angles = rows.float()[:, None] * f[None]
    want = torch.cat((angles.cos(), angles.sin()), dim=-1)
    return bool(torch.allclose(cache[rows].float(), want, rtol=0.0, atol=2e-2))


def plain_route(backend: Any, md: Any, forward_batch: Any) -> bool:
    """Whether FlashAttentionBackend.forward_extend takes the plain route here (each term rules out a branch)."""
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.runtime_context import get_memory

    translator = getattr(backend, "kv_index_translator", None)
    return (
        getattr(backend, "fa_impl_ver", None) == 3
        and not getattr(backend, "use_mla", True)
        and not getattr(backend, "fa_skip_kv_cache", True)
        and not getattr(backend, "kv_cache_is_mxfp8", True)
        and getattr(backend, "kv_cache_dtype_str", "auto") != "auto"
        and getattr(backend, "local_attn_builder", True) is None
        and getattr(backend, "_kv_shard_pool", True) is None
        and translator is not None
        and not getattr(translator, "is_translating", True)
        and not getattr(get_memory(), "enable_unified_memory", True)
        and getattr(md, "swa_spec_metadata", True) is None
        and getattr(md, "image_token_ranges", True) is None
        and getattr(forward_batch, "dcp_kv_mask", True) is None
        and not is_cp_active(forward_batch)
    )


def kv_rows(cache: Any) -> Optional[torch.Tensor]:
    """A layer's K or V cache as the kernel reads it ([slots, 1, KV_HEADS, HEAD_DIM] FP8, 16-byte aligned), or None."""
    if (
        not isinstance(cache, torch.Tensor)
        or cache.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or tuple(cache.shape[1:]) not in ((KV_HEADS, HEAD_DIM), (KV_HEADS, 1, HEAD_DIM))
        or not 0 < cache.shape[0] < 1 << 31
        or not cache.is_contiguous()
        or cache.data_ptr() % 16
    ):
        return None
    return cache.view(-1, 1, KV_HEADS, HEAD_DIM)


def gather(attn: Any, forward_batch: Any) -> Optional[AttnInputs]:
    """This layer's inputs from the FA3 backend's verify metadata, or None where the call is not on FA3's plain route.
    Views only, no host syncs: it runs inside graphs."""
    try:
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
    except ImportError:
        return _declined("backend not FA3")
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_token_to_kv_pool,
    )

    backend = get_attn_backend()
    md = getattr(backend, "forward_metadata", None)
    if not isinstance(backend, FlashAttentionBackend) or md is None:
        return _declined("backend not FA3")
    if getattr(backend, "page_size", None) != 1:
        return _declined("page size not 1")
    if (
        getattr(backend, "topk", 0) > 1
        or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None
    ):
        return _declined("draft tree or ragged")
    # (FA3's metadata counts speculative_num_draft_tokens new keys a request)
    if getattr(backend, "speculative_num_draft_tokens", None) != BLOCK:
        return _declined("FA3 block")
    if not plain_route(backend, md, forward_batch):
        return _declined("FA3 route")
    pool = get_token_to_kv_pool()
    if pool.dtype != torch.float8_e4m3fn or getattr(
        pool, "is_quantized_kv_cache", False
    ):
        return _declined("KV not FP8")
    sliding = getattr(attn.attn, "sliding_window_size", -1) not in (None, -1)
    if sliding and getattr(backend, "use_sliding_window_kv_pool", False):
        page_table, cache_loc = getattr(md, "swa_page_table", None), getattr(
            md, "swa_out_cache_loc", None
        )
    else:
        page_table, cache_loc = (
            getattr(md, "page_table", None),
            forward_batch.out_cache_loc,
        )
    seqlens = getattr(md, "cache_seqlens_int32", None)
    if page_table is None or cache_loc is None or seqlens is None:
        return _declined("FA3 metadata")
    # Per call: get_key_buffer waits for the layer's hierarchical-cache load.
    k = kv_rows(pool.get_key_buffer(attn.layer_idx))
    v = kv_rows(pool.get_value_buffer(attn.layer_idx))
    if k is None or v is None or k.shape != v.shape:
        return _declined("KV layout")
    return AttnInputs(
        k_cache=k,
        v_cache=v,
        page_table=page_table,
        cache_seqlens=seqlens,
        cache_loc=cache_loc,
        window=WINDOW if sliding else 0,
        score_scale=float(attn.attn.scaling) * LOG2E,
        sliding=sliding,
    )


def supported(inputs: AttnInputs, batch: int) -> bool:
    """The kernel's layouts, as its binding checks them."""
    pt, loc, lens = inputs.page_table, inputs.cache_loc, inputs.cache_seqlens
    return (
        0 < batch <= MAX_REQUESTS
        and pt.dim() == 2
        and pt.dtype == torch.int32
        and pt.shape[0] >= batch
        and pt.shape[1] > 0
        and pt.stride(1) == 1
        and pt.stride(0) == pt.shape[1]
        and loc.dtype == torch.int64
        and loc.dim() == 1
        and loc.shape[0] >= batch * BLOCK
        and loc.is_contiguous()
        and lens.dtype == torch.int32
        and lens.dim() == 1
        and lens.shape[0] >= batch
        and lens.is_contiguous()
    )


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def sliding_chunk(batch: int, tiles: int, sms: int) -> int:
    """64-key tiles a split on sliding layers: one while one-tile splits leave SMs idle, else the fewest from two up
    with which the batch's CTAs fit one wave of one CTA an SM."""
    if batch * tiles < sms:
        return 1
    return next(
        (c for c in range(2, tiles + 1) if batch * _cdiv(tiles, c) <= sms), tiles
    )


def plan(batch: int, sliding: bool, width: int, sms: int) -> Tuple[int, int, int, int]:
    """(splits, flat, copies, coop) for `batch` requests on `sms` SMs (two full-layer CTAs fit an SM); `width`, the
    page table's, bounds a request's keys."""
    target = 2 * sms
    if sliding:
        tiles = max(1, _cdiv(min(WINDOW + BLOCK - 1, width), TILE))
        return _cdiv(tiles, sliding_chunk(batch, tiles, sms)), 0, 1, 1
    if batch > PER_REQUEST_FULL_MAX:
        return target, 1, 1, 1
    splits = max(1, min(_cdiv(width, TILE), (target * 21 // 22) // batch))
    return splits, 0, min(splits, MAX_COPIES), int(64 <= splits <= target)


def buffers(device: Optional[torch.device] = None) -> Optional[tuple]:
    """The workspace and constant inputs, made once (zero-filled) before any capture."""
    if device is not None and not _BUF:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "attn_vj's workspace must be allocated before CUDA-graph capture"
            )
        f32 = torch.float32
        _BUF.append(
            (
                torch.zeros(ROWS * HEAD_DIM, dtype=f32, device=device),
                torch.zeros(ROWS, dtype=f32, device=device),
                torch.zeros(ROWS, dtype=torch.int32, device=device),
                torch.zeros(32, dtype=f32, device=device),
                torch.ones((), dtype=f32, device=device),
                torch.ones((), dtype=f32, device=device),
            )
        )
    return _BUF[0] if _BUF else None


def run(
    ext: Any,
    inputs: AttnInputs,
    qkv: torch.Tensor,
    freqs: Optional[torch.Tensor],
    sms: int,
    pdl: bool,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """qkv [T, 2304] -> rmsnorm(attention) x sigmoid(gate) [T, 1024] BF16, the block's K / V written into the cache;
    None for layouts the kernel does not take."""
    tokens = qkv.shape[0]
    batch = tokens // BLOCK
    if tokens % BLOCK or not supported(inputs, batch):
        return _declined("layout")
    splits, flat, copies, coop = plan(
        batch, inputs.sliding, inputs.page_table.shape[1], sms
    )
    # (the launcher's limits)
    if batch * copies * BLOCK * Q_HEADS > ROWS or splits > MAX_SPLITS:
        return _declined("plan")
    acc, sums, counts, zeros, k_scale, v_scale = buffers()
    if out is None:
        out = torch.empty(
            (tokens, Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
        )
    ext.attn_vj(
        qkv.contiguous(),
        inputs.cache_seqlens,
        inputs.cache_loc[:tokens],
        inputs.k_cache,
        inputs.v_cache,
        inputs.page_table,
        k_scale,
        v_scale,
        zeros if freqs is None else freqs,
        out,
        acc,
        sums,
        counts,
        batch,
        BLOCK,
        Q_HEADS,
        KV_HEADS,
        1,
        inputs.window,
        0 if freqs is None else 1,
        splits,
        flat,
        copies,
        inputs.score_scale,
        (COOP if coop else 0) | (PDL if pdl else 0),
    )
    return out


def setup(ext: Any, device: torch.device, sms: int) -> None:
    """Before any capture: the workspace and one call on a scratch cache (the launcher's one-time setup); raises if
    that call fails or leaves its NaN-filled output unwritten."""
    buffers(device)
    cache = torch.zeros(
        (16, 1, KV_HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    inputs = AttnInputs(
        k_cache=cache,
        v_cache=cache.clone(),
        page_table=torch.arange(16, dtype=torch.int32, device=device).view(1, 16),
        cache_seqlens=torch.full((1,), 1 + BLOCK, dtype=torch.int32, device=device),
        cache_loc=torch.arange(1, 1 + BLOCK, dtype=torch.int64, device=device),
        window=0,
        score_scale=HEAD_DIM**-0.5 * LOG2E,
        sliding=False,
    )
    out = torch.full(
        (BLOCK, Q_HEADS * HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device
    )
    run(
        ext,
        inputs,
        torch.zeros(
            (BLOCK, 2 * (Q_HEADS + KV_HEADS) * HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        ),
        None,
        sms,
        pdl=False,
        out=out,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if not bool((out == 0).all()):
        raise RuntimeError("attn_vj's setup call did not write its output")


def sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count
