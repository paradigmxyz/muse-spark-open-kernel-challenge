"""Muse Spark sm_90a DFLASH verify attention."""

import math

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_EMPTY = torch.empty(0, dtype=torch.float32)
# Limits the caller checks first.
MAX_SOFTMAX_SCALE = 0.86
MAX_KV_SLOTS = 1 << 25
MIN_FULL_PAGE_TABLE_COLS = 3585


@cache_once
def _jit_module(eps):
    return load_jit(
        "muse_spark_verify_attention_sm90",
        repr(eps),
        cuda_files=["muse_spark/verify_attention_sm90.cuh"],
        cuda_wrappers=[("forward", "sglang::muse_spark_verify_attention_sm90")],
        extra_cuda_cflags=[
            "-ftz=true",
            "-prec-div=false",
            "-prec-sqrt=false",
            f"-DMUSE_SPARK_VERIFY_ATTN_RMS_EPS={eps!r}f",
        ],
    )


def is_supported(head_dim, q_heads, kv_heads, page_size, kv_cache_dtype, device):
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device) == (9, 0)
        and (head_dim, q_heads, kv_heads, page_size) == (64, 16, 2, 1)
        and kv_cache_dtype == torch.float8_e4m3fn
    )


def rope_args(rope):
    """A layer's RoPE theta and host inv_freq table; build outside graph capture."""
    if rope is None:
        return 0.0, _EMPTY
    with torch.device(rope.cos_sin_cache.device):
        inv_freq = rope._compute_inv_freq(rope.base)
    return float(rope.base), inv_freq.float().cpu().contiguous()


@cache_once
def _ones(device):
    return torch.ones(1, dtype=torch.float32, device=device)


@cache_once
def _accum(device, stream):
    # fp32 accumulators, zero between calls: 2 heads x 64 rows x 65 columns per request.
    return torch.zeros(64 * 2 * 64 * 65, dtype=torch.float32, device=device)


def muse_spark_verify_attention_sm90(
    qkv,
    positions,
    cache_loc,
    cache_seqlens,
    page_table,
    k_cache,
    v_cache,
    rope_theta,
    rope_inv_freq,
    window,
    softmax_scale,
    kv_bound,
    eps,
):
    """bf16 [tokens, 16 * 64] attention output, or None unless the step is 1..32 requests of 8 tokens."""
    tokens, batch = qkv.shape[0], cache_seqlens.shape[0]
    if not (1 <= batch <= 32 and tokens == 8 * batch):
        return None
    device = qkv.device
    out = torch.empty((tokens, 16 * 64), dtype=torch.bfloat16, device=device)
    part_o = part_ml = accum = _EMPTY
    if window == 0:
        # 128 partial rows per KV head per CTA, up to one CTA per SM plus B.
        rows = (
            (torch.cuda.get_device_properties(device).multi_processor_count + batch)
            * 2
            * 128
        )
        part_o = torch.empty(rows * 64, dtype=torch.float32, device=device)
        part_ml = torch.empty(rows * 2, dtype=torch.float32, device=device)
        if batch > 1:
            accum = _accum(device, torch.cuda.current_stream(device).cuda_stream)
    _jit_module(float(eps)).forward(
        qkv,
        positions,
        cache_loc,
        cache_seqlens,
        page_table,
        k_cache,
        v_cache,
        _ones(device),
        _ones(device),
        rope_inv_freq,
        out,
        part_o,
        part_ml,
        accum,
        window,
        rope_theta,
        softmax_scale * math.log2(math.e),
        kv_bound,
    )
    return out
