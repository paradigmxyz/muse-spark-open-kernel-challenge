"""FA3 over the FP8 KV cache viewed as ONE kv head of width kv_heads * head_dim (Open Kernel Challenge).

Muse's full-attention layers have 2 kv heads of 64 dims, so a cache row is 2 x 64 B. FA3 reads each head's 64 B
half in different programs and reaches far less DRAM bandwidth than on whole 128 B rows. Here each query head is
placed, zero padded, in its own kv head's half of a 128-wide query; Q.K over 128 dims is then exactly its head's
score (the other half multiplies zeros) and its output is its own half of P.V. Same inputs as the stock call."""
import os

import torch

ENABLED = os.environ.get("SGLANG_OKC_FA3W", "1") == "1"
# H200 full-layer verify (CUDA graphs, us, stock -> wide): 1 req 40 -> 55, 16 req 208 -> 181, 32 req 395 -> 322
MIN_TOKENS = int(os.environ.get("SGLANG_OKC_FA3W_MIN_TOKENS", "128"))
_QW = {}
_LOGGED = []


def applies(q, key_cache, kwargs):
    """q [T, Hq, 64] FP8 with T >= MIN_TOKENS, cache [pages, page_size, 2, 64] FP8, no FA3 extras besides
    descale."""
    return (
        ENABLED
        and q.shape[0] >= MIN_TOKENS
        and q.dtype == torch.float8_e4m3fn
        and key_cache.dtype == torch.float8_e4m3fn
        and key_cache.dim() == 4
        and key_cache.shape[-2] == 2
        and key_cache.shape[-1] == 64
        and q.shape[-1] == 64
        and q.shape[-2] % 2 == 0
        and set(kwargs) <= {"k_descale", "v_descale"}
    )


def attention(flash_attn_with_kvcache, q, key_cache, value_cache, kwargs, out=None, **fa):
    """The stock flash_attn_with_kvcache call (fa: page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q,
    softmax_scale, causal, ...), returning [T, Hq, 64] BF16 (into `out` when given)."""
    t, hq, d = q.shape
    hkv = key_cache.shape[-2]
    g = hq // hkv
    key = (q.device.index, t, hq)
    qw = _QW.get(key)
    if qw is None:  # the other kv head's half stays zero: only each head's own half is ever written
        qw = _QW[key] = torch.zeros((t, hq, hkv * d), dtype=q.dtype, device=q.device)
    qv, qs = qw.view(t, hkv, g, hkv, d), q.view(t, hkv, g, d)
    for i in range(hkv):
        qv[:, i, :, i].copy_(qs[:, i])
    kw = key_cache.view(*key_cache.shape[:-2], 1, hkv * d)
    vw = value_cache.view(*value_cache.shape[:-2], 1, hkv * d)
    extra = {k: v[:, :1] for k, v in kwargs.items()}  # one per-layer scale: kv head 0's == kv head 1's
    o = flash_attn_with_kvcache(q=qw, k_cache=kw, v_cache=vw, **fa, **extra)
    if isinstance(o, tuple):
        o = o[0]
    o5 = o.view(t, hkv, g, hkv, d)
    sel = torch.stack([o5[:, i, :, i] for i in range(hkv)], 1).view(t, hq, d)
    if not _LOGGED:  # server log: the path is taken
        _LOGGED.append(1)
        import logging
        logging.getLogger("sglang.okc_fa3w").warning("okc_fa3w: active (full-attention verify, %d tokens)", t)
    if out is not None:
        out.copy_(sel)
        return out
    return sel
