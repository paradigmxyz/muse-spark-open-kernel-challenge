import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.model_executor.forward_context import get_attn_backend


@cache_once
def _module():
    return load_jit(
        "muse_spark_verify_attn",
        cuda_files=["attention/muse_spark_verify_attn.cuh"],
        cuda_wrappers=[("run", "muse_spark_verify_attn")],
        extra_dependencies=["cutlass"],
    )


@cache_once
def _workspace(dev, hkv):  # SMs, split partials, self-resetting counters
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    ws = torch.empty(max(4 * sms, 256 * hkv) * 64 * 68, dtype=torch.float32, device=dev)
    return sms, ws, torch.zeros(256 * hkv * 8, dtype=torch.int32, device=dev)


def num_splits(batch: int, kv_heads: int, sms: int) -> tuple:
    """(KV splits, cluster) per (request, KV head): one wave of 4 resident CTAs per SM."""
    s = max(1, 4 * sms // (batch * kv_heads))
    s = s - s % 8 if s > 16 else s
    return s, next(c for c in (8, 4, 2, 1) if s % c == 0)


def attend(layer, q, gate, forward_batch, eps):
    """Target verify of a full-attention layer on the FA3 FP8 cache the fused writer
    filled, then the weightless per-head RMS norm and sigmoid(gate); None -> stock."""
    backend = get_attn_backend()
    if not (
        gate is not None
        and isinstance(backend, FlashAttentionBackend)
        and forward_batch.forward_mode.is_target_verify()
    ):
        return None
    md, hkv = backend.forward_metadata, layer.tp_k_head_num
    bs, n = md.cache_seqlens_int32.shape[0], md.max_seq_len_q
    if not (
        4 <= bs <= 256
        and n <= 8
        and q.dim() == 2
        and q.shape[0] == bs * n  # not ragged
        and backend._accepts_prequantized_fp8_query(layer)
        and backend.page_size == 1
        and backend.topk <= 1
        and layer.sliding_window_size < 0
        and layer.head_dim == 64
        and layer.tp_q_head_num == 8 * hkv
        and md.local_attn_metadata is None
    ):
        return None
    sms, ws, cnt = _workspace(q.device, hkv)
    splits, cluster = num_splits(bs, hkv, sms)
    k, v = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    _module().run(
        q, k, v, gate, out, md.page_table, md.cache_seqlens_int32, ws, cnt,
        n, splits, cluster, layer.scaling, eps,
    )  # fmt: skip
    return out
