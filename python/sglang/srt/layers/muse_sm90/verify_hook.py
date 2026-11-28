"""Dispatch 8-row Muse verify on SM90; unsupported layouts/devices return None for stock attention."""
import torch

from sglang.kernels.jit.utils.nvrtc import is_sm90
from sglang.srt.layers.muse_sm90.common import stock_path
from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool

_ONES: dict = {}
_K = [None]
TREE_ROWS = 1024
_TREE: dict = {}
_TREE_OFF = [False]


def tree_table(device, reset=False):
    """Per-request (depth, ancestor bits including self); default chain, draft-updated tree; tree8 disables it."""
    if stock_path("tree8"):
        return None
    t = _TREE.get(device)
    if t is None:  # one key per GPU: "cuda" (the worker) and qkv.device (cuda:0) share the table
        device = torch.empty(0, device=device).device
        t = _TREE.get(device)
    if t is None or reset:
        chain = torch.tensor([[j, (2 << j) - 1] for j in range(8)], dtype=torch.uint8, device=device)
        if t is None:
            t = _TREE[device] = chain.repeat(TREE_ROWS, 1, 1)
        else:
            t.copy_(chain)
    return t


def tree_ok(batch: int) -> bool:
    """A tree requires every verify layer to have used tree-aware attention."""
    return _WARM[0] and not _TREE_OFF[0] and batch <= TREE_ROWS - 2


def _kernels():
    if _K[0] is None:
        from sglang.srt.layers.muse_sm90 import kernels
        _K[0] = kernels
    return _K[0]


def _ones(device):
    t = _ONES.get(device)
    if t is None:
        t = _ONES[device] = torch.ones((), dtype=torch.float32, device=device)
    return t


def muse_prepare(forward_batch):
    """Prepare cached lengths before the layer loop: PDL kernels read them before waiting; exclude draft rows."""
    if not forward_batch.forward_mode.is_target_verify() or not is_sm90():
        return
    md = getattr(get_attn_backend(), "forward_metadata", None)
    if md is not None and getattr(md, "cache_seqlens_int32", None) is not None:
        forward_batch._muse_seq = (md.cache_seqlens_int32 - 8).clamp_(min=0)  # (graph capture's buffers are zeros)


def muse_verify_attention(attn, positions, qkv, forward_batch):
    """`_verify_attention`; a verify layer it does not take turns the DFlash tree off for good."""
    out = _verify_attention(attn, positions, qkv, forward_batch)
    if out is None and forward_batch.forward_mode.is_target_verify():
        _TREE_OFF[0] = True
    return out


def _verify_attention(attn, positions, qkv, forward_batch):
    """BF16 [tokens,1024] normalized/gated attention and FP8 KV writes, or None to select stock."""
    layer = attn.attn
    # The gate comes first: off SM90 nothing below may import, warm up, compile or launch a kernel.
    if not is_sm90() or stock_path("attn") or not forward_batch.forward_mode.is_target_verify():
        return None
    backend = get_attn_backend()
    md = getattr(backend, "forward_metadata", None)
    pool = get_token_to_kv_pool()
    q_len = getattr(backend, "speculative_num_draft_tokens", None)
    if (md is None or getattr(md, "page_table", None) is None
            or q_len != 8 or backend.topk > 1 or getattr(backend, "page_size", 1) != 1 or md.max_seq_len_q != 8
            or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None
            or layer.tp_q_head_num != 16 or layer.tp_k_head_num != 2 or layer.head_dim != 64
            or layer.k_scale is not None or layer.v_scale is not None
            or qkv.dtype != torch.bfloat16 or qkv.shape[1] != 2304):
        return None
    tokens = qkv.shape[0]
    batch = md.page_table.shape[0]
    if tokens != batch * q_len or not qkv.is_contiguous():
        return None
    k_cache = pool.get_key_buffer(layer.layer_id)
    v_cache = pool.get_value_buffer(layer.layer_id)
    if k_cache.dtype != torch.float8_e4m3fn or k_cache.dim() != 3 or k_cache.stride(0) != 128 or v_cache.stride(0) != 128:
        return None
    seq = getattr(forward_batch, "_muse_seq", None)
    if seq is None:  # muse_prepare did not run for this pass
        return None
    swa = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    K = _kernels()
    if not _WARM[0] and not torch.cuda.is_current_stream_capturing():
        warm_all(qkv.device)
    if swa != (attn.rotary_emb is not None):  # the kernels take RoPE on sliding layers only, as Muse is configured
        return None
    page_table = md.page_table
    cache_loc = forward_batch.out_cache_loc
    if swa and backend.use_sliding_window_kv_pool:  # sliding layers live in the SWA pool: translated rows
        page_table = md.swa_page_table
        if page_table is None:
            page_table = pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)
        cache_loc = md.swa_out_cache_loc
        if cache_loc is None:
            return None
    ones = _ones(qkv.device)
    data = {"k_cache": k_cache, "v_cache": v_cache, "page_table": page_table, "cache_loc": cache_loc,
            "seq_lens": seq, "k_scale": ones, "v_scale": ones,
            "tree": tree_table(qkv.device) if batch <= TREE_ROWS - 2 else None}
    cfg = {"batch": batch, "q_len": q_len, "tokens": tokens, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
           "page_size": 1, "window": layer.sliding_window_size + 1 if swa else 0,
           "rope_theta": 1.0 if attn.rotary_emb is not None else 0.0, "sm_scale": layer.scaling, "qk_scale_factor": 1.0}
    return _run(K, swa, batch, data, cfg, qkv, tokens, attn.rotary_emb.cos_sin_cache if swa else None)


# H200 attention sweep, batches 1..32; selected split counts and row blocks are preserved below.
_FULL_ONE_HEAD = {1: 132, 2: 66}
_FULL_TWO_HEAD = {8: 16, 9: 14, 10: 13, 13: 10}
_SV7_ONE_ROW_BLOCK = (2, 6, 7, 8)


def _full_config(K, batch):
    if batch in _FULL_ONE_HEAD:
        return {**K.AV_B1_CFG, "split": _FULL_ONE_HEAD[batch], "trig": 1}
    if batch in _FULL_TWO_HEAD:
        return {**K.AV_CFG, "split": _FULL_TWO_HEAD[batch]}
    return K.verify_config(batch)


def _run(K, swa, batch, data, cfg, qkv, tokens, cos_sin):
    """Full verify, the clustered sliding kernel, or the sliding kernel with split partials and a merge."""
    if not swa:
        return K.verify_attention(data, cfg, qkv, tokens, _full_config(K, batch)).view(tokens, 1024)
    wide = 8 < batch < 16  # one pass, 8 splits of 2 key tiles (beats split + merge up to 15 requests)
    if batch in K.SV7_M or wide:
        keep = dict(K.SV7_CFG)
        if batch in _SV7_ONE_ROW_BLOCK or wide:
            K.SV7_CFG["nrb"] = 1
        if wide:
            K.SV7_CFG["split"] = 8
        try:
            return K.sv7_slide_verify(data, cfg, qkv, tokens, cos_sin).view(tokens, 1024)
        finally:
            K.SV7_CFG.update(keep)
    return K._fused(data, cfg, qkv, tokens, cos_sin).view(tokens, 1024)


_WARM = [False]


def warm_all(device, max_batch=32):
    """Warm all verify batch/layer variants once on dummy rows, outside graph capture."""
    if not is_sm90():
        return
    K = _kernels()
    n = 4096
    kc = torch.zeros((n, 2, 64), dtype=torch.float8_e4m3fn, device=device)
    vc = torch.zeros_like(kc)
    cs = torch.zeros((n, 64), dtype=torch.float32, device=device)
    ones = _ones(device)
    for batch in range(1, max_batch + 1):
        tokens = batch * 8
        qkv = torch.zeros((tokens, 2304), dtype=torch.bfloat16, device=device)
        data = {"k_cache": kc, "v_cache": vc, "page_table": torch.zeros((batch, n), dtype=torch.int32, device=device),
                "cache_loc": torch.arange(tokens, dtype=torch.int64, device=device), "seq_lens": torch.full((batch,), 3000, dtype=torch.int32, device=device),
                "k_scale": ones, "v_scale": ones, "tree": tree_table(device)}
        for swa in (False, True):
            cfg = {"batch": batch, "q_len": 8, "tokens": tokens, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
                   "page_size": 1, "window": 2048 if swa else 0, "rope_theta": 1.0 if swa else 0.0, "sm_scale": 0.125,
                   "qk_scale_factor": 5.4730064863875}
            _run(K, swa, batch, data, cfg, qkv, tokens, cs if swa else None)
    if tree_table(device) is not None:
        from sglang.srt.speculative.dflash_tree import warm

        warm(get_token_to_kv_pool(), device, max_batch)
    torch.cuda.synchronize()
    _WARM[0] = True
