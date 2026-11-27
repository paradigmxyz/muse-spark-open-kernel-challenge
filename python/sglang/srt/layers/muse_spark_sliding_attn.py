"""When Muse Spark's sliding-window layers can use the verify kernel of muse_spark_sliding_attn_kernels.

Everything else, including full-attention layers, stays on the attention backend's FA3 path.
"""

import importlib
import logging
from collections import OrderedDict

import torch

_LOG = logging.getLogger(__name__)
_RESOURCES = {}
_FAILED = set()
# Muse Spark's own attention constants (scale_query_by, and the norm eps below); the kernel is built for them,
# so the contract requires them exactly and every other model stays on FA3.
_QK_FACTOR = 5.4730064863875
MAX_BATCH = 16  # batches 17-32 use FA3: their build (CS 7) needs 122 KB of shared memory per CTA and is unvalidated


def _tensor(t, device, dtype, shape=None):
    return (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype == dtype
        and (shape is None or tuple(t.shape) == shape)
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


# The kernels are tiled for one geometry, and every gate below names a tiling reason or a model property; anything
# else stays on FA3. Muse Spark has 128 query and 16 KV heads of dim 64; at attention TP 8 a rank holds 16 query and
# 2 KV heads, so one warpgroup serves one KV head and its 8 query heads, and the fused projection row is
# 2304 = (16 q + 2 k + 2 v + 16 gate) x 64. DFlash verifies 8-token blocks, which is one 8-row query tile per head.
# hidden 8192, the norm eps and the query scale identify the model, since the head counts alone do not.
def _contract(owner, backend, positions, qkv, batch):
    if not batch.forward_mode.is_target_verify() or not (1 <= batch.batch_size <= MAX_BATCH):
        return None
    if not (
        qkv.is_cuda and qkv.dtype == torch.bfloat16
        and qkv.ndim == 2 and qkv.is_contiguous()
        and owner._attn_tp_size == 8 and owner.hidden_size == 8192
        and (owner.num_heads, owner.num_kv_heads, owner.head_dim) == (16, 2, 64)
        and owner.norm_eps == 1e-5 and owner.scale_query_by == _QK_FACTOR
        and owner.use_o_gate and owner.use_o_norm and owner.use_qk_norm
        and backend.fa_impl_ver == 3 and not backend.use_mla
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and backend.kv_cache_dtype_str != "auto" and not backend.kv_cache_is_mxfp8
        and backend.attn_cp_size == 1 and backend.topk <= 1
        and not backend.is_draft_runner and not backend.is_encoder_decoder
        and backend._kv_shard_pool is None and backend.local_attn_builder is None
        and not backend.is_prefill_aware_swa and not backend.fa_skip_kv_cache
        and not backend.kv_index_translator.is_translating
        and batch.dcp_kv_mask is None
    ):
        return None
    spec = batch.spec_info
    if (
        spec is None or backend.speculative_num_draft_tokens != 8
        or not getattr(batch.spec_algorithm, "is_dflash", lambda: False)()
        or getattr(spec, "ragged_verify_layout", None) is not None
    ):
        return None
    layer = owner.attn
    if (layer.is_cross_attention or layer.logit_cap != 0
            or layer.scaling != _QK_FACTOR * 0.125
            or (layer.tp_q_head_num, layer.tp_k_head_num, layer.tp_v_head_num,
                layer.head_dim, layer.v_head_dim) != (16, 2, 2, 64, 64)):
        return None
    rope = owner.rotary_emb
    cos_sin = None if rope is None else getattr(rope, "cos_sin_cache", None)
    if not (layer.sliding_window_size == 2047 and owner.use_rope
            and not getattr(rope, "is_neox_style", True) and rope.rotary_dim == 64
            and isinstance(cos_sin, torch.Tensor) and cos_sin.dtype == torch.float32 and cos_sin.ndim == 2
            and cos_sin.shape[1] == 64 and cos_sin.is_contiguous() and cos_sin.device == qkv.device):
        return None
    b, length = batch.batch_size, 8
    if not (1 <= b <= MAX_BATCH and tuple(qkv.shape) == (b * length, 2304)):
        return None
    device = qkv.device
    if torch.cuda.get_device_capability(device) != (9, 0):
        return None
    if not _tensor(qkv, device, torch.bfloat16, (b * length, 2304)):
        return None
    if not _tensor(positions, device, torch.int64, (b * length,)):
        return None
    meta = backend.forward_metadata
    if (meta is None or meta.max_seq_len_q != length
            or meta.local_attn_metadata is not None
            or meta.swa_spec_metadata is not None
            or meta.pa_swa_page_table is not None):
        return None
    page = backend.page_size
    if page not in (1,):
        return None
    pt, loc = meta.page_table, batch.out_cache_loc
    if backend.use_sliding_window_kv_pool:
        pt, loc = meta.swa_page_table, meta.swa_out_cache_loc
    if not _tensor(loc, device, torch.int64, (b * length,)):
        return None
    if not _tensor(meta.cache_seqlens_int32, device, torch.int32, (b,)):
        return None
    # Table rows may carry graph-capacity padding. Inner stride must be one;
    # retain the actual row stride instead of flattening a sliced table.
    if not (
        isinstance(pt, torch.Tensor) and pt.device == device and pt.dtype == torch.int32
        and pt.ndim == 2 and pt.shape[0] == b and pt.shape[1] > 0
        and pt.stride(1) == 1 and pt.stride(0) >= pt.shape[1]
        and pt.data_ptr() % 16 == 0 and pt.stride(0) < 2**31
        and pt.shape[1] * page < 2**31
    ):
        return None
    pool = backend.token_to_kv_pool
    if pool.dtype != torch.float8_e4m3fn:
        return None
    kc, vc = pool.get_kv_buffer(layer.layer_id)
    if not (
        _tensor(kc, device, torch.float8_e4m3fn)
        and _tensor(vc, device, torch.float8_e4m3fn)
        and kc.shape == vc.shape
        and ((kc.ndim == 3 and tuple(kc.shape[1:]) == (2, 64))
             or (kc.ndim == 4 and tuple(kc.shape[1:]) == (page, 2, 64)))
        and kc.numel() >= page * 128 and kc.numel() % (page * 128) == 0
    ):
        return None
    ks, vs = layer.k_scale, layer.v_scale
    if (ks is None) != (vs is None):
        return None
    if ks is not None and not all(
        _tensor(t, device, torch.float32) and t.numel() == 1 for t in (ks, vs)
    ):
        return None
    config = dict(batch=b, q_len=length, num_q_heads=16, num_kv_heads=2,
                  head_dim=64, page_size=page, window=2048,
                  qk_scale_factor=_QK_FACTOR, sm_scale=0.125)
    return config, pt, loc, kc, vc, ks, vs, cos_sin


def try_attention(owner, backend, positions, qkv, batch):
    if owner.attn.sliding_window_size in (None, -1):
        return None
    contract = _contract(owner, backend, positions, qkv, batch)
    if contract is None:
        return None
    cfg, pt, loc, kc, vc, ks, vs, cos_sin = contract
    device = qkv.device
    resource_key = (device, cfg["window"])
    # All launch-shaping values and pointer alignments are stable for a warmed
    # signature. Never compile/load modules or initialize constants in capture.
    signature = (cfg["batch"], cfg["q_len"], cfg["page_size"], pt.shape[1], pt.stride(0))
    failure_key = resource_key
    if failure_key in _FAILED:
        return None
    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
        resource = _RESOURCES.get(resource_key)
        if capturing and (resource is None or signature not in resource["ready"]):
            return None
        if not capturing:
            try:
                kernel = importlib.import_module("sglang.srt.layers.muse_spark_sliding_attn_kernels")
                if resource is None:
                    one = torch.ones((), dtype=torch.float32, device=device)
                    kernel.prepare(cfg, device)
                    event = torch.cuda.Event(external=True)
                    event.record(torch.cuda.current_stream(device))
                    resource = dict(one=one, event=event, ready=OrderedDict(), kernel=kernel)
                    _RESOURCES[resource_key] = resource
                elif signature not in resource["ready"]:
                    kernel.prepare(cfg, device)
            except (ImportError, OSError, RuntimeError) as error:
                # Preparation has not touched the cache. Execution errors below
                # propagate: falling back after a partial KV write is unsafe.
                _FAILED.add(failure_key)
                _LOG.warning("Muse Spark sliding attention kernel unavailable: %s", error)
                return None
        if not capturing:
            torch.cuda.current_stream(device).wait_event(resource["event"])
        # The kernel subtracts L at each device length load (including split
        # balancing), avoiding a per-layer metadata allocation and launch.
        data = dict(config=cfg, qkv=qkv, positions=positions, cache_loc=loc,
                    seq_lens=backend.forward_metadata.cache_seqlens_int32, page_table=pt, k_cache=kc, v_cache=vc,
                    k_scale=resource["one"] if ks is None else ks,
                    v_scale=resource["one"] if vs is None else vs, cos_sin=cos_sin)
        output = resource["kernel"].kernel_fn(data)
        if not capturing:
            resource["ready"][signature] = None
            resource["ready"].move_to_end(signature)
            if len(resource["ready"]) > 256:
                resource["ready"].popitem(last=False)
        return output.view(qkv.shape[0], 1024)
