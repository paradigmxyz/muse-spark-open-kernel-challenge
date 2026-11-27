"""Map rectangular SGLang batches to native decode/prefill cache operations.

Unsupported layouts return before any cache write. Stock owns distributed
output projection, residual boundaries, routing and the expert reduction.
"""
import torch
from . import decode

_ONES = {}


def _one(device):
    key = str(device)
    if key not in _ONES:
        _ONES[key] = torch.ones(1, device=device, dtype=torch.float32)
    return _ONES[key]


def geometry(attention, positions, hidden, batch, backend, pool):
    """Admission uses host metadata and tensor descriptors, never GPU values."""
    if hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or hidden.shape[1] != 8192:
        return None
    if (attention.num_heads, attention.num_kv_heads, attention.head_dim) != (16, 2, 64):
        return None
    if not (attention.use_qk_norm and attention.use_o_gate and attention.use_o_norm):
        return None
    if attention.norm_eps != 1e-5 or hidden.shape[0] == 0:
        return None
    if backend.__class__.__name__ != 'FlashAttentionBackend':
        return None
    if (getattr(backend, 'use_mla', True) or getattr(backend, 'fa_skip_kv_cache', True)
            or getattr(backend, '_kv_shard_pool', None) is not None
            or getattr(backend, 'local_attn_builder', None) is not None
            or getattr(backend, 'kv_cache_is_mxfp8', False)
            or getattr(backend, 'kv_cache_dtype_str', 'auto') == 'auto'
            or getattr(batch, 'dcp_kv_mask', None) is not None):
        return None
    mask = getattr(backend, 'verify_mask', None)
    if mask is not None and mask.is_read:
        return None
    metadata = backend.forward_metadata
    if (metadata is None or metadata.image_token_ranges is not None
            or metadata.swa_spec_metadata is not None
            or getattr(backend, 'forward_metadata_spec_decode_expand', None) is not None):
        return None
    b, t = batch.batch_size, hidden.shape[0]
    if b <= 0 or b > decode.MAX_BATCH or t % b:
        return None
    length = t // b
    mode = batch.forward_mode
    if mode.is_decode():
        if length != 1 or batch.spec_info is not None:
            return None
    elif mode.is_target_verify():
        if (length != 8 or backend.topk > 1
                or getattr(batch.spec_info, 'ragged_verify_layout', None) is not None):
            return None
    elif mode.is_extend_without_speculative():
        lengths = batch.extend_seq_lens_cpu
        if lengths is None or len(lengths) != b or any(n != length for n in lengths):
            return None
        # FA4 prefill retains BF16 queries; the selected native path uses FP8.
        if backend.fa_impl_ver != 3:
            return None
    else:
        return None
    if t > 16384 or metadata.cache_seqlens_int32.shape != (b,):
        return None
    window = max(0, attention.attn.sliding_window_size + 1)
    table = metadata.page_table
    locations = batch.out_cache_loc
    if window and backend.use_sliding_window_kv_pool:
        table, locations = metadata.swa_page_table, metadata.swa_out_cache_loc
    if table is None or locations is None or table.shape[0] != b or locations.numel() != t:
        return None
    if table.dtype != torch.int32 or table.numel() >= (1 << 31):
        return None
    key = pool.get_key_buffer(attention.layer_idx)
    value = pool.get_value_buffer(attention.layer_idx)
    page = backend.page_size
    if page <= 0 or page & (page - 1):
        return None
    if (key.dtype != torch.float8_e4m3fn or value.dtype != torch.float8_e4m3fn
            or not key.is_contiguous() or not value.is_contiguous()
            or key.shape[-2:] != (2, 64) or key.shape != value.shape
            or key.shape[0] % page):
        return None
    if positions.dtype != torch.int64 or positions.numel() != t:
        return None
    use_prefill = length not in (1, 8)
    if use_prefill and (attention.attn.k_scale is not None or attention.attn.v_scale is not None):
        return None  # prefill binding currently takes implicit unit scales only
    one = _one(hidden.device)
    # Decode reads total cache length and subtracts its query block in the CTA.
    # Prefill preparation still consumes the previous length here.
    return dict(config=dict(batch=b, q_len=length, tokens=t, num_q_heads=16,
            num_kv_heads=2, head_dim=64, page_size=page, window=window,
            rope_theta=attention.rotary_emb.base if attention.use_rope else 0.,
            sm_scale=attention.scaling, qk_scale_factor=1., kv_scale=1.),
        seq_lens=(metadata.cache_seqlens_int32.contiguous() if not use_prefill else
                  (metadata.cache_seqlens_int32 - length).contiguous()),
        cache_loc=locations.to(torch.int64).reshape(b,length),
        positions=positions.reshape(b,length), page_table=table.contiguous(),
        k_cache=key.view(-1,page,2,64), v_cache=value.view(-1,page,2,64),
        k_scale=one if attention.attn.k_scale is None else attention.attn.k_scale,
        v_scale=one if attention.attn.v_scale is None else attention.attn.v_scale)


def compute(data, qkv):
    # The serving hook admits only decode/verify. Stock FA3 owns prefill,
    # including its BREAKABLE metadata refresh and BF16 query arithmetic.
    length = data['config']['q_len']
    if length not in (1, 8):
        raise ValueError('Native attention prefill is disabled at this boundary')
    return decode.kernel_fn({**data, 'qkv': qkv}).reshape(
        data['config']['batch'] * length, 1024)


def try_forward(attention, positions, hidden, batch):
    if batch.forward_mode.is_extend_without_speculative():
        return None  # stock FA3 refreshes prefill metadata on graph replay
    if not hidden.is_cuda or torch.cuda.get_device_capability(hidden.device) != (9,0):
        return None
    from sglang.srt.runtime_context import get_forward, get_memory, get_parallel
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
    parallel = get_parallel()
    if (parallel.attn_tp_size != 8 or parallel.attn_dp_enabled
            or parallel.enable_prefill_cp or getattr(get_forward(),'sp_active',False)
            or get_memory().enable_unified_memory):
        return None
    data = geometry(attention,positions,hidden,batch,get_attn_backend(),get_token_to_kv_pool())
    if data is None:
        return None
    qkv, _ = attention.qkv_proj(hidden)
    output = compute(data,qkv)
    # Keep the real attn-TP all-reduce inside the existing row-parallel linear.
    output, _ = attention.o_proj(output)
    return output
