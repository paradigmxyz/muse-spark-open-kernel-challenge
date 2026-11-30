import torch
def try_prepare(owner, qkv, positions, batch):
 if torch.compiler.is_compiling() or not owner._okc_k2_attn:
  return None
 from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
 from sglang.srt.layers.cp.utils import is_cp_active
 from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
 from sglang.srt.model_executor.forward_context import get_attn_backend
 mode = batch.forward_mode
 if not (mode.is_decode() or mode.is_target_verify()):
  return None
 if (
  owner._fused_qk_norm is None
  or owner.num_heads != 16
  or owner.num_kv_heads != 2
  or owner.head_dim != 64
  or qkv.dtype != torch.bfloat16
  or not qkv.is_cuda
  or qkv.ndim != 2
  or qkv.shape[-1] != 2304
  or not qkv.is_contiguous()
  or torch.is_grad_enabled()
  or torch.cuda.get_device_capability(qkv.device)[0] != 9
  or is_cp_active(batch)
  or getattr(batch, "dcp_kv_mask", None) is not None
  ):
  return None
 backend = get_attn_backend()
 if (
  not isinstance(backend, FlashAttentionBackend)
  or backend.fa_impl_ver != 3
  or backend.page_size != 1
  or backend.use_mla
  or backend.kv_cache_is_mxfp8
  or backend.kv_cache_dtype_str == "auto"
  or backend.fa_skip_kv_cache
  or backend.topk > 1
  or backend.local_attn_builder is not None
  or getattr(backend, "_kv_shard_pool", None) is not None
  ):
  return None
 layer = owner.attn
 if layer.k_scale is not None or layer.v_scale is not None:
  return None
 meta = backend.forward_metadata
 b, l = batch.batch_size, meta.max_seq_len_q
 if (
  b < 1
  or l < 1
  or qkv.shape[0] != b * l
  or meta.swa_spec_metadata is not None
  or getattr(batch.spec_info, "ragged_verify_layout", None) is not None
  ):
  return None
 pool = backend.token_to_kv_pool
 loc = batch.out_cache_loc
 pool_layer = layer.layer_id
 if hasattr(pool, "layers_mapping"):
  if not hasattr(pool, "full_kv_pool") or not hasattr(pool, "swa_kv_pool"):
   return None
  pool_layer, swa = pool.layers_mapping[layer.layer_id]
  pool = pool.swa_kv_pool if swa else pool.full_kv_pool
  if swa:
   loc = meta.swa_out_cache_loc
 if (
  not isinstance(pool, MHATokenToKVPool)
  or pool.is_quantized_kv_cache
  or (pool.requires_physical_write_loc and not batch.out_cache_loc_is_physical)
  or loc is None
  or loc.ndim != 1
  or loc.numel() != b * l
  or loc.dtype != torch.int64
  or loc.device != qkv.device
  ):
  return None
 k = pool._get_key_buffer(pool_layer)
 v = pool._get_value_buffer(pool_layer)
 if (
  k.dtype != torch.float8_e4m3fn
  or v.dtype != k.dtype
  or k.shape != v.shape
  or k.shape[-2:] != (2, 64)
  or k.stride(-1) != 1
  or v.stride(-1) != 1
  or k.stride(-2) != 64
  or v.stride(-2) != 64
  or k.device != qkv.device
  or v.device != qkv.device
  ):
  return None
 k, v = k.view(-1, 128), v.view(-1, 128)
 if k.stride(0) < 128 or v.stride(0) < 128:
  return None
 rope = owner.rotary_emb
 return owner._fused_qk_norm._forward_triton(
  qkv,
  positions if rope is not None else None,
  rope.cos_sin_cache if rope is not None else None,
  kv_store=(k, v, loc),
  stock_fp8_store=True,
  )
