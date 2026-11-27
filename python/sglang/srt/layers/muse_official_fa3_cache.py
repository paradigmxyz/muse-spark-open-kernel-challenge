# Copyright 2026. Apache-2.0; see SGLang LICENSE.
"""Fuse Muse QK normalization and FP8 writes before unchanged FA3 attention."""
import torch

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm, _triton_config
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_context import get_attn_backend


def try_run(layer, positions, qkv, forward_batch):
    # Avoid tracing metadata admission into compiled prefill graphs.
    if torch.compiler.is_compiling() or torch.is_grad_enabled():
        return None
    op = layer._fused_qk_norm
    if (
        type(op) is not FusedQKNorm
        or not layer.use_o_gate
        or qkv.ndim != 2
        or not qkv.is_cuda
        or qkv.dtype != torch.bfloat16
        or qkv.stride(-1) != 1
        or qkv.shape[1] != 2304
        or qkv.shape[0] == 0
        or (op._head_dim, op._num_q_heads, op._num_kv_heads) != (64, 16, 2)
        or (layer.q_size, layer.kv_size) != (1024, 128)
        or _triton_config(qkv.shape[0] * 18)[0] > 16
        or op.is_torch_compile
        or get_fused_op_backend() not in (None, KernelBackend.TRITON)
        or op.auto_selected_backend() is not KernelBackend.TRITON
        or getattr(op._forward_method, "__name__", None)
        not in (None, "_forward_backend_dynamic", "forward_triton")
        or not (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        or forward_batch.dcp_kv_mask is not None
        or is_cp_active(forward_batch)
    ):
        return None
    props = torch.cuda.get_device_properties(qkv.device)
    if (props.major, props.minor) != (9, 0) or "H200" not in props.name:
        return None
    backend = get_attn_backend()
    if (
        type(backend) is not FlashAttentionBackend
        or backend.fa_impl_ver != 3
        or backend.use_mla
        or backend.kv_cache_is_mxfp8
        or backend.kv_cache_dtype != torch.float8_e4m3fn
        or backend.kv_cache_dtype_str == "auto"
        or backend.fa_skip_kv_cache
        or backend.local_attn_builder is not None
        or backend.is_prefill_aware_swa
        or backend.topk > 1
        or layer.attn.k_scale is not None
        or layer.attn.v_scale is not None
        or layer.attn.is_cross_attention
    ):
        return None
    pool = backend.token_to_kv_pool
    loc = forward_batch.out_cache_loc
    index = layer.layer_idx
    if type(pool) is SWAKVPool:
        index, is_swa = pool.layers_mapping[index]
        inner = pool.swa_kv_pool if is_swa else pool.full_kv_pool
        if is_swa:
            loc = backend.forward_metadata.swa_out_cache_loc
    elif type(pool) is MHATokenToKVPool:
        inner = pool
    else:
        return None
    if (
        type(inner) is not MHATokenToKVPool
        or inner.dtype != torch.float8_e4m3fn
        or inner.kv_cache_layout != "nhd"
        or inner.is_quantized_kv_cache
        or inner.requires_physical_write_loc
        or (inner.head_num, inner.head_dim, inner.v_head_dim) != (2, 64, 64)
        or loc is None
        or loc.ndim != 1
        or loc.shape[0] != qkv.shape[0]
        or loc.dtype not in (torch.int32, torch.int64)
        or loc.device != qkv.device
    ):
        return None
    rope = layer.rotary_emb
    if rope is not None and (
        positions is None
        or positions.device != qkv.device
        or positions.dtype != torch.int64
        or positions.shape != (qkv.shape[0],)
        or not positions.is_contiguous()
        or rope.cos_sin_cache.dtype != torch.float32
        or not rope.cos_sin_cache.is_contiguous()
        or rope.cos_sin_cache.shape[-1] != 64
    ):
        return None
    # Match the ordinary pool writer: it scatters without joining HiCache.
    # FA3's unchanged public get_kv_buffer still performs its original waits
    # immediately before reading the cache. Do not move them before QK work.
    # VMM tensors retain their reserved shape across post-capture backing.
    # Only scatter to the allocator's live locations; never touch their tail.
    k_cache = inner._get_key_buffer(index)
    v_cache = inner._get_value_buffer(index)
    if not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        return None
    if k_cache.device != qkv.device or v_cache.shape != k_cache.shape:
        return None
    q, k = op._forward_triton(
        qkv,
        positions if rope is not None else None,
        rope.cos_sin_cache if rope is not None else None,
        kv_store=(k_cache.view(-1, 128), v_cache.view(-1, 128), loc),
        torch_fp8_store=True,
    )
    v = qkv[:, 1152:1280]
    output = layer.attn(q, k, v, forward_batch, save_kv_cache=False)
    return layer._fused_o_norm_gate(output, qkv[:, 1280:])
