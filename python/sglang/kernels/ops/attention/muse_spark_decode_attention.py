from __future__ import annotations
import logging
from typing import Optional
import torch
from sglang.kernels.jit.utils import (cache_once, is_arch_support_pdl, load_jit, make_cpp_args)
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import _triton_config
logger = logging.getLogger(__name__)
HEAD_DIM = 64
MAX_QUERY_ROWS = 64
_TILE_KEYS = 64
_STAGES = 4
_MAX_CTAS_PER_SM = 2
_LONG_CHAIN_SPLITS = 16
_MIN_TILES_PER_SPLIT = 2
_MAX_SPLITS = 64
@cache_once
def _jit_module():
    args = make_cpp_args(_STAGES, is_arch_support_pdl())
    return load_jit("muse_spark_decode_attention", *args, cuda_files=["muse_spark/decode_attention.cuh"],
        cuda_wrappers=[("decode_attention", f"DecodeAttentionKernel<{args}>::run")])
@cache_once
def decode_attention_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        _jit_module()
    except RuntimeError as error:
        logger.warning("muse_spark_decode_attention did not build, the unfused path stays: %s", error)
        return False
    return True
@cache_once
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count
def decode_attention_norm_leaf(*, num_tokens: int, batch: int, q_len: int, num_q_heads: int, num_kv_heads: int,
        head_dim: int) -> Optional[int]:
    if (head_dim != HEAD_DIM or num_q_heads % num_kv_heads or q_len * (num_q_heads // num_kv_heads) > MAX_QUERY_ROWS
            or num_tokens != batch * q_len):
        return None
    block_m = _triton_config(num_tokens * (num_q_heads + num_kv_heads))[0]
    if block_m not in (4, 8, 16):
        return None
    return block_m.bit_length() - 3
def muse_spark_decode_attention(qkv: torch.Tensor, *, positions: Optional[torch.Tensor],
        cos_sin_cache: Optional[torch.Tensor], cache_loc: torch.Tensor, cache_seqlens: torch.Tensor,
        page_table: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, num_q_heads: int, num_kv_heads: int,
        page_size: int, window: int, norm_leaf: int, norm_eps: float, softmax_scale: float) -> torch.Tensor:
    batch = cache_seqlens.shape[0]
    q_len = qkv.shape[0] // batch
    max_keys = window + q_len if window else page_table.shape[1] * page_size
    max_tiles = -(-max_keys // _TILE_KEYS)
    per_sm = _MAX_CTAS_PER_SM
    sm_count = _sm_count(qkv.device.index)
    if not window and per_sm * sm_count // (batch * num_kv_heads) < _LONG_CHAIN_SPLITS:
        per_sm = 3
    splits = per_sm * sm_count // (batch * num_kv_heads)
    num_splits = max(1, min(splits, max_tiles // _MIN_TILES_PER_SPLIT, _MAX_SPLITS))
    out = qkv.new_empty((qkv.shape[0], num_q_heads * HEAD_DIM))
    _jit_module().decode_attention(qkv, positions, cos_sin_cache, cache_loc, cache_seqlens, page_table, k_cache,
        v_cache, out, num_q_heads, num_kv_heads, page_size, window, num_splits, int(not window), norm_leaf, norm_eps,
        softmax_scale)
    return out
