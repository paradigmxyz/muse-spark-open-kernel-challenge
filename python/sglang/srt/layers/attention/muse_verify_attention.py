from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

FP8 = torch.float8_e4m3fn
VERIFY_WIDTH = 8
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 2, 64
LOG2E = 1.4426950408889634
RMS_EPS = 1e-5

ENABLED = True
CUDA_SOURCE = "muse_spark_verify/attn2_verify.cuh"
MAX_BATCH = 64
MAX_COPIES = 8
CTL_WORDS = 512
FULL_ONE_SPLITS = 252
TREE_MASKS: Optional[torch.Tensor] = None
TREE_ACTIVE = False
TREE_OK: Optional[bool] = None


def _cdiv(a, b):
    return -(-a // b)


@functools.lru_cache(None)
def _module(tree=False):
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "muse_spark_attn2_verify_tree" if tree else "muse_spark_attn2_verify",
        "v1",
        cuda_files=[CUDA_SOURCE],
        cuda_wrappers=[("run", "attn2_verify")],
        extra_cuda_cflags=["-O3", "-ftz=false"] + (["-DATTN2_TREE"] if tree else []),
    )


def _module_or_none():
    global ENABLED
    try:
        return _module(TREE_MASKS is not None)
    except Exception as e:
        ENABLED = False
        logger.warning("Muse verify attention build failed; using FA3: %s", e)
        return None


@functools.lru_cache(None)
def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.lru_cache(None)
def _unit_scale(device):
    return torch.ones((), dtype=torch.float32, device=device)


@functools.lru_cache(None)
def _workspace(device):
    slots = MAX_BATCH + 2 * _num_sms(device)
    f32 = dict(dtype=torch.float32, device=device)
    return (
        torch.zeros(MAX_BATCH * 128 * 64, **f32),
        torch.zeros(MAX_BATCH * 128, **f32),
        torch.zeros(slots * 128 * 64, **f32),
        torch.zeros(slots * 128, **f32),
        torch.zeros(slots * 128, **f32),
        torch.zeros(CTL_WORDS, dtype=torch.int32, device=device),
    )


def _plan(batch, window, width, sms):
    if not window and batch > 1:
        return 1, 0, 1
    if window:
        tiles = _cdiv(window + VERIFY_WIDTH - 1, 64)
        target = 2 * sms if batch < 16 or batch >= 24 else sms
        splits = max(1, min(tiles, target // batch))
        return 0, splits, min(splits, 4) if 4 <= batch <= 8 else 1
    splits = max(1, min(_cdiv(width, 64), FULL_ONE_SPLITS))
    return 0, splits, min(splits, MAX_COPIES)


def gated_verify_attention(
    q8: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    qkv: torch.Tensor,
    window: int,
    softmax_scale: float,
) -> torch.Tensor:
    batch = cache_seqlens.shape[0]
    device = q8.device
    unit = _unit_scale(device)
    flat, splits, copies = _plan(batch, window, page_table.shape[1], _num_sms(device))
    out = torch.empty((batch * VERIFY_WIDTH, NUM_Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=device)
    tree = () if TREE_MASKS is None else (TREE_MASKS,)
    _module(bool(tree)).run(
        q8.contiguous(), k_cache, v_cache, page_table, cache_seqlens, unit, unit, qkv, out,
        *_workspace(device), batch, flat, splits, copies, page_table.stride(0), qkv.stride(0),
        softmax_scale * LOG2E, window, 1, *tree,
    )
    return out


@functools.lru_cache(None)
def _hopper(device_index):
    return torch.cuda.get_device_capability(device_index)[0] == 9


def _eligible(backend, layer, q, qkv, forward_batch) -> bool:
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active

    if type(backend) is not FlashAttentionBackend:
        return False
    metadata = backend.forward_metadata
    spec_info = forward_batch.spec_info
    tokens = qkv.shape[0]
    return (
        backend.fa_impl_ver == 3
        and not backend.use_mla
        and backend.page_size == 1
        and backend.kv_cache_dtype == FP8
        and not backend.kv_cache_is_mxfp8
        and not backend.fa_skip_kv_cache
        and backend._kv_shard_pool is None
        and backend.topk <= 1
        and backend.local_attn_builder is None
        and metadata is not None
        and metadata.swa_spec_metadata is None
        and metadata.max_seq_len_q == VERIFY_WIDTH
        and metadata.cache_seqlens_int32 is not None
        and metadata.cache_seqlens_int32.dtype == torch.int32
        and tokens == metadata.cache_seqlens_int32.shape[0] * VERIFY_WIDTH
        and metadata.cache_seqlens_int32.shape[0] <= MAX_BATCH
        and getattr(spec_info, "ragged_verify_layout", None) is None
        and getattr(forward_batch, "_attn_output", None) is None
        and forward_batch.dcp_kv_mask is None
        and not is_cp_active(forward_batch)
        and not layer.is_cross_attention
        and layer.k_scale is None
        and layer.v_scale is None
        and not layer.logit_cap
        and layer.tp_q_head_num == NUM_Q_HEADS
        and layer.tp_k_head_num == NUM_KV_HEADS
        and layer.head_dim == HEAD_DIM
        and layer.v_head_dim == HEAD_DIM
        and qkv.dtype == torch.bfloat16
        and qkv.stride(1) == 1
        and qkv.shape[1] == (2 * NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
        and q.shape[0] == tokens
        and q.is_cuda
        and _hopper(q.device.index)
    )


def maybe_gated_verify_attention(*args) -> Optional[torch.Tensor]:
    global TREE_OK
    out = _gated_verify_attention(*args)
    if TREE_MASKS is not None:
        if out is not None:
            TREE_OK = TREE_OK is not False
        elif args[4].shape[0] <= MAX_BATCH * VERIFY_WIDTH:
            TREE_OK = False
            if TREE_ACTIVE:
                raise RuntimeError("DFlash tree verify needs the Muse verify attention kernels")
    return out


def _gated_verify_attention(
    layer,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qkv: torch.Tensor,
    forward_batch,
    save_kv_cache: bool,
) -> Optional[torch.Tensor]:
    if not ENABLED or not forward_batch.forward_mode.is_target_verify():
        return None
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    if not _eligible(backend, layer, q, qkv, forward_batch):
        return None
    metadata = backend.forward_metadata
    is_swa_layer = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    if is_swa_layer and backend.use_sliding_window_kv_pool and metadata.swa_page_table is None:
        return None
    key_cache, value_cache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    if not (key_cache.is_contiguous() and value_cache.is_contiguous()):
        return None
    if max(key_cache.numel(), value_cache.numel()) >= 1 << 32:
        return None
    if _module_or_none() is None:
        return None
    if save_kv_cache:
        backend.token_to_kv_pool.set_kv_buffer(
            layer,
            KVWriteLoc.for_layer(forward_batch, layer, swa_loc=metadata.swa_out_cache_loc),
            k.view(-1, NUM_KV_HEADS, HEAD_DIM),
            v.view(-1, NUM_KV_HEADS, HEAD_DIM),
            None,
            None,
        )
    page_table = metadata.page_table
    if is_swa_layer and backend.use_sliding_window_kv_pool:
        page_table = metadata.swa_page_table
    q8 = q if q.dtype == FP8 else q.to(FP8)
    return gated_verify_attention(
        q8.view(-1, NUM_Q_HEADS, HEAD_DIM),
        key_cache,
        value_cache,
        page_table,
        metadata.cache_seqlens_int32,
        qkv,
        layer.sliding_window_size + 1 if is_swa_layer else 0,
        layer.scaling,
    )
