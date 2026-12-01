"""Helper."""
from __future__ import annotations
import math
from typing import TYPE_CHECKING, Optional, Tuple
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.arch import get_sm_count
from sglang.srt.utils import ceil_div
if TYPE_CHECKING:
    from tvm_ffi.module import Module
Q_LEN = 8
Q_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 64
MAX_BATCH = 32
VERIFY_MIN_BATCH = 4
MAX_SOFTMAX_SCALE = 0.85
_TILE_KEYS = 64
_MIN_SPLITS = 8
_SEGMENT_COST = 8
_BALANCED_MIN_SPLITS = 4
_BATCHED_CTAS_PER_SM = (3, 2)
_SINGLE_CTAS_PER_SM = (21, 11)
_SPLIT_KV, _PIPELINE, _TAIL = 0, 1, 2
_DEFINES = {
    "MUSE_ATTN_Q_LEN": Q_LEN,
    "MUSE_ATTN_Q_HEADS": Q_HEADS,
    "MUSE_ATTN_KV_HEADS": KV_HEADS,
    "MUSE_ATTN_HEAD_DIM": HEAD_DIM,
    "MUSE_ATTN_MAX_BATCH": MAX_BATCH,
    "MUSE_ATTN_PATH_SPLIT_KV": _SPLIT_KV,
    "MUSE_ATTN_PATH_PIPELINE": _PIPELINE,
    "MUSE_ATTN_PATH_TAIL": _TAIL,
}
@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_attn_fused",
        cuda_files=["muse_spark/attn_fused.cuh"],
        cuda_wrappers=[
            ("run_decode", "MuseSparkAttnFused::run_decode"),
            ("run_verify", "MuseSparkAttnFused::run_verify"),
        ],
        extra_cuda_cflags=[
            "-O3",
            *(f"-D{name}={value}" for name, value in _DEFINES.items()),
        ],
    )
@cache_once
def _scratch(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sms = get_sm_count(device.index)
    rows = (max(2 * sms, _MIN_SPLITS * MAX_BATCH) + 2 * MAX_BATCH) * Q_LEN * Q_HEADS
    return (
        torch.zeros(
            MAX_BATCH * Q_LEN * Q_HEADS * HEAD_DIM, dtype=torch.uint8, device=device
        ),
        torch.zeros(rows * HEAD_DIM, dtype=torch.float32, device=device),
        torch.zeros(rows, dtype=torch.float32, device=device),
    )
def prepare(device: torch.device) -> None:
    """Helper."""
    _jit_module()
    _scratch(device)
def _split_plan(batch: int, window: int, width: int, sms: int) -> Tuple[int, int]:
    keys_max = min(window + Q_LEN - 1, width) if window else width
    tiles = max(1, ceil_div(keys_max, _TILE_KEYS))
    if window:
        splits = min(tiles, max(2 * sms // batch, _MIN_SPLITS))
    else:
        num, den = _BATCHED_CTAS_PER_SM if batch > 1 else _SINGLE_CTAS_PER_SM
        fill = sms * num // den
        splits = max(1, min(tiles, fill // batch))
    if batch == 1:
        if splits * _TILE_KEYS >= keys_max:
            return ceil_div(max(keys_max - Q_LEN, 1), _TILE_KEYS) + 1, _TAIL
        return splits, _PIPELINE
    return splits, _PIPELINE if window else _SPLIT_KV
def fused_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: Optional[torch.Tensor],
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    window: int,
    softmax_scale: float,
    eps: float,
) -> torch.Tensor:
    """Helper."""
    module = _jit_module()
    device = qkv.device
    batch = qkv.shape[0] // Q_LEN
    sms = get_sm_count(device.index)
    out = torch.empty(
        (qkv.shape[0], Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    scale_log2 = softmax_scale * math.log2(math.e)
    k_cache, v_cache = k_cache.view(torch.uint8), v_cache.view(torch.uint8)
    q_scratch, o_part, l_part = _scratch(device)
    if not window and cos_sin is None and VERIFY_MIN_BATCH <= batch <= MAX_BATCH:
        module.run_verify(
            qkv,
            cache_seqlens,
            cache_loc,
            k_cache,
            v_cache,
            page_table,
            out,
            q_scratch,
            o_part,
            l_part,
            batch,
            sms,
            _SEGMENT_COST,
            eps,
            scale_log2,
        )
        return out
    splits, path = _split_plan(batch, window, page_table.shape[1], sms)
    module.run_decode(
        qkv,
        positions,
        cos_sin,
        cache_seqlens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        out,
        o_part,
        l_part,
        batch,
        window,
        splits,
        path,
        int(splits >= _BALANCED_MIN_SPLITS),
        eps,
        scale_log2,
    )
    return out
