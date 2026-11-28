"""Muse Spark gated attention for a target verify step on Hopper, one kernel per layer with stock's dtypes at each step.

Portions adapted from vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e, Apache License 2.0); notices are
in attn_x1.cuh.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

BLOCK = 8
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
QKV_WIDTH = (2 * NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
MAX_BATCH = 32  # workspace and tree rows are sized for it; larger verify batches take stock's attention
LOG2E = 1.4426950408889634
FLAT_SHARE = 620
TREE_CHAIN = 0xFF7F3F1F0F070301 - (1 << 64)
ONE_SHARE = 614
# Key splits of sliding layers per batch size: they change only the summation order (fixed per batch size).
_SLIDING_SPLITS = {1: 15, 2: 15, 3: 15, 4: 14, 6: 10, 8: 7, 12: 5, 16: 4, 24: 3, 32: 2}
_WORKSPACE_ROWS = 1 << 16
_SLOT_ROWS = BLOCK * NUM_Q_HEADS
_QK_NORM_ROWS = NUM_Q_HEADS + NUM_KV_HEADS
_workspaces: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_device_ok: dict[int, bool] = {}
_cluster_cap: dict[tuple[int, int], int] = {}


@cache_once
def _jit_module() -> Module:
    module = load_jit(
        "muse_spark_attn_x1",
        cuda_files=["muse_spark/attn_x1.cuh"],
        cuda_wrappers=[
            ("muse_spark_attn_x1_setup", "muse_spark_attn_x1_setup"),
            ("muse_spark_attn_x1_clusters", "muse_spark_attn_x1_clusters"),
            ("muse_spark_attn_x1_run", "muse_spark_attn_x1_run"),
            ("muse_spark_attn_x1_tree", "muse_spark_attn_x1_tree"),
        ],
    )
    module.muse_spark_attn_x1_setup()
    return module


def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def attn_x_available(device: torch.device) -> bool:
    """Whether ``device`` can run the kernel (sm_90; SM count and residency checked)."""
    if not torch.cuda.is_available():
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _device_ok:
        sms = _sm_count(index)
        ok = (
            torch.cuda.get_device_capability(index) == (9, 0)
            and (MAX_BATCH + 2 * sms) * _SLOT_ROWS <= _WORKSPACE_ROWS
            and BLOCK * MAX_BATCH <= 16 * sms
        )
        if ok:
            with torch.cuda.device(index):
                ok = bool(_jit_module().muse_spark_attn_x1_setup())
        _device_ok[index] = ok
    return _device_ok[index]


def attn_x_bind(device: torch.device) -> None:
    """Allocate the workspace of ``device`` once, outside any graph."""
    key = str(device)
    if key not in _workspaces:
        n = _WORKSPACE_ROWS
        _workspaces[key] = (
            torch.zeros(n * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )


def qk_norm_lanes(tokens: int) -> Optional[int]:
    from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import _triton_config

    block_m, num_warps = _triton_config(_QK_NORM_ROWS * tokens)
    lanes = block_m * HEAD_DIM // (32 * num_warps)
    return lanes if lanes in (2, 4) and block_m * HEAD_DIM == lanes * 32 * num_warps else None


def _norm_gate_8(tokens: int, sms: int) -> bool:
    return tokens * NUM_Q_HEADS * (HEAD_DIM * 2 // 8) > sms * 256


def _plan(batch: int, window: int, table_width: int, sms: int, device_index: int) -> tuple[int, int, int, int, int, bool, int]:
    if batch == 1 and not window:
        tiles = max(1, (table_width + 63) // 64)
        splits = max(1, min(tiles, 2 * sms * 21 // 22))
        return splits, 0, splits, int(64 <= splits <= 2 * sms), 6, False, ONE_SHARE
    if not window:
        return 2 * sms, 1, 1, 1, 6, False, FLAT_SHARE
    if batch == 1 and _clusters_fit(16, 1, device_index):
        return 16, 0, 16, 2, 6, True, 0
    splits = _SLIDING_SPLITS.get(batch, max(1, round(58 / batch)))
    span = (window + BLOCK - 1 + 2 * 127) // 128
    tight = -(-span // -(-span // splits))
    for s in (splits, tight):
        if _clusters_fit(s, batch, device_index):
            return s, 0, s, 2, 7, True, 0
    return splits, 0, splits, 1, 7, True, 0


def attn_x_tree(commit: bool, batch: int, *fields) -> None:
    """Launch tree_begin_kernel or tree_commit_kernel; ``fields`` are its struct, in order, unchecked."""
    values = [0 if f is None else f.data_ptr() if isinstance(f, torch.Tensor) else int(f) for f in fields]
    stream = torch.cuda.current_stream().cuda_stream
    _jit_module().muse_spark_attn_x1_tree(torch.tensor(values, dtype=torch.int64), int(commit), batch, stream)


def _clusters_fit(splits: int, batch: int, device_index: int) -> bool:
    key = (device_index, splits)
    if key not in _cluster_cap:
        with torch.cuda.device(device_index):
            _cluster_cap[key] = int(_jit_module().muse_spark_attn_x1_clusters(splits))
    return _cluster_cap[key] >= batch * NUM_KV_HEADS


def scale_log2(softmax_scale: float) -> float:
    """FA3's ``float(float(softmax_scale) * M_LOG2E)``."""
    return struct.unpack("f", struct.pack("f", softmax_scale))[0] * LOG2E


def attn_x_forward(
    *,
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    window: int,
    softmax_scale: float,
    tree: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gated attention of a verify step; stores the new K / V at ``cache_loc`` (never row 0)."""
    run = _jit_module().muse_spark_attn_x1_run
    device = qkv.device
    batch = cache_seqlens.shape[0]
    if qkv.data_ptr() & 15 or not qkv.is_contiguous():
        qkv = qkv.contiguous().clone()
    sms = _sm_count(device)
    splits, flat, copies, coop, lgc, head_ctas, share = _plan(batch, window, page_table.shape[1], sms, device.index)
    tokens = batch * BLOCK
    lanes = qk_norm_lanes(tokens)
    rope = positions is not None
    if rope and (positions.dtype != torch.int64 or not positions.is_contiguous() or positions.data_ptr() & 15):
        positions = positions.to(torch.int64).contiguous().clone()
    out = torch.empty((tokens, NUM_Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=device)
    ws_acc, ws_l, ws_cnt = _workspaces[str(device)]
    run(
        qkv,
        cache_seqlens,
        cache_loc,
        k_cache.view(-1, NUM_KV_HEADS, HEAD_DIM),
        v_cache.view(-1, NUM_KV_HEADS, HEAD_DIM),
        page_table,
        k_scale.view(1),
        v_scale.view(1),
        positions,
        cos_sin_cache,
        tree,
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        window,
        splits,
        flat,
        copies,
        coop,
        share,
        scale_log2(softmax_scale),
        lgc,
        int(head_ctas),
        int(lanes == 4),
        int(_norm_gate_8(tokens, sms)),
        torch.cuda.current_stream(device).cuda_stream,
    )
    return out
