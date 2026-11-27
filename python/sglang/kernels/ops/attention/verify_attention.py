"""Single-launch decode / verify attention over a paged FP8 KV cache (SM90) instead of FA3's
scheduler-metadata, split-KV and combine kernels; see csrc/attention/verify_attention.cuh."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    cuda_stubs_dir,
    get_jit_cuda_arch,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEAD_DIM = 64
_BLOCK = 64  # page sizes: multiples of the kernel's 64-key TMA blocks
_GQA = 8  # q heads per KV head: one 64-row tile holds 8 tokens x 8 heads
_MAX_Q_LEN = 8
_MAX_WINDOW = 8192  # one cluster per (request, KV head) covers it; wider windows stay on FA3
_MAX_BATCH = 256  # full layers: kMaxBatch in the kernel
_GROUP = 9  # kGroup in the kernel
# Windowed: cluster sizes, largest first (a runtime argument: one build serves every batch).
_SPLITS = (16, 12, 8, 6, 4, 3, 2)

# Per device: (o [slots, 64, 64] f32, ml [slots, 64, 2] f32, counters [segments, groups + 1] i32)
_workspaces: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_retired: list = []  # outgrown workspaces stay alive: captured graphs still use them


@cache_once
def _is_sm90() -> bool:
    return not torch.version.hip and get_jit_cuda_arch().major == 9


@cache_once
def _jit_module(page_size: int, use_pdl: bool, windowed: bool) -> Module:
    if not _is_sm90():
        raise RuntimeError("verify_attention requires an SM90 (Hopper) GPU")
    args = make_cpp_args(page_size, use_pdl, windowed)
    cls = f"sglang::VerifyAttention<{args}>"
    return load_jit(
        "verify_attention",
        *args,
        cuda_files=["attention/verify_attention.cuh"],
        cuda_wrappers=[
            ("run", f"{cls}::run"),
            ("max_active_clusters", f"{cls}::max_active_clusters"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def _device_index(device: torch.device) -> int:
    index = torch.device(device).index
    return torch.cuda.current_device() if index is None else index


@cache_once
def _num_ctas(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@cache_once
def _num_splits(device_index: int, page_size: int, num_clusters: int) -> int:
    """Largest cluster size whose ``num_clusters`` clusters are all co-resident (no GPU work: capture-safe)."""
    module = _jit_module(page_size, is_arch_support_pdl(), True)
    for splits in _SPLITS:
        if num_clusters <= module.max_active_clusters(device_index, splits):
            return splits
    return 1


def _workspace(device: torch.device, segments: int):
    """Partial / counter buffers for ``segments`` (request, KV head) pairs; grown only outside graph capture."""
    index = _device_index(device)
    ctas = _num_ctas(index)
    ws = _workspaces.get(index)
    if ws is None or ws[0].shape[0] < ctas + segments or ws[2].shape[0] < segments:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "verify_attention workspace must be reserved before CUDA graph "
                "capture (prepare_verify_attention)"
            )
        dev = torch.device("cuda", index)
        segments = max(segments, 64 if ws is None else ws[2].shape[0])
        ws = (
            torch.empty(
                ctas + segments, 64, _HEAD_DIM, dtype=torch.float32, device=dev
            ),
            torch.empty(ctas + segments, 64, 2, dtype=torch.float32, device=dev),
            # a counter per merge group, then the segment's
            torch.zeros(
                segments, -(-ctas // _GROUP) + 1, dtype=torch.int32, device=dev
            ),
        )
        if index in _workspaces:
            _retired.append(_workspaces[index])
        _workspaces[index] = ws
    return ws


@cache_once
def _no_workspace(device_index: int):
    """Empty stand-ins for the windowed path, which merges in its cluster (no allocation: safe in a capture)."""
    dev = torch.device("cuda", device_index)
    return (
        torch.empty(0, 64, _HEAD_DIM, dtype=torch.float32, device=dev),
        torch.empty(0, 64, 2, dtype=torch.float32, device=dev),
        torch.empty(0, 1, dtype=torch.int32, device=dev),
    )


def prepare_verify_attention(
    device: torch.device,
    page_size: int,
    max_batch: int,
    num_kv_heads: int,
    windowed: bool = True,
) -> None:
    """Build the kernels, reserve the workspace and pick the cluster sizes for up to ``max_batch`` requests (before graph capture)."""
    if not _is_sm90() or page_size % _BLOCK:
        return
    index = _device_index(device)
    _jit_module(page_size, is_arch_support_pdl(), False)
    _workspace(device, max_batch * num_kv_heads)
    for batch in range(1, max_batch + 1) if windowed else ():
        _num_splits(index, page_size, batch * num_kv_heads)


def _aligned_rows(t: torch.Tensor) -> bool:
    """Unit inner stride and 16-byte-aligned rows."""
    return (
        t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(stride % 16 == 0 for stride in t.stride()[:-1])
    )


def _slot_major_pages(cache: torch.Tensor) -> bool:
    """Slots contiguous within a page (slot = page * page_size + offset; not HND)."""
    return _aligned_rows(cache) and cache.stride(0) == cache.shape[1] * cache.stride(1)


def verify_attention_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    max_q_len: int,
    window_left: int = -1,
    softcap: float = 0.0,
    v_cache: Optional[torch.Tensor] = None,
    batch: int = 0,
) -> bool:
    """SM90, e4m3 q / KV, head_dim 64, GQA 8, page size % 64 == 0, q_len <= 8, no softcap; window <= 8192 or
    full (< 0) with <= 256 requests."""
    return (
        _is_sm90()
        and q.is_cuda
        and q.dim() == 3
        and k_cache.dim() == 4
        and q.dtype == torch.float8_e4m3fn
        and k_cache.dtype == torch.float8_e4m3fn
        and q.shape[-1] == _HEAD_DIM
        and k_cache.shape[-1] == _HEAD_DIM
        and k_cache.shape[1] % _BLOCK == 0
        and q.shape[1] == _GQA * k_cache.shape[2]
        and (v_cache is None or v_cache.shape == k_cache.shape)
        and (v_cache is None or v_cache.dtype == k_cache.dtype)
        and _aligned_rows(q)
        and _slot_major_pages(k_cache)
        and (v_cache is None or _slot_major_pages(v_cache))
        and 1 <= max_q_len <= _MAX_Q_LEN
        and (window_left <= _MAX_WINDOW if window_left >= 0 else batch <= _MAX_BATCH)
        and not softcap
    )


def verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window_left: int = -1,
    out: Optional[torch.Tensor] = None,
    fuse: Optional[tuple] = None,
) -> torch.Tensor:
    """Causal attention over a paged FP8 KV cache, bf16 out: token i of a request with n cached keys (the step's
    included) sits at pos = n - q_len + i and sees [pos - window_left, pos] (window_left < 0: all). ``fuse = (qkv,
    positions, cos_sin, eps)`` (q: qkv's bytes) adds FusedQKNorm (kv_store) before, FusedRMSNormGate after, bitwise."""
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    page_size = k_cache.shape[1]
    index = _device_index(q.device)
    segments = cache_seqlens.shape[0] * k_cache.shape[2]
    fz = (0, 0, 0.0, 0)
    if fuse is not None:  # sum orders: Triton BLOCK_M 8 (1024 rows on), 16 B lanes
        qkv, pos, cs, eps = fuse
        t, hk = qkv.shape[0], k_cache.shape[2]
        bm8, e8 = t * 10 * hk >= 1024, t * hk > 2 * _num_ctas(index)
        assert window_left >= 0 and pos.dtype == torch.int64  # (full layers: unfused)
        cs = 0 if cs is None else cs.data_ptr()
        fz = (pos.data_ptr(), cs, eps, 1 | 2 * bm8 | 4 * e8)
    windowed = window_left >= 0
    if windowed:
        grid, ws = _num_splits(index, page_size, segments), _no_workspace(index)
    else:
        grid, ws = _num_ctas(index), _workspace(q.device, segments)
    _jit_module(page_size, is_arch_support_pdl(), windowed).run(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        *ws,
        softmax_scale,
        window_left,
        grid,
        *fz,
    )
    return out
