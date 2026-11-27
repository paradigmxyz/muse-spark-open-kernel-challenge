"""Muse Spark gated attention for SM90 decode / verify steps in one JIT kernel launch."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

LOG2E = 1.4426950408889634
HEAD_DIM = 64
RMS_EPS = 1e-5
MAX_BATCH = 64
SUPPORTED_Q_LENS = (8,)

_BUILD_FLAGS = (
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
)

# TUNING TABLE: launch overrides per (batch, q_len, sliding, kv pairs), from H200 sweeps at
# the shapes this kernel was first benchmarked on (batch 1, 16 and 32, q_len 8, 80k context).
# At 132 SMs the batch-32 row equals _plan's result once keys span >= 8 tiles.
_TUNED: Dict[Tuple[int, int, bool, int], Dict[str, int]] = {
    (32, 8, True, 1): dict(n_splits=8, nc=1, coop=1),
    (1, 8, True, 1): dict(etrig=1),
}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_gated_attention_decode",
        cuda_files=["muse_spark/gated_attention_decode.cuh"],
        cuda_wrappers=[("run", "sglang::muse_gated_attention::run")],
        extra_cuda_cflags=list(_BUILD_FLAGS),
    )


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _plan(
    batch: int, pairs: int, q_len: int, window: int, max_pages: int, page: int, sms: int
) -> dict:
    target = 2 * sms
    if not window and 1 < batch <= MAX_BATCH:
        return dict(n_splits=max(1, target // pairs), flat=1, nc=1)
    keys_max = min(window + q_len - 1, max_pages * page) if window else max_pages * page
    tiles = max(1, (keys_max + 63) // 64)
    reqs = batch * pairs
    if not window:
        n = max(1, min(tiles, ((target * 21) // 22) // reqs))
        return dict(n_splits=n, flat=0, nc=max(1, min(n, 8)))
    # Sliding: one CTA per SM measured faster at 16 requests, two at 32; 24 splits the two.
    n = max(1, min(tiles, (sms if 16 <= reqs < 24 else target) // reqs))
    return dict(n_splits=n, flat=0, nc=1, coop=1)


def launch_plan(
    batch: int,
    q_len: int,
    num_kv_heads: int,
    window: int,
    max_pages: int,
    page: int,
    sms: int,
) -> dict:
    pairs = num_kv_heads // 2
    plan = _plan(batch, pairs, q_len, window, max_pages, page, sms)
    tuned = _TUNED.get((batch, q_len, bool(window), pairs))
    if tuned:
        plan = dict(plan, **tuned)
    n_splits, flat = plan["n_splits"], plan["flat"]
    if flat:
        coop = n_splits * pairs <= 2 * sms
    else:
        coop = n_splits >= 64 and n_splits * batch * pairs <= 2 * sms
    coop = int(plan.get("coop", coop))
    bits = (coop << 1) | (int(plan.get("etrig", 0)) << 17)
    return dict(n_splits=n_splits, flat=flat, nc=plan["nc"], bits=bits)


class GatedAttentionUnavailable(RuntimeError):
    pass


class _Workspace:
    def __init__(self) -> None:
        self.acc: Dict[
            Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self.captured: Dict[
            Tuple[int, int], Tuple[Optional[int], Tuple[torch.Tensor, ...]]
        ] = {}
        self._owned: List[Tuple[torch.Tensor, ...]] = []
        self.spare: Dict[Tuple[int, int], Tuple[torch.Tensor, ...]] = {}
        self.rope: Dict[Tuple[int, float], torch.Tensor] = {}
        self.unit: Dict[int, torch.Tensor] = {}
        self._retired: List[torch.Tensor] = []

    @staticmethod
    def _check_not_capturing(what: str) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"gated attention {what} must be sized before CUDA-graph capture (run eagerly first)"
            )

    @staticmethod
    def _new(rows: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
        return (
            torch.zeros(rows * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(rows, dtype=torch.float32, device=device),
            torch.zeros(max(rows, 1 << 15), dtype=torch.int32, device=device),
        )

    def _captured(self, rows: int, device: torch.device, layer_index: Optional[int]):
        key = (device.index, torch.cuda.current_stream(device).cuda_stream)
        last, cur = self.captured.get(key, (None, None))
        if (
            cur is None
            or layer_index is None
            or last is None
            or layer_index <= last
            or cur[0].numel() < rows * HEAD_DIM
        ):
            spare = self.spare.pop(key, None)
            fits = spare is not None and spare[0].numel() >= rows * HEAD_DIM
            cur = spare if fits else self._new(rows, device)
            self._owned.append(cur)
        self.captured[key] = (layer_index, cur)
        return cur

    def accumulators(
        self,
        rows: int,
        device: torch.device,
        capture_rows: int = 0,
        layer_index: Optional[int] = None,
    ):
        if torch.cuda.is_current_stream_capturing():
            return self._captured(max(rows, capture_rows), device, layer_index)
        key = (device.index, torch.cuda.current_stream(device).cuda_stream)
        cur = self.acc.get(key)
        if cur is None or cur[0].numel() < rows * HEAD_DIM:
            if cur is not None:
                self._retired.extend(cur)
            cur = self.acc[key] = self._new(max(rows, 1 << 15), device)
        spare = self.spare.get(key)
        if capture_rows and (
            spare is None or spare[0].numel() < capture_rows * HEAD_DIM
        ):
            self.spare[key] = self._new(capture_rows, device)
        return cur

    def inv_freq(self, theta: float, device: torch.device) -> torch.Tensor:
        key = (device.index, float(theta))
        t = self.rope.get(key)
        if t is None:
            self._check_not_capturing("RoPE table")
            if theta:
                exponents = (
                    torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM
                )
                t = (1.0 / theta**exponents).float().contiguous()
            else:
                t = torch.zeros(HEAD_DIM // 2, dtype=torch.float32, device=device)
            self.rope[key] = t
        return t

    def unit_scale(self, device: torch.device) -> torch.Tensor:
        t = self.unit.get(device.index)
        if t is None:
            self._check_not_capturing("unit scale")
            t = torch.ones((), dtype=torch.float32, device=device)
            self.unit[device.index] = t
        return t


_WORKSPACE = _Workspace()


def gated_attention_decode_supported(
    *,
    batch: int,
    q_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    eps: float,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
) -> bool:
    rows = k_cache.numel() // max(1, num_kv_heads * head_dim)
    return (
        k_cache.is_cuda
        and torch.cuda.get_device_capability(k_cache.device)[0] == 9
        and head_dim == HEAD_DIM
        and eps == RMS_EPS
        and q_len in SUPPORTED_Q_LENS
        and num_q_heads == 8 * num_kv_heads
        and num_kv_heads % 2 == 0
        and num_kv_heads & (num_kv_heads - 1) == 0
        and 1 <= batch <= MAX_BATCH
        and batch * (num_kv_heads // 2) <= 4096
        and page_size > 0
        and page_size & (page_size - 1) == 0
        and k_cache.dtype == torch.float8_e4m3fn
        and k_cache.numel() < (1 << 32)
        and rows < (1 << 31)
        and page_table.numel() < (1 << 31)
    )


def muse_spark_gated_attention_decode(
    qkv: torch.Tensor,
    seq_lens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    q_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    page_size: int,
    window: int,
    rope_theta: float,
    softmax_scale: float,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    layer_index: Optional[int] = None,
) -> torch.Tensor:
    tokens = qkv.shape[0]
    batch = seq_lens.shape[0]
    device = qkv.device
    assert (
        tokens == batch * q_len and qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1
    )
    assert seq_lens.dtype == torch.int32 and cache_loc.dtype == torch.int64
    assert positions is None or (
        positions.dtype == torch.int64 and positions.numel() == tokens
    )
    assert cos_sin_cache is None or (
        cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.shape[-1] == HEAD_DIM
    )
    assert (
        page_table.dtype == torch.int32
        and k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    )
    out = torch.empty(
        (tokens, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    plan = launch_plan(
        batch,
        q_len,
        num_kv_heads,
        window,
        page_table.shape[1],
        page_size,
        _num_sms(device.index),
    )
    pairs = num_kv_heads // 2
    try:
        module = _jit_module()
        ws_acc, ws_l, ws_cnt = _WORKSPACE.accumulators(
            batch * pairs * plan["nc"] * q_len * 16,
            device,
            capture_rows=batch * pairs * 8 * q_len * 16,
            layer_index=layer_index,
        )
        unit = _WORKSPACE.unit_scale(device)
        inv_freq = _WORKSPACE.inv_freq(rope_theta, device)
    except Exception as e:
        raise GatedAttentionUnavailable(str(e)) from e
    module.run(
        qkv,
        seq_lens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        unit if k_scale is None else k_scale,
        unit if v_scale is None else v_scale,
        inv_freq,
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        batch,
        q_len,
        num_q_heads,
        num_kv_heads,
        page_size,
        window,
        1 if rope_theta else 0,
        plan["n_splits"],
        plan["flat"],
        plan["nc"],
        softmax_scale * LOG2E,
        plan["bits"],
        q_len,
        positions,
        cos_sin_cache if rope_theta else None,
    )
    return out
