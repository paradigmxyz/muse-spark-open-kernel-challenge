# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright vjeux
# Adapted from https://github.com/vjeux/okc-2026 (commit f35a41e, muse_prefill_layer.py): the persistent MoE kernel's
# host side. Modified for SGLang: muse_spark_sm90_moe's WGS weight layout, the TP/EP expert slice, the pre-expert norm fold
# and the fallback to muse_spark_sm90_moe.
"""Muse Spark routed experts for long prefill chunks on Hopper (kernels/jit/csrc/muse_spark/sm90_moe_prefill.cu).

A persistent, warp-specialized grouped NVFP4 x BF16 kernel: (token, local expert) rows are gathered into per-expert
tiles of up to 256 rows, both expert GEMMs run from one work queue (1 producer + 2 consumer warpgroups, wgmma with the
dequantized weights as the register operand), and a combine kernel applies the post-expert norm and the routing
weights. It reads the expert weights in muse_spark_sm90_moe's WGS layout, so decode and prefill share one copy.

Derived from vjeux/okc-2026 muse_prefill_layer.py (Apache License 2.0).
Disable with SGLANG_ENABLE_MUSE_SPARK_SM90_MOE_PREFILL=0; SGLANG_OPT_MUSE_SPARK_SM90_MOE_PREFILL_MIN_T sets the smallest chunk (default 385).
The caller folds the pre-expert RMSNorm into the gather (forward(..., pre_norm_weight=<the norm's effective weight>,
pre_norm_eps=<its eps>)); the gather reproduces F.rms_norm's arithmetic, so the result is
bit-identical to running the norm first.
"""

from __future__ import annotations

import functools

import torch

from sglang.kernels.ops.moe import muse_spark_sm90_moe_prefill as moe_prefill_op
from sglang.srt.environ import envs
from sglang.srt.utils.common import is_cuda

_LOCAL_EXPERTS = 32
_TOP_K = 8
_FINE_MIN_T = 2048  # from this many tokens, an expert's remainder tile rounds to 32 rows (plan and kernel agree)
_MIN_TILE_ROWS = 32
_TILE_SLACK = 64
_PAD_ROWS = 256  # per-expert row allowance for tile padding


def enabled() -> bool:
    """NVIDIA SM90 only, unless disabled with SGLANG_ENABLE_MUSE_SPARK_SM90_MOE_PREFILL=0: chunks of at least min_tokens() tokens
    run this kernel."""
    if not envs.SGLANG_ENABLE_MUSE_SPARK_SM90_MOE_PREFILL.get() or not is_cuda():
        return False
    return torch.cuda.get_device_capability() == (9, 0)


def min_tokens() -> int:
    """Smallest chunk for this kernel (SGLANG_OPT_MUSE_SPARK_SM90_MOE_PREFILL_MIN_T, at least 257); smaller batches
    run muse_spark_sm90_moe's token path. The floor is not a kernel limit: it keeps batches of up to 256 rows, which
    include the decode and verify batches the token path was validated on, off this kernel whatever the override."""
    return max(257, envs.SGLANG_OPT_MUSE_SPARK_SM90_MOE_PREFILL_MIN_T.get())


_scratch: dict = {}


def _capacity() -> int:
    """The scratch's initial capacity in tokens: the largest prefill batch the schedule allows (as the FlashInfer
    CUTLASS MoE runner sizes its buffers). A larger batch grows the scratch, outside graph capture."""
    from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens

    return max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens


def _int_scratch(device: torch.device, t: int) -> torch.Tensor:
    """One int32 scratch per device, shared by every layer (layers run one after another on one stream): lid, pos,
    rrow ([T, 8] each), tiles ([max tiles, 4]), cnt / offsets / rows (32 each), ntiles, and the zeroed counters (work
    queue + per-tile GEMM1 completion). Sliced by T, so a CUDA graph captured for any T up to the capacity keeps fixed
    addresses."""
    buf = _scratch.get(device)
    need = _int_words(t)
    if buf is None or buf.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Muse Spark SM90 prefill MoE: scratch for T={t} must be allocated before graph capture"
            )
        buf = torch.empty(need, dtype=torch.int32, device=device)
        _scratch[device] = buf
    return buf


def _tiles_max(t: int) -> int:
    return t * _TOP_K // _MIN_TILE_ROWS + _TILE_SLACK


def _int_words(t: int) -> int:
    return (
        3 * t * _TOP_K
        + 4 * _tiles_max(t)
        + 3 * _LOCAL_EXPERTS
        + 1
        + (1 + _tiles_max(t))
    )


def prepare(device: torch.device | None = None) -> None:
    """At model init, before CUDA graph capture (as muse_spark_sm90_attention.prepare): JIT-build the kernels and allocate the
    shared scratch."""
    device = device or torch.device("cuda", torch.cuda.current_device())
    moe_prefill_op.load()
    _consts(device)
    _int_scratch(device, _capacity())


@functools.lru_cache(maxsize=None)
def _consts(device: torch.device):
    nsm = torch.cuda.get_device_properties(device).multi_processor_count
    empty_b = torch.empty(0, dtype=torch.bfloat16, device=device)
    return nsm, empty_b


def max_rows(t: int) -> int:
    return t * _TOP_K + _LOCAL_EXPERTS * _PAD_ROWS


def forward(
    moe,
    x,
    topk_ids,
    topk_weights,
    post_norm_weight,
    pre_norm_weight=None,
    pre_norm_eps=None,
):
    """moe: muse_spark_sm90_moe.MuseSpark1xSm90ExpertWeights (WGS copies w13 / w2, global scales gs13 / gs2). x: [T, 4096] BF16 (already
    pre-expert normed unless pre_norm_weight is given). With pre_norm_eps (the fold): pre_norm_weight is the pre-expert
    norm's effective [4096] BF16 weight and the gather computes F.rms_norm(x, (4096,), pre_norm_weight, pre_norm_eps)
    bit for bit.
    Returns this rank's post-expert-normed, weighted expert sum, [T, 4096] BF16 (before the all-reduce)."""
    dev = x.device
    nsm, empty_b = _consts(dev)
    t = x.shape[0]
    ids = topk_ids.contiguous()
    if ids.dtype not in (torch.int32, torch.int64):
        ids = ids.to(torch.int32)
    # small buffers: slices of the shared scratch; the counters are zeroed in-stream (a memset node in a graph)
    buf = _int_scratch(dev, t)
    tm = _tiles_max(t)
    sizes = (
        t * _TOP_K,
        t * _TOP_K,
        t * _TOP_K,
        4 * tm,
        _LOCAL_EXPERTS,
        _LOCAL_EXPERTS,
        _LOCAL_EXPERTS,
        1,
        1 + tm,
    )
    lid, pos, rrow, tiles, cnt, offsets, rows, ntiles, zb = torch.split(
        buf[: sum(sizes)], sizes
    )
    lid, pos, rrow, tiles = (
        lid.view(t, _TOP_K),
        pos.view(t, _TOP_K),
        rrow.view(t, _TOP_K),
        tiles.view(tm, 4),
    )
    zb.zero_()
    moe_prefill_op.route(ids, moe.lmap, lid, pos, cnt)
    # large buffers: x and inter in tile layout, sized for the worst case (all 8 routes local), from the caching
    # allocator for the duration of the call: 2 x max_rows(T) x 8 KiB (y shares x's buffer)
    rows_max = max_rows(t)
    fine = 1 if t >= _FINE_MIN_T else 0
    xt = torch.empty((rows_max, 4096), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((rows_max, 4096), dtype=torch.bfloat16, device=dev)
    # y reuses x's buffer: GEMM2 rows of a tile are written after every GEMM1 n-tile of that tile is done with its x rows
    y = xt
    gw = pre_norm_weight.contiguous() if pre_norm_weight is not None else empty_b
    pn_eps = float(pre_norm_eps) if pre_norm_eps is not None else 0.0
    if pn_eps > 0:
        assert gw.dtype == torch.bfloat16 and gw.numel() == 4096, (
            "the fold takes the norm's [4096] BF16 effective weight"
        )
    moe_prefill_op.gather_plan(
        x.contiguous(),
        gw,
        lid,
        pos,
        cnt,
        xt,
        rrow,
        offsets,
        tiles,
        ntiles,
        rows,
        fine,
        pn_eps,
    )
    moe_prefill_op.fused(
        moe.w13,
        moe.w2,
        xt,
        inter,
        y,
        tiles,
        ntiles,
        moe.gs13,
        moe.gs2,
        nsm,
        moe_prefill_op.SMEM,
        zb[0:1],
        zb[1:],
        fine << 8,
    )
    out = torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)
    moe_prefill_op.combine(
        y, rrow, lid, topk_weights.to(torch.float32).contiguous(), post_norm_weight, out
    )
    return out
