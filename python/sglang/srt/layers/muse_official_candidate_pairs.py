# Copyright 2026. Apache-2.0; see SGLang LICENSE.
"""Lossless FP32-score/uint32-id transport for DFlash candidate gathering.

Only the communication representation changes. Scores retain all32 bits;
the admitted base-vocabulary IDs fit32 bits and are returned as int64.
Every invocation consumes live tensors; no payload or answer is cached.
"""
import torch
import triton as tr
import triton.language as tl


_WARMED = set()


def warm(values, local_ids, offset):
    # Metadata only: no tensor, payload, result or cross-call answer is retained.
    key = (values.device.index, tuple(values.shape), values.dtype,
           values.stride(), local_ids.dtype, local_ids.stride(), offset)
    if key in _WARMED:
        return
    local = pack(values, local_ids, offset)
    received = local.repeat(1, 8)
    indices = torch.zeros_like(local_ids, dtype=torch.int64)
    scores(received)
    selected_ids(received, indices)
    from sglang.srt.layers import muse_official_dflash_topk
    muse_official_dflash_topk.try_packed(received, values.shape[1])
    _WARMED.add(key)


@tr.jit
def _pack(V, IDS, OUT, N: tl.constexpr, K: tl.constexpr,
          VS0: tl.constexpr, VS1: tl.constexpr,
          IS0: tl.constexpr, IS1: tl.constexpr, OFFSET, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // K, i % K
    score = tl.load(V + row * VS0 + col * VS1, i < N * K, other=0)
    index = tl.load(IDS + row * IS0 + col * IS1, i < N * K, other=0)
    score_bits = score.to(tl.uint32, bitcast=True).to(tl.uint64)
    gid = (index.to(tl.int64) + OFFSET).to(tl.uint64)
    pair = (score_bits << 32) | gid
    tl.store(OUT + i, pair.to(tl.int64, bitcast=True), i < N * K)


@tr.jit
def _scores(PAIRS, OUT, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pair = tl.load(PAIRS + i, i < COUNT, other=0).to(tl.uint64, bitcast=True)
    score = (pair >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    tl.store(OUT + i, score, i < COUNT)


@tr.jit
def _ids(PAIRS, SEL, OUT, N: tl.constexpr, WIDTH: tl.constexpr,
         K: tl.constexpr, SS0: tl.constexpr, SS1: tl.constexpr,
         BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // K, i % K
    selected = tl.load(SEL + row * SS0 + col * SS1, i < N * K, other=0)
    pair = tl.load(PAIRS + row * WIDTH + selected, i < N * K, other=0)
    gid = (pair.to(tl.uint64, bitcast=True) & 0xFFFFFFFF).to(tl.int64)
    tl.store(OUT + i, gid, i < N * K)


def pack(values, local_ids, offset):
    # Use Torch's own conversion, including its nonfinite bit behavior.
    values = values.float()
    n, k = values.shape
    out = torch.empty((n, k), device=values.device, dtype=torch.int64)
    _pack[(tr.cdiv(n * k, 256),)](
        values, local_ids, out, n, k, *values.stride(), *local_ids.stride(),
        offset, 256, num_warps=4,
    )
    return out


def scores(pairs):
    # Preserve the original contiguous FP32 input to torch.topk, including ties.
    out = torch.empty(pairs.shape, device=pairs.device, dtype=torch.float32)
    _scores[(tr.cdiv(pairs.numel(), 256),)](pairs, out, pairs.numel(), 256, num_warps=4)
    return out


def selected_ids(pairs, indices):
    n, k = indices.shape
    out = torch.empty((n, k), device=indices.device, dtype=torch.int64)
    _ids[tr.cdiv(n * k, 256),](pairs, indices, out, n, pairs.shape[1], k, *indices.stride(), 256, num_warps=4)
    return out
