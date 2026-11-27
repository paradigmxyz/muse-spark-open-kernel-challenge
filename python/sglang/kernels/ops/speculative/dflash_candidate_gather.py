# SPDX-License-Identifier: Apache-2.0
"""Lossless, single-collective exchange of DFlash candidate metadata.

The packet contains FP32 score bits, both words of each int64 token ID,
and optionally one FP32 log-partition per row. No arithmetic is performed
on scores in transit. Selection and the partition reduction stay in PyTorch.
"""

from typing import Callable, Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_candidates(
    Scores,
    Ids,
    Partition,
    Packet,
    NROWS: tl.constexpr,
    K: tl.constexpr,
    SCORE_S0: tl.constexpr,
    SCORE_S1: tl.constexpr,
    ID_S0: tl.constexpr,
    ID_S1: tl.constexpr,
    PARTITION_S0: tl.constexpr,
    VOCAB_START: tl.constexpr,
    HAS_PARTITION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slots: tl.constexpr = K + HAS_PARTITION
    packet_width: tl.constexpr = 3 * K + HAS_PARTITION
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offset // slots
    col = offset % slots
    valid = row < NROWS
    candidate = valid & (col < K)

    score = tl.load(
        Scores + row * SCORE_S0 + col * SCORE_S1, candidate, other=0
    ).to(tl.float32)
    token_id = tl.load(
        Ids + row * ID_S0 + col * ID_S1, candidate, other=0
    ).to(tl.int64)
    token_id = token_id + tl.full((), VOCAB_START, tl.int64)
    dst = row * packet_width + col
    tl.store(Packet + dst, score.to(tl.int32, bitcast=True), candidate)
    tl.store(Packet + dst + K, token_id.to(tl.int32), candidate)
    tl.store(Packet + dst + 2 * K, (token_id >> 32).to(tl.int32), candidate)

    if HAS_PARTITION:
        partition = tl.load(
            Partition + row * PARTITION_S0, valid & (col == K), other=0
        )
        tl.store(
            Packet + row * packet_width + 3 * K,
            partition.to(tl.int32, bitcast=True),
            valid & (col == K),
        )


@triton.jit
def _unpack_scores(
    Packet,
    Scores,
    Partition,
    NROWS: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    PACKET_S0: tl.constexpr,
    PACKET_S1: tl.constexpr,
    HAS_PARTITION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slots: tl.constexpr = K + HAS_PARTITION
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offset // (WORLD * slots)
    rank_slot = offset % (WORLD * slots)
    rank = rank_slot // slots
    col = rank_slot % slots
    valid = row < NROWS
    packet_row = rank * NROWS + row
    packet_col = tl.where(col < K, col, 3 * K)
    word = tl.load(
        Packet + packet_row * PACKET_S0 + packet_col * PACKET_S1, valid, other=0
    )
    value = word.to(tl.float32, bitcast=True)
    tl.store(Scores + row * (WORLD * K) + rank * K + col, value, valid & (col < K))
    if HAS_PARTITION:
        tl.store(Partition + row * WORLD + rank, value, valid & (col == K))


@triton.jit
def _select_ids(
    Packet,
    Selection,
    Output,
    NROWS: tl.constexpr,
    K: tl.constexpr,
    OUT_K: tl.constexpr,
    PACKET_S0: tl.constexpr,
    PACKET_S1: tl.constexpr,
    SELECTION_S0: tl.constexpr,
    SELECTION_S1: tl.constexpr,
    HAS_PARTITION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offset // OUT_K
    col = offset % OUT_K
    valid = row < NROWS
    selected = tl.load(
        Selection + row * SELECTION_S0 + col * SELECTION_S1, valid, other=0
    )
    rank = selected // K
    local_col = selected % K
    src = (rank * NROWS + row) * PACKET_S0 + local_col * PACKET_S1
    lo = tl.load(Packet + src + K * PACKET_S1, valid, other=0)
    hi = tl.load(Packet + src + 2 * K * PACKET_S1, valid, other=0)
    token_id = (hi.to(tl.int64) << 32) | lo.to(tl.uint32).to(tl.int64)
    tl.store(Output + offset, token_id, valid)


def gather_candidate_topk(
    scores: torch.Tensor,
    ids: torch.Tensor,
    k: int,
    *,
    vocab_start: int,
    partition: Optional[torch.Tensor],
    all_gather: Callable,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Gather metadata once, retaining the original rank order and reductions.

    Called for CUDA FP16/BF16/FP32 scores, positive local K, int32/int64 IDs,
    and an optional FP32 partition. Other cases use the caller's stock path.
    Gather on dimension zero so SGLang does not need a rank-to-row transpose
    and copy. The kernels directly consume that rank-major layout, including
    strided collective outputs.
    """
    rows, local_k = scores.shape
    has_partition = partition is not None
    packet_width = 3 * local_k + int(has_partition)
    packet = torch.empty(
        (rows, packet_width), dtype=torch.int32, device=scores.device
    )
    if rows:
        _pack_candidates[(triton.cdiv(rows * (local_k + has_partition), 256),)](
            scores,
            ids,
            partition if has_partition else scores,
            packet,
            rows,
            local_k,
            *scores.stride(),
            *ids.stride(),
            partition.stride(0) if has_partition else 0,
            vocab_start,
            has_partition,
            256,
        )
    gathered = all_gather(packet, dim=0)
    # Empty rows have no values or selected IDs; any world size yields the
    # same empty result. The collective is still issued on every rank.
    world = gathered.shape[0] // rows if rows else 1
    gathered_scores = torch.empty(
        (rows, world * local_k), dtype=torch.float32, device=scores.device
    )
    gathered_partition = (
        torch.empty((rows, world), dtype=torch.float32, device=scores.device)
        if has_partition
        else None
    )
    if rows:
        _unpack_scores[
            (triton.cdiv(rows * world * (local_k + has_partition), 256),)
        ](
            gathered,
            gathered_scores,
            gathered_partition if has_partition else gathered_scores,
            rows,
            local_k,
            world,
            *gathered.stride(),
            has_partition,
            256,
        )
    top_scores, selection = torch.topk(gathered_scores, k, dim=-1)
    top_ids = torch.empty((rows, k), dtype=torch.int64, device=scores.device)
    if rows and k:
        _select_ids[(triton.cdiv(rows * k, 256),)](
            gathered,
            selection,
            top_ids,
            rows,
            local_k,
            k,
            *gathered.stride(),
            *selection.stride(),
            has_partition,
            256,
        )
    lse = (
        torch.logsumexp(gathered_partition, dim=-1) if has_partition else None
    )
    return top_ids, top_scores, lse
