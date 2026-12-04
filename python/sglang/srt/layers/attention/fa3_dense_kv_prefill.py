"""Host geometry for the bounded FA3 dense-KV prefill path."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DenseKVPrefillPlan:
    packed_offsets: torch.Tensor
    max_tokens: int
    total_tokens: int


_MAX_GATHER_BYTES = 64 * 1024 * 1024
# Every request must amortize the gather. This also excludes one-token
# decode rows when a breakable prefill graph maps MIXED to EXTEND.
_MIN_QUERY_TOKENS = 1024


def build_dense_kv_prefill_plan(
    seq_lens_cpu: torch.Tensor,
    query_lens: list[int],
    cu_seqlens_k: torch.Tensor,
    window_left: int,
    row_bytes: int,
) -> DenseKVPrefillPlan | None:
    """Build the exact per-request K suffix lengths from existing host metadata."""
    if (
        seq_lens_cpu is None
        or query_lens is None
        or seq_lens_cpu.device.type != "cpu"
        or seq_lens_cpu.ndim != 1
        or seq_lens_cpu.numel() != len(query_lens)
        or not query_lens
        or min(query_lens) < _MIN_QUERY_TOKENS
    ):
        return None
    seq_lens = seq_lens_cpu.tolist()
    if any(seq_len < query_len for seq_len, query_len in zip(seq_lens, query_lens)):
        return None
    lengths = (
        seq_lens
        if window_left < 0
        else [
            min(seq_len, query_len + window_left)
            for seq_len, query_len in zip(seq_lens, query_lens)
        ]
    )
    total_tokens = sum(lengths)
    if total_tokens * row_bytes > _MAX_GATHER_BYTES:
        return None
    if window_left < 0:
        offsets = cu_seqlens_k
    else:
        offsets_cpu = [0]
        for length in lengths:
            offsets_cpu.append(offsets_cpu[-1] + length)
        offsets_host = torch.tensor(
            offsets_cpu, dtype=torch.int32, pin_memory=cu_seqlens_k.is_cuda
        )
        offsets = offsets_host.to(cu_seqlens_k.device, non_blocking=True)
    return DenseKVPrefillPlan(offsets, max(lengths), total_tokens)
