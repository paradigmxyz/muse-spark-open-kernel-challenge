"""KV-split count for FA3 prefill calls with few query tiles (later turns).

FA3's own count rounds badly there: 90 tiles on 132 SMs get 2, two rounds and no
gain. plan() picks an eager prefill forward's count; kwargs() sets it through
FA3's scheduler metadata unless FA3's own count is higher (captured forwards keep
stock's calls). Outputs differ in last bits, as stock's do between batch shapes.
SGLANG_ENABLE_FA3_SPLIT_FILL=0: off.
"""

import bisect
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# FA3's Hopper tile for FP8 K / V at head dim <= 64 (flash-attention
# hopper/tile_size.h): rows of one query tile, keys of one block.
TILE_ROWS, KEY_BLOCK = 192, 160
# What a split call costs over the unsplit one, in key blocks (measured on H200):
# fixed, and per tile and split (a partial output, written and read back).
CALL_COST, SPLIT_COST = 22, 0.026
# The count is set only where it saves this share of the unsplit call.
MIN_GAIN = 0.1
# The num_splits of every call set here (it sizes FA3's partial buffers) and so
# the largest count.
MAX_SPLITS = 8
# Calls with more tiles per SM than this keep FA3's own count.
MAX_TILES_PER_SM = 5


def makespan(groups, splits: int, num_sm: int) -> float:
    """Key blocks until the last of num_sm thread blocks ends; FA3 hands out tiles
    longest first. groups: (tiles, key blocks) per request, longest first."""
    free = [(0.0, num_sm)]  # (from when, thread blocks), by time
    for tiles, blocks in groups:
        left = tiles * splits
        while left:
            at, n = free.pop(0)
            run = min(n, left)
            if n > run:
                free.insert(0, (at, n - run))
            bisect.insort(free, (at + blocks / splits, run))
            left -= run
    return free[-1][0]


def split_count(groups, num_sm: int) -> int:
    """The KV-split count of a call with these requests; 1: FA3's own."""
    tiles = sum(t for t, _ in groups)
    # Under 0.8 tiles per SM FA3 splits the call itself (hopper/heuristics.h), so
    # the fixed cost is already paid.
    call = CALL_COST if tiles >= 0.8 * num_sm else 0
    cost, splits = min(
        (
            (makespan(groups, s, num_sm) + call + SPLIT_COST * tiles * s, s)
            # FA3's own count never exceeds a request's key blocks; nor this one.
            for s in range(2, min(MAX_SPLITS, groups[-1][1]) + 1)
        ),
        default=(float("inf"), 1),
    )
    return splits if cost <= (1 - MIN_GAIN) * makespan(groups, 1, num_sm) else 1


class FA3SplitFill:
    """The split count of one FlashAttentionBackend's eager prefill forwards."""

    def __init__(self, backend):
        self.num_kv_heads = backend.num_kv_heads
        self.rows_per_token = backend.num_attention_heads // backend.num_kv_heads
        self.compute = backend._compute_scheduler_metadata
        device = backend.device
        self.num_sm = torch.cuda.get_device_properties(device).multi_processor_count

    @classmethod
    def create(cls, backend) -> Optional["FA3SplitFill"]:
        """None off the tile the constants above describe, or where FA3's metadata
        is not laid out as kwargs() reads it."""
        device = backend.device
        if (
            backend.kv_cache_dtype != torch.float8_e4m3fn
            or backend.head_dim > 64
            or torch.cuda.get_device_capability(device)[0] != 9
        ):
            return None
        self = cls(backend)
        # Probe one tile on a long key range: FA3's metadata must start with the 3
        # asked for, then the tile count 1. A failure must not stop the server.
        try:
            tokens, keys = TILE_ROWS // self.rows_per_token, KEY_BLOCK * self.num_sm
            at = {"dtype": torch.int32, "device": device}
            lens = torch.tensor([keys], **at), torch.tensor([0, tokens], **at)
            probe = self.compute(1, keys, *lens, q_len=tokens, cap=3)
            if probe.numel() == self._size(1) and probe[[0, 4]].tolist() == [3, 1]:
                return self
        except Exception as exc:  # noqa: BLE001
            logger.warning("fa3_split_fill: metadata probe failed (%r)", exc)
        logger.warning("fa3_split_fill: unknown FA3 metadata layout; FA3's own count")
        return None

    @staticmethod
    def _size(batch: int) -> int:
        """FA3 metadata entries (causal): four per-request vectors and a counter."""
        return 4 * (-(-batch // 4) * 4) + 1

    def plan(self, metadata, forward_batch) -> None:
        """Before an eager prefill forward: its count into metadata (0: FA3's own)."""
        new, keys = forward_batch.extend_seq_lens_cpu, forward_batch.seq_lens_cpu
        splits = 1
        if new is not None and keys is not None:
            # (tiles, key blocks) of the requests with queries, longest first
            groups = sorted(
                (
                    (
                        self.num_kv_heads * -(-n * self.rows_per_token // TILE_ROWS),
                        -(-k // KEY_BLOCK),
                    )
                    for n, k in zip(new, keys.tolist())
                    if n > 0
                ),
                key=lambda group: -group[1],
            )
            tiles = sum(t for t, _ in groups)
            # With fewer tiles FA3's own count can pass MAX_SPLITS: it stays FA3's.
            if self.num_sm / MAX_SPLITS <= tiles <= MAX_TILES_PER_SM * self.num_sm:
                splits = split_count(groups, self.num_sm)
        # FA3's combine reads num_splits partials: the count stays inside them.
        assert splits <= MAX_SPLITS
        metadata.extend_num_splits = splits if splits > 1 else 0
        metadata.extend_scheduler_metadata = None

    def kwargs(self, metadata, cache_seqlens, cu_seqlens_q, max_seqlen_q) -> dict:
        """The count's arguments for one FA3 call of the planned forward ({}: FA3's
        own); the first call computes the metadata, the rest share it."""
        if metadata.extend_scheduler_metadata is None:
            batch = cu_seqlens_q.shape[0] - 1
            # The forward keeps its count only if every check below passes.
            planned, metadata.extend_num_splits = metadata.extend_num_splits, 0
            if torch.cuda.is_current_stream_capturing():
                return {}
            scheduler_metadata = self.compute(
                batch,
                metadata.max_seq_len_k,
                cache_seqlens,
                cu_seqlens_q,
                q_len=max_seqlen_q,
                cap=MAX_SPLITS,
            )
            if scheduler_metadata.numel() != self._size(batch):
                return {}
            # Its first batch entries are FA3's own counts under the cap (never under
            # stock's). One above the plan is neither stock's nor ours: stock's calls.
            counts = scheduler_metadata[:batch]
            if max(counts.tolist()) > planned:
                return {}
            counts.fill_(planned)
            metadata.extend_num_splits = planned
            metadata.extend_scheduler_metadata = scheduler_metadata
        return {
            "scheduler_metadata": metadata.extend_scheduler_metadata,
            "num_splits": MAX_SPLITS,
        }
