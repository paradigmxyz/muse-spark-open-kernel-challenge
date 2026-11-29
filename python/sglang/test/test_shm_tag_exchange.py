"""Unit tests for srt/managers/scheduler_components/shm_tag_exchange.py."""

import os
import sys
import time
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed
import torch.multiprocessing

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import shm_tag_exchange
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
    _broadcast_via_exchange,
)
from sglang.srt.managers.scheduler_components.shm_tag_exchange import ShmTagExchange
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.utils import stale_shm_cleanup
from sglang.test.test_utils import CustomTestCase

# Arbitrary, with both 32-bit halves non-zero: the shm row carries the digest folded.
_DIGEST = (7 << 32) | 5


def _queue(size: int) -> Queue:
    queue = Queue()
    for _ in range(size):
        queue.put(None)
    return queue


def _hicache_tp_rank(rank: int, extra_pools: int) -> UnifiedRadixCache:
    # Count i is i on one rank and i + 1 on the other, alternating, so the minimum is i.
    counts = [i + (rank if i % 2 else 1 - rank) for i in range(6 + extra_pools)]
    queues = [_queue(count) for count in counts[2:]]
    ready = SimpleNamespace(finish_event=SimpleNamespace(query=lambda: True))
    cache = object.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(write_back_duplicate_reclaim_digest=_DIGEST)
    cache.enable_storage = True
    cache.pp_rank, cache.pp_size, cache.pp_group = 0, 1, None
    cache.host_memory_mode = "cache"
    cache.attn_cp_group = cache.attn_tp_group = None
    cache.tp_group, cache.tp_world_size = torch.distributed.group.WORLD, 2
    cache.cache_controller = SimpleNamespace(
        ack_write_queue=[ready] * counts[0],
        ack_load_queue=[ready] * counts[1],
        prefetch_hit_queue=queues[0],
        ack_prefetch_queue=queues[1],
        ack_backup_queue=queues[2],
        host_mem_release_queue=queues[3],
        extra_host_mem_release_queues={
            f"extra{i}": queue for i, queue in enumerate(queues[4:])
        },
    )
    return cache


def _shm_names():
    # macOS caps POSIX shared-memory names at 30 bytes;
    # elsewhere keep the prefix the stale-shm sweep reclaims.
    if sys.platform == "darwin":
        return patch.object(stale_shm_cleanup, "_SGL_SHM_PREFIX", "s")
    return nullcontext()


def _sleep_on_idle(on: bool):
    return patch.object(
        shm_tag_exchange, "get_device", return_value=SimpleNamespace(sleep_on_idle=on)
    )


def _init(rank: int, init_file: str, world_size: int = 2) -> None:
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=world_size,
    )


def _sync_hicache_ready_counts(rank: int, init_file: str) -> None:
    _init(rank, init_file)
    try:
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            _sleep_on_idle(False),
            _shm_names(),
        ):
            # A row holds 6 ready counts, one more per extra host pool, and the folded
            # digest's 2 words: 8, 9 and 10 values here. The shm table holds 8.
            for extra_pools in (0, 1, 2):
                cache = _hicache_tp_rank(rank, extra_pools)
                want = list(range(6 + extra_pools))
                names = tuple(cache.cache_controller.extra_host_mem_release_queues)
                got = cache._sync_hicache_ready_counts()
                assert got == (want[0], want[1], tuple(want[2:]), names), (
                    extra_pools,
                    got,
                )
            exchange = cache._shm_count_exchange()
            assert exchange.seq == 1, f"{exchange.seq} rows went through shm, not 1"
            exchange.close()
    finally:
        shm_tag_exchange._EXCHANGES.clear()
        torch.distributed.destroy_process_group()


def _exchange_rounds(rank: int, init_file: str) -> None:
    _init(rank, init_file)
    group = torch.distributed.group.WORLD
    try:
        with envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True):
            # --sleep-on-idle keeps the gloo path: the other ranks would spin
            with _sleep_on_idle(True):
                assert shm_tag_exchange.get_shm_exchange(group, "idle") is None
            with _sleep_on_idle(False), _shm_names():
                exchange = shm_tag_exchange.get_shm_exchange(group, "rounds")
        assert isinstance(exchange, ShmTagExchange)
        # a broken protocol fails here instead of waiting out the 30-minute default
        exchange.timeout_s = 30.0
        try:
            # Five calls reuse each parity half of the table twice; rank 1 publishes
            # late on odd calls, so rank 0 waits there and runs ahead on even ones.
            for seq in range(1, 6):
                if rank == 1 and seq % 2:
                    time.sleep(0.05)
                rows = exchange.allgather([seq, 10 * seq + rank])
                assert rows == [[seq, 10 * seq], [seq, 10 * seq + 1]], (seq, rows)
            tp_group = SimpleNamespace(rank=rank, ranks=[0, 1], cpu_group=group)
            for reqs in ([], [{"rid": "a", "input_ids": [1, 2]}, "b"]):
                got = _broadcast_via_exchange(
                    reqs if rank == 0 else None, exchange=exchange, tp_group=tp_group
                )
                assert got == reqs, (rank, reqs, got)
        finally:
            exchange.close()
    finally:
        shm_tag_exchange._EXCHANGES.clear()
        torch.distributed.destroy_process_group()


@contextmanager
def _shm_on(rank: int, init_file: str, world_size: int = 2):
    """A gloo group with the shm exchange switched on, torn down on exit."""
    _init(rank, init_file, world_size)
    try:
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            _sleep_on_idle(False),
            _shm_names(),
        ):
            yield torch.distributed.group.WORLD
    finally:
        shm_tag_exchange._EXCHANGES.clear()
        torch.distributed.destroy_process_group()


def _missing_peer(rank: int, init_file: str) -> None:
    with _shm_on(rank, init_file) as group:
        exchange = shm_tag_exchange.get_shm_exchange(group, "missing")
        exchange.timeout_s = 1.0
        try:
            assert exchange.allgather([1]) == [[1], [1]]
            if rank == 0:
                # Rank 1 never publishes call 2: rank 0 must fail, not return a row
                # holding rank 1's value of call 1 (same parity half is call 0's).
                try:
                    exchange.allgather([2])
                    raise AssertionError("allgather returned without the peer")
                except RuntimeError as e:
                    assert "timed out" in str(e), e
            torch.distributed.barrier(group=group)
        finally:
            exchange.close()


def _single_rank(rank: int, init_file: str) -> None:
    with _shm_on(rank, init_file, world_size=1) as group:
        assert shm_tag_exchange.get_shm_exchange(group, "one") is None
        assert shm_tag_exchange.get_shm_exchange(None, "none") is None


def _no_table(rank: int, init_file: str) -> None:
    # The creator finds no space; then a peer cannot map the segment.
    no_space = OSError(28, "no space left in /dev/shm")
    full = patch.object(shm_tag_exchange, "_check_shm_space", side_effect=no_space)
    unmapped = patch.object(
        shm_tag_exchange.shared_memory,
        "SharedMemory",
        side_effect=FileNotFoundError(2, "no such segment"),
    )
    with _shm_on(rank, init_file) as group:
        for name, failing_rank, failure in (
            ("full", 0, full),
            ("unmapped", 1, unmapped),
        ):
            with failure if rank == failing_rank else nullcontext():
                assert shm_tag_exchange.get_shm_exchange(group, name) is None
        # Both ranks fell back together: the next gloo collective still pairs up.
        t = torch.tensor([rank + 1])
        torch.distributed.all_reduce(t, group=group)
        assert t.item() == 3, t


def _spawn(fn, nprocs: int = 2) -> None:
    with TemporaryDirectory() as directory:
        torch.multiprocessing.spawn(
            fn, args=(str(Path(directory) / "gloo-init"),), nprocs=nprocs, join=True
        )


class TestShmTagExchange(CustomTestCase):
    def test_request_receiver_uses_the_exchange_only_when_one_exists(self):
        tp_group = SimpleNamespace(cpu_group=object(), rank=0, ranks=list(range(8)))
        parallel = SimpleNamespace(attn_dp_enabled=False, tp_size=8, tp_group=tp_group)
        requests = [{"rid": "a"}]
        module = "sglang.srt.managers.scheduler_components.request_receiver."
        for exchange in (None, object()):
            with (
                patch(module + "get_parallel", return_value=parallel),
                patch(module + "get_shm_exchange", return_value=exchange),
                patch(module + "_broadcast_via_exchange", return_value=requests) as shm,
                patch(module + "broadcast_pyobj", return_value=requests) as gloo,
            ):
                got = SchedulerRequestReceiver._broadcast_reqs_across_ranks(
                    None, requests
                )
            self.assertEqual(got, requests)
            self.assertEqual(shm.called, exchange is not None)
            self.assertEqual(gloo.called, exchange is None)

    def test_switch_is_on_by_default(self):
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_OPT_SCHEDULER_SHM_SYNC", None)
            self.assertTrue(envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.get())

    def test_rounds_and_request_broadcast_match_on_every_rank(self):
        """Every rank reads every rank's values of each call, through repeated reuse
        of both table halves with one rank late, and the request broadcast hands
        the source's list, empty or not, to every rank."""
        _spawn(_exchange_rounds)

    def test_a_missing_peer_times_out_instead_of_returning_a_stale_row(self):
        _spawn(_missing_peer)

    def test_a_segment_one_rank_cannot_set_up_keeps_gloo_on_every_rank(self):
        _spawn(_no_table)

    def test_a_single_rank_keeps_the_stock_path(self):
        _spawn(_single_rank, nprocs=1)


class TestHiCacheReadyCountsThroughShm(CustomTestCase):
    def test_rows_wider_than_the_table_keep_the_gloo_reduce(self):
        """With HiCache storage on, each extra host pool adds a ready count. A row
        wider than the shm table must still reduce to the minimum over ranks of each
        count, not fail the exchange or overwrite the next rank's row."""
        _spawn(_sync_hicache_ready_counts)


if __name__ == "__main__":
    unittest.main()
