"""Turn-taking for the parts of one pipelined sequence-parallel pass.

Each part is a thread running its layers as an SP forward of its own; at each TP
exchange (the same on every rank) it issues the exchange on its own stream and hands
the calling stream to the next part.
"""

from __future__ import annotations

import contextvars
import logging
import os
import tempfile
import threading
import time
from typing import Any, Callable, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


class _PartAbandoned(Exception):
    """Unwinds a part waiting for its turn once another part has failed."""


class Pipeline:
    def __init__(
        self,
        *,
        exchange_streams: list[torch.cuda.Stream],
        save_state: Callable[[], Any],
        restore_state: Callable[[Any], None],
    ):
        self._exchange_streams = exchange_streams
        self._save_state = save_state
        self._restore_state = restore_state
        self._turns = [threading.Semaphore(0) for _ in exchange_streams]
        self._running = [True] * len(exchange_streams)
        self._reached = [-1] * len(exchange_streams)
        self._current = 0
        count = len(exchange_streams)
        self._admitted = 1 if count > 2 else count
        self._failure: Optional[BaseException] = None

    def current_part(self) -> int:
        return self._current

    def exchange_stream(self) -> torch.cuda.Stream:
        return self._exchange_streams[self._current]

    def _next_running(self, part: int) -> Optional[int]:
        count = self._admitted
        for step in range(1, count):
            other = (part + step) % count
            if self._running[other]:
                return other
        return None

    def keep_order(self, checkpoint: int) -> None:
        """Hold the running part at ``checkpoint`` (increasing) until earlier parts
        reach it: a part reads what those wrote there."""
        part = self._current
        self._reached[part] = checkpoint
        while any(
            self._running[p] and self._reached[p] < checkpoint for p in range(part)
        ):
            self.hand_over()

    def hand_over(self) -> None:
        """Run the other parts up to their next exchange, then resume this one."""
        part = self._current
        other = self._next_running(part)
        if other is not None:
            state = self._save_state()
            self._current = other
            self._turns[other].release()
            self._turns[part].acquire()
            if self._failure is not None:
                raise _PartAbandoned()
            self._restore_state(state)
        if part == 0:
            self._admitted = min(self._admitted + 1, len(self._running))

    def _finish(self, part: int) -> None:
        self._running[part] = False
        self._admitted = len(self._running)
        other = self._next_running(part)
        if other is not None:
            self._current = other
            self._turns[other].release()

    def _run_part(self, part: int, body: Callable[[], Any], results: list) -> None:
        if part:
            self._turns[part].acquire()
        try:
            if self._failure is None:
                results[part] = body()
        except _PartAbandoned:
            pass
        except BaseException as error:  # re-raised by run() on the calling thread
            if self._failure is None:
                self._failure = error
        finally:
            self._finish(part)

    def run(self, bodies: list[Callable[[], Any]]) -> list:
        device = torch.cuda.current_device()
        stream = torch.cuda.current_stream()
        grad, inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
        results: list = [None] * len(bodies)

        def on_thread(part: int) -> None:
            try:
                with (
                    torch.cuda.device(device),
                    torch.cuda.stream(stream),
                    torch.inference_mode(inference),
                    torch.set_grad_enabled(grad),
                ):
                    self._run_part(part, bodies[part], results)
            except BaseException as error:  # outside the part's body: same report
                if self._failure is None:
                    self._failure = error
                if self._running[part]:
                    self._finish(part)

        threads = [
            threading.Thread(
                target=contextvars.copy_context().run, args=(on_thread, part)
            )
            for part in range(1, len(bodies))
        ]
        for thread in threads:
            thread.start()
        self._run_part(0, bodies[0], results)
        for thread in threads:
            thread.join()
        if self._failure is not None:
            raise self._failure
        return results


_SLOTS = 2
_PEER_TIMEOUT_S = 300.0


class PullTransport:
    """A pipelined pass's exchanges as CUDA IPC copies (no SMs): a part copies its payload
    into an outbox every peer maps and records an IPC event; peers wait for it and copy
    their share out. ``cudaStreamWaitEvent`` takes the event's latest record, so a peer
    calls it only once the rank's count of recorded exchanges is there."""

    def __init__(self, *, tp_group, capacity: int, ipc_manager, parts: int):
        from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer, tensor_from_pointer

        world, self._rank = tp_group.world_size, tp_group.rank_in_group
        self.capacity = capacity
        slots = parts * _SLOTS
        torch.cuda.empty_cache()
        own = torch.zeros(slots * capacity, dtype=torch.uint8, device="cuda")
        if is_vmm_pointer(own.data_ptr()):
            raise RuntimeError(
                "--layernorm-sp-pipeline-pull: CUDA IPC does not map "
                "expandable_segments allocations"
            )
        ((handle, offset),) = ipc_manager.batch_get_handles([own.data_ptr()])
        events = [torch.cuda.Event(interprocess=True) for _ in range(slots)]
        for event in events:
            event.record()
        path = None
        if self._rank == 0:
            with tempfile.NamedTemporaryFile(delete=False) as counts:
                counts.truncate(8 * world * parts)
                path = counts.name
        exported = [None] * world
        torch.distributed.all_gather_object(
            exported,
            (list(handle), int(offset), [e.ipc_handle() for e in events], path),
            group=tp_group.cpu_group,
        )
        self._recorded = np.memmap(
            exported[0][3], dtype=np.int64, mode="r+", shape=(world, parts)
        )
        self._outboxes, self._posted = [], []
        try:
            for rank, (handle, offset, handles, _) in enumerate(exported):
                if rank == self._rank:
                    flat, posted = own, events
                else:
                    (pointer,) = ipc_manager.batch_open_handles([(handle, offset)])
                    flat = tensor_from_pointer(
                        pointer=pointer,
                        nbytes=own.numel(),
                        shape=tuple(own.shape),
                        dtype=own.dtype,
                        device_id=own.device.index,
                    )
                    posted = [
                        torch.cuda.Event.from_ipc_handle(own.device, one)
                        for one in handles
                    ]
                self._outboxes.append(flat.view(parts, _SLOTS, capacity))
                self._posted.append(
                    [posted[i : i + _SLOTS] for i in range(0, slots, _SLOTS)]
                )
        except RuntimeError as error:
            logger.warning("SP pipeline: CUDA IPC: %s", error)
        opened = [None] * world
        torch.distributed.all_gather_object(
            opened, len(self._outboxes) == world, group=tp_group.cpu_group
        )
        self.usable = all(opened)
        if path is not None:
            os.unlink(path)
        self._sent = [0] * parts
        self._probe = torch.cuda.Stream()

    def next_outbox(
        self, *, part: int, rows: int, width: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """The outbox of the part's next exchange, ``[rows, width]``; peers are done with
        it once the part's last exchange arrived."""
        slot = (self._sent[part] + 1) % _SLOTS
        outbox = self._outboxes[self._rank][part, slot].view(dtype)
        return outbox[: rows * width].view(rows, width)

    def exchange(
        self,
        *,
        pipeline: Optional[Pipeline],
        payload: torch.Tensor,
        offset: int,
        into: torch.Tensor,
    ) -> None:
        """Send ``payload`` and fill ``into`` (contiguous, an equal slice per rank) with
        each peer's from element ``offset`` on, other parts taking their turn meanwhile.
        Without a pipeline: part 0's."""
        part = 0 if pipeline is None else pipeline.current_part()
        main = torch.cuda.current_stream()
        side = self._probe if pipeline is None else pipeline.exchange_stream()
        side.wait_stream(main)
        self._sent[part] += 1
        sent = self._sent[part]
        slot = sent % _SLOTS
        raw = payload.reshape(-1).view(torch.uint8)
        outbox = self._outboxes[self._rank][part, slot, : raw.numel()]
        if raw.data_ptr() != outbox.data_ptr():
            outbox.copy_(raw)
        self._posted[self._rank][part][slot].record()
        self._recorded[self._rank, part] = sent
        if pipeline is not None:
            pipeline.hand_over()
        deadline = time.monotonic() + _PEER_TIMEOUT_S
        while (self._recorded[:, part] < sent).any():
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"SP pipeline: exchange {sent} of part {part}: "
                    f"{self._recorded[:, part].tolist()}"
                )
        world = len(self._outboxes)
        targets = into.view(world, -1).view(torch.uint8)
        start = offset * payload.element_size()
        stop = start + targets.shape[1]
        with torch.cuda.stream(side):
            for step in range(1, world):
                peer = (self._rank + step) % world
                side.wait_event(self._posted[peer][part][slot])
                targets[peer].copy_(self._outboxes[peer][part, slot, start:stop])
            arrived = side.record_event()
        main.wait_event(arrived)


def split_extend_batch(batch, *, cuts: list[int]) -> list:
    """``batch`` cut at row indices ``cuts`` into EXTEND batches of their own; a sequence
    a cut falls in becomes chunks, each attending to the keys earlier parts wrote."""
    from sglang.srt.batch_overlap.two_batch_overlap import TboForwardBatchPreparer
    from sglang.srt.model_executor.forward_batch_info import compute_position
    from sglang.srt.runtime_context import attention_backends

    lens, prefixes = batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu
    num_tokens = batch.input_ids.shape[0]
    assert num_tokens == sum(lens)
    starts = [0]
    for rows in lens:
        starts.append(starts[-1] + rows)
    non_padded = (
        num_tokens
        if batch.global_num_token_non_padded_cpu is None
        else batch.global_num_token_non_padded_cpu
    )
    device = batch.input_ids.device
    prefill_backend, _ = attention_backends()
    parts = []
    for start, end in zip([0, *cuts], [*cuts, num_tokens]):
        assert start < end
        seqs = [
            i for i in range(len(lens)) if starts[i] < end and starts[i + 1] > start
        ]
        count = max(0, min(end, non_padded) - start)
        part = TboForwardBatchPreparer.filter_batch(
            batch,
            start_token_index=start,
            end_token_index=end,
            start_seq_index=seqs[0],
            end_seq_index=seqs[-1] + 1,
            out_num_token_non_padded=torch.tensor(
                count, dtype=torch.int32, device=device
            ),
            out_num_token_non_padded_cpu=count,
        )
        part.extend_prefix_lens_cpu = [
            prefixes[i] + max(start - starts[i], 0) for i in seqs
        ]
        part.extend_seq_lens_cpu = [
            min(end, starts[i + 1]) - max(start, starts[i]) for i in seqs
        ]
        part.extend_num_tokens = end - start
        part.seq_lens_cpu = torch.tensor(
            [
                prefix + rows
                for prefix, rows in zip(
                    part.extend_prefix_lens_cpu, part.extend_seq_lens_cpu
                )
            ],
            dtype=part.seq_lens_cpu.dtype,
        )
        part.seq_lens_sum = int(part.seq_lens_cpu.sum())
        part.seq_lens = part.seq_lens_cpu.to(device=device, dtype=part.seq_lens.dtype)
        part.extend_prefix_lens = torch.tensor(
            part.extend_prefix_lens_cpu,
            dtype=part.extend_prefix_lens.dtype,
            device=device,
        )
        part.extend_seq_lens = torch.tensor(
            part.extend_seq_lens_cpu, dtype=part.extend_seq_lens.dtype, device=device
        )
        _, part.extend_start_loc = compute_position(
            prefill_backend,
            part.extend_prefix_lens,
            part.extend_seq_lens,
            part.extend_num_tokens,
        )
        parts.append(part)
    return parts
