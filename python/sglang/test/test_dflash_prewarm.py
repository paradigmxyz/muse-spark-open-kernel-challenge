"""Check initialization and Triton specialization coverage during prewarm.

Exercise batch capacities below three, unaligned capacities, and aligned
capacities with CPU doubles. Each gather must run inside the unborrowed
pass and read initialized, owned buffers.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

try:
    from sglang.srt.speculative import dflash_worker_v2 as worker
except (ImportError, OSError):
    # Unit environments without a full sglang install: a missing
    # package raises ImportError, a missing compiled extension OSError.
    worker = None


class _RecordingOverride:
    """A stand-in for the graph-pool-borrow flag that records when the
    unborrowed pass is open."""

    def __init__(self, events):
        """Initialize the test double with the supplied state."""
        self.events = events

    def override(self, value):
        """Record the requested flag value and expose a context manager."""
        self.value = value
        return self

    def __enter__(self):
        """Record entry into the unborrowed allocation scope."""
        self.events.append("enter")
        return self

    def __exit__(self, *exc):
        """Record scope exit without suppressing exceptions."""
        self.events.append("exit")
        return False


class _BufferView:
    """A leading-dim slice of a ``ChainBuffer``: same contents — the
    view reads through to the parent's current value — fewer rows."""

    def __init__(self, parent, rows):
        """Initialize the test double with the supplied state."""
        self._parent = parent
        self.rows = rows

    @property
    def value(self):
        """Read the current state of the parent buffer."""
        return self._parent.value


class ChainBuffer:
    """A buffer arriving with out-of-range contents (``torch.empty``
    garbage): the prewarm must not hand it to the gather unseeded."""

    def __init__(self, rows):
        """Initialize the test double with the supplied state."""
        self.rows = rows
        self.value = object()  # a live sentinel no real buffer holds

    def zero_(self):
        """Replace the uninitialized sentinel with an initialized zero value."""
        self.value = 0
        return self

    def __getitem__(self, item):
        """Return a leading-row view that shares the parent buffer state."""
        return _BufferView(self, len(range(self.rows)[item]))


@unittest.skipUnless(worker is not None, "needs the sglang package")
class PrewarmChainBuffersTest(unittest.TestCase):
    """Check initialized gather buffers and scalar specialization coverage."""

    def test_batch_sizes_cover_all_specializations(self):
        """Verify batch sizes cover all specializations."""
        for bs in (1, 2, 4, 20, 32):
            with self.subTest(bs=bs):
                self.check_batch(bs)

    def check_batch(self, bs):
        """Check initialization and specialization coverage for one batch capacity."""
        events = []
        # The prewarm double sizes bs=block_size rows per verify, so
        # predicts holds bs*block_size entries.
        buffers = [object(), object(), object()] + [
            ChainBuffer(bs * 8),
            ChainBuffer(bs),
            ChainBuffer(bs),
        ]
        created = {}
        calls = []

        def gather(**kwargs):
            """Record gather arguments for buffer ownership and shape assertions."""
            events.append("gather")
            calls.append(kwargs)

        requested = []

        def chain_buffers(**kw):
            """Supply owned buffers and record requested allocation sizes."""
            requested.append(kw["bs"])
            if kw["bs"] == bs:
                return buffers
            triple = [
                object(),
                object(),
                object(),
                ChainBuffer(kw["bs"] * 8),
                ChainBuffer(kw["bs"]),
                ChainBuffer(kw["bs"]),
            ]
            created[kw["bs"]] = triple
            return triple

        fake_self = SimpleNamespace(
            block_size=8,
            model_config=SimpleNamespace(vocab_size=32),
            _prewarm_batch_size=lambda block_size: bs,
            device="cpu",
            _measure_sampling_peak=lambda **kw: (
                events.append("measure"),
                1024,
            )[1],
            model_runner=SimpleNamespace(sampling_prewarm_result=None),
        )
        with (
            mock.patch.object(worker, "is_cuda", lambda: True),
            mock.patch.object(
                worker, "is_dflash_sampling_verify_available", lambda: True
            ),
            mock.patch.object(
                worker,
                "_get_or_create_chain_verify_buffers",
                chain_buffers,
            ),
            mock.patch.object(worker, "gather_two_level_bonus_triton", gather),
            mock.patch.object(worker, "graph_pool_borrow_enabled", lambda: False),
            mock.patch.object(
                worker,
                "envs",
                SimpleNamespace(
                    SGLANG_ENABLE_GRAPH_POOL_BORROW=_RecordingOverride(events)
                ),
            ),
            mock.patch.object(
                worker, "SamplingBatchInfo", lambda **kw: SimpleNamespace(**kw)
            ),
            mock.patch.object(
                worker,
                "SamplingPrewarmResult",
                lambda **kw: SimpleNamespace(**kw),
            ),
        ):
            result = worker.DFlashWorkerV2.prewarm_sampling(fake_self)
        gathers = 2 + (1 if bs >= 3 else 0) + (1 if bs >= 16 and bs % 16 != 0 else 0)
        # The measurement pass and the warm-up gathers run inside the
        # unborrowed override — measure first, gathers second, with the
        # buffers zeroed in between; the borrowed rehearsal follows
        # after the override closes.
        self.assertEqual(
            events,
            ["enter", "measure"] + ["gather"] * gathers + ["exit", "measure"],
            events,
        )
        self.assertEqual(requested, [bs])
        self.assertEqual(len(calls), gathers)
        for call in calls:
            for name in ("predicts", "accept_index", "correct_len"):
                value = call[name].value
                self.assertIsInstance(value, int, name)
                self.assertEqual(value, 0, name)
        # The first gather warms the full prewarm batch; the second a
        # one-row view and the third a three-row view, covering the
        # constant-1 and the generic specializations a real batch size
        # the full batch does not cover would compile on the request
        # path. The optional fourth call warms the divisibility-by-16
        # class a non-aligned prewarm batch cannot cover.
        shapes = [(bs, bs, bs * 8), (1, 1, 8)]
        if bs >= 3:
            shapes.append((3, 3, 3 * 8))
        if gathers == 4:
            shapes.append((16, 16, 16 * 8))
        for call, (index_rows, len_rows, predicts_rows) in zip(calls, shapes):
            self.assertEqual(call["accept_index"].rows, index_rows)
            self.assertEqual(call["correct_len"].rows, len_rows)
            self.assertEqual(call["predicts"].rows, predicts_rows)
        # Every gather uses the original process-cache allocation.
        for call in calls[1:]:
            self.assertIs(call["accept_index"]._parent, buffers[4])
            self.assertIs(call["correct_len"]._parent, buffers[5])
            self.assertIs(call["predicts"]._parent, buffers[3])
        # The rehearsal still publishes the sizing the scheduler consumes.
        self.assertEqual(result.sampling_input_bytes, bs * 8 * 32 * 4)
        self.assertEqual(
            result.sampling_headroom_bytes,
            1024 + result.sampling_input_bytes,
        )
        self.assertIs(fake_self.model_runner.sampling_prewarm_result, result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
