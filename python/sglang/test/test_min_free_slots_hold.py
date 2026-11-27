"""The min-free-slots delay holds a request a bounded number of passes (CPU only)."""

import os
import unittest
from unittest import mock

from sglang.srt.managers.min_free_slots_delayer import MinFreeSlotsDelayer as M

ENV = "SGLANG_MIN_FREE_SLOTS_MAX_HOLD_PASSES"


def held(d, n=64):
    return [d.should_delay(running_bs=9, num_allocatable_reqs=2) for _ in range(n)]


class TestHoldBound(unittest.TestCase):
    def test_hold_bound(self):
        self.assertEqual(held(M(12, max_hold=3), 8), [1, 1, 1, 0] * 2)

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_defaults(self):
        self.assertEqual(M(12)._max_hold, 12)
        self.assertTrue(all(held(M(4))))  # DFlash default: unbounded

    def test_off(self):
        self.assertTrue(all(held(M(12, max_hold=0))))
        with mock.patch.dict(os.environ, {ENV: "0"}):
            self.assertTrue(all(held(M(12))))


if __name__ == "__main__":
    unittest.main()
