"""CPU partition contracts; these do not certify the CUDA Marlin reduction."""

import random
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest import mock

import torch
from sglang.srt.layers.muse_spark.marlin_expert_tile import (
    partition,
    supports_partition,
)


class TestExpertPartition(unittest.TestCase):
    def check_partition(self, ids, experts):
        original = ids.clone()
        small, big = partition(ids, experts)
        counts = Counter(ids.flatten().tolist())
        expected_small = torch.tensor(
            [e if e >= 0 and counts[e] <= 16 else -1 for e in ids.flatten().tolist()],
            dtype=torch.int32,
        ).view_as(ids)
        expected_big = torch.tensor(
            [e if e >= 0 and counts[e] > 16 else -1 for e in ids.flatten().tolist()],
            dtype=torch.int32,
        ).view_as(ids)
        self.assertTrue(torch.equal(ids, original))
        self.assertTrue(torch.equal(small, expected_small))
        self.assertTrue(torch.equal(big, expected_big))
        self.assertFalse(bool(((small >= 0) & (big >= 0)).any()))
        self.assertTrue(torch.equal(torch.maximum(small, big), ids))
        for stock_tile in (32, 48, 64):
            stock_blocks = sum(
                (hits + stock_tile - 1) // stock_tile
                for expert, hits in counts.items()
                if expert >= 0
            )
            class_blocks = sum(
                1 if hits <= 16 else (hits + stock_tile - 1) // stock_tile
                for expert, hits in counts.items()
                if expert >= 0
            )
            self.assertEqual(stock_blocks, class_blocks)

    def test_boundary_and_inactive(self):
        for hits in (0, 1, 15, 16, 17, 31, 32, 49, 65):
            ids = torch.tensor([0] * hits + [-1] * 7 + [2] * 16, dtype=torch.int32)
            self.check_partition(ids[:, None], 3)

    def test_empty_all_inactive_and_strides(self):
        self.check_partition(torch.empty((0, 4), dtype=torch.int32), 7)
        self.check_partition(torch.full((13, 5), -1, dtype=torch.int32), 7)
        ids = torch.tensor([[0, 1, -1, 2]] * 17, dtype=torch.int32).t()
        self.assertFalse(ids.is_contiguous())
        self.check_partition(ids, 3)

    def test_random_local_routes(self):
        rng = random.Random(5028)
        for _ in range(160):
            rows, topk, experts = (
                rng.randrange(1, 140),
                rng.randrange(1, 10),
                rng.randrange(1, 33),
            )
            ids = torch.tensor(
                [rng.randrange(-1, experts) for _ in range(rows * topk)],
                dtype=torch.int32,
            ).view(rows, topk)
            self.check_partition(ids, experts)

    def test_new_contents_do_not_reuse_previous_counts(self):
        ids = torch.zeros((17, 2), dtype=torch.int32)
        self.check_partition(ids, 3)
        ids[:, 1] = -1
        ids[0, 0] = 2
        self.check_partition(ids, 3)
        ids.fill_(-1)
        self.check_partition(ids, 3)

    def test_invalid_contract(self):
        for ids, experts in (
            (torch.zeros((3, 2), dtype=torch.int64), 3),
            (torch.zeros(3, dtype=torch.int32), 3),
            (torch.zeros((3, 2), dtype=torch.int32), 0),
        ):
            with self.assertRaises(ValueError):
                partition(ids, experts)

    def test_mean_occupancy_boundary(self):
        hidden = SimpleNamespace(
            ndim=2,
            shape=(512, 128),
            dtype=torch.bfloat16,
            is_cuda=True,
            device="cuda:0",
        )
        ids = SimpleNamespace(
            ndim=2, shape=(512, 8), dtype=torch.int32, device="cuda:0"
        )
        with mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 0)
        ):
            self.assertTrue(supports_partition(hidden, ids, 64, 256))
            self.assertFalse(supports_partition(hidden, ids, 64, 32))
            hidden.shape, ids.shape = (513, 128), (513, 8)
            self.assertFalse(supports_partition(hidden, ids, 64, 256))

    def test_admission_metadata(self):
        hidden = SimpleNamespace(
            ndim=2, shape=(37, 128), dtype=torch.bfloat16, is_cuda=True, device="cuda:0"
        )
        ids = SimpleNamespace(ndim=2, shape=(37, 3), dtype=torch.int32, device="cuda:0")
        with mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 0)
        ) as capability:
            for tile in (8, 16):
                self.assertFalse(supports_partition(hidden, ids, tile, 32))
            capability.assert_not_called()
            for tile in (32, 48, 64):
                self.assertTrue(supports_partition(hidden, ids, tile, 32))
            for obj, name, value in (
                (hidden, "is_cuda", False),
                (hidden, "dtype", torch.float32),
                (hidden, "ndim", 3),
                (ids, "dtype", torch.int64),
                (ids, "shape", (38, 3)),
                (ids, "device", "cuda:1"),
            ):
                with mock.patch.object(obj, name, value):
                    self.assertFalse(supports_partition(hidden, ids, 48, 32))
            for sm in ((8, 9), (10, 0)):
                capability.return_value = sm
                self.assertFalse(supports_partition(hidden, ids, 48, 32))
        self.assertFalse(
            supports_partition(
                torch.zeros((3, 128)), torch.zeros((3, 2), dtype=torch.int32), 48, 3
            )
        )


if __name__ == "__main__":
    unittest.main()
