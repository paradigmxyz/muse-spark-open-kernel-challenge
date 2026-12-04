"""Router expert-id remap: fused Triton launch and the stock fallback.

On CUDA the fused kernel runs for real. Without CUDA, TRITON_INTERPRET=1
(set before Triton is imported) runs the same kernel on CPU tensors.
"""

import contextlib
import os
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.moe import expert_map_topk as emap
from sglang.srt.layers.moe.token_dispatcher import standard


# The stock mapper itself, kept before any test patches the module attribute.
stock = standard._map_topk_ids_to_local_experts


def routed(n, experts=17):
    """Drop sentinels, int32 extremes and both mapping boundaries."""
    values = torch.tensor([-1, -2, -(2**31), 0, 1, experts - 2, experts - 1])
    ids = values.repeat((n + 6) // 7)[:n].to(torch.int32)
    return ids, torch.arange(experts, dtype=torch.int32).flip(0)


def kernel_device():
    if torch.cuda.is_available():
        return "cuda"
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    return None


class ExpertMapTopK(unittest.TestCase):
    def equal(self, got, expected):
        self.assertEqual(got.dtype, expected.dtype)
        self.assertEqual(got.shape, expected.shape)
        self.assertTrue(torch.equal(got.cpu(), expected.cpu()))

    def fused(self):
        device = kernel_device()
        if device is None:
            self.skipTest("needs CUDA or TRITON_INTERPRET=1")
        if device == "cpu":
            # The interpreter runs on CPU tensors, which the guard rejects.
            return device, mock.patch.object(emap, "_fusable", return_value=True)
        return device, contextlib.nullcontext()

    def test_fallback_delegates_to_the_stock_mapper(self):
        ids, mapping = routed(34)
        cases = (
            (ids, mapping),
            (ids.long(), mapping),
            (ids, mapping.long()),
            (ids[::2], mapping),
            (ids, mapping.repeat_interleave(2)[::2]),
        )
        for ids, mapping in cases:
            with self.subTest(ids=ids.dtype, mapping=mapping.dtype):
                self.assertFalse(emap._fusable(ids, mapping))
                with mock.patch.object(
                    standard,
                    "_map_topk_ids_to_local_experts",
                    wraps=standard._map_topk_ids_to_local_experts,
                ) as helper:
                    got = emap.map_router_expert_ids_to_local(ids, mapping)
                helper.assert_called_once()
                self.equal(got, stock(ids, mapping))

    def test_fallback_keeps_drop_sentinels(self):
        for n in (0, 1, 7, 16, 17, 1025):
            with self.subTest(n=n):
                ids, mapping = routed(n)
                got = emap.map_router_expert_ids_to_local(ids, mapping)
                self.equal(got, stock(ids, mapping))
                self.assertTrue(
                    torch.equal(got[ids < 0], torch.full_like(got[ids < 0], -1))
                )

    def test_fused_kernel_matches_stock(self):
        device, guard = self.fused()
        with (
            guard,
            mock.patch.object(standard, "_map_topk_ids_to_local_experts") as helper,
        ):
            for n in (0, 1, 15, 16, 17, 1023, 1024, 1025):
                with self.subTest(n=n):
                    ids, mapping = routed(n)
                    expected = stock(ids, mapping)
                    ids, mapping = ids.to(device), mapping.to(device)
                    self.assertTrue(emap._fusable(ids, mapping))
                    got = emap.map_router_expert_ids_to_local(ids, mapping)
                    self.equal(got, expected)
            # The fused launch never falls back to the stock mapper.
            helper.assert_not_called()

    def test_fused_kernel_clamps_ids_a_router_never_emits(self):
        # Stock indexing raises on a positive id past the mapping; the kernel
        # clamps to the last entry so its gather stays in bounds.
        ids = torch.tensor([17, 2**31 - 1], dtype=torch.int32)
        mapping = torch.arange(17, dtype=torch.int32)
        with self.assertRaises(IndexError):
            stock(ids, mapping)
        device, guard = self.fused()
        with guard:
            got = emap.map_router_expert_ids_to_local(
                ids.to(device), mapping.to(device)
            )
        self.equal(got, torch.full_like(ids, 16))

    def test_prewarm_sizes_cover_the_specialization_classes(self):
        # Triton specializes integers by divisibility by 16 and equality to one.
        self.assertEqual(emap._prewarm_sizes(8), [8, 16, 24])
        self.assertEqual(emap._prewarm_sizes(16), [16])
        self.assertEqual(emap._prewarm_sizes(6), [6, 48, 54])
        self.assertEqual(emap._prewarm_sizes(1), [1, 16, 17])

    def test_prewarm_ignores_mappings_the_fused_path_rejects(self):
        mapping = torch.arange(8, dtype=torch.int32)
        with mock.patch.object(emap._map_expert_ids_kernel, "warmup") as warmup:
            for args in (
                (None, 8),
                (mapping, 8),
                (mapping.long(), 8),
                (mapping[:0], 8),
                (mapping, 0),
            ):
                self.assertIsNone(emap.prewarm_expert_ids(*args))
        warmup.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
