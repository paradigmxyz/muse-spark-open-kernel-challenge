"""CPU dispatch and integer bonus-gather contract of the real dispatcher."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept as module


class TestAcceptSamplingDispatch(unittest.TestCase):
    """Check integer bonus gathering through the real CPU dispatcher."""

    def test_cpu_dispatch_equivalence(self):
        """Verify cpu dispatch equivalence."""
        dispatcher = module.AcceptSampling()
        for bs, slots in ((1, 1), (3, 4), (7, 5)):
            with self.subTest(bs=bs, slots=slots):
                correct = torch.arange(bs, dtype=torch.int32) % slots
                trim = torch.arange(bs, dtype=torch.int32)
                index = (
                    torch.arange(bs * slots, dtype=torch.int32).view(bs, slots).flip(1)
                )
                predicts = torch.arange(bs * slots, dtype=torch.int32) * 17
                kwargs = dict(
                    candidates=torch.zeros((bs, slots), dtype=torch.int64),
                    target_logits=torch.empty(bs * slots, 1),
                    draft_probs=torch.empty(bs, slots, 1),
                    sampling_info=SimpleNamespace(),
                    draft_input=SimpleNamespace(),
                    gamma=slots - 1,
                    verify_num_draft_tokens=slots,
                    cutoff_verify_lens=None,
                    block_verification=False,
                )
                # The sampling core is outside this dispatcher/gather test.
                with (
                    mock.patch.object(
                        module,
                        "_accept_sampling_core",
                        return_value=(correct, trim, index, predicts),
                    ) as core,
                    mock.patch.object(
                        module,
                        "accept_sampling_triton",
                        side_effect=AssertionError("CPU reached CUDA"),
                    ),
                ):
                    actual = dispatcher.execute(**kwargs)
                    expected = module.accept_sampling(**kwargs)
                    self.assertEqual(core.call_args_list, [mock.call(**kwargs)] * 2)
                for a, b in zip(actual, expected):
                    self.assertEqual(a.dtype, b.dtype)
                    self.assertEqual(a.shape, b.shape)
                    self.assertTrue(torch.equal(a, b))
                bonus = predicts[index[torch.arange(bs), correct.long()].long()].long()
                self.assertTrue(torch.equal(actual[0], correct))
                self.assertTrue(torch.equal(actual[1], bonus))
                self.assertEqual(actual[1].dtype, torch.int64)
                self.assertTrue(torch.equal(actual[2], trim))


class TestAcceptSamplingCuda(unittest.TestCase):
    """Run the actual CUDA dispatcher and gather against stock indexing.

    Only the shared stochastic core is a double: the CUDA dispatch and both
    bonus gathers are real. Missing CUDA fails this image-only test.
    """

    def test_cuda_bonus_gather_exact(self):
        self.assertTrue(torch.cuda.is_available(), "CUDA required by image contract")
        for bs in (1, 3, 16, 17, 257):
            for slots in (1, 4, 5):
                for offset in range(slots):
                    with self.subTest(bs=bs, slots=slots, offset=offset):
                        correct = (
                            torch.arange(bs, device="cuda", dtype=torch.int32) + offset
                        ) % slots
                        trim = torch.arange(bs, device="cuda", dtype=torch.int32)
                        index = (
                            torch.arange(bs * slots, device="cuda", dtype=torch.int32)
                            .view(bs, slots)
                            .flip(1)
                        )
                        predicts = (
                            torch.arange(bs * slots, device="cuda", dtype=torch.int32)
                            * 17
                            - 31
                        )
                        kwargs = dict(
                            candidates=torch.zeros(
                                (bs, slots), device="cuda", dtype=torch.int64
                            ),
                            target_logits=torch.empty(bs * slots, 1, device="cuda"),
                            draft_probs=torch.empty(bs, slots, 1, device="cuda"),
                            sampling_info=SimpleNamespace(),
                            draft_input=SimpleNamespace(),
                            gamma=slots - 1,
                            verify_num_draft_tokens=slots,
                            cutoff_verify_lens=None,
                            block_verification=False,
                        )
                        with (
                            mock.patch.object(
                                module,
                                "_accept_sampling_core",
                                return_value=(correct, trim, index, predicts),
                            ) as core,
                            mock.patch.object(
                                module,
                                "accept_sampling_triton",
                                wraps=module.accept_sampling_triton,
                            ) as cuda,
                            mock.patch.object(
                                module,
                                "gather_two_level_bonus_triton",
                                wraps=module.gather_two_level_bonus_triton,
                            ) as gather,
                        ):
                            actual = module.AcceptSampling.execute(**kwargs)
                            expected = module.accept_sampling(**kwargs)
                            self.assertEqual(cuda.call_count, 1)
                            self.assertEqual(gather.call_count, 1)
                            self.assertEqual(
                                core.call_args_list, [mock.call(**kwargs)] * 2
                            )
                        torch.cuda.synchronize()
                        for a, b in zip(actual, expected):
                            self.assertEqual(a.dtype, b.dtype)
                            self.assertEqual(a.shape, b.shape)
                            self.assertTrue(torch.equal(a, b))
                        self.assertEqual(actual[1].dtype, torch.int64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
