"""Local CPU parity tests for DFlash's compact verification distribution."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.test.test_utils import CustomTestCase


class TestDFlashCompactTargetProbs(CustomTestCase):
    def _check_distribution(self, *, top_ks, vocab, top_ps=None):
        batch, slots = len(top_ks), 8
        generator = torch.Generator().manual_seed(1207)
        logits = torch.randn((batch * slots, vocab), generator=generator)
        sampling_info = SimpleNamespace(
            need_top_k_sampling=True,
            need_top_p_sampling=top_ps is not None,
            top_ks=torch.tensor(top_ks, dtype=torch.int32),
            top_ps=torch.tensor(top_ps or [1.0] * batch),
            temperatures=torch.linspace(0.6, 1.2, batch).view(batch, 1),
        )
        max_top_k = max(top_ks)
        arguments = dict(
            next_token_logits=logits,
            sampling_info=sampling_info,
            draft_token_num=slots,
            bs=batch,
            max_top_k=max_top_k,
            uniform_top_k_value=top_ks[0] if len(set(top_ks)) == 1 else None,
        )
        dense = build_speculative_verify_target_probs(**arguments)
        ids, probabilities = build_speculative_verify_target_probs(
            **arguments, return_sparse_topk=True
        )
        self.assertEqual(ids.shape, (batch, slots, max_top_k))
        self.assertEqual(probabilities.shape, ids.shape)
        reconstructed = torch.zeros_like(dense)
        reconstructed.scatter_(-1, ids, probabilities)
        self.assertTrue(torch.equal(reconstructed, dense))
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(batch, slots))

    def test_uniform_top_k_matches_dense_distribution(self):
        for top_k, vocab in [(1, 37), (3, 37), (64, 257)]:
            with self.subTest(top_k=top_k, vocab=vocab):
                self._check_distribution(top_ks=[top_k] * 3, vocab=vocab)

    def test_mixed_top_k_masks_each_request(self):
        self._check_distribution(top_ks=[1, 3, 7], vocab=37)

    def test_top_p_preserves_filtered_distribution(self):
        self._check_distribution(top_ks=[7, 7, 7], vocab=37, top_ps=[0.4, 0.8, 1.0])

    def test_unbounded_or_disabled_sparse_request_raises(self):
        sampling_info = SimpleNamespace(
            need_top_k_sampling=True,
            need_top_p_sampling=False,
            top_ks=torch.tensor([3], dtype=torch.int32),
            temperatures=torch.ones(1, 1),
        )
        arguments = dict(
            next_token_logits=torch.zeros(2, 7),
            sampling_info=sampling_info,
            draft_token_num=2,
            bs=1,
            max_top_k=3,
            return_sparse_topk=True,
        )
        for overrides in [dict(use_sparse_topk=False), dict(max_top_k=7)]:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, "bounded sparse top-k"):
                    build_speculative_verify_target_probs(**(arguments | overrides))


if __name__ == "__main__":
    unittest.main()
