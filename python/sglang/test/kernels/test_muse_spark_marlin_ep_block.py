"""Marlin's block pick for Muse Spark's NVFP4 experts, at its switch points."""

import unittest

from torch import nn

from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.test.test_utils import CustomTestCase

NUM_GLOBAL, NUM_LOCAL, TOP_K = 256, 32, 8


def _experts(expert_map=True):
    experts = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    nn.Module.__init__(experts)
    experts.global_num_experts = NUM_GLOBAL
    experts.num_local_experts = NUM_LOCAL
    experts._expert_map = object() if expert_map else None
    return experts


class TestMarlinEpBlockSize(CustomTestCase):
    def pick(self, tokens, top_k=TOP_K, **kwargs):
        return _experts(**kwargs)._pick_marlin_block_size(tokens, tokens * top_k)

    def test_under_ep(self):
        # 8 up to 8 rows, then at least 16; 0.9 of a block on routes / 256 experts
        for tokens, want in (
            (1, 8),
            (8, 8),
            (9, 16),
            (230, 16),
            (231, 16),
            (460, 16),
            (461, 32),
            (921, 32),
            (922, 48),
            (1382, 48),
            (1383, 64),
            (16384, 64),
        ):
            self.assertEqual(self.pick(tokens), want, tokens)

    def test_rows_not_routes(self):
        # The floor of 16 follows the rows, whatever the routes per row
        for top_k in (1, 2, 4):
            self.assertEqual(self.pick(8, top_k=top_k), 8, top_k)
            self.assertEqual(self.pick(9, top_k=top_k), 16, top_k)

    def test_no_expert_map(self):
        # 0.9 of a block on routes / 32 local experts
        for tokens, want in (
            (9, 8),
            (28, 8),
            (29, 16),
            (57, 16),
            (58, 32),
            (115, 32),
            (116, 48),
            (172, 48),
            (173, 64),
        ):
            self.assertEqual(self.pick(tokens, expert_map=False), want, tokens)


if __name__ == "__main__":
    unittest.main()
