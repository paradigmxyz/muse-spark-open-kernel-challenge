"""DFlash's context projection split over TP against the replicated projection.

Inputs and weights are small integers in float32, so every dot product is exact
and the split and replicated outputs must be equal bit for bit.
"""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers import linear as linear_module
from sglang.srt.models import dflash
from sglang.test.test_utils import CustomTestCase

FEATURES, HIDDEN, ROWS = 3, 32, 5
WIDTH = FEATURES * HIDDEN
exact = partial(torch.testing.assert_close, rtol=0, atol=0)


def _ints(*shape, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=gen).to(torch.float32)


def _build(rank, tp_size, shard=True, full=None):
    rank_size = {"return_value": (rank, tp_size)}
    with mock.patch.object(
        linear_module, "resolve_linear_parallel_group", **rank_size
    ), mock.patch.object(dflash, "resolve_linear_parallel_group", **rank_size):
        fc, split = dflash._context_projection(WIDTH, HIDDEN, shard=shard)
    if full is not None:
        loader = getattr(fc.weight, "weight_loader", dflash.default_weight_loader)
        with torch.no_grad():
            loader(fc.weight, full)
    return fc, split


def _shard_of(full, rank, tp_size):
    rows = HIDDEN // tp_size
    return full[rank * rows : (rank + 1) * rows]


def _stub(fc, tp_size):
    """The attributes `project_target_hidden` and `load_weights` read."""
    stub = nn.Module()
    stub.fc, stub.hidden_norm = fc, nn.Identity()
    stub.context_projection_tp_size, stub.num_context_features = tp_size, FEATURES
    stub.quantizable = stub.is_nemotron_35_draft = False
    stub.projector_type = None
    stub.config = SimpleNamespace(hidden_size=HIDDEN)
    return stub


class TestContextProjectionShard(CustomTestCase):
    def test_replicated_unless_requested_and_divisible(self):
        for shard, tp_size in ((False, 8), (True, 1), (True, 3)):
            fc, split = _build(0, tp_size, shard=shard)
            self.assertEqual(split, 1)
            self.assertEqual(tuple(fc.weight.shape), (HIDDEN, WIDTH))
            self.assertFalse(hasattr(fc.weight, "weight_loader"))

    def test_rank_outputs_in_rank_order_equal_replicated(self):
        full, x = _ints(HIDDEN, WIDTH, seed=0), _ints(ROWS, WIDTH, seed=1)
        for tp_size in (2, 4, 8):
            outputs = []
            for rank in range(tp_size):
                fc, split = _build(rank, tp_size, full=full)
                self.assertEqual(split, tp_size)
                self.assertEqual(tuple(fc.weight.shape), (HIDDEN // tp_size, WIDTH))
                exact(fc.weight.data, _shard_of(full, rank, tp_size))
                outputs.append(fc(x))
            exact(torch.cat(outputs, -1), F.linear(x, full))

    def test_project_target_hidden_gathers_before_norm(self):
        tp_size = 4
        full, x = _ints(HIDDEN, WIDTH, seed=2), _ints(ROWS, WIDTH, seed=3)
        shards = [_build(rank, tp_size, full=full)[0] for rank in range(tp_size)]
        calls = []

        def fake_gather(local, dim=-1):
            calls.append(dim)
            exact(local, shards[1](x))
            return torch.cat([fc(x) for fc in shards], dim)

        with mock.patch.object(dflash, "tensor_model_parallel_all_gather", fake_gather):
            out = dflash.DFlashDraftModel.project_target_hidden(
                _stub(shards[1], tp_size), x
            )
        self.assertEqual(calls, [-1])
        exact(out, F.linear(x, full))

        replicated, _ = _build(0, tp_size, shard=False, full=full)
        with mock.patch.object(dflash, "tensor_model_parallel_all_gather") as gather:
            out = dflash.DFlashDraftModel.project_target_hidden(_stub(replicated, 1), x)
        gather.assert_not_called()
        exact(out, F.linear(x, full))

    def test_load_weights_checks_the_checkpoint_shape(self):
        tp_size, rank = 4, 2
        fc, _ = _build(rank, tp_size)
        stub = _stub(fc, tp_size)
        full = _ints(HIDDEN, WIDTH, seed=4)
        dflash.DFlashDraftModel.load_weights(stub, [("fc.weight", full)])
        exact(fc.weight.data, _shard_of(full, rank, tp_size))
        with self.assertRaisesRegex(ValueError, "fc.weight shape mismatch"):
            dflash.DFlashDraftModel.load_weights(
                stub, [("fc.weight", _ints(HIDDEN, 2 * HIDDEN, seed=5))]
            )

    def test_only_the_dflash2_draft_splits(self):
        self.assertFalse(dflash.DFlashDraftModel.shard_context_projection)
        self.assertTrue(dflash.DFlash2DraftModel.shard_context_projection)
        self.assertFalse(dflash.DFlashLagunaForCausalLM.shard_context_projection)


if __name__ == "__main__":
    unittest.main()
