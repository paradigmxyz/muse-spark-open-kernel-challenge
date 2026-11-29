"""Muse keeps one cached block for its eager prefill activations.

Only eager prefill forwards that pack draft taps take and release the block, sized
for the largest prefill forward; verify, decode, sequence-parallel prefill, graph
capture and models without taps allocate nothing extra.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import muse_spark
from sglang.test.test_utils import CustomTestCase

HIDDEN = 16
VOCAB = 32


class TestMuseEagerPrefillReserve(CustomTestCase):
    def _model(self, capture=True):
        weight = torch.zeros(VOCAB, HIDDEN, dtype=torch.bfloat16)
        model = SimpleNamespace(
            capture_aux_hidden_states=capture,
            _max_prefill_rows=None,
            get_input_embeddings=lambda: SimpleNamespace(weight=weight),
        )
        cls = muse_spark.MuseSparkTextForCausalLM
        model._eager_prefill_rows = lambda batch: cls._eager_prefill_rows(model, batch)
        return model, weight

    def _reserve(self, mode, *, capture=True, capturing=False, sp=False):
        model, weight = self._model(capture)
        made = []
        real = torch.Tensor.new_empty

        def new_empty(tensor, *args, **kwargs):
            out = real(tensor, *args, **kwargs)
            made.append((tensor is weight, tuple(out.shape), out.dtype))
            return out

        schedule = SimpleNamespace(chunked_prefill_size=48, max_prefill_tokens=64)
        with mock.patch.object(
            muse_spark, "get_schedule", return_value=schedule
        ), mock.patch.object(
            muse_spark.layernorm_sp, "runs_sp", return_value=sp
        ), mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=capturing
        ), mock.patch.object(
            torch.Tensor, "new_empty", new_empty
        ):
            muse_spark.MuseSparkTextForCausalLM.reserve_eager_prefill_activations(
                model, SimpleNamespace(forward_mode=mode)
            )
        return made

    def test_eager_prefill_takes_one_block_for_the_largest_forward(self):
        made = self._reserve(ForwardMode.EXTEND)
        self.assertEqual(made, [(True, (64, 3 * HIDDEN), torch.bfloat16)])

    def test_other_forwards_take_nothing(self):
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.IDLE):
            self.assertEqual(self._reserve(mode), [], mode)
        self.assertEqual(self._reserve(ForwardMode.EXTEND, capturing=True), [])
        self.assertEqual(self._reserve(ForwardMode.EXTEND, sp=True), [])
        self.assertEqual(self._reserve(ForwardMode.EXTEND, capture=False), [])


if __name__ == "__main__":
    unittest.main()
