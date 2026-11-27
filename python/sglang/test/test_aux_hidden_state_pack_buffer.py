"""One persistent output buffer for packing aux hidden states of eager forwards.

The packed result must equal ``torch.cat`` of the captures bit for bit for any
row count, and every pack up to the buffer's size must reuse the same storage,
so forwards of growing size no longer reserve a new block each.
"""

import unittest

import torch

from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStatePackBuffer,
    pack_aux_hidden_states,
)
from sglang.test.test_utils import CustomTestCase

HIDDEN, NUM_CAPTURES, MAX_ROWS = 64, 5, 512


def _captures(rows, seed, dtype=torch.bfloat16):
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.randn(rows, HIDDEN, generator=gen).to(dtype) for _ in range(NUM_CAPTURES)
    ]


def _storage(t):
    return t.untyped_storage().data_ptr()


class TestAuxHiddenStatePackBuffer(CustomTestCase):
    def _check_sequence(self, row_counts):
        packer = AuxHiddenStatePackBuffer(MAX_ROWS)
        storage = None
        for seed, rows in enumerate(row_counts):
            captures = _captures(rows, seed)
            packed = packer.pack(captures)
            expected = torch.cat(captures, dim=-1)
            self.assertEqual(packed.shape, expected.shape)
            self.assertEqual(packed.dtype, expected.dtype)
            self.assertTrue(packed.is_contiguous())
            self.assertTrue(
                torch.equal(packed.view(torch.int16), expected.view(torch.int16))
            )
            storage = storage or _storage(packed)
            self.assertEqual(_storage(packed), storage)
            if rows:
                self.assertEqual(packed.data_ptr(), storage)
            nbytes = MAX_ROWS * NUM_CAPTURES * HIDDEN * expected.element_size()
            self.assertEqual(packed.untyped_storage().nbytes(), nbytes)

    def test_increasing_rows(self):
        self._check_sequence([1, 7, 64, 200, 511, MAX_ROWS])

    def test_decreasing_rows(self):
        self._check_sequence([MAX_ROWS, 300, 64, 9, 1])

    def test_mixed_rows(self):
        self._check_sequence([33, MAX_ROWS, 2, 480, 128, 0, 17])

    def test_larger_than_buffer_falls_back(self):
        packer = AuxHiddenStatePackBuffer(MAX_ROWS)
        small = packer.pack(_captures(8, 0))
        captures = _captures(MAX_ROWS + 1, 1)
        packed = packer.pack(captures)
        self.assertTrue(torch.equal(packed, torch.cat(captures, dim=-1)))
        self.assertNotEqual(_storage(packed), _storage(small))
        self.assertEqual(_storage(packer.pack(_captures(16, 2))), _storage(small))

    def test_single_capture_and_packed_tensor_pass_through(self):
        packer = AuxHiddenStatePackBuffer(MAX_ROWS)
        single = _captures(4, 0)[0]
        self.assertIs(packer.pack([single]), single)
        tensor = torch.cat(_captures(4, 1), dim=-1)
        self.assertIs(packer.pack(tensor), tensor)
        self.assertIs(pack_aux_hidden_states(tensor), tensor)

    def test_dtype_change_rebuilds_buffer(self):
        packer = AuxHiddenStatePackBuffer(MAX_ROWS)
        packer.pack(_captures(4, 0))
        captures = _captures(4, 1, dtype=torch.float32)
        packed = packer.pack(captures)
        self.assertEqual(packed.dtype, torch.float32)
        self.assertTrue(torch.equal(packed, torch.cat(captures, dim=-1)))


if __name__ == "__main__":
    unittest.main()
