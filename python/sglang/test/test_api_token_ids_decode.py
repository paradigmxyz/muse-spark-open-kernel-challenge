"""The /generate contract decoder of token-id lists: one type pass for plain int
lists, the per-element path (same result, same error text) for anything else."""

import enum
import random
import unittest

from sglang.api.v1.api_types import (
    GenerateRequest,
    JsonContractError,
    _expect_int,
    _expect_seq,
    decode_TokenIds,
    decode_TokenIdsOrList,
)


def _reference(value):
    seq = _expect_seq(value, expected="a sequence")
    return [_expect_int(e, expected="i64") for e in seq]


def _outcome(fn, value):
    try:
        return ("ok", fn(value))
    except JsonContractError as e:
        return ("error", str(e))


class _Color(enum.IntEnum):
    RED = 3


class TestTokenIdsDecode(unittest.TestCase):
    def _assert_as_reference(self, value):
        got = _outcome(decode_TokenIds, value)
        self.assertEqual(got, _outcome(_reference, value))
        return got

    def test_plain_ints_match_reference_and_are_copied(self):
        rng = random.Random(0)
        for n in (0, 1, 2, 17, 4096, 100_000):
            ids = [rng.randrange(-(2**63), 2**63) for _ in range(n)]
            out = decode_TokenIds(ids)
            self.assertEqual(out, _reference(ids))
            self.assertIsNot(out, ids)
            self.assertIs(type(out), list)

    def test_non_int_elements_behave_as_reference(self):
        cases = [
            [1, True, 3],
            [False],
            [1, 2.0],
            [1.5],
            [1, "2"],
            [1, None],
            [1, [2]],
            [1, {"a": 1}],
            [_Color.RED, 4],
            [2**70, 1],
        ]
        for value in cases:
            with self.subTest(value=value):
                self._assert_as_reference(value)

    def test_first_bad_element_is_reported(self):
        value = list(range(1000)) + [True] + list(range(10)) + [1.5]
        self.assertEqual(self._assert_as_reference(value)[0], "error")

    def test_not_a_sequence(self):
        for value in ("abc", 3, None, {"a": 1}, (1, 2)):
            with self.subTest(value=value):
                self._assert_as_reference(value)

    def test_batch_and_request_paths(self):
        self.assertEqual(decode_TokenIdsOrList([[1], [2, 3]]), [[1], [2, 3]])
        with self.assertRaises(JsonContractError):
            decode_TokenIdsOrList([[1], [True]])
        ids = list(range(50_000))
        req = GenerateRequest.from_json_value({"input_ids": ids, "stream": True})
        self.assertEqual(list(req.input_ids), ids)
        with self.assertRaises(JsonContractError):
            GenerateRequest.from_json_value({"input_ids": [1, 2, False]})


if __name__ == "__main__":
    unittest.main()
