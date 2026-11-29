import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.communication import muse_spark_moe_proj_by_rows as by_rows
from sglang.test.test_utils import CustomTestCase


def _x(m=8192, cuda=True, dtype=torch.bfloat16):
    return types.SimpleNamespace(shape=(m, 4096), is_cuda=cuda, dtype=dtype)


def _parallel(world_size, rank=0, gather=None):
    group = types.SimpleNamespace(
        world_size=world_size, rank_in_group=rank, all_gather=gather
    )
    return types.SimpleNamespace(tp_group=group)


class TestShouldProjByRows(CustomTestCase):
    def setUp(self):
        forward = mock.patch.object(
            by_rows, "get_forward", lambda: types.SimpleNamespace(sp_active=False)
        )
        flags = mock.patch.object(
            by_rows,
            "get_flags",
            lambda: types.SimpleNamespace(dp=types.SimpleNamespace(enabled=False)),
        )
        for patcher in (forward, flags):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _takes(self, tp_size=8, moe_tp_size=1, x=None, proj=object()):
        with mock.patch.object(by_rows, "get_parallel", lambda: _parallel(tp_size)):
            return by_rows._should_proj_by_rows(
                moe_tp_size=moe_tp_size, x=_x() if x is None else x, proj=proj
            )

    def test_row_count(self):
        for tp_size, m, want in (
            (8, 8192, True),
            (8, 8193, True),
            (8, 8200, True),
            (8, 8191, False),
            (8, 8184, False),
            (4, 4096, True),
            (4, 4098, True),
            (4, 4094, False),
            (2, 2048, True),
            (2, 2049, True),
            (2, 2047, False),
            (1, 8192, False),
        ):
            self.assertIs(self._takes(tp_size=tp_size, x=_x(m)), want, (tp_size, m))

    def test_refusals(self):
        self.assertFalse(self._takes(proj=None))
        self.assertFalse(self._takes(x=_x(cuda=False)))
        self.assertFalse(self._takes(x=_x(dtype=torch.float16)))
        self.assertFalse(self._takes(moe_tp_size=2))

    def test_refuses_layernorm_sp(self):
        with mock.patch.object(
            by_rows, "get_forward", lambda: types.SimpleNamespace(sp_active=True)
        ):
            self.assertFalse(self._takes())

    def test_refuses_dp_attention(self):
        with mock.patch.object(
            by_rows,
            "get_flags",
            lambda: types.SimpleNamespace(dp=types.SimpleNamespace(enabled=True)),
        ):
            self.assertFalse(self._takes())

    def test_refuses_under_compile(self):
        with mock.patch.object(torch.compiler, "is_compiling", lambda: True):
            self.assertFalse(self._takes())


class TestMoeProjByRows(CustomTestCase):
    """Each rank's rows, the gather order and the narrowed padding, on CPU.

    Small integer values keep every product and sum exact in bfloat16.
    """

    def _ranks(self, tp_size, m, n=16, h=24):
        gen = torch.Generator().manual_seed(m + tp_size)
        x = torch.randint(-2, 3, (m, h), generator=gen).to(torch.bfloat16)
        proj = types.SimpleNamespace(
            weight=torch.randint(-2, 3, (n, h), generator=gen).to(torch.bfloat16)
        )
        gemm_rows = []

        def gemm(rows, weight, bias):
            self.assertIsNone(bias)
            gemm_rows.append(rows.clone())
            return (rows.float() @ weight.float().T).to(torch.bfloat16)

        shards = []
        outputs = []
        with (
            mock.patch.object(by_rows, "_should_proj_by_rows", lambda **kw: True),
            mock.patch.object(by_rows, "bf16_gemm_dispatch", gemm),
        ):
            for rank in range(tp_size):
                shards_in = []
                # Both fake gathers concatenate along the dim they are given, so a
                # gather along any dim but rows fails the shape and value checks.
                with mock.patch.object(
                    by_rows,
                    "get_parallel",
                    lambda rank=rank, shards_in=shards_in: _parallel(
                        tp_size,
                        rank,
                        lambda s, dim: (
                            shards_in.append(s) or torch.cat([s] * tp_size, dim=dim)
                        ),
                    ),
                ):
                    by_rows.moe_proj_by_rows(moe_tp_size=1, x=x, proj=proj)
                shards.append(shards_in[0])
            # The gather returns every rank's shard in rank order.
            for rank in range(tp_size):
                with mock.patch.object(
                    by_rows,
                    "get_parallel",
                    lambda rank=rank: _parallel(
                        tp_size, rank, lambda s, dim: torch.cat(shards, dim=dim)
                    ),
                ):
                    outputs.append(
                        by_rows.moe_proj_by_rows(moe_tp_size=1, x=x, proj=proj)
                    )
        return x, proj, gemm_rows[:tp_size], outputs

    def test_rows_gather_and_narrow(self):
        for tp_size, m in ((8, 8192), (8, 8193), (4, 4098), (2, 2049), (8, 8199)):
            x, proj, gemm_rows, outputs = self._ranks(tp_size, m)
            rows = -(-m // tp_size)
            padded = torch.cat([x, x.new_zeros(rows * tp_size - m, x.shape[1])])
            for rank, got in enumerate(gemm_rows):
                self.assertEqual(got.shape[0], rows, (tp_size, m, rank))
                self.assertTrue(
                    torch.equal(got, padded[rank * rows : (rank + 1) * rows]),
                    (tp_size, m, rank),
                )
            want = (x.float() @ proj.weight.float().T).to(torch.bfloat16)
            for out in outputs:
                self.assertEqual(tuple(out.shape), tuple(want.shape), (tp_size, m))
                self.assertTrue(torch.equal(out, want), (tp_size, m))

    def test_refused_returns_none(self):
        called = []
        with (
            mock.patch.object(by_rows, "_should_proj_by_rows", lambda **kw: False),
            mock.patch.object(
                by_rows, "bf16_gemm_dispatch", lambda *a: called.append(a)
            ),
            mock.patch.object(by_rows, "get_parallel", lambda: _parallel(8)),
        ):
            self.assertIsNone(
                by_rows.moe_proj_by_rows(
                    moe_tp_size=1, x=torch.zeros(8192, 4), proj=object()
                )
            )
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()
