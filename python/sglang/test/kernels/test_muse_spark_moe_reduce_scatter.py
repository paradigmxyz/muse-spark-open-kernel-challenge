import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.communication import muse_spark_moe_proj_by_rows as by_rows
from sglang.srt.models import muse_spark
from sglang.test.test_utils import CustomTestCase


def _parallel(world_size, rank, reduce_scatter, gather):
    group = types.SimpleNamespace(
        world_size=world_size,
        rank_in_group=rank,
        reduce_scatter_tensor=reduce_scatter,
        all_gather=gather,
        ca_comm=None,
    )
    return types.SimpleNamespace(tp_group=group)


class TestMoeReduceScatterProjByRows(CustomTestCase):
    """Against the all-reduce then moe_proj_by_rows, on CPU, rank by rank.

    Small integer partials keep every product and sum exact in bfloat16, so the
    reduce-scatter's order does not show here; only the rows, padding and gather do.
    """

    def _gemm(self, rows, weight, bias):
        self.assertIsNone(bias)
        return (rows.float() @ weight.float().T).to(torch.bfloat16)

    def _ranks(self, tp_size, m, n=16, h=24):
        gen = torch.Generator().manual_seed(m + tp_size)
        partials = [
            torch.randint(-2, 3, (m, h), generator=gen).to(torch.bfloat16)
            for _ in range(tp_size)
        ]
        proj = types.SimpleNamespace(
            weight=torch.randint(-2, 3, (n, h), generator=gen).to(torch.bfloat16)
        )
        rows = -(-m // tp_size)
        pad = rows * tp_size - m
        padded = [torch.cat([p, p.new_zeros(pad, h)]) for p in partials]
        total = sum(p.float() for p in padded).to(torch.bfloat16)
        scatter_in, scatter_out, shards, outputs = [], [], [], []

        def reduce_scatter(rank):
            def fake(out, inp):
                scatter_in.append(inp.clone())
                out.copy_(total[rank * rows : (rank + 1) * rows])
                scatter_out.append(out.clone())

            return fake

        with (
            mock.patch.object(by_rows, "_should_proj_by_rows", lambda **kw: True),
            mock.patch.object(by_rows, "bf16_gemm_dispatch", self._gemm),
        ):
            # First pass: each rank's shard; the gather echoes it so shapes hold.
            for rank in range(tp_size):
                with mock.patch.object(
                    by_rows,
                    "get_parallel",
                    lambda rank=rank: _parallel(
                        tp_size,
                        rank,
                        reduce_scatter(rank),
                        lambda s, dim: (
                            shards.append(s) or torch.cat([s] * tp_size, dim)
                        ),
                    ),
                ):
                    by_rows.moe_reduce_scatter_proj_by_rows(
                        moe_tp_size=1, x=partials[rank], proj=proj
                    )
            # Second pass: the gather returns every rank's shard in rank order.
            for rank in range(tp_size):
                with mock.patch.object(
                    by_rows,
                    "get_parallel",
                    lambda rank=rank: _parallel(
                        tp_size,
                        rank,
                        reduce_scatter(rank),
                        lambda s, dim: torch.cat(shards[:tp_size], dim=dim),
                    ),
                ):
                    outputs.append(
                        by_rows.moe_reduce_scatter_proj_by_rows(
                            moe_tp_size=1, x=partials[rank], proj=proj
                        )
                    )
        return partials, padded, total, proj, scatter_in, scatter_out, outputs

    def _all_reduce_then_by_rows(self, tp_size, total_rows, proj):
        shards, out = [], None
        with (
            mock.patch.object(by_rows, "_should_proj_by_rows", lambda **kw: True),
            mock.patch.object(by_rows, "bf16_gemm_dispatch", self._gemm),
        ):
            for pass_ in range(2):
                for rank in range(tp_size):
                    gather = (
                        (
                            lambda s, dim: (
                                shards.append(s) or torch.cat([s] * tp_size, dim)
                            )
                        )
                        if pass_ == 0
                        else (lambda s, dim: torch.cat(shards[:tp_size], dim=dim))
                    )
                    group = types.SimpleNamespace(
                        world_size=tp_size, rank_in_group=rank, all_gather=gather
                    )
                    with mock.patch.object(
                        by_rows,
                        "get_parallel",
                        lambda group=group: types.SimpleNamespace(tp_group=group),
                    ):
                        got = by_rows.moe_proj_by_rows(
                            moe_tp_size=1, x=total_rows, proj=proj
                        )
                    if pass_ == 1:
                        if out is None:
                            out = got
                        self.assertTrue(torch.equal(got, out))
        return out

    def test_equals_all_reduce_then_by_rows(self):
        for tp_size, m in ((8, 8192), (8, 8193), (8, 8199), (4, 4098), (2, 2049)):
            partials, padded, total, proj, s_in, s_out, outputs = self._ranks(
                tp_size, m
            )
            rows = -(-m // tp_size)
            for rank in range(tp_size):
                # The reduce-scatter takes this rank's whole partial, zero-padded,
                # and fills this rank's rows of the sum.
                self.assertTrue(torch.equal(s_in[rank], padded[rank]), (tp_size, m))
                self.assertTrue(s_in[rank].is_contiguous())
                self.assertEqual(tuple(s_out[rank].shape), (rows, total.shape[1]))
            want = self._all_reduce_then_by_rows(tp_size, total[:m], proj)
            for out in outputs:
                self.assertEqual(tuple(out.shape), tuple(want.shape), (tp_size, m))
                self.assertTrue(torch.equal(out, want), (tp_size, m))

    def test_refused_returns_none(self):
        called = []
        with (
            mock.patch.object(by_rows, "_should_proj_by_rows", lambda **kw: False),
            mock.patch.object(
                by_rows,
                "get_parallel",
                lambda: _parallel(
                    8, 0, lambda *a: called.append(a), lambda *a: called.append(a)
                ),
            ),
        ):
            self.assertIsNone(
                by_rows.moe_reduce_scatter_proj_by_rows(
                    moe_tp_size=1, x=torch.zeros(8192, 4), proj=object()
                )
            )
        self.assertEqual(called, [])


class TestReduceAndUnpool(CustomTestCase):
    """MuseSpark1xMoE._reduce_and_unpool takes the reduce-scatter only where it may."""

    def _run(self, enabled=True, rs_result="rs", already_reduced=False, sp=False):
        calls = []
        stub = types.SimpleNamespace(
            tp_size=8,
            moe_tp_size=1,
            _reduce_scatter_enabled=enabled,
            post_expert_proj="proj",
            _proj_by_rows=lambda x, proj: calls.append(("by_rows", x)) or "by_rows",
        )

        def rs(**kw):
            calls.append(("rs", kw["x"], kw["proj"], kw["moe_tp_size"]))
            return rs_result

        with (
            mock.patch.object(
                muse_spark, "get_forward", lambda: types.SimpleNamespace(sp_active=sp)
            ),
            mock.patch.object(muse_spark, "moe_reduce_scatter_proj_by_rows", rs),
            mock.patch.object(
                muse_spark,
                "tensor_model_parallel_all_reduce",
                lambda x: calls.append(("all_reduce", x)) or "reduced",
            ),
        ):
            out = muse_spark.MuseSpark1xMoE._reduce_and_unpool(
                stub, "partial", already_reduced=already_reduced
            )
        return out, [c[0] for c in calls], calls

    def test_takes_the_reduce_scatter(self):
        out, kinds, calls = self._run()
        self.assertEqual(out, "rs")
        self.assertEqual(kinds, ["rs"])
        self.assertEqual(calls[0][1:], ("partial", "proj", 1))

    def test_refused_falls_back_to_all_reduce(self):
        out, kinds, calls = self._run(rs_result=None)
        self.assertEqual(out, "by_rows")
        self.assertEqual(kinds, ["rs", "all_reduce", "by_rows"])
        self.assertEqual(calls[2][1], "reduced")

    def test_switch_off(self):
        out, kinds, _ = self._run(enabled=False)
        self.assertEqual(kinds, ["all_reduce", "by_rows"])

    def test_already_reduced_or_sp(self):
        for kw in ({"already_reduced": True}, {"sp": True}):
            out, kinds, calls = self._run(**kw)
            self.assertEqual(kinds, ["by_rows"], kw)
            self.assertEqual(calls[0][1], "partial", kw)


if __name__ == "__main__":
    unittest.main()
