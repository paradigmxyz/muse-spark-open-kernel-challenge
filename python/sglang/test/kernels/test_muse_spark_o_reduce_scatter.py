import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.communication import muse_spark_moe_stream_by_rows as sbr
from sglang.test.test_utils import CustomTestCase


class _Flags(dict):
    def set(self, k, v):
        self[k] = v

    def __getattr__(self, k):
        return self.get(k, False)


def _group(world, rank, reduce_scatter=None):
    return types.SimpleNamespace(
        world_size=world,
        rank_in_group=rank,
        reduce_scatter_tensor=reduce_scatter,
        ca_comm=None,
    )


def _parallel(world=8, rank=0, attn_world=None, attn_rank=None, reduce_scatter=None):
    return types.SimpleNamespace(
        tp_group=_group(world, rank),
        attn_tp_group=_group(
            attn_world or world,
            rank if attn_rank is None else attn_rank,
            reduce_scatter,
        ),
    )


def _layer(reduce_results=True):
    return types.SimpleNamespace(
        self_attn=types.SimpleNamespace(
            o_proj=types.SimpleNamespace(
                reduce_results=reduce_results,
                output_size=2,
                weight=torch.zeros(1, dtype=torch.bfloat16),
            )
        )
    )


def _exec(quant=False):
    return types.SimpleNamespace(
        comm=types.SimpleNamespace(enable_quant_communications=quant)
    )


class TestDecision(CustomTestCase):
    def _enter(self, takes=True, o=True, parallel=None, quant=False, layers=None):
        flags = _Flags()
        with (
            mock.patch.object(sbr, "_takes", lambda *a: takes),
            mock.patch.object(sbr, "_log_first", lambda m: None),
            mock.patch.object(sbr, "get_forward", lambda: flags),
            mock.patch.object(sbr, "get_parallel", lambda: parallel or _parallel()),
            mock.patch.object(sbr, "get_exec", lambda: _exec(quant)),
        ):
            sbr.enter_stream_by_rows(
                True,
                layers or [_layer(), _layer()],
                torch.zeros(16, 2),
                None,
                o_reduce_scatter=o,
            )
        return flags

    def test_on_with_the_stream(self):
        f = self._enter()
        self.assertTrue(f["moe_stream_by_rows"])
        self.assertTrue(f["moe_o_reduce_scatter"])

    def test_off(self):
        self.assertFalse(self._enter(o=False)["moe_o_reduce_scatter"])
        f = self._enter(takes=False)
        self.assertFalse(f["moe_stream_by_rows"])
        self.assertFalse(f["moe_o_reduce_scatter"], "never without the stream by rows")

    def test_refusals(self):
        self.assertFalse(
            self._enter(parallel=_parallel(attn_world=4))["moe_o_reduce_scatter"]
        )
        self.assertFalse(
            self._enter(parallel=_parallel(rank=1, attn_rank=2))["moe_o_reduce_scatter"]
        )
        self.assertFalse(self._enter(quant=True)["moe_o_reduce_scatter"])
        self.assertFalse(
            self._enter(layers=[_layer(), _layer(False)])["moe_o_reduce_scatter"]
        )
        self.assertTrue(
            self._enter()["moe_stream_by_rows"],
            "the stream stays by rows when only the o sum refuses",
        )

    def test_leave_clears_both(self):
        flags = _Flags(moe_stream_by_rows=True, moe_o_reduce_scatter=True)
        group = types.SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            all_gather_into_tensor=lambda out, t: out.copy_(torch.cat([t, t])),
        )
        with (
            mock.patch.object(sbr, "get_forward", lambda: flags),
            mock.patch.object(
                sbr, "get_parallel", lambda: types.SimpleNamespace(tp_group=group)
            ),
        ):
            h, aux = sbr.leave_stream_by_rows(torch.ones(3, 2), [])
        self.assertEqual(h.shape[0], 6)
        self.assertFalse(flags["moe_stream_by_rows"])
        self.assertFalse(flags["moe_o_reduce_scatter"])


class TestRows(CustomTestCase):
    def test_o_reduce_scatter_rows(self):
        seen = {}

        def rs(out, inp):
            seen.update(contig=inp.is_contiguous(), shape=tuple(inp.shape))
            out.copy_(
                inp[4:6] * 4
            )  # rank 2 of 4: its rows of the sum of 4 equal partials

        partial = (
            torch.arange(16, dtype=torch.float32).view(8, 2).t().contiguous().t()
        )  # non-contiguous view
        with mock.patch.object(
            sbr, "get_parallel", lambda: _parallel(world=4, rank=2, reduce_scatter=rs)
        ):
            out = sbr.o_reduce_scatter_rows(partial)
        self.assertEqual(tuple(out.shape), (2, 2))
        self.assertEqual(seen, {"contig": True, "shape": (8, 2)})
        self.assertTrue(torch.equal(out, partial[4:6] * 4))

    def test_boundary_rows_with_the_o_sum_by_rows(self):
        flags = _Flags(moe_stream_by_rows=True, moe_o_reduce_scatter=True)
        group = types.SimpleNamespace(world_size=4, rank_in_group=1)
        s = torch.arange(16).view(16, 1)
        a = torch.arange(100, 104).view(4, 1)  # already this rank's rows
        with (
            mock.patch.object(sbr, "get_forward", lambda: flags),
            mock.patch.object(
                sbr, "get_parallel", lambda: types.SimpleNamespace(tp_group=group)
            ),
        ):
            s1, a1 = sbr.stream_boundary_rows(
                s, a
            )  # first layer: the stream still has every row
            s2, a2 = sbr.stream_boundary_rows(s1, a)  # later layers: both are rows
        self.assertEqual(s1.view(-1).tolist(), [4, 5, 6, 7])
        self.assertIs(a1, a)
        self.assertIs(s2, s1)
        self.assertIs(a2, a)


class TestAttentionTail(CustomTestCase):
    """MuseSpark1xAttention.forward's tail: with the o sum by rows, o_proj skips its all-reduce and the partial goes through
    exactly one reduce-scatter; without it, a plain o_proj and no reduce-scatter."""

    def _run(self, o_by_rows):
        from sglang.srt.models import muse_spark

        calls = []

        def o_proj(x, skip_all_reduce=False):
            calls.append(("o_proj", skip_all_reduce))
            return x + 1, None

        def rs(partial):
            calls.append(("reduce_scatter", partial.clone()))
            return partial[:2] * 10

        attn = types.SimpleNamespace(
            qkv_proj=lambda h: (torch.cat([h] * 4, dim=1), None),
            q_size=2,
            kv_size=2,
            use_o_gate=True,
            _fused_qk_norm=None,
            rotary_emb=None,
            attn=lambda q, k, v, fb, save_kv_cache: q * 3,
            _fused_o_norm_gate=lambda out, gate: out + gate,
            o_proj=o_proj,
        )
        h = torch.arange(16, dtype=torch.float32).view(8, 2)
        flags = _Flags(moe_o_reduce_scatter=o_by_rows)
        with (
            mock.patch.object(muse_spark, "get_forward", lambda: flags),
            mock.patch.object(muse_spark, "o_reduce_scatter_rows", rs),
        ):
            out = muse_spark.MuseSpark1xAttention.forward(attn, None, h, None)
        branch = h * 3 + h  # attn(q) then the o norm and gate stand-ins
        return out, calls, branch

    def test_by_rows_skips_the_all_reduce_and_reduce_scatters_once(self):
        out, calls, branch = self._run(True)
        self.assertEqual([c[0] for c in calls], ["o_proj", "reduce_scatter"])
        self.assertIs(calls[0][1], True, "o_proj skips its all-reduce")
        self.assertTrue(
            torch.equal(calls[1][1], branch + 1),
            "the reduce-scatter takes o_proj's partial",
        )
        self.assertTrue(
            torch.equal(out, (branch + 1)[:2] * 10),
            "the forward returns the reduce-scatter's rows",
        )

    def test_off_is_a_plain_o_proj(self):
        out, calls, branch = self._run(False)
        self.assertEqual(calls, [("o_proj", False)])
        self.assertTrue(torch.equal(out, branch + 1))


if __name__ == "__main__":
    unittest.main()
