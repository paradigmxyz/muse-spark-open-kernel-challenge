import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.communication import muse_spark_moe_proj_by_rows as by_rows
from sglang.srt.layers.communication import muse_spark_moe_stream_by_rows as sbr
from sglang.test.test_utils import CustomTestCase


class _Flags(dict):
    def set(self, k, v):
        self[k] = v

    def __getattr__(self, k):
        return self.get(k, False)


def _group(world, rank, shards=None):
    """A TP group stand-in. all_gather_into_tensor writes every rank's shard in rank order, from
    `shards` (rank -> tensor) when given, else this rank's input repeated."""

    def gather(out, x):
        parts = [shards[r] if shards is not None else x for r in range(world)]
        out.copy_(torch.cat(parts, dim=0))

    return types.SimpleNamespace(
        world_size=world, rank_in_group=rank, all_gather_into_tensor=gather
    )


def _parallel(group):
    # Plain TP: the attention group is the TP group.
    return types.SimpleNamespace(tp_group=group, attn_tp_group=group)


def _patch(test, world=8, rank=0, flags=None, shards=None, sp=False, dp=False):
    flags = flags if flags is not None else _Flags()
    flags["sp_active"] = sp
    for p in (
        mock.patch.object(sbr, "get_forward", lambda: flags),
        mock.patch.object(
            sbr,
            "get_parallel",
            lambda: _parallel(_group(world, rank, shards)),
        ),
        mock.patch.object(
            sbr,
            "get_flags",
            lambda: types.SimpleNamespace(dp=types.SimpleNamespace(enabled=dp)),
        ),
    ):
        p.start()
        test.addCleanup(p.stop)
    return flags


def _layer(**kw):
    op = types.SimpleNamespace(
        num_valid_tokens=None, sol_topk_out=None, local_expert_mapping=None
    )
    moe = types.SimpleNamespace(
        _proj_by_rows_enabled=True,
        moe_tp_size=1,
        pre_expert_proj=object(),
        post_expert_proj=object(),
        router_in_fp32=True,
        gate=types.SimpleNamespace(weight=torch.zeros(1, dtype=torch.float32)),
        _routing_op=lambda: op,
    )
    for k, v in kw.items():
        setattr(moe, k, v)
    return types.SimpleNamespace(
        is_moe_layer=True, mlp=moe, operator_dtype=torch.bfloat16
    )


def _batch(mode="EXTEND"):
    fm = types.SimpleNamespace(
        is_extend=lambda: mode in ("EXTEND", "MIXED", "TARGET_VERIFY"),
        is_target_verify=lambda: mode == "TARGET_VERIFY",
    )
    return types.SimpleNamespace(forward_mode=fm)


class _Stream:
    """The shape, device and dtype _takes reads, for any row count."""

    def __init__(self, m):
        self.shape = (m, 8192)
        self.is_cuda = True
        self.device = "cuda:0"


class TestTakes(CustomTestCase):
    def setUp(self):
        _patch(self)
        for p in (
            mock.patch.object(torch.cuda, "get_device_capability", lambda *a: (9, 0)),
            mock.patch(
                "sglang.srt.models.muse_spark._use_split_bf16_router", lambda m: True
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _takes(self, m=16384, layers=None, batch=None, enabled=True):
        return sbr._takes(
            enabled, layers or [_layer(), _layer()], _Stream(m), batch or _batch()
        )

    def test_takes_a_long_plain_prefill(self):
        self.assertTrue(self._takes())
        self.assertTrue(self._takes(m=8192))

    def test_refusals(self):
        self.assertFalse(self._takes(enabled=False))
        self.assertFalse(self._takes(m=8184))  # under 1,024 rows a rank
        self.assertFalse(self._takes(m=16385))  # not a multiple of the TP size
        self.assertFalse(self._takes(batch=_batch("TARGET_VERIFY")))
        self.assertFalse(self._takes(batch=_batch("DECODE")))
        self.assertFalse(self._takes(layers=[_layer(), _layer(moe_tp_size=2)]))
        self.assertFalse(
            self._takes(layers=[_layer(), _layer(_proj_by_rows_enabled=False)])
        )
        dense = types.SimpleNamespace(
            is_moe_layer=False, mlp=None, operator_dtype=torch.bfloat16
        )
        self.assertFalse(self._takes(layers=[_layer(), dense]))

    def test_refuses_sp_dp_hopper_and_compile(self):
        _patch(self, sp=True)
        self.assertFalse(self._takes())
        _patch(self, dp=True)
        self.assertFalse(self._takes())
        _patch(self)
        with mock.patch.object(torch.cuda, "get_device_capability", lambda *a: (10, 0)):
            self.assertFalse(self._takes())
        with mock.patch.object(torch.compiler, "is_compiling", lambda: True):
            self.assertFalse(self._takes())


class TestRowsAndGathers(CustomTestCase):
    def test_boundary_rows(self):
        flags = _patch(self, world=4, rank=2)
        s, a = torch.arange(16).view(16, 1), torch.arange(100, 116).view(16, 1)
        flags["moe_stream_by_rows"] = False
        self.assertIs(sbr.stream_boundary_rows(s, a)[0], s)
        flags["moe_stream_by_rows"] = True
        s2, a2 = sbr.stream_boundary_rows(s, a)  # first layer: both have every row
        self.assertEqual(s2.view(-1).tolist(), [8, 9, 10, 11])
        self.assertEqual(a2.view(-1).tolist(), [108, 109, 110, 111])
        s3, a3 = sbr.stream_boundary_rows(
            s2, a
        )  # later layers: the stream is already rows
        self.assertIs(s3, s2)
        self.assertEqual(a3.view(-1).tolist(), [108, 109, 110, 111])

    def test_gathers_and_leave(self):
        shards = {r: torch.full((2, 3), float(r)) for r in range(4)}
        flags = _patch(self, world=4, rank=1, shards=shards)
        flags["moe_stream_by_rows"] = True
        g = sbr.stream_gathered(shards[1])
        self.assertEqual(g[:, 0].tolist(), [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertIsNone(sbr.stream_gathered(None))
        h, aux = sbr.leave_stream_by_rows(shards[1], [shards[1]])
        self.assertEqual(h.shape[0], 8)
        self.assertEqual(aux[0].shape[0], 8)
        self.assertFalse(flags["moe_stream_by_rows"], "leave turns the flag off")
        h2, aux2 = sbr.leave_stream_by_rows(shards[1], [shards[1]])  # off: as given
        self.assertIs(h2, shards[1])


class _Experts:
    post_expert_norm = "post"

    def __init__(self):
        self.calls = {}

    def __call__(self, inp, scores, ids, post, packed_topk_ids=None, ar_workspace=None):
        self.calls.update(
            inp=inp,
            scores=scores,
            ids=ids,
            packed=packed_topk_ids,
            post=post,
            ar=ar_workspace,
        )
        return inp.sum(1, keepdim=True)


class TestForwardExpertsByRows(CustomTestCase):
    """One rank against the full-row composition, with exact small-integer values: the pooler and norm
    on its rows then gathered, the router on its rows, the routes packed into one gather and unpacked."""

    def test_equals_full_rows(self):
        world, rank, m, h, e, k = 4, 1, 16, 6, 5, 2
        rows = m // world
        gen = torch.Generator().manual_seed(0)
        x = torch.randint(-2, 3, (m, h), generator=gen).to(torch.float32)
        wp = torch.randint(-1, 2, (e, h), generator=gen).to(torch.float32)

        def norm(t):
            return t * 2.0

        def gate(t):
            return t[:, :3] + 10

        def routing(_, logits, top_k, renorm, want_packed):
            ids = logits[:, :top_k].to(torch.int32)
            return logits[:, :top_k] * 0.5, ids, ids + 1

        experts = _Experts()
        moe = types.SimpleNamespace(
            pre_expert_proj=types.SimpleNamespace(weight=wp),
            pre_expert_norm=norm,
            top_k=k,
            layer_idx=3,
            gate=types.SimpleNamespace(forward_split2=gate),
            _routing_op=lambda: routing,
            _side_stream=lambda: types.SimpleNamespace(wait_stream=lambda s: None),
            experts=experts,
        )
        # What every rank would put into the two gathers, in rank order.
        pool = [norm(x[r * rows : (r + 1) * rows] @ wp.T) for r in range(world)]
        routes = []
        for r in range(world):
            sc, ids, pk = routing(
                None, gate(x[r * rows : (r + 1) * rows]), k, True, True
            )
            routes.append(torch.cat((sc.view(torch.int32), ids, pk), dim=1))
        sources = [pool, routes]

        def gather(out, t):
            src = sources.pop(0)
            self.assertTrue(torch.equal(t, src[rank]), "this rank sends its own rows")
            out.copy_(torch.cat(src, 0))

        group = types.SimpleNamespace(
            world_size=world, rank_in_group=rank, all_gather_into_tensor=gather
        )
        cuda = types.SimpleNamespace(
            current_stream=lambda: types.SimpleNamespace(wait_stream=lambda s: None),
            stream=lambda s: mock.MagicMock(),
            is_current_stream_capturing=lambda: True,
        )
        with (
            mock.patch.object(sbr, "bf16_gemm_dispatch", lambda a, w, b: a @ w.T),
            mock.patch.object(sbr, "get_global_experts_capturer", lambda: None),
            mock.patch.object(
                sbr, "get_parallel", lambda: types.SimpleNamespace(tp_group=group)
            ),
            mock.patch.object(sbr.torch, "cuda", cuda),
        ):
            out = sbr.forward_experts_by_rows(moe, x[rank * rows : (rank + 1) * rows])
        sc, ids, pk = routing(None, gate(x), k, True, True)
        c = experts.calls
        self.assertTrue(torch.equal(c["inp"], norm(x @ wp.T)))
        self.assertTrue(torch.equal(c["scores"], sc))
        self.assertTrue(torch.equal(c["ids"], ids))
        self.assertTrue(torch.equal(c["packed"], pk))
        self.assertEqual((c["post"], c["ar"]), ("post", None))
        self.assertTrue(torch.equal(out, norm(x @ wp.T).sum(1, keepdim=True)))
        self.assertEqual(sources, [], "exactly two gathers")


class TestUnpoolerRows(CustomTestCase):
    """With the stream by rows both unpooler paths hand back this rank's rows, ungathered."""

    def _run(self, fn, stream_rows):
        flags = _Flags(moe_stream_by_rows=stream_rows)
        gathered = []
        group = types.SimpleNamespace(
            world_size=4,
            rank_in_group=2,
            all_gather=lambda s, dim: gathered.append(s) or torch.cat([s] * 4, dim),
            reduce_scatter_tensor=lambda out, inp: out.copy_(inp[8:12] * 4),
            ca_comm=None,
        )
        proj = types.SimpleNamespace(weight=torch.eye(3))
        x = torch.arange(48, dtype=torch.float32).view(16, 3)
        with (
            mock.patch.object(by_rows, "_should_proj_by_rows", lambda **kw: True),
            mock.patch.object(by_rows, "bf16_gemm_dispatch", lambda a, w, b: a @ w.T),
            mock.patch.object(by_rows, "get_forward", lambda: flags),
            mock.patch.object(
                by_rows, "get_parallel", lambda: types.SimpleNamespace(tp_group=group)
            ),
        ):
            return fn(moe_tp_size=1, x=x, proj=proj), gathered

    def test_reduce_scatter_path(self):
        out, g = self._run(by_rows.moe_reduce_scatter_proj_by_rows, True)
        self.assertEqual(out.shape[0], 4)
        self.assertEqual(g, [])
        out, g = self._run(by_rows.moe_reduce_scatter_proj_by_rows, False)
        self.assertEqual(out.shape[0], 16)
        self.assertEqual(len(g), 1)

    def test_all_reduce_path(self):
        out, g = self._run(by_rows.moe_proj_by_rows, True)
        self.assertEqual(out[:, 0].tolist(), [24.0, 27.0, 30.0, 33.0])
        self.assertEqual(g, [])


if __name__ == "__main__":
    unittest.main()
