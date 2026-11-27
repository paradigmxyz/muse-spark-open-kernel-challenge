"""Muse Spark's TP-sharded prefill: the gates of the sharded pooler/unpooler
(``gemm_ag_supported``, ``gemm_rows_ag_supported``), the row-gathered projection
and the row-sharded residual stream. Threads play the TP ranks.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.kernels.ops.communication import muse_spark_all_gather as ag
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.layers.communication import muse_spark_gemm_ag as ga
from sglang.srt.layers.communication import muse_spark_row_shard as rs
from sglang.srt.models import muse_spark as ms
from sglang.test.test_utils import CustomTestCase

WORLD, HIDDEN = 8, 16
M_TOKENS, MOE_HIDDEN, EXPERTS, TOP_K = 64, 8, 12, 2
POOLER_MIN = ga.HOPPER_TP8_POOLER_ROW_GATHER_MIN_TOKENS
UNPOOLER_MIN = ga.HOPPER_TP8_UNPOOLER_ROW_GATHER_MIN_TOKENS
SMALL = ag.SMALL_PROJECTION_MAX_TOKENS


class _ThreadGroup:
    """One rank of a group whose collectives swap CPU tensors between threads."""

    def __init__(self, slots, barrier, rank):
        self._slots, self._barrier = slots, barrier
        self.world_size, self.rank_in_group = len(slots), rank
        self.pynccl_comm = SimpleNamespace(disabled=False)

    def _swap(self, x):
        self._slots[self.rank_in_group] = x
        self._barrier.wait()
        values = list(self._slots)
        self._barrier.wait()
        return values

    def all_reduce(self, x):
        return torch.stack(self._swap(x.float())).sum(0).to(x.dtype)

    def reduce_scatter_tensor(self, out, x):
        total = torch.stack(self._swap(x.float())).sum(0)
        out.copy_(total.chunk(self.world_size)[self.rank_in_group].to(out.dtype))

    def all_gather_into_tensor(self, out, x):
        out.copy_(torch.cat(self._swap(x.clone())))


def _on_ranks(fn, world=WORLD, timeout=None):
    """``[fn(group) for each rank]``, the ranks running concurrently."""
    slots, barrier = [None] * world, threading.Barrier(world, timeout=timeout)
    results, errors = [None] * world, []

    def run(rank):
        try:
            results[rank] = fn(_ThreadGroup(slots, barrier, rank))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


def _group(rank=3, world_size=WORLD, pynccl_comm=SimpleNamespace(disabled=False)):
    return SimpleNamespace(
        world_size=world_size, rank_in_group=rank, pynccl_comm=pynccl_comm
    )


def _capability(capability):
    return mock.patch.object(torch.cuda, "get_device_capability", lambda d: capability)


def _bf16(*shape):
    return torch.randn(*shape).to(torch.bfloat16)


def _gemm(x, weight, bias):
    return (x.float() @ weight.float().t()).to(torch.bfloat16)


def _ag(m, n, capability=(9, 0), world_size=8, max_push_size=None):
    comm = CustomAllReduceV2.__new__(CustomAllReduceV2)
    comm.disabled, comm.has_multicast, comm.world_size = False, True, world_size
    # What reserve_projection_workspace reserves for the unpooler width.
    comm.max_push_size = max_push_size or ag.MAX_TOKENS * 8192 * 2
    comm.config = SimpleNamespace(num_push_blocks=132)
    x = torch.empty((m, 8192 if n == 4096 else 4096), dtype=torch.bfloat16)
    weight = torch.empty((n, x.shape[1]), dtype=torch.bfloat16)
    with _capability(capability):
        return ag.gemm_ag_supported(comm, x, weight)


class TestHopperProjectionBounds(CustomTestCase):
    def test_hopper_tp8_bounds(self):
        bounds = {
            4096: ag.HOPPER_POOLER_MAX_TOKENS,
            8192: ag.HOPPER_UNPOOLER_MAX_TOKENS,
        }
        for n, bound in bounds.items():
            self.assertTrue(SMALL < bound <= ag.MAX_TOKENS)
            for m in (1, SMALL + 1, bound):
                self.assertTrue(_ag(m, n), (n, m))
            for m in (0, bound + 1):
                self.assertFalse(_ag(m, n), (n, m))
        self.assertFalse(_ag(16, 2048))

    def test_other_world_sizes_and_architectures_keep_small_projection_only(self):
        for kwargs in (
            *({"world_size": w} for w in (2, 4)),
            *({"capability": c} for c in ((8, 0), (9, 4), (10, 0), (12, 0))),
        ):
            self.assertTrue(_ag(SMALL, 4096, **kwargs))
            self.assertFalse(_ag(SMALL + 1, 4096, **kwargs), kwargs)

    def test_never_more_rows_than_the_push_slot_holds(self):
        for m, n in ((8, 8192), (16, 4096)):
            self.assertTrue(_ag(m, n, max_push_size=128 * 1024))
            self.assertFalse(_ag(m + 1, n, max_push_size=128 * 1024))


def _tensor(shape, dtype=torch.bfloat16, contiguous=True, is_cuda=True):
    # The predicate reads only these attributes.
    t = SimpleNamespace(shape=shape, dtype=dtype, device=None, is_cuda=is_cuda)
    t.dim, t.is_contiguous = (lambda: len(shape)), (lambda: contiguous)
    return t


def _rows_ag(m, n=4096, capability=(9, 0), group=None, x=None, weight=None):
    x, weight = x or _tensor((m, 64)), weight or _tensor((n, 64))
    with _capability(capability):
        return ga.gemm_rows_ag_supported(
            tp_group=group or _group(0), x=x, weight=weight
        )


class TestRowGatherGate(CustomTestCase):
    def test_bound_per_projection_on_hopper_tp8_only(self):
        for n, bound in ((4096, POOLER_MIN), (8192, UNPOOLER_MIN)):
            self.assertFalse(_rows_ag(bound - 1, n))
            self.assertTrue(_rows_ag(bound, n))
            for capability in ((8, 0), (9, 4), (10, 0), (10, 3)):
                self.assertFalse(_rows_ag(bound, n, capability), capability)
            for world_size in (2, 4):
                self.assertFalse(_rows_ag(bound, n, group=_group(0, world_size)))
        self.assertFalse(_rows_ag(1 << 16, 2048))

    def test_fallbacks(self):
        m = UNPOOLER_MIN
        self.assertTrue(_rows_ag(m))
        for kwargs in (
            {"group": _group(0, world_size=1)},
            {"group": _group(0, pynccl_comm=None)},
            {"x": _tensor((m, 64), dtype=torch.float16)},
            {"x": _tensor((m, 64), contiguous=False)},
            {"x": _tensor((m, 64), is_cuda=False)},
            {"weight": _tensor((4096, 64), contiguous=False)},
            {"weight": _tensor((4096, 65))},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(_rows_ag(m, **kwargs))

    def test_every_rank_owns_a_row(self):
        with mock.patch.object(ga, "row_gather_min_tokens", lambda **kw: 1):
            for m in range(1, 80):
                self.assertEqual(_rows_ag(m), 7 * -(-m // 8) < m, m)

    def test_assembled_rows_equal_the_replicated_product(self):
        for m in (8, 57, 63, 100):
            x, weight, rows_seen = _bf16(m, 16), _bf16(24, 16), []

            def gemm(a, w, bias):
                rows_seen.append(a.shape[0])
                return _gemm(a, w, bias)

            with mock.patch(
                "sglang.srt.layers.quantization.unquant.bf16_gemm_dispatch", gemm
            ):
                results = _on_ranks(lambda g: ga.gemm_rows_ag(g, x, weight), timeout=10)
            # Each output row is computed exactly once, on the rank owning it.
            self.assertEqual(sum(rows_seen), m)
            for out in results:
                self.assertTrue(torch.equal(out, _gemm(x, weight, None)), m)


def _plan(num_tokens, min_tokens, group=_group()):
    return rs.plan_row_shard(group, num_tokens=num_tokens, min_tokens=min_tokens)


class TestPlan(CustomTestCase):
    def test_bounds(self):
        self.assertIsNone(_plan(1016, 1024))
        self.assertIsNone(_plan(1028, 1024))  # % 8
        self.assertIsNone(_plan(2048, 0))
        self.assertIsNone(_plan(2048, 8, None))
        rows = _plan(1032, 1024)
        self.assertEqual((rows.start, rows.stop, rows.local_tokens), (387, 516, 129))

    def test_eager_forwards_keep_every_row(self):
        # The graph runner enables the NCCL communicator only for capture.
        for rank, nccl in ((3, SimpleNamespace(disabled=True)), (0, None)):
            self.assertIsNone(_plan(2048, 8, _group(rank, pynccl_comm=nccl)))

    def test_bound_is_where_pooler_and_unpooler_both_shard_rows(self):
        for capability, world_size, want in (
            ((9, 0), 8, max(POOLER_MIN, UNPOOLER_MIN)),
            ((9, 0), 4, 0),
            ((10, 0), 8, 0),
        ):
            widths = dict(pooler_width=4096, unpooler_width=8192)
            with _capability(capability):
                got = rs.row_shard_min_tokens(
                    **widths, device=torch.device("cpu"), world_size=world_size
                )
            self.assertEqual(got, want, capability)


def _split2_on_cpu(self, x):
    # CPU stand-in for the split-BF16 router GEMM (the same math in FP32).
    return x.float() @ self.weight.t()


def _routing(_bias, logits, top_k, _renorm, want_packed=True):
    scores, ids = torch.sigmoid(logits.float()).topk(top_k, dim=-1)
    return scores, ids, None


class _RoutingOp:
    __call__ = staticmethod(_routing)

    def set_local_expert_mapping(self, mapping):
        pass


class _Experts(nn.Module):
    """This rank's partial expert sum: only experts with ``id % WORLD == rank``."""

    def __init__(self, rank):
        super().__init__()
        self.rank, self.post_expert_norm = rank, None

    def forward(self, x, scores, ids, post_norm, *_, **__):
        own = (ids % WORLD == self.rank).float()
        weight = (scores * own * (ids.float() + 1)).sum(-1, keepdim=True)
        return (x.float() * weight).to(torch.bfloat16)


def _moe(rank, w_gate, w_pre, w_post):
    moe = ms.MuseSpark1xMoE.__new__(ms.MuseSpark1xMoE)
    nn.Module.__init__(moe)
    gate = ms.MuseSpark1xRouter(HIDDEN, EXPERTS, torch.float32)
    gate.weight.data.copy_(w_gate)
    moe.gate, moe.experts, moe._routing_op = gate, _Experts(rank), _RoutingOp
    moe.router_in_fp32, moe.nvfp4_checkpoint = True, False
    moe.top_k, moe.layer_idx = TOP_K, 0
    moe.pre_expert_norm = moe.next_dense_experts = None
    moe.pre_expert_proj = SimpleNamespace(weight=w_pre)
    moe.post_expert_proj = SimpleNamespace(weight=w_post)
    return moe


_REAL_NEW_EMPTY = torch.Tensor.new_empty


def _nan_new_empty(self, size, **kwargs):
    out = _REAL_NEW_EMPTY(self, size, **kwargs)
    return out.fill_(float("nan")) if out.is_floating_point() else out


class TestMoeRows(CustomTestCase):
    def test_rows_path_equals_every_row_reference(self):
        # Fresh buffers hold NaN: the router's scratch rows must not reach kept rows.
        torch.manual_seed(0)
        x = _bf16(M_TOKENS, HIDDEN)
        w_gate = torch.randn(EXPERTS, HIDDEN)
        w_pre, w_post = _bf16(MOE_HIDDEN, HIDDEN), _bf16(HIDDEN, MOE_HIDDEN)

        def rank_fn(group):
            moe = _moe(group.rank_in_group, w_gate, w_pre, w_post)
            rows = rs.RowShard(group=group, num_tokens=M_TOKENS)
            return rows, moe(rows.local(x), None, None, rows=rows)

        forward = SimpleNamespace(sp_active=False)
        stubs = dict(
            bf16_gemm_dispatch=_gemm, _is_cpu=True, get_forward=lambda: forward
        )
        with (
            mock.patch.multiple(ms, get_global_experts_capturer=lambda: None, **stubs),
            mock.patch.object(ms.MuseSpark1xRouter, "forward_split2", _split2_on_cpu),
            mock.patch.object(torch.Tensor, "new_empty", _nan_new_empty),
        ):
            results = _on_ranks(rank_fn)

        expert_input = _gemm(x, w_pre, None)
        scores, ids, _ = _routing(None, x.float() @ w_gate.t(), TOP_K, True)
        partials = [_Experts(r)(expert_input, scores, ids, None) for r in range(WORLD)]
        reduced = torch.stack([p.float() for p in partials]).sum(0).to(torch.bfloat16)
        expected = _gemm(reduced, w_post, None)
        for rows, out in results:
            self.assertEqual(tuple(out.shape), (M_TOKENS // WORLD, HIDDEN))
            self.assertTrue(torch.equal(out, rows.local(expected)))


if __name__ == "__main__":
    unittest.main()
