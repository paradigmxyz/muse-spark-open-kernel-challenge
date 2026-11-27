"""moe_route_align against a plain-torch oracle of the map and the align."""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.moe import moe_route_align as route
from sglang.srt.layers.moe import moe_route_align_dispatch as dispatch
from sglang.test.test_utils import CustomTestCase

NUM_GLOBAL, NUM_LOCAL = 256, 32
# 920 and 928: either side of 0.9 of a 32-row block at 32 local experts under top-8.
NUMELS = (1, 64, 65, 920, 928, 1024, 1025, 2048, 2049, 4096)
WIDE_LOCAL = 63  # 64 buckets: the kernel's widest offset scan
BLOCKS = (8, 16, 32, 48, 64)


def _oracle(ids, expert_map, block_size):
    """The contract on CPU: bucket = local id + 1, routes in route order within a bucket,
    pads (= numel) up to a block multiple, blocks in bucket order; a dropped route (-1)
    stays -1."""
    ids = ids.cpu().long()
    local = torch.where(ids < 0, -1, expert_map.cpu()[ids.clamp_min(0)])
    numel = ids.numel()
    bucket = local.flatten().long() + 1
    sorted_ids, experts = [], []
    for b in range(NUM_GLOBAL + 1):
        routes = torch.nonzero(bucket == b).flatten().tolist()
        blocks = (len(routes) + block_size - 1) // block_size
        sorted_ids += routes + [numel] * (blocks * block_size - len(routes))
        experts += [b - 1] * blocks
    return local, torch.tensor(sorted_ids), torch.tensor(experts), len(sorted_ids)


def _map(kind):
    expert_map = torch.full((NUM_GLOBAL,), -1, dtype=torch.int32)
    if kind == "mixed":
        expert_map[32:64] = torch.arange(NUM_LOCAL, dtype=torch.int32)
    elif kind == "all_local":
        expert_map = torch.arange(NUM_GLOBAL, dtype=torch.int32) % NUM_LOCAL
    elif kind == "dropped":
        expert_map[32:64] = torch.arange(NUM_LOCAL, dtype=torch.int32)
    elif kind == "wide":
        expert_map[64 : 64 + WIDE_LOCAL] = torch.arange(WIDE_LOCAL, dtype=torch.int32)
    return expert_map.cuda()


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestRouteAlignKernel(CustomTestCase):
    def test_against_the_oracle(self):
        generator = torch.Generator(device="cuda").manual_seed(0)
        for numel in NUMELS:
            ids = torch.randint(
                0, NUM_GLOBAL, (numel, 1), generator=generator, device="cuda"
            ).to(torch.int32)
            dropped = ids.clone()
            dropped[::7] = -1
            for kind in ("mixed", "all_remote", "all_local", "dropped", "wide"):
                expert_map = _map(kind)
                num_local = WIDE_LOCAL if kind == "wide" else NUM_LOCAL
                for block in BLOCKS:
                    with self.subTest(numel=numel, map=kind, block=block):
                        routes = dropped if kind == "dropped" else ids
                        local, sorted_ids, experts, total = _oracle(
                            routes, expert_map, block
                        )
                        got = route.route_align(
                            routes,
                            expert_map,
                            num_global_experts=NUM_GLOBAL,
                            num_local_experts=num_local,
                            block_size=block,
                        )
                        self.assertEqual(int(got[3][0]), total)
                        self.assertTrue(torch.equal(got[0].cpu(), local))
                        self.assertTrue(torch.equal(got[1][:total].cpu(), sorted_ids))
                        self.assertTrue(
                            torch.equal(got[2][: total // block].cpu(), experts)
                        )

    def test_capacities_and_instantiation_are_checked(self):
        expert_map = _map("mixed")

        def call(chunks=1, numel=64, sorted_len=None, blocks_len=None, block=8):
            ids = torch.zeros((numel, 1), dtype=torch.int32, device="cuda")
            most = min(numel * block, numel + (NUM_LOCAL + 1) * (block - 1))
            route._jit_module(chunks).route_align(
                ids,
                expert_map,
                torch.empty_like(ids),
                torch.empty(sorted_len or most, dtype=torch.int32, device="cuda"),
                torch.empty(
                    blocks_len or -(-most // block), dtype=torch.int32, device="cuda"
                ),
                torch.empty(1, dtype=torch.int32, device="cuda"),
                block,
                NUM_LOCAL + 1,
            )

        call()
        call(chunks=2, numel=1025)
        for words, kwargs in (
            ("instantiation", dict(chunks=2)),
            ("instantiation", dict(chunks=1, numel=1025)),
            ("sorted_ids holds", dict(sorted_len=63)),
            ("block_experts holds", dict(blocks_len=1)),
        ):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(RuntimeError, words):
                    call(**kwargs)


class TestRoutesEqual(CustomTestCase):
    def setUp(self):
        self.local = torch.tensor([[0, 0], [0, 3], [3, 3]], dtype=torch.int32)
        self.ours = self._routing({0: [0, 1, 2], 3: [3, 4, 5]})

    def _routing(self, buckets, local=None):
        sorted_ids = sum(
            (routes + [6] * (8 - len(routes)) for routes in buckets.values()), []
        )
        return (
            self.local if local is None else local,
            torch.tensor(sorted_ids, dtype=torch.int32),
            torch.tensor(list(buckets), dtype=torch.int32),
            torch.tensor([len(sorted_ids)], dtype=torch.int32),
        )

    def test_reference_order_within_a_bucket_is_free(self):
        ref = self._routing({0: [2, 0, 1], 3: [5, 3, 4]})
        self.assertTrue(route._routes_equal(self.ours, ref, 8))

    def test_negatives(self):
        cases = {
            "another bucket": self._routing({0: [0, 1, 3], 3: [2, 4, 5]}),
            "block experts": self._routing({0: [0, 1, 2], 4: [3, 4, 5]}),
            "post-pad count": self._routing({0: [0, 1, 2], 3: [3, 4], 5: [5]}),
            "local ids": self._routing({0: [0, 1, 2], 3: [3, 4, 5]}, self.local + 1),
        }
        for name, ref in cases.items():
            with self.subTest(name):
                self.assertFalse(route._routes_equal(self.ours, ref, 8))


class TestCanRouteAlign(CustomTestCase):
    def test_limits(self):
        expert_map = torch.zeros(NUM_GLOBAL, dtype=torch.int32)

        def can(numel=64, emap=expert_map, local=NUM_LOCAL, block=8):
            return route.can_route_align(
                torch.zeros(numel), emap, num_local_experts=local, block_size=block
            )

        with (
            mock.patch.object(route, "is_hip_runtime", return_value=False),
            mock.patch.object(route, "is_musa_runtime", return_value=False),
        ):
            self.assertTrue(can())
            self.assertTrue(can(numel=route.MAX_ROUTES))
            self.assertFalse(can(numel=route.MAX_ROUTES + 1))
            self.assertFalse(can(numel=0))
            self.assertFalse(can(emap=None))
            self.assertFalse(can(emap=torch.zeros(NUM_GLOBAL + 1)))
            self.assertFalse(can(local=route.MAX_BUCKETS))
            self.assertFalse(can(block=route.MAX_BLOCK_SIZE + 1))

    def test_chunk_boundaries(self):
        self.assertEqual(
            [route.route_chunks(n) for n in NUMELS], [1, 1, 1, 1, 1, 1, 2, 2, 4, 4]
        )


class TestBuiltAtLoad(CustomTestCase):
    expert_map = torch.zeros(NUM_GLOBAL, dtype=torch.int32)  # only its presence is read

    def test_on_builds_every_instantiation_once(self):
        with (
            mock.patch.object(dispatch, "use_route_align", return_value=True),
            mock.patch.object(route, "_jit_module") as build,
        ):
            self.assertTrue(dispatch.prepare_route_align(self.expert_map))
        self.assertCountEqual(
            [c.args for c in build.call_args_list], [(1,), (2,), (4,)]
        )

    def test_off_builds_nothing(self):
        with (
            mock.patch.object(dispatch, "use_route_align", return_value=False),
            mock.patch.object(route, "_jit_module") as build,
        ):
            self.assertFalse(dispatch.prepare_route_align(self.expert_map))
        build.assert_not_called()

    def test_none_built_without_an_expert_map(self):
        with (
            mock.patch.object(dispatch, "use_route_align", return_value=True),
            mock.patch.object(route, "_jit_module") as build,
        ):
            self.assertFalse(dispatch.prepare_route_align(None))
        build.assert_not_called()


class TestBuiltWithoutInit(CustomTestCase):
    """An expert layer built with __new__ alone, as the Marlin MoE kernel test builds one,
    keeps the map and the align instead of failing on a missing attribute."""

    def test_class_default_keeps_the_align(self):
        from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as fp4

        experts = fp4.MuseSpark1xFp4Experts.__new__(fp4.MuseSpark1xFp4Experts)
        torch.nn.Module.__init__(experts)
        experts._expert_map = torch.zeros(NUM_GLOBAL, dtype=torch.int32)
        self.assertIs(experts._use_route_align, False)
        ids = torch.zeros(1, 8, dtype=torch.int32)
        with (
            mock.patch.object(fp4, "route_align_or_fallback") as dispatched,
            mock.patch.object(experts, "_map_and_align", return_value="align"),
        ):
            self.assertEqual(experts._route_marlin(ids, 8), "align")
        dispatched.assert_not_called()


if __name__ == "__main__":
    unittest.main()
