"""Per-forward expert replicas: plan and assignment emulated on every rank, bind
and layout declines, rebind, slot release; on SM90 the kernels."""

import contextlib
import importlib
import random
import sys
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch

EP, E, K = 8, 256, 8
LOCAL = E // EP


def cost(n):
    return 10 * n + 7 * (-(-n // 128) * 128 - n) if n > 0 else 0


def bucket(m, t):
    return (((t * m._TOKEN_HASH_MUL) & 0xFFFFFFFF) >> 16) & (m.PULL_SPLIT_STEPS - 1)


def reference_plan(m, counts, replicas, slots, enabled=True):
    """Plan specification: ([(expert, host, slot, q)], rep_of)."""
    steps = m.PULL_SPLIT_STEPS
    load = [sum(cost(int(c)) for c in counts[r * LOCAL:(r + 1) * LOCAL]) for r in range(EP)]
    load2, free, picks = [2 * v for v in load], [slots] * EP, []
    assert m._candidates(replicas) <= E  # the kernel's precondition, as admission enforces
    order = sorted((e for e in range(E) if enabled and counts[e] > 0), key=lambda e: (-int(counts[e]), e))
    for e in order[: m._candidates(replicas)]:
        home, h = e // LOCAL, cost(int(counts[e]))
        cand = [r for r in range(EP) if free[r] > 0 and r != home]
        if len(picks) < replicas and cand:
            host = min(cand, key=lambda r: (load2[r], r))
            load2[home], load2[host] = load2[home] - h, load2[host] + h
            picks.append([e, host, slots - free[host], 0])
            free[host] -= 1
    rep_of = [-1] * E
    for i, p in enumerate(picks):
        e, host = p[0], p[1]
        home, n = e // LOCAL, int(counts[e])
        l1, l2 = load[home] - cost(n), load[host]

        def after(q):
            mm = (n * q + steps // 2) // steps
            return l1 + cost(n - mm), l2 + cost(mm) + (m.PULL_HOST_COST if mm else 0)

        v, q = min((max(after(q)), q) for q in range(steps + 1))
        p[3] = q if l1 + cost(n) - v >= m.PULL_MIN_GAIN else 0
        load[home], load[host] = after(p[3])
        rep_of[e] = i
    return [tuple(p) for p in picks], rep_of


def reference_assign(m, routes, reps, rep_of, rank):
    """Assignment specification: this rank's local ids."""
    def lid(t, e):
        i = rep_of[e] if e >= 0 else -1
        if i >= 0 and bucket(m, t) < reps[i][3]:
            return LOCAL + reps[i][2] if reps[i][1] == rank else -1
        return e % LOCAL if e >= 0 and e // LOCAL == rank else -1

    return [[lid(t, int(e)) for e in row] for t, row in enumerate(routes)]


def routes_of(rng, tokens, weights):
    rows = [set() for _ in range(tokens)]
    for row in rows:
        while len(row) < K:
            row.add(rng.choices(range(E), weights=weights)[0])
    return [sorted(row) for row in rows]


def counts_of(routes):
    return [sum(row.count(e) for row in routes) for e in range(E)]


def cases():
    rng = random.Random(7)
    skew = [rng.paretovariate(1.2) for _ in range(E)]
    padded = routes_of(rng, 700, skew)
    for t in range(0, 700, 7):
        padded[t] = [-1] * K
    for t in range(3, 700, 11):
        padded[t][K - 1] = -1
    few = [float(e in (3, 4, 5, 40, 41, 77, 78, 130, 131, 200, 201, 250)) for e in range(E)]
    flat = [1.0] * E
    return {"uniform": routes_of(rng, 600, flat), "skew": routes_of(rng, 900, skew),
            "one_rank": routes_of(rng, 700, [50.0 if e // LOCAL == 3 else 1.0 for e in range(E)]),
            "one_expert": routes_of(rng, 500, [400.0 if e == 37 else 1.0 for e in range(E)]),
            "tiny": routes_of(rng, 3, flat), "empty": [],
            "ties": [[(8 * t + k) % 96 for k in range(K)] for t in range(1200)],
            "few_experts": routes_of(rng, 400, few), "padded": padded}


def importorskip(name):
    try:
        return importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        raise unittest.SkipTest(f"needs {name}: {exc}")


def stack(patches):
    s = contextlib.ExitStack()
    for p in patches:
        s.enter_context(p)
    return s


class PlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = importorskip("sglang.kernels.ops.moe.muse_spark_expert_pull")

    def test_emulated_ranks(self):
        m = self.m
        for name, routes in cases().items():
            counts = counts_of(routes)
            before = max(sum(cost(counts[r * LOCAL + j]) for j in range(LOCAL)) for r in range(EP))
            for R, X in ((4, 1), (8, 1), (12, 2), (16, 2)):
                reps, rep_of = reference_plan(m, counts, R, X)
                per_rank = [reference_assign(m, routes, reps, rep_of, r) for r in range(EP)]
                for t, row in enumerate(routes):  # each route on one rank, right slot
                    for k, e in enumerate(row):
                        got = [(r, per_rank[r][t][k]) for r in range(EP) if per_rank[r][t][k] >= 0]
                        self.assertEqual(len(got), int(e >= 0), (name, R, t))
                        if got:
                            rep = reps[rep_of[e]] if got[0][1] >= LOCAL else None
                            want = (rep[1], LOCAL + rep[2]) if rep else (e // LOCAL, e % LOCAL)
                            self.assertEqual((got[0], rep[0] if rep else e), (want, e))
                used = set()
                slots = [[counts[r * LOCAL + j] for j in range(LOCAL)] + [0] * X for r in range(EP)]
                for e, host, slot, q in reps:  # never home, one per slot
                    self.assertTrue(host != e // LOCAL and 0 <= slot < X and (host, slot) not in used)
                    used.add((host, slot))
                    mm = (counts[e] * q + 8) // 16
                    slots[e // LOCAL][e % LOCAL] -= mm
                    slots[host][LOCAL + slot] += mm
                self.assertLessEqual(max(sum(cost(n) for n in s) for s in slots), before, (name, R))
            self.assertEqual(reference_plan(m, counts, 16, 2, enabled=False)[0], [], name)

    def test_balanced_counts_only_and_hash_share(self):
        m, rng, Q = self.m, random.Random(3), self.m.PULL_SPLIT_STEPS
        for n in (0, 5, 640, 2048):  # balanced: nothing moves
            self.assertTrue(all(q == 0 for *_, q in reference_plan(m, [n] * E, 16, 2)[0]), n)
        routes = routes_of(rng, 800, [rng.paretovariate(1.1) for _ in range(E)])
        shuffled = rng.sample(routes, len(routes))
        self.assertEqual(reference_plan(m, counts_of(routes), 16, 2), reference_plan(m, counts_of(shuffled), 16, 2))
        for start, n in ((0, 20480), (12345, 4096), (7, 640)):  # hash share within 2 %
            b = [0] * Q
            for t in range(start, start + n):
                b[bucket(m, t)] += 1
            for q in range(Q + 1):
                self.assertLessEqual(abs(sum(b[:q]) - n * q / Q), max(3, 0.02 * n))

    @unittest.skipUnless(sys.platform.startswith("linux"), "needs CUDA")
    def test_kernels_match_references_gpu(self):
        if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9):
            self.skipTest("needs SM90")
        m, dev = self.m, torch.device("cuda")
        gs = torch.arange(E, dtype=torch.bfloat16, device=dev)
        cur = torch.rand(2, E, device=dev).to(torch.bfloat16)  # the layer's scales: not the bound ones
        for name, routes in cases().items():
            ids = torch.tensor(routes, dtype=torch.int32, device=dev)
            for R, X in ((8, 1), (16, 2)) if routes else ():
                reps, rep_of = reference_plan(m, counts_of(routes), R, X)
                for rank in range(EP):
                    plan = m.ExpertPullPlan(num_experts=E, ep_size=EP, rank=rank, replicas=R, slots_per_rank=X,
                                            src_table=torch.zeros((EP, 4), dtype=torch.int64, device=dev),
                                            gs13_all=gs, gs2_all=gs + 1,
                                            enabled=torch.ones(1, dtype=torch.int32, device=dev))
                    own = cur[:, rank * LOCAL:(rank + 1) * LOCAL]
                    out = plan.assign(ids, own[0], own[1]).tolist()
                    key = (name, R, rank)
                    self.assertTrue(torch.equal(torch.stack([plan.gs13_ext[:LOCAL], plan.gs2_ext[:LOCAL]]), own))
                    self.assertEqual((plan.counts.tolist(), plan.rep_of.tolist()), (counts_of(routes), rep_of), key)
                    self.assertEqual([tuple(r) for r in plan.rep.tolist()[: len(reps)]], list(reps), key)
                    self.assertEqual(out, reference_assign(m, routes, reps, rep_of, rank), key)
                    for e, host, slot, q in reps:
                        if host == rank and q > 0:
                            self.assertEqual((plan.pull_src[slot].item(), plan.gs13_ext[LOCAL + slot].item()),
                                             (e, float(e)))
        plan.enabled.zero_()  # a plan kept with replicas off: local ids and the layer's scales, in a graph too
        own, graph = cur[:, :LOCAL].clone(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = plan.assign(ids, own[0], own[1])
        for k in (0, 1):  # each scale changed alone
            own[k] *= 2
            plan.gs13_ext.zero_(), plan.gs2_ext.zero_(), graph.replay()
            self.assertTrue(torch.equal(torch.stack([plan.gs13_ext[:LOCAL], plan.gs2_ext[:LOCAL]]), own))
            self.assertEqual(out.tolist(), reference_assign(m, routes, [], [-1] * E, EP - 1))


class GuardsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bind = importorskip("sglang.srt.layers.muse_spark.muse_spark_expert_pull_bind")
        cls.model = importorskip("sglang.srt.models.muse_spark")

    def _patch_model(self, **kw):
        m, po, tp = self.model, mock.patch.object, NS(world_size=EP, rank_in_group=2, cpu_group=None)
        return [po(m.torch.cuda, "is_available", return_value=True), po(m, "get_parallel", return_value=NS(tp_group=tp)),
                po(m.envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_PULL, "get", return_value=True),
                *[po(m, k, v) for k, v in kw.items()]]

    def _possible(self, e, slots=2, home=2, running=32, draft=7, det=False, env=False, **moe):
        loc = e // EP
        emap = torch.full((e,), -1, dtype=torch.int32)
        emap[home * loc:(home + 1) * loc] = torch.arange(loc, dtype=torch.int32)
        ex = NS(num_local_experts=loc, global_num_experts=e, _expert_map=emap, top_k=K, _sm_major=9)
        moe = {"enable_eplb": False, "expert_distribution_recorder_mode": None, "elastic_ep_backend": None, **moe}
        exe = NS(deterministic=NS(enable_deterministic_inference=det), moe=NS(**moe), graph=NS(cuda_graph_config=None))
        spec = lambda: NS(speculative_num_draft_tokens=draft) if draft else 1 / 0  # noqa: E731
        with stack([*self._patch_model(get_exec=lambda: exe, get_global_experts_capturer=lambda: None,
                                       get_schedule=lambda: NS(max_running_requests=running)),
                    mock.patch("sglang.srt.runtime_context.get_spec", spec),
                    mock.patch.object(self.model.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE, "get", return_value=env)]):
            return self.model._expert_pull_possible(ex, slots)

    def test_layout_predicate(self):
        for kw in ({}, {"draft": 8}, {"draft": 0}, {"running": 731}):  # draft 0: config unreadable, admitted
            self.assertTrue(self._possible(E, **kw), kw)
        for kw in ({"det": True}, {"env": True}, {"enable_eplb": True}, {"expert_distribution_recorder_mode": "s"},
                   {"elastic_ep_backend": "x"}, {"home": 3}, {"running": 732}):  # 5,124-token verify steps: dense
            self.assertFalse(self._possible(E, **kw), kw)
        for running, draft, ok in ((1279, 1, True), (1280, 1, False), (32, 39, True), (32, 40, False), (1280, 0, False)):
            self.assertEqual(self._possible(64, running=running, draft=draft), ok)  # dense at 1,280 tokens
        with self.assertLogs(self.model.logger, "INFO") as logs:  # every decline says why
            self._possible(E, home=3)
        self.assertIn("declined: expert placement", logs.output[0])
        for e in (8, 16, 32, 64):  # from config alone (all ranks alike, before slots are taken)
            for slots, cp in ((1, 16), (2, 32), (3, 64), (4, 64)):  # E=8: 32 x 7-token verify steps are dense
                self.assertEqual(self._possible(e, slots), e >= cp and e > 8, (e, slots))

    def _layers(self):
        out = [torch.nn.Module() for _ in range(2)]
        for ex in out:
            for n in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
                setattr(ex, n, torch.zeros(64, dtype=torch.int32))
            ex.w13_weight_scale_2 = ex.w2_weight_scale_2 = torch.ones(LOCAL, dtype=torch.bfloat16)
            ex.num_local_experts, ex._pull = LOCAL, None
        return out

    def _bind(self, layers, hosts=None, nvlink=True, fail_map=False, visible="", export=None, probe=lambda *a: 7):
        b, po = self.bind, mock.patch.object
        rows = [[(b"h", 0, 0, 7, 16)] * 4 + [[[0] * LOCAL, [0] * LOCAL]] for _ in layers]
        calls = []

        def gather(out, obj, group=None):
            calls.append(1)
            for r in range(len(out)):
                out[r] = (rows, obj[1], r, hosts[r] if hosts else "node", r) if len(calls) == 1 else obj

        enabled = torch.zeros(1, dtype=torch.int32)
        patches = [po(b.dist, "all_gather_object", side_effect=gather), po(b, "_export", side_effect=export or (lambda _: rows)),
                   po(b, "_open", side_effect=RuntimeError("map") if fail_map else (lambda *a: 4096)),
                   *[po(b.torch.cuda, k, return_value=v) for k, v in
                     (("current_device", 0), ("can_device_access_peer", True), ("synchronize", None))],
                   mock.patch("sglang.srt.distributed.device_communicators.custom_all_reduce_utils.is_full_nvlink",
                              return_value=nvlink),
                   mock.patch("sglang.kernels.ops.moe.muse_spark_expert_pull.peer_checksum", side_effect=probe),
                   mock.patch.dict(b.os.environ, {"CUDA_VISIBLE_DEVICES": visible})]
        with stack(patches), self.assertLogs(b.logger, level="INFO") as logs:
            got = b.bind_expert_pull(layers, able=True, enabled=enabled, group=None, rank=0, world=EP,
                                     replicas=16, slots_per_rank=2)
        return got, int(enabled.item()), "\n".join(logs.output)

    def test_bind_declines_and_failed_rebind(self):
        for name, kw, reason in (("several hosts", {"hosts": ["a"] * 4 + ["b"] * 4}, "more than one host"),
                                 ("no full NVLink", {"nvlink": False}, "NVLink"), ("mapping", {"fail_map": True}, "map"),
                                 ("device list", {"visible": "x"}, "export")):
            layers = self._layers()
            got, flag, log = self._bind(layers, **kw)
            self.assertEqual((got, flag, [ex._pull for ex in layers]), (False, 0, [None, None]), name)
            self.assertTrue("replicas off" in log and reason in log, name)
        layers = self._layers()
        self.assertEqual(self._bind(layers)[:2], (True, 1))
        plans = [ex._pull for ex in layers]
        held = [(p.src_table, p.gs13_all, p.gs13_ext) for p in plans]
        self.assertEqual(self._bind(layers)[:2], (True, 1))  # a rebind updates in place
        self.assertEqual([ex._pull for ex in layers], plans)
        self.assertTrue(all(h[0] is p.src_table and h[1] is p.gs13_all and h[2] is p.gs13_ext
                            for h, p in zip(held, plans)))
        n = iter(range(10**6))
        for kw in ({"nvlink": False}, {"export": RuntimeError("lost")},  # failed rebinds: plans kept, flag 0
                   {"probe": lambda *a: 7 if next(n) < 28 else 0}):  # layer 0 rebound, the last fails
            for ex in layers:  # new weights' scales, then the failed rebind
                ex.w13_weight_scale_2, ex.w2_weight_scale_2 = torch.rand(2, LOCAL).to(torch.bfloat16)
            got, flag, _ = self._bind(layers, **kw)
            self.assertEqual((got, flag, [ex._pull for ex in layers]), (False, 0, plans), kw)
            self._check_forward_scales(layers)

    def _check_forward_scales(self, layers):
        """The forward hands the layer's own scales to the plan, whose kernel (emulated
        here: its two stores) puts them where the dense GEMMs read them."""
        fp4 = importorskip("sglang.srt.layers.muse_spark.muse_spark_fp4_moe")

        def assign(plan, ids, gs13, gs2):
            plan.gs13_ext[:LOCAL].copy_(gs13), plan.gs2_ext[:LOCAL].copy_(gs2)
            raise StopIteration

        stub = {"sgl_kernel": NS(), "sgl_kernel.scalar_type": NS(scalar_types=None)}
        for ex in layers:
            ex.intermediate_size_per_partition, ex._expert_map, ex._dense_weights_prefetched = 64, None, True
            ex._uses_dense_route_gemm = ex.pulls_replicas = lambda *a: True
            with mock.patch.object(type(ex._pull), "assign", assign), mock.patch.dict(sys.modules, stub), \
                    self.assertRaises(StopIteration):
                fp4.MuseSpark1xFp4Experts._marlin_expert_outputs(ex, torch.zeros(4, 8), torch.ones(4, K),
                                                                  torch.zeros(4, K, dtype=torch.int32))
            self.assertTrue(torch.equal(ex._pull.gs13_ext[:LOCAL], ex.w13_weight_scale_2))
            self.assertTrue(torch.equal(ex._pull.gs2_ext[:LOCAL], ex.w2_weight_scale_2))

    def test_slot_release(self):
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import DenseWeightPrefetch

        released = []
        prefetch = NS(replica_slots=2, w13=torch.zeros(1), drop_replica_slots=lambda: released.append(1))
        layers = self._layers()
        for ex in layers:
            ex.dense_prefetch = prefetch
        stub = NS(_dense_weight_prefetch=prefetch, _expert_pull_enabled=torch.zeros(1),
                  layers=[NS(is_moe_layer=True, mlp=NS(experts=ex)) for ex in layers])
        for plans, want in ((False, [1]), (True, [])):  # first bind only
            layers[0]._pull = object() if plans else None
            released.clear()
            with stack(self._patch_model(MuseSpark1xFp4Experts=type(layers[0]))), \
                    mock.patch.object(self.bind, "bind_expert_pull", return_value=False):
                self.model.MuseSpark1xModel.bind_expert_pull(stub)
            self.assertEqual(released, want, plans)
        p = DenseWeightPrefetch.__new__(DenseWeightPrefetch)
        p.num_experts, p.replica_slots, p.w13, p.w2 = 4, 2, torch.zeros(6, 2), torch.zeros(6, 2)
        with mock.patch.object(torch, "empty_like", side_effect=torch.OutOfMemoryError("no room")):
            p.drop_replica_slots()  # no room for the smaller copy: the slots stay
        self.assertEqual((p.w13.shape[0], p.replica_slots), (6, 2))
        p.drop_replica_slots()
        self.assertEqual((p.w13.shape[0], p.w2.shape[0], p.replica_slots), (4, 4, 0))


if __name__ == "__main__":
    unittest.main()
