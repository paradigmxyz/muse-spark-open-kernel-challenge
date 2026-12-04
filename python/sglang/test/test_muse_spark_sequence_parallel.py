"""CPU behavior of the Muse Spark local-expert sequence-parallel (SP) path.

Everything runs on CPU without a CUDA device and without compiling kernels.
Collectives exchange real tensors between rank threads of this process, and
model methods run on lightweight owners, so no checkpoint or engine is needed.
Geometries are small synthetic shapes, not a model configuration.
"""

import threading
import types
import unittest
from dataclasses import replace
from unittest import mock

import torch

from sglang.srt.arg_groups.layernorm_sp_hook import validate_layernorm_sp
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.muse_spark import muse_spark_sp_reference as sp
from sglang.srt.layers.muse_spark.muse_spark_sp_reference import Calibration
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import muse_spark

MUSE = "MuseSparkForConditionalGeneration"
# Synthetic MoE geometry: hidden, expert hidden, experts, top-k.
GEOMETRY = (64, 32, 16, 2)


class ThreadGroup:
    """In-process TP group: each rank is a thread and collectives block like NCCL."""

    def __init__(self, world):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=30)
        self.slots = [None] * world
        self.calls = [[] for _ in range(world)]

    def _exchange(self, rank, value):
        self.slots[rank] = value
        self.barrier.wait()
        values = list(self.slots)
        self.barrier.wait()
        return values

    def rank(self, rank):
        group = self

        class Rank:
            world_size = group.world
            rank_in_group = rank

            def all_gather_into_tensor(self, output, local):
                group.calls[rank].append(("AG", tuple(local.shape)))
                output.copy_(torch.cat(group._exchange(rank, local.clone())))

            def reduce_scatter_tensor(self, output, full):
                group.calls[rank].append(("RS", tuple(full.shape)))
                values = group._exchange(rank, full.clone())
                output.copy_(torch.stack(values).sum(0).chunk(group.world)[rank])

            def all_gather_object(self, value):
                return group._exchange(rank, value)

        return Rank()

    def run(self, fn):
        results, errors = [None] * self.world, []

        def body(rank):
            try:
                results[rank] = fn(rank, self.rank(rank))
            except BaseException as exc:  # surfaced in the main thread
                errors.append(exc)
                self.barrier.abort()

        threads = [threading.Thread(target=body, args=(r,)) for r in range(self.world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results


class NoCollective:
    """TP group that must never be asked: the SP verdict needs no communication."""

    def __init__(self, world, rank=0):
        self.world_size = world
        self.rank_in_group = rank

    def __getattr__(self, name):
        raise AssertionError(f"the SP verdict used the TP group: {name}")


def shards(x, world):
    rows = -(-x.shape[0] // world)
    padded = torch.nn.functional.pad(x, (0, 0, 0, rows * world - x.shape[0]))
    return list(padded.chunk(world)) if rows else [x[:0]] * world


def favorable_calibration():
    # Slow compute makes avoided FLOPs dominate: shards whenever rows are saved.
    return Calibration(compute_flops_s=1.0, margin=1.0)


class Collectives(unittest.TestCase):
    def test_gather_and_scatter_equal_replicated_reduction(self):
        for world in (2, 3, 4):
            for m in (0, 1, world - 1, 5, 11):
                x = torch.arange(m * 6, dtype=torch.float32).reshape(m, 6)
                local = shards(x, world)

                def rank_fn(rank, group):
                    full = sp.gather_rows(local[rank], group, m)
                    self.assertTrue(torch.equal(full, x))
                    # Each rank's local experts contribute a partial for every row.
                    partial = full * (rank + 1)
                    return sp.scatter_expert_output(partial, group, m)

                out = ThreadGroup(world).run(rank_fn)
                reduced = x * sum(range(1, world + 1))
                self.assertTrue(torch.equal(torch.cat(out)[:m], reduced), (world, m))
                # Padding rows never carry expert output.
                self.assertFalse(torch.cat(out)[m:].any())

    def test_routing_is_gathered_with_the_rows(self):
        world, m = 3, 7
        x = torch.randn(m, 4)
        scores = torch.rand(m, 2)
        ids = torch.randint(0, 16, (m, 2))

        def rank_fn(rank, group):
            return sp.gather_expert_inputs(
                shards(x, world)[rank],
                shards(scores, world)[rank],
                shards(ids, world)[rank],
                group,
                m,
            )

        for full, s, i in ThreadGroup(world).run(rank_fn):
            self.assertTrue(torch.equal(full, x))
            self.assertTrue(torch.equal(s, scores))
            self.assertTrue(torch.equal(i, ids))

    def test_invalid_geometry_fails_before_any_collective(self):
        group = ThreadGroup(2)
        rank = group.rank(0)
        with self.assertRaises(ValueError):
            sp.gather_rows(torch.zeros(2, 3), rank, 5)
        with self.assertRaises(ValueError):
            sp.gather_expert_inputs(
                torch.zeros(2, 3), torch.zeros(1, 2), torch.zeros(1, 2), rank, 2
            )
        with self.assertRaises(ValueError):
            sp.scatter_expert_output(torch.zeros(2, 3), rank, 3)
        self.assertEqual(group.calls, [[], []])


class Policy(unittest.TestCase):
    def admits(self, **kw):
        args = dict(
            enabled=True,
            extend=True,
            supported=True,
            mode=sp.EAGER,
            dtype=torch.bfloat16,
            m=1001,
            geometry=GEOMETRY,
            world=4,
            calibration=favorable_calibration(),
        )
        args.update(kw)
        return sp.admits(**args)

    def test_fails_closed(self):
        self.assertTrue(self.admits())
        for change in (
            dict(enabled=False),
            dict(extend=False),
            dict(supported=False),
            dict(dtype=torch.float16),
            dict(world=1),
            dict(mode=sp.UNSUPPORTED),
            dict(calibration=None),
            dict(calibration=replace(favorable_calibration(), margin=0.5)),
            dict(
                calibration=replace(
                    favorable_calibration(), step_latency_s=float("nan")
                )
            ),
            dict(calibration=replace(favorable_calibration(), reshard_bytes_s=0.0)),
        ):
            self.assertFalse(self.admits(**change), change)

    def test_breakable_buckets_must_divide_the_world(self):
        self.assertTrue(self.admits(mode=sp.BREAKABLE, m=1000))
        self.assertFalse(self.admits(mode=sp.BREAKABLE, m=1001))
        self.assertTrue(self.admits(mode=sp.EAGER, m=1001))

    def test_verdict_is_the_cost_comparison(self):
        calibration = Calibration()
        seen = set()
        for m in (10, 10**2, 10**3, 10**4, 10**5, 10**6):
            cost = sp.shape_cost(m, *GEOMETRY, 4, calibration, layers=4, moe_layers=2)
            expected = cost["saved_s"] > cost["overhead_s"]
            got = self.admits(m=m, calibration=calibration, layers=4, moe_layers=2)
            self.assertEqual(got, expected, m)
            seen.add(got)
        # Small shapes stay on the TP path under the default priors.
        self.assertIn(False, seen)

    def test_collective_charge_follows_the_ring(self):
        """Extra ring steps and resharded bytes grow with the world; no TP is special."""
        calibration = Calibration()
        costs = [
            sp.shape_cost(4096, *GEOMETRY, world, calibration, layers=4, moe_layers=4)
            for world in (2, 4, 8, 16)
        ]
        overheads = [cost["overhead_s"] for cost in costs]
        savings = [cost["saved_s"] for cost in costs]
        self.assertEqual(overheads, sorted(overheads))
        self.assertEqual(savings, sorted(savings))
        # Padding copies are charged only when the tokens do not divide the
        # world: 4097 and 4104 move the same padded rows, 4097 also copies.
        odd = sp.shape_cost(4097, *GEOMETRY, 8, calibration)["overhead_s"]
        even = sp.shape_cost(4104, *GEOMETRY, 8, calibration)["overhead_s"]
        self.assertGreater(odd, even)

    def test_verdict_never_shards_a_predicted_loss_at_any_world(self):
        calibration = Calibration()
        geometries = (GEOMETRY, (256, 128, 32, 4), (96, 384, 8, 1))
        lengths = sorted({int(1.25**i) for i in range(80)} | {10**6 + 1})
        seen = set()
        for geometry in geometries:
            for world in (2, 3, 4, 8):
                for m in lengths:
                    cost = sp.shape_cost(
                        m, *geometry, world, calibration, layers=6, moe_layers=3, taps=2
                    )
                    for mode in (sp.EAGER, sp.BREAKABLE):
                        got = self.admits(
                            mode=mode,
                            m=m,
                            geometry=geometry,
                            world=world,
                            calibration=calibration,
                            layers=6,
                            moe_layers=3,
                            taps=2,
                        )
                        expected = cost["saved_s"] > cost["overhead_s"] and (
                            mode == sp.EAGER or m % world == 0
                        )
                        self.assertEqual(got, expected, (geometry, world, m, mode))
                        seen.add((world, got))
                        if got:
                            # Even without the margin the model predicts a gain.
                            raw = cost["overhead_s"] / calibration.margin
                            self.assertGreater(cost["saved_s"], raw)
        # Every world size both keeps short forwards on TP and shards long ones.
        self.assertEqual(seen, {(w, v) for w in (2, 3, 4, 8) for v in (False, True)})

    def test_overhead_is_only_collectives_and_copies(self):
        # With free collectives and copies nothing else is charged: no fixed
        # per-layer term outside the ring steps.
        free = replace(
            Calibration(),
            step_latency_s=1e-30,
            reshard_bytes_s=1e30,
            gather_bytes_s=1e30,
            copy_bytes_s=1e30,
        )
        for m in (999, 1000):
            cost = sp.shape_cost(m, *GEOMETRY, 4, free, layers=8, moe_layers=8, taps=2)
            self.assertLess(cost["overhead_s"], 1e-20, m)

    def test_geometry_that_loses_per_row_never_shards(self):
        # Per-row collective charge above the per-row saving: no world size
        # or length can recover it, whatever the fixed costs are.
        slow = replace(Calibration(), reshard_bytes_s=1e6)
        free = replace(slow, step_latency_s=1e-30)
        per_row = sp.shape_cost(8 * 10**6, *GEOMETRY, 8, free, layers=4, moe_layers=2)
        self.assertLess(per_row["saved_s"], per_row["overhead_s"])
        for world in (2, 3, 4, 8):
            for m in (world, 999, 5000 * world, 10**7):
                for mode in (sp.EAGER, sp.BREAKABLE):
                    self.assertFalse(
                        self.admits(
                            mode=mode,
                            m=m,
                            world=world,
                            calibration=slow,
                            layers=4,
                            moe_layers=2,
                        ),
                        (world, m, mode),
                    )

    def test_each_world_has_one_crossover_without_a_length_window(self):
        """On lengths that divide the world, sharding starts once and stays on."""
        calibration = Calibration()
        geometry = (256, 128, 32, 4)
        crossovers = {}
        for world in (2, 4, 8):
            lengths = sorted({world * int(1.1**i) for i in range(200)})
            verdicts = [
                self.admits(
                    mode=sp.BREAKABLE,
                    m=m,
                    geometry=geometry,
                    world=world,
                    calibration=calibration,
                    layers=4,
                    moe_layers=4,
                )
                for m in lengths
            ]
            self.assertFalse(verdicts[0], world)
            self.assertTrue(verdicts[-1], world)
            first = verdicts.index(True)
            self.assertTrue(all(verdicts[first:]), world)
            crossovers[world] = lengths[first]
        # The crossover is a property of the cost model, not of one world.
        self.assertEqual(len(set(crossovers.values())), len(crossovers), crossovers)

    def test_capture_query_is_false_without_a_device(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            self.assertFalse(sp._capturing())

    def test_bucket_plan_and_row_check(self):
        plan = sp.BucketPlan()
        self.assertTrue(plan.resolve(64, True))
        self.assertFalse(plan.resolve(32, False))
        # The record wins over a later verdict and never raises on one rank.
        self.assertTrue(plan.resolve(64, False))
        self.assertFalse(plan.resolve(32, True))
        sp.check_rows(True, 3, 10, 4)
        sp.check_rows(False, 10, 10, 4)
        with self.assertRaises(RuntimeError):
            sp.check_rows(True, 10, 10, 4)
        with self.assertRaises(RuntimeError):
            sp.check_rows(False, 3, 10, 4)

    def test_construction_consensus(self):
        sig = (GEOMETRY,)
        cases = (
            ([(True, True, sig)] * 3, (True, True)),
            ([(True, True, sig), (True, False, sig), (True, True, sig)], (True, False)),
            (
                [(True, True, sig), (True, True, ((1, 2, 3, 4),)), (True, True, sig)],
                (True, False),
            ),
            ([(False, False, sig)] * 3, (False, False)),
        )
        for plans, expected in cases:
            out = ThreadGroup(3).run(
                lambda rank, group: sp.consensus_plan(group, *plans[rank])
            )
            self.assertEqual(out, [expected] * 3, plans)

    def test_graph_mode_caches_imports_but_not_scope(self):
        with mock.patch.object(sp.graph_mode, "_modules", None, create=True):
            sp.graph_mode()
            modules = sp.graph_mode._modules
            self.assertIsNotNone(modules)
            sp.graph_mode()
            self.assertIs(sp.graph_mode._modules, modules)
            self._assert_graph_mode_follows_prefill_scopes()
            self.assertIs(sp.graph_mode._modules, modules)

    def test_graph_mode_follows_prefill_scopes(self):
        self._assert_graph_mode_follows_prefill_scopes()

    def _assert_graph_mode_follows_prefill_scopes(self):
        bcg = "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph"
        scope = "sglang.srt.model_executor.runner_utils.prefill_graph"
        for in_scope, breakable, full, expected in (
            (False, False, False, sp.EAGER),
            (True, True, False, sp.BREAKABLE),
            (True, True, True, sp.UNSUPPORTED),
            (True, False, False, sp.UNSUPPORTED),
        ):
            with (
                mock.patch(f"{scope}.is_in_prefill_graph_scope", return_value=in_scope),
                mock.patch(f"{scope}.is_in_full_prefill_graph", return_value=full),
                mock.patch(f"{bcg}.is_in_breakable_cuda_graph", return_value=breakable),
            ):
                self.assertEqual(sp.graph_mode(), expected)
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            self.assertEqual(sp.graph_mode(), sp.UNSUPPORTED)


class Validation(unittest.TestCase):
    """--enable-layernorm-sp validation with local Marlin experts.

    The only relaxations over the FlashInfer all-to-all path are the expert
    backends (Marlin runner with no all-to-all) and the TP/EP pair, which
    only has to give each TP rank its own expert shard. Every other check
    keeps rejecting what it rejected before.
    """

    LOCAL = dict(
        architecture=MUSE,
        tp_size=2,
        ep_size=2,
        attn_dp_enabled=False,
        speculative_algorithm=None,
        quantization="modelopt_fp4",
        moe_runner_backend="marlin",
        moe_a2a_backend="none",
    )

    def test_local_experts_accept_any_tp_with_matching_ep(self):
        for tp in (2, 3, 4, 8):
            for spec in (None, "DFLASH"):
                validate_layernorm_sp(
                    **{
                        **self.LOCAL,
                        "tp_size": tp,
                        "ep_size": tp,
                        "speculative_algorithm": spec,
                    }
                )

    def test_local_experts_keep_every_other_check(self):
        rejected = (
            # No sequence to shard on one rank.
            dict(tp_size=1, ep_size=1),
            # Each TP rank must own exactly one expert shard.
            dict(tp_size=8, ep_size=1),
            dict(tp_size=4, ep_size=2),
            dict(tp_size=2, ep_size=4),
            # Weights stay serialized NVFP4.
            dict(quantization=None),
            dict(quantization="fp8"),
            # Only the Marlin runner without an all-to-all is local.
            dict(moe_runner_backend="auto"),
            dict(moe_a2a_backend="deepep"),
            dict(moe_a2a_backend="flashinfer"),
            dict(enable_megamoe_for_layernorm_sp=True),
            # Topology, speculation and pipeline checks are unchanged.
            dict(attn_dp_enabled=True),
            dict(speculative_algorithm="EAGLE"),
            dict(speculative_algorithm="NGRAM"),
            dict(pp_size=2),
            dict(architecture="SomeOtherModel"),
        )
        for change in rejected:
            with self.assertRaises(ValueError, msg=change):
                validate_layernorm_sp(**{**self.LOCAL, **change})

    def test_server_args_keep_the_bf16_dispatch_check(self):
        """The resolved server config still rejects NVFP4 dispatch payloads."""
        from sglang.srt.arg_groups import layernorm_sp_hook as hook
        from sglang.srt.environ import envs

        resolved = dict(self.LOCAL, speculative_algorithm="DFLASH")
        del resolved["architecture"], resolved["attn_dp_enabled"]
        cfg = types.SimpleNamespace(
            enable_layernorm_sp=True,
            enable_megamoe_for_layernorm_sp=False,
            pp_size=1,
            **resolved,
        )
        model = types.SimpleNamespace(
            hf_config=types.SimpleNamespace(architectures=[MUSE])
        )
        with (
            mock.patch.object(hook, "resolving_view", return_value=cfg),
            mock.patch.object(hook, "model_config_of", return_value=model),
            mock.patch.object(hook, "attn_dp_enabled_of", return_value=False),
        ):
            for dispatch in (False, True):
                with envs.SGLANG_MOE_NVFP4_DISPATCH.override(dispatch):
                    if dispatch:
                        with self.assertRaises(ValueError):
                            hook.handle_layernorm_sp(object())
                    else:
                        hook.handle_layernorm_sp(object())

    def test_only_the_local_expert_relaxation_is_new(self):
        """Exhaustive grid: accepted == FlashInfer rules or the local relaxation."""
        from sglang.srt.layers.layernorm_sp import SP_SUPPORTED_ARCHITECTURES

        def flashinfer_rules(c):
            muse = c["architecture"] == MUSE
            megamoe = c["enable_megamoe_for_layernorm_sp"]
            if megamoe and not muse:
                return False
            if c["architecture"] not in SP_SUPPORTED_ARCHITECTURES or c["tp_size"] <= 1:
                return False
            if muse:
                if (c["tp_size"], c["ep_size"]) not in ((4, 4), (8, 8)):
                    return False
                if c["quantization"] != "modelopt_fp4" and not (
                    c["quantization"] is None and megamoe
                ):
                    return False
                if megamoe:
                    if c["moe_a2a_backend"] not in ("none", "flashinfer"):
                        return False
                elif c["moe_a2a_backend"] != "flashinfer":
                    return False
                if c["moe_runner_backend"] != "flashinfer_trtllm":
                    return False
            spec = c["speculative_algorithm"]
            return (
                not c["attn_dp_enabled"]
                and (spec is None or (muse and spec == "DFLASH"))
                and c["pp_size"] == 1
            )

        def local_relaxation(c):
            return (
                c["architecture"] == MUSE
                and c["moe_runner_backend"] == "marlin"
                and c["moe_a2a_backend"] == "none"
                and not c["enable_megamoe_for_layernorm_sp"]
                and c["tp_size"] > 1
                and c["ep_size"] == c["tp_size"]
                and c["quantization"] == "modelopt_fp4"
                and not c["attn_dp_enabled"]
                and c["speculative_algorithm"] in (None, "DFLASH")
                and c["pp_size"] == 1
            )

        axes = dict(
            architecture=(MUSE, "Qwen3ForCausalLM", "SomeOtherModel"),
            tp_size=(1, 2, 4, 8),
            ep_size=(1, 2, 4, 8),
            quantization=("modelopt_fp4", None, "fp8"),
            moe_a2a_backend=("none", "flashinfer", "deepep"),
            moe_runner_backend=("marlin", "flashinfer_trtllm", "auto"),
            attn_dp_enabled=(False, True),
            speculative_algorithm=(None, "DFLASH", "EAGLE"),
            pp_size=(1, 2),
            enable_megamoe_for_layernorm_sp=(False, True),
        )
        configs = [dict()]
        for name, values in axes.items():
            configs = [{**c, name: v} for c in configs for v in values]
        relaxed = 0
        for config in configs:
            try:
                validate_layernorm_sp(**config)
                accepted = True
            except ValueError:
                accepted = False
            expected = flashinfer_rules(config) or local_relaxation(config)
            self.assertEqual(accepted, expected, config)
            if accepted and not flashinfer_rules(config):
                relaxed += 1
                # The same configuration on the FlashInfer path passes every
                # check: only the expert backends and TP/EP pair were relaxed.
                validate_layernorm_sp(
                    **{
                        **config,
                        "tp_size": 8,
                        "ep_size": 8,
                        "moe_a2a_backend": "flashinfer",
                        "moe_runner_backend": "flashinfer_trtllm",
                    }
                )
        self.assertGreater(relaxed, 0)


class Integration(unittest.TestCase):
    def tearDown(self):
        layernorm_sp.set_muse_sp_reference(None)

    def test_runs_sp_follows_the_published_verdict(self):
        with mock.patch.object(layernorm_sp, "layernorm_sp_enabled", return_value=True):
            layernorm_sp.set_muse_sp_reference(None)
            self.assertTrue(layernorm_sp.runs_sp(ForwardMode.EXTEND))
            layernorm_sp.set_muse_sp_reference(False)
            self.assertFalse(layernorm_sp.runs_sp(ForwardMode.EXTEND))
            layernorm_sp.set_muse_sp_reference(True)
            self.assertTrue(layernorm_sp.runs_sp(ForwardMode.EXTEND))
            self.assertFalse(layernorm_sp.runs_sp(ForwardMode.DECODE))
        with mock.patch.object(
            layernorm_sp, "layernorm_sp_enabled", return_value=False
        ):
            self.assertFalse(layernorm_sp.runs_sp(ForwardMode.EXTEND))

    def test_reference_linears_skip_fused_collectives(self):
        linear = types.SimpleNamespace(
            _sp_reference=True, _sp_use_cutlass=True, bias=None
        )
        self.assertFalse(layernorm_sp.sp_fused_matmul_eligible(linear))

    def test_moe_reference_forward(self):
        world, m, hidden = 2, 5, 4
        x = torch.arange(m * hidden, dtype=torch.float32).reshape(m, hidden)
        scores = torch.rand(m, 2)
        ids = torch.randint(0, 16, (m, 2), dtype=torch.int32)
        for nvfp4 in (False, True):
            calls = [[] for _ in range(world)]

            def rank_fn(rank, group):
                def norm(t):
                    calls[rank].append(("norm", tuple(t.shape)))
                    return t + 1

                def experts(t, s, i, postnorm, **kw):
                    calls[rank].append(("experts", t.shape[0], sorted(kw)))
                    self.assertNotIn("packed_topk_ids", kw)
                    self.assertTrue(torch.equal(t, x + 1))
                    self.assertTrue(torch.equal(i, ids))
                    self.assertEqual(postnorm, "postnorm")
                    if nvfp4:
                        self.assertIsNone(kw["pre_expert_norm"])
                        self.assertEqual(kw["forward_batch"], "batch")
                    return t * (rank + 1)

                experts.post_expert_norm = "postnorm"
                owner = types.SimpleNamespace(
                    pre_expert_norm=norm,
                    experts=experts,
                    nvfp4_checkpoint=nvfp4,
                    layer_idx=3,
                    sp_plan=sp.BucketPlan(),
                )
                return muse_spark.MuseSpark1xMoE._forward_sp_reference(
                    owner,
                    shards(x, world)[rank],
                    shards(scores, world)[rank],
                    shards(ids, world)[rank],
                    "batch",
                )

            ranks = threading.local()
            group = ThreadGroup(world)

            def per_rank(rank, g):
                ranks.group = g
                return rank_fn(rank, g)

            parallel = lambda: types.SimpleNamespace(tp_group=ranks.group)
            with (
                mock.patch.object(muse_spark, "get_parallel", parallel),
                mock.patch.object(layernorm_sp, "sp_num_tokens", return_value=m),
            ):
                out = group.run(per_rank)
            expected = (x + 1) * sum(range(1, world + 1))
            self.assertTrue(torch.equal(torch.cat(out)[:m], expected))
            for rank in range(world):
                # Prenorm once on the local shard; experts see every real row.
                self.assertEqual(calls[rank][0], ("norm", (-(-m // world), hidden)))
                self.assertEqual(calls[rank][1][:2], ("experts", m))
                self.assertEqual(len(calls[rank]), 2)

    def owner(self, supported=True, no_a2a=True):
        hidden, expert_hidden, experts, top_k = GEOMETRY
        moe = types.SimpleNamespace(
            hidden_size=hidden,
            expert_hidden_size=expert_hidden,
            num_experts=experts,
            top_k=top_k,
        )
        layers = [
            types.SimpleNamespace(is_moe_layer=False, mlp=None),
            types.SimpleNamespace(is_moe_layer=True, mlp=moe),
        ]
        return types.SimpleNamespace(
            _sp_no_a2a=no_a2a,
            _sp_reference_supported=supported,
            _sp_bucket_plan=sp.BucketPlan(),
            layers=layers,
            layers_to_capture=[],
        )

    def publish(
        self,
        owner,
        mode,
        m,
        extend=True,
        world=4,
        cp=False,
        enabled=True,
        group=None,
        forward_mode=None,
    ):
        if forward_mode is None:
            forward_mode = ForwardMode.EXTEND if extend else ForwardMode.DECODE
        batch = types.SimpleNamespace(forward_mode=forward_mode)
        parallel = types.SimpleNamespace(tp_group=group or NoCollective(world))
        with (
            mock.patch.object(muse_spark, "get_parallel", return_value=parallel),
            mock.patch.object(muse_spark, "is_cp_active", return_value=cp),
            mock.patch.object(sp, "graph_mode", return_value=mode),
            mock.patch.object(
                layernorm_sp, "layernorm_sp_enabled", return_value=enabled
            ),
            mock.patch.object(sp, "DEFAULT_CALIBRATION", favorable_calibration()),
        ):
            muse_spark.MuseSpark1xModel.publish_sp_reference(
                owner, batch, m, torch.bfloat16
            )
        return layernorm_sp._sp_state.muse_reference

    def test_publish_verdicts(self):
        owner = self.owner()
        self.assertTrue(self.publish(owner, sp.EAGER, 1001))
        self.assertFalse(self.publish(owner, sp.EAGER, 1001, extend=False))
        # Decode (also while its graphs capture) never asks the other ranks.
        with capture_predicate(), capturing(True):
            for mode in (sp.EAGER, sp.BREAKABLE):
                self.assertFalse(
                    self.publish(owner, mode, 64, extend=False, group=NoCollective(4))
                )
        self.assertFalse(self.publish(owner, sp.EAGER, 1001, cp=True))
        self.assertFalse(self.publish(owner, sp.UNSUPPORTED, 1000))
        self.assertFalse(self.publish(self.owner(supported=False), sp.EAGER, 1001))
        # Families with an A2A dispatcher leave the stock SP decision alone,
        # and without the flag nothing is evaluated or published.
        self.assertIsNone(self.publish(self.owner(no_a2a=False), sp.EAGER, 1001))
        with mock.patch.object(sp, "admits", side_effect=AssertionError("evaluated")):
            self.assertIsNone(self.publish(owner, sp.EAGER, 1001, enabled=False))

    def test_breakable_bucket_verdict_is_fixed_at_capture(self):
        owner = self.owner()
        self.assertTrue(self.publish(owner, sp.BREAKABLE, 1000))
        self.assertFalse(self.publish(owner, sp.BREAKABLE, 1001))
        # The record is per bucket and CP state: CP never reuses a TP bucket's.
        self.assertFalse(self.publish(owner, sp.BREAKABLE, 1000, cp=True))
        # The replay tail republishes the record its graph was captured with,
        # whatever this rank would decide now, and asks no other rank.
        owner._sp_reference_supported = False
        silent = NoCollective(4)
        self.assertTrue(self.publish(owner, sp.BREAKABLE, 1000, group=silent))
        with capture_predicate(), capturing(True):
            self.assertTrue(self.publish(owner, sp.BREAKABLE, 1000, group=silent))
            with self.assertRaisesRegex(RuntimeError, "without a warmup"):
                self.publish(owner, sp.BREAKABLE, 2000, group=silent)

    def test_eager_warmup_never_records_a_bucket(self):
        # An eager forward of a bucket's length (one that pads, too) records
        # nothing, so a capture without its breakable warmup fails loudly.
        owner = self.owner()
        self.assertTrue(self.publish(owner, sp.EAGER, 1001))
        self.assertEqual(owner._sp_bucket_plan._verdicts, {})
        with capture_predicate(), capturing(True):
            with self.assertRaisesRegex(RuntimeError, "without a warmup"):
                self.publish(owner, sp.BREAKABLE, 1000, group=NoCollective(4))

    def test_mixed_and_split_prefill_keep_the_tp_path(self):
        owner = self.owner()
        for forward_mode in (ForwardMode.MIXED, ForwardMode.SPLIT_PREFILL):
            for mode in (sp.EAGER, sp.BREAKABLE):
                self.assertFalse(
                    self.publish(owner, mode, 1000, forward_mode=forward_mode)
                )
        self.assertEqual(owner._sp_bucket_plan._verdicts, {})

    def test_publish_is_the_same_on_every_rank(self):
        """Ranks with different rank-local state publish one verdict per shape.

        Each rank has its own index, its own plan and its own history (graph
        buckets it recorded before, eager traffic of other shapes); none of
        it may move the verdict, and no rank asks the others.
        """
        local = threading.local()
        world = 4
        histories = (
            (),
            ((sp.BREAKABLE, 1001), (sp.EAGER, 1001), (sp.BREAKABLE, 64)),
            ((sp.EAGER, 7), (sp.EAGER, 1000)),
            ((sp.BREAKABLE, 1000), (sp.BREAKABLE, 1004)),
        )
        sweep = [
            (mode, m, extend)
            for mode in (sp.BREAKABLE, sp.EAGER, sp.UNSUPPORTED)
            for m in (1000, 1001, 1004, 64, 7, 1)
            for extend in (True, False)
        ]

        def publish(owner, mode, m, extend=True):
            local.mode = mode
            batch = types.SimpleNamespace(
                forward_mode=ForwardMode.EXTEND if extend else ForwardMode.DECODE
            )
            muse_spark.MuseSpark1xModel.publish_sp_reference(
                owner, batch, m, torch.bfloat16
            )
            return local.published

        def rank_fn(rank):
            local.group = NoCollective(world, rank)
            owner = self.owner()
            for mode, m in histories[rank]:
                publish(owner, mode, m)
            return [publish(owner, *shape) for shape in sweep]

        def run_ranks():
            out = [None] * world
            threads = [
                threading.Thread(target=lambda r=r: out.__setitem__(r, rank_fn(r)))
                for r in range(world)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            return out

        with (
            mock.patch.object(
                muse_spark,
                "get_parallel",
                lambda: types.SimpleNamespace(tp_group=local.group),
            ),
            mock.patch.object(muse_spark, "is_cp_active", return_value=False),
            mock.patch.object(sp, "graph_mode", lambda: local.mode),
            mock.patch.object(
                layernorm_sp,
                "set_muse_sp_reference",
                lambda v: setattr(local, "published", v),
            ),
            mock.patch.object(layernorm_sp, "layernorm_sp_enabled", return_value=True),
            mock.patch.object(sp, "DEFAULT_CALIBRATION", favorable_calibration()),
        ):
            out = run_ranks()
        self.assertTrue(all(o is not None for o in out))
        self.assertEqual(out, [out[0]] * world)
        verdicts = dict(zip(sweep, out[0]))
        # Graph buckets shard only when they divide the world; eager pads.
        self.assertTrue(verdicts[(sp.BREAKABLE, 1000, True)])
        self.assertFalse(verdicts[(sp.BREAKABLE, 1001, True)])
        self.assertTrue(verdicts[(sp.EAGER, 1001, True)])
        self.assertFalse(
            any(verdicts[(mode, 1000, False)] for mode in (sp.EAGER, sp.BREAKABLE))
        )
        self.assertFalse(
            any(v for (mode, _, _), v in verdicts.items() if mode == sp.UNSUPPORTED)
        )

    def test_tail_row_check_against_body_output(self):
        owner = self.owner()
        batch = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        parallel = types.SimpleNamespace(tp_group=types.SimpleNamespace(world_size=4))
        check = muse_spark.MuseSpark1xModel.check_sp_rows
        with (
            mock.patch.object(muse_spark, "get_parallel", return_value=parallel),
            mock.patch.object(layernorm_sp, "layernorm_sp_enabled", return_value=True),
        ):
            layernorm_sp.set_muse_sp_reference(True)
            check(owner, batch, torch.zeros(250, 2), 1000)
            with self.assertRaises(RuntimeError):
                check(owner, batch, torch.zeros(1000, 2), 1000)
            layernorm_sp.set_muse_sp_reference(False)
            check(owner, batch, torch.zeros(1000, 2), 1000)
            with self.assertRaises(RuntimeError):
                check(owner, batch, torch.zeros(250, 2), 1000)
            # Non-tensor outputs and non-reference families are not checked.
            check(owner, batch, (torch.zeros(1),), 1000)
            check(self.owner(no_a2a=False), batch, torch.zeros(7, 2), 1000)
        with (
            mock.patch.object(muse_spark, "get_parallel", return_value=parallel),
            mock.patch.object(layernorm_sp, "layernorm_sp_enabled", return_value=False),
        ):
            # Without the flag nothing is sharded: every row must come back.
            check(owner, batch, torch.zeros(1000, 2), 1000)
            with self.assertRaises(RuntimeError):
                check(owner, batch, torch.zeros(250, 2), 1000)


_CAPTURE = threading.local()


def capture_predicate():
    """Per-thread stand-in for the stream-capture query; patch it once."""
    return mock.patch.object(sp, "_capturing", lambda: getattr(_CAPTURE, "on", False))


class capturing:
    """Mark this thread as capturing (inside ``capture_predicate``)."""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.previous = getattr(_CAPTURE, "on", False)
        _CAPTURE.on = self.value

    def __exit__(self, *exc):
        _CAPTURE.on = self.previous


def same_storage(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


class CapturePlan(unittest.TestCase):
    """Scratch and warmup contract of breakable prefill graphs."""

    def setUp(self):
        patcher = capture_predicate()
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_capture_requires_a_warmup_of_the_bucket(self):
        plan = sp.BucketPlan()
        with capturing(True), self.assertRaisesRegex(RuntimeError, "without a warmup"):
            plan.resolve(64, True)
        self.assertTrue(plan.resolve(64, True))
        with capturing(True):
            self.assertTrue(plan.resolve(64, True))

    def test_scratch_grows_only_outside_capture_and_is_retained(self):
        plan = sp.BucketPlan()
        big = plan.scratch("gather", (8, 4), torch.bfloat16, "cpu")
        with capturing(True):
            small = plan.scratch("gather", (2, 4), torch.bfloat16, "cpu")
            self.assertTrue(same_storage(big, small))
            for shape, dtype in (((9, 4), torch.bfloat16), ((2, 4), torch.float32)):
                with self.assertRaisesRegex(RuntimeError, "not sized before capture"):
                    plan.scratch("gather", shape, dtype, "cpu")
        grown = plan.scratch("gather", (16, 4), torch.bfloat16, "cpu")
        self.assertFalse(same_storage(big, grown))
        # A graph captured with the old buffer keeps a live address.
        self.assertTrue(any(same_storage(big, kept) for kept in plan._retained))

    def test_captured_collectives_write_only_into_the_plan(self):
        world, m, width = 2, 6, 4
        x = torch.randn(m, width)
        scores = torch.rand(m, 2)
        ids = torch.randint(0, 16, (m, 2), dtype=torch.int32)
        plans = [sp.BucketPlan() for _ in range(world)]

        def rank_fn(rank, group):
            def run():
                full, s, i = sp.gather_expert_inputs(
                    shards(x, world)[rank],
                    shards(scores, world)[rank],
                    shards(ids, world)[rank],
                    group,
                    m,
                    plans[rank].scratch,
                )
                out = sp.scatter_expert_output(
                    full * (rank + 1), group, m, plans[rank].scratch, "output1"
                )
                return full, s, i, out

            warm = run()  # the runner's warmup sizes every buffer
            with capturing(True):
                captured = run()
            for before, after in zip(warm, captured):
                self.assertTrue(same_storage(before, after))
            buffers = plans[rank]._scratch
            for name, tensor in zip(
                ("expert_input", "scores", "ids", "output1"), captured
            ):
                self.assertTrue(same_storage(tensor, buffers[name]), name)
            return captured

        results = ThreadGroup(world).run(rank_fn)
        for full, s, i, _ in results:
            self.assertTrue(torch.equal(full, x))
            self.assertTrue(torch.equal(s, scores) and torch.equal(i, ids))
        expected = x * sum(range(1, world + 1))
        self.assertTrue(torch.equal(torch.cat([r[3] for r in results]), expected))

    def test_scratch_estimate_counts_the_plan_buffers(self):
        """shape_cost's scratch equals the bytes the captured MoE layers create."""
        ranks = threading.local()

        def experts(t, s, i, postnorm, **kw):
            return t * 2

        experts.post_expert_norm = None
        for world, m, hidden, topk, moe_layers in (
            (2, 6, 8, 2, 2),
            (4, 16, 12, 3, 2),
            (4, 32, 16, 8, 1),
            (8, 64, 24, 8, 3),
        ):
            x = torch.randn(m, hidden).to(torch.bfloat16)
            scores = torch.rand(m, topk)
            ids = torch.randint(0, 16, (m, topk), dtype=torch.int32)

            def rank_fn(rank, group):
                ranks.group = group
                plan = sp.BucketPlan()
                for layer_idx in range(moe_layers):
                    owner = types.SimpleNamespace(
                        pre_expert_norm=None,
                        experts=experts,
                        nvfp4_checkpoint=False,
                        layer_idx=layer_idx,
                        sp_plan=plan,
                    )
                    muse_spark.MuseSpark1xMoE._forward_sp_reference(
                        owner,
                        shards(x, world)[rank],
                        shards(scores, world)[rank],
                        shards(ids, world)[rank],
                        "batch",
                    )
                return sum(t.numel() * t.element_size() for t in plan._scratch.values())

            parallel = lambda: types.SimpleNamespace(tp_group=ranks.group)
            with (
                mock.patch.object(muse_spark, "get_parallel", parallel),
                mock.patch.object(layernorm_sp, "sp_num_tokens", return_value=m),
                mock.patch.object(sp, "graph_mode", return_value=sp.BREAKABLE),
            ):
                created = ThreadGroup(world).run(rank_fn)
            # The model width differs from the gathered expert width (a
            # pooler): only the expert width sizes the plan's buffers.
            estimate = sp.shape_cost(
                m,
                3 * hidden,
                hidden,
                16,
                topk,
                world,
                Calibration(),
                layers=moe_layers,
                moe_layers=moe_layers,
            )["scratch_bytes"]
            self.assertEqual(created, [estimate] * world, (world, m, hidden, topk))

    def test_breakable_moe_forward_uses_alternating_outputs(self):
        world, m, hidden = 2, 4, 4
        x = torch.randn(m, hidden)
        scores = torch.rand(m, 2)
        ids = torch.randint(0, 16, (m, 2), dtype=torch.int32)
        ranks = threading.local()

        def experts(t, s, i, postnorm, **kw):
            return t * 2

        experts.post_expert_norm = None

        def rank_fn(rank, group):
            ranks.group = group
            plan = sp.BucketPlan()
            outs = []
            for layer_idx in (4, 5, 6):
                owner = types.SimpleNamespace(
                    pre_expert_norm=None,
                    experts=experts,
                    nvfp4_checkpoint=False,
                    layer_idx=layer_idx,
                    sp_plan=plan,
                )
                outs.append(
                    muse_spark.MuseSpark1xMoE._forward_sp_reference(
                        owner,
                        shards(x, world)[rank],
                        shards(scores, world)[rank],
                        shards(ids, world)[rank],
                        "batch",
                    )
                )
            self.assertTrue(same_storage(outs[0], plan._scratch["output0"]))
            self.assertTrue(same_storage(outs[1], plan._scratch["output1"]))
            self.assertTrue(same_storage(outs[0], outs[2]))
            return outs[-1]

        parallel = lambda: types.SimpleNamespace(tp_group=ranks.group)
        with (
            mock.patch.object(muse_spark, "get_parallel", parallel),
            mock.patch.object(layernorm_sp, "sp_num_tokens", return_value=m),
            mock.patch.object(sp, "graph_mode", return_value=sp.BREAKABLE),
        ):
            out = ThreadGroup(world).run(rank_fn)
        self.assertTrue(torch.equal(torch.cat(out), x * 2 * world))


if __name__ == "__main__":
    unittest.main()
