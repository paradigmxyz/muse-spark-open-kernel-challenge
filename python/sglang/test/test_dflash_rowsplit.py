"""CPU contracts for cost admission, fallback and construction consensus."""

import types
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

import sglang.srt.layers.dflash_rowsplit as rowsplit
from sglang.srt.layers.dflash_rowsplit import (
    DEFAULT_CALIBRATION,
    Calibration,
    RowPlan,
    _calibration_for_device,
    admit,
    build_plan,
    consensus_rates,
    measure_transport,
    project_rows,
    projection_admits_rows,
    shape_cost,
    validate_capacity,
)

# A generic dense projection (K inputs, H outputs): not a model shape.
K, H = 24000, 6000


def cost_allowed(m, k, h, world, element_bytes, calibration=DEFAULT_CALIBRATION):
    plan = RowPlan(world, 1 << 60, True, calibration)
    dtype = torch.bfloat16 if element_bytes == 2 else torch.float32
    return admit(plan, m, k, h, dtype)


class RowSplitTest(unittest.TestCase):
    def test_default_activates_by_cost(self):
        self.assertTrue(DEFAULT_CALIBRATION.valid())
        for m, expected in ((17, False), (2001, True), (5000, True), (12000, True)):
            self.assertEqual(cost_allowed(m, K, H, 6, 2), expected)
        # Near-by and nondivisible rows, other K/H and TP widths are ordinary
        # computations: no workload bucket, fixed TP or divisibility gate.
        for world in (2, 3, 5, 7):
            self.assertTrue(cost_allowed(7001, 30001, 6001, world, 2))
        self.assertFalse(cost_allowed(5000, 12, 12, 6, 2))

    def test_cost_components_and_boundary(self):
        c = Calibration(1e6, 1e6, 1e-6, 1e6, 2e-6, 1)
        e = shape_cost(13, 32, 4, 4, 2, c)
        self.assertEqual(e["rows"], 4)
        self.assertAlmostEqual(e["saved_s"], 2304 / 1e6)
        self.assertAlmostEqual(e["overhead_s"], 3e-6 + (96 + 128 + 256) / 1e6 + 2e-6)
        self.assertTrue(cost_allowed(13, 32, 4, 4, 2, c))
        self.assertFalse(cost_allowed(13, 32, 4, 4, 2, replace(c, compute_flops_s=1e9)))
        self.assertFalse(cost_allowed(13, 32, 4, 4, 2, replace(c, gather_bytes_s=100)))
        equal = replace(c, launch_s=c.launch_s + e["saved_s"] - e["overhead_s"])
        self.assertFalse(cost_allowed(13, 32, 4, 4, 2, equal))

    def test_invalid_inputs(self):
        for args in (
            (0, 32, 4, 4, 2),
            (16, 0, 4, 4, 2),
            (16, 32, 0, 4, 2),
            (16, 32, 4, 1, 2),
            (16, 32, 4, 4, 4),
        ):
            self.assertFalse(cost_allowed(*args))
        self.assertTrue(cost_allowed(12000, K, H, 6, 2))
        for policy in (
            None,
            replace(DEFAULT_CALIBRATION, compute_flops_s=0),
            replace(DEFAULT_CALIBRATION, margin=float("nan")),
            replace(DEFAULT_CALIBRATION, margin=0.5),
        ):
            self.assertFalse(cost_allowed(12000, K, H, 6, 2, policy))

    def test_uniform_capacity_or_silent_fallback(self):
        r = (9, 0, 132, 140 << 30, True, DEFAULT_CALIBRATION)
        plan = validate_capacity([r] * 6)
        self.assertTrue(admit(plan, 5000, K, H, torch.bfloat16))
        self.assertFalse(
            admit(replace(plan, memory_bytes=1), 5000, K, H, torch.bfloat16)
        )
        self.assertFalse(admit(plan, 5000, K, H, torch.float32))
        self.assertFalse(
            admit(replace(plan, available=False), 5000, K, H, torch.bfloat16)
        )
        for other in (
            None,
            (8, 0, 132, 140 << 30, True, DEFAULT_CALIBRATION),
            r[:4] + (False, DEFAULT_CALIBRATION),
            r[:5] + (None,),
            r[:5] + (replace(DEFAULT_CALIBRATION, launch_s=1),),
        ):
            self.assertFalse(validate_capacity([r, other]).available)

    def group(self):
        return types.SimpleNamespace(
            world_size=4,
            cpu_group=object(),
            device_group=object(),
            all_gather=lambda: None,
        )

    def test_construction_once_and_pure_admission(self):
        group = self.group()
        props = types.SimpleNamespace(
            major=9, minor=0, multi_processor_count=132, total_memory=140 << 30
        )

        def gather(records, value, group):
            records[:] = [value] * len(records)

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(
                torch.distributed,
                "get_backend",
                side_effect=lambda g: "gloo" if g is group.cpu_group else "nccl",
            ),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            patch.object(
                torch.distributed, "all_gather_object", side_effect=gather
            ) as comm,
        ):
            fast = (250e9, 41e-6, 1e12, 50e-6)
            with (
                patch.object(rowsplit, "prepare_transport", return_value=object()),
                patch.object(rowsplit, "measure_transport", return_value=fast),
            ):
                plan = build_plan(group)
            self.assertTrue(plan.available)
            self.assertEqual(plan.calibration.gather_bytes_s, fast[0])
            self.assertIs(rowsplit.MEASURED_CALIBRATION, plan.calibration)
            self.assertEqual(comm.call_count, 3)
            comm.reset_mock()
            for _ in range(10):
                self.assertTrue(admit(plan, 12000, K, H, torch.bfloat16))
            comm.assert_not_called()
            # A rank with no CUDA still participates, and everyone falls back.
            with patch.object(torch.cuda, "is_available", return_value=False):
                self.assertFalse(build_plan(group).available)
                self.assertIsNone(rowsplit.MEASURED_CALIBRATION)
                self.assertEqual(comm.call_count, 1)
            with patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=RuntimeError("unsupported"),
            ):
                self.assertFalse(build_plan(group).available)
            with patch.object(
                torch.distributed,
                "all_gather_object",
                side_effect=RuntimeError("unavailable"),
            ):
                self.assertFalse(build_plan(group).available)
            with patch.object(
                torch.distributed,
                "all_gather_object",
                side_effect=lambda r, v, group: r.clear(),
            ):
                self.assertFalse(build_plan(group).available)

    def test_unsupported_backends_never_fatal(self):
        self.assertEqual(build_plan(None), RowPlan(1, 0, False))
        group = self.group()
        with patch.object(torch.distributed, "all_gather_object") as comm:
            with patch.object(torch.distributed, "is_initialized", return_value=False):
                self.assertFalse(build_plan(group).available)
            with patch.object(torch.distributed, "is_initialized", return_value=True):
                for backend in ("nccl", "hccl", "xccl", "mpi", "mooncake-cpu"):
                    with patch.object(
                        torch.distributed, "get_backend", return_value=backend
                    ):
                        self.assertFalse(build_plan(group).available)
                group.cpu_group = None
                self.assertFalse(build_plan(group).available)
            comm.assert_not_called()

    def test_device_backends_use_common_unavailable_record(self):
        group = self.group()

        def gather(records, value, group):
            records[:] = [value] * len(records)

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(
                torch.distributed, "all_gather_object", side_effect=gather
            ) as comm,
        ):
            for backend in ("gloo", "hccl", "xccl", "hpu"):
                with patch.object(
                    torch.distributed,
                    "get_backend",
                    side_effect=lambda g: "gloo" if g is group.cpu_group else backend,
                ):
                    self.assertFalse(build_plan(group).available)
            self.assertEqual(comm.call_count, 4)

    def test_padding_order_and_fallback(self):
        for m in (0, 1, 3, 8, 13):
            for world in (2, 3, 4):
                x = torch.arange(m * 4).reshape(m, 4).float() + 1
                width = (m + world - 1) // world
                for rank in range(world):
                    start = min(rank * width, m)
                    valid = min(width, m - start)
                    expected = torch.zeros(width, 4)
                    expected[:valid] = x[start : start + valid]

                    def project(local):
                        if m:
                            self.assertTrue(torch.equal(local, expected))
                        return local * 2

                    def gather(local, dim):
                        self.assertEqual(dim, 0)
                        self.assertTrue(torch.equal(local, expected * 2))
                        return torch.cat((x * 2, torch.zeros(world * width - m, 4)))

                    got = project_rows(
                        x,
                        project,
                        world=world,
                        rank=rank,
                        all_gather=gather,
                    )
                    self.assertTrue(torch.equal(x * 2, got))
        x = torch.ones(3, 4)

        def forbidden(*args, **kwargs):
            self.fail("fallback must not gather")

        self.assertTrue(
            torch.equal(
                x,
                project_rows(
                    x,
                    lambda z: z,
                    world=1,
                    rank=0,
                    all_gather=forbidden,
                ),
            )
        )

    def test_other_architecture_keeps_stock(self):
        class Plain:
            def project_target_hidden(self, hidden):
                return ("plain", int(hidden.shape[0]))

        class Other(Plain):
            """Stand-in DFlash architecture with its own projection."""

            def project_target_hidden(self, hidden):
                return ("other", int(hidden.shape[0]))

        class Declared(Other):
            fc_admits_row_split = True

        class Refused(Plain):
            fc_admits_row_split = False

        class Alias(Plain):
            pass

        base = Plain.project_target_hidden
        hidden = torch.zeros(4, 2)
        self.assertTrue(projection_admits_rows(Plain(), base))
        self.assertTrue(projection_admits_rows(Alias(), base))
        self.assertFalse(projection_admits_rows(Other(), base))
        self.assertTrue(projection_admits_rows(Declared(), base))
        self.assertFalse(projection_admits_rows(Refused(), base))

        def extend(model, tensor):
            if not projection_admits_rows(model, base):
                return model.project_target_hidden(tensor)
            raise AssertionError("row split on a projection that did not admit it")

        self.assertEqual(extend(Other(), hidden), ("other", 4))
        self.assertEqual(extend(Refused(), hidden), ("plain", 4))
        self.assertTrue(projection_admits_rows(Declared(), base))

    def test_transport_consensus_is_conservative(self):
        fast = (200e9, 20e-6, 2e12, 10e-6)
        slow = (1e6, 1e-3, 1e6, 1e-3)
        agreed = consensus_rates([fast, slow, fast])
        self.assertEqual(agreed, slow)
        self.assertIsNone(consensus_rates([fast, None]))
        self.assertIsNone(consensus_rates([fast, (1.0, 1.0, 1.0, 0.0)]))
        calibrated = _calibration_for_device(9, 132, agreed)
        self.assertIsNotNone(calibrated)
        self.assertFalse(cost_allowed(5000, K, H, 6, 2, calibrated))
        self.assertTrue(cost_allowed(5000, K, H, 6, 2))
        self.assertIsNone(_calibration_for_device(8, 132, agreed))
        self.assertIsNone(_calibration_for_device(9, 132, None))

    def test_unreliable_transport_disables_plan(self):
        group = self.group()
        props = types.SimpleNamespace(
            major=9, minor=0, multi_processor_count=132, total_memory=140 << 30
        )

        def gather(records, value, group):
            records[:] = [value] * len(records)

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(
                torch.distributed,
                "get_backend",
                side_effect=lambda g: "gloo" if g is group.cpu_group else "nccl",
            ),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            patch.object(torch.distributed, "all_gather_object", side_effect=gather),
            patch.object(rowsplit, "prepare_transport", return_value=object()),
            patch.object(rowsplit, "measure_transport", return_value=None),
        ):
            self.assertFalse(build_plan(group).available)

    def test_measure_without_device_is_unreliable(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertIsNone(measure_transport(lambda *args, **kwargs: None))

    def test_replaced_projection_does_not_inherit_permission(self):
        class Plain:
            def project_target_hidden(self, hidden):
                return ("plain", int(hidden.shape[0]))

        class Custom(Plain):
            fc_admits_row_split = True

            def project_target_hidden(self, hidden):
                return ("custom", int(hidden.shape[0]))

        class KeptCustom(Custom):
            pass

        class Replaced(Custom):
            def project_target_hidden(self, hidden):
                return ("replaced", int(hidden.shape[0]))

        class Redeclared(Custom):
            fc_admits_row_split = True

            def project_target_hidden(self, hidden):
                return ("redeclared", int(hidden.shape[0]))

        base = Plain.project_target_hidden
        hidden = torch.zeros(4, 2)
        self.assertTrue(projection_admits_rows(Custom(), base))
        self.assertTrue(projection_admits_rows(KeptCustom(), base))
        self.assertFalse(projection_admits_rows(Replaced(), base))
        self.assertTrue(projection_admits_rows(Redeclared(), base))

        def extend(model, tensor):
            if not projection_admits_rows(model, base):
                return model.project_target_hidden(tensor)
            return "split"

        self.assertEqual(extend(Replaced(), hidden), ("replaced", 4))
        self.assertEqual(extend(KeptCustom(), hidden), "split")
        self.assertEqual(extend(Redeclared(), hidden), "split")

    def test_rank_failure_falls_back_together(self):
        """Every rank enters the same gathers when one probe fails."""
        import threading

        world_n = 3
        props = types.SimpleNamespace(
            major=9, minor=0, multi_processor_count=132, total_memory=140 << 30
        )
        group = self.group()
        group.world_size = world_n
        cpu = group.cpu_group
        rank_local = threading.local()

        class Gather:
            def __init__(self):
                self.cv = threading.Condition()
                self.pending = []
                self.generation = 0
                self.published = {}
                self.entries = []

            def reset(self):
                self.pending = []
                self.generation = 0
                self.published = {}
                self.entries = []

            def __call__(self, records, value, group):
                with self.cv:
                    gen = self.generation
                    self.pending.append(value)
                    self.entries.append(gen)
                    if len(self.pending) == world_n:
                        self.published[gen] = list(self.pending)
                        self.pending = []
                        self.generation += 1
                        self.cv.notify_all()
                    elif not self.cv.wait_for(lambda: self.generation > gen, timeout=5):
                        raise TimeoutError("a rank skipped the collective")
                    snapshot = self.published[gen]
                records[:] = list(snapshot)

        gather = Gather()

        def backend(candidate):
            if rank_local.mode == "gate" and rank_local.rank == 1 and candidate is cpu:
                raise RuntimeError("backend probe failed")
            return "gloo" if candidate is cpu else "nccl"

        def measure(_op, _prepared):
            if rank_local.mode == "probe" and rank_local.rank == 1:
                raise RuntimeError("local probe failed")
            return (250e9, 41e-6, 1e12, 50e-6)

        def drive(mode):
            plans = [None] * world_n
            errors = []

            def run(rank):
                rank_local.rank = rank
                rank_local.mode = mode
                try:
                    plans[rank] = build_plan(group)
                except Exception as exc:
                    errors.append((rank, repr(exc)))

            workers = []
            for rank in range(world_n):
                thread = threading.Thread(target=run, args=(rank,))
                thread.daemon = True
                workers.append(thread)
                thread.start()
            for thread in workers:
                thread.join(timeout=10)
            self.assertFalse(any(thread.is_alive() for thread in workers))
            self.assertEqual(errors, [])
            self.assertTrue(
                all(plan is not None and not plan.available for plan in plans)
            )
            self.assertIsNone(rowsplit.MEASURED_CALIBRATION)
            return gather.generation, list(gather.entries)

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_backend", side_effect=backend),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            patch.object(torch.distributed, "all_gather_object", side_effect=gather),
            patch.object(rowsplit, "prepare_transport", return_value=object()),
            patch.object(rowsplit, "measure_transport", side_effect=measure),
        ):
            rounds, entries = drive("probe")
            self.assertEqual(rounds, 3)
            self.assertEqual(entries.count(0), world_n)
            self.assertEqual(entries.count(1), world_n)
            self.assertEqual(entries.count(2), world_n)
            gather.reset()
            rounds, entries = drive("gate")
            self.assertEqual(rounds, 1)
            self.assertEqual(entries.count(0), world_n)
            self.assertNotIn(1, entries)

    def test_pooler_cost_uses_measured_rates(self):
        from sglang.srt.layers.muse_spark.muse_spark_row_split import (
            row_split_cost_admits,
        )

        rows = torch.zeros(5000, K, dtype=torch.bfloat16)
        weight = torch.zeros(H, K, dtype=torch.bfloat16)
        with patch.object(rowsplit, "MEASURED_CALIBRATION", None):
            self.assertTrue(cost_allowed(5000, K, H, 6, 2))
            self.assertFalse(row_split_cost_admits(rows, weight, 6))
        bad = replace(DEFAULT_CALIBRATION, margin=0.5)
        with patch.object(rowsplit, "MEASURED_CALIBRATION", bad):
            self.assertFalse(row_split_cost_admits(rows, weight, 6))
        slow = replace(DEFAULT_CALIBRATION, gather_bytes_s=1.0, copy_bytes_s=1.0)
        with patch.object(rowsplit, "MEASURED_CALIBRATION", slow):
            self.assertFalse(cost_allowed(5000, K, H, 6, 2, slow))
            self.assertFalse(row_split_cost_admits(rows, weight, 6))
        custom = replace(DEFAULT_CALIBRATION, margin=1.5)
        expected = cost_allowed(5000, K, H, 6, 2, custom)
        seen = []
        real = rowsplit.shape_cost

        def spy(*args, **kwargs):
            seen.append(args[-1])
            return real(*args, **kwargs)

        with (
            patch.object(rowsplit, "MEASURED_CALIBRATION", custom),
            patch.object(rowsplit, "shape_cost", side_effect=spy),
        ):
            self.assertEqual(row_split_cost_admits(rows, weight, 6), expected)
        self.assertEqual(seen, [custom])

    def test_probe_preparation_failure_prevents_cuda_collectives(self):
        """Run real preparation on every logical rank; fail one allocation."""
        import threading

        world = 3
        local = threading.local()
        cv = threading.Condition()
        pending, published, rounds, entered = {}, {}, [], []
        props = types.SimpleNamespace(
            major=9, minor=0, multi_processor_count=132, total_memory=140 << 30
        )
        real_empty, real_like = torch.empty, torch.empty_like

        def empty(*args, **kwargs):
            local.allocations += 1
            if local.rank == 1 and local.allocations == local.fail_at:
                raise RuntimeError("injected probe allocation failure")
            kwargs["device"] = "cpu"
            return real_empty(*args, **kwargs)

        def empty_like(*args, **kwargs):
            local.allocations += 1
            if local.rank == 1 and local.allocations == local.fail_at:
                raise RuntimeError("injected mirror allocation failure")
            return real_like(*args, **kwargs)

        def gather(records, value, group):
            with cv:
                generation = local.round
                local.round += 1
                pending.setdefault(generation, []).append(value)
                rounds.append((local.rank, generation, value))
                if len(pending[generation]) == world:
                    published[generation] = list(pending[generation])
                    cv.notify_all()
                elif not cv.wait_for(lambda: generation in published, timeout=5):
                    raise TimeoutError("missing readiness participant")
                records[:] = published[generation]

        def collective(output, tensor):
            entered.append(local.rank)
            raise AssertionError(
                "CUDA collective entered after peer preparation failed"
            )

        group = self.group()
        group.world_size = world
        group.all_gather_into_tensor = collective
        plans, errors = [], []

        def run(rank, fail_at):
            local.rank, local.round, local.allocations, local.fail_at = (
                rank,
                0,
                0,
                fail_at,
            )
            try:
                plans.append(build_plan(group))
            except Exception as exc:
                errors.append(repr(exc))

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(
                torch.distributed,
                "get_backend",
                side_effect=lambda g: "gloo" if g is group.cpu_group else "nccl",
            ),
            patch.object(torch.distributed, "all_gather_object", side_effect=gather),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch, "empty", side_effect=empty),
            patch.object(torch, "empty_like", side_effect=empty_like),
        ):
            for fail_at in range(1, 7):
                pending.clear()
                published.clear()
                rounds.clear()
                plans.clear()
                workers = [
                    threading.Thread(target=run, args=(rank, fail_at), daemon=True)
                    for rank in range(world)
                ]
                for thread in workers:
                    thread.start()
                for thread in workers:
                    thread.join(timeout=10)
                self.assertFalse(any(thread.is_alive() for thread in workers))
                self.assertEqual(errors, [])
                self.assertEqual(len(plans), world)
                self.assertTrue(all(not plan.available for plan in plans))
                self.assertIsNone(rowsplit.MEASURED_CALIBRATION)
                self.assertEqual(entered, [])
                self.assertEqual(len(rounds), world * 2)
                self.assertEqual(
                    sorted(value for _, gen, value in rounds if gen == 1),
                    [False, True, True],
                )


if __name__ == "__main__":
    unittest.main()
