"""CPU behavior of the cost-gated fused all-gather matmul of Muse Spark SP.

Covers the cost rule, the per-bucket plan (graph modes, capacity, recorded
verdicts), the single symmetric-workspace reservation, the construction-time
agreement, the model activation (also through the real model constructor)
and the participant hooks. The fused op runs
torch's own decomposition (one ``mm`` per gathered shard); only the gather,
the process-group lookup and the workspace are test doubles, so no CUDA
device or distributed backend is needed.
"""

import contextlib
import math
import types
import unittest
from unittest import mock

import torch
import torch.distributed._symmetric_memory as symm
import torch.distributed.distributed_c10d as c10d
import torch.nn.functional as F
from torch import nn

from sglang.srt import runtime_context
from sglang.srt.layers import layernorm_sp as ln
from sglang.srt.layers.muse_spark import muse_spark_sp_fused_gather as fused
from sglang.srt.layers.muse_spark import muse_spark_sp_reference as sp
from sglang.srt.layers.quantization import unquant
from sglang.srt.layers.quantization.unquant import (
    Bf16GemmBackend,
    UnquantizedLinearMethod,
)
from sglang.srt.models import muse_spark

# A synthetic attention input projection of one rank, (out_features, in_features).
QKV = (3072, 8192)
FREE = fused.Cost(overlap_flops_s=1.0, transport_bytes_s=1.0, peer_launch_s=1e-30)


class PlainLinear:
    """The unfused projection: plain ``F.linear``, as the default bf16 route."""

    def apply(self, linear, x, bias):
        return F.linear(x, linear.weight, bias)


class Workspace:
    """get_symm_mem_workspace contract: it cannot grow while capturing."""

    def __init__(self, capturing):
        self.capturing = capturing
        self.size = {}
        self.reservations = []

    def __call__(self, group_name, min_size):
        if self.size.get(group_name, 0) < min_size:
            if self.capturing():
                raise RuntimeError("cannot expand the workspace during graph capture")
            self.size[group_name] = min_size
            self.reservations.append((group_name, min_size))
        return ("handle", group_name)


class Rank:
    """One TP rank whose gather is served from the full input."""

    def __init__(self, world, rank, full):
        self.world_size, self.rank_in_group, self.full = world, rank, full
        self.device_group = types.SimpleNamespace(group_name="tp", size=lambda: world)
        self.calls = []

    def all_gather_into_tensor(self, output, local):
        self.calls.append("AG")
        assert torch.equal(local, self.full.chunk(self.world_size)[self.rank_in_group])
        output.copy_(self.full)

    def reduce_scatter_tensor(self, output, full):
        self.calls.append("RS")
        output.copy_(
            (full * self.world_size).chunk(self.world_size)[self.rank_in_group]
        )


@contextlib.contextmanager
def fused_op(rank, workspace, calls):
    """symm_mem.fused_all_gather_matmul through torch's decomposition."""

    def pipelined(shard, consumer, ag_out, group_name, ag_out_needed=True):
        workspace(group_name, shard.numel() * shard.element_size())
        world = rank.world_size
        for i, chunk in enumerate(ag_out.chunk(world)):
            chunk.copy_(rank.full.chunk(world)[i])
        for step in range(world):
            src = (rank.rank_in_group + step) % world
            consumer(ag_out.chunk(world)[src], src)

    def op(A_shard, Bs, gather_dim, group_name, *, return_A=True):
        calls.append(("ag_mm", gather_dim, group_name, return_A))
        return symm._fused_all_gather_matmul_impl(
            torch.ops.aten.mm.out,
            A_shard,
            Bs,
            None,
            [{} for _ in Bs],
            [B.dtype for B in Bs],
            gather_dim,
            group_name,
            return_A,
        )

    def unfused_only(*args, **kwargs):
        raise AssertionError("the output projection must not fuse its reduce-scatter")

    with (
        mock.patch.object(symm, "_pipelined_all_gather_and_consume", pipelined),
        mock.patch.object(
            c10d, "_resolve_process_group", lambda name: rank.device_group
        ),
        mock.patch.object(torch.ops.symm_mem, "fused_all_gather_matmul", op),
        mock.patch.object(
            torch.ops.symm_mem, "fused_matmul_reduce_scatter", unfused_only
        ),
    ):
        yield


class Base(unittest.TestCase):
    def setUp(self):
        self.capture = False
        self.mode = sp.BREAKABLE
        self.workspace = Workspace(lambda: self.capture)
        for target, name, value in (
            (sp, "_capturing", lambda: self.capture),
            (sp, "graph_mode", lambda: self.mode),
            (symm, "get_symm_mem_workspace", self.workspace),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(ln.set_sp_num_tokens, 0)

    def plan(
        self,
        supported=True,
        capacity=16384,
        world=8,
        shapes=(QKV,),
        cost=fused.DEFAULT_COST,
    ):
        return fused.FusedGatherPlan("tp", world, capacity, shapes, supported, cost)


class CostRule(Base):
    def test_crossing_is_derived_from_the_shape(self):
        self.assertEqual(
            [fused.profitable(m, 8, QKV) for m in (2048, 4096, 8192, 16384)],
            [False, False, True, True],
        )
        crossing = next(m for m in range(8, 1 << 16, 8) if fused.profitable(m, 8, QKV))
        # The first multiple of the world where the shorter of the GEMM and the
        # remote bf16 rows hides the pipelined launches, from the cost priors.
        cost, (out_features, in_features) = fused.DEFAULT_COST, QKV
        launches = cost.margin * 7 * cost.peer_launch_s
        per_row = min(
            2 * out_features * in_features / cost.overlap_flops_s,
            in_features * 2 * 7 / 8 / cost.transport_bytes_s,
        )
        self.assertEqual(
            crossing, next(m for m in range(8, 1 << 16, 8) if m * per_row > launches)
        )
        self.assertFalse(fused.profitable(crossing - 8, 8, QKV))
        self.assertTrue(
            all(fused.profitable(m, 8, QKV) for m in range(crossing, 1 << 15, 8))
        )

    def test_crossing_follows_geometry_and_world(self):
        def crossing(world, shape):
            return next(
                m
                for m in range(world, 1 << 20, world)
                if fused.profitable(m, world, shape)
            )

        values = {
            crossing(w, s)
            for w, s in (
                (8, QKV),
                (4, (4608, 8192)),
                (2, (9216, 8192)),
                (8, (2304, 4096)),
                (3, (1700, 6000)),
            )
        }
        self.assertEqual(len(values), 5)
        self.assertFalse(
            any(fused.profitable(m, 8, (17, 60)) for m in range(8, 1 << 16, 8))
        )

    def test_fails_closed(self):
        for cost in (
            fused.Cost(overlap_flops_s=math.nan),
            fused.Cost(transport_bytes_s=math.inf),
            fused.Cost(peer_launch_s=0),
            fused.Cost(margin=0.9),
            None,
        ):
            self.assertFalse(fused.profitable(16384, 8, QKV, cost))
        for rows, world, shape in (
            (0, 8, QKV),
            (16383, 8, QKV),
            (16384, 1, QKV),
            (16384, 8, (0, 8192)),
            (16384, 8, (2304, 0)),
        ):
            self.assertFalse(fused.profitable(rows, world, shape), (rows, world, shape))


class BucketPlan(Base):
    def test_modes_capacity_and_support(self):
        plan = self.plan(capacity=9000)
        self.assertFalse(plan.allows(16384))
        self.assertTrue(plan.allows(8192))
        self.assertFalse(plan.allows(4096))
        for mode in (sp.EAGER, sp.UNSUPPORTED):
            self.mode = mode
            self.assertFalse(plan.allows(8192))
        self.mode = sp.BREAKABLE
        self.assertFalse(self.plan(supported=False).allows(8192))
        self.assertFalse(self.plan(capacity=0).allows(8192))

    def test_capture_reads_the_warmup_verdict(self):
        plans = [self.plan() for _ in range(3)]
        self.assertEqual([p.allows(8192) for p in plans], [True] * 3)
        self.assertEqual([p.allows(4096) for p in plans], [False] * 3)
        self.capture = True
        plans[1].supported = False
        plans[2].cost = None
        self.assertEqual([p.allows(8192) for p in plans], [True] * 3)
        plans[0].cost = FREE
        self.assertEqual([p.allows(4096) for p in plans], [False] * 3)
        with self.assertRaisesRegex(RuntimeError, "without a warmup"):
            self.plan().allows(8192)

    def test_workspace_is_reserved_once_outside_capture(self):
        plan = self.plan(capacity=16384)
        self.assertEqual(plan.workspace_bytes, 2048 * 8192 * 2)
        self.assertEqual(self.plan(capacity=16380).workspace_bytes, 2048 * 8192 * 2)
        self.capture = True
        with self.assertRaisesRegex(RuntimeError, "eager warmup"):
            plan.prepare()
        self.capture = False
        plan.prepare()
        for capture in (True, False, True):
            self.capture = capture
            plan.prepare()
        self.assertEqual(self.workspace.reservations, [("tp", 2048 * 8192 * 2)])
        self.capture = True
        for rows in (5120, 8192, 16384):
            self.workspace("tp", rows // 8 * 8192 * 2)
        self.assertEqual(len(self.workspace.reservations), 1)

    def test_reservation_failure_propagates(self):
        with mock.patch.object(
            symm,
            "get_symm_mem_workspace",
            side_effect=RuntimeError("no symmetric memory"),
        ):
            with self.assertRaisesRegex(RuntimeError, "no symmetric memory"):
                self.plan().prepare()


class Construction(Base):
    def model(self, layers=2):
        def linear(shape):
            return types.SimpleNamespace(
                weight=types.SimpleNamespace(
                    shape=shape, dtype=torch.bfloat16, device=torch.device("cuda")
                ),
                bias=None,
                quant_method=UnquantizedLinearMethod(),
            )

        return types.SimpleNamespace(
            layers=[
                types.SimpleNamespace(
                    self_attn=types.SimpleNamespace(
                        qkv_proj=linear(QKV), o_proj=linear((8192, 1024))
                    )
                )
                for _ in range(layers)
            ],
            _sp_reference_supported=True,
            _sp_no_a2a=True,
        )

    @contextlib.contextmanager
    def environment(
        self,
        vote=lambda local: [local] * 8,
        capability=(9, 0),
        kernel=True,
        backend=Bf16GemmBackend.AUTO,
        sp_enabled=True,
    ):
        group = types.SimpleNamespace(
            world_size=8,
            all_gather_object=vote,
            device_group=types.SimpleNamespace(group_name="tp"),
        )
        parallel = types.SimpleNamespace(tp_group=group)
        with (
            mock.patch.object(runtime_context, "get_parallel", return_value=parallel),
            mock.patch.object(
                runtime_context, "max_prefill_buffer_tokens", return_value=16384
            ),
            mock.patch.object(unquant, "get_bf16_gemm_backend", return_value=backend),
            mock.patch.object(ln, "layernorm_sp_enabled", return_value=sp_enabled),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ),
            mock.patch.object(
                torch._C, "_dispatch_has_kernel_for_dispatch_key", return_value=kernel
            ),
        ):
            yield

    def attach(self, model, **environment):
        with self.environment(**environment):
            fused.attach_fused_gather(model)
        return model._sp_fused_gather_plan

    def test_model_activation_tags_the_input_projections(self):
        model = self.model()
        with self.environment():
            muse_spark.MuseSpark1xModel.attach_sp_fused_gather(model)
        plan = model._sp_fused_gather_plan
        self.assertTrue(plan.supported)
        self.assertEqual(
            (plan.capacity, plan.shapes, plan.world, plan.group_name),
            (16384, (QKV,), 8, "tp"),
        )
        for layer in model.layers:
            self.assertIs(layer.self_attn.qkv_proj._sp_fused_gather_plan, plan)
            self.assertFalse(hasattr(layer.self_attn.o_proj, "_sp_fused_gather_plan"))
        self.assertIsNone(plan.workspace)
        ln.set_sp_num_tokens(8192)
        self.assertTrue(
            ln.sp_fused_matmul_eligible(
                types.SimpleNamespace(_sp_reference=True, _sp_fused_gather_plan=plan)
            )
        )

    def test_model_activation_needs_local_expert_sp(self):
        for no_a2a, enabled in ((False, True), (True, False)):
            model = self.model()
            model._sp_no_a2a = no_a2a
            with self.environment(sp_enabled=enabled):
                muse_spark.MuseSpark1xModel.attach_sp_fused_gather(model)
            self.assertFalse(hasattr(model, "_sp_fused_gather_plan"))
            self.assertFalse(
                hasattr(model.layers[0].self_attn.qkv_proj, "_sp_fused_gather_plan")
            )

    def test_any_dissent_disables_every_rank(self):
        def dissent(local):
            return [local] * 7 + [(False, local[1])]

        def other_signature(local):
            return [local] * 7 + [(True, (1, (QKV,), fused.DEFAULT_COST))]

        for vote in (dissent, other_signature, lambda local: [local] * 7):
            self.assertFalse(self.attach(self.model(), vote=vote).supported)
        self.assertFalse(self.attach(self.model(), capability=(10, 0)).supported)
        self.assertFalse(self.attach(self.model(), kernel=False).supported)
        for backend in (Bf16GemmBackend.GEMV, Bf16GemmBackend.CUTEDSL):
            self.assertFalse(self.attach(self.model(), backend=backend).supported)

    def test_bias_quantization_and_dtype_rejected(self):
        for field, value in (("bias", object()), ("quant_method", object())):
            model = self.model()
            setattr(model.layers[1].self_attn.qkv_proj, field, value)
            self.assertFalse(self.attach(model).supported)
        model = self.model()
        model.layers[0].self_attn.qkv_proj.weight.dtype = torch.float16
        self.assertFalse(self.attach(model).supported)
        model = self.model()
        model._sp_reference_supported = False
        self.assertFalse(self.attach(model).supported)


class ModelConstructor(Base):
    """The real MuseSpark1xModel constructor activates the fused gather.

    Only the submodules that need weights (embedding, norms, decoder layers)
    and the parallel state are doubles; the constructor body, the SP consensus
    and attach_fused_gather run unchanged.
    """

    def build(self, sp_enabled=True, layers=4):
        def linear(shape):
            return types.SimpleNamespace(
                weight=types.SimpleNamespace(
                    shape=shape, dtype=torch.bfloat16, device=torch.device("cuda")
                ),
                bias=None,
                quant_method=UnquantizedLinearMethod(),
            )

        class Layer(nn.Module):
            def __init__(self, config, layer_idx, nvfp4, prefix, quant_config):
                super().__init__()
                self.is_moe_layer = layer_idx % 2 == 1
                self.input_layernorm = None
                self.self_attn = types.SimpleNamespace(
                    qkv_proj=linear(QKV), o_proj=linear((8192, 1024))
                )
                if self.is_moe_layer:
                    self.mlp = types.SimpleNamespace(
                        experts=types.SimpleNamespace(use_marlin=True),
                        nvfp4_checkpoint=True,
                        local_expert_start=0,
                        num_local_experts=4,
                        hidden_size=8192,
                        expert_hidden_size=1024,
                        num_experts=32,
                        top_k=4,
                    )
                else:
                    self.mlp = types.SimpleNamespace(
                        gate_up_proj=linear((2048, 8192)),
                        down_proj=linear((8192, 1024)),
                    )

            def bind_next_pre_attn_norm(self, norm):
                pass

        config = types.SimpleNamespace(
            dtype=torch.bfloat16,
            vocab_size=64,
            hidden_size=8192,
            rms_norm_eps=1e-6,
            num_hidden_layers=layers,
        )

        def module(*args, **kwargs):
            return nn.Identity()

        with Construction.environment(self, sp_enabled=sp_enabled):
            tp_group = runtime_context.get_parallel().tp_group
            tp_group.rank_in_group = 0
            parallel = types.SimpleNamespace(
                tp_group=tp_group,
                tp_size=8,
                moe_ep_size=8,
                moe_tp_size=1,
                moe_dp_size=1,
                pp_size=1,
                dcp_enabled=False,
                attn_dp_size=1,
                attn_cp_size=1,
            )
            with (
                mock.patch.object(muse_spark, "get_parallel", return_value=parallel),
                mock.patch.object(muse_spark, "VocabParallelEmbedding", module),
                mock.patch.object(muse_spark, "MuseSpark1xRMSNorm", module),
                mock.patch.object(muse_spark, "MuseSpark1xDecoderLayer", Layer),
                mock.patch.object(
                    muse_spark, "_install_pre_attn_norm", lambda config, layer: None
                ),
                mock.patch.object(
                    muse_spark, "_uses_nvfp4_experts", lambda *args: True
                ),
                mock.patch.object(muse_spark, "get_embedding_tp_kwargs", lambda: {}),
                mock.patch.object(muse_spark, "is_dp_attention_enabled", lambda: False),
                mock.patch.object(muse_spark, "is_cuda", lambda: False),
                mock.patch.object(muse_spark, "_is_cpu", False),
                mock.patch.object(torch.cuda, "Stream", lambda *args, **kwargs: None),
            ):
                return muse_spark.MuseSpark1xModel(config, None, "model")

    def test_constructor_tags_the_input_projections(self):
        model = self.build()
        self.assertTrue(model._sp_no_a2a)
        plan = model._sp_fused_gather_plan
        self.assertTrue(plan.supported)
        self.assertEqual((plan.capacity, plan.shapes, plan.world), (16384, (QKV,), 8))
        self.assertEqual(len(model.layers), 4)
        for layer in model.layers:
            self.assertIs(layer.self_attn.qkv_proj._sp_fused_gather_plan, plan)
            self.assertFalse(hasattr(layer.self_attn.o_proj, "_sp_fused_gather_plan"))

    def test_constructor_without_sp_leaves_projections_untagged(self):
        model = self.build(sp_enabled=False)
        self.assertFalse(hasattr(model, "_sp_fused_gather_plan"))
        for layer in model.layers:
            self.assertFalse(hasattr(layer.self_attn.qkv_proj, "_sp_fused_gather_plan"))


class ParticipantHooks(Base):
    def run_hook(self, world, rank, x, weight, num_tokens, fuse):
        plan = self.plan(
            world=world, capacity=x.shape[0], shapes=(tuple(weight.shape),), cost=FREE
        )
        linear = types.SimpleNamespace(
            weight=weight,
            bias=None,
            quant_method=PlainLinear(),
            _sp_reference=True,
            _sp_use_cutlass=False,
            _sp_fused_gather_plan=plan,
        )
        group = Rank(world, rank, x)
        calls = []
        self.mode = sp.BREAKABLE if fuse else sp.EAGER
        ln.set_sp_num_tokens(num_tokens)
        with (
            mock.patch.object(
                ln, "get_parallel", return_value=types.SimpleNamespace(tp_group=group)
            ),
            fused_op(group, self.workspace, calls),
        ):
            out = ln.column_parallel_g_matmul(linear, x.chunk(world)[rank], None)
        self.assertEqual(calls, [("ag_mm", 0, "tp", True)] if fuse else [])
        self.assertEqual(group.calls, [] if fuse else ["AG"])
        return out

    def assert_bytes_equal(self, a, b):
        self.assertEqual((a.shape, a.dtype, a.stride()), (b.shape, b.dtype, b.stride()))
        self.assertTrue(
            torch.equal(
                a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
            )
        )

    def test_fused_gather_matches_the_unfused_route_byte_for_byte(self):
        g = torch.Generator().manual_seed(4231)
        for world, rows, out_f, in_f in (
            (8, 64, 48, 96),
            (4, 96, 40, 200),
            (2, 34, 24, 64),
            (3, 33, 16, 80),
        ):
            x = torch.randn(rows, in_f, generator=g).to(torch.bfloat16)
            weight = torch.randn(out_f, in_f, generator=g).to(torch.bfloat16)
            for rank in range(world):
                fused_out = self.run_hook(world, rank, x, weight, rows, fuse=True)
                unfused = self.run_hook(world, rank, x, weight, rows, fuse=False)
                self.assert_bytes_equal(fused_out, unfused)
                self.assertEqual(fused_out.shape, (rows, out_f))

    def test_output_projection_keeps_the_unfused_reduce_scatter(self):
        weight = torch.randn(16, 8).to(torch.bfloat16)
        plan = self.plan(world=2, capacity=64, shapes=((16, 8),), cost=FREE)
        plan.allows(64)
        linear = types.SimpleNamespace(
            weight=weight,
            bias=None,
            quant_method=PlainLinear(),
            _sp_reference=True,
            _sp_use_cutlass=False,
            tp_group=types.SimpleNamespace(world_size=2),
        )
        full = torch.randn(64, 8).to(torch.bfloat16)
        group = Rank(2, 0, full)
        calls = []
        ln.set_sp_num_tokens(64)
        with (
            mock.patch.object(
                ln, "get_parallel", return_value=types.SimpleNamespace(tp_group=group)
            ),
            fused_op(group, self.workspace, calls),
        ):
            out = ln.row_parallel_gbar_matmul(linear, full, None)
        self.assertEqual((calls, group.calls, tuple(out.shape)), ([], ["RS"], (32, 16)))

    def test_hook_passes_the_token_count(self):
        seen = []
        plan = types.SimpleNamespace(allows=lambda rows: seen.append(rows) or False)
        ln.set_sp_num_tokens(5120)
        self.assertFalse(
            ln.sp_fused_matmul_eligible(
                types.SimpleNamespace(_sp_reference=True, _sp_fused_gather_plan=plan)
            )
        )
        self.assertEqual(seen, [5120])


if __name__ == "__main__":
    unittest.main(verbosity=2)
