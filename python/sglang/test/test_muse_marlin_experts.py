"""Muse Spark NVFP4 Marlin experts: route-GEMM policy, router-local ids, the
pre-expert norm, the shared lock workspace and the dense weight prefetch."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as moe
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    _MARLIN_DENSE_MIN_ROUTES_PER_EXPERT,
    MuseSpark1xFp4Experts,
    _pre_expert_rms_norm,
    _select_marlin_block_size_m,
    _use_dense_nvfp4_route_gemm,
)
from sglang.srt.layers.muse_spark.muse_spark_layers import (
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.models import muse_spark as ms
from sglang.test.test_utils import CustomTestCase

H = 4096
# Stand-in gate for the CPU prefetch tests: forwards from this many tokens run dense.
_DENSE_TOKENS = 1024


def _stub_experts(dense=True, **attrs):
    """The expert layer without its constructor (no weights, no device)."""
    experts = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    nn.Module.__init__(experts)
    experts.use_marlin = True
    experts.num_local_experts, experts.hidden_size = 32, 256
    experts.intermediate_size_per_partition, experts.top_k = 256, 8
    experts.params_dtype = torch.bfloat16
    experts.dense_prefetch = None
    experts._dense_weights_prefetched = False
    experts._uses_dense_route_gemm = lambda num_tokens, *args: dense
    for name, value in attrs.items():
        setattr(experts, name, value)
    return experts


def _occupancy_heuristic(num_tokens, top_k, num_local_experts):
    # The heuristic the selector starts from, written out as the reference.
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * top_k / num_local_experts / block_size_m < 0.9:
            break
    return block_size_m


def _capped_block(tokens, top_k, experts):
    occupancy = _occupancy_heuristic(tokens, top_k, experts)
    routes = tokens * top_k
    if routes <= 64 * experts:
        return min(occupancy, 16)
    if occupancy == 64 and routes <= 128 * experts:
        return 32
    if occupancy == 64 and routes <= 256 * experts:
        return 48
    return occupancy


class TestMarlinBlockSize(CustomTestCase):
    SHAPES = ((32, 8), (16, 8), (64, 8), (32, 4), (8, 2))  # (local experts, top-k)

    def _check(self, cap_mid_density, expected):
        for experts, top_k in self.SHAPES:
            for tokens in range(4096):
                got = _select_marlin_block_size_m(
                    tokens, top_k, experts, cap_mid_density=cap_mid_density
                )
                want = expected(tokens, top_k, experts)
                self.assertEqual(got, want, (experts, top_k, tokens))

    def test_disabled_is_the_occupancy_heuristic(self):
        self._check(False, _occupancy_heuristic)

    def test_enabled_only_lowers_up_to_256_routes_per_expert(self):
        self._check(True, _capped_block)


class TestDenseRouteGemmGate(CustomTestCase):
    NUM_EXPERTS, TOP_K = 64, 4

    def _gate(self, num_tokens, block_size_m=64, **overrides):
        kwargs = dict(sm_major=9, hidden_size=1024, intermediate_size=512)
        kwargs["activation_dtype"] = torch.bfloat16
        kwargs.update(overrides)
        return _use_dense_nvfp4_route_gemm(
            num_tokens, self.TOP_K, self.NUM_EXPERTS, block_size_m, **kwargs
        )

    def test_routes_per_expert_bound(self):
        bound = _MARLIN_DENSE_MIN_ROUTES_PER_EXPERT * self.NUM_EXPERTS // self.TOP_K
        self.assertFalse(self._gate(bound - 1))
        self.assertTrue(self._gate(bound))

    def test_other_architectures_blocks_dtypes_and_shapes_keep_marlin(self):
        tokens = 4 * _MARLIN_DENSE_MIN_ROUTES_PER_EXPERT * self.NUM_EXPERTS
        self.assertTrue(self._gate(tokens))
        for overrides in (
            {"sm_major": 8},
            {"sm_major": 10},
            {"block_size_m": 48},
            {"activation_dtype": torch.float16},
            {"hidden_size": 1088},
            {"intermediate_size": 704},
        ):
            self.assertFalse(self._gate(tokens, **overrides), overrides)


def _router_map(nvfp4, experts, sp_active=False, capturer=None):
    layer = SimpleNamespace(nvfp4_checkpoint=nvfp4, experts=experts)
    with mock.patch.object(ms, "get_global_experts_capturer", lambda: capturer):
        return ms.MuseSpark1xMoE._router_local_expert_map(layer, sp_active)


def _norm_early(*, norm=True, nvfp4=True, marlin=True, sp_active=False):
    layer = SimpleNamespace(
        pre_expert_norm=object() if norm else None,
        nvfp4_checkpoint=nvfp4,
        experts=_stub_experts(use_marlin=marlin) if marlin is not None else object(),
    )
    return ms.MuseSpark1xMoE._norms_before_router_join(layer, sp_active)


class TestRouterLocalExpertMap(CustomTestCase):
    def test_only_marlin_nvfp4_experts_under_ep(self):
        def ex(expert_map, marlin):
            return _stub_experts(_expert_map=expert_map, use_marlin=marlin)

        m = object()
        self.assertIs(_router_map(True, ex(m, True)), m)
        self.assertIsNone(_router_map(True, ex(m, False)))  # TRT-LLM experts
        self.assertIsNone(_router_map(True, ex(None, True)))  # no EP
        self.assertIsNone(_router_map(False, SimpleNamespace()))  # BF16 / int4
        self.assertIsNone(_router_map(True, SimpleNamespace()))

    def test_sp_dispatch_and_expert_capture_keep_global_ids(self):
        ex = _stub_experts(_expert_map=object())
        self.assertIsNone(_router_map(True, ex, sp_active=True))
        self.assertIsNone(_router_map(True, ex, capturer=object()))


class TestPreExpertNormOrder(CustomTestCase):
    def test_marlin_experts_norm_before_join(self):
        self.assertTrue(_norm_early())

    def test_other_paths_keep_their_order(self):
        self.assertFalse(_norm_early(norm=False))
        self.assertFalse(_norm_early(nvfp4=False))  # BF16 experts norm in the caller
        self.assertFalse(_norm_early(marlin=False))  # TRT-LLM experts quantize it
        self.assertFalse(_norm_early(marlin=None))
        self.assertFalse(_norm_early(sp_active=True))  # SP norms after dispatch


def _norm(cls=MuseSpark1xRMSNorm, device="cpu", dtype=torch.bfloat16):
    norm = cls(H, eps=1e-6, has_weight=True, zero_centered_gamma=True, residual_id=2)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(H) * 0.1)
    norm.to(device=device, dtype=dtype)
    norm.precompute_effective_weight()
    return norm


def _ulp_distance(a, b):
    # BF16 bit patterns mapped to a monotonic integer line.
    def key(t):
        i = t.view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -32768 - i, i)

    return (key(a) - key(b)).abs()


class TestPreExpertRmsNormDispatch(CustomTestCase):
    def test_cpu_keeps_module(self):
        norm = _norm()
        x = torch.randn(8, H).to(torch.bfloat16)
        self.assertTrue(torch.equal(_pre_expert_rms_norm(x, norm), norm(x)))


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestPreExpertRmsNormGpu(CustomTestCase):
    def test_matches_module(self):
        # sgl_kernel.rmsnorm may differ from F.rms_norm only by the order of the
        # sum of squares: at most 1 BF16 ulp, on at most 1e-4 of the elements.
        g = torch.Generator(device="cuda").manual_seed(0)
        norm = _norm(device="cuda")
        for rows in (1, 8, 128, 1024, 8192):
            for scale in (0.05, 1.0, 30.0):
                with self.subTest(rows=rows, scale=scale):
                    x = torch.randn(rows, H, generator=g, device="cuda") * scale
                    x = x.to(torch.bfloat16)
                    ulps = _ulp_distance(_pre_expert_rms_norm(x, norm), norm(x))
                    self.assertLessEqual(ulps.max().item(), 1)
                    self.assertLessEqual((ulps > 0).float().mean().item(), 1e-4)

    def test_other_inputs_keep_module(self):
        x = torch.randn(8, H, device="cuda").to(torch.bfloat16)
        for norm in (
            _norm(MuseSpark1xRMSNormWithInputScale, device="cuda"),
            _norm(device="cuda", dtype=torch.float32),
        ):
            with self.subTest(norm=type(norm).__name__, dtype=norm.weight.dtype):
                xin = x.to(norm.weight.dtype)
                self.assertTrue(torch.equal(_pre_expert_rms_norm(xin, norm), norm(xin)))
        norm = _norm(device="cuda")
        strided = torch.randn(H, 8, device="cuda").to(torch.bfloat16).t()
        self.assertTrue(torch.equal(_pre_expert_rms_norm(strided, norm), norm(strided)))


class TestSharedWorkspaceCache(CustomTestCase):
    # Marlin returns its locks to zero, so one zeroed buffer per device serves
    # every layer; never cached while a graph is being captured.
    def setUp(self):
        moe._marlin_workspaces.clear()
        self.addCleanup(moe._marlin_workspaces.clear)

    def _two_calls(self, capturing):
        made = []

        def make(device, max_blocks_per_sm=1):
            made.append(max_blocks_per_sm)
            return torch.zeros(4, dtype=torch.int)

        utils = "sglang.srt.layers.quantization.marlin_utils"
        with (
            mock.patch(f"{utils}.marlin_make_workspace", make),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=capturing
            ),
        ):
            a = moe._marlin_workspace(torch.device("cuda", 0))
            b = moe._marlin_workspace(torch.device("cuda", 0))
        return a, b, made

    def test_cached_outside_capture(self):
        a, b, made = self._two_calls(capturing=False)
        self.assertIs(a, b)
        self.assertEqual(made, [4])

    def test_not_cached_under_capture(self):
        a, b, made = self._two_calls(capturing=True)
        self.assertIsNot(a, b)
        self.assertEqual(made, [4, 4])
        self.assertEqual(moe._marlin_workspaces, {})


def _stub_model(kinds):
    """kinds: 'fp4' (Marlin NVFP4 MoE), 'bf16' (other MoE) or 'mlp' per layer."""
    layers = []
    for kind in kinds:
        mlp = nn.Module()
        mlp.experts = _stub_experts() if kind == "fp4" else nn.Module()
        mlp.next_dense_experts = None
        layer = nn.Module()
        layer.is_moe_layer = kind != "mlp"
        layer.mlp = mlp
        layers.append(layer)
    return SimpleNamespace(layers=nn.ModuleList(layers), _dense_weight_prefetch=None)


_Buf = type("_Buf", (str,), {"__getitem__": lambda self, key: self})


def _bind(
    model,
    *,
    enabled=True,
    buildable=True,
    dp_attention=False,
    sp_prefill=False,
    chunked_prefill_size=2 * _DENSE_TOKENS,
):
    """Run the model's bind with a stub builder; True if it tried to allocate."""
    built = []

    def build(replica_slots=0):
        built.append(True)
        return SimpleNamespace(nbytes=1 << 30) if buildable else None

    for layer in model.layers:
        experts = layer.mlp.experts
        if isinstance(experts, MuseSpark1xFp4Experts):
            experts.build_dense_weight_prefetch = build
            experts._uses_dense_route_gemm = lambda n, *args: n >= _DENSE_TOKENS
            experts.register_parameter(
                "_device_probe", nn.Parameter(torch.empty(0), requires_grad=False)
            )
    schedule = SimpleNamespace(
        chunked_prefill_size=chunked_prefill_size, max_prefill_tokens=_DENSE_TOKENS // 2
    )
    parallel = SimpleNamespace(attn_dp_size=2)
    with (
        ms.envs.SGLANG_ENABLE_MUSE_SPARK_DENSE_WEIGHT_PREFETCH.override(enabled),
        mock.patch.object(ms, "is_dp_attention_enabled", lambda: dp_attention),
        mock.patch.object(ms, "get_parallel", lambda: parallel),
        mock.patch.object(ms.layernorm_sp, "layernorm_sp_enabled", lambda: sp_prefill),
        mock.patch.object(ms, "get_schedule", lambda: schedule),
    ):
        ms.MuseSpark1xModel.bind_dense_weight_prefetch(model)
    return bool(built)


class TestPrefetchBinding(CustomTestCase):
    def test_each_layer_expands_the_next_nvfp4_layer(self):
        model = _stub_model(["bf16", "fp4", "mlp", "fp4", "fp4", "bf16"])
        modules_before = len(list(model.layers.modules()))
        _bind(model)
        mlps = [layer.mlp for layer in model.layers]
        targets = [m.next_dense_experts for m in mlps]
        expected = [mlps[1].experts, None, None, mlps[4].experts, None, None]
        self.assertEqual(targets, expected)
        shared = mlps[1].experts.dense_prefetch
        self.assertIsNotNone(shared)
        self.assertIs(mlps[4].experts.dense_prefetch, shared)
        # Layer 3 follows a dense MLP layer: nothing expands it.
        self.assertIsNone(mlps[3].experts.dense_prefetch)
        # Not registered again as submodules (weights stay uniquely named).
        self.assertEqual(len(list(model.layers.modules())), modules_before)
        # A weight reload keeps the buffers already bound.
        _bind(model)
        self.assertIs(mlps[1].experts.dense_prefetch, shared)

    def test_nothing_bound_when_disabled_unavailable_or_unreachable(self):
        for kwargs in (
            {"enabled": False},
            {"buildable": False},
            {"dp_attention": True},
            {"sp_prefill": True},
            {"chunked_prefill_size": _DENSE_TOKENS // 2},
        ):
            with self.subTest(**kwargs):
                model = _stub_model(["bf16", "fp4", "fp4", "bf16"])
                tried = _bind(model, **kwargs)
                self.assertEqual(tried, "buildable" in kwargs)
                for layer in model.layers:
                    self.assertIsNone(layer.mlp.next_dense_experts)
        # Unchunked prefill can always reach the gate.
        model = _stub_model(["bf16", "fp4", "fp4", "bf16"])
        self.assertTrue(_bind(model, chunked_prefill_size=None))


class TestPrefetchHandshake(CustomTestCase):
    # A prefetch is read by the next forward of that layer only; a forward
    # that does not run dense never forks.
    def test_no_fork_without_buffers_or_dense_forward(self):
        experts = _stub_experts(dense=True)
        experts.prefetch_dense_weights(_DENSE_TOKENS)
        self.assertFalse(experts._dense_weights_prefetched)
        experts = _stub_experts(dense=False)
        # stream=None: any fork or expansion would fail on it.
        experts.dense_prefetch = SimpleNamespace(stream=None, w13=torch.empty(0))
        experts.prefetch_dense_weights(8)
        self.assertFalse(experts._dense_weights_prefetched)

    def test_reader_joins_before_its_gemms_and_consumes_the_flag(self):
        weights = ("w13_weight", "w2_weight")
        experts = _stub_experts(
            global_num_experts=256,
            _expert_map=None,
            dense_prefetch=SimpleNamespace(
                stream="prefetch-stream", w13=_Buf("w13-buffer"), w2=_Buf("w2-buffer"),
                num_experts=8,
            ),
            **{w + s: None for w in weights for s in ("", "_scale", "_scale_2")},
        )
        calls = mock.MagicMock()
        calls.align.return_value = (None, None, None)
        current = calls.current_stream
        hidden = torch.zeros(64, 256, dtype=torch.bfloat16)
        ids = torch.zeros(64, 8, dtype=torch.int32)
        scores = torch.ones(64, 8)
        dense = "sglang.kernels.ops.moe.marlin_nvfp4_dense"

        def forward_buffers():
            calls.reset_mock()
            experts._marlin_expert_outputs(hidden, scores, ids, topk_ids_are_local=True)
            return [c.kwargs.get("dequantized") for c in calls.gemm.call_args_list]

        with (
            mock.patch("torch.cuda.current_stream", lambda: current),
            mock.patch(f"{dense}.nvfp4_marlin_dense_moe_gemm", calls.gemm),
            mock.patch(
                "sglang.srt.layers.moe.fused_moe_triton.moe_align_block_size",
                calls.align,
            ),
            mock.patch("sglang.kernels.ops.activation.activation.silu_and_mul"),
            mock.patch(
                "sglang.srt.layers.quantization.marlin_utils.marlin_make_workspace"
            ),
        ):
            experts._dense_weights_prefetched = True
            self.assertEqual(forward_buffers(), ["w13-buffer", "w2-buffer"])
            self.assertFalse(experts._dense_weights_prefetched)
            names = [c[0] for c in calls.mock_calls]
            self.assertLess(
                names.index("current_stream.wait_stream"), names.index("gemm")
            )
            current.wait_stream.assert_called_once_with("prefetch-stream")
            # The next forward, which the previous layer did not prefetch.
            self.assertEqual(forward_buffers(), [None, None])
            current.wait_stream.assert_not_called()


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
    "needs an SM90 GPU",
)
class _GpuExperts(CustomTestCase):
    """Random NVFP4 weights, 256 experts over 8 EP ranks, this rank's 32 local."""

    NUM_EXPERTS, EP, H, INTER, TOPK = 256, 8, 4096, 4096, 8
    LOCAL = NUM_EXPERTS // EP
    # The smallest forward that runs dense.
    GATE = _MARLIN_DENSE_MIN_ROUTES_PER_EXPERT * NUM_EXPERTS // TOPK
    GROUPED_KERNEL = True
    PREFETCH_BUFFERS = False

    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

        dev = torch.device("cuda")
        qc = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True, group_size=16, exclude_modules=[]
        )
        with dev:
            ex = MuseSpark1xFp4Experts(
                num_experts=cls.NUM_EXPERTS,
                num_local_experts=cls.LOCAL,
                local_expert_offset=0,
                hidden_size=cls.H,
                intermediate_size=cls.INTER,
                top_k=cls.TOPK,
                quant_config=qc,
                params_dtype=torch.bfloat16,
            )
        g = torch.Generator(device=dev).manual_seed(0)
        kw = dict(generator=g, device=dev)
        for name in ("gate_up_proj", "down_proj"):
            sfx = ("", "_weight_scale", "_weight_scale_2")
            p, s, s2 = (getattr(ex, name + x) for x in sfx)
            p.data.copy_(torch.randint(0, 256, p.shape, **kw).to(p.dtype))
            u8 = torch.randint(0x40, 0x7F, s.shape, dtype=torch.uint8, **kw)
            s.data.copy_(u8.view(s.dtype))
            s2.data.copy_(torch.rand(s2.shape, **kw) * 2e-4 + 1e-4)
            inp = getattr(ex, name + "_input_scale", None)
            if inp is not None:
                inp.data.fill_(1.0)
        if cls.PREFETCH_BUFFERS:
            # As the model does: bind the buffers before Marlin repacks the weights.
            cls.prefetch = ex.build_dense_weight_prefetch()
        ex.quant_method.process_weights_after_loading(ex)
        if not cls.GROUPED_KERNEL:
            ex._grouped_route_gemm_ready = False
        if ex._expert_map is not None:
            ex._expert_map = ex._expert_map.to(dev)
        cls.ex, cls.g = ex, g

    def _case(self, tokens, skew=False):
        dev = torch.device("cuda")
        logits = torch.randn(tokens, self.NUM_EXPERTS, generator=self.g, device=dev)
        if skew:
            # Favour this rank's experts, as an EP-imbalanced layer does.
            logits[:, : self.LOCAL] += 1.0
        gids = torch.topk(logits, self.TOPK, dim=-1).indices.to(torch.int32)
        lids = torch.where(gids < self.LOCAL, gids, torch.full_like(gids, -1))
        scores = torch.rand(tokens, self.TOPK, generator=self.g, device=dev) + 0.05
        x = torch.randn(tokens, self.H, generator=self.g, device=dev).to(torch.bfloat16)
        return x, scores, gids, lids

    def _out(self, x, scores, ids, local=True):
        return self.ex._marlin_expert_outputs(x, scores, ids, topk_ids_are_local=local)

    @staticmethod
    def _bits(out, lids):
        # Routes sent to other ranks are left unwritten; compare this rank's.
        return out.view(lids.numel(), -1)[lids.view(-1) >= 0].view(torch.int16)


class TestLocalAlignmentGpu(_GpuExperts):
    # Router-local ids (local-only alignment, non-EP kernel) against global ids
    # through ``_expert_map`` (EP kernel); the grouped kernel is kept out.
    GROUPED_KERNEL = False

    def test_matches_ep_path(self):
        # With more routed rows than one block for an expert, the aligner's
        # atomic placement makes the EP path vary run to run in the last bit.
        for tokens in (1, 8, 32, 128, 512, 2048):
            for skew in (False, True):
                with self.subTest(tokens=tokens, skew=skew):
                    x, scores, gids, lids = self._case(tokens, skew)
                    ref, ref_map = self._out(x, scores, gids, False)
                    ref2, _ = self._out(x, scores, gids, False)
                    got, got_map = self._out(x, scores, lids, True)
                    self.assertTrue(torch.equal(ref_map, got_map))
                    ref_bits, got_bits = self._bits(ref, lids), self._bits(got, lids)
                    ep_bits = self._bits(ref2, lids)
                    block = _select_marlin_block_size_m(
                        tokens, self.TOPK, self.LOCAL, cap_mid_density=True
                    )
                    rows = torch.bincount(lids[lids >= 0], minlength=self.LOCAL).max()
                    if rows.item() <= block:
                        self.assertTrue(torch.equal(ref_bits, got_bits))
                    else:
                        ep_mismatch = (ref_bits != ep_bits).float().mean().item()
                        mismatch = (ref_bits != got_bits).float().mean().item()
                        self.assertLessEqual(mismatch, 4 * ep_mismatch + 1e-3)


class TestSharedWorkspaceGpu(_GpuExperts):
    # Same bits as a fresh workspace per call; the shared one stays all zeros.
    def _run(self, x, scores, lids, fresh):
        if fresh:
            moe._marlin_workspaces.clear()
        return self._bits(self._out(x, scores, lids)[0], lids).clone()

    def test_matches_fresh_workspace(self):
        # Up to 16 tokens each local expert fits one 16-row route block, where
        # outputs are reproducible run to run; a difference would come from the
        # workspace.
        cases = [self._case(t, skew=True) for t in (1, 4, 7, 8, 16) for _ in range(3)]
        cases = [(x, scores, lids) for x, scores, _, lids in cases]
        ref = [self._run(*c, fresh=True) for c in cases]
        moe._marlin_workspaces.clear()
        for _ in range(3):
            for c, r in zip(cases, ref):
                self.assertTrue(torch.equal(self._run(*c, fresh=False), r))
                ws = moe._marlin_workspaces[c[0].device]
                self.assertEqual(int(ws.abs().sum()), 0)

    def test_graph_replay_matches_eager(self):
        x, scores, _, lids = self._case(7, skew=True)
        moe._marlin_workspaces.clear()
        eager = self._run(x, scores, lids, fresh=False)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._run(x, scores, lids, fresh=False)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [self._out(x, scores, lids)[0] for _ in range(4)]
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            for o in outs:
                self.assertTrue(torch.equal(self._bits(o, lids), eager))


class TestPrefetchGpu(_GpuExperts):
    # With the prefetched dense weights the outputs equal the inline dense
    # path's bit for bit, also under breakable CUDA graph replay.
    PREFETCH_BUFFERS = True

    def _outputs(self, x, scores, lids, prefetch):
        self.ex.dense_prefetch = self.prefetch if prefetch else None
        # The producer runs on the current stream's timeline, as in the model.
        self.ex.prefetch_dense_weights(x.shape[0])
        issued = self.ex._dense_weights_prefetched
        return self._out(x, scores, lids)[0], issued

    def _assert_bitwise(self, ref, got, lids):
        self.assertTrue(torch.equal(self._bits(ref, lids), self._bits(got, lids)))

    def _poison(self):
        # Stale buffers must never reach a result.
        self.prefetch.w13.fill_(float("nan"))
        self.prefetch.w2.fill_(float("nan"))

    def test_matches_inline_dense_path(self):
        self.assertIsNotNone(self.prefetch)
        # One set of buffers serves forwards of different sizes in turn.
        for tokens in (self.GATE, 2 * self.GATE, 3 * self.GATE // 2):
            with self.subTest(tokens=tokens):
                x, scores, _, lids = self._case(tokens)
                ref, issued_ref = self._outputs(x, scores, lids, prefetch=False)
                self._poison()
                got, issued = self._outputs(x, scores, lids, prefetch=True)
                torch.cuda.synchronize()
                self.assertFalse(issued_ref)
                self.assertTrue(issued)
                self._assert_bitwise(ref, got, lids)

    def test_no_prefetch_below_the_gate(self):
        self.ex.dense_prefetch = self.prefetch
        for tokens in (1, 8, self.GATE - 8):
            with self.subTest(tokens=tokens):
                self.ex.prefetch_dense_weights(tokens)
                self.assertFalse(self.ex._dense_weights_prefetched)

    def test_breakable_graph_replay(self):
        # Producer and reader in separate segments, split by a graph break as
        # attention splits them: the segment end joins the fork, and the
        # reader's wait on a stream outside the capture is skipped.
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            BreakableCUDAGraph,
            BreakableCUDAGraphCapture,
            break_graph,
        )

        x, scores, _, lids = self._case(3 * self.GATE // 2)
        ref, _ = self._outputs(x, scores, lids, prefetch=False)
        self.ex.dense_prefetch = self.prefetch
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                self._outputs(x, scores, lids, prefetch=True)
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()
        graph = BreakableCUDAGraph()
        with BreakableCUDAGraphCapture(
            cuda_graph=graph, pool=torch.cuda.graph_pool_handle(), stream=capture_stream
        ):
            self.ex.prefetch_dense_weights(x.shape[0])
            break_graph()
            out, _ = self._out(x, scores, lids)
        self._poison()
        graph.replay()
        torch.cuda.synchronize()
        self._assert_bitwise(ref, out, lids)


if __name__ == "__main__":
    unittest.main()
