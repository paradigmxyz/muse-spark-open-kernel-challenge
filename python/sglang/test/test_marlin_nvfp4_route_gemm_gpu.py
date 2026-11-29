"""SM90 checks of the dense and grouped NVFP4 Marlin route GEMMs against Marlin.

Operands bit for bit, routed GEMMs up to FP32 summation order, accuracy within
Marlin's own batch-size variance, CUDA graph replay, the readiness probe and its
fallback; for the grouped kernel also untouched rows and the expert layer's band.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase

_HOPPER = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
_needs_sm90 = unittest.skipUnless(_HOPPER, "needs an SM90 GPU")
# The operands carry Marlin's 2**-119 bias (the global scale holds 2**119), so a
# one-hot value of 2**64 keeps every product a normal FP32 number; a power of
# two keeps it exact.
_ONE_HOT = 2.0**64
_BF16 = dict(dtype=torch.bfloat16, device="cuda")


def _gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _replay(capture, out=None):
    """Captures ``capture()`` in a CUDA graph, zeroes its output and replays."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = capture()
    out = captured if out is None else out
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    return out


def _nvfp4_layer(num_experts, size_n, size_k, seed, min_scale_byte=0):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin,
    )

    gen = _gen(seed)
    u8 = dict(generator=gen, device="cuda", dtype=torch.uint8)

    def codes(shape):
        return torch.randint(0, 256, shape, **u8)

    def scales(shape):
        # Finite non-negative E4M3 bytes; from 0 this includes the subnormals
        # that Marlin decodes to zero weights.
        raw = torch.randint(min_scale_byte, 0x7F, shape, **u8)
        return raw.view(torch.float8_e4m3fn)

    def global_scale():
        return torch.rand((num_experts,), generator=gen, device="cuda") + 0.5

    inter = size_n // 2
    layer = SimpleNamespace(
        quant_config=SimpleNamespace(group_size=16),
        moe_runner_config=SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=inter,
        params_dtype=torch.bfloat16,
        w13_weight=codes((num_experts, size_n, size_k // 2)),
        w13_weight_scale=scales((num_experts, size_n, size_k // 16)),
        w2_weight=codes((num_experts, size_k, inter // 2)),
        w2_weight_scale=scales((num_experts, size_k, inter // 16)),
        w13_weight_scale_2=global_scale(),
        w2_weight_scale_2=global_scale(),
    )
    # Leaves both global scales in BF16.
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _run(fn, a, c, w, s, gs, topk_ids, block, size_n, ignore):
    """``fn`` on rows ``a`` [M, K] routed by ``topk_ids`` [M, top_k]."""
    from sgl_kernel.scalar_type import scalar_types

    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    # (sorted_ids, expert_ids, num_tokens_post_padded)
    aligned = moe_align_block_size(
        topk_ids, block, w.size(0), ignore_invalid_expert=ignore
    )
    workspace = marlin_make_workspace(a.device, max_blocks_per_sm=4)
    weights = torch.ones(topk_ids.shape, dtype=torch.float32, device=a.device)
    size_m, top_k = topk_ids.shape
    kw = dict(moe_block_size=block, top_k=top_k, mul_topk_weights=False, is_ep=False)
    kw.update(b_q_type=scalar_types.float4_e2m1f, is_k_full=True, is_zp_float=False)
    kw.update(size_m=size_m, size_n=size_n, size_k=a.size(1))
    kw.update(use_atomic_add=False, use_fp32_reduce=True)
    pos = (a, c, w, None, s, gs, None, None, None, workspace, *aligned, weights)
    return fn(*pos, **kw)


def _route(tokens, num_experts, top_k, gen, skew=False):
    """Distinct experts per token; ``skew`` sends most routes to a few experts."""
    if skew:
        w = torch.arange(num_experts, 0, -1, device="cuda", dtype=torch.float32) ** 3
        rows = [torch.multinomial(w, top_k, generator=gen) for _ in range(tokens)]
    else:
        rows = [
            torch.randperm(num_experts, generator=gen, device="cuda")[:top_k]
            for _ in range(tokens)
        ]
    return torch.stack(rows).to(torch.int32)


def _weights(layer, name):
    """(codes, block scales, global scale) of ``name``, "w13" or "w2"."""
    return tuple(
        getattr(layer, f"{name}_weight{x}") for x in ("", "_scale", "_scale_2")
    )


def _randn(shape, gen):
    return torch.randn(shape, generator=gen, device="cuda").to(torch.bfloat16)


def _rel(x, y):
    return ((x.float() - y.float()).norm() / y.float().norm()).item()


def _operands(fn, weight, scales, size_n, size_k, block, ignore):
    """``fn``'s BF16 weight operands, [experts, K, N], read with one-hot rows."""
    num_experts = weight.size(0)
    ones = torch.ones((num_experts,), **_BF16)
    # Rows e * K .. e * K + K - 1 are one-hot rows routed to expert e.
    eye = torch.eye(size_k, **_BF16) * _ONE_HOT
    eye = eye.repeat(num_experts, 1)
    ids = torch.arange(num_experts, device="cuda", dtype=torch.int32)
    ids = ids.repeat_interleave(size_k).view(-1, 1)
    out = _run(fn, eye, None, weight, scales, ones, ids, block, size_n, ignore)
    return out.view(num_experts, size_k, size_n)


class _RouteGemmChecks:
    """Checks shared by both kernels; subclasses set the kernel and its cases."""

    def setUp(self):
        super().setUp()
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm

        self.marlin = moe_wna16_marlin_gemm

    def _run(self, *args):
        return _run(*args, self.IGNORE_INVALID)

    def _routed(self, tokens, block, seed, skew=False):
        """``out``, a Marlin run at a given block, and the kernel run into ``out``."""
        num_experts, size_n, size_k, top_k = 8, 1024, 512, 4
        layer = _nvfp4_layer(num_experts, size_n, size_k, seed=seed)
        gen = _gen(seed + 1)
        a = _randn((tokens, size_k), gen)
        topk_ids = _route(tokens, num_experts, top_k, gen, skew)
        args = _weights(layer, "w13")
        out = torch.zeros((tokens * top_k, size_n), **_BF16)
        marlin = lambda b: self._run(self.marlin, a, None, *args, topk_ids, b, size_n)
        run = lambda: self._run(self.gemm, a, out, *args, topk_ids, block, size_n)
        return out, marlin, run

    def test_graph_replay_matches_eager(self):
        for tokens, block, skew in self.graph_cases:
            out, _, run = self._routed(tokens, block, seed=7, skew=skew)
            run()
            eager = out.clone()
            _replay(run, out)
            with self.subTest(tokens=tokens, block=block):
                self.assertTrue(torch.equal(out, eager))

    def test_kernel_probe_and_fallback(self):
        # A compile failure keeps Marlin for the process and warns once.
        device = torch.device("cuda", torch.cuda.current_device())
        cache, ready, owner, attr = self._probe(device)
        self.addCleanup(cache.clear)
        cache.clear()
        self.assertTrue(ready())
        cache.clear()
        failure = RuntimeError("simulated compile failure")
        with mock.patch.object(owner, attr, side_effect=failure):
            with self.assertLogs(self.kernel.logger, level="WARNING") as logs:
                self.assertFalse(ready())
                self.assertFalse(ready())
        self.assertEqual(len(logs.records), 1)
        cache.clear()
        self.assertTrue(ready())

    def _chain(self, gemm, block, layer, a, topk_ids):
        """GEMM1 -> silu_and_mul -> GEMM2; returns (h, y) per route row."""
        from sglang.kernels.ops.activation.activation import silu_and_mul

        rows, hidden = topk_ids.numel(), a.size(1)
        inter = layer.intermediate_size_per_partition
        h = torch.zeros((rows, 2 * inter), **_BF16)
        self._run(gemm, a, h, *_weights(layer, "w13"), topk_ids, block, 2 * inter)
        act = torch.zeros((rows, inter), **_BF16)
        silu_and_mul(h, act)
        y = torch.zeros((rows, hidden), **_BF16)
        routes = topk_ids.reshape(-1, 1).contiguous()
        self._run(gemm, act, y, *_weights(layer, "w2"), routes, block, hidden)
        return h, y

    def test_accuracy_within_marlin_batch_size_variance(self):
        # Bound the kernel's difference from Marlin by Marlin's own batch-size
        # variance: the same rows inside a large batch vs a decode-sized batch.
        num_experts, hidden, inter, top_k, small = 8, 1024, 1024, 4, 8
        tokens = self.accuracy_tokens
        layer = _nvfp4_layer(num_experts, 2 * inter, hidden, seed=11)
        gen = _gen(12)
        a = _randn((tokens, hidden), gen)
        topk_ids = _route(tokens, num_experts, top_k, gen)
        sm = self._chain(self.marlin, 8, layer, a[:small], topk_ids[:small])
        rows = small * top_k
        for marlin_block, block in self.accuracy_blocks:
            big = self._chain(self.marlin, marlin_block, layer, a, topk_ids)
            got = self._chain(self.gemm, block, layer, a, topk_ids)
            for stage, b, s, g in zip(("gemm1", "gemm2"), big, sm, got):
                with self.subTest(block=block, stage=stage):
                    self.assertTrue(torch.isfinite(g).all())
                    # Summation-order noise only: well below one BF16 ulp (2**-8).
                    self.assertLess(_rel(g, b), 2.0**-10)
                    self.assertLess(
                        _rel(g[:rows], s), max(4.0 * _rel(b[:rows], s), 2.0**-12)
                    )


@_needs_sm90
class TestMarlinNvfp4DenseGpu(_RouteGemmChecks, CustomTestCase):
    IGNORE_INVALID = False

    accuracy_tokens = 2048

    def setUp(self):
        super().setUp()
        from sglang.kernels.ops.moe import marlin_nvfp4_dense as dense

        self.kernel, self.gemm = dense, dense.nvfp4_marlin_dense_moe_gemm
        self.block = dense.DENSE_BLOCK_SIZE_M
        self.graph_cases = ((500, self.block, False),)
        self.accuracy_blocks = ((64, self.block),)

    def _probe(self, device):
        dense = self.kernel
        ready = lambda: dense.dense_moe_kernels_ready(device, 4, 1024, 1024)
        return dense._KERNELS_READY, ready, dense._dense_grouped_gemm_kernel, "warmup"

    def test_dequant_matches_marlin_operand(self):
        num_experts, size_n, size_k = 3, 512, 256
        layer = _nvfp4_layer(num_experts, size_n, size_k, seed=0)
        w, s, dense = layer.w13_weight, layer.w13_weight_scale, self.kernel
        bounds = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
        scratch = torch.empty((num_experts, size_n, size_k), **_BF16)
        grid = (size_n // 64, size_k // (16 * dense.DEQUANT_K_TILES), num_experts)
        launch = dict(K_TILES=dense.DEQUANT_K_TILES, num_warps=4)
        dense._marlin_nvfp4_dequant_kernel[grid](
            w, s.view(torch.uint8), scratch, bounds, 0, size_n, size_k, **launch
        )
        got = scratch.float() * _ONE_HOT
        # The decoded operand includes the zeros of E4M3-subnormal scales.
        self.assertGreater(int((scratch == 0).sum()), 0)
        # Blocks of 8 run Marlin's transposed-MMA instantiations, 16 and 64 the
        # direct ones; each decodes the weights in its own instance of dequant.h.
        for block in (8, 16, 64):
            ops = _operands(self.marlin, w, s, size_n, size_k, block, False)
            expected = ops.transpose(1, 2).float()
            # Zero operands compare equal whatever their sign: a sum of products
            # cannot observe it, and Marlin's one-hot row adds +0 terms.
            mismatch = (got != expected).sum().item()
            with self.subTest(block=block):
                self.assertEqual(mismatch, 0, f"{mismatch} of {got.numel()} differ")

    def test_routed_gemm_matches_marlin_to_summation_order(self):
        for tokens in (300, 1000):
            out, marlin, run = self._routed(tokens, self.block, seed=tokens)
            ref = marlin(64)
            run()
            with self.subTest(tokens=tokens):
                self.assertTrue(torch.isfinite(out).all())
                same = (ref.view(torch.int16) == out.view(torch.int16)).float()
                self.assertGreater(same.mean().item(), 0.97)
                self.assertLess(_rel(out, ref), 2e-3)


@_needs_sm90
class TestMarlinNvfp4GroupedGpu(_RouteGemmChecks, CustomTestCase):
    IGNORE_INVALID = True

    graph_cases = ((500, 48, True), (1500, 64, True))
    accuracy_tokens, accuracy_blocks = 1024, ((48, 48), (64, 64))

    def setUp(self):
        super().setUp()
        from sglang.kernels.ops.moe import marlin_nvfp4_grouped as grouped

        self.kernel, self.gemm = grouped, grouped.nvfp4_marlin_grouped_moe_gemm

    def _probe(self, device):
        grouped = self.kernel
        ready = lambda: grouped.grouped_moe_kernel_ready(device)
        return grouped._READY, ready, grouped, "_jit_module"

    def test_operands_match_marlin(self):
        # Row k of the one-hot output is row k of the kernel's BF16 operand.
        num_experts, size_n, size_k = 3, 512, 256
        layer = _nvfp4_layer(num_experts, size_n, size_k, seed=0)
        w, s = layer.w13_weight, layer.w13_weight_scale
        marlin = _operands(self.marlin, w, s, size_n, size_k, 64, True)
        self.assertGreater(int((marlin == 0).sum()), 0)
        for block in (8, 16, 48, 64):
            got = _operands(self.gemm, w, s, size_n, size_k, block, True)
            mismatch = (got.view(torch.int16) != marlin.view(torch.int16)).sum().item()
            with self.subTest(block=block):
                self.assertEqual(mismatch, 0, f"{mismatch} of {got.numel()} differ")

    def test_routed_gemm_differs_from_exact_only_by_summation_order(self):
        # Normal scale bytes keep every product a normal FP32 number, so the
        # only error left is the FP32 accumulation and the final BF16 rounding.
        num_experts, size_n, size_k, top_k = 8, 1024, 512, 4
        layer = _nvfp4_layer(num_experts, size_n, size_k, seed=5, min_scale_byte=0x40)
        w, s = layer.w13_weight, layer.w13_weight_scale
        ops = _operands(self.marlin, w, s, size_n, size_k, 64, True)
        ops = ops.double() / _ONE_HOT
        ones = torch.ones((num_experts,), **_BF16)
        # Per expert, rows from below one MMA tile to several 128-row passes.
        for tokens, block, skew in (
            (3, 8, False),
            (40, 16, False),
            (300, 48, False),
            (700, 64, True),
            (900, 48, True),
        ):
            gen = _gen(tokens)
            a = _randn((tokens, size_k), gen)
            topk_ids = _route(tokens, num_experts, top_k, gen, skew)
            experts = topk_ids.view(-1)
            rows = a.double().repeat_interleave(top_k, dim=0)
            exact = rows.new_zeros((rows.size(0), size_n))
            magnitude = torch.zeros_like(exact)
            for e in range(num_experts):
                sel = experts == e
                exact[sel] = rows[sel] @ ops[e]
                magnitude[sel] = rows[sel].abs() @ ops[e].abs()
            outs = {
                name: self._run(fn, a, None, w, s, ones, topk_ids, block, size_n)
                for name, fn in (("marlin", self.marlin), ("grouped", self.gemm))
            }
            for name, out in outs.items():
                with self.subTest(tokens=tokens, block=block, kernel=name):
                    err = (out.double() - exact).abs()
                    # Half a BF16 ulp of the result plus a generous FP32 sum bound.
                    top = torch.maximum(exact.abs(), out.double().abs())
                    bound = top * 2.0**-8 + magnitude * size_k * 2.0**-22
                    self.assertTrue(bool((err <= bound).all()), err.max().item())
            with self.subTest(tokens=tokens, block=block, kernel="agreement"):
                g16, m16 = (outs[k].view(torch.int16) for k in ("grouped", "marlin"))
                self.assertGreater((g16 == m16).float().mean().item(), 0.9)

    def test_untouched_rows(self):
        # Routes of other ranks (-1) and padding rows are never written.
        num_experts, size_n, size_k, top_k, tokens = 8, 512, 256, 4, 64
        layer = _nvfp4_layer(num_experts, size_n, size_k, seed=3)
        gen = _gen(4)
        a = _randn((tokens, size_k), gen)
        topk_ids = _route(tokens, num_experts, top_k, gen)
        topk_ids[::3, 1] = -1
        sentinel = torch.full((tokens * top_k, size_n), 7.0, **_BF16)
        inactive = topk_ids.view(-1) < 0
        for block in (16, 48, 64):
            args = (*_weights(layer, "w13"), topk_ids, block, size_n)
            out = self._run(self.gemm, a, sentinel.clone(), *args)
            ref = self._run(self.marlin, a, sentinel.clone(), *args)
            with self.subTest(block=block):
                self.assertTrue(torch.equal(out[inactive], sentinel[inactive]))
                self.assertLess(_rel(out[~inactive], ref[~inactive]), 2e-3)


@_needs_sm90
class TestMuseExpertsGroupedRouteGemmGpu(CustomTestCase):
    """The expert layer's local-only forward at a 256-expert EP8 shape (one rank)."""

    NUM_EXPERTS, EP, H, I, TOPK = 256, 8, 4096, 4096, 8
    LOCAL = NUM_EXPERTS // EP

    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            MuseSpark1xFp4Experts,
        )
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
                intermediate_size=cls.I,
                top_k=cls.TOPK,
                quant_config=qc,
                params_dtype=torch.bfloat16,
            )
        g = torch.Generator(device=dev).manual_seed(0)
        rng = dict(generator=g, device=dev)
        for name in ("gate_up_proj", "down_proj"):
            p = getattr(ex, name)
            p.data.copy_(torch.randint(0, 256, p.shape, **rng).to(p.dtype))
            s = getattr(ex, name + "_weight_scale")
            raw = torch.randint(0x40, 0x7F, s.shape, dtype=torch.uint8, **rng)
            s.data.copy_(raw.view(s.dtype))
            s2 = getattr(ex, name + "_weight_scale_2")
            s2.data.copy_(torch.rand(s2.shape, **rng) * 2e-4 + 1e-4)
            inp = getattr(ex, name + "_input_scale", None)
            if inp is not None:
                inp.data.fill_(1.0)
        ex.quant_method.process_weights_after_loading(ex)
        # The weight processing the model runs is what enables the kernel.
        cls.enabled_at_load = ex._grouped_route_gemm_ready
        ex._expert_map = ex._expert_map.to(dev)
        cls.ex, cls.g = ex, g

    def test_enabled_by_weight_processing(self):
        self.assertTrue(self.enabled_at_load)
        for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
            self.assertEqual(getattr(self.ex, name).dtype, torch.bfloat16)

    def setUp(self):
        self.assertTrue(self.ex.enable_grouped_route_gemm())

    def tearDown(self):
        self.ex._grouped_route_gemm_ready = False

    def _case(self, tokens, skew):
        rng, local = dict(generator=self.g, device="cuda"), self.LOCAL
        logits = torch.randn(tokens, self.NUM_EXPERTS, **rng)
        if skew:
            # Favour this rank's experts, as an EP-imbalanced layer does.
            logits[:, :local] += 1.0
        gids = torch.topk(logits, self.TOPK, dim=-1).indices.to(torch.int32)
        lids = torch.where(gids < local, gids, torch.full_like(gids, -1))
        scores = torch.rand(tokens, self.TOPK, **rng) + 0.05
        return torch.randn(tokens, self.H, **rng).to(torch.bfloat16), scores, lids

    def _outputs(self, x, scores, lids, grouped):
        self.ex._grouped_route_gemm_ready = grouped
        out, _ = self.ex._marlin_expert_outputs(
            x, scores, lids, topk_ids_are_local=True
        )
        return out.view(x.shape[0] * self.TOPK, -1)

    def _calls(self, x, scores, lids):
        """Which route GEMM the layer runs for this batch."""
        from sglang.kernels.ops.moe import marlin_nvfp4_grouped as grouped

        spy = mock.Mock(side_effect=grouped.nvfp4_marlin_grouped_moe_gemm)
        with mock.patch.object(grouped, "nvfp4_marlin_grouped_moe_gemm", spy):
            self._outputs(x, scores, lids, True)
        return spy.call_count

    def test_band_and_bounded_by_marlin(self):
        for tokens, skew, expect in (
            (224, False, 0),
            (512, True, 0),
            (513, False, 2),
            (900, True, 2),
            (2048, True, 2),
            (5120, False, 0),
        ):
            x, scores, lids = self._case(tokens, skew)
            with self.subTest(tokens=tokens, skew=skew):
                self.assertEqual(self._calls(x, scores, lids), expect)
                if not expect:
                    continue
                valid = lids.view(-1) >= 0
                got = self._outputs(x, scores, lids, True)[valid]
                ref = self._outputs(x, scores, lids, False)[valid]
                self.assertTrue(torch.isfinite(got).all())
                self.assertLess(_rel(got, ref), 2.0**-10)

    def test_graph_capture_at_default_prefill_sizes(self):
        from sglang.srt.arg_groups.cuda_graph_hook import (
            generate_prefill_cuda_graph_batch_sizes,
        )
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            _GROUPED_MIN_BLOCK_SIZE_M,
            _select_marlin_block_size_m,
        )

        local = self.LOCAL
        sizes = [
            n
            for n in generate_prefill_cuda_graph_batch_sizes(5120)
            if n < 5120
            and _select_marlin_block_size_m(n, self.TOPK, local, cap_mid_density=True)
            >= _GROUPED_MIN_BLOCK_SIZE_M
        ]
        self.assertGreater(len(sizes), 10)
        for tokens in sizes:
            x, scores, lids = self._case(tokens, skew=tokens % 2 == 0)
            eager = self._outputs(x, scores, lids, True).clone()
            out = _replay(lambda: self._outputs(x, scores, lids, True))
            valid = lids.view(-1) >= 0
            with self.subTest(tokens=tokens):
                self.assertTrue(torch.equal(out[valid], eager[valid]))
            del out


if __name__ == "__main__":
    unittest.main()
