"""Where the Muse Spark NVFP4 experts use the grouped route GEMM (CPU only)."""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    _GROUPED_MIN_BLOCK_SIZE_M,
    _MARLIN_DENSE_MIN_ROUTES_PER_EXPERT,
    MuseSpark1xFp4Experts,
    _select_marlin_block_size_m,
    _use_dense_nvfp4_route_gemm,
    _use_grouped_nvfp4_route_gemm,
)
from sglang.test.test_utils import CustomTestCase

# Tokens, top-k and experts of a direct policy call below the dense bound.
_ARGS = (4096, 8, 256)
# (experts, local experts, top-k, hidden, intermediate)
_SHAPES = ((256, 32, 8, 4096, 4096), (128, 16, 8, 2048, 1024), (64, 64, 4, 1024, 512))
_MUSE = _SHAPES[0]
_PROBE = "sglang.kernels.ops.moe.marlin_nvfp4_grouped.grouped_moe_kernel_ready"


def _block(tokens, top_k, local):
    return _select_marlin_block_size_m(tokens, top_k, local, cap_mid_density=True)


def _kind(tokens, experts, local, top_k, hidden, inter, ready=True, dense_ready=True):
    """The route GEMM the layer's selection gives a local-only forward."""
    block = _block(tokens, top_k, local)
    kw = dict(sm_major=9, hidden_size=hidden, intermediate_size=inter)
    if dense_ready and _use_dense_nvfp4_route_gemm(tokens, top_k, experts, block, **kw):
        return "dense"
    if _use_grouped_nvfp4_route_gemm(
        tokens, top_k, experts, block, local_only=True, kernel_ready=ready
    ):
        return "grouped"
    return "marlin"


class TestGroupedRouteGemmPolicy(CustomTestCase):
    def test_threshold_block_ready_kernel_local_ids_and_bf16(self):
        def use(block, local_only=True, kernel_ready=True, **kw):
            return _use_grouped_nvfp4_route_gemm(
                *_ARGS, block, local_only=local_only, kernel_ready=kernel_ready, **kw
            )

        for block in (8, 16, 32, 48, 64):
            self.assertEqual(use(block), block >= _GROUPED_MIN_BLOCK_SIZE_M)
        for block in (48, 64):
            self.assertFalse(use(block, kernel_ready=False))
            self.assertFalse(use(block, local_only=False))
            self.assertFalse(use(block, activation_dtype=torch.float16))

    def test_batch_size_bands(self):
        # Small (decode and verify) batches stay on Marlin, dense batches stay
        # dense, and the grouped band is one contiguous range between them.
        for shape in _SHAPES:
            kinds = [_kind(t, *shape) for t in range(1, 8193)]
            with self.subTest(shape=shape[:3]):
                first = kinds.index("grouped") + 1
                last = len(kinds) - kinds[::-1].index("grouped")
                self.assertEqual(set(kinds[first - 1 : last]), {"grouped"})
                self.assertEqual(set(kinds[: first - 1]), {"marlin"})
                self.assertNotIn("grouped", kinds[last:])
                # The band starts where the occupancy choice reaches 48 rows.
                local, top_k = shape[1:3]
                self.assertGreaterEqual(
                    _block(first, top_k, local), _GROUPED_MIN_BLOCK_SIZE_M
                )
                self.assertLess(
                    _block(first - 1, top_k, local), _GROUPED_MIN_BLOCK_SIZE_M
                )

    def test_muse_ep8_band(self):
        # 256 experts on 8 ranks, top-8, H = I = 4096: grouped from 513 tokens
        # up to the dense path at 5,120.
        kinds = {t: _kind(t, *_MUSE) for t in range(1, 8193)}
        edges = [kinds[t] for t in (512, 513, 5119, 5120)]
        self.assertEqual(edges, ["marlin", "grouped", "grouped", "dense"])
        self.assertTrue(all(kinds[t] == "marlin" for t in range(1, 513)))
        unready = {_kind(t, *_MUSE, ready=False) for t in range(1, 5120)}
        self.assertEqual(unready, {"marlin"})

    def test_upper_bound_without_dense_kernels(self):
        # At and above the dense bound Marlin runs when the dense kernels are
        # not available, whatever the block.
        for dense_ready, expect in (
            (True, {5119: "grouped", 5120: "dense"}),
            (False, {5119: "grouped", 5120: "marlin", 8192: "marlin", 20480: "marlin"}),
        ):
            for tokens, kind in expect.items():
                with self.subTest(dense_ready=dense_ready, tokens=tokens):
                    self.assertEqual(
                        _kind(tokens, *_MUSE, dense_ready=dense_ready), kind
                    )
        for shape in _SHAPES:
            bound = -(-_MARLIN_DENSE_MIN_ROUTES_PER_EXPERT * shape[0] // shape[2])
            kinds = {
                _kind(t, *shape, dense_ready=False) for t in range(bound, bound + 4096)
            }
            with self.subTest(shape=shape[:3]):
                self.assertEqual(kinds, {"marlin"})


class TestEnableGroupedRouteGemm(CustomTestCase):
    def _layer(self, **overrides):
        layer = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
        torch.nn.Module.__init__(layer)
        empty, ones = torch.empty(0), torch.ones(32, dtype=torch.bfloat16)
        attrs = dict(
            hidden_size=4096,
            num_local_experts=32,
            intermediate_size_per_partition=4096,
            use_marlin=True,
            _sm_major=9,
            _expert_map=torch.zeros(256, dtype=torch.int32),
            params_dtype=torch.bfloat16,
            w13_weight=empty,
            w13_weight_scale=empty,
            w2_weight=empty,
            w2_weight_scale=empty,
            w13_weight_scale_2=ones,
            w2_weight_scale_2=ones,
        )
        attrs.update(overrides)
        for name, value in attrs.items():
            object.__setattr__(layer, name, value)
        return layer

    def _enable(self, layer, probe=None):
        probe = probe or mock.Mock(return_value=True)
        with mock.patch(_PROBE, probe):
            return layer.enable_grouped_route_gemm(), probe

    def _assert_keeps_marlin(self, layer, probe=None):
        ok, probe = self._enable(layer, probe)
        self.assertFalse(ok)
        self.assertFalse(layer._grouped_route_gemm_ready)
        return probe

    def test_default_probe_and_failed_probe(self):
        self.assertFalse(MuseSpark1xFp4Experts._grouped_route_gemm_ready)
        for ready in (True, False):
            layer = self._layer()
            ok, probe = self._enable(layer, mock.Mock(return_value=ready))
            self.assertEqual((ok, layer._grouped_route_gemm_ready), (ready, ready))
            probe.assert_called_once()

    def test_not_probed_outside_its_configuration(self):
        for overrides in (
            dict(use_marlin=False),
            dict(_sm_major=10),
            dict(_sm_major=8),
            dict(_expert_map=None),
            dict(params_dtype=torch.float16),
            dict(hidden_size=4096 + 64),
            dict(intermediate_size_per_partition=4096 + 32),
            dict(w13_weight_scale_2=torch.ones(32, dtype=torch.float16)),
            # More local experts than one grouped call takes.
            dict(num_local_experts=257),
            {},  # the switch off
        ):
            env = {"SGLANG_ENABLE_MUSE_SPARK_GROUPED_ROUTE_GEMM": "0"}
            with self.subTest(overrides=str(overrides)[:40]):
                with mock.patch.dict("os.environ", {} if overrides else env):
                    probe = self._assert_keeps_marlin(self._layer(**overrides))
                probe.assert_not_called()

    def test_unexpected_layout_keeps_marlin(self):
        # A missing or wrongly typed attribute, or a failing build, never raises.
        for name, value in (
            ("w13_weight_scale_2", None),
            ("w2_weight_scale_2", 1.0),
            ("w13_weight", None),
        ):
            with self.subTest(name=name):
                layer = self._layer()
                object.__setattr__(layer, name, value)
                self._assert_keeps_marlin(layer).assert_not_called()
        layer = self._layer()
        del layer.w2_weight_scale_2
        self._assert_keeps_marlin(layer).assert_not_called()
        failing = mock.Mock(side_effect=RuntimeError("no device"))
        self._assert_keeps_marlin(self._layer(), failing)

    def test_called_by_the_marlin_weight_processing(self):
        from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
            MuseSparkNvFp4FusedMoEMethod,
        )

        layer = mock.Mock()
        layer._parameters = {}
        method = MuseSparkNvFp4FusedMoEMethod.__new__(MuseSparkNvFp4FusedMoEMethod)
        with mock.patch.object(
            MuseSparkNvFp4FusedMoEMethod.__mro__[1],
            "process_weights_after_loading",
            lambda self, layer: "processed",
        ):
            self.assertEqual(method._process_weights_for_marlin(layer), "processed")
        layer.enable_grouped_route_gemm.assert_called_once_with()


class TestGroupedShapeSupported(CustomTestCase):
    def test_shape_and_expert_limits(self):
        from sglang.kernels.ops.moe.marlin_nvfp4_grouped import (
            GROUPED_MAX_EXPERTS,
            grouped_shape_supported,
        )

        self.assertTrue(grouped_shape_supported(8192, 4096, 32))
        self.assertTrue(grouped_shape_supported(4096, 4096, GROUPED_MAX_EXPERTS))
        self.assertFalse(grouped_shape_supported(4096, 4096, GROUPED_MAX_EXPERTS + 1))
        self.assertFalse(grouped_shape_supported(4096 + 64, 4096, 32))
        self.assertFalse(grouped_shape_supported(4096, 4096 + 32, 32))


if __name__ == "__main__":
    unittest.main()
