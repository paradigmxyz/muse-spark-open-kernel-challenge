"""Muse Spark's NVFP4 experts on the WGS kernel (SM90 only; skipped elsewhere).

Two contracts: a layer the kernel takes gives the Marlin fallback's answer at every launch size the plan picks (b4, main's
two instances, big, and several launches), and a layer it does not take stays on Marlin, untouched.

It sits under test/kernels because this change touches python/sglang only; upstream it belongs with the registered Muse Spark
kernel tests (test/registered/kernels/ops/muse_spark, register_cuda_ci).
"""

import unittest
from unittest import mock

import torch

from sglang.srt.layers import muse_spark_wgs_moe
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.test.test_utils import CustomTestCase

HD = 4096
NUM_EXPERTS = 256
LOCAL = 32
# measured on random NVFP4 weights against Marlin: rel L2 1.3e-4 to 2.1e-4 (the kernel keeps FP32 global scales and
# one bf16 rounding of the SwiGLU output where Marlin rounds more); the bar leaves room above that, not an order
TOLERANCE = 1e-3
TOKENS = (1, 8, 32, 33, 384, 385, 3072, 4096)


def _sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _layer(top_k: int = 8, seed: int = 0) -> MuseSpark1xFp4Experts:
    """A layer at Muse Spark's shapes with random NVFP4 weights: E2M1 codes, block scales of 0x30..0x3F (the PRMT-exact range), global scales 0.01."""
    quant_config = ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16)
    layer = MuseSpark1xFp4Experts(
        num_experts=NUM_EXPERTS,
        num_local_experts=LOCAL,
        local_expert_offset=0,
        hidden_size=HD,
        intermediate_size=HD,
        top_k=top_k,
        quant_config=quant_config,
    ).cuda()
    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for name in ("gate_up_proj", "down_proj"):
            p = getattr(layer, name)
            p.copy_(torch.randint(0, 256, p.shape, dtype=torch.uint8, device="cuda", generator=g))
        for name in ("gate_up_proj_weight_scale", "down_proj_weight_scale"):
            p = getattr(layer, name)
            bytes_ = torch.randint(0x30, 0x40, p.shape, dtype=torch.uint8, device="cuda", generator=g)
            p.copy_(bytes_.view(torch.float8_e4m3fn))
        for name in ("gate_up_proj_weight_scale_2", "down_proj_weight_scale_2"):
            getattr(layer, name).fill_(0.01)
        for name in ("gate_up_proj_input_scale", "down_proj_input_scale"):
            getattr(layer, name).fill_(1.0)
    layer.post_expert_norm = MuseSpark1xRMSNormWithInputScale(HD, eps=muse_spark_wgs_moe.NORM_EPS).cuda()
    return layer


def _inputs(tokens: int, top_k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, HD, device="cuda", generator=g).to(torch.bfloat16)
    # ids from 64 experts, so about half of every token's routes are this rank's
    ids = torch.randint(0, 2 * LOCAL, (tokens, top_k), device="cuda", generator=g)
    scores = torch.softmax(torch.randn(tokens, top_k, device="cuda", generator=g), dim=-1)
    return x, scores, ids


@unittest.skipUnless(_sm90(), "the WGS kernel is SM90 code")
class TestMuseSparkWgsMoe(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.wgs = _layer()
        cls.wgs.quant_method.process_weights_after_loading(cls.wgs)
        cls.marlin = _layer()
        with mock.patch.object(muse_spark_wgs_moe, "supported", return_value=False):
            cls.marlin.quant_method.process_weights_after_loading(cls.marlin)

    def test_layer_runs_on_wgs(self):
        self.assertIsNotNone(self.wgs.wgs_weights)
        self.assertIsNone(self.marlin.wgs_weights)
        self.assertEqual(dict(self.wgs.named_parameters()).keys(), {"gate_up_proj_input_scale", "down_proj_input_scale"})
        self.assertTrue({"wgs_wA", "wgs_wB", "wgs_gsA", "wgs_gsB", "wgs_normw"} <= set(dict(self.wgs.named_buffers())))

    def test_forward_agrees_with_marlin(self):
        norm = self.wgs.post_expert_norm
        for tokens in TOKENS:
            x, scores, ids = _inputs(tokens, self.wgs.top_k, seed=tokens)
            with torch.no_grad():
                got = self.wgs.forward(x, scores, ids, norm)
                ref = self.marlin.forward(x, scores, ids, norm)
            rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
            self.assertLess(rel.item(), TOLERANCE, f"T={tokens}: rel L2 {rel.item():.3e}")

    def test_unsupported_shapes_stay_on_marlin(self):
        layer = _layer(top_k=4)
        layer.quant_method.process_weights_after_loading(layer)
        self.assertIsNone(layer.wgs_weights)
        self.assertTrue(layer.use_marlin)
        x, scores, ids = _inputs(16, 4, seed=1)
        with torch.no_grad():
            out = layer.forward(x, scores, ids, layer.post_expert_norm)
        self.assertEqual(tuple(out.shape), (16, HD))
        self.assertTrue(torch.isfinite(out.float()).all())


class TestMuseSparkWgsLayout(CustomTestCase):
    """The stored layout against a mirror of the kernel's dq4, on CPU."""

    def test_each_mask_decodes_to_one_bit(self):
        for (R, up, b), word in muse_spark_wgs_moe._stored_bits().items():
            want = [0, 0, 0, 0]
            want[R] = 1 << (muse_spark_wgs_moe._OUT_BIT[b] + 16 * up)
            self.assertEqual(list(muse_spark_wgs_moe._dq4_regs(word)), want, (R, up, b))

    def test_dq4_mirror_is_the_kernel_formula(self):
        q = 0x9E3779B9
        s = ((q << 8) | (q >> 24)) & 0xFFFFFFFF
        m = 0x81C081C0
        want = (q & m, (s * 16) & m, (s ^ (q * 4)) & m, (s ^ ((q * 64) & 0xFFFFFFFF)) & m)
        self.assertEqual(muse_spark_wgs_moe._dq4_regs(q), want)


if __name__ == "__main__":
    unittest.main()
