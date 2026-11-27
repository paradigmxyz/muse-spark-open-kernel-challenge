"""The dense route GEMM gives the same bits whether it aligns over every global expert
or only the slots it reads (other ranks' routes are -1); only dense forwards change."""

import unittest
from unittest import mock

import torch

from sglang.test import test_marlin_nvfp4_route_gemm_gpu as _route
from sglang.test.test_utils import CustomTestCase

# A module attribute, so that unittest does not collect (and rerun) its tests here.
_HOPPER, _Layer = _route._HOPPER, _route.TestMuseExpertsGroupedRouteGemmGpu


@unittest.skipUnless(_HOPPER, "needs an SM90 GPU")
class TestDenseLocalAlignGpu(CustomTestCase):
    NUM_EXPERTS, EP, H, I, TOPK, LOCAL = _Layer.NUM_EXPERTS, _Layer.EP, _Layer.H, _Layer.I, _Layer.TOPK, _Layer.LOCAL

    def test_same_bits(self):
        from sglang.kernels.ops.moe.marlin_nvfp4_dense import nvfp4_marlin_dense_moe_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

        dev, slots, tokens, top_k, n, k = "cuda", 34, 1500, 8, 512, 256
        g = torch.Generator(device=dev).manual_seed(0)
        w = (torch.randn((slots, n, k), generator=g, device=dev) / 16).bfloat16()
        scale = (torch.rand(slots, generator=g, device=dev) + 0.5).bfloat16()
        x = torch.randn((tokens, k), generator=g, device=dev).bfloat16()
        ids = torch.randint(0, 256, (tokens, top_k), generator=g, device=dev)
        # Each route local or another rank's; then the same without replica routes.
        for top in (slots, slots - 2):
            routes = torch.where(ids < top, ids, -1).int()
            ok = routes.view(-1) >= 0
            outs = []
            for experts, local, tail in ((256, False, 0), (slots, True, 0), (slots, True, 2)):
                al = moe_align_block_size(routes, 128, experts, ignore_invalid_expert=local)
                c = torch.zeros((tokens * top_k, n), dtype=torch.bfloat16, device=dev)
                nvfp4_marlin_dense_moe_gemm(
                    x, c, torch.empty((slots, 1), dtype=torch.uint8, device=dev), None,
                    torch.empty((slots, k // 16), dtype=torch.uint8, device=dev), scale,
                    None, None, None, None, *al, None, moe_block_size=128, top_k=top_k,
                    mul_topk_weights=False, is_ep=True, size_m=tokens, size_n=n, size_k=k,
                    dequantized=w, tail_experts=tail,
                )
                outs.append(c[ok])
            with self.subTest(replica_routes=top == slots):
                self.assertTrue(torch.equal(outs[0], outs[1]))
                self.assertTrue(torch.equal(outs[0], outs[2]))

    def test_aligner_count_only_in_dense_forwards(self):
        from sglang.srt.layers.moe import fused_moe_triton

        _Layer.setUpClass.__func__(self.__class__)
        ex, local = self.ex, _Layer.NUM_EXPERTS // _Layer.EP
        calls = []
        real = fused_moe_triton.moe_align_block_size

        def spy(ids, block, experts, **kw):
            calls.append((block, experts, kw.get("ignore_invalid_expert", False)))
            return real(ids, block, experts, **kw)

        with mock.patch.object(fused_moe_triton, "moe_align_block_size", spy):
            for tokens in (1024, 5120):
                x, scores, lids = _Layer._case(self, tokens, skew=False)
                gids = torch.where(lids >= 0, lids, local)  # global ids, mapped by the layer
                ex._marlin_expert_outputs(x, scores, gids)
        self.assertEqual(calls[0][1:], (_Layer.NUM_EXPERTS, False))  # below the gate: as before
        self.assertEqual(calls[1], (128, local, True))  # dense: the slots it reads


if __name__ == "__main__":
    unittest.main()
