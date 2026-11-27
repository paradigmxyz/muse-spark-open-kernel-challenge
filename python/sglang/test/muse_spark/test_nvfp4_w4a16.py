"""SM90 NVFP4 W4A16 MoE GEMMs (ring, fused, grouped) vs FP64 on the dequantized experts."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe import nvfp4_w4a16_sm90 as sm90
from sglang.test.kernels import muse_spark_sm90 as fx

E, TOP_K, H = 32, 8, 4096


@fx.requires_sm90()
@pytest.mark.parametrize("tokens", [5, 45, 65, 1600, 2048])
def test_expert_outputs(tokens, monkeypatch):
    monkeypatch.setattr(sm90, "_pdl_max_tokens", lambda: 0)
    torch.manual_seed(0)
    ids = torch.rand(tokens, E - 1).argsort(1)[:, :TOP_K].int().cuda()
    x = torch.randn(tokens, H, device="cuda").bfloat16()
    params, (w13, w2) = fx.nvfp4_experts(tuple(range(E)))
    layer = SimpleNamespace(num_local_experts=E, _expert_map=None, **params)
    scales = params["w13_sm90_global_scale"], params["w2_sm90_global_scale"]
    ref = fx.moe_reference(x, ids, w13, w2, scales)
    # h and the output round to BF16 once each (stock Marlin rounds more often).
    assert fx.rel_l2(sm90.expert_outputs(layer, x, ids)[0], ref) < 2**-8
