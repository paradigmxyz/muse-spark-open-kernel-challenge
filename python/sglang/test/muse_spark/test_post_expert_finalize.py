"""Post-expert finalize (Triton): PDL/prefetch bitwise; within 1 ulp of stock's torch path."""

import pytest
import torch

from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum as finalize,
)
from sglang.test.kernels.muse_spark_sm90 import requires_sm90


@requires_sm90()
@pytest.mark.parametrize(
    "t, pdl, prefetch", [(1, True, False), (31, False, True), (2048, False, True)]
)
def test_matches_stock(t, pdl, prefetch):
    torch.manual_seed(t)
    x = torch.randn(t, 8, 4096, device="cuda").bfloat16()
    scores = torch.rand(t, 8, device="cuda")
    w = torch.rand_like(x[0, 0]) + 0.5
    out = finalize(x, scores, w, pdl=pdl, prefetch_rows=prefetch)
    assert torch.equal(out, finalize(x, scores, w))
    # Stock's torch path for T < 32 (deleted; weight first): FP32, one rounding.
    y = x.float() * w.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
    stock = (y * scores[..., None]).sum(1).bfloat16()
    torch.testing.assert_close(out, stock, rtol=2**-7, atol=1e-5)  # order only
