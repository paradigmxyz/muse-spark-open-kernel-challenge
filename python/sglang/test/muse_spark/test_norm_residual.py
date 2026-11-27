"""norm_residual JIT slot sums (S partial branches) vs the one-CTA kernel on their sum: bitwise."""

import pytest
import torch

from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    fused_norm_residual,
)
from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
from sglang.test.kernels.muse_spark_sm90 import requires_sm90


@requires_sm90()
@pytest.mark.parametrize("slots, m", [(3, 1), (5, 7), (8, 2048)])
def test_matches_one_cta_kernel(slots, m):
    torch.manual_seed(m)
    stream = torch.randn(m, 8192, device="cuda")
    w = torch.rand(4, 8192, device="cuda")
    args = (1e-5, 1e-6, False, *w[:2].bfloat16(), *w[2:], True)
    # Eighths: exact sums of squares; cancelling large slots expose the sum order.
    parts = torch.randint(-16, 17, (slots, m, 8192), device="cuda").bfloat16() / 8
    parts[0] *= 2**24
    parts[-1] = -parts[0]
    out = fused_norm_residual(parts, stream, *args)
    ref = fused_norm_residual(parts.sum(0), stream, *args, cluster_size=1)
    for x, y in zip(out, ref):
        assert torch.equal(x, y)


@requires_sm90()
def test_flashinfer_rmsnorm_matches_stock():
    torch.manual_seed(0)
    norm = MuseSpark1xRMSNorm(8192).cuda().bfloat16()
    w = norm.weight.data.normal_()
    x = torch.randn(300, 8192, device="cuda").bfloat16()
    assert norm._flashinfer_rmsnorm(x, w) is not None
    out = norm(x)
    stock = torch.rms_norm(x, (8192,), w, 1e-6)
    torch.testing.assert_close(out, stock, rtol=2**-7, atol=1e-5)  # order only
    assert torch.equal(norm(x, out=torch.empty_like(x)), out)
