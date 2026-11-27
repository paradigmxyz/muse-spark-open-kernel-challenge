"""Muse Spark per-layer glue against the stock ops it replaces.

- MuseSpark1xRMSNorm on CUDA runs the JIT RMSNorm kernel; it must match F.rms_norm
  (same FP32 math, only the sum-of-squares reduction order differs: <= 1 bf16 ulp).
"""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("hidden", [4096, 8192])
@pytest.mark.parametrize("num_tokens", [1, 8, 33, 256, 1280])
def test_rmsnorm_matches_stock(hidden, num_tokens):
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    torch.manual_seed(hidden + num_tokens)
    with torch.device("cuda"):
        norm = MuseSpark1xRMSNorm(hidden, eps=1e-5, zero_centered_gamma=True)
    norm.weight.data = (0.1 * torch.randn(hidden, device="cuda")).to(torch.bfloat16)
    norm.precompute_effective_weight()
    x = (3 * torch.randn(num_tokens, hidden, device="cuda")).to(torch.bfloat16)
    got = norm(x)
    ref = F.rms_norm(x, (hidden,), norm._get_effective_weight(), norm.eps)
    assert got.dtype == ref.dtype and got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=2**-7, atol=1e-6)
    assert (got != ref).float().mean().item() < 0.01

