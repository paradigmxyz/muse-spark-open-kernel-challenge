"""Split-BF16 router logits (Triton) vs stock's torch.mm pair: summation order only."""

import pytest
import torch

from sglang.kernels.ops.gemm.muse_spark_router_logits_triton import (
    SPLIT2_MAX_TOKENS,
    router_logits_split2,
    router_logits_split2_supported,
)
from sglang.test.kernels.muse_spark_sm90 import rel_l2, requires_sm90


def _router_inputs(t, k, e, seed):
    torch.manual_seed(seed)
    w = torch.nn.functional.normalize(torch.randn(e, k, device="cuda"), dim=1).t()
    hi = w.bfloat16()
    lo = (w - hi.float()).bfloat16()
    return torch.randn(t, k, device="cuda").bfloat16(), hi.contiguous(), lo.contiguous()


def _stock(x, hi, lo):
    out = torch.mm(x, hi, out_dtype=torch.float32)
    out += torch.mm(x, lo, out_dtype=torch.float32)
    return out


@requires_sm90()
@pytest.mark.parametrize(
    "t, k, e, pdl",
    [
        (9, 4096, 64, False),
        (32, 8192, 256, True),
        (72, 8192, 256, True),
        (224, 8192, 256, False),
    ],
)
def test_split2_error_within_stock(t, k, e, pdl):
    x, hi, lo = _router_inputs(t, k, e, seed=t)
    assert router_logits_split2_supported(x, hi, lo)
    out = router_logits_split2(x, hi, lo, pdl=pdl)
    ref = x.double() @ (hi.double() + lo.double())
    # hi and lo share one accumulator: up to 2x the roundings of stock's hi GEMM.
    assert rel_l2(out, ref) <= 1.5 * rel_l2(_stock(x, hi, lo), ref)
    for _ in range(30):  # fixed split order: bitwise repeatable
        assert torch.equal(router_logits_split2(x, hi, lo, pdl=pdl), out)


@requires_sm90()
@pytest.mark.parametrize("t", [40, 128, 256])
def test_split2_topk_matches_stock(t):
    rows = flips = 0
    for seed in range(8):
        x, hi, lo = _router_inputs(t, 8192, 256, seed=seed)
        out = router_logits_split2(x, hi, lo)
        ids = out.topk(8, dim=1).indices.sort(dim=1).values
        stock_ids = _stock(x, hi, lo).topk(8, dim=1).indices.sort(dim=1).values
        flips += int((ids != stock_ids).any(dim=1).sum())
        rows += t
    assert flips * 1000 <= rows  # near-ties only: at most 1 row in 1,000


@requires_sm90()
def test_split2_falls_back_above_max_tokens():
    x, hi, lo = _router_inputs(SPLIT2_MAX_TOKENS + 1, 8192, 256, seed=0)
    assert router_logits_split2_supported(x[:SPLIT2_MAX_TOKENS], hi, lo)
    assert not router_logits_split2_supported(x, hi, lo)
