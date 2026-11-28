"""BF16 grouped experts (SM90 DeepGEMM) vs FP64 experts rounded at stock's BF16 points."""

import pytest
import torch

from sglang.kernels.ops.moe.bf16_grouped_experts import grouped_experts
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import _grouped_gemm_supported
from sglang.test.kernels.muse_spark_sm90 import moe_reference, rel_l2, requires_sm90


@requires_sm90()
@pytest.mark.parametrize("E, H, T", [(8, 512, 300), (32, 4096, 1536)])
def test_grouped_experts(E, H, T):
    torch.manual_seed(0)
    with torch.device("cuda"):
        x = torch.randn(T, H).bfloat16()
        w13, w2 = (torch.randn(E, n, H).bfloat16() / H**0.5 for n in (2 * H, H))
        ids = torch.randint(-E, E, (T, 8)).clamp(-1, E // 2).int()
    assert _grouped_gemm_supported(w13)
    # -1 dead, E / 2 hot, above it unrouted. Left: one BF16 output rounding.
    ref = moe_reference(x, ids, w13, w2, bf16_at=("gate_up", "h"))
    live = ids >= 0
    assert rel_l2(grouped_experts(x, ids, w13, w2)[live], ref[live]) < 2**-8
