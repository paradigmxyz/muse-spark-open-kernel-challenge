"""Hopper split-K skinny GEMM against F.linear and the FP32 router reference."""

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import hopper_bf16_splitk as splitk

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="SM90 only",
)

# (N, K): MuseSpark TP8 qkv_gate, o, pooler/unpooler slices, and untuned shapes.
SHAPES = [(2304, 8192), (8192, 1024), (512, 8192), (1024, 4096), (1536, 2048), (4096, 512)]
TOKENS = [1, 3, 8, 16, 24, 32]


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", TOKENS)
def test_matches_f_linear(m, n, k):
    torch.manual_seed(m * 7 + n)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    assert splitk.use_hopper_bf16_splitk(m, n, k)
    ref = F.linear(x, w)
    for _ in range(3):  # tickets must be back at zero after every launch
        out = splitk.hopper_bf16_splitk_gemm(x, w)
        assert out.shape == ref.shape and out.dtype == torch.bfloat16
        assert _rel_err(out, ref) < 1e-2


def test_linear_dispatch_only_tuned_shapes():
    assert splitk.use_hopper_bf16_splitk_tuned(8, 2304, 8192)
    assert splitk.use_hopper_bf16_splitk_tuned(32, 512, 8192)
    assert not splitk.use_hopper_bf16_splitk_tuned(8, 1536, 2048)  # untuned: cuBLAS
    assert not splitk.use_hopper_bf16_splitk_tuned(64, 2304, 8192)  # above MAX_M


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("m", [9, 32, 128, 256])
def test_router_hilo_matches_fp32(m, transposed):
    torch.manual_seed(m)
    w = torch.randn(256, 8192, device="cuda") * 8192**-0.5
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    if transposed:  # MuseSpark1xRouter keeps the split weights as [hidden, experts]
        hi, lo = hi.t().contiguous().t(), lo.t().contiguous().t()
    x = torch.randn(m, 8192, device="cuda").to(torch.bfloat16)
    out = splitk.hopper_bf16_splitk_gemm(x, hi, w_lo=lo)
    ref = torch.mm(x.double(), w.double().t())
    assert out.dtype == torch.float32
    assert _rel_err(out, ref) < 1e-5


def test_cuda_graph_replay():
    m, n, k = 8, 2304, 8192
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        splitk.hopper_bf16_splitk_gemm(x, w)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = splitk.hopper_bf16_splitk_gemm(x, w)
    for seed in range(3):
        torch.manual_seed(seed)
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        assert _rel_err(out, F.linear(x, w)) < 1e-2
