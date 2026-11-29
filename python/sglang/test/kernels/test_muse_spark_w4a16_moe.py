"""Muse Spark W4A16 routed experts (kernels/ops/moe/muse_spark_w4a16.py) on SM90: against
the FP32 reference, including multi-chunk batches, and CUDA-graph replay with capture-time
routing different from the replayed routing."""

import pytest
import torch

from sglang.kernels.ops.moe import muse_spark_w4a16 as w4a16
from sglang.kernels.ops.moe import muse_spark_w4a16_prefill as prefill

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SM90 only",
)

E, H, I, TOPK, N_EXPERTS = w4a16.NLOC, w4a16.H, w4a16.I, w4a16.TOPK, 256


def _weights(seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def scales(rows, cols):
        return (1 + 7 * torch.rand((E, rows, cols), generator=g, device="cuda")).to(torch.float8_e4m3fn)

    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, device="cuda", dtype=torch.uint8)
    w13_gs = 1e-3 * (1 + torch.rand((E, 2), generator=g, device="cuda"))
    w2_gs = 1e-3 * (1 + torch.rand(E, generator=g, device="cuda"))
    return w13, scales(2 * I, H // 16), w13_gs, w2, scales(H, I // 16), w2_gs


def _inputs(m, seed, local_start):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, H), generator=g, device="cuda").to(torch.bfloat16)
    ids = torch.rand((m, N_EXPERTS), generator=g, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32)
    # Route a quarter of the slots to this rank's first experts so every size has local work.
    ids[:, ::4] = local_start + ids[:, ::4] % 3
    tw = torch.softmax(torch.randn((m, TOPK), generator=g, device="cuda"), -1)
    return x, ids, tw


@pytest.fixture(scope="module")
def layer():
    weights = _weights()
    return w4a16.W4A16Experts(*weights), weights


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("weight_first", [True, False])
@pytest.mark.parametrize(
    "m", [1, 8, 33, 256, 1280, 2 * w4a16.max_chunk_tokens() + 5, prefill.MIN_TOKENS, 2 * prefill.CHUNK_TOKENS + 40]
)
def test_against_fp32_reference(layer, m, weight_first):
    experts, weights = layer
    local_start = 64
    x, ids, tw = _inputs(m, seed=m, local_start=local_start)
    norm_w = (1 + 0.1 * torch.randn(H, device="cuda")).to(torch.bfloat16)
    got = experts.forward(x, ids, tw, norm_w, 1e-8, weight_first, local_start)
    hit = sorted({int(e) - local_start for e in ids.unique().tolist() if 0 <= int(e) - local_start < E})
    ref = w4a16.reference_forward(*weights, x, ids, tw, norm_w, 1e-8, weight_first, local_start, hit)
    assert torch.isfinite(got).all()
    assert _rel(got, ref) < 1.5e-2


def test_cuda_graph_replay_matches_eager(layer):
    experts, _ = layer
    norm_w = torch.ones(H, device="cuda", dtype=torch.bfloat16)
    for m in (8, 256, w4a16.max_chunk_tokens() + 16):
        x, ids, tw = _inputs(m, seed=1, local_start=0)
        eager = experts.forward(x, ids, tw, norm_w, 1e-8, True, 0)
        # Capture with degenerate routing (every token on the same local experts).
        cap_ids = torch.arange(TOPK, device="cuda", dtype=torch.int32).expand(m, TOPK).contiguous()
        s_x, s_ids, s_tw = torch.zeros_like(x), cap_ids.clone(), torch.full_like(tw, 1.0 / TOPK)
        g = torch.cuda.CUDAGraph()
        experts.forward(s_x, s_ids, s_tw, norm_w, 1e-8, True, 0)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            out = experts.forward(s_x, s_ids, s_tw, norm_w, 1e-8, True, 0)
        s_x.copy_(x), s_ids.copy_(ids), s_tw.copy_(tw)
        g.replay()
        torch.cuda.synchronize()
        # Not bitwise: the per-route sums of squares are accumulated with float atomics.
        assert torch.isfinite(out).all()
        assert _rel(out, eager) < 1e-3


@pytest.mark.parametrize("weight_first", [True, False])
def test_prefill_path_graph_replay(layer, weight_first):
    """The large-batch path under CUDA-graph replay, captured with different routing."""
    experts, _ = layer
    local_start, m = 64, prefill.MIN_TOKENS + 512
    norm_w = (1 + 0.1 * torch.randn(H, device="cuda")).to(torch.bfloat16)
    x, ids, tw = _inputs(m, seed=1, local_start=local_start)
    x2, ids2, tw2 = _inputs(m, seed=2, local_start=local_start)
    eager = experts.forward(x2, ids2, tw2, norm_w, 1e-8, weight_first, local_start)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        experts.forward(x, ids, tw, norm_w, 1e-8, weight_first, local_start)  # warm up / compile
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = experts.forward(x, ids, tw, norm_w, 1e-8, weight_first, local_start)
    x.copy_(x2), ids.copy_(ids2), tw.copy_(tw2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert _rel(out, eager) < 1e-3
