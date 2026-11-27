"""Two-rank SP collectives versus NCCL: bitwise gather, routing and transient taps.
Push combine's FP32 weighted sum is checked against FP64."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.communication.sp_one_shot import pull_rows
from sglang.kernels.ops.moe import muse_spark_post_expert_finalize_triton as finalize
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.layernorm_sp import _AsyncTPWorkspace
from sglang.srt.layers.moe import nvfp4_w4a16_sm90
from sglang.srt.layers.moe.sp_peer_gather import RoutingExchange, SpPeerRows
from sglang.srt.layers.moe.sp_push_combine import SpPushCombine
from sglang.test.kernels.muse_spark_sm90 import (
    all_gather,
    rel_l2,
    requires_sm90,
    run_on_ranks,
)

H, K = 8192, 1024


def check_one_shot(group, rows):
    ws = _AsyncTPWorkspace(group.device_group, 4096, H, torch.bfloat16)
    w, r = ws.world_size, ws.rank
    torch.manual_seed(r)
    x = torch.randn(w * rows, H, device="cuda").bfloat16()
    ws.buffer[: w * rows * K].copy_(x[:, :K].flatten())
    ws.handle.barrier(channel=0)
    out = pull_rows(ws, x.new_zeros(rows, w * K), r * rows * K)
    # NCCL after the pull: no peer still reads this rank's buffer below.
    ref = all_gather(x, group).unflatten(1, (w, rows))  # [rank, block, row, col]
    # Column block s = rank s's block r (o_proj head -> token).
    assert torch.equal(out, ref[:, r, :, :K].transpose(0, 1).flatten(1))
    assert torch.equal(ws.one_shot_all_gather(x[:rows])[0], ref[:, 0].flatten(0, 1))
    # Block r of every rank, summed: two FP32 terms, so any order is exact.
    out = ws.one_shot_reduce_scatter(x)
    assert torch.equal(out, ref[:, r].float().sum(0).bfloat16())


@requires_sm90(gpus=2)
@pytest.mark.parametrize("rows", [128, 512])
def test_one_shot(rows):
    run_on_ranks(check_one_shot, rows)


E, TOP_K, H_MOE = 32, 8, 4096


def check_peer_gather(group, rows, pushed):
    peers = SpPeerRows(group.device_group, 4096, 1, H_MOE, torch.bfloat16)
    peers.routing = RoutingExchange(group.device_group, 4096, TOP_K)
    torch.manual_seed(peers.rank)
    ids = torch.randint(0, E, (rows, TOP_K), dtype=torch.int32, device="cuda")
    scores = torch.rand(rows, TOP_K, device="cuda")
    x = torch.randn(rows, H_MOE, device="cuda").bfloat16()
    assert peers.routing.applies(ids) == pushed
    routing = peers.all_gather_routing(group, ids, scores, layer_idx=1)
    for out, part in zip(routing, (ids, scores)):
        assert torch.equal(out, all_gather(part, group).flatten(0, 1))
    expert_map = torch.arange(E, dtype=torch.int32, device="cuda")
    experts = SimpleNamespace(
        num_local_experts=E, _expert_map=expert_map, use_marlin=True, w13_sm90_codes=x
    )
    assert peers.applies(x, *routing, experts)
    routes, _ = peers.sorted_rows(x, routing[0], experts, None, torch.cuda.Stream())
    # The gate/up GEMM's pull reads token t at row t % rows of rank t // rows.
    staged = [
        peers.handle.get_buffer(s, x.shape, x.dtype) for s in range(peers.world_size)
    ]
    staged = torch.cat(staged)  # read before the NCCL below lets a peer free it
    assert routes[-1][1] == rows
    assert torch.equal(staged, all_gather(x, group).flatten(0, 1))


@requires_sm90(gpus=2)
@pytest.mark.parametrize("rows, pushed", [(768, False), (1024, True)])
def test_peer_gather(rows, pushed):
    run_on_ranks(check_peer_gather, rows, pushed)


def _weighted_sum(routes, scores, post_expert_norm, all_routes):
    return finalize.fused_post_expert_norm_weighted_sum(
        routes, scores, apply_norm=False, prefetch_rows=all_routes
    )


def check_push_combine(group, rows, top_k):
    w, r = group.world_size, group.rank_in_group
    combine = SpPushCombine(group.device_group, 4096, top_k, 4096, torch.bfloat16)
    torch.manual_seed(0)
    y = torch.randn(w, rows * top_k, 4096, device="cuda").bfloat16()
    scores = torch.rand(w, rows, top_k, device="cuda")
    peer = (r + 1) % w

    def push(*args, **kwargs):
        combine.handle.get_buffer(peer, y[peer].shape, y.dtype).copy_(y[peer])

    experts = SimpleNamespace(
        w13_sm90_codes=y, post_expert_norm=None, post_norm_weighted_sum=_weighted_sum
    )
    assert combine.applies(experts, y[r, :rows])
    # Without the GEMM only topk_ids' shape is read.
    with mock.patch.object(nvfp4_w4a16_sm90, "expert_outputs", push):
        out = combine.experts_and_combine(experts, scores.flatten(0, 1), scores[r])
    ref = (y[r].unflatten(0, (rows, top_k)).double() * scores[r, ..., None]).sum(1)
    # One BF16 rounding of the FP32 sum: as close as rounding the exact sum (1% slack).
    assert rel_l2(out, ref) <= 1.01 * rel_l2(ref.bfloat16(), ref)


@requires_sm90(gpus=2)
@pytest.mark.parametrize("rows, top_k", [(32, 2), (1024, 8)])
def test_push_combine(rows, top_k):
    run_on_ranks(check_push_combine, rows, top_k)


CHUNK, WIDTH, TAPS = 4096, 256, 5


def check_exit_gather(group, num_tokens):
    layernorm_sp.get_parallel = lambda: SimpleNamespace(tp_group=group)
    layernorm_sp.max_prefill_buffer_tokens = lambda: CHUNK
    rows = -(-num_tokens // group.world_size)
    torch.manual_seed(group.rank_in_group)
    shards = [torch.randn(rows, WIDTH, device="cuda").bfloat16() for _ in range(TAPS)]
    ref = layernorm_sp.sp_exit_gather(torch.cat(shards, dim=-1), num_tokens)
    for transient in (False, True):
        out = layernorm_sp.sp_exit_gather_packed(shards, num_tokens, transient)
        assert torch.equal(out, ref)
        capacity = CHUNK if transient else rows * group.world_size
        assert out.untyped_storage().nbytes() == capacity * TAPS * WIDTH * 2


@requires_sm90(gpus=2)
@pytest.mark.parametrize("num_tokens", [1000, 3001, CHUNK])
def test_exit_gather(num_tokens):
    run_on_ranks(check_exit_gather, num_tokens)


def check_gather_matmul(group):
    ws = _AsyncTPWorkspace(group.device_group, 4096, H, torch.bfloat16)
    torch.manual_seed(group.rank_in_group)
    weight = torch.randn(256, H, device="cuda").bfloat16()
    for rows in (65, 256):
        x = torch.randn(rows, H, device="cuda").bfloat16()
        ref = all_gather(x, group).flatten(0, 1).float() @ weight.float().T
        got = ws.all_gather_matmul(x, weight)
        assert rel_l2(got, ref) < 2**-8
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = ws.all_gather_matmul(x, weight)
        torch.cuda.current_stream().wait_stream(stream)
        for _ in range(30):
            graph.replay()
            assert torch.equal(out, got)


@requires_sm90(gpus=2)
def test_gather_matmul():
    run_on_ranks(check_gather_matmul)
