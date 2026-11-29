"""Muse Spark fused decode/verify attention against the stock ops: FusedQKNorm with its FP8
K/V store, attention in fp32 over the paged cache, and FusedRMSNormGate.

Run: python -m pytest python/sglang/test/kernels/muse_spark_decode_attention.py
"""

import pytest
import torch

from sglang.kernels.ops.attention.muse_spark_decode_attention import (
    muse_spark_decode_attention,
)
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

_HQ, _HKV, _D, _EPS = 16, 2, 64, 1e-5
_SCALE = _D**-0.5 * 5.4730064863875
_FP8 = torch.float8_e4m3fn


def _cos_sin_cache(max_pos):
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, _D, 2, device="cuda") / _D))
    freqs = torch.outer(torch.arange(max_pos, device="cuda").float(), inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def _make_batch(batch, q_len, ctx, pad_last):
    """Scattered page-size-1 cache of unit-RMS keys; the last request optionally a
    CUDA-graph padding row (table row 0, out_cache_loc 0)."""
    g = torch.Generator(device="cuda").manual_seed(batch * 131 + q_len)
    past = (ctx * (0.5 + 0.5 * torch.rand(batch, generator=g, device="cuda"))).long()
    slots = int((past + q_len).sum()) + 1
    perm = 1 + torch.randperm(slots - 1, generator=g, device="cuda")
    table = torch.zeros(batch, ctx + q_len + 8, dtype=torch.int32, device="cuda")
    at = 0
    for b in range(batch):
        n = int(past[b]) + q_len
        table[b, :n] = perm[at : at + n].int()
        at += n
    u = torch.randn(_HKV, _D, generator=g, device="cuda")
    keys = 0.7 * u + 0.7 * torch.randn(slots, _HKV, _D, generator=g, device="cuda")
    vals = 0.3 * u + torch.randn(slots, _HKV, _D, generator=g, device="cuda")
    k_cache = keys.reshape(slots, -1).to(_FP8)
    v_cache = vals.reshape(slots, -1).to(_FP8)
    width = (2 * _HQ + 2 * _HKV) * _D
    qkv = (2 * torch.randn(batch * q_len, width, generator=g, device="cuda")).bfloat16()
    positions = (past[:, None] + torch.arange(q_len, device="cuda")).reshape(-1)
    loc = torch.gather(table.long(), 1, positions.view(batch, q_len)).reshape(-1)
    seqlens = (past + q_len).int()
    if pad_last:
        table[-1] = 0
        loc[-q_len:] = 0
        seqlens[-1] = 1 + q_len
        positions[-q_len:] = 1 + torch.arange(q_len, device="cuda")
    return qkv, positions, k_cache, v_cache, loc, table, seqlens


def _stock(qkv, positions, cos_sin, k_cache, v_cache, loc, table, seqlens, q_len, window):
    norm = FusedQKNorm(head_dim=_D, num_q_heads=_HQ, num_kv_heads=_HKV, eps=_EPS)
    rope = (positions, cos_sin) if cos_sin is not None else ()
    q, _ = norm(qkv, *rope, kv_store=(k_cache, v_cache, loc))
    batch = seqlens.shape[0]
    q = q.float().view(batch, q_len, _HKV, _HQ // _HKV, _D)
    out = torch.empty_like(q)
    for b in range(batch):
        n = int(seqlens[b])
        rows = table[b, :n].long()
        keys = k_cache[rows].float().view(n, _HKV, _D)
        vals = v_cache[rows].float().view(n, _HKV, _D)
        for j in range(q_len):
            p = n - q_len + j
            lo = max(0, p - window + 1) if window else 0
            att = torch.einsum("hgd,thd->hgt", q[b, j], keys[lo : p + 1]) * _SCALE
            out[b, j] = torch.einsum("hgt,thd->hgd", att.softmax(-1), vals[lo : p + 1])
    gate_op = FusedRMSNormGate(
        MuseSpark1xRMSNorm(_D, eps=_EPS, has_weight=False), True, _D
    )
    gate = qkv[:, (_HQ + 2 * _HKV) * _D :]
    return gate_op(out.reshape(-1, _HQ * _D).bfloat16(), gate)


@pytest.mark.parametrize("q_len", [1, 8])
@pytest.mark.parametrize("window", [0, 2048])
@pytest.mark.parametrize("batch,ctx", [(1, 3000), (5, 9000), (3, 100000)])
@pytest.mark.parametrize("pad_last", [False, True])
def test_matches_stock(q_len, window, batch, ctx, pad_last):
    if pad_last and batch == 1:
        pytest.skip("a padding row needs a live request beside it")
    inputs = _make_batch(batch, q_len, ctx, pad_last)
    qkv, positions, k_cache, v_cache, loc, table, seqlens = inputs
    cos_sin = _cos_sin_cache(ctx + 64) if window else None
    ref_k, ref_v = k_cache.clone(), v_cache.clone()
    ref = _stock(qkv, positions, cos_sin, ref_k, ref_v, loc, table, seqlens, q_len, window)
    slot0 = (k_cache[0].clone(), v_cache[0].clone())

    def run():
        return muse_spark_decode_attention(
            qkv, positions, cos_sin, k_cache, v_cache, loc, table, seqlens,
            q_len=q_len, num_q_heads=_HQ, num_kv_heads=_HKV, head_dim=_D,
            window=window, softmax_scale=_SCALE, eps=_EPS,
        )

    out = run()
    live = loc != 0
    # Same arithmetic as FusedQKNorm; a sum-order difference may move a rare element by one step.
    for got, want in ((k_cache, ref_k), (v_cache, ref_v)):
        diff = (got[loc[live]].view(torch.uint8) != want[loc[live]].view(torch.uint8)).sum()
        assert int(diff) <= max(1, got[loc[live]].numel() // 10000)
    assert torch.equal(k_cache[0], slot0[0]) and torch.equal(v_cache[0], slot0[1])
    err = (out[live].float() - ref[live].float()).norm() / ref[live].float().norm()
    assert float(err) < 1e-2
    assert torch.isfinite(out.float()).all()

    # Self-resetting workspace: a CUDA graph replay reproduces the eager result
    # (up to the order of the split merge's fp32 atomic adds).
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = run()
    graph.replay()
    torch.cuda.synchronize()
    eager = run().float()
    assert float((static_out.float() - eager).norm() / eager.norm()) < 1e-3



@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper wgmma kernel",
)
@pytest.mark.parametrize("q_len", [1, 8])
@pytest.mark.parametrize("batch,ctx", [(3, 3000), (16, 9000), (40, 2000), (4, 100000)])
@pytest.mark.parametrize("pad_last", [False, True])
def test_full_layer_wgmma_matches_stock(q_len, batch, ctx, pad_last):
    from sglang.kernels.ops.attention.muse_spark_full_attention import (
        muse_spark_full_attention,
    )

    inputs = _make_batch(batch, q_len, ctx, pad_last)
    qkv, positions, k_cache, v_cache, loc, table, seqlens = inputs
    ref = _stock(qkv, positions, None, k_cache.clone(), v_cache.clone(), loc, table, seqlens, q_len, 0)
    norm = FusedQKNorm(head_dim=_D, num_q_heads=_HQ, num_kv_heads=_HKV, eps=_EPS)

    def run():
        q, _ = norm(qkv, kv_store=(k_cache, v_cache, loc))
        return muse_spark_full_attention(
            q.view(-1, _HQ, _D), qkv, k_cache, v_cache, table, seqlens,
            q_len=q_len, num_kv_heads=_HKV, softmax_scale=_SCALE,
        )

    out = run()
    assert out is not None
    live = loc != 0
    err = (out[live].float() - ref[live].float()).norm() / ref[live].float().norm()
    assert float(err) < 1e-2
    assert torch.isfinite(out.float()).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = run()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_out, run())  # deterministic: fixed-order merge


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
