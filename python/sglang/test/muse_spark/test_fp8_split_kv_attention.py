"""FP8 split-KV attention (Triton; BF16 P, FP32 LSE merge) vs FP64 attention on the same
FP8 inputs, for chains and token trees (ancestor masks)."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.fp8_split_kv_attention import (
    fp8_split_kv_attention,
    supports_fp8_split_kv,
)
from sglang.test.kernels.muse_spark_sm90 import rel_l2, requires_sm90


def paged_inputs(batch, q_len, max_len, k_spike):
    """FP8 q [batch * q_len, 16, 64], K / V caches [4096, 2, 64] (k_spike scales every 251st
    key), random page table [batch, max_len] int32, lengths in [max_len / 2, max_len)."""
    torch.manual_seed(0)
    with torch.device("cuda"):
        q, k, v = torch.randn(batch * q_len, 16, 64), *torch.randn(2, 4096, 2, 64)
        k[::251] *= k_spike
        pages = torch.randint(0, 4096, (batch, max_len), dtype=torch.int32)
        lens = torch.randint(max_len // 2, max_len, (batch,), dtype=torch.int32)
    return *(x.to(torch.float8_e4m3fn) for x in (q, k, v)), pages, lens


def reference(q, k_cache, v_cache, page_table, lens, window, tree=None):
    """FP64 attention: request b's block is its last q_len keys page_table[b, j]; query t
    sees every earlier key and the block keys set in tree[b * q_len + t] (default causal),
    within ``window`` (-1: all) of its position, the block start + its depth."""
    b, n = page_table.shape
    q = q.view(b, -1, *q.shape[1:]).double()
    q_len = q.shape[1]
    k, v = (
        c[page_table.long()].double().repeat_interleave(q.shape[2] // c.shape[1], 2)
        for c in (k_cache, v_cache)
    )
    s = torch.einsum("bqhd,bkhd->bhqk", q, k) / 8
    if tree is None:
        tree = ((2 << torch.arange(q_len)) - 1).repeat(b)
    bits = tree.view(b, q_len, 1).long().to(q.device)
    off = torch.arange(n, device=q.device) - (lens[:, None, None] - q_len)
    seen = (off < 0) | ((off < q_len) & ((bits >> off.clamp(0, q_len - 1)) & 1 == 1))
    if window >= 0:
        depth = sum((bits >> i) & 1 for i in range(q_len)) - 1
        seen &= depth - off <= window
    s.masked_fill_(~seen[:, None], -torch.inf)
    return torch.einsum("bhqk,bkhd->bqhd", s.softmax(-1), v).flatten(0, 1)


@requires_sm90()
@pytest.mark.parametrize(
    "b, q_len, window, n, spike",
    [
        *[(3, 1, -1, 300, 1), (2, 16, 255, 900, 1), (8, 8, 2047, 5000, 1)],
        *[(4, 8, -1, 600, 1), (32, 8, -1, 1000, 1), (8, 8, -1, 4000, 16)],
    ],
)
def test_fp8_split_kv_attention(b, q_len, window, n, spike):
    assert supports_fp8_split_kv(b, q_len, 16, 2, 64, window)
    inputs = paged_inputs(b, q_len, n, spike)
    out = fp8_split_kv_attention(*inputs, q_len, 1 / 8, window)
    # BF16 P: about one BF16 output rounding; FA3's e4m3 P alone gives ~2e-2 here.
    assert rel_l2(out, reference(*inputs, window)) <= 5e-3


@requires_sm90()
@pytest.mark.parametrize(
    "b, window, n", [(1, -1, 3000), (8, 2047, 5000), (16, 255, 900), (32, -1, 1000)]
)
def test_tree_attention(b, window, n):
    q, k, v, pages, lens = inputs = paged_inputs(b, 8, n, 1)
    qd = q[:8].float().view(8, 2, 8, 64).mean((0, 2))
    planted = (qd / qd.norm(dim=-1)[:, None] * 60).to(k.dtype)
    k[pages[0, lens[0] - 8 : lens[0]].long()] = planted
    tree = []
    for _ in range(b):
        row = [1]
        for i in range(1, 8):
            row.append(row[torch.randint(i, ()).item()] | (1 << i))
        tree += row
    tree = torch.tensor(tree, dtype=torch.uint8, device="cuda")
    assert supports_fp8_split_kv(b, 8, 16, 2, 64, window, tree=True)
    ref = reference(*inputs, window, tree)
    run = lambda t: fp8_split_kv_attention(*inputs, 8, 1 / 8, window, tree_mask=t)  # noqa: E731
    assert rel_l2(run(tree), ref) <= 5e-3
    tree[7] ^= 2  # negative control: node 7 sees node 1 iff it should not
    assert rel_l2(run(tree)[7], ref[7]) > 0.05


@requires_sm90()
@pytest.mark.parametrize(
    "b, q_len, splits", [(1, 821, 5), (1, 1600, 6), (2, 500, 3), (4, 250, 3)]
)
def test_fa3_extend_splits(b, q_len, splits):
    """Long single extends and small batches: FA3 with the backend's split plan vs FP64."""
    from sgl_kernel.flash_attn import get_scheduler_metadata

    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend as B,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    q, k, v, pages, lens = inputs = paged_inputs(b, q_len, 8000, 1)
    cu_q = torch.arange(0, b * q_len + 1, q_len, dtype=torch.int32, device="cuda")
    md = SimpleNamespace(
        page_table=pages,
        max_seq_len_q=q_len,
        cache_seqlens_int32=lens,
        cu_seqlens_q=cu_q,
    )
    fa = SimpleNamespace(
        forward_metadata=md,
        _use_fp8_split_kv=True,
        head_dim=64,
        num_splits=0,
        num_attention_heads=16,
        num_kv_heads=2,
        device=q.device,
        page_size=1,
        kv_cache_dtype=q.dtype,
        has_softcap=False,
        _get_scheduler_metadata=get_scheduler_metadata,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[q_len] * b,
        seq_lens_cpu=lens.cpu(),
    )
    kw = B._fa3_extend_splits(fa, batch, True, (-1, -1))
    assert kw["num_splits"] == splits

    def attn(**kw):
        return flash_attn_with_kvcache(
            q,
            k[:, None],
            v[:, None],
            page_table=pages,
            cache_seqlens=lens,
            cu_seqlens_q=cu_q,
            max_seqlen_q=q_len,
            softmax_scale=1 / 8,
            causal=True,
            **kw,
        )

    # Splits only reorder FA3's FP32 merge: FA3's own error (e4m3 P, ~2e-2) at any count.
    ref = reference(*inputs, -1)
    assert rel_l2(attn(**kw), ref) <= 1.05 * rel_l2(attn(num_splits=0), ref)
    batch.forward_mode = ForwardMode.TARGET_VERIFY
    assert B._fa3_extend_splits(fa, batch, True, (-1, -1)) == {"num_splits": 0}


@requires_sm90()
@pytest.mark.parametrize(
    "b, n, tree", [(1, 5000, True), (4, 3000, False), (16, 2000, True), (28, 1500, True)]
)
def test_full_attention_key_split(b, n, tree):
    """Full layers split all requests' keys evenly over one wave of programs, so a program
    may end one request and start the next: FP64 match, and bit-identical reruns."""
    q, k, v, pages, lens = inputs = paged_inputs(b, 8, n, 4)
    mask = None
    if tree:
        bits = [1]
        for i in range(1, 8):
            bits.append(bits[(i - 1) // 2] | (1 << i))
        mask = torch.tensor(bits * b, dtype=torch.uint8, device="cuda")
    out = fp8_split_kv_attention(*inputs, 8, 1 / 8, tree_mask=mask)
    assert rel_l2(out, reference(*inputs, -1, mask)) <= 5e-3
    for _ in range(3):
        assert torch.equal(fp8_split_kv_attention(*inputs, 8, 1 / 8, tree_mask=mask), out)
