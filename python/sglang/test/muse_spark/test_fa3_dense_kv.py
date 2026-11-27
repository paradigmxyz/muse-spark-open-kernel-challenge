"""Dense FP8 staging must preserve the paged FA3 result and honor pool strides."""
import pytest
import torch

from sglang.kernels.ops.attention import fa3_dense_kv as dense
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache


@pytest.mark.parametrize('window', [-1, 2047])
@pytest.mark.parametrize('strides', [(128, 128), (256, 512)])
def test_dense_kv(window, strides):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('FA3 FP8 staging requires SM90')
    torch.manual_seed(1090)
    dtype = torch.float8_e4m3fn
    lens, seqs = [4096, 8], [8192, 7001]
    slots, width = 16384, max(seqs)
    pools = []
    for stride in strides:
        backing = torch.empty((slots, stride), device='cuda', dtype=dtype)
        backing.view(torch.uint8).fill_(0x7F)
        pool = backing[:, :128].view(slots, 1, 2, 64)
        pool.copy_(torch.randn(pool.shape, device='cuda').to(dtype))
        pools.append(pool)
    page = torch.randperm(slots, device='cuda', dtype=torch.int64)[:2*width].int().view(2, width)
    seq = torch.tensor(seqs, device='cuda', dtype=torch.int32)
    cu = torch.tensor([0, lens[0], sum(lens)], device='cuda', dtype=torch.int32)
    q = torch.randn((sum(lens), 16, 64), device='cuda').to(dtype)
    scratch = torch.empty((2, 2*width*128), device='cuda', dtype=dtype)
    span = max(s+dense._PAD if window < 0 else min(s, n+window+dense._BLOCK_N)+dense._PAD
               for n,s in zip(lens,seqs))
    kwargs = dict(q=q, cache_seqlens=seq, cu_seqlens_q=cu, max_seqlen_q=max(lens),
                  softmax_scale=0.125, causal=True, window_size=(window, 0),
                  num_splits=0, return_softmax_lse=True, ver=3)
    ref = flash_attn_with_kvcache(k_cache=pools[0], v_cache=pools[1], page_table=page, **kwargs)
    scratch.view(torch.uint8).fill_(0x7F)
    k,v = dense.stage_dense_kv(*pools,page,seq,cu,scratch,window,span)
    got = flash_attn_with_kvcache(k_cache=k, v_cache=v, page_table=None, **kwargs)
    assert torch.equal(got[0].view(torch.int16),ref[0].view(torch.int16))
    assert torch.equal(got[1].view(torch.int32),ref[1].view(torch.int32))
    for b,(n,s) in enumerate(zip(lens,seqs)):
        lo = 0 if window < 0 else max(s-n-window,0)//160*160
        for src,dst in zip(pools,(k,v)):
            expected = src.view(torch.uint8)[page[b,lo:s].long(),0]
            assert torch.equal(dst.view(torch.uint8)[b,lo:s],expected)
        assert torch.count_nonzero(k.view(torch.uint8)[b,s:min(s+dense._PAD,width)]) == 0


def test_copy_cost_fallback():
    assert dense.dense_kv_span([24576], [73728], -1, 73728, 128, 16) > 0
    assert dense.dense_kv_span([3923]+[8]*24, [80000]*25, -1, 80000, 128, 16) == 0
    assert dense.dense_kv_span([24576]*32, [131072]*32, -1, 131072, 128, 16) == 0
