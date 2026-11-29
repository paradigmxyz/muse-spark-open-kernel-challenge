"""The one-launch global-to-local expert id map must equal the torch reference exactly."""

import pytest
import torch

from sglang.kernels.ops.moe.local_expert_ids import local_expert_ids


def _reference(topk_ids, mapping):
    return torch.where(topk_ids < 0, -1, mapping[topk_ids.clamp_min(0)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("num_tokens", [0, 1, 8, 33, 256, 1280, 16384])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("ep_rank", [0, 3, 7])
def test_matches_reference(num_tokens, ids_dtype, ep_rank):
    num_experts, num_local, top_k = 256, 32, 8
    mapping = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
    start = ep_rank * num_local
    mapping[start : start + num_local] = torch.arange(
        num_local, dtype=torch.int32, device="cuda"
    )
    gen = torch.Generator(device="cuda").manual_seed(num_tokens + ep_rank)
    ids = torch.randint(
        -1, num_experts, (num_tokens, top_k), generator=gen, device="cuda"
    ).to(ids_dtype)
    got = local_expert_ids(ids, mapping)
    ref = _reference(ids, mapping)
    assert got.dtype == ref.dtype and got.shape == ref.shape
    assert torch.equal(got, ref)
