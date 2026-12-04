"""Research parity: compact block verification against stock dense Algorithm 2."""

import pytest
import torch

from sglang.kernels.ops.speculative.reject_sampling import (
    chain_speculative_sampling_triton,
)
from sglang.kernels.ops.speculative.sparse_reject_sampling import (
    sparse_chain_speculative_sampling,
)


def dense(inputs, vocab):
    candidates, pi, pp, qi, qp, u, uf = inputs
    b, s = candidates.shape
    p = torch.zeros(b, s, vocab).scatter_(-1, pi, pp)
    q = torch.zeros(b, s - 1, vocab).scatter_(-1, qi, qp)
    idx = torch.arange(b * s).view(b, s)
    pred = torch.full((b * s,), -1, dtype=torch.int32)
    ai = torch.full_like(idx, -1)
    n = torch.empty(b, dtype=torch.int32)
    chain_speculative_sampling_triton(
        pred,
        ai,
        n,
        candidates,
        idx,
        None,
        None,
        u,
        uf,
        p,
        q,
        1.0,
        1.0,
        True,
        block_verification=True,
    )
    return n, pred[ai[torch.arange(b), n.long()].long()].long()


def compare(inputs, vocab):
    expected = dense(inputs, vocab)
    actual = sparse_chain_speculative_sampling(*inputs, vocab, block_verification=True)
    for result, reference in zip(actual, expected):
        assert torch.equal(result, reference), (result, reference)
    return actual


def random_inputs(b, s, kp, kq, vocab, seed=4):
    gen = torch.Generator().manual_seed(seed)
    pool = torch.stack(
        [torch.randperm(vocab, generator=gen)[: kp + kq] for _ in range(b * s)]
    ).view(b, s, kp + kq)
    pi = pool[:, :, :kp].clone()
    overlap = min(kp, kq) // 2
    qi = torch.cat((pool[:, :-1, :overlap], pool[:, :-1, kp : kp + kq - overlap]), -1)
    pp = torch.rand(b, s, kp, generator=gen)
    pp /= pp.sum(-1, keepdim=True)
    qp = torch.rand(b, s - 1, kq, generator=gen)
    qp /= qp.sum(-1, keepdim=True)
    cand = torch.cat((torch.zeros(b, 1, dtype=torch.int64), qi[:, :, 0]), -1)
    u = torch.rand(b, s - 1, generator=gen)
    uf = torch.rand(b, generator=gen)
    return cand, pi, pp, qi, qp, u, uf


@pytest.mark.parametrize("slots", [2, 4, 8])
@pytest.mark.parametrize(
    "kp,kq,vocab", [(3, 4, 37), (16, 16, 257), (64, 16, 202048), (64, 64, 1025)]
)
def test_random(slots, kp, kq, vocab):
    compare(random_inputs(4, slots, kp, kq, vocab), vocab)


def test_block_recovers_after_early_classic_rejection():
    pi = torch.tensor([[[0, 1], [0, 1], [0, 1]]])
    pp = torch.tensor([[[0.25, 0.75], [0.25, 0.75], [0.25, 0.75]]])
    qi = pi[:, :-1].clone()
    qp = torch.full((1, 2, 2), 0.5)
    cand = torch.tensor([[0, 0, 1]])
    u = torch.tensor([[0.9, 0.1]])
    uf = torch.tensor([0.3])
    inputs = cand, pi, pp, qi, qp, u, uf
    block = compare(inputs, 2)
    classic = sparse_chain_speculative_sampling(*inputs, 2)
    assert block[0].item() == 2 and classic[0].item() == 0


@pytest.mark.parametrize("slots", [1, 2, 8])
def test_identical_distributions_accept_all(slots):
    inputs = list(random_inputs(4, slots, 3, 3, 37))
    inputs[3] = inputs[1][:, :-1].clone()
    inputs[4] = inputs[2][:, :-1].clone()
    inputs[0][:, 1:] = inputs[3][:, :, 0]
    count, _ = compare(inputs, 37)
    assert count.tolist() == [slots - 1] * 4


@pytest.mark.parametrize("bad", [float("nan"), -0.5, float("inf"), 1.5])
def test_invalid_q_outside_p_support_matches_dense(bad):
    pi = torch.tensor([[[0, 1], [0, 1], [0, 1]]]).expand(4, -1, -1).clone()
    pp = (
        torch.tensor([[[0.25, 0.75], [0.25, 0.75], [0.25, 0.75]]])
        .expand(4, -1, -1)
        .clone()
    )
    qi = torch.tensor([[[0, 1], [0, 2]]]).expand(4, -1, -1).clone()
    qp = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]]).expand(4, -1, -1).clone()
    qp[:, 1, 1] = bad
    cand = torch.tensor([[0, 0, 0]]).expand(4, -1).clone()
    u = torch.tensor([[0.01, 0.99]]).expand(4, -1).clone()
    uf = torch.tensor([0.0, 0.25, 0.75, 0.99])
    compare((cand, pi, pp, qi, qp, u, uf), 3)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
