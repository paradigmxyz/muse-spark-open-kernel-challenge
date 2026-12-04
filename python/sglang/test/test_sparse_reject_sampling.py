"""Compact-support rejection sampling versus the stock dense Triton sampler.

Run without a GPU with ``TRITON_INTERPRET=1 PYTHONPATH=python pytest -q``.
These are local parity tests; the serving challenge only accepts package changes.
"""

import os

import pytest
import torch

from sglang.kernels.ops.speculative.reject_sampling import (
    chain_speculative_sampling_triton,
)
from sglang.kernels.ops.speculative.sparse_reject_sampling import (
    sparse_chain_speculative_sampling,
)

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cpu" if INTERPRET else "cuda"
HAS_DEVICE = INTERPRET or torch.cuda.is_available()
requires_device = pytest.mark.skipif(
    not HAS_DEVICE, reason="requires CUDA or TRITON_INTERPRET=1"
)


def _dense_result(inputs, vocab):
    candidates, p_ids, p_probs, q_ids, q_probs, coins, final_coins = inputs
    batch, slots = candidates.shape
    target = torch.zeros((batch, slots, vocab), device=candidates.device)
    draft = torch.zeros((batch, slots - 1, vocab), device=candidates.device)
    target.scatter_(-1, p_ids.long(), p_probs)
    draft.scatter_(-1, q_ids.long(), q_probs)
    retrieve = torch.arange(
        batch * slots, device=candidates.device, dtype=torch.int64
    ).view(batch, slots)
    predicts = torch.full(
        (batch * slots,), -1, device=candidates.device, dtype=torch.int32
    )
    accept_index = torch.full_like(retrieve, -1)
    correct_drafts = torch.empty(batch, device=candidates.device, dtype=torch.int32)
    chain_speculative_sampling_triton(
        predicts,
        accept_index,
        correct_drafts,
        candidates,
        retrieve,
        None,
        None,
        coins,
        # The stock kernel assumes final uniforms are contiguous. Canonicalize
        # its input while testing the compact kernel's broader stride contract.
        final_coins.contiguous(),
        target,
        draft,
        1.0,
        1.0,
        True,
    )
    rows = torch.arange(batch, device=candidates.device)
    positions = accept_index[rows, correct_drafts.long()].long()
    return correct_drafts, predicts[positions].long()


def _assert_parity(inputs, vocab):
    expected = _dense_result(inputs, vocab)
    actual = sparse_chain_speculative_sampling(*inputs, vocab)
    for name, result, reference in zip(
        ("correct_drafts", "bonus_tokens"), actual, expected
    ):
        assert torch.equal(result, reference), (
            f"{name}: compact={result.tolist()}, dense={reference.tolist()}"
        )
    return actual


def _fixed_inputs(batch=8, slots=8):
    candidates = torch.full((batch, slots), 2, device=DEVICE, dtype=torch.int64)
    p_ids = torch.tensor([17, 2, 11], device=DEVICE).expand(batch, slots, 3).clone()
    p_probs = (
        torch.tensor([0.25, 0.5, 0.25], device=DEVICE).expand(batch, slots, 3).clone()
    )
    q_ids = (
        torch.tensor([11, 23, 2, 17], device=DEVICE).expand(batch, slots - 1, 4).clone()
    )
    q_probs = (
        torch.tensor([0.125, 0.125, 0.5, 0.25], device=DEVICE)
        .expand(batch, slots - 1, 4)
        .clone()
    )
    coins = torch.full((batch, slots - 1), 0.5, device=DEVICE)
    final_coins = torch.arange(batch, device=DEVICE).float() / max(batch, 1)
    return candidates, p_ids, p_probs, q_ids, q_probs, coins, final_coins


@requires_device
@pytest.mark.parametrize("slots", [2, 8])
def test_rejection_at_every_depth_and_all_accept(slots):
    inputs = _fixed_inputs(batch=slots, slots=slots)
    # Row r accepts r proposals, then rejects; the last row accepts all.
    for row in range(slots - 1):
        inputs[2][row, row] = torch.tensor([0.75, 0.0, 0.25], device=DEVICE)
    lengths, _ = _assert_parity(inputs, vocab=257)
    assert lengths.tolist() == list(range(slots))


@requires_device
def test_unsorted_support_uses_vocabulary_cdf_order():
    inputs = _fixed_inputs()
    lengths, bonus = _assert_parity(inputs, vocab=257)
    assert lengths.tolist() == [7] * 8
    # Final p in ID order: token 2 -> .5, token 11 -> .25, token 17 -> .25.
    assert bonus.tolist() == [2, 2, 2, 2, 11, 11, 17, 17]


@requires_device
@pytest.mark.parametrize(
    "invalid_q", [0.0, -0.5, 1.5, float("nan"), float("inf"), -float("inf")]
)
def test_invalid_candidate_q_rejects_and_residual_treats_it_as_zero(invalid_q):
    inputs = _fixed_inputs(batch=4, slots=3)
    inputs[4][:, 0, 2] = invalid_q
    lengths, _ = _assert_parity(inputs, vocab=257)
    assert lengths.tolist() == [0] * 4


@requires_device
def test_invalid_non_candidate_q_is_ignored_in_residual():
    inputs = _fixed_inputs(batch=4, slots=3)
    inputs[2][:, 0] = torch.tensor([0.75, 0.0, 0.25], device=DEVICE)
    inputs[4][:, 0, 0] = float("nan")
    inputs[4][:, 0, 3] = float("inf")
    lengths, _ = _assert_parity(inputs, vocab=257)
    assert lengths.tolist() == [0] * 4


@requires_device
def test_zero_residual_preserves_dense_fallback():
    candidates, p_ids, p_probs, _, _, coins, final_coins = _fixed_inputs(
        batch=4, slots=2
    )
    # A proposal outside q's support rejects, even with a zero acceptance coin.
    candidates[:, 1] = 256
    coins.zero_()
    inputs = (
        candidates,
        p_ids,
        p_probs,
        p_ids[:, :1].clone(),
        p_probs[:, :1].clone(),
        coins,
        final_coins,
    )
    lengths, bonus = _assert_parity(inputs, vocab=257)
    assert lengths.tolist() == [0] * 4
    assert bonus.tolist() == [256] * 4


@requires_device
def test_candidate_missing_from_draft_support_still_rejects():
    inputs = _fixed_inputs(batch=4, slots=3)
    inputs[3][:, 0, 2] = 7
    inputs[5].zero_()
    lengths, _ = _assert_parity(inputs, vocab=257)
    assert lengths.tolist() == [0] * 4


@requires_device
def test_root_only_samples_target_without_reading_draft_rows():
    inputs = _fixed_inputs(batch=4, slots=1)
    lengths, bonus = _assert_parity(inputs, vocab=257)
    assert lengths.tolist() == [0] * 4
    assert bonus.tolist() == [2, 2, 11, 17]


@requires_device
def test_strict_acceptance_and_cdf_boundaries():
    inputs = _fixed_inputs(batch=4, slots=2)
    # q(candidate)=.5, p(candidate)=.25. Equality must reject.
    inputs[2][:, 0] = torch.tensor([0.5, 0.25, 0.25], device=DEVICE)
    inputs[5][:, 0] = torch.tensor([0.0, 0.499, 0.5, 0.999], device=DEVICE)
    lengths, _ = _assert_parity(inputs, vocab=257)
    assert lengths.tolist() == [1, 1, 0, 0]


def _strided(tensor):
    shape = tuple(size * 2 for size in tensor.shape)
    storage = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
    view = storage[tuple(slice(None, None, 2) for _ in shape)]
    view.copy_(tensor)
    return view


@requires_device
def test_independent_noncontiguous_input_strides():
    inputs = _fixed_inputs(batch=3, slots=4)
    inputs[2][1, 1] = torch.tensor([0.75, 0.0, 0.25], device=DEVICE)
    inputs[2][2, 2] = torch.tensor([0.75, 0.0, 0.25], device=DEVICE)
    _assert_parity(tuple(_strided(tensor) for tensor in inputs), vocab=257)


@requires_device
@pytest.mark.parametrize(
    "p_width,q_width,vocab",
    [
        (1, 1, 1025),
        (3, 7, 1025),
        (16, 9, 1025),
        (64, 64, 1025),
        (128, 128, 1025),
        (64, 64, 129280),
    ],
)
def test_random_compact_support_matches_dense(p_width, q_width, vocab):
    batch, slots = 4, 8
    generator = torch.Generator(device=DEVICE).manual_seed(p_width * 100 + q_width)
    p_ids = torch.rand(
        (batch, slots, vocab), device=DEVICE, generator=generator
    ).argsort(-1)[..., :p_width]
    q_ids = torch.rand(
        (batch, slots - 1, vocab), device=DEVICE, generator=generator
    ).argsort(-1)[..., :q_width]
    p_probs = torch.rand(p_ids.shape, device=DEVICE, generator=generator)
    q_probs = torch.rand(q_ids.shape, device=DEVICE, generator=generator)
    p_probs /= p_probs.sum(-1, keepdim=True)
    q_probs /= q_probs.sum(-1, keepdim=True)
    candidates = torch.cat((q_ids[:, :1, 0], q_ids[:, :, 0]), dim=1)
    coins = torch.rand((batch, slots - 1), device=DEVICE, generator=generator)
    final_coins = torch.rand((batch,), device=DEVICE, generator=generator)
    _assert_parity(
        (candidates, p_ids, p_probs, q_ids, q_probs, coins, final_coins), vocab
    )


@requires_device
@pytest.mark.parametrize("shared_support", [32, 64])
def test_random_overlapping_support_at_serving_vocabulary(shared_support):
    batch, slots, width, vocab = 8, 8, 64, 129280
    generator = torch.Generator(device=DEVICE).manual_seed(1881 + shared_support)
    base = torch.randperm(vocab, device=DEVICE, generator=generator)[: 2 * width]
    offsets = torch.randint(
        vocab, (batch, slots, 1), device=DEVICE, generator=generator
    )
    pool = (base + offsets) % vocab
    p_ids = pool[..., :width]
    q_ids = torch.cat(
        (
            pool[:, :-1, :shared_support],
            pool[:, :-1, width : 2 * width - shared_support],
        ),
        dim=-1,
    )
    p_probs = torch.rand(p_ids.shape, device=DEVICE, generator=generator)
    q_probs = torch.rand(q_ids.shape, device=DEVICE, generator=generator)
    p_probs /= p_probs.sum(-1, keepdim=True)
    q_probs /= q_probs.sum(-1, keepdim=True)
    candidates = torch.cat((q_ids[:, :1, 0], q_ids[:, :, 0]), dim=1)
    coins = torch.rand((batch, slots - 1), device=DEVICE, generator=generator)
    final_coins = torch.rand((batch,), device=DEVICE, generator=generator)

    # Retain random walks on half the rows, and guarantee early, middle, late,
    # and all-accepted outcomes on the others. Every residual has random FP32
    # masses, including subtraction on intersecting target/draft support.
    for row, depth in [(0, 0), (3, 3), (6, 6)]:
        coins[row, :depth] = 0.0
        if shared_support == width:
            lane = (q_probs[row, depth] - p_probs[row, depth]).argmax()
            candidates[row, depth + 1] = q_ids[row, depth, lane]
            ratio = p_probs[row, depth, lane] / q_probs[row, depth, lane]
            coins[row, depth] = (1.0 + ratio) * 0.5
        else:
            candidates[row, depth + 1] = q_ids[row, depth, shared_support]
    coins[7].zero_()

    # Independently shuffle p and q lanes without changing their distributions.
    p_order = torch.rand(p_ids.shape, device=DEVICE, generator=generator).argsort(-1)
    q_order = torch.rand(q_ids.shape, device=DEVICE, generator=generator).argsort(-1)
    inputs = (
        candidates,
        p_ids.gather(-1, p_order),
        p_probs.gather(-1, p_order),
        q_ids.gather(-1, q_order),
        q_probs.gather(-1, q_order),
        coins,
        final_coins,
    )
    lengths, _ = _assert_parity(inputs, vocab)
    assert lengths[[0, 3, 6, 7]].tolist() == [0, 3, 6, 7]


@pytest.mark.skipif(
    INTERPRET or not torch.cuda.is_available(), reason="needs CUDA graph execution"
)
def test_cuda_graph_replay_reads_current_inputs():
    inputs = _fixed_inputs(batch=4, slots=8)
    sparse_chain_speculative_sampling(*inputs, 257)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lengths, bonus = sparse_chain_speculative_sampling(*inputs, 257)
    for rejected_step in [0, 3, 6]:
        inputs[2].copy_(torch.tensor([0.25, 0.5, 0.25], device=DEVICE))
        inputs[2][:, rejected_step] = torch.tensor([0.75, 0.0, 0.25], device=DEVICE)
        expected = _dense_result(inputs, 257)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(lengths, expected[0])
        assert torch.equal(bonus, expected[1])


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
