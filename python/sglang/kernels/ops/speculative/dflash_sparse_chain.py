"""Keep chain probabilities sparse until the stock final-token sampler."""
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.verify_sampling import tree_speculative_sampling_target_only


@triton.jit
def _accept_and_scatter(VALUES, INDICES, CANDIDATES, COINS, LENGTHS, FINAL,
                        THRESHOLD_SINGLE, THRESHOLD_ACC,
                        D: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    batch = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    position = tl.full((), 0, tl.int32)
    rejected = tl.full((), -1, tl.int64)
    active = tl.full((), True, tl.int1)
    while (position < D - 1) & active:
        row = batch * D + position
        proposal = tl.load(CANDIDATES + row + 1)
        ids = tl.load(INDICES + row * K + offsets, offsets < K, -1)
        probabilities = tl.load(VALUES + row * K + offsets, offsets < K, 0.)
        probability = tl.sum(tl.where(ids == proposal, probabilities, 0.), 0)
        coin = tl.load(COINS + row)
        accepted = (probability > 0.) & (
            (coin < tl.div_rn(probability, THRESHOLD_ACC)) | (probability >= THRESHOLD_SINGLE))
        if accepted:
            position += 1
        else:
            rejected = proposal
            active = False
    row = batch * D + position
    ids = tl.load(INDICES + row * K + offsets, offsets < K, -1)
    probabilities = tl.load(VALUES + row * K + offsets, offsets < K, 0.)
    probabilities = tl.where(ids == rejected, 0., probabilities)
    tl.store(FINAL + batch * V + ids, probabilities, offsets < K)
    tl.store(LENGTHS + batch, position)


def verify_from_topk(candidates, values, indices, coins, final_coins, vocab,
                     threshold_single, threshold_acc, lengths, bonus):
    batch, draft = candidates.shape
    k = values.shape[-1]
    assert values.shape == indices.shape == (batch, draft, k)
    assert values.dtype == torch.float32 and indices.dtype == torch.int64
    assert values.is_contiguous() and indices.is_contiguous() and candidates.is_contiguous()
    final = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=values.device)
    _accept_and_scatter[(batch,)](
        values, indices, candidates, coins, lengths, final,
        float(threshold_single), max(float(threshold_acc), 1e-9),
        draft, k, vocab, triton.next_power_of_2(k), num_warps=4,
        enable_fp_fusion=False)
    retrieve = torch.arange(batch, dtype=torch.int64, device=values.device).view(batch, 1)
    terminal = torch.full_like(retrieve, -1)
    predicts = torch.empty(batch, dtype=torch.int32, device=values.device)
    accept_index = torch.empty((batch, 1), dtype=torch.int32, device=values.device)
    unused_lengths = torch.empty_like(lengths)
    tree_speculative_sampling_target_only(
        predicts=predicts, accept_index=accept_index, accept_token_num=unused_lengths,
        candidates=retrieve, retrive_index=retrieve,
        retrive_next_token=terminal, retrive_next_sibling=terminal,
        uniform_samples=final_coins[:, None], uniform_samples_for_final_sampling=final_coins,
        target_probs=final, draft_probs=final,
        threshold_single=1., threshold_acc=1., deterministic=True)
    bonus.copy_(predicts)
