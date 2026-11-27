"""Chain rejection sampling for compact target and draft distributions."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compact_block_residual_mass(
    TargetIds,
    TargetProbs,
    DraftIds,
    DraftProbs,
    request,
    row,
    scale,
    PI_B: tl.constexpr,
    PI_S: tl.constexpr,
    PI_K: tl.constexpr,
    PP_B: tl.constexpr,
    PP_S: tl.constexpr,
    PP_K: tl.constexpr,
    QI_B: tl.constexpr,
    QI_S: tl.constexpr,
    QI_K: tl.constexpr,
    QP_B: tl.constexpr,
    QP_S: tl.constexpr,
    QP_K: tl.constexpr,
    KP: tl.constexpr,
    KQ: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK_P)
    ids = tl.load(
        TargetIds + request * PI_B + row * PI_S + lanes * PI_K,
        lanes < KP,
        other=-1,
    )
    p = tl.load(
        TargetProbs + request * PP_B + row * PP_S + lanes * PP_K,
        lanes < KP,
        other=0.0,
    )
    matching_q = tl.full((BLOCK_P,), 0.0, tl.float32)
    extra_mass = 0.0
    for lane in tl.static_range(KQ):
        q_id = tl.load(DraftIds + request * QI_B + row * QI_S + lane * QI_K)
        q = tl.load(DraftProbs + request * QP_B + row * QP_S + lane * QP_K)
        matches = (lanes < KP) & (ids == q_id)
        matching_q = tl.where(matches, q, matching_q)
        # Valid q is nonnegative, so only target support can contribute. Include
        # the q-only IDs too to reproduce the dense block mode on invalid q.
        has_target = tl.sum(matches.to(tl.int32), 0) > 0
        extra_mass += tl.where(has_target, 0.0, tl.maximum(-q, 0.0))
    mass = tl.maximum(scale * p - matching_q, 0.0)
    return tl.sum(tl.where(lanes < KP, mass, 0.0), 0) + extra_mass


@triton.jit
def _sparse_chain_reject_kernel(
    Candidates,
    TargetIds,
    TargetProbs,
    DraftIds,
    DraftProbs,
    Uniforms,
    FinalUniforms,
    NumCorrectDrafts,
    BonusTokens,
    CAND_B: tl.constexpr,
    CAND_S: tl.constexpr,
    PI_B: tl.constexpr,
    PI_S: tl.constexpr,
    PI_K: tl.constexpr,
    PP_B: tl.constexpr,
    PP_S: tl.constexpr,
    PP_K: tl.constexpr,
    QI_B: tl.constexpr,
    QI_S: tl.constexpr,
    QI_K: tl.constexpr,
    QP_B: tl.constexpr,
    QP_S: tl.constexpr,
    QP_K: tl.constexpr,
    U_B: tl.constexpr,
    U_S: tl.constexpr,
    UF_B: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    KP: tl.constexpr,
    KQ: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr = False,
):
    request = tl.program_id(0)
    p_lanes = tl.arange(0, BLOCK_P)
    q_lanes = tl.arange(0, BLOCK_Q)
    num_correct_drafts = 0
    verifying = True
    residual_scale = 1.0
    norm_sum = -1.0

    if BLOCK_VERIFICATION:
        # Algorithm 2 of https://arxiv.org/abs/2403.10444, using the same
        # recurrence and reverse selection as the existing dense sampler.
        prefix_prob = 1.0
        prefix_probs = ()
        for step in tl.static_range(1, NUM_SLOTS):
            token = tl.load(Candidates + request * CAND_B + step * CAND_S)
            p_ids = tl.load(
                TargetIds + request * PI_B + (step - 1) * PI_S + p_lanes * PI_K,
                p_lanes < KP,
                other=-1,
            )
            p_probs = tl.load(
                TargetProbs + request * PP_B + (step - 1) * PP_S + p_lanes * PP_K,
                p_lanes < KP,
                other=0.0,
            )
            q_ids = tl.load(
                DraftIds + request * QI_B + (step - 1) * QI_S + q_lanes * QI_K,
                q_lanes < KQ,
                other=-1,
            )
            q_probs = tl.load(
                DraftProbs + request * QP_B + (step - 1) * QP_S + q_lanes * QP_K,
                q_lanes < KQ,
                other=0.0,
            )
            p = tl.sum(tl.where(p_ids == token, p_probs, 0.0), 0)
            q = tl.sum(tl.where(q_ids == token, q_probs, 0.0), 0)
            prefix_prob = tl.where(
                (q > 0.0) & (q <= 1.0),
                tl.minimum(prefix_prob * p / q, 1.0),
                0.0,
            )
            prefix_probs += (prefix_prob,)

        for step in tl.static_range(NUM_SLOTS - 1, 0, -1):
            if num_correct_drafts == 0:
                prefix_prob = prefix_probs[step - 1]
                coin = tl.load(Uniforms + request * U_B + (step - 1) * U_S)
                if coin < prefix_prob:
                    accept_prob = prefix_prob
                    residual_mass = -1.0
                    if (
                        (step < NUM_SLOTS - 1)
                        & (prefix_prob > 0.0)
                        & (prefix_prob < 1.0)
                    ):
                        residual_mass = _compact_block_residual_mass(
                            TargetIds,
                            TargetProbs,
                            DraftIds,
                            DraftProbs,
                            request,
                            step,
                            prefix_prob,
                            PI_B,
                            PI_S,
                            PI_K,
                            PP_B,
                            PP_S,
                            PP_K,
                            QI_B,
                            QI_S,
                            QI_K,
                            QP_B,
                            QP_S,
                            QP_K,
                            KP,
                            KQ,
                            BLOCK_P,
                        )
                        accept_prob = residual_mass / (
                            residual_mass + 1.0 - prefix_prob
                        )
                    if coin < accept_prob:
                        num_correct_drafts = step
                        residual_scale = prefix_prob
                        norm_sum = residual_mass

    # Candidate slot zero is the already accepted root. Probability row i
    # predicts candidate i + 1, or supplies the bonus token after rejection.
    while (not BLOCK_VERIFICATION) & (num_correct_drafts < NUM_SLOTS - 1) & verifying:
        token = tl.load(
            Candidates + request * CAND_B + (num_correct_drafts + 1) * CAND_S
        )
        p_ids = tl.load(
            TargetIds + request * PI_B + num_correct_drafts * PI_S + p_lanes * PI_K,
            p_lanes < KP,
            other=-1,
        )
        p_probs = tl.load(
            TargetProbs + request * PP_B + num_correct_drafts * PP_S + p_lanes * PP_K,
            p_lanes < KP,
            other=0.0,
        )
        q_ids = tl.load(
            DraftIds + request * QI_B + num_correct_drafts * QI_S + q_lanes * QI_K,
            q_lanes < KQ,
            other=-1,
        )
        q_probs = tl.load(
            DraftProbs + request * QP_B + num_correct_drafts * QP_S + q_lanes * QP_K,
            q_lanes < KQ,
            other=0.0,
        )
        p = tl.sum(tl.where(p_ids == token, p_probs, 0.0), 0)
        q = tl.sum(tl.where(q_ids == token, q_probs, 0.0), 0)
        coin = tl.load(Uniforms + request * U_B + num_correct_drafts * U_S)
        if (q > 0.0) & (q <= 1.0) & (coin * q < p):
            num_correct_drafts += 1
        else:
            verifying = False

    # Sort support by vocabulary ID so the CDF follows dense vocabulary order.
    # Carry the original lane in the low bits to reload probabilities without
    # constructing a Kp x Kq match tensor or keeping all rows in registers.
    ids = tl.load(
        TargetIds + request * PI_B + num_correct_drafts * PI_S + p_lanes * PI_K,
        p_lanes < KP,
        other=2147483647,
    ).to(tl.int64)
    keys = (ids << 32) | p_lanes.to(tl.int64)
    keys = tl.sort(keys, descending=False)
    sorted_ids = keys >> 32
    source_lanes = (keys & 0xFFFFFFFF).to(tl.int32)
    p = tl.load(
        TargetProbs + request * PP_B + num_correct_drafts * PP_S + source_lanes * PP_K,
        source_lanes < KP,
        other=0.0,
    )
    mass = p
    if num_correct_drafts < NUM_SLOTS - 1:
        residual_q = tl.full((BLOCK_P,), 0.0, tl.float32)
        for lane in tl.static_range(KQ):
            q_id = tl.load(
                DraftIds + request * QI_B + num_correct_drafts * QI_S + lane * QI_K
            )
            q_prob = tl.load(
                DraftProbs + request * QP_B + num_correct_drafts * QP_S + lane * QP_K
            )
            # Match the dense sampler's treatment of invalid draft values.
            q_prob = tl.where((q_prob >= 0.0) & (q_prob <= 1.0), q_prob, 0.0)
            residual_q = tl.where(sorted_ids == q_id, q_prob, residual_q)
        diff = residual_scale * p - residual_q
        mass = tl.where(diff > 0.0, diff, 0.0)
    mass = tl.where(p_lanes < KP, mass, 0.0)
    total = tl.where(norm_sum >= 0.0, norm_sum, tl.sum(mass, 0))
    coin = tl.load(FinalUniforms + request * UF_B)
    cdf = tl.cumsum(mass, 0)
    selected = (p_lanes < KP) & (cdf > coin * total)
    token = tl.min(tl.where(selected, sorted_ids, VOCAB_SIZE - 1), 0)
    tl.store(NumCorrectDrafts + request, num_correct_drafts)
    tl.store(BonusTokens + request, token)


def sparse_chain_speculative_sampling(
    candidates: torch.Tensor,
    target_ids: torch.Tensor,
    target_probs: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    vocab_size: int,
    *,
    block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return accepted draft counts and bonus IDs without dense probabilities.

    Inputs contain unique, valid vocabulary IDs in each support row. Target
    support has shape ``[B, S, Kp]`` and draft support ``[B, S - 1, Kq]``, with
    ``1 <= Kp, Kq <= 128``. Probabilities and supplied uniforms are FP32. All
    tensors must be on the same CUDA device; arbitrary strides are supported.
    Candidate slot zero is the root and is not tested. Block verification uses
    the existing dense sampler's joint-prefix acceptance policy when requested.
    Zero residual mass preserves
    the dense sampler's ``vocab_size - 1`` fallback. Compact summation can
    differ from dense summation at floating-point CDF boundaries.
    """
    batch_size, num_slots = candidates.shape
    kp, kq = target_ids.shape[-1], draft_ids.shape[-1]
    assert 1 <= kp <= 128 and 1 <= kq <= 128
    assert 0 < vocab_size < 2**31
    assert num_slots >= 1
    assert target_ids.shape == target_probs.shape == (batch_size, num_slots, kp)
    assert draft_ids.shape == draft_probs.shape == (batch_size, num_slots - 1, kq)
    assert uniform_samples.shape == (batch_size, num_slots - 1)
    assert uniform_samples_for_final_sampling.shape == (batch_size,)
    assert candidates.dtype in (torch.int32, torch.int64)
    assert target_ids.dtype in (torch.int32, torch.int64)
    assert draft_ids.dtype in (torch.int32, torch.int64)
    assert (
        candidates.device
        == target_ids.device
        == target_probs.device
        == draft_ids.device
        == draft_probs.device
        == uniform_samples.device
        == uniform_samples_for_final_sampling.device
    )
    assert target_probs.dtype == draft_probs.dtype == torch.float32
    assert uniform_samples.dtype == torch.float32
    assert uniform_samples_for_final_sampling.dtype == torch.float32
    num_correct_drafts = torch.empty(
        batch_size, dtype=torch.int32, device=candidates.device
    )
    bonus_tokens = torch.empty(batch_size, dtype=torch.int64, device=candidates.device)
    if batch_size:
        _sparse_chain_reject_kernel[(batch_size,)](
            candidates,
            target_ids,
            target_probs,
            draft_ids,
            draft_probs,
            uniform_samples,
            uniform_samples_for_final_sampling,
            num_correct_drafts,
            bonus_tokens,
            *candidates.stride(),
            *target_ids.stride(),
            *target_probs.stride(),
            *draft_ids.stride(),
            *draft_probs.stride(),
            *uniform_samples.stride(),
            uniform_samples_for_final_sampling.stride(0),
            NUM_SLOTS=num_slots,
            KP=kp,
            KQ=kq,
            BLOCK_P=triton.next_power_of_2(kp),
            BLOCK_Q=triton.next_power_of_2(kq),
            VOCAB_SIZE=vocab_size,
            BLOCK_VERIFICATION=block_verification,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return num_correct_drafts, bonus_tokens
