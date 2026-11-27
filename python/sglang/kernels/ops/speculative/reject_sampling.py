import triton
import triton.language as tl


@triton.jit
def _prob_on_support(
    probs_row,
    support_row,
    stride_v,
    token,
    SPARSE_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """A target row's p at ``token`` from its support ids and their probabilities."""
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < SPARSE_K
    ids = tl.load(support_row + offsets, mask=mask, other=-1)
    probs = tl.load(probs_row + offsets * stride_v, mask=mask, other=0.0)
    return tl.sum(tl.where((ids == token) & mask, probs, 0.0))


@triton.jit
def speculative_sampling_classic_kernel(
    # Pointers
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    UniformSamples,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    Support,
    # Strides
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    stride_sup_b,
    stride_sup_s,
    # Constants
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr = False,
    BLOCK_REDUCE: tl.constexpr = 4096,
    # > 0: every target row is zero off its SPARSE_K ids in Support (sorted per row).
    SPARSE_K: tl.constexpr = 0,
    BLOCK_K: tl.constexpr = 1,
    # With SPARSE_K: TargetProbs is [batch, slots, SPARSE_K], aligned with Support.
    TARGET_ON_SUPPORT: tl.constexpr = False,
):
    pid = tl.program_id(0)
    cur_prob_row = 0

    cand_ptr_base = Candidates + pid * stride_cand_b
    idx_ptr_base = RetriveIndex + pid * stride_idx_b
    uni_ptr_base = UniformSamples + pid * stride_uni_b

    root_global_idx = tl.load(idx_ptr_base + 0 * stride_idx_s)
    tl.store(AcceptIndex + pid * stride_idx_b + 0 * stride_idx_s, root_global_idx)
    last_accepted_global_idx = root_global_idx

    num_accept = 0
    residual_scale = 1.0
    norm_sum = -1.0

    if BLOCK_VERIFICATION:
        # Algorithm 2: https://arxiv.org/abs/2403.10444
        # Keep the short recurrence in registers; only the longest accepted prefix matters.
        prefix_prob = 1.0
        prefix_probs = ()
        for step in tl.static_range(1, NUM_SLOTS):
            draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
            if TARGET_ON_SUPPORT:
                p = _prob_on_support(
                    TargetProbs + pid * stride_tp_b + (step - 1) * stride_tp_s,
                    Support + pid * stride_sup_b + (step - 1) * stride_sup_s,
                    stride_tp_v,
                    draft_token,
                    SPARSE_K,
                    BLOCK_K,
                )
            else:
                p = tl.load(
                    TargetProbs
                    + pid * stride_tp_b
                    + (step - 1) * stride_tp_s
                    + draft_token * stride_tp_v
                )
            q = tl.load(
                DraftProbs
                + pid * stride_dp_b
                + (step - 1) * stride_dp_s
                + draft_token * stride_dp_v
            )
            q_is_prob = (q > 0.0) & (q <= 1.0)
            prefix_prob = tl.where(q_is_prob, tl.minimum(prefix_prob * p / q, 1.0), 0.0)
            prefix_probs += (prefix_prob,)

        for step in tl.static_range(NUM_SLOTS - 1, 0, -1):
            if num_accept == 0:
                prefix_prob = prefix_probs[step - 1]
                coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s)
                # For normalized distributions h_i <= r_i; reject before scanning.
                if coin < prefix_prob:
                    accept_prob = prefix_prob
                    residual_mass = -1.0
                    if (
                        (step < NUM_SLOTS - 1)
                        & (prefix_prob > 0.0)
                        & (prefix_prob < 1.0)
                    ):
                        residual_mass = 0.0
                        if SPARSE_K > 0:
                            # The residual vanishes where p does: only the support counts.
                            r_offsets = tl.arange(0, BLOCK_K)
                            r_mask = r_offsets < SPARSE_K
                            r_idx = tl.load(
                                Support
                                + pid * stride_sup_b
                                + step * stride_sup_s
                                + r_offsets,
                                mask=r_mask,
                                other=0,
                            )
                            r_col = r_offsets if TARGET_ON_SUPPORT else r_idx
                            r_p = tl.load(
                                TargetProbs
                                + pid * stride_tp_b
                                + step * stride_tp_s
                                + r_col * stride_tp_v,
                                mask=r_mask,
                                other=0.0,
                            )
                            r_q = tl.load(
                                DraftProbs
                                + pid * stride_dp_b
                                + step * stride_dp_s
                                + r_idx * stride_dp_v,
                                mask=r_mask,
                                other=0.0,
                            )
                            residual_mass += tl.sum(
                                tl.maximum(prefix_prob * r_p - r_q, 0.0)
                            )
                        for v_start in range(
                            0, 0 if SPARSE_K > 0 else VOCAB_SIZE, BLOCK_REDUCE
                        ):
                            v_offsets = v_start + tl.arange(0, BLOCK_REDUCE)
                            mask = v_offsets < VOCAB_SIZE
                            p_next = tl.load(
                                TargetProbs
                                + pid * stride_tp_b
                                + step * stride_tp_s
                                + v_offsets * stride_tp_v,
                                mask=mask,
                                other=0.0,
                            )
                            q_next = tl.load(
                                DraftProbs
                                + pid * stride_dp_b
                                + step * stride_dp_s
                                + v_offsets * stride_dp_v,
                                mask=mask,
                                other=0.0,
                            )
                            residual_mass += tl.sum(
                                tl.maximum(prefix_prob * p_next - q_next, 0.0)
                            )
                        accept_prob = residual_mass / (
                            residual_mass + 1.0 - prefix_prob
                        )
                    if coin < accept_prob:
                        num_accept = step
                        residual_scale = prefix_prob
                        norm_sum = residual_mass

        cur_prob_row = num_accept
        for step in range(1, num_accept + 1):
            draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
            tl.store(Predicts + last_accepted_global_idx, draft_token)
            last_accepted_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
            tl.store(
                AcceptIndex + pid * stride_idx_b + step * stride_idx_s,
                last_accepted_global_idx,
            )
    else:
        step = 1
        continue_verifying = 1
        # At each token-verification loop entry, cur_prob_row == num_accept == step - 1.
        while (step < NUM_SLOTS) and (continue_verifying == 1):
            draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
            if TARGET_ON_SUPPORT:
                p = _prob_on_support(
                    TargetProbs + pid * stride_tp_b + cur_prob_row * stride_tp_s,
                    Support + pid * stride_sup_b + cur_prob_row * stride_sup_s,
                    stride_tp_v,
                    draft_token,
                    SPARSE_K,
                    BLOCK_K,
                )
            else:
                p = tl.load(
                    TargetProbs
                    + pid * stride_tp_b
                    + cur_prob_row * stride_tp_s
                    + draft_token * stride_tp_v
                )
            q = tl.load(
                DraftProbs
                + pid * stride_dp_b
                + cur_prob_row * stride_dp_s
                + draft_token * stride_dp_v
            )
            coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s)
            # A proposal token must have positive probability under its draft distribution.
            q_is_prob = (q > 0.0) & (q <= 1.0)
            if q_is_prob & (coin * q < p):
                num_accept += 1
                cur_prob_row = step
                tl.store(Predicts + last_accepted_global_idx, draft_token)
                last_accepted_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
                tl.store(
                    AcceptIndex + pid * stride_idx_b + num_accept * stride_idx_s,
                    last_accepted_global_idx,
                )
                step += 1
            else:
                continue_verifying = 0

    tl.store(AcceptTokenNum + pid, num_accept)

    # Final Sampling
    all_drafts_accepted = num_accept == NUM_SLOTS - 1
    coin_final = tl.load(UniformSamplesFinal + pid)

    tp_base_ptr = TargetProbs + (pid * stride_tp_b) + (cur_prob_row * stride_tp_s)
    # DraftProbs has only num_steps rows (TargetProbs has num_steps + 1). When
    # all drafts are accepted cur_prob_row == num_steps is out of bounds for
    # DraftProbs, but the all-accepted branch samples pure target p and never
    # dereferences this pointer; on rejection cur_prob_row <= num_steps - 1.
    dp_base_ptr_safe = DraftProbs + (pid * stride_dp_b) + (cur_prob_row * stride_dp_s)

    if SPARSE_K > 0:
        # Off the support both p and the residual are zero: the normalizer and the CDF
        # over the support ids, in increasing vocabulary order as the dense scan goes.
        f_offsets = tl.arange(0, BLOCK_K)
        f_mask = f_offsets < SPARSE_K
        f_idx = tl.load(
            Support + pid * stride_sup_b + cur_prob_row * stride_sup_s + f_offsets,
            mask=f_mask,
            other=0,
        )
        f_col = f_offsets if TARGET_ON_SUPPORT else f_idx
        f_p = tl.load(tp_base_ptr + f_col * stride_tp_v, mask=f_mask, other=0.0)
        if all_drafts_accepted:
            f_val = f_p
        else:
            f_q = tl.load(
                dp_base_ptr_safe + f_idx * stride_dp_v, mask=f_mask, other=0.0
            )
            f_q = tl.where((f_q >= 0.0) & (f_q <= 1.0), f_q, 0.0)
            f_diff = residual_scale * f_p - f_q
            f_val = tl.where(f_diff > 0.0, f_diff, 0.0)
        f_val = tl.where(f_mask, f_val, 0.0)
        if norm_sum < 0.0:
            norm_sum = tl.sum(f_val)
        sparse_u = coin_final * norm_sum
        sparse_hits = (tl.cumsum(f_val, axis=0) > sparse_u) & f_mask
        sparse_token = VOCAB_SIZE - 1
        if tl.max(sparse_hits, axis=0):
            hit = tl.argmax(sparse_hits.to(tl.int32), axis=0)
            sparse_token = tl.sum(tl.where(f_offsets == hit, f_idx, 0))
        tl.store(Predicts + last_accepted_global_idx, sparse_token)
        return

    # Reuse the selected prefix mass as the correction normalizer.
    if norm_sum < 0.0:
        norm_sum = 0.0
        # Pass 1: Sum
        for v_start in range(0, VOCAB_SIZE, BLOCK_V):
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            mask = v_offsets < VOCAB_SIZE

            p_ptr = tp_base_ptr + v_offsets * stride_tp_v
            p_val = tl.load(p_ptr, mask=mask, other=0.0)

            if all_drafts_accepted:
                val = p_val
            else:
                q_ptr = dp_base_ptr_safe + v_offsets * stride_dp_v
                q_val = tl.load(q_ptr, mask=mask, other=0.0)
                # Treat any non-probability q (NaN, +-inf, negative) as 0: the
                # residual falls back to p. A comparison against NaN is false, so
                # the range test rejects it along with the infinities.
                q_val = tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)
                diff = residual_scale * p_val - q_val
                val = tl.where(diff > 0.0, diff, 0.0)

            norm_sum += tl.sum(val)

    # Pass 2: CDF. Degenerate residual (norm_sum == 0, i.e. p == q everywhere on
    # rejection) leaves the cumsum at 0 <= target_u, so final_token falls back to
    # VOCAB_SIZE - 1; acceptable since this case is numerically near-impossible.
    target_u = coin_final * norm_sum
    cum_sum = 0.0
    final_token = VOCAB_SIZE - 1
    found = 0

    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        if found == 0:
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            mask = v_offsets < VOCAB_SIZE

            p_ptr = tp_base_ptr + v_offsets * stride_tp_v
            p_val = tl.load(p_ptr, mask=mask, other=0.0)

            if all_drafts_accepted:
                val = p_val
            else:
                q_ptr = dp_base_ptr_safe + v_offsets * stride_dp_v
                q_val = tl.load(q_ptr, mask=mask, other=0.0)
                # Same guard as pass 1.
                q_val = tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)
                diff = residual_scale * p_val - q_val
                val = tl.where(diff > 0.0, diff, 0.0)

            block_cumsum = tl.cumsum(val, axis=0)
            total_cumsum = cum_sum + block_cumsum

            candidates_mask = total_cumsum > target_u
            has_match = tl.max(candidates_mask, axis=0)

            if has_match:
                match_idx = tl.argmax(candidates_mask.to(tl.int32), axis=0)
                final_token = v_start + match_idx
                found = 1

            cum_sum += tl.sum(val)

    tl.store(Predicts + last_accepted_global_idx, final_token)


def chain_speculative_sampling_triton(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    retrive_next_token,
    retrive_next_sibling,  # not used in chain verification
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
    threshold_single,
    threshold_acc,
    deterministic,  # not used
    *,
    block_verification: bool = False,
    target_support=None,
    target_probs_on_support: bool = False,
    vocab_size=None,
):
    """target_support: optional int32 [batch, slots, K] ids, sorted per row, off which every
    target row is zero (top-k sampling); the scans then visit only them.
    target_probs_on_support: target_probs is [batch, slots, K], each row the probabilities of
    its target_support row, in place of the dense rows; vocab_size is then required."""
    batch_size, num_slots = candidates.shape
    if target_probs_on_support:
        assert target_support is not None and vocab_size is not None
    else:
        vocab_size = target_probs.shape[-1]
    # Keep CDF tiles small, and cap multi-tile reductions to avoid register spills.
    block_reduce = min(triton.next_power_of_2(vocab_size), 32768)
    num_warps = 8 if block_verification and block_reduce > 4096 else 4

    if target_support is None:
        support, sparse_k, block_k, sup_strides = target_probs, 0, 1, (0, 0)
    else:
        support = target_support
        sparse_k = int(support.shape[-1])
        block_k = triton.next_power_of_2(sparse_k)
        sup_strides = (support.stride(0), support.stride(1))
    grid = (batch_size,)
    speculative_sampling_classic_kernel[grid](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        support,
        candidates.stride(0),
        candidates.stride(1),
        retrive_index.stride(0),
        retrive_index.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
        sup_strides[0],
        sup_strides[1],
        NUM_SLOTS=num_slots,
        VOCAB_SIZE=vocab_size,
        BLOCK_V=4096,
        BLOCK_VERIFICATION=block_verification,
        BLOCK_REDUCE=block_reduce,
        SPARSE_K=sparse_k,
        BLOCK_K=block_k,
        TARGET_ON_SUPPORT=target_probs_on_support,
        num_warps=num_warps,
    )
