from __future__ import annotations

from functools import partial
from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    _get_or_create_chain_verify_buffers,
    build_speculative_verify_target_probs,
)
from sglang.srt.utils import is_npu

_is_npu = is_npu()

if _is_npu:
    from sgl_kernel_npu.sample import chain_speculative_sampling_triton
else:
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )


class AcceptSampling:
    @classmethod
    def execute(
        cls, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        candidates: torch.Tensor,
        target_logits: torch.Tensor,
        draft_probs: torch.Tensor,
        sampling_info,
        draft_input: DFlashDraftInputV2,
        gamma: int,
        verify_num_draft_tokens: int,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
        block_verification: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return accept_sampling(
            candidates=candidates,
            target_logits=target_logits,
            draft_probs=draft_probs,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
        )

    @classmethod
    def triton(
        cls,
        *,
        candidates: torch.Tensor,
        target_logits: torch.Tensor,
        draft_probs: torch.Tensor,
        sampling_info,
        draft_input: DFlashDraftInputV2,
        gamma: int,
        verify_num_draft_tokens: int,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
        block_verification: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return accept_sampling_triton(
            candidates=candidates,
            target_logits=target_logits,
            draft_probs=draft_probs,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
        )


def _accept_sampling_core(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor],
    block_verification: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = candidates.shape[0]
    device = candidates.device
    if not sampling_info.need_top_k_sampling and not sampling_info.need_top_p_sampling:
        target_probs = SoftmaxTemp.execute(
            logits=target_logits,
            temperatures=sampling_info.temperatures,
            rows_per_request=verify_num_draft_tokens,
        ).view(bs, verify_num_draft_tokens, -1)
    else:
        target_probs = build_speculative_verify_target_probs(
            next_token_logits=target_logits,
            sampling_info=sampling_info,
            draft_token_num=verify_num_draft_tokens,
            bs=bs,
            max_top_k=draft_input.max_top_k,
            uniform_top_k_value=draft_input.uniform_top_k_value,
        )
    (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    ) = _get_or_create_chain_verify_buffers(
        bs=bs,
        draft_token_num=verify_num_draft_tokens,
        device=device,
    )
    # The NPU implementation uses the candidate width as its row stride.  The
    # last value is intentionally unused because candidate slot 0 is the root.
    uniform_width = candidates.shape[1] if _is_npu else gamma
    uniform_samples = torch.rand(
        (bs, uniform_width), dtype=torch.float32, device=device
    )
    uniform_samples_final = torch.rand((bs,), dtype=torch.float32, device=device)
    sampling_fn = chain_speculative_sampling_triton
    if block_verification:
        # Startup validation rejects NPU, whose sampler has no block mode.
        sampling_fn = partial(sampling_fn, block_verification=True)
    sampling_fn(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrieve_index,
        retrive_next_token=retrieve_next_token,
        retrive_next_sibling=retrieve_next_sibling,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_samples_final,
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )
    correct_len = accept_token_num
    if cutoff_verify_lens is not None:
        correct_len, cap_trim_lens = CapCorrectLen.execute(
            correct_len=correct_len, verify_lens=cutoff_verify_lens
        )
    else:
        cap_trim_lens = torch.zeros_like(correct_len)
    return correct_len, cap_trim_lens, accept_index, predicts


def accept_sampling(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = candidates.shape[0]
    device = candidates.device
    correct_len, cap_trim_lens, accept_index, predicts = _accept_sampling_core(
        candidates=candidates,
        target_logits=target_logits,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=draft_input,
        gamma=gamma,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens,
        block_verification=block_verification,
    )
    row_ids = torch.arange(bs, dtype=torch.long, device=device)
    accept_pos = accept_index[row_ids, correct_len.to(torch.long)].to(torch.long)
    bonus = predicts[accept_pos].to(torch.int64)
    return correct_len, bonus, cap_trim_lens


@triton.jit
def _gather_two_level_bonus_kernel(
    accept_index_ptr,
    predicts_ptr,
    correct_len_ptr,
    out_ptr,
    cols,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    cl = tl.load(correct_len_ptr + offs, mask=mask, other=0).to(tl.int64)
    accept_pos = tl.load(accept_index_ptr + offs * cols + cl, mask=mask, other=0).to(
        tl.int64
    )
    bonus = tl.load(predicts_ptr + accept_pos, mask=mask, other=0)
    tl.store(out_ptr + offs, bonus.to(tl.int64), mask=mask)


def gather_two_level_bonus_triton(
    *,
    accept_index: torch.Tensor,
    predicts: torch.Tensor,
    correct_len: torch.Tensor,
) -> torch.Tensor:
    bs, cols = accept_index.shape
    accept_index = accept_index.contiguous()
    predicts = predicts.contiguous()
    correct_len = correct_len.contiguous()
    out = torch.empty(bs, dtype=torch.int64, device=accept_index.device)
    BLOCK = 256
    grid = (triton.cdiv(bs, BLOCK),)
    _gather_two_level_bonus_kernel[grid](
        accept_index, predicts, correct_len, out, cols, bs, BLOCK=BLOCK
    )
    return out


def accept_sampling_triton(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    correct_len, cap_trim_lens, accept_index, predicts = _accept_sampling_core(
        candidates=candidates,
        target_logits=target_logits,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=draft_input,
        gamma=gamma,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens,
        block_verification=block_verification,
    )
    bonus = gather_two_level_bonus_triton(
        accept_index=accept_index, predicts=predicts, correct_len=correct_len
    )
    return correct_len, bonus, cap_trim_lens


@triton.jit
def _sparse_speculative_sampling_kernel(
    AcceptLenOut,
    BonusOut,
    CapTrimOut,
    Candidates,
    TargetTopkProbs,
    TargetTopkIds,
    DraftCandIds,
    DraftQRows,
    UniformSamples,
    UniformSamplesFinal,
    CutoffVerifyLens,
    stride_cand_b,
    stride_cand_s,
    stride_uni_b,
    stride_uni_s,
    k_t,
    k_sel,
    vocab_size,
    NUM_SLOTS: tl.constexpr,
    BLOCK_KT: tl.constexpr,
    K_SEL_ALIGNED: tl.constexpr,
    CHUNK_SEL: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cand_ptr_base = Candidates + pid * stride_cand_b
    uni_ptr_base = UniformSamples + pid * stride_uni_b

    offs_kt = tl.arange(0, BLOCK_KT)
    mask_kt = offs_kt < k_t
    pad_ids = vocab_size + offs_kt + 1

    num_accept = 0
    cur_prob_row = 0
    residual_scale = 1.0
    norm_sum = -1.0

    if BLOCK_VERIFICATION:
        prefix_prob = 1.0
        prefix_probs = ()
        for step in tl.static_range(1, NUM_SLOTS):
            draft_token = tl.load(cand_ptr_base + step * stride_cand_s).to(tl.int64)
            tp_row_off = (pid * NUM_SLOTS + (step - 1)) * k_t
            t_ids_s = tl.load(
                TargetTopkIds + tp_row_off + offs_kt, mask=mask_kt, other=-1
            ).to(tl.int64)
            t_prb_s = tl.load(
                TargetTopkProbs + tp_row_off + offs_kt, mask=mask_kt, other=0.0
            ).to(tl.float32)
            p = tl.sum(tl.where(t_ids_s == draft_token, t_prb_s, 0.0), axis=0)

            dp_row_off = (pid * (NUM_SLOTS - 1) + (step - 1)) * k_sel
            q = 0.0
            for s0 in tl.static_range(0, K_SEL_ALIGNED, CHUNK_SEL):
                offs_c = s0 + tl.arange(0, CHUNK_SEL)
                mask_c = offs_c < k_sel
                d_ids_c = tl.load(
                    DraftCandIds + dp_row_off + offs_c, mask=mask_c, other=-2
                ).to(tl.int64)
                d_prb_c = tl.load(
                    DraftQRows + dp_row_off + offs_c, mask=mask_c, other=0.0
                ).to(tl.float32)
                mc = mask_c & (d_ids_c == draft_token)
                any_c = tl.max(mc.to(tl.int32), axis=0) > 0
                last_c = tl.max(tl.where(mc, offs_c, -1), axis=0)
                q_c = tl.sum(tl.where(offs_c == last_c, d_prb_c, 0.0), axis=0)
                q = tl.where(any_c, q_c, q)

            q_is_prob = (q > 0.0) & (q <= 1.0)
            prefix_prob = tl.where(q_is_prob, tl.minimum(prefix_prob * p / q, 1.0), 0.0)
            prefix_probs += (prefix_prob,)

        for step in tl.static_range(NUM_SLOTS - 1, 0, -1):
            if num_accept == 0:
                prefix_prob = prefix_probs[step - 1]
                coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s).to(tl.float32)
                if coin < prefix_prob:
                    accept_prob = prefix_prob
                    residual_mass = -1.0
                    if (
                        (step < NUM_SLOTS - 1)
                        & (prefix_prob > 0.0)
                        & (prefix_prob < 1.0)
                    ):
                        tp_next_off = (pid * NUM_SLOTS + step) * k_t
                        t_ids_n = tl.load(
                            TargetTopkIds + tp_next_off + offs_kt,
                            mask=mask_kt,
                            other=-1,
                        ).to(tl.int64)
                        t_prb_n = tl.load(
                            TargetTopkProbs + tp_next_off + offs_kt,
                            mask=mask_kt,
                            other=0.0,
                        ).to(tl.float32)
                        dp_next_off = (pid * (NUM_SLOTS - 1) + step) * k_sel
                        q_for_n = tl.zeros([BLOCK_KT], dtype=tl.float32)
                        for s0 in tl.static_range(0, K_SEL_ALIGNED, CHUNK_SEL):
                            offs_c = s0 + tl.arange(0, CHUNK_SEL)
                            mask_c = offs_c < k_sel
                            d_ids_c = tl.load(
                                DraftCandIds + dp_next_off + offs_c,
                                mask=mask_c,
                                other=-2,
                            ).to(tl.int64)
                            d_prb_c = tl.load(
                                DraftQRows + dp_next_off + offs_c,
                                mask=mask_c,
                                other=0.0,
                            ).to(tl.float32)
                            m2d = (
                                mask_kt[:, None]
                                & mask_c[None, :]
                                & (t_ids_n[:, None] == d_ids_c[None, :])
                            )
                            any_m = tl.max(m2d.to(tl.int32), axis=1) > 0
                            last_c = tl.max(tl.where(m2d, offs_c[None, :], -1), axis=1)
                            q_c = tl.sum(
                                tl.where(
                                    offs_c[None, :] == last_c[:, None],
                                    d_prb_c[None, :],
                                    0.0,
                                ),
                                axis=1,
                            )
                            q_for_n = tl.where(any_m, q_c, q_for_n)
                        q_for_n = tl.where(
                            (q_for_n >= 0.0) & (q_for_n <= 1.0), q_for_n, 0.0
                        )
                        diff_n = tl.where(
                            mask_kt,
                            tl.maximum(prefix_prob * t_prb_n - q_for_n, 0.0),
                            0.0,
                        )
                        residual_mass = tl.sum(diff_n, axis=0)
                        accept_prob = residual_mass / (
                            residual_mass + 1.0 - prefix_prob
                        )
                    if coin < accept_prob:
                        num_accept = step
                        residual_scale = prefix_prob
                        norm_sum = residual_mass
        cur_prob_row = num_accept
    else:
        step = 1
        continue_verifying = 1
        while (step < NUM_SLOTS) and (continue_verifying == 1):
            draft_token = tl.load(cand_ptr_base + step * stride_cand_s).to(tl.int64)
            tp_row_off = (pid * NUM_SLOTS + cur_prob_row) * k_t
            t_ids_s = tl.load(
                TargetTopkIds + tp_row_off + offs_kt, mask=mask_kt, other=-1
            ).to(tl.int64)
            t_prb_s = tl.load(
                TargetTopkProbs + tp_row_off + offs_kt, mask=mask_kt, other=0.0
            ).to(tl.float32)
            p = tl.sum(tl.where(t_ids_s == draft_token, t_prb_s, 0.0), axis=0)

            dp_row_off = (pid * (NUM_SLOTS - 1) + cur_prob_row) * k_sel
            q = 0.0
            for s0 in tl.static_range(0, K_SEL_ALIGNED, CHUNK_SEL):
                offs_c = s0 + tl.arange(0, CHUNK_SEL)
                mask_c = offs_c < k_sel
                d_ids_c = tl.load(
                    DraftCandIds + dp_row_off + offs_c, mask=mask_c, other=-2
                ).to(tl.int64)
                d_prb_c = tl.load(
                    DraftQRows + dp_row_off + offs_c, mask=mask_c, other=0.0
                ).to(tl.float32)
                mc = mask_c & (d_ids_c == draft_token)
                any_c = tl.max(mc.to(tl.int32), axis=0) > 0
                last_c = tl.max(tl.where(mc, offs_c, -1), axis=0)
                q_c = tl.sum(tl.where(offs_c == last_c, d_prb_c, 0.0), axis=0)
                q = tl.where(any_c, q_c, q)

            coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s).to(tl.float32)
            q_is_prob = (q > 0.0) & (q <= 1.0)
            if q_is_prob & (coin * q < p):
                num_accept += 1
                cur_prob_row = step
                step += 1
            else:
                continue_verifying = 0

    all_drafts_accepted = num_accept == (NUM_SLOTS - 1)
    coin_final = tl.load(UniformSamplesFinal + pid).to(tl.float32)

    tp_fin_off = (pid * NUM_SLOTS + cur_prob_row) * k_t
    t_ids_raw = tl.load(
        TargetTopkIds + tp_fin_off + offs_kt, mask=mask_kt, other=0
    ).to(tl.int64)
    t_ids = tl.where(mask_kt, t_ids_raw, pad_ids.to(tl.int64))
    t_probs = tl.load(
        TargetTopkProbs + tp_fin_off + offs_kt, mask=mask_kt, other=0.0
    ).to(tl.float32)

    if all_drafts_accepted:
        val_unsorted = tl.where(mask_kt, t_probs, 0.0)
    else:
        dp_fin_off = (pid * (NUM_SLOTS - 1) + cur_prob_row) * k_sel
        q_for_t = tl.zeros([BLOCK_KT], dtype=tl.float32)
        for s0 in tl.static_range(0, K_SEL_ALIGNED, CHUNK_SEL):
            offs_c = s0 + tl.arange(0, CHUNK_SEL)
            mask_c = offs_c < k_sel
            d_ids_c = tl.load(
                DraftCandIds + dp_fin_off + offs_c, mask=mask_c, other=-2
            ).to(tl.int64)
            d_prb_c = tl.load(
                DraftQRows + dp_fin_off + offs_c, mask=mask_c, other=0.0
            ).to(tl.float32)
            m2d = (
                mask_kt[:, None]
                & mask_c[None, :]
                & (t_ids[:, None] == d_ids_c[None, :])
            )
            any_m = tl.max(m2d.to(tl.int32), axis=1) > 0
            last_c = tl.max(tl.where(m2d, offs_c[None, :], -1), axis=1)
            q_c = tl.sum(
                tl.where(
                    offs_c[None, :] == last_c[:, None], d_prb_c[None, :], 0.0
                ),
                axis=1,
            )
            q_for_t = tl.where(any_m, q_c, q_for_t)
        q_for_t = tl.where((q_for_t >= 0.0) & (q_for_t <= 1.0), q_for_t, 0.0)
        diff = residual_scale * t_probs - q_for_t
        val_unsorted = tl.where(mask_kt & (diff > 0.0), diff, 0.0)

    val_bits = val_unsorted.to(tl.uint32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    packed_kv = (t_ids << 32) | val_bits
    sorted_kv = tl.sort(packed_kv, descending=False)
    sorted_ids = sorted_kv >> 32
    sorted_vals = (sorted_kv & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)

    if norm_sum < 0.0:
        norm_sum = tl.sum(sorted_vals, axis=0)

    target_u = coin_final * norm_sum
    cumsum = tl.cumsum(sorted_vals, axis=0)
    cand_mask = (sorted_ids < vocab_size) & (cumsum > target_u)
    has_match = tl.max(cand_mask.to(tl.int32), axis=0) > 0
    first_idx = tl.min(tl.where(cand_mask, offs_kt, BLOCK_KT), axis=0)
    matched_tok = tl.sum(tl.where(offs_kt == first_idx, sorted_ids, 0), axis=0)
    final_token = tl.where(has_match, matched_tok, vocab_size - 1)

    if HAS_CUTOFF:
        ell_r = tl.load(CutoffVerifyLens + pid).to(tl.int32) - 1
        capped = tl.minimum(num_accept, ell_r)
        trim = num_accept - capped
        bonus = tl.where(
            capped < num_accept,
            tl.load(cand_ptr_base + (capped + 1) * stride_cand_s).to(tl.int64),
            final_token,
        )
        tl.store(AcceptLenOut + pid, capped)
        tl.store(CapTrimOut + pid, trim)
        tl.store(BonusOut + pid, bonus)
    else:
        tl.store(AcceptLenOut + pid, num_accept)
        tl.store(BonusOut + pid, final_token)


def _accept_sampling_sparse_torch(
    *,
    candidates: torch.Tensor,
    target_topk_probs: torch.Tensor,
    target_topk_ids: torch.Tensor,
    draft_cand_ids: torch.Tensor,
    draft_q_rows: torch.Tensor,
    vocab_size: int,
    uniform_samples: torch.Tensor,
    uniform_samples_final: torch.Tensor,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, num_slots = candidates.shape
    device = candidates.device
    accept_len_out = torch.empty((bs,), dtype=torch.int32, device=device)
    bonus_out = torch.empty((bs,), dtype=torch.int64, device=device)
    cap_trim_out = torch.zeros((bs,), dtype=torch.int32, device=device)

    for b in range(bs):
        num_accept = 0
        residual_scale = 1.0
        norm_sum = -1.0

        def _lookup_p(row: int, tok: int) -> float:
            ids_r = target_topk_ids[b, row]
            prb_r = target_topk_probs[b, row]
            m = ids_r == tok
            return float(prb_r[m][0].item()) if bool(m.any()) else 0.0

        def _lookup_q(row: int, tok: int) -> float:
            ids_r = draft_cand_ids[b, row]
            prb_r = draft_q_rows[b, row]
            idx = (ids_r == tok).nonzero(as_tuple=False)
            return float(prb_r[int(idx[-1].item())].item()) if idx.numel() > 0 else 0.0

        def _lookup_q_vec(row: int, toks: torch.Tensor) -> torch.Tensor:
            q_vec = torch.zeros_like(toks, dtype=torch.float32)
            ids_r = draft_cand_ids[b, row]
            prb_r = draft_q_rows[b, row].float()
            for j in range(ids_r.shape[0]):
                q_vec = torch.where(toks == ids_r[j], prb_r[j], q_vec)
            return torch.where((q_vec >= 0.0) & (q_vec <= 1.0), q_vec, 0.0)

        if block_verification:
            prefix_prob = 1.0
            prefix_probs = []
            for step in range(1, num_slots):
                tok = int(candidates[b, step].item())
                p = _lookup_p(step - 1, tok)
                q = _lookup_q(step - 1, tok)
                if 0.0 < q <= 1.0:
                    prefix_prob = min(prefix_prob * p / q, 1.0)
                else:
                    prefix_prob = 0.0
                prefix_probs.append(prefix_prob)

            for step in range(num_slots - 1, 0, -1):
                if num_accept == 0:
                    pp = prefix_probs[step - 1]
                    coin = float(uniform_samples[b, step - 1].item())
                    if coin < pp:
                        accept_prob = pp
                        residual_mass = -1.0
                        if step < num_slots - 1 and 0.0 < pp < 1.0:
                            t_ids_n = target_topk_ids[b, step]
                            t_prb_n = target_topk_probs[b, step].float()
                            q_n = _lookup_q_vec(step, t_ids_n)
                            residual_mass = float(
                                torch.clamp(pp * t_prb_n - q_n, min=0.0).sum().item()
                            )
                            accept_prob = residual_mass / (residual_mass + 1.0 - pp)
                        if coin < accept_prob:
                            num_accept = step
                            residual_scale = pp
                            norm_sum = residual_mass
            cur_prob_row = num_accept
        else:
            cur_prob_row = 0
            for step in range(1, num_slots):
                tok = int(candidates[b, step].item())
                p = _lookup_p(cur_prob_row, tok)
                q = _lookup_q(cur_prob_row, tok)
                coin = float(uniform_samples[b, step - 1].item())
                if 0.0 < q <= 1.0 and coin * q < p:
                    num_accept += 1
                    cur_prob_row = step
                else:
                    break

        t_ids = target_topk_ids[b, cur_prob_row].to(torch.int64)
        t_probs = target_topk_probs[b, cur_prob_row].float()
        if num_accept == num_slots - 1:
            vals = t_probs
        else:
            q_vec = _lookup_q_vec(cur_prob_row, t_ids)
            vals = torch.clamp(residual_scale * t_probs - q_vec, min=0.0)

        order = torch.argsort(t_ids)
        sorted_ids = t_ids[order]
        sorted_vals = vals[order]
        if norm_sum < 0.0:
            norm_sum = float(sorted_vals.sum().item())
        target_u = float(uniform_samples_final[b].item()) * norm_sum
        csum = torch.cumsum(sorted_vals, dim=0)
        matches = (sorted_ids < vocab_size) & (csum > target_u)
        if bool(matches.any()):
            first_idx = int(matches.nonzero(as_tuple=False)[0].item())
            final_tok = int(sorted_ids[first_idx].item())
        else:
            final_tok = int(vocab_size - 1)

        if cutoff_verify_lens is not None:
            ell_r = int(cutoff_verify_lens[b].item()) - 1
            capped = min(num_accept, ell_r)
            cap_trim_out[b] = num_accept - capped
            if capped < num_accept:
                bonus_out[b] = int(candidates[b, capped + 1].item())
            else:
                bonus_out[b] = final_tok
            accept_len_out[b] = capped
        else:
            accept_len_out[b] = num_accept
            bonus_out[b] = final_tok

    return accept_len_out, bonus_out, cap_trim_out


def accept_sampling_sparse(
    *,
    candidates: torch.Tensor,
    target_topk_probs: torch.Tensor,
    target_topk_ids: torch.Tensor,
    draft_cand_ids: torch.Tensor,
    draft_q_rows: torch.Tensor,
    vocab_size: int,
    gamma: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    block_verification: bool = False,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_final: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact speculative chain/block verification directly on sparse top-k support."""
    bs, num_slots = candidates.shape
    device = candidates.device
    uniform_width = candidates.shape[1] if _is_npu else gamma
    if uniform_samples is None:
        uniform_samples = torch.rand(
            (bs, uniform_width), dtype=torch.float32, device=device
        )
    if uniform_samples_final is None:
        uniform_samples_final = torch.rand((bs,), dtype=torch.float32, device=device)

    if not candidates.is_cuda or _is_npu:
        return _accept_sampling_sparse_torch(
            candidates=candidates,
            target_topk_probs=target_topk_probs,
            target_topk_ids=target_topk_ids,
            draft_cand_ids=draft_cand_ids,
            draft_q_rows=draft_q_rows,
            vocab_size=int(vocab_size),
            uniform_samples=uniform_samples,
            uniform_samples_final=uniform_samples_final,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
        )

    k_t = int(target_topk_probs.shape[-1])
    k_sel = int(draft_cand_ids.shape[-1])
    tp_probs = target_topk_probs.float().contiguous()
    tp_ids = target_topk_ids.contiguous()
    dp_ids = draft_cand_ids.contiguous()
    dp_probs = draft_q_rows.float().contiguous()
    uni_fin = uniform_samples_final.float().contiguous()

    accept_len_out = torch.empty((bs,), dtype=torch.int32, device=device)
    bonus_out = torch.empty((bs,), dtype=torch.int64, device=device)
    has_cutoff = cutoff_verify_lens is not None
    cap_trim_out = (
        torch.empty((bs,), dtype=torch.int32, device=device)
        if has_cutoff
        else torch.zeros((bs,), dtype=torch.int32, device=device)
    )
    cutoff_ptr = cutoff_verify_lens.contiguous() if has_cutoff else accept_len_out

    block_kt = max(16, triton.next_power_of_2(k_t))
    chunk_sel = min(max(16, triton.next_power_of_2(k_sel)), 32)
    k_sel_aligned = triton.cdiv(max(1, k_sel), chunk_sel) * chunk_sel

    _sparse_speculative_sampling_kernel[(bs,)](
        accept_len_out,
        bonus_out,
        cap_trim_out,
        candidates,
        tp_probs,
        tp_ids,
        dp_ids,
        dp_probs,
        uniform_samples,
        uni_fin,
        cutoff_ptr,
        candidates.stride(0),
        candidates.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        k_t,
        k_sel,
        int(vocab_size),
        NUM_SLOTS=int(num_slots),
        BLOCK_KT=block_kt,
        K_SEL_ALIGNED=k_sel_aligned,
        CHUNK_SEL=chunk_sel,
        BLOCK_VERIFICATION=bool(block_verification),
        HAS_CUTOFF=has_cutoff,
        num_warps=4,
    )
    return accept_len_out, bonus_out, cap_trim_out


try:
    from flashinfer.sampling import softmax as _flashinfer_softmax
except ImportError:
    _flashinfer_softmax = None


# Not sampling.softmax: the FlashInfer and Triton paths are not bitwise torch.softmax(x / t).
class SoftmaxTemp:
    @classmethod
    def execute(cls, *args, **kwargs) -> torch.Tensor:
        if not inputs_on_cuda(*args, **kwargs):
            return cls.torch(*args, **kwargs)
        if _flashinfer_softmax is not None:
            return cls.flashinfer(*args, **kwargs)
        return cls.triton(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        rows_per_request: int,
    ) -> torch.Tensor:
        return softmax_temp(
            logits=logits,
            temperatures=temperatures,
            rows_per_request=rows_per_request,
        )

    @classmethod
    def triton(
        cls,
        *,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        rows_per_request: int,
    ) -> torch.Tensor:
        return softmax_temp_triton(
            logits=logits,
            temperatures=temperatures,
            rows_per_request=rows_per_request,
        )

    @classmethod
    def flashinfer(
        cls,
        *,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        rows_per_request: int,
    ) -> torch.Tensor:
        return softmax_temp_flashinfer(
            logits=logits,
            temperatures=temperatures,
            rows_per_request=rows_per_request,
        )


def softmax_temp(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    num_rows = logits.shape[0]
    bs = num_rows // rows_per_request
    assert bs * rows_per_request == num_rows, (
        f"num_rows {num_rows} not divisible by rows_per_request {rows_per_request}"
    )
    temp_per_row = torch.repeat_interleave(
        temperatures.reshape(bs).to(torch.float32), rows_per_request, dim=0
    )
    scaled = logits.to(torch.float32) / temp_per_row[:, None]
    return torch.softmax(scaled, dim=-1)


@triton.jit
def _softmax_temp_kernel(
    logits_ptr,
    temp_ptr,
    out_ptr,
    vocab,
    rows_per_request,
    logits_row_stride,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    temp = tl.load(temp_ptr + row // rows_per_request).to(tl.float32)
    base = logits_ptr + row.to(tl.int64) * logits_row_stride
    out_base = out_ptr + row.to(tl.int64) * vocab

    row_max = -float("inf")
    for v0 in range(0, vocab, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < vocab
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        x = x / temp
        row_max = tl.maximum(row_max, tl.max(x, axis=0))

    sum_exp = 0.0
    for v0 in range(0, vocab, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < vocab
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        x = x / temp
        e = tl.exp(x - row_max)
        e = tl.where(vmask, e, 0.0)
        sum_exp += tl.sum(e, axis=0)

    for v0 in range(0, vocab, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < vocab
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        x = x / temp
        e = tl.exp(x - row_max)
        tl.store(out_base + offs, e / sum_exp, mask=vmask)


def softmax_temp_triton(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    num_rows, vocab = logits.shape[0], logits.shape[-1]
    bs = num_rows // rows_per_request
    assert bs * rows_per_request == num_rows, (
        f"num_rows {num_rows} not divisible by rows_per_request {rows_per_request}"
    )
    temperatures = temperatures.reshape(bs).to(torch.float32).contiguous()
    out = torch.empty((num_rows, vocab), dtype=torch.float32, device=logits.device)
    BLOCK_V = 4096
    _softmax_temp_kernel[(num_rows,)](
        logits,
        temperatures,
        out,
        vocab,
        rows_per_request,
        logits.stride(0),
        BLOCK_V=BLOCK_V,
    )
    return out


def softmax_temp_flashinfer(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    if _flashinfer_softmax is None:
        raise RuntimeError(
            "softmax_temp_flashinfer requires flashinfer.sampling.softmax, "
            "which is unavailable in this environment"
        )
    num_rows, vocab = logits.shape[0], logits.shape[-1]
    bs = num_rows // rows_per_request
    assert bs * rows_per_request == num_rows, (
        f"num_rows {num_rows} not divisible by rows_per_request {rows_per_request}"
    )
    temp_per_row = torch.repeat_interleave(
        temperatures.reshape(bs).to(torch.float32), rows_per_request, dim=0
    ).contiguous()
    logits_2d = logits.to(torch.float32).contiguous()
    return _flashinfer_softmax(logits=logits_2d, temperature=temp_per_row)


class MixedAcceptSelectResult(msgspec.Struct):
    correct_len: torch.Tensor
    bonus: torch.Tensor
    cap_trim_lens: torch.Tensor


class SelectMixedAccept:
    @classmethod
    def execute(cls, *args, **kwargs) -> MixedAcceptSelectResult:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        greedy_mask: torch.Tensor,
        greedy_len: torch.Tensor,
        greedy_bonus: torch.Tensor,
        greedy_trim: torch.Tensor,
        sampling_len: torch.Tensor,
        sampling_bonus: torch.Tensor,
        sampling_trim: torch.Tensor,
    ) -> MixedAcceptSelectResult:
        return select_mixed_accept(
            greedy_mask=greedy_mask,
            greedy_len=greedy_len,
            greedy_bonus=greedy_bonus,
            greedy_trim=greedy_trim,
            sampling_len=sampling_len,
            sampling_bonus=sampling_bonus,
            sampling_trim=sampling_trim,
        )

    @classmethod
    def triton(
        cls,
        *,
        greedy_mask: torch.Tensor,
        greedy_len: torch.Tensor,
        greedy_bonus: torch.Tensor,
        greedy_trim: torch.Tensor,
        sampling_len: torch.Tensor,
        sampling_bonus: torch.Tensor,
        sampling_trim: torch.Tensor,
    ) -> MixedAcceptSelectResult:
        return select_mixed_accept_triton(
            greedy_mask=greedy_mask,
            greedy_len=greedy_len,
            greedy_bonus=greedy_bonus,
            greedy_trim=greedy_trim,
            sampling_len=sampling_len,
            sampling_bonus=sampling_bonus,
            sampling_trim=sampling_trim,
        )


def select_mixed_accept(
    *,
    greedy_mask: torch.Tensor,
    greedy_len: torch.Tensor,
    greedy_bonus: torch.Tensor,
    greedy_trim: torch.Tensor,
    sampling_len: torch.Tensor,
    sampling_bonus: torch.Tensor,
    sampling_trim: torch.Tensor,
) -> MixedAcceptSelectResult:
    correct_len = torch.where(
        greedy_mask, greedy_len.to(sampling_len.dtype), sampling_len
    )
    bonus = torch.where(greedy_mask, greedy_bonus, sampling_bonus)
    cap_trim_lens = torch.where(
        greedy_mask, greedy_trim.to(sampling_trim.dtype), sampling_trim
    )
    return MixedAcceptSelectResult(
        correct_len=correct_len, bonus=bonus, cap_trim_lens=cap_trim_lens
    )


@triton.jit
def _mixed_accept_select_kernel(
    greedy_mask_ptr,
    greedy_len_ptr,
    greedy_bonus_ptr,
    greedy_trim_ptr,
    sampling_len_ptr,
    sampling_bonus_ptr,
    sampling_trim_ptr,
    correct_len_ptr,
    bonus_ptr,
    cap_trim_ptr,
    bs,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < bs
    is_greedy = tl.load(greedy_mask_ptr + offs, mask=mask, other=0) != 0

    g_len = tl.load(greedy_len_ptr + offs, mask=mask, other=0)
    s_len = tl.load(sampling_len_ptr + offs, mask=mask, other=0)
    tl.store(correct_len_ptr + offs, tl.where(is_greedy, g_len, s_len), mask=mask)

    g_bonus = tl.load(greedy_bonus_ptr + offs, mask=mask, other=0)
    s_bonus = tl.load(sampling_bonus_ptr + offs, mask=mask, other=0)
    tl.store(bonus_ptr + offs, tl.where(is_greedy, g_bonus, s_bonus), mask=mask)

    g_trim = tl.load(greedy_trim_ptr + offs, mask=mask, other=0)
    s_trim = tl.load(sampling_trim_ptr + offs, mask=mask, other=0)
    tl.store(cap_trim_ptr + offs, tl.where(is_greedy, g_trim, s_trim), mask=mask)


def select_mixed_accept_triton(
    *,
    greedy_mask: torch.Tensor,
    greedy_len: torch.Tensor,
    greedy_bonus: torch.Tensor,
    greedy_trim: torch.Tensor,
    sampling_len: torch.Tensor,
    sampling_bonus: torch.Tensor,
    sampling_trim: torch.Tensor,
) -> MixedAcceptSelectResult:
    bs = greedy_mask.shape[0]
    device = greedy_mask.device

    correct_len = torch.empty(bs, dtype=sampling_len.dtype, device=device)
    bonus = torch.empty(bs, dtype=sampling_bonus.dtype, device=device)
    cap_trim_lens = torch.empty(bs, dtype=sampling_trim.dtype, device=device)
    BLOCK = 256
    _mixed_accept_select_kernel[(triton.cdiv(bs, BLOCK),)](
        greedy_mask,
        greedy_len,
        greedy_bonus,
        greedy_trim,
        sampling_len,
        sampling_bonus,
        sampling_trim,
        correct_len,
        bonus,
        cap_trim_lens,
        bs,
        BLOCK=BLOCK,
    )
    return MixedAcceptSelectResult(
        correct_len=correct_len, bonus=bonus, cap_trim_lens=cap_trim_lens
    )


class AcceptGreedy:
    @classmethod
    def execute(
        cls, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        candidates: torch.Tensor,
        target_logits: torch.Tensor,
        verify_num_draft_tokens: int,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
        fused_argmax: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return accept_greedy(
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            fused_argmax=fused_argmax,
        )

    @classmethod
    def triton(
        cls,
        *,
        candidates: torch.Tensor,
        target_logits: torch.Tensor,
        verify_num_draft_tokens: int,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
        fused_argmax: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return accept_greedy_triton(
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            fused_argmax=fused_argmax,
        )


def accept_greedy(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    fused_argmax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = candidates.shape[0]
    target_predict = _row_argmax(target_logits, fused=fused_argmax).view(
        bs, verify_num_draft_tokens
    )
    correct_len, bonus = compute_dflash_correct_drafts_and_bonus(
        candidates=candidates,
        target_predict=target_predict,
    )
    cap_trim_lens = torch.zeros_like(correct_len)
    if cutoff_verify_lens is not None:
        correct_len, cap_trim_lens = CapCorrectLen.execute(
            correct_len=correct_len, verify_lens=cutoff_verify_lens
        )
        row_ids = torch.arange(bs, device=target_predict.device)
        bonus = target_predict[row_ids, correct_len.to(torch.long)].to(torch.int64)
    return correct_len, bonus, cap_trim_lens


@triton.jit
def _gather_row_bonus_kernel(
    table_ptr,
    idx_ptr,
    out_ptr,
    cols,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    val = tl.load(table_ptr + offs * cols + idx, mask=mask, other=0)
    tl.store(out_ptr + offs, val.to(tl.int64), mask=mask)


def gather_row_bonus_triton(*, table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    bs, cols = table.shape
    table = table.contiguous()
    idx = idx.contiguous()
    out = torch.empty(bs, dtype=torch.int64, device=table.device)
    BLOCK = 256
    grid = (triton.cdiv(bs, BLOCK),)
    _gather_row_bonus_kernel[grid](table, idx, out, cols, bs, BLOCK=BLOCK)
    return out


def _row_argmax(logits: torch.Tensor, fused: bool = False) -> torch.Tensor:
    # torch.argmax uses one block per row; at few rows x wide vocab that is ~7x
    # off the memory the reduction touches. The fused kernel does not reproduce
    # torch.argmax's NaN selection, hence the opt-in.
    if (
        fused
        and logits.is_cuda
        and logits.dim() == 2
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and (
            logits.shape[0] <= 64
            or (logits.shape[0] <= 384 and logits.shape[1] >= 65536)
        )
        and logits.shape[1] >= 4096
    ):
        from sglang.kernels.ops.speculative.row_argmax import row_argmax

        return row_argmax(logits)
    return torch.argmax(logits, dim=-1)


def accept_greedy_triton(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    fused_argmax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = candidates.shape[0]
    target_predict = _row_argmax(target_logits, fused=fused_argmax).view(
        bs, verify_num_draft_tokens
    )
    correct_len, bonus = compute_dflash_correct_drafts_and_bonus(
        candidates=candidates,
        target_predict=target_predict,
    )
    cap_trim_lens = torch.zeros_like(correct_len)
    if cutoff_verify_lens is not None:
        correct_len, cap_trim_lens = CapCorrectLen.execute(
            correct_len=correct_len, verify_lens=cutoff_verify_lens
        )
        bonus = gather_row_bonus_triton(table=target_predict, idx=correct_len)
    return correct_len, bonus, cap_trim_lens


class FinalizeAcceptLensResult(msgspec.Struct):
    commit_lens: torch.Tensor
    new_seq_lens: torch.Tensor
    cap_trim_lens: torch.Tensor


class FinalizeAcceptLens:
    @classmethod
    def execute(cls, *args, **kwargs) -> FinalizeAcceptLensResult:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        correct_len: torch.Tensor,
        cap_trim_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> FinalizeAcceptLensResult:
        return finalize_accept_lens(
            correct_len=correct_len,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=prefix_lens,
        )

    @classmethod
    def triton(
        cls,
        *,
        correct_len: torch.Tensor,
        cap_trim_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> FinalizeAcceptLensResult:
        return finalize_accept_lens_triton(
            correct_len=correct_len,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=prefix_lens,
        )


def finalize_accept_lens(
    *,
    correct_len: torch.Tensor,
    cap_trim_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> FinalizeAcceptLensResult:
    commit_lens = correct_len.to(torch.int32) + 1
    new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
    return FinalizeAcceptLensResult(
        commit_lens=commit_lens,
        new_seq_lens=new_seq_lens,
        cap_trim_lens=cap_trim_lens.to(torch.int32),
    )


@triton.jit
def _finalize_accept_lens_kernel(
    correct_len_ptr,
    cap_trim_ptr,
    prefix_lens_ptr,
    commit_lens_ptr,
    new_seq_lens_ptr,
    cap_trim_out_ptr,
    bs,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < bs
    commit = tl.load(correct_len_ptr + offs, mask=mask, other=0).to(tl.int32) + 1
    prefix = tl.load(prefix_lens_ptr + offs, mask=mask, other=0)
    trim = tl.load(cap_trim_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.store(commit_lens_ptr + offs, commit, mask=mask)
    tl.store(new_seq_lens_ptr + offs, prefix + commit, mask=mask)
    tl.store(cap_trim_out_ptr + offs, trim, mask=mask)


def finalize_accept_lens_triton(
    *,
    correct_len: torch.Tensor,
    cap_trim_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> FinalizeAcceptLensResult:
    bs = correct_len.shape[0]
    device = correct_len.device

    commit_lens = torch.empty(bs, dtype=torch.int32, device=device)
    new_seq_lens = torch.empty(bs, dtype=prefix_lens.dtype, device=device)
    cap_trim_out = torch.empty(bs, dtype=torch.int32, device=device)
    BLOCK = 256
    _finalize_accept_lens_kernel[(triton.cdiv(bs, BLOCK),)](
        correct_len,
        cap_trim_lens,
        prefix_lens,
        commit_lens,
        new_seq_lens,
        cap_trim_out,
        bs,
        BLOCK=BLOCK,
    )
    return FinalizeAcceptLensResult(
        commit_lens=commit_lens,
        new_seq_lens=new_seq_lens,
        cap_trim_lens=cap_trim_out,
    )


class CapCorrectLen:
    @classmethod
    def execute(cls, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        correct_len: torch.Tensor,
        verify_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cap_correct_len(
            correct_len=correct_len,
            verify_lens=verify_lens,
        )

    @classmethod
    def triton(
        cls,
        *,
        correct_len: torch.Tensor,
        verify_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cap_correct_len_triton(
            correct_len=correct_len,
            verify_lens=verify_lens,
        )


def cap_correct_len(
    *,
    correct_len: torch.Tensor,
    verify_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ell_r = (verify_lens.to(device=correct_len.device) - 1).to(correct_len.dtype)
    capped = torch.minimum(correct_len, ell_r)
    cap_trim_lens = correct_len - capped
    return capped, cap_trim_lens


@triton.jit
def _cap_correct_len_kernel(
    correct_len_ptr,
    verify_lens_ptr,
    capped_ptr,
    trim_ptr,
    n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    cl = tl.load(correct_len_ptr + offs, mask=mask, other=0).to(tl.int64)
    vl = tl.load(verify_lens_ptr + offs, mask=mask, other=0).to(tl.int64)
    ell = vl - 1
    capped = tl.minimum(cl, ell)
    trim = cl - capped
    tl.store(capped_ptr + offs, capped, mask=mask)
    tl.store(trim_ptr + offs, trim, mask=mask)


def cap_correct_len_triton(
    *,
    correct_len: torch.Tensor,
    verify_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = correct_len.device
    correct_len = correct_len.contiguous()
    verify_lens = verify_lens.to(device=device).contiguous()
    n = correct_len.shape[0]
    capped = torch.empty_like(correct_len)
    trim = torch.empty_like(correct_len)
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _cap_correct_len_kernel[grid](
        correct_len, verify_lens, capped, trim, n, BLOCK=BLOCK
    )
    return capped, trim
