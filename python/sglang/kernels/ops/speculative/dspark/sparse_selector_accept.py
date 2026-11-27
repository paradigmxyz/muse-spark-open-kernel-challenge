"""Compact rejection sampling requires unique selector ids; FP32 CDF parity varies."""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

# Bound both residual matching [KT, KQ] and compact CDF [KT, KT] tiles.
_MAX_TILE = 1 << 14
_DECISION_BUFS: dict[tuple[torch.device, object], torch.Tensor] = {}
_DECISION_STEP: dict[tuple[torch.device, object], int] = {}


@triton.jit
def _sparse_selector_accept_kernel(
    Candidates,
    TopIds,
    TopProbs,
    SelIds,
    SelQ,
    Uniform,
    UniformFinal,
    Decision,
    stride_cand_b,
    stride_cand_s,
    stride_uni_b,
    top_k,
    sel_k,
    vocab_size,
    NUM_SLOTS: tl.constexpr,
    KT: tl.constexpr,
    KQ: tl.constexpr,
):
    pid = tl.program_id(0)
    kt = tl.arange(0, KT)
    kq = tl.arange(0, KQ)
    t_mask = kt < top_k
    q_mask = kq < sel_k
    top_base = pid * NUM_SLOTS * top_k
    sel_base = pid * (NUM_SLOTS - 1) * sel_k

    num_accept = 0
    alive = 1
    for step in tl.static_range(1, NUM_SLOTS):
        if alive == 1:
            row = step - 1
            draft = tl.load(Candidates + pid * stride_cand_b + step * stride_cand_s).to(
                tl.int64
            )
            tid = tl.load(TopIds + top_base + row * top_k + kt, mask=t_mask, other=-1)
            tp = tl.load(TopProbs + top_base + row * top_k + kt, mask=t_mask, other=0)
            p = tl.sum(tl.where(tid.to(tl.int64) == draft, tp.to(tl.float32), 0.0))
            sid = tl.load(SelIds + sel_base + row * sel_k + kq, mask=q_mask, other=-1)
            sq = tl.load(SelQ + sel_base + row * sel_k + kq, mask=q_mask, other=0)
            q = tl.sum(tl.where(sid.to(tl.int64) == draft, sq.to(tl.float32), 0.0))
            coin = tl.load(Uniform + pid * stride_uni_b + row)
            if (q > 0.0) & (q <= 1.0) & (coin * q < p):
                num_accept += 1
            else:
                alive = 0

    tid = tl.load(TopIds + top_base + num_accept * top_k + kt, mask=t_mask, other=-1)
    tid = tid.to(tl.int64)
    tp = tl.load(TopProbs + top_base + num_accept * top_k + kt, mask=t_mask, other=0)
    tp = tp.to(tl.float32)
    q_row = tl.minimum(num_accept, NUM_SLOTS - 2)
    sid = tl.load(SelIds + sel_base + q_row * sel_k + kq, mask=q_mask, other=-1)
    sq = tl.load(SelQ + sel_base + q_row * sel_k + kq, mask=q_mask, other=0)
    match = (tid[:, None] == sid.to(tl.int64)[None, :]) & q_mask[None, :]
    qt = tl.sum(tl.where(match, sq.to(tl.float32)[None, :], 0.0), axis=1)
    qt = tl.where((qt >= 0.0) & (qt <= 1.0), qt, 0.0)
    diff = tp - qt
    residual = tl.where(diff > 0.0, diff, 0.0)
    val = tl.where(num_accept == NUM_SLOTS - 1, tp, residual)
    val = tl.where(t_mask, val, 0.0)
    target_u = tl.load(UniformFinal + pid) * tl.sum(val)
    # Vocabulary-order CDF, but not the dense scan's FP32 summation topology.
    before = (tid[None, :] <= tid[:, None]) & t_mask[None, :]
    cum = tl.sum(tl.where(before, val[None, :], 0.0), axis=1)
    hit = (cum > target_u) & t_mask
    bonus = tl.min(tl.where(hit, tid, vocab_size - 1), axis=0)

    tl.store(Decision + pid, num_accept.to(tl.int64))
    tl.store(Decision + tl.num_programs(0) + pid, bonus)


def sparse_verify_target_topk(
    *,
    next_token_logits: torch.Tensor,
    sampling_info,
    draft_token_num: int,
    max_top_k: Optional[int],
    uniform_top_k_value: Optional[int],
    target_topk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    unit_temperature: bool = False,
    target_topk_prescaled: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return compact ``(ids, probs)``, or None for dense fallback.

    Raw preselection requires unit temperatures; scaled preselection is explicit.
    """
    if not bool(getattr(sampling_info, "need_top_k_sampling", True)):
        return None
    if target_topk is not None:
        if not (unit_temperature or target_topk_prescaled):
            return None
        topk_logits, topk_ids = target_topk
        max_top_k = int(topk_logits.shape[-1])
        if not target_topk_prescaled:
            topk_logits = (
                topk_logits.view(-1, draft_token_num, max_top_k)
                / sampling_info.temperatures.view(-1, 1, 1)
            ).view(-1, max_top_k)
    else:
        vocab_size = int(next_token_logits.shape[-1])
        if max_top_k is None:
            max_top_k = uniform_top_k_value
        if max_top_k is None:
            return None
        max_top_k = min(max(int(max_top_k), 1), vocab_size)
        if max_top_k >= vocab_size:
            return None
        expanded_temperature = torch.repeat_interleave(
            sampling_info.temperatures, draft_token_num, dim=0
        )
        scaled_logits = next_token_logits / expanded_temperature
        topk_logits, topk_ids = torch.topk(scaled_logits, k=max_top_k, dim=-1)
    if uniform_top_k_value is None or int(uniform_top_k_value) != max_top_k:
        repeated_top_ks = torch.repeat_interleave(
            sampling_info.top_ks, draft_token_num, dim=0
        ).clamp(min=1)
        ranks = torch.arange(max_top_k, device=topk_logits.device)[None, :]
        valid = ranks < repeated_top_ks.unsqueeze(1)
        topk_logits = topk_logits.masked_fill(~valid, float("-inf"))
    topk_probs = torch.softmax(topk_logits, dim=-1)
    if bool(getattr(sampling_info, "need_top_p_sampling", False)):
        from sglang.srt.speculative.dflash_utils import _dflash_top_p_renorm_prob

        topk_probs = _dflash_top_p_renorm_prob(
            topk_probs,
            torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),
        )
    return topk_ids, topk_probs


def sparse_selector_accept_fits(top_k: int, sel_k: int) -> bool:
    """Resource bound only; this does not establish bitwise CDF parity."""
    if top_k < 1 or sel_k < 1:
        return False
    block_t = triton.next_power_of_2(top_k)
    block_q = triton.next_power_of_2(sel_k)
    return block_t * block_q <= _MAX_TILE and block_t * block_t <= _MAX_TILE


def _dense_cdf_decision(
    candidates, top_ids, top_probs, candidate_ids, q_rows, uniform, uniform_final, vocab
):
    """Keep compact probabilities but execute stock's 4096-lane CDF topology."""
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )
    from sglang.srt.speculative.dflash_utils import _get_or_create_chain_verify_buffers

    bs, slots = candidates.shape
    target_probs = torch.zeros(
        (bs, slots, vocab), dtype=top_probs.dtype, device=candidates.device
    )
    target_probs.view(-1, vocab).scatter_(1, top_ids, top_probs)
    draft_probs = torch.zeros(
        (bs, slots - 1, vocab), dtype=torch.float32, device=candidates.device
    )
    draft_probs.scatter_(-1, candidate_ids, q_rows.float())
    retrieve, next_token, next_sibling, predicts, accept_index, accept_num = (
        _get_or_create_chain_verify_buffers(
            bs=bs, draft_token_num=slots, device=candidates.device
        )
    )
    chain_speculative_sampling_triton(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_num,
        candidates=candidates,
        retrive_index=retrieve,
        retrive_next_token=next_token,
        retrive_next_sibling=next_sibling,
        uniform_samples=uniform,
        uniform_samples_for_final_sampling=uniform_final,
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )
    rows = torch.arange(bs, device=candidates.device)
    bonus = predicts[accept_index[rows, accept_num.long()].long()]
    return torch.stack((accept_num.to(torch.int64), bonus.to(torch.int64)))


def sparse_selector_accept(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    sampling_info,
    max_top_k: Optional[int],
    uniform_top_k_value: Optional[int],
    target_topk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    vocab_size: Optional[int] = None,
    unit_temperature: bool = False,
    target_topk_prescaled: bool = False,
    dense_cdf: bool = False,
) -> Optional[torch.Tensor]:
    """Return int64 ``[2, bs]`` decisions, or None before RNG for dense fallback.

    Eager output storage is reused on the fourth subsequent call on this stream.
    """
    bs, num_slots = candidates.shape
    target = sparse_verify_target_topk(
        next_token_logits=target_logits,
        sampling_info=sampling_info,
        draft_token_num=num_slots,
        max_top_k=max_top_k,
        uniform_top_k_value=uniform_top_k_value,
        target_topk=target_topk,
        unit_temperature=unit_temperature,
        target_topk_prescaled=target_topk_prescaled,
    )
    if target is None:
        return None
    top_ids, top_probs = target
    top_k = int(top_ids.shape[-1])
    sel_k = int(candidate_ids.shape[-1])
    block_t = triton.next_power_of_2(top_k)
    block_q = triton.next_power_of_2(sel_k)
    if not sparse_selector_accept_fits(top_k, sel_k):
        return None
    device = candidates.device
    # Same draws, order and shapes as _accept_sampling_core.
    uniform = torch.rand((bs, num_slots - 1), dtype=torch.float32, device=device)
    uniform_final = torch.rand((bs,), dtype=torch.float32, device=device)
    vocab = int(target_logits.shape[-1]) if vocab_size is None else int(vocab_size)
    if dense_cdf:
        return _dense_cdf_decision(
            candidates, top_ids, top_probs, candidate_ids, q_rows,
            uniform, uniform_final, vocab,
        )
    stream, capturing = None, False
    if candidates.is_cuda:
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        decision = torch.empty((2, bs), dtype=torch.int64, device=device)
    else:
        key = (device, stream)
        ring = _DECISION_BUFS.get(key)
        stride = 2 * max(bs, 64)
        if ring is None or ring.shape[1] < stride:
            ring = torch.empty((4, stride), dtype=torch.int64, device=device)
            _DECISION_BUFS[key] = ring
            _DECISION_STEP[key] = 0
        slot = _DECISION_STEP[key] & 3
        _DECISION_STEP[key] = slot + 1
        decision = ring[slot, : 2 * bs].view(2, bs)
    _sparse_selector_accept_kernel[(bs,)](
        candidates,
        top_ids.contiguous(),
        top_probs.contiguous(),
        candidate_ids.contiguous(),
        q_rows.contiguous(),
        uniform,
        uniform_final,
        decision,
        candidates.stride(0),
        candidates.stride(1),
        uniform.stride(0),
        top_k,
        sel_k,
        vocab,
        NUM_SLOTS=num_slots,
        KT=block_t,
        KQ=block_q,
    )
    return decision
