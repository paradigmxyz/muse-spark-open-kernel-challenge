"""Chain rejection with sparse prefix decisions and one materialized final row.

Target/draft supports, proposal lookups and block residual masses remain sparse.
Only the selected final residual is materialized as [B, V], instead of the
reference's [B, S, V] target and [B, S - 1, V] draft buffers. The final sampler
retains the reference's 4096-wide sum/CDF loops and warp count, avoiding the
inconsistent sum/scan rounding of the all-sparse experimental CDF.

The prefix recurrence and invalid-q guards are unchanged. Sparse block residual
reductions still reassociate FP32 additions within the reference's vocabulary
tiles; fixed-coin and independent distribution validation remain required.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["sample_sparse"]

# Vocabulary tile widths of the dense reference launch: final-row normaliser/CDF
# tiles, and the cap on block-verification residual tiles.
_REF_BLOCK_V = 4096
_REF_BLOCK_REDUCE_CAP = 32768
# Lane padding floor for the sparse rows (keeps tiny Kp/Kq off degenerate layouts).
_MIN_LANES = 16
# Rows are <= Kp + Kq lanes wide; one warp avoids a shared-memory round trip and
# barrier in each of the per-tile reductions.
_NUM_WARPS = 1


@triton.jit
def _load_sparse_row(ids_ptr, probs_ptr, stride_ids, stride_probs, n, LANES: tl.constexpr):
    """Lanes [0, n) of one sparse row; padding lanes get id -1 and probability 0."""
    lanes = tl.arange(0, LANES)
    live = lanes < n
    ids = tl.load(ids_ptr + lanes * stride_ids, mask=live, other=-1).to(tl.int32)
    probs = tl.load(probs_ptr + lanes * stride_probs, mask=live, other=0.0)
    return ids, probs, live


@triton.jit
def _prob_of(ids, probs, token):
    """Probability of ``token`` in a sparse row: its unique lane's value, else exactly 0."""
    return tl.sum(tl.where(ids == token, probs, 0.0), axis=0)


@triton.jit
def _draft_at_target(p_ids, p_live, q_ids, q_probs, q_live):
    """Raw q at every target lane (0 where absent), and the draft-only lanes."""
    same = (q_ids[:, None] == p_ids[None, :]) & q_live[:, None] & p_live[None, :]
    q_at_p = tl.sum(tl.where(same, q_probs[:, None], 0.0), axis=0)
    q_only = q_live & (tl.max(same.to(tl.int32), axis=1) == 0)
    return q_at_p, q_only


@triton.jit
def _tile_fold(p_tile, p_term, q_tile, q_term, NUM_TILES: tl.constexpr):
    """``acc = 0.0; for each vocabulary tile: acc += tile sum``, over the sparse lanes.

    Lanes with tile -1 (padding, duplicates) are excluded. Tiles without lanes add
    an exact 0, as the reference's all-zero tiles do.
    """
    total = 0.0
    for k in tl.static_range(NUM_TILES):
        tile_sum = tl.sum(tl.where(p_tile == k, p_term, 0.0), axis=0) + tl.sum(
            tl.where(q_tile == k, q_term, 0.0), axis=0
        )
        total += tile_sum
    return total


@triton.jit
def _block_residual_mass(
    p_ids_row,
    p_probs_row,
    stride_pi,
    stride_pp,
    KP,
    q_ids_row,
    q_probs_row,
    stride_qi,
    stride_qp,
    KQ,
    prefix_prob,
    KP_LANES: tl.constexpr,
    KQ_LANES: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
    NUM_RTILES: tl.constexpr,
):
    """sum_v max(prefix_prob * p[v] - q[v], 0) over the union support, raw (unguarded) q."""
    p_ids, p, p_live = _load_sparse_row(p_ids_row, p_probs_row, stride_pi, stride_pp, KP, KP_LANES)
    q_ids, q, q_live = _load_sparse_row(q_ids_row, q_probs_row, stride_qi, stride_qp, KQ, KQ_LANES)
    q_at_p, q_only = _draft_at_target(p_ids, p_live, q_ids, q, q_live)
    # Same expression as the reference; tl.maximum keeps its NaN handling for raw q.
    p_term = tl.maximum(prefix_prob * p - q_at_p, 0.0)
    # Draft-only tokens have p == 0: non-zero only for a negative (or -inf) raw q.
    q_term = tl.maximum(prefix_prob * tl.zeros_like(q) - q, 0.0)
    p_tile = tl.where(p_live, p_ids // BLOCK_REDUCE, -1)
    q_tile = tl.where(q_only, q_ids // BLOCK_REDUCE, -1)
    return _tile_fold(p_tile, p_term, q_tile, q_term, NUM_RTILES)


@triton.jit
def _sparse_chain_verify_kernel(
    AcceptLen,
    Residual,
    ResidualMass,
    Candidates,
    TargetIds,
    TargetProbs,
    DraftIds,
    DraftProbs,
    Uniforms,
    stride_cand_b,
    stride_cand_s,
    stride_ti_b,
    stride_ti_s,
    stride_ti_k,
    stride_tp_b,
    stride_tp_s,
    stride_tp_k,
    stride_di_b,
    stride_di_s,
    stride_di_k,
    stride_dp_b,
    stride_dp_s,
    stride_dp_k,
    stride_uni_b,
    stride_uni_s,
    KP,
    KQ,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    KP_LANES: tl.constexpr,
    KQ_LANES: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
    NUM_RTILES: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cand = Candidates + pid * stride_cand_b
    t_ids = TargetIds + pid * stride_ti_b
    t_probs = TargetProbs + pid * stride_tp_b
    d_ids = DraftIds + pid * stride_di_b
    d_probs = DraftProbs + pid * stride_dp_b
    uni = Uniforms + pid * stride_uni_b

    # p and q of every proposal (slot s is scored by row s - 1). These are pure
    # reads, so all of them are gathered before any accept decision.
    p_draft = ()
    q_draft = ()
    for step in tl.static_range(1, NUM_SLOTS):
        token = tl.load(cand + step * stride_cand_s).to(tl.int32)
        ids, probs, _ = _load_sparse_row(
            t_ids + (step - 1) * stride_ti_s,
            t_probs + (step - 1) * stride_tp_s,
            stride_ti_k,
            stride_tp_k,
            KP,
            KP_LANES,
        )
        p_draft += (_prob_of(ids, probs, token),)
        ids, probs, _ = _load_sparse_row(
            d_ids + (step - 1) * stride_di_s,
            d_probs + (step - 1) * stride_dp_s,
            stride_di_k,
            stride_dp_k,
            KQ,
            KQ_LANES,
        )
        q_draft += (_prob_of(ids, probs, token),)

    num_accept = 0
    residual_scale = 1.0
    norm_sum = -1.0

    if BLOCK_VERIFICATION:
        prefix_prob = 1.0
        prefix_probs = ()
        for step in tl.static_range(1, NUM_SLOTS):
            p = p_draft[step - 1]
            q = q_draft[step - 1]
            q_is_prob = (q > 0.0) & (q <= 1.0)
            prefix_prob = tl.where(q_is_prob, tl.minimum(prefix_prob * p / q, 1.0), 0.0)
            prefix_probs += (prefix_prob,)

        for step in tl.static_range(NUM_SLOTS - 1, 0, -1):
            if num_accept == 0:
                prefix_prob = prefix_probs[step - 1]
                coin = tl.load(uni + (step - 1) * stride_uni_s)
                # For normalized distributions h_i <= r_i; reject before scanning.
                if coin < prefix_prob:
                    accept_prob = prefix_prob
                    residual_mass = -1.0
                    if step < NUM_SLOTS - 1:
                        if (prefix_prob > 0.0) & (prefix_prob < 1.0):
                            residual_mass = _block_residual_mass(
                                t_ids + step * stride_ti_s,
                                t_probs + step * stride_tp_s,
                                stride_ti_k,
                                stride_tp_k,
                                KP,
                                d_ids + step * stride_di_s,
                                d_probs + step * stride_dp_s,
                                stride_di_k,
                                stride_dp_k,
                                KQ,
                                prefix_prob,
                                KP_LANES,
                                KQ_LANES,
                                BLOCK_REDUCE,
                                NUM_RTILES,
                            )
                            accept_prob = residual_mass / (residual_mass + 1.0 - prefix_prob)
                    if coin < accept_prob:
                        num_accept = step
                        residual_scale = prefix_prob
                        norm_sum = residual_mass
    else:
        for step in tl.static_range(1, NUM_SLOTS):
            if num_accept == step - 1:
                p = p_draft[step - 1]
                q = q_draft[step - 1]
                coin = tl.load(uni + (step - 1) * stride_uni_s)
                # A proposal token must have positive probability under its draft distribution.
                q_is_prob = (q > 0.0) & (q <= 1.0)
                if q_is_prob & (coin * q < p):
                    num_accept = step

    tl.store(AcceptLen + pid, num_accept)

    # Final sample on row num_accept. Draft rows stop at S - 2: with every
    # proposal accepted the draft row is empty (n = 0) and never addressed.
    all_accepted = num_accept == NUM_SLOTS - 1
    row = num_accept
    p_ids, p, p_live = _load_sparse_row(
        t_ids + row * stride_ti_s,
        t_probs + row * stride_tp_s,
        stride_ti_k,
        stride_tp_k,
        KP,
        KP_LANES,
    )
    q_ids, q, q_live = _load_sparse_row(
        d_ids + row * stride_di_s,
        d_probs + row * stride_dp_s,
        stride_di_k,
        stride_dp_k,
        tl.where(all_accepted, 0, KQ),
        KQ_LANES,
    )
    q_at_p, _ = _draft_at_target(p_ids, p_live, q_ids, q, q_live)
    # Treat any non-probability q (NaN, +-inf, negative, > 1) as 0, as the reference does.
    q_at_p = tl.where((q_at_p >= 0.0) & (q_at_p <= 1.0), q_at_p, 0.0)
    diff = residual_scale * p - q_at_p
    val = tl.where(all_accepted, p, tl.where(diff > 0.0, diff, 0.0))

    tl.store(Residual + pid * VOCAB_SIZE + p_ids, val, mask=p_live)
    tl.store(ResidualMass + pid, norm_sum)


@triton.jit
def _sample_materialized_residual(
    Bonus,
    Residual,
    ResidualMass,
    UniformsFinal,
    stride_unf_b,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    row = Residual + pid * VOCAB_SIZE
    norm_sum = tl.load(ResidualMass + pid)
    if norm_sum < 0.0:
        norm_sum = 0.0
        for v_start in range(0, VOCAB_SIZE, BLOCK_V):
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            val = tl.load(row + v_offsets, mask=v_offsets < VOCAB_SIZE, other=0.0)
            norm_sum += tl.sum(val)

    target_u = tl.load(UniformsFinal + pid * stride_unf_b) * norm_sum
    cum_sum = 0.0
    final_token = VOCAB_SIZE - 1
    found = 0
    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        if found == 0:
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            val = tl.load(row + v_offsets, mask=v_offsets < VOCAB_SIZE, other=0.0)
            block_cumsum = tl.cumsum(val, axis=0)
            total_cumsum = cum_sum + block_cumsum
            candidates_mask = total_cumsum > target_u
            if tl.max(candidates_mask, axis=0):
                match_idx = tl.argmax(candidates_mask.to(tl.int32), axis=0)
                final_token = v_start + match_idx
                found = 1
            cum_sum += tl.sum(val)
    tl.store(Bonus + pid, final_token.to(tl.int64))


def sample_sparse(
    candidates: torch.Tensor,
    target_ids: torch.Tensor,
    target_probs: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    uniforms: torch.Tensor,
    final_uniforms: torch.Tensor,
    vocab_size: int,
    block_verification: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chain verification on sparse supports; returns ``(accept_len, bonus)``.

    Args:
        candidates: int64 ``[B, S]``; slot 0 is the root, slots 1.. the proposals.
        target_ids / target_probs: int64 / fp32 ``[B, S, Kp]`` target support.
        draft_ids / draft_probs: int64 / fp32 ``[B, S - 1, Kq]`` draft support.
            Ids lie in ``[0, vocab_size)`` and are unique within a row; rows may be
            in any order and the two supports may overlap arbitrarily. Every token
            outside a row has probability exactly 0.
        uniforms: fp32 ``[B, S - 1]`` accept coins; ``final_uniforms``: fp32 ``[B]``.
        vocab_size: V; fallback bonus is ``V - 1``.
        block_verification: Algorithm 2 block verification, else token-wise.

    Returns:
        ``accept_len`` int32 ``[B]`` in ``[0, S - 1]`` and ``bonus`` int64 ``[B]``.
    """
    if candidates.dim() != 2:
        raise ValueError(f"candidates must be [B, S], got {tuple(candidates.shape)}")
    batch, num_slots = candidates.shape
    if num_slots < 2:
        raise ValueError(f"need S >= 2 slots, got {num_slots}")
    if target_ids.dim() != 3 or draft_ids.dim() != 3:
        raise ValueError("target_ids and draft_ids must be rank 3")
    kp = target_ids.shape[-1]
    kq = draft_ids.shape[-1]
    if kp < 1 or kq < 1:
        raise ValueError(f"need Kp >= 1 and Kq >= 1, got Kp={kp}, Kq={kq}")
    shapes = {
        "target_ids": (target_ids, (batch, num_slots, kp), torch.int64),
        "target_probs": (target_probs, (batch, num_slots, kp), torch.float32),
        "draft_ids": (draft_ids, (batch, num_slots - 1, kq), torch.int64),
        "draft_probs": (draft_probs, (batch, num_slots - 1, kq), torch.float32),
        "uniforms": (uniforms, (batch, num_slots - 1), torch.float32),
        "final_uniforms": (final_uniforms, (batch,), torch.float32),
    }
    if candidates.dtype != torch.int64:
        raise TypeError(f"candidates must be int64, got {candidates.dtype}")
    device = candidates.device
    for name, (tensor, shape, dtype) in shapes.items():
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must be {shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
        if tensor.device != device:
            raise ValueError(f"{name} is on {tensor.device}, candidates on {device}")
    vocab_size = int(vocab_size)
    if not 0 < vocab_size < 2**31:
        raise ValueError(f"vocab_size must be in [1, 2**31), got {vocab_size}")

    accept_len = torch.empty(batch, dtype=torch.int32, device=device)
    bonus = torch.empty(batch, dtype=torch.int64, device=device)
    if batch == 0:
        return accept_len, bonus

    block_reduce = min(triton.next_power_of_2(vocab_size), _REF_BLOCK_REDUCE_CAP)
    residual = torch.zeros((batch, vocab_size), dtype=torch.float32, device=device)
    residual_mass = torch.empty(batch, dtype=torch.float32, device=device)
    with torch.cuda.device(device):
        _sparse_chain_verify_kernel[(batch,)](
            accept_len,
            residual,
            residual_mass,
            candidates,
            target_ids,
            target_probs,
            draft_ids,
            draft_probs,
            uniforms,
            *candidates.stride(),
            *target_ids.stride(),
            *target_probs.stride(),
            *draft_ids.stride(),
            *draft_probs.stride(),
            *uniforms.stride(),
            kp,
            kq,
            NUM_SLOTS=num_slots,
            VOCAB_SIZE=vocab_size,
            KP_LANES=max(triton.next_power_of_2(kp), _MIN_LANES),
            KQ_LANES=max(triton.next_power_of_2(kq), _MIN_LANES),
            BLOCK_REDUCE=block_reduce,
            NUM_RTILES=triton.cdiv(vocab_size, block_reduce),
            BLOCK_VERIFICATION=bool(block_verification),
            num_warps=_NUM_WARPS,
        )
        _sample_materialized_residual[(batch,)](
            bonus,
            residual,
            residual_mass,
            final_uniforms,
            final_uniforms.stride(0),
            VOCAB_SIZE=vocab_size,
            BLOCK_V=_REF_BLOCK_V,
            num_warps=8 if block_verification and block_reduce > 4096 else 4,
        )
    return accept_len, bonus
