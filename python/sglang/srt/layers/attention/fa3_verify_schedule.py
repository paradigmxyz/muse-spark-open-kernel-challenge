"""One FA3 tile schedule per verify step, built on device and shared by the layers.

FA3 (sgl-attn f89bc23, prepare_varlen_num_blocks) splits row b of a varlen call into
s_b = clamp(ceil(nblk_b / bps), 1, S) pieces, bps = ceil(sum(nblk) * 1.1 * h_k / num_sm), with S from a host
heuristic that assumes even rows (2 at batch 30-32), and runs the tiles on num_sm persistent CTAs. Uneven rows
keep too few splits, and even rows spill one partial wave (h_k * sum(s) > num_sm at batch 14, 18, 24-28).
One launch writes the metadata FA3 reads for the step's full-layer call (program 0: splits | m-blocks | sorted
batch ids | heads in L2 | semaphore) and sliding-layer call (program 1: no sort): FA3's rule under the cap s_max
(57 on full layers, FA3's own host count on sliding ones), unless its tiles spill into a partial wave; then the tile
size w that fills k <= 4 whole waves, when f + k * (w + c) (in 128-key blocks) beats the rule's
f + waves * (max tile + c) by 8%. Sliding calls weigh the window's blocks. Every split count used is one FA3's
host heuristic picks on some batch (57 on full layers at batch 1).
"""
import functools
import math

import triton
import triton.language as tl


@triton.jit
def _sched(seqk_ptr, cuq_ptr, out_ptr, B, BR, NUM_SM, S_FULL, S_SWA, NB_CAP, SWA_OFF, BLOCK: tl.constexpr):
    HK: tl.constexpr = 2
    QPK: tl.constexpr = 8
    KBM: tl.constexpr = 64
    KBN: tl.constexpr = 128
    full = tl.program_id(0) == 0
    s_max = tl.where(full, S_FULL, S_SWA)
    i = tl.arange(0, BLOCK)
    valid = i < B
    sk = tl.load(seqk_ptr + i, mask=valid, other=0)
    q0 = tl.load(cuq_ptr + i, mask=valid, other=0)
    q1 = tl.load(cuq_ptr + i + 1, mask=valid, other=0)
    mb = tl.where(valid, ((q1 - q0) * QPK + KBM - 1) // KBM, 0)
    nb = tl.where(valid, (sk + KBN - 1) // KBN, 0)
    total = tl.sum(mb * nb, axis=0)
    # FA3 (--use_fast_math): int(ceilf(float(total) * 1.1f * float(h_k) / float(num_sm))), x / y = div.approx.
    tv = (nb * 0 + total).to(tl.float32) * 1.1 * HK
    tv = tl.inline_asm_elementwise("div.approx.ftz.f32 $0, $1, $2;", "=f,f,f",
                                   [tv, (nb * 0 + NUM_SM).to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1)
    bps = tl.maximum(tl.max(tl.ceil(tv), axis=0).to(tl.int32), 1)
    s = tl.maximum(tl.minimum((nb + bps - 1) // bps, s_max), 1)
    nbw = tl.where(full, nb, tl.minimum(nb, NB_CAP))
    tiles_s = HK * tl.sum(mb * s, axis=0)
    cost_s = 8 + ((tiles_s + NUM_SM - 1) // NUM_SM) * (tl.max(tl.where(valid, (nbw + s - 1) // s, 0), axis=0) + 4)
    # k = 1..4 whole waves at once: smallest w with h_k * sum(mb * max(ceil(nbw / w), 1)) <= k * num_sm.
    k = tl.arange(0, 4) + 1
    cap = k * NUM_SM
    nb_max = tl.max(nbw, axis=0)
    lo = tl.maximum(tl.maximum((HK * tl.sum(mb * nbw, axis=0) + cap - 1) // cap, 1), (nb_max + s_max - 1) // s_max)
    hi = tl.maximum(lo * 0 + nb_max, lo)
    for _ in tl.static_range(12):
        mid = (lo + hi) // 2
        t = HK * tl.sum(mb[None, :] * tl.maximum((nbw[None, :] + mid[:, None] - 1) // mid[:, None], 1), axis=1)
        lo = tl.where(t <= cap, lo, tl.minimum(mid + 1, hi))
        hi = tl.where(t <= cap, mid, hi)
    sw = tl.maximum((nbw[None, :] + lo[:, None] - 1) // lo[:, None], 1)
    fits = HK * tl.sum(mb[None, :] * sw, axis=1) <= cap
    cost = tl.where(fits, 8 + k * (tl.max(tl.where(valid[None, :], (nbw[None, :] + sw - 1) // sw, 0), axis=1) + 4),
                    1 << 24)
    best = tl.min(cost, axis=0)
    kb = tl.min(tl.where(cost == best, k, 5), axis=0)  # fewest waves among equal costs
    w = tl.sum(tl.where(k == kb, lo, 0), axis=0)
    use = best * 100 < 92 * cost_s
    s = tl.where(use, tl.minimum(tl.maximum((nbw + w - 1) // w, 1), s_max), s)
    nt = (nb + s - 1) // s
    nh = tl.where(tl.maximum(nt, 1) * 2 <= 512, 2, 1)  # min(heads whose K/V blocks fit 8 MB of L2, h_k), as FA3
    if full:
        key = tl.where(valid, nt * KBN - mb * KBM, -2147483647 - 1)
        before = (key[None, :] > key[:, None]) | ((key[None, :] == key[:, None]) & (i[None, :] < i[:, None]))
        rank = tl.sum(before.to(tl.int32), axis=1)
        tl.store(out_ptr + rank, s, mask=valid)
        tl.store(out_ptr + BR + rank, mb, mask=valid)
        tl.store(out_ptr + 2 * BR + rank, i, mask=valid)
        tl.store(out_ptr + 3 * BR + rank, nh, mask=valid)
        tl.store(out_ptr + 4 * BR + i, i * 0, mask=i == 0)
    else:
        o = out_ptr + SWA_OFF
        tl.store(o + i, s, mask=valid)
        tl.store(o + BR + i, mb, mask=valid)
        tl.store(o + 2 * BR + i, nh, mask=valid)
        tl.store(o + 3 * BR + i, i * 0, mask=i == 0)


FULL_MAX_SPLITS = 57  # FA3's own count at batch 1 (its host heuristic over 132 SMs)


@functools.lru_cache(maxsize=None)
def local_splits(batch: int, num_sm: int, window_left: int, q_len: int = 8) -> int:
    """FA3's host num_splits for the local verify call (heuristics.h num_splits_heuristic, varlen branch)."""
    total_mblocks = math.ceil(batch * q_len * 8 / 64) * 2
    nblk = math.ceil((window_left + 1 + 64) / 128)
    if total_mblocks >= 0.8 * num_sm or nblk <= 4:
        return 1
    top = min(128, num_sm, nblk)
    eff = [total_mblocks * s / num_sm / math.ceil(total_mblocks * s / num_sm) for s in range(1, top + 1)]
    return next(s for s in range(1, top + 1) if eff[s - 1] >= 0.85 * max(eff))


def build(cache_seqlens, cu_seqlens_q, out, num_sm, window_left=0):
    """Fill out with the full-layer schedule and, if window_left, the sliding one; no host sync, capturable.
    Returns (full schedule, sliding schedule or None, sliding num_splits)."""
    batch = cache_seqlens.shape[0]
    br = (batch + 3) // 4 * 4
    s_swa = local_splits(batch, num_sm, window_left) if window_left else 1
    _sched[(2 if window_left else 1,)](cache_seqlens, cu_seqlens_q, out, batch, br, num_sm, FULL_MAX_SPLITS, s_swa,
                                       (window_left + 8 + 127) // 128 + 1, 4 * br + 4,
                                       BLOCK=max(16, triton.next_power_of_2(batch)), num_warps=1)
    swa = out[4 * br + 4:7 * br + 5] if window_left else None
    return out[:4 * br + 1], swa, s_swa
