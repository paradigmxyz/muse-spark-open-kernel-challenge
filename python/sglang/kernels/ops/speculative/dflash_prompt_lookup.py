"""DFLASH prompt lookup: one program per request row splices a copy from the
row's own history into the draft tail."""

import torch
import triton
import triton.language as tl

@triton.jit
def _scalar(vec, offs, i):
    return tl.sum(tl.where(offs == i, vec, 0), axis=0)


@triton.jit
def _dflash_prompt_lookup_kernel(
    hist_ptr,
    hist_stride,
    hist_width,
    slots_ptr,
    prefix_ptr,
    draft_ptr,
    draft_stride,
    cand_ptr,
    q_ptr,
    min_match,
    enable,
    N: tl.constexpr,
    B: tl.constexpr,
    K: tl.constexpr,
    LMAX: tl.constexpr,
    SCAN: tl.constexpr,
    OCC: tl.constexpr,
    WRITE_SEL: tl.constexpr,
):
    b = tl.program_id(0)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    p = tl.load(prefix_ptr + b).to(tl.int64)
    row = hist_ptr + slot * hist_stride
    draft_row = draft_ptr + b * draft_stride
    offs = tl.arange(0, B)
    tail_cols = offs < B - 1
    anchor = tl.load(draft_row).to(tl.int32)

    # Up to OCC newest ends e < p whose N tokens equal the N ending at the anchor (at p). The copy
    k = tl.arange(0, LMAX)
    oidx = tl.arange(0, OCC)
    vb = tl.load(row + p - k, mask=(k > 0) & (p - k >= 0), other=-3)
    vb = tl.where(k == 0, anchor, vb)
    nexts = tl.full((OCC,), -1, tl.int32)
    cnt = tl.full((), 0, tl.int32)
    found = tl.full((), -1, tl.int64)
    length = tl.full((), -1, tl.int32)
    start = p - 1
    while (start >= N - 1) & (cnt < OCC):
        e = start - tl.arange(0, SCAN)
        live = e >= N - 1
        m = live & (tl.load(row + e, mask=live, other=-1) == anchor)
        # Most chunks hold no anchor: the other N - 1 columns load only when one does.
        if tl.max(m.to(tl.int32), axis=0) > 0:
            # Unchained loads: a masked chain would pay one L2 latency per token.
            for j in tl.static_range(1, N):
                want = tl.load(row + p - j)
                m = m & (tl.load(row + e - j, mask=live, other=-1) == want)
            while (cnt < OCC) & (tl.max(m.to(tl.int32), axis=0) > 0):
                ee = tl.max(tl.where(m, e, -1), axis=0)
                m = m & (e != ee)
                va = tl.load(row + ee - k, mask=ee - k >= 0, other=-1)
                ln = tl.min(tl.where((va == vb) & (ee - k >= 0), LMAX, k), axis=0)
                nx = tl.load(row + ee + 1, mask=ee + 1 < p, other=0)
                nx = tl.where(ee + 1 == p, anchor, nx)
                nexts = tl.where(oidx == cnt, nx, nexts)
                better = ln > length
                found = tl.where(better, ee, found)
                length = tl.where(better, ln, length)
                cnt += 1
        start -= SCAN
    hit = (cnt > 0) & (p >= N - 1)
    best_nx = tl.load(row + found + 1, mask=hit & (found + 1 < p), other=0)
    best_nx = tl.where(found + 1 == p, anchor, best_nx)
    agree = tl.sum(((oidx < cnt) & (nexts == best_nx)).to(tl.int32), axis=0)

    # Past the history the copy repeats with period p - found.
    period = tl.maximum(p - found, 1)
    src = found + 1 + offs % period
    cont = tl.load(row + src, mask=(offs < (B - 1) * hit) & (src < p), other=0)
    cont = tl.where((src == p) & (offs < (B - 1) * hit), anchor, cont)

    splice = hit & (length >= min_match) & (4 * agree >= 3 * cnt) & (enable != 0)
    drafted = tl.load(draft_row + 1 + offs, mask=tail_cols, other=0).to(tl.int32)
    chosen = tl.where(splice, cont, drafted)
    tl.store(draft_row + 1 + offs, chosen.to(tl.int64), mask=tail_cols & (offs < (B - 1) * splice))
    tl.store(row + p, anchor, mask=p < hist_width)
    tl.store(row + p + 1 + offs, chosen, mask=tail_cols & (p + 1 + offs < hist_width))

    # A spliced proposal is deterministic: a point-mass q keeps sampling exact.
    if WRITE_SEL:
        if splice:
            ks = tl.arange(0, K)
            for g in tl.static_range(0, B - 1):
                tok = _scalar(cont, offs, g)
                base = (b * (B - 1) + g) * K
                tl.store(cand_ptr + base + ks, tl.zeros((K,), tl.int64) + tok)
                tl.store(q_ptr + base + ks, tl.full((K,), 1.0, tl.float32))


def dflash_prompt_lookup(
    *,
    history: torch.Tensor,
    slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    min_match: int,
    enable: bool,
    search_len: int = 8,
    candidate_ids: torch.Tensor = None,
    q_rows: torch.Tensor = None,
) -> None:
    bs, block = draft_tokens.shape
    if bs == 0:
        return
    assert draft_tokens.stride(1) == 1 and history.stride(1) == 1
    write_sel = candidate_ids is not None
    if write_sel:
        assert candidate_ids.is_contiguous() and q_rows.is_contiguous()
        assert candidate_ids.shape[:2] == (bs, block - 1)
    _dflash_prompt_lookup_kernel[(bs,)](
        history,
        history.stride(0),
        int(history.shape[1]),
        slots,
        prefix_lens,
        draft_tokens,
        draft_tokens.stride(0),
        candidate_ids if write_sel else draft_tokens,
        q_rows if write_sel else prefix_lens,
        int(min_match),
        int(enable),
        N=int(search_len),
        B=int(block),
        K=int(candidate_ids.shape[2]) if write_sel else 1,
        LMAX=64,
        SCAN=2048,
        OCC=16,
        WRITE_SEL=write_sel,
        num_warps=8,
    )
