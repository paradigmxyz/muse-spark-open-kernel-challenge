"""Prompt lookup for DFlash: swap a row's 7-token draft chain for a copy from the request's own history.

A row switches to the copy only in copy mode: the lookup source continues the previous step's source, and that
step's lookup proposal agreed with every committed token. A per-request EMA of the lookup's gain over DFlash, scored
on committed tokens for both chains, turns the copy off where DFlash already copies.
The verify width, the graphs and the accept path are unchanged.
"""

import logging

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

PL_DRAFT = 7  # draft slots per row (block size 8 minus the bonus)
PL_CHUNK = 8192  # history positions scanned per program
PL_EMA_DECAY = 0.9
PL_EMA_INIT = 1.0  # optimistic: copy mode is tried until the committed tokens say otherwise
# counters: rows, copy-mode rows, lookup rows, correct drafts on lookup rows, correct drafts on DFlash rows,
# DFlash counterfactual on lookup rows, lookup counterfactual on copy-mode DFlash rows, copy-mode DFlash rows
PL_NUM_COUNTERS = 8


@triton.jit
def _pl_scan_kernel(
    hist_ptr, hist_len_ptr, req_idx_ptr, draft_ptr, best_ptr,
    hist_stride, draft_stride, num_chunks,
    CHUNK: tl.constexpr, BLOCK: tl.constexpr,
):
    # best[row, chunk, :] = latest end position in this chunk of an 8 / 4 / 2-token match of the row's suffix
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    slot = tl.load(req_idx_ptr + row).to(tl.int64)
    length = tl.load(hist_len_ptr + slot)
    h = hist_ptr + slot * hist_stride
    q0 = tl.load(draft_ptr + row * draft_stride).to(tl.int32)
    q1 = tl.load(h + length - 1, mask=length >= 1, other=-2)
    q2 = tl.load(h + length - 2, mask=length >= 2, other=-2)
    q3 = tl.load(h + length - 3, mask=length >= 3, other=-2)
    q4 = tl.load(h + length - 4, mask=length >= 4, other=-2)
    q5 = tl.load(h + length - 5, mask=length >= 5, other=-2)
    q6 = tl.load(h + length - 6, mask=length >= 6, other=-2)
    q7 = tl.load(h + length - 7, mask=length >= 7, other=-2)
    b8 = -1
    b4 = -1
    b2 = -1
    for off in range(0, CHUNK, BLOCK):
        e = chunk * CHUNK + off + tl.arange(0, BLOCK)
        live = e < length
        m2 = live & (tl.load(h + e, mask=live, other=-3) == q0)
        m2 = m2 & (tl.load(h + e - 1, mask=live & (e >= 1), other=-3) == q1)
        m4 = m2 & (tl.load(h + e - 2, mask=m2 & (e >= 2), other=-3) == q2)
        m4 = m4 & (tl.load(h + e - 3, mask=m4 & (e >= 3), other=-3) == q3)
        m8 = m4 & (tl.load(h + e - 4, mask=m4 & (e >= 4), other=-3) == q4)
        m8 = m8 & (tl.load(h + e - 5, mask=m8 & (e >= 5), other=-3) == q5)
        m8 = m8 & (tl.load(h + e - 6, mask=m8 & (e >= 6), other=-3) == q6)
        m8 = m8 & (tl.load(h + e - 7, mask=m8 & (e >= 7), other=-3) == q7)
        b8 = tl.maximum(b8, tl.max(tl.where(m8, e, -1), 0))
        b4 = tl.maximum(b4, tl.max(tl.where(m4, e, -1), 0))
        b2 = tl.maximum(b2, tl.max(tl.where(m2, e, -1), 0))
    base = best_ptr + (row * num_chunks + chunk) * 3
    tl.store(base, b8)
    tl.store(base + 1, b4)
    tl.store(base + 2, b2)


@triton.jit
def _pl_decide_kernel(
    hist_ptr, hist_len_ptr, req_idx_ptr, draft_ptr, best_ptr, allow_ptr,
    src_next_ptr, prev_full_ptr, ema_ptr,
    prop_ptr, dflash_ptr, row_src_ptr, row_len_ptr, row_use_ptr, row_copy_ptr, counters_ptr,
    hist_stride, draft_stride, num_chunks,
    NCHUNK_P2: tl.constexpr, NDRAFT: tl.constexpr, ENABLE_SWAP: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(req_idx_ptr + row).to(tl.int64)
    length = tl.load(hist_len_ptr + slot)
    h = hist_ptr + slot * hist_stride
    d = draft_ptr + row * draft_stride
    bonus = tl.load(d).to(tl.int32)
    src = tl.load(src_next_ptr + slot)
    prev_full = tl.load(prev_full_ptr + slot)
    ch = tl.arange(0, NCHUNK_P2)
    cm = ch < num_chunks
    best = best_ptr + (row * num_chunks + ch) * 3
    b8 = tl.max(tl.load(best, mask=cm, other=-1), 0)
    b4 = tl.max(tl.load(best + 1, mask=cm, other=-1), 0)
    b2 = tl.max(tl.load(best + 2, mask=cm, other=-1), 0)
    src_tok = tl.load(h + src - 1, mask=(src >= 1) & (src <= length), other=-3)
    fast = (prev_full != 0) & (src >= 1) & (src <= length) & (src_tok == bonus)
    c = tl.where(b8 >= 0, b8 + 1, tl.where(b4 >= 0, b4 + 1, tl.where(b2 >= 0, b2 + 1, -1)))
    n = tl.where(b8 >= 0, 8, tl.where(b4 >= 0, 4, tl.where(b2 >= 0, 2, 0)))
    c = tl.where(fast, src, c)
    n = tl.where(fast, 8, n)
    cont = (c >= 0) & (c == src)
    plen = tl.where(c >= 0, tl.minimum(NDRAFT, length + 1 - c), 0)
    copy = cont & (prev_full != 0) & (n >= 4) & (plen >= 1)
    use = copy & (tl.load(allow_ptr + row) != 0) & (tl.load(ema_ptr + slot) > 0.0)
    k = tl.arange(0, 8)
    km = k < NDRAFT
    pos = c + k
    tok = tl.where(pos < length, tl.load(h + pos, mask=(pos < length) & (pos >= 0) & km, other=-1), bonus)
    tok = tl.where(k < plen, tok, -1)
    dfl = tl.load(d + 1 + k, mask=km, other=-1).to(tl.int32)
    tl.store(prop_ptr + row * NDRAFT + k, tok, mask=km)
    tl.store(dflash_ptr + row * NDRAFT + k, dfl, mask=km)
    if ENABLE_SWAP:
        tl.store(d + 1 + k, tok.to(d.dtype.element_ty), mask=km & (k < plen) & use)
    tl.store(row_src_ptr + row, c)
    tl.store(row_len_ptr + row, plen)
    tl.store(row_use_ptr + row, use.to(tl.int32))
    tl.store(row_copy_ptr + row, copy.to(tl.int32))
    tl.atomic_add(counters_ptr + 0, copy.to(tl.int64) * 0 + 1)
    tl.atomic_add(counters_ptr + 1, copy.to(tl.int64))
    tl.atomic_add(counters_ptr + 2, use.to(tl.int64))


@triton.jit
def _pl_update_kernel(
    hist_ptr, hist_len_ptr, req_idx_ptr, cand_ptr, accept_ptr, bonus_ptr,
    src_next_ptr, prev_full_ptr, ema_ptr,
    prop_ptr, dflash_ptr, row_src_ptr, row_len_ptr, row_use_ptr, row_copy_ptr, counters_ptr,
    hist_stride, cand_stride, hist_cap,
    NDRAFT: tl.constexpr, EMA_DECAY: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(req_idx_ptr + row).to(tl.int64)
    length = tl.load(hist_len_ptr + slot)
    a = tl.load(accept_ptr + row).to(tl.int32)
    known = a + 1
    cr = cand_ptr + row * cand_stride
    k = tl.arange(0, 8)
    # append the verified prefix (bonus + accepted drafts); the new bonus is next step's suffix end
    cv = tl.load(cr + k, mask=k <= NDRAFT, other=0).to(tl.int32)
    wpos = length + k
    tl.store(hist_ptr + slot * hist_stride + wpos, cv, mask=(k < known) & (wpos < hist_cap))
    tl.store(hist_len_ptr + slot, tl.minimum(length + known, hist_cap))
    # committed continuation after the old bonus: accepted drafts, then the new bonus
    nb = tl.load(bonus_ptr + row).to(tl.int32)
    truth = tl.load(cr + 1 + k, mask=k < NDRAFT, other=-5).to(tl.int32)
    truth = tl.where(k == a, nb, truth)
    km = (k < NDRAFT) & (k < known)
    prop = tl.load(prop_ptr + row * NDRAFT + k, mask=k < NDRAFT, other=-1)
    dfl = tl.load(dflash_ptr + row * NDRAFT + k, mask=k < NDRAFT, other=-1)
    # matching prefix length = index of the first mismatch among the known positions
    m_lk = tl.min(tl.where(km & (prop == truth), 99, k), 0)
    m_lk = tl.minimum(m_lk, tl.minimum(known, NDRAFT))
    m_df = tl.min(tl.where(km & (dfl == truth), 99, k), 0)
    m_df = tl.minimum(m_df, tl.minimum(known, NDRAFT))
    c = tl.load(row_src_ptr + row)
    plen = tl.load(row_len_ptr + row)
    use = tl.load(row_use_ptr + row)
    copy = tl.load(row_copy_ptr + row)
    m_lk = tl.minimum(m_lk, plen)
    gain = tl.where(use != 0, a - m_df, m_lk - a).to(tl.float32)
    ema = tl.load(ema_ptr + slot)
    tl.store(ema_ptr + slot, tl.where(copy != 0, EMA_DECAY * ema + (1.0 - EMA_DECAY) * gain, ema))
    full = (plen == NDRAFT) & (m_lk == tl.minimum(known, NDRAFT))
    tl.store(prev_full_ptr + slot, full.to(tl.int32))
    keep = (c >= 0) & (m_lk >= 1) & (m_lk == tl.minimum(plen, known))
    tl.store(src_next_ptr + slot, tl.where(keep, c + known, -1))
    u = (use != 0).to(tl.int64)
    cp = (copy != 0).to(tl.int64)
    tl.atomic_add(counters_ptr + 3, u * a)
    tl.atomic_add(counters_ptr + 4, (1 - u) * a)
    tl.atomic_add(counters_ptr + 5, u * m_df)
    tl.atomic_add(counters_ptr + 6, cp * (1 - u) * m_lk)
    tl.atomic_add(counters_ptr + 7, cp * (1 - u))


class DFlashPromptLookup:
    """GPU token history per request slot plus the per-step propose / update kernels."""

    def __init__(self, num_slots: int, context_len: int, device: torch.device):
        self.device = device
        self.hist = torch.zeros((num_slots, context_len), dtype=torch.int32, device=device)
        self.hist_len = torch.zeros(num_slots, dtype=torch.int32, device=device)
        self.src_next = torch.full((num_slots,), -1, dtype=torch.int32, device=device)
        self.prev_full = torch.zeros(num_slots, dtype=torch.int32, device=device)
        self.ema = torch.full((num_slots,), PL_EMA_INIT, dtype=torch.float32, device=device)
        self.counters = torch.zeros(PL_NUM_COUNTERS, dtype=torch.int64, device=device)
        self.num_chunks = triton.cdiv(context_len, PL_CHUNK)
        self.slot_rid = [None] * num_slots
        self.rows = {}
        self.steps = 0
        self.log_interval = envs.SGLANG_DFLASH_PROMPT_LOOKUP_LOG_INTERVAL.get()
        self.counters_host = torch.zeros(PL_NUM_COUNTERS, dtype=torch.int64, pin_memory=True)
        self.counters_pending = False

    def _row_buffers(self, bs: int):
        buf = self.rows.get(bs)
        if buf is None:
            i32 = dict(dtype=torch.int32, device=self.device)
            buf = {
                "best": torch.empty((bs, self.num_chunks, 3), **i32),
                "prop": torch.empty((bs, PL_DRAFT), **i32),
                "dflash": torch.empty((bs, PL_DRAFT), **i32),
                "src": torch.empty(bs, **i32),
                "len": torch.empty(bs, **i32),
                "use": torch.empty(bs, **i32),
                "copy": torch.empty(bs, **i32),
            }
            self.rows[bs] = buf
        return buf

    def fill_prompts(self, reqs) -> None:
        """Copy each newly admitted request's tokens into its slot (once per request)."""
        for req in reqs:
            slot = req.req_pool_idx
            if self.slot_rid[slot] == req.rid:
                continue
            ids = (req.origin_input_ids + req.output_ids)[: self.hist.shape[1]]
            host = torch.tensor(ids, dtype=torch.int32).pin_memory()
            self.hist[slot, : len(ids)].copy_(host, non_blocking=True)
            self.hist_len[slot] = len(ids)
            self.src_next[slot] = -1
            self.prev_full[slot] = 0
            self.ema[slot] = PL_EMA_INIT
            self.slot_rid[slot] = req.rid

    def propose(self, draft_tokens: torch.Tensor, req_pool_indices: torch.Tensor, allow: torch.Tensor,
                swap: bool = True) -> torch.Tensor:
        """Overwrite draft_tokens[i, 1:] for copy-mode rows; returns the per-row lookup mask (int32)."""
        bs = draft_tokens.shape[0]
        buf = self._row_buffers(bs)
        req_idx = req_pool_indices[:bs]
        _pl_scan_kernel[(bs, self.num_chunks)](
            self.hist, self.hist_len, req_idx, draft_tokens, buf["best"],
            self.hist.stride(0), draft_tokens.stride(0), self.num_chunks,
            CHUNK=PL_CHUNK, BLOCK=1024, num_warps=4,
        )
        _pl_decide_kernel[(bs,)](
            self.hist, self.hist_len, req_idx, draft_tokens, buf["best"], allow,
            self.src_next, self.prev_full, self.ema,
            buf["prop"], buf["dflash"], buf["src"], buf["len"], buf["use"], buf["copy"], self.counters,
            self.hist.stride(0), draft_tokens.stride(0), self.num_chunks,
            NCHUNK_P2=triton.next_power_of_2(self.num_chunks), NDRAFT=PL_DRAFT, ENABLE_SWAP=swap, num_warps=1,
        )
        return buf["use"]

    def update(self, candidates: torch.Tensor, req_pool_indices: torch.Tensor, accept_len: torch.Tensor,
               bonus: torch.Tensor) -> None:
        bs = candidates.shape[0]
        buf = self._row_buffers(bs)
        _pl_update_kernel[(bs,)](
            self.hist, self.hist_len, req_pool_indices[:bs], candidates, accept_len, bonus,
            self.src_next, self.prev_full, self.ema,
            buf["prop"], buf["dflash"], buf["src"], buf["len"], buf["use"], buf["copy"], self.counters,
            self.hist.stride(0), candidates.stride(0), self.hist.shape[1],
            NDRAFT=PL_DRAFT, EMA_DECAY=PL_EMA_DECAY, num_warps=1,
        )
        self.steps += 1
        if self.log_interval > 0 and self.steps % self.log_interval == 0:
            self._log()

    def _log(self) -> None:
        # Prints the snapshot taken at the previous interval: no host sync on the step path.
        if self.counters_pending:
            c = self.counters_host.tolist()
            rows = max(c[0], 1)
            lk = max(c[2], 1)
            logger.info(
                "DFlash prompt lookup: rows %d, copy-mode %.1f%%, lookup-chosen %.1f%%, correct drafts per lookup row %.2f, "
                "per DFlash row %.2f, DFlash counterfactual on lookup rows %.2f, lookup counterfactual on copy-mode "
                "DFlash rows %.2f",
                c[0], 100.0 * c[1] / rows, 100.0 * c[2] / rows, c[3] / lk, c[4] / max(c[0] - c[2], 1),
                c[5] / lk, c[6] / max(c[7], 1),
            )
        self.counters_host.copy_(self.counters, non_blocking=True)
        self.counters_pending = True
