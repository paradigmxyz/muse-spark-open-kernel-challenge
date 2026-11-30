"""Prompt-lookup splice for DFlash spec-v2 (``SGLANG_DFLASH_LOOKUP``, default on).

After the DFlash drafter has filled the verify block ``[bonus, d1..d7]`` of a
request, find the longest suffix of the request's committed tokens (prompt +
generated, ending with the bonus token) that also occurs earlier in its own
history (capped at KMAX tokens, latest occurrence on ties). The tokens that
followed that occurrence, ``c1..c7``, are a second draft. Up to the first slot
``j`` where ``d`` and ``c`` disagree both drafts are identical, so the only
decision is which source fills slots ``j..7``. The lookup wins when its match
is at least ``KMIN`` tokens and either the drafter agreed with it on at least
``JMIN`` leading slots (the drafter is itself copying this span) or the match
is at least ``KLONG`` tokens long.

Only the *draft* changes: the target still verifies ``block_size`` tokens per
request and the accept rule only ever commits target tokens, so the output is
the target's own greedy sequence either way. The draft KV is materialised from
the target hidden states of the committed verify inputs, which are verified
tokens whatever their source, so it stays consistent.

Per decode step this is three fixed-grid Triton launches on the current
stream, with no host synchronisation and no host data: the token history lives
on the GPU in a ``[req_pool_rows, max_context]`` int32 table indexed like
``req_to_token``. The prompt (and any earlier output) is written once per
extend from the host ids the scheduler already holds; decode tokens are
appended on the GPU from the accept outputs.
"""
import logging
import os
from typing import Optional
import numpy as np
import torch
import triton
import triton.language as tl
logger = logging.getLogger(__name__)
_KMAX = 16
_MATCH_CHUNK = 1024
_KEY_SHIFT = 40
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default
def lookup_enabled() -> bool:
    v = os.environ.get("SGLANG_DFLASH_LOOKUP", "1").strip().lower()
    return v not in ("0", "false", "off", "no", "")
@triton.jit
def _lookup_match_kernel(
    hist_ptr,
    hist_stride,
    req_pool_ptr,
    prefix_lens_ptr,
    draft_ptr,
    draft_stride,
    best_ptr,
    KMAX: tl.constexpr,
    CHUNK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    L = tl.load(prefix_lens_ptr + b).to(tl.int64) + 1
    start = c.to(tl.int64) * CHUNK
    if start < L - 1:
        row = tl.load(req_pool_ptr + b).to(tl.int64)
        base = hist_ptr + row * hist_stride
        bonus = tl.load(draft_ptr + b * draft_stride).to(tl.int32)
        e = start + tl.arange(0, CHUNK).to(tl.int64)
        valid = e < L - 1
        tok = tl.load(base + e, mask=valid, other=-1)
        alive = valid & (tok == bonus)
        m = alive.to(tl.int32)
        for t in tl.static_range(1, KMAX):
            p = L - 1 - t
            pv = tl.load(base + tl.maximum(p, 0))
            pv = tl.where(p >= 0, pv, -2)
            q = e - t
            ok = alive & (q >= 0)
            tok = tl.load(base + q, mask=ok, other=-1)
            alive = ok & (tok == pv)
            m += alive.to(tl.int32)
        key = tl.where(m > 0, (m.to(tl.int64) << 40) | e, 0)
        best = tl.max(key, axis=0)
        if best > 0:
            tl.atomic_max(best_ptr + b, best)
@triton.jit
def _lookup_splice_kernel(
    hist_ptr,
    hist_stride,
    req_pool_ptr,
    prefix_lens_ptr,
    best_ptr,
    draft_ptr,
    draft_stride,
    used_ptr,
    kmin,
    klong,
    jmin,
    BLOCK: tl.constexpr,
    BP: tl.constexpr,
):
    b = tl.program_id(0)
    key = tl.load(best_ptr + b)
    tl.store(best_ptr + b, 0)
    m = (key >> 40).to(tl.int32)
    e = key & ((1 << 40) - 1)
    L = tl.load(prefix_lens_ptr + b).to(tl.int64) + 1
    row = tl.load(req_pool_ptr + b).to(tl.int64)
    o = tl.arange(0, BP)
    slot = (o >= 1) & (o < BLOCK)
    dptr = draft_ptr + b * draft_stride + o
    d = tl.load(dptr, mask=o < BLOCK, other=0)
    bonus = tl.sum(tl.where(o == 0, d, 0), axis=0)
    P = tl.maximum(L - 1 - e, 1)
    pos = e + 1 + ((o - 1).to(tl.int64) % P)
    pos = tl.where(slot, pos, 0)
    cv = tl.load(hist_ptr + row * hist_stride + pos, mask=slot & (m > 0), other=0)
    cv = tl.where(pos == L - 1, bonus, cv.to(d.dtype))
    diff = slot & (cv != d)
    j = tl.min(tl.where(diff, o, BLOCK), axis=0)
    use = (m >= kmin) & (((j - 1) >= jmin) | (m >= klong))
    tl.store(dptr, cv, mask=slot & use)
    tl.store(used_ptr + b, tl.where(use, m, -m))
@triton.jit
def _lookup_commit_kernel(
    hist_ptr,
    hist_stride,
    ncols,
    req_pool_ptr,
    prefix_lens_ptr,
    draft_ptr,
    draft_stride,
    tokens_ptr,
    tokens_stride,
    commit_lens_ptr,
    BP: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(req_pool_ptr + b).to(tl.int64)
    pre = tl.load(prefix_lens_ptr + b).to(tl.int64)
    n = tl.load(commit_lens_ptr + b)
    o = tl.arange(0, BP)
    base = hist_ptr + row * hist_stride
    bonus = tl.load(draft_ptr + b * draft_stride)
    if (pre >= 0) & (pre < ncols):
        tl.store(base + pre, bonus.to(tl.int32))
    pos = pre + 1 + o
    mask = (o < n) & (pos < ncols) & (pos >= 0)
    tok = tl.load(tokens_ptr + b * tokens_stride + o, mask=mask, other=0)
    tl.store(base + pos, tok.to(tl.int32), mask=mask)
def lookup_match_ref(hist, req_pool, prefix_lens, bonus, kmax=_KMAX):
    """(m, e) per request: best trailing-match length and its latest end."""
    out_m, out_e = [], []
    for b in range(len(prefix_lens)):
        row = hist[int(req_pool[b])].tolist()
        L = int(prefix_lens[b]) + 1
        seq = row[: L - 1] + [int(bonus[b])]
        best = (0, 0)
        for e in range(L - 1):
            m = 0
            while m < kmax and e - m >= 0 and seq[e - m] == seq[L - 1 - m]:
                m += 1
            if m > 0 and (m, e) >= best:
                best = (m, e)
        out_m.append(best[0])
        out_e.append(best[1])
    return out_m, out_e
def lookup_splice_ref(hist, req_pool, prefix_lens, draft, kmin, klong, jmin, kmax=_KMAX):
    """Reference splice of a CPU ``draft`` [bs, BLOCK]; returns (new_draft, used)."""
    draft = draft.clone()
    bs, block = draft.shape
    ms, es = lookup_match_ref(hist, req_pool, prefix_lens, draft[:, 0], kmax)
    used = []
    for b in range(bs):
        m, e = ms[b], es[b]
        if m == 0:
            used.append(0)
            continue
        L = int(prefix_lens[b]) + 1
        seq = hist[int(req_pool[b])].tolist()[: L - 1] + [int(draft[b, 0])]
        P = max(L - 1 - e, 1)
        c = [seq[e + 1 + ((o - 1) % P)] for o in range(1, block)]
        d = draft[b, 1:].tolist()
        j = next((o + 1 for o in range(block - 1) if c[o] != d[o]), block)
        use = m >= kmin and ((j - 1) >= jmin or m >= klong)
        if use:
            draft[b, 1:] = torch.tensor(c, dtype=draft.dtype)
        used.append(m if use else -m)
    return draft, used
class DFlashLookup:
    """Per-worker state: the GPU token history and the three launches per step."""
    def __init__(self, req_to_token: torch.Tensor, block_size: int, device):
        rows, cols = int(req_to_token.shape[0]), int(req_to_token.shape[1])
        self.block_size = int(block_size)
        self.kmin = max(1, _env_int("SGLANG_DFLASH_LOOKUP_KMIN", 4))
        self.klong = _env_int("SGLANG_DFLASH_LOOKUP_KLONG", 12)
        self.jmin = _env_int("SGLANG_DFLASH_LOOKUP_JMIN", 2)
        self.kmax = _KMAX
        self.device = device
        self.ncols = cols
        self.hist = torch.zeros((rows, cols), dtype=torch.int32, device=device)
        self.bp = triton.next_power_of_2(max(self.block_size, 2))
        self._best = None
        self.used = None
        self._rows = {}
        logger.info(
            "DFLASH lookup splice on: history %dx%d int32 (%.1f MB), kmin=%d klong=%d jmin=%d",
            rows, cols, rows * cols * 4 / 2**20, self.kmin, self.klong, self.jmin,
        )
    def _ensure(self, bs: int):
        if self._best is None or self._best.numel() < bs:
            cap = max(bs, 64)
            self._best = torch.zeros(cap, dtype=torch.int64, device=self.device)
            self.used = torch.zeros(cap, dtype=torch.int32, device=self.device)
    def record_prefill(self, reqs) -> None:
        """Writes history positions [0, extend_end) of every extended request."""
        flat, vals = [], []
        for req in reqs:
            kv = getattr(req, "kv", None)
            row = getattr(kv, "req_pool_idx", None)
            end = getattr(req, "extend_end", None)
            if row is None or end is None:
                continue
            ids = req.full_untruncated_fill_ids
            n = min(int(end), len(ids), self.ncols)
            rid = getattr(req, "rid", None)
            st = self._rows.get(row)
            lo = st[1] if (st is not None and st[0] == rid and st[1] <= n) else 0
            lo = min(lo, int(getattr(req, "prefix_len", lo) or 0))
            self._rows[row] = (rid, n)
            if n <= lo:
                continue
            try:
                a = np.frombuffer(ids, dtype=np.int64, count=n)[lo:]
            except (TypeError, ValueError):
                a = np.asarray(ids[lo:n], dtype=np.int64)
            flat.append(np.arange(lo, n, dtype=np.int64) + int(row) * self.ncols)
            vals.append(a.astype(np.int32))
        if not flat:
            return
        idx = torch.from_numpy(np.concatenate(flat)).pin_memory()
        val = torch.from_numpy(np.concatenate(vals)).pin_memory()
        self.hist.view(-1).index_copy_(
            0, idx.to(self.device, non_blocking=True), val.to(self.device, non_blocking=True)
        )
    def splice(self, draft_tokens, req_pool_indices, prefix_lens) -> Optional[torch.Tensor]:
        """In-place splice of ``draft_tokens`` [bs, block]; returns per-request match info."""
        bs = int(draft_tokens.shape[0])
        if bs == 0:
            return None
        assert draft_tokens.stride(1) == 1 and draft_tokens.shape[1] == self.block_size
        self._ensure(bs)
        _lookup_match_kernel[(bs, triton.cdiv(self.ncols, _MATCH_CHUNK))](
            self.hist, self.ncols, req_pool_indices, prefix_lens,
            draft_tokens, draft_tokens.stride(0), self._best,
            KMAX=self.kmax, CHUNK=_MATCH_CHUNK,
        )
        _lookup_splice_kernel[(bs,)](
            self.hist, self.ncols, req_pool_indices, prefix_lens, self._best,
            draft_tokens, draft_tokens.stride(0), self.used,
            self.kmin, self.klong, self.jmin, BLOCK=self.block_size, BP=self.bp,
        )
        return self.used[:bs]
    def record_commit(self, req_pool_indices, prefix_lens, draft_tokens, out_tokens, commit_lens) -> None:
        """Appends the step's bonus and committed tokens after the prefix."""
        bs = int(out_tokens.shape[0])
        if bs == 0:
            return
        _lookup_commit_kernel[(bs,)](
            self.hist, self.ncols, self.ncols, req_pool_indices, prefix_lens,
            draft_tokens, draft_tokens.stride(0), out_tokens, out_tokens.stride(0),
            commit_lens, BP=triton.next_power_of_2(max(int(out_tokens.shape[1]), 2)),
        )
