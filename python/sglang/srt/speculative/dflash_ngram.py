# GPU prompt-lookup (n-gram) drafting merged into the DFlash chain.
#
# What it does: keeps every running request's token history on the GPU, in a static
# [req_pool_rows, context_len + 1] int32 buffer indexed like req_to_token (row = req pool
# slot, column = token position; the last column is a dump slot for masked writes).
# Each decode step a Triton kernel matches the last k tokens (k ladder K_MIN..6, longest
# k first, then the most recent occurrence) against the request's own history and
# proposes up to block_size - 1 continuation tokens. Rows whose match length reaches
# NGRAM_MIN_MATCH get the n-gram chain in place of DFlash's draft tokens, unless a guard says
# DFlash has been winning: after each verify, the chain that was not verified is scored against
# the committed tokens, and a per-request plus a global EMA of (n-gram - DFlash) accepted tokens
# gates the choice (serving/tests/sim_ngram.py shows the guard is what keeps the change from
# losing when DFlash already copies well). The verify width stays block_size, so no graph
# changes shape.
#
# Rules respected: drafting uses only the request's own tokens (prompt lookup / n-grams
# from the conversation); the DFlash drafter still runs with its released weights; the
# greedy verify is unchanged, so the committed tokens are the target argmax exactly as in
# stock. No host sync anywhere: every kernel has static shapes, the prompt part of the
# history is copied host->device from pinned memory (non_blocking), and nothing is read
# back to the host (contrast speculative/ngram_worker.py, whose .cpu() blocks).
# Any failure disables the feature (stock behaviour); the first use of each kernel is voted on by
# the TP group so that all ranks disable together (draft tokens must be identical on every rank).
from __future__ import annotations

import logging
from array import array
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU test environments
    triton = None
    tl = None

logger = logging.getLogger(__name__)

NGRAM_ENABLE = True
# Match-length ladder: longest k in [NGRAM_K_MIN, NGRAM_K_MAX] wins. K_MAX is fixed by the kernel.
NGRAM_K_MIN = 3
NGRAM_K_MAX = 6
# Use the n-gram chain for a row only when its match is at least this long; 5 and 6 tie in
# serving/tests/sim_ngram.py on SWE-Gym/OpenHands (re-tune on real traces).
NGRAM_MIN_MATCH = 5
# Gate on the measured advantage (per request + global EMA); off = use whenever the match is long.
NGRAM_ADAPTIVE = True
NGRAM_BETA_REQ = 0.5
NGRAM_BETA_GLOBAL = 0.95
# How far back to search (tokens); larger than the context means the whole history.
NGRAM_WINDOW = 1 << 20
# The torch fallback materializes [bs, window] tensors, so it searches a shorter window.
NGRAM_TORCH_WINDOW = 16384
NGRAM_NSPLIT = 32  # H200: 16.7-17.0 us at 32 rows x 120K vs 18.1 (16) and 22.6 (8)
NGRAM_BLOCK = 1024
# Refuse to allocate a history larger than this (bytes).
NGRAM_MAX_BYTES = 1 << 29
# >0: every N decode steps rank 0 logs (rows, commit) counters for n-gram vs DFlash rows.
# The copy is non_blocking into pinned memory and the value logged is the previous one.
NGRAM_LOG_EVERY = 0

_KEY_SHIFT = 32
_KEY_MASK = (1 << _KEY_SHIFT) - 1


def ngram_propose_ref(hist, L, k_min=NGRAM_K_MIN, k_max=NGRAM_K_MAX, n_draft=7, window=None):
    """Pure-python reference. hist[L] is the newest token. Returns (k, end, tokens) or None.

    The match is the longest k (k_min <= k <= k_max) with hist[e-k+1 .. e] == hist[L-k+1 .. L]
    for some e < L, ties broken by the most recent e. The proposal continues from e + 1,
    extended periodically with period L - e when it runs past L.
    """
    lo = max(0, L - window) if window else 0
    best = (-1, -1)
    for e in range(lo, L):
        n = 0
        while n < k_max and e - n >= 0 and hist[e - n] == hist[L - n]:
            n += 1
        if n >= k_min and (n, e) > best:
            best = (n, e)
    if best[0] < 0:
        return None
    n, e = best
    period = L - e
    return n, e, [hist[e + 1 + (j % period)] for j in range(n_draft)]


if triton is not None:

    @triton.jit
    def _ngram_search_kernel(
        hist_ptr,
        hist_stride,
        width,
        slots_ptr,
        lens_ptr,
        bonus_ptr,
        keys_ptr,
        window,
        K_MIN: tl.constexpr,
        NSPLIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        s = tl.program_id(1)
        slot = tl.load(slots_ptr + b).to(tl.int64)
        L = tl.load(lens_ptr + b).to(tl.int64)
        bonus = tl.load(bonus_ptr + b).to(tl.int32)
        row = hist_ptr + slot * hist_stride
        ok = L < width
        # Only split 0 writes position L; no program reads it (ends e < L, reads e - j < L).
        tl.store(row + L, bonus, mask=ok & (s == 0))
        s1 = tl.load(row + L - 1, mask=ok & (L >= 1), other=-2)
        s2 = tl.load(row + L - 2, mask=ok & (L >= 2), other=-2)
        s3 = tl.load(row + L - 3, mask=ok & (L >= 3), other=-2)
        s4 = tl.load(row + L - 4, mask=ok & (L >= 4), other=-2)
        s5 = tl.load(row + L - 5, mask=ok & (L >= 5), other=-2)
        lo = tl.maximum(L - window, 0)
        hi = tl.where(ok, L, lo)
        per = (hi - lo + NSPLIT - 1) // NSPLIT
        start = lo + s * per
        stop = tl.minimum(start + per, hi)
        best = tl.full((), -1, tl.int64)
        for t in range(start, stop, BLOCK):
            e = t + tl.arange(0, BLOCK).to(tl.int64)
            m = e < stop
            c = m & (tl.load(row + e, mask=m, other=-1) == bonus)
            n = c.to(tl.int64)
            c = c & (tl.load(row + e - 1, mask=c & (e >= 1), other=-1) == s1)
            n += c.to(tl.int64)
            c = c & (tl.load(row + e - 2, mask=c & (e >= 2), other=-1) == s2)
            n += c.to(tl.int64)
            c = c & (tl.load(row + e - 3, mask=c & (e >= 3), other=-1) == s3)
            n += c.to(tl.int64)
            c = c & (tl.load(row + e - 4, mask=c & (e >= 4), other=-1) == s4)
            n += c.to(tl.int64)
            c = c & (tl.load(row + e - 5, mask=c & (e >= 5), other=-1) == s5)
            n += c.to(tl.int64)
            key = tl.where(n >= K_MIN, (n << 32) + e, -1)
            best = tl.maximum(best, tl.max(key, axis=0))
        tl.store(keys_ptr + b * NSPLIT + s, best)

    @triton.jit
    def _ngram_merge_kernel(
        hist_ptr,
        hist_stride,
        width,
        slots_ptr,
        lens_ptr,
        keys_ptr,
        draft_ptr,
        draft_stride,
        alt_ptr,
        hit_ptr,
        used_ptr,
        adv_ptr,
        glob_ptr,
        min_match,
        ADAPTIVE: tl.constexpr,
        N_DRAFT: tl.constexpr,
        NSPLIT: tl.constexpr,
        DBLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        slot = tl.load(slots_ptr + b).to(tl.int64)
        L = tl.load(lens_ptr + b).to(tl.int64)
        keys = tl.load(keys_ptr + b * NSPLIT + tl.arange(0, NSPLIT))
        best = tl.max(keys, axis=0)
        n = best >> 32
        e = best & 0xFFFFFFFF
        hit = (best >= 0) & (n >= min_match) & (L < width)
        if ADAPTIVE:
            gate = tl.load(adv_ptr + slot) + tl.load(glob_ptr)
            use = hit & (gate >= 0)
        else:
            use = hit
        period = tl.maximum(L - e, 1)
        j = tl.arange(0, DBLOCK).to(tl.int64)
        jm = hit & (j < N_DRAFT)
        ng = tl.load(hist_ptr + slot * hist_stride + e + 1 + (j % period), mask=jm, other=0).to(tl.int64)
        df = tl.load(draft_ptr + b * draft_stride + 1 + j, mask=jm, other=0)
        tl.store(draft_ptr + b * draft_stride + 1 + j, ng, mask=jm & use)
        tl.store(alt_ptr + b * DBLOCK + j, tl.where(use, df, ng), mask=jm)
        tl.store(hit_ptr + b, hit.to(tl.int32))
        tl.store(used_ptr + b, use.to(tl.int32))

    @triton.jit
    def _ngram_commit_kernel(
        hist_ptr,
        hist_stride,
        width,
        slots_ptr,
        prefix_ptr,
        out_ptr,
        out_stride,
        commit_ptr,
        alt_ptr,
        hit_ptr,
        used_ptr,
        adv_ptr,
        glob_ptr,
        stats_ptr,
        bs,
        beta_req,
        beta_glob,
        UPDATE: tl.constexpr,
        BB: tl.constexpr,
        DBLOCK: tl.constexpr,
    ):
        # One program for the whole batch: the global EMA needs the batch mean.
        r = tl.arange(0, BB)
        rm = r < bs
        slot = tl.load(slots_ptr + r, mask=rm, other=0).to(tl.int64)
        prefix = tl.load(prefix_ptr + r, mask=rm, other=0).to(tl.int64)
        c = tl.load(commit_ptr + r, mask=rm, other=0).to(tl.int64)
        j = tl.arange(0, DBLOCK).to(tl.int64)
        pos = prefix[:, None] + 1 + j[None, :]
        m = rm[:, None] & (j[None, :] < c[:, None]) & (pos < width)
        tok = tl.load(out_ptr + r[:, None] * out_stride + j[None, :], mask=rm[:, None], other=0)
        tl.store(hist_ptr + slot[:, None] * hist_stride + pos, tok.to(tl.int32), mask=m)
        if UPDATE:
            hit = tl.load(hit_ptr + r, mask=rm, other=0) != 0
            used = tl.load(used_ptr + r, mask=rm, other=0).to(tl.int64)
            alt = tl.load(alt_ptr + r[:, None] * DBLOCK + j[None, :], mask=rm[:, None], other=-1)
            bad = (alt != tok) | (j[None, :] >= c[:, None])
            m_alt = tl.min(tl.where(bad, j[None, :], DBLOCK), axis=1)
            est = tl.where(used != 0, (c - 1) - m_alt, m_alt - (c - 1)).to(tl.float32)
            adv = tl.load(adv_ptr + slot, mask=rm & hit, other=0.0)
            tl.store(adv_ptr + slot, beta_req * adv + (1.0 - beta_req) * est, mask=rm & hit)
            nhit = tl.sum(hit.to(tl.float32), axis=0)
            mean = tl.sum(tl.where(hit, est, 0.0), axis=0) / tl.maximum(nhit, 1.0)
            g = tl.load(glob_ptr)
            tl.store(glob_ptr, tl.where(nhit > 0, beta_glob * g + (1.0 - beta_glob) * mean, g))
            u = used * rm.to(tl.int64)
            tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + tl.sum(u, axis=0))
            tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + tl.sum(u * c, axis=0))
            v = (1 - used) * rm.to(tl.int64)
            tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + tl.sum(v, axis=0))
            tl.store(stats_ptr + 3, tl.load(stats_ptr + 3) + tl.sum(v * c, axis=0))


def ngram_search_torch(hist, width, slots, lens, bonus, k_min, k_max, window):
    """Sync-free torch version of _ngram_search_kernel (writes the bonus, returns best keys)."""
    slots = slots.long()
    L = lens.long()
    ok = L < width
    hist[slots, torch.where(ok, L, width)] = bonus.to(hist.dtype)
    W = int(min(window, width))
    rows = hist.index_select(0, slots)
    e = L[:, None] - W + torch.arange(W, device=hist.device)[None, :]
    c = (e >= 0) & ok[:, None]
    n = torch.zeros_like(e)
    for j in range(k_max):
        pos = e - j
        tok = rows.gather(1, pos.clamp(min=0))
        suf = rows.gather(1, (L - j).clamp(min=0)[:, None])
        c = c & (pos >= 0) & (tok == suf)
        n = n + c.long()
    key = torch.where(n >= k_min, (n << _KEY_SHIFT) + e, torch.full_like(e, -1))
    return key.max(dim=1).values


def ngram_merge_torch(hist, width, slots, lens, best, draft_tokens, min_match, adv=None, glob=None):
    """Sync-free torch version of _ngram_merge_kernel. Returns (alt chain [bs, 8], hit, used)."""
    slots = slots.long()
    L = lens.long()
    n = best >> _KEY_SHIFT
    e = best & _KEY_MASK
    hit = (best >= 0) & (n >= min_match) & (L < width)
    use = hit & ((adv[slots] + glob[0]) >= 0) if adv is not None else hit
    nd = int(draft_tokens.shape[1]) - 1
    period = (L - e).clamp(min=1)
    j = torch.arange(nd, device=hist.device)
    src = e[:, None] + 1 + j[None, :] % period[:, None]
    src = torch.where(hit[:, None], src, torch.zeros_like(src)).clamp(max=width - 1)
    ng = hist[slots[:, None], src].to(draft_tokens.dtype)
    df = draft_tokens[:, 1:].clone()
    draft_tokens[:, 1:] = torch.where(use[:, None], ng, df)
    alt = torch.full((draft_tokens.shape[0], 8), -1, dtype=draft_tokens.dtype, device=hist.device)
    alt[:, :nd] = torch.where(use[:, None], df, ng)
    return alt, hit.to(torch.int32), use.to(torch.int32)


def ngram_commit_torch(hist, width, slots, prefix_lens, out_tokens, commit_lens):
    slots = slots.long()
    nd = int(out_tokens.shape[1])
    j = torch.arange(nd, device=hist.device)
    pos = prefix_lens.long()[:, None] + 1 + j[None, :]
    m = (j[None, :] < commit_lens.long()[:, None]) & (pos < width)
    pos = torch.where(m, pos, torch.full_like(pos, width))
    hist[slots[:, None].expand_as(pos), pos] = out_tokens.to(hist.dtype)


def ngram_guard_update_torch(slots, out_tokens, commit_lens, alt, hit, used, adv, glob, beta_req, beta_glob):
    """Sync-free torch version of the guard update in _ngram_commit_kernel."""
    slots = slots.long()
    c = commit_lens.long()
    nd = int(out_tokens.shape[1])
    j = torch.arange(nd, device=out_tokens.device)
    bad = (alt[:, :nd] != out_tokens) | (j[None, :] >= c[:, None])
    m_alt = torch.where(bad, j[None, :], torch.full_like(bad, nd, dtype=torch.long)).min(dim=1).values
    est = torch.where(used != 0, (c - 1) - m_alt, m_alt - (c - 1)).float()
    h = hit != 0
    adv[slots] = torch.where(h, beta_req * adv[slots] + (1 - beta_req) * est, adv[slots])
    nhit = h.float().sum()
    mean = torch.where(h, est, torch.zeros_like(est)).sum() / nhit.clamp(min=1)
    glob.copy_(torch.where(nhit > 0, beta_glob * glob + (1 - beta_glob) * mean, glob))
    return est


def _req_slot(req) -> int:
    """The request's req_to_token row (base 297e54fd keeps it on req.kv; older trees on the request)."""
    kv = getattr(req, "kv", None)
    idx = getattr(kv, "req_pool_idx", None) if kv is not None else None
    return int(idx if idx is not None else req.req_pool_idx)


class DFlashNgramProposer:
    """Per-worker GPU token history plus the n-gram search; see the file header."""

    def __init__(self, req_to_token: torch.Tensor, device, block_size: int, log_rank0: bool = False, tp_group=None):
        self.enabled = bool(NGRAM_ENABLE)
        # Draft tokens are not broadcast across TP ranks, so every rank must make the same choice:
        # the first use of each kernel variant is put to a vote and one failing rank disables all.
        self._tp_group = tp_group
        self._agreed = set()
        self.device = device
        self.rows = int(req_to_token.shape[0])
        self.width = int(req_to_token.shape[1])
        self.block_size = int(block_size)
        self.log_rank0 = log_rank0
        self.use_triton = triton is not None and torch.device(device).type == "cuda"
        self.hist: Optional[torch.Tensor] = None
        self._keys: Optional[torch.Tensor] = None
        self._proposed = False
        self._steps = 0
        self._stats_host: Optional[torch.Tensor] = None
        if self.rows * (self.width + 1) * 4 > NGRAM_MAX_BYTES or not 2 <= self.block_size <= 8:
            self.enabled = False
        # Same on every rank (config only); a rank-local failure later must still join the votes.
        self._configured = self.enabled

    def _agree(self, key: str, ok: bool) -> bool:
        """Group minimum of ``ok`` over the TP ranks (host-side, once per kernel variant)."""
        self._agreed.add(key)
        group = self._tp_group
        try:
            if group is None or int(group.world_size) <= 1 or group.cpu_group is None:
                return ok
            import torch.distributed as dist

            flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
            return bool(flag.item())
        except Exception as e:
            logger.warning("DFLASH n-gram vote failed: %s", e)
            return False

    def _disable(self, what: str, err: Exception) -> None:
        logger.warning("DFLASH n-gram drafting disabled (%s failed): %s", what, err)
        self.enabled = False

    def _ensure(self, bs: int) -> None:
        dev = self.device
        if self.hist is None:
            self.hist = torch.zeros((self.rows, self.width + 1), dtype=torch.int32, device=dev)
            self._adv = torch.zeros((self.rows,), dtype=torch.float32, device=dev)
            self._glob = torch.zeros((1,), dtype=torch.float32, device=dev)
            self._stats = torch.zeros((4,), dtype=torch.int64, device=dev)
        if self._keys is None or self._keys.shape[0] < bs:
            cap = max(int(bs), 32)
            self._keys = torch.empty((cap, NGRAM_NSPLIT), dtype=torch.int64, device=dev)
            self._alt = torch.full((cap, 8), -1, dtype=torch.int64, device=dev)
            self._hit = torch.zeros((cap,), dtype=torch.int32, device=dev)
            self._used = torch.zeros((cap,), dtype=torch.int32, device=dev)

    def record_prefill(self, *, reqs, req_pool_indices, prefix_lens, extend_lens, input_ids, positions, ctx_lens) -> None:
        """Write a prefill chunk's tokens: the cached prefix from the host, the chunk from the GPU."""
        if not self.enabled:
            return
        try:
            self._ensure(len(reqs))
            for req, pre, ext in zip(reqs, prefix_lens, extend_lens):
                self._copy_host_prefix(req, int(pre))
                req._p5_ngram_hist = (_req_slot(req), int(pre) + int(ext))
            self._adv[req_pool_indices.long()] = 0.0
            total = int(sum(int(x) for x in extend_lens))
            if input_ids is None or total == 0 or int(input_ids.numel()) != total or int(positions.numel()) != total:
                return
            slot_tok = torch.repeat_interleave(req_pool_indices.long(), ctx_lens.long(), output_size=total)
            pos = positions.long()
            pos = torch.where(pos < self.width, pos, torch.full_like(pos, self.width))
            self.hist[slot_tok, pos] = input_ids.to(torch.int32)
        except Exception as e:
            self._disable("record_prefill", e)

    def _copy_host_prefix(self, req, prefix_len: int) -> None:
        # The radix-cached prefix is not in input_ids; copy the part this slot does not hold yet.
        slot = _req_slot(req)
        state = getattr(req, "_p5_ngram_hist", None)
        valid = state[1] if state is not None and state[0] == slot else 0
        hi = min(prefix_len, self.width)
        if hi <= valid:
            return
        ids = getattr(req, "full_untruncated_fill_ids", None)
        if ids is None or len(ids) < hi:
            ids = req.get_fill_ids()
        part = ids[valid:hi]
        if isinstance(part, array) and part.typecode == "q":
            host = torch.frombuffer(part, dtype=torch.int64)
        else:
            host = torch.tensor(list(part), dtype=torch.int64)
        # Pinned + non_blocking: a pageable H2D copy would block the host on the stream.
        self.hist[slot, valid:hi].copy_(host.to(torch.int32).pin_memory(), non_blocking=True)

    def propose(self, *, draft_tokens, req_pool_indices, prefix_lens, bonus) -> None:
        """Overwrite draft_tokens[:, 1:] in place for rows with a confident match."""
        self._proposed = False
        bs = int(draft_tokens.shape[0])
        if not self._configured or bs == 0:
            return
        first = "propose" not in self._agreed
        if not first and not self.enabled:
            return
        snapshot = draft_tokens.clone() if first else None
        ok, err = self.enabled and self.hist is not None, None
        if ok:
            try:
                self._ensure(bs)
                if self.use_triton:
                    self._propose_triton(draft_tokens, req_pool_indices, prefix_lens, bonus, bs)
                else:
                    best = ngram_search_torch(self.hist, self.width, req_pool_indices, prefix_lens, bonus, NGRAM_K_MIN, NGRAM_K_MAX, NGRAM_TORCH_WINDOW)
                    adv, glob = (self._adv, self._glob) if NGRAM_ADAPTIVE else (None, None)
                    alt, hit, used = ngram_merge_torch(self.hist, self.width, req_pool_indices, prefix_lens, best, draft_tokens, NGRAM_MIN_MATCH, adv, glob)
                    self._alt[:bs].copy_(alt)
                    self._hit[:bs].copy_(hit)
                    self._used[:bs].copy_(used)
            except Exception as e:
                ok, err = False, e
        if first and not self._agree("propose", ok):
            draft_tokens.copy_(snapshot)
            self._disable("propose, by TP group vote", err or RuntimeError("another rank failed"))
            return
        if not ok:
            self._disable("propose", err)
            return
        if first and self.log_rank0:
            logger.info("DFLASH n-gram drafting active (%s).", "triton" if self.use_triton else "torch")
        self._proposed = True

    def _propose_triton(self, draft_tokens, req_pool_indices, prefix_lens, bonus, bs) -> None:
        hist = self.hist
        _ngram_search_kernel[(bs, NGRAM_NSPLIT)](
            hist, hist.stride(0), self.width, req_pool_indices, prefix_lens, bonus, self._keys,
            NGRAM_WINDOW, K_MIN=NGRAM_K_MIN, NSPLIT=NGRAM_NSPLIT, BLOCK=NGRAM_BLOCK, num_warps=4,
        )
        _ngram_merge_kernel[(bs,)](
            hist, hist.stride(0), self.width, req_pool_indices, prefix_lens, self._keys,
            draft_tokens, draft_tokens.stride(0), self._alt, self._hit, self._used, self._adv, self._glob,
            NGRAM_MIN_MATCH, ADAPTIVE=NGRAM_ADAPTIVE, N_DRAFT=self.block_size - 1, NSPLIT=NGRAM_NSPLIT, DBLOCK=8, num_warps=1,
        )

    def commit(self, *, req_pool_indices, prefix_lens, out_tokens, commit_lens) -> None:
        """Append the committed tokens (positions prefix+1 .. prefix+commit_len) and score the guard."""
        bs = int(out_tokens.shape[0])
        if not self._configured or bs == 0:
            return
        key = "commit"
        first = key not in self._agreed
        if not first and not self.enabled:
            return
        ok, err = self.enabled and self.hist is not None, None
        if ok:
            try:
                if self.use_triton and out_tokens.is_contiguous() and out_tokens.shape[1] == 8:
                    # BB is fixed at 32 (the server's max batch) and the first call runs both UPDATE
                    # variants, so nothing compiles mid-run. The extra run is a no-op: the history write
                    # is idempotent and, with no proposal yet, the hit flags are zero.
                    updates = (False, True) if first else (bool(self._proposed),)
                    for update in updates:
                        _ngram_commit_kernel[(1,)](
                            self.hist, self.hist.stride(0), self.width, req_pool_indices, prefix_lens,
                            out_tokens, out_tokens.stride(0), commit_lens, self._alt, self._hit, self._used,
                            self._adv, self._glob, self._stats, bs, NGRAM_BETA_REQ, NGRAM_BETA_GLOBAL,
                            UPDATE=update, BB=max(triton.next_power_of_2(bs), 32), DBLOCK=8, num_warps=4,
                        )
                else:
                    ngram_commit_torch(self.hist, self.width, req_pool_indices, prefix_lens, out_tokens, commit_lens)
                    if self._proposed:
                        ngram_guard_update_torch(
                            req_pool_indices, out_tokens, commit_lens, self._alt[:bs], self._hit[:bs], self._used[:bs],
                            self._adv, self._glob, NGRAM_BETA_REQ, NGRAM_BETA_GLOBAL,
                        )
                self._maybe_log()
            except Exception as e:
                ok, err = False, e
        if first and not self._agree(key, ok):
            self._disable("commit, by TP group vote", err or RuntimeError("another rank failed"))
            return
        if not ok:
            self._disable("commit", err)

    def _maybe_log(self) -> None:
        if NGRAM_LOG_EVERY <= 0 or not self.log_rank0 or not self.use_triton:
            return
        self._steps += 1
        if self._steps % NGRAM_LOG_EVERY:
            return
        if self._stats_host is None:
            self._stats_host = torch.zeros((4,), dtype=torch.int64).pin_memory()
        else:
            ur, uc, dr, dc = (int(x) for x in self._stats_host.tolist())
            logger.info(
                "DFLASH n-gram: ngram rows=%d commit/row=%.3f | dflash rows=%d commit/row=%.3f",
                ur, uc / max(ur, 1), dr, dc / max(dr, 1),
            )
        self._stats_host.copy_(self._stats, non_blocking=True)
