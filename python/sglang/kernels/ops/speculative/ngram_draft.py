"""Prompt-lookup override of draft slots from each request's own history (graph-capturable, no host sync).

Per request: scan back for the last NG tokens; the newest block with a hit whose backward match is >= MIN_BACK
gives its best hit (longest match, then newest), whose next K tokens replace the drafts. With sampled verify each
overridden slot becomes a point mass (all top_k entries = the token, q = 1), so speculative sampling stays exact.

Self-gate: on a row with a match the kernel takes the copy (arm 1) or leaves DFlash's drafts (arm 2), whichever arm has
the longer mean commit so far; every `explore`-th row-step takes the other arm. The choice reads only the token history,
past commit lengths and a step counter, never this step's drafts or draws, so each step's proposal is fixed before its
randomness and verification stays exact for either arm.
"""
import array
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# do_not_specialize
@triton.jit(do_not_specialize=["step"])
def _ngram_override_kernel(
    hist_ptr, hist_stride, pool_ptr, lens_ptr, draft_ptr, cand_ptr, q_ptr, sampled_ptr, pref_ptr, arm_ptr, step, explore,
    GATE: tl.constexpr, HAS_Q: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, TOPK: tl.constexpr, TOPKP: tl.constexpr,
    NG: tl.constexpr, BACK: tl.constexpr, MIN_BACK: tl.constexpr, BLOCK: tl.constexpr, ADD: tl.constexpr, CAP: tl.constexpr,
    ext_ptr=None, ext_ok_ptr=None, HAS_EXT: tl.constexpr = False, EXT: tl.constexpr = 8,
):
    r = tl.program_id(0)
    base = hist_ptr + tl.load(pool_ptr + r).to(tl.int64) * hist_stride
    L = tl.minimum(tl.load(lens_ptr + r).to(tl.int32) + ADD, CAP)
    arm = L * 0  # 0 = no match
    if HAS_EXT:
        eq = L * 0 - 1  # start of the EXT
    if L >= NG + 1 + MIN_BACK:
        k0 = tl.load(base + L - 3)
        k1 = tl.load(base + L - 2)
        k2 = tl.load(base + L - 1)
        best_b = L * 0 - 1
        best_q = L * 0 - 1
        hi = L - 1  # continuation start q
        while (hi >= NG) & (best_b < MIN_BACK):
            offs = hi - tl.arange(0, BLOCK)
            valid = offs >= NG
            m = valid & (tl.load(base + offs - 3, mask=valid, other=-1) == k0)
            m = m & (tl.load(base + offs - 2, mask=valid, other=-1) == k1)
            m = m & (tl.load(base + offs - 1, mask=valid, other=-1) == k2)
            if tl.max(m.to(tl.int32), axis=0) > 0:
                b = tl.zeros([BLOCK], dtype=tl.int32)
                alive = m
                for t in tl.static_range(1, BACK + 1):
                    src = L - 3 - t
                    idx = offs - 3 - t
                    ok = alive & (idx >= 0) & (src >= 0)
                    y = tl.load(base + tl.maximum(src, 0))
                    x = tl.load(base + idx, mask=ok, other=-1)
                    alive = ok & (x == y)
                    b += alive.to(tl.int32)
                score = tl.where(m, b.to(tl.int64) * (1 << 40) + offs.to(tl.int64), -1)
                s = tl.max(score, axis=0)
                sb = (s >> 40).to(tl.int32)
                if sb > best_b:
                    best_b = sb
                    best_q = (s & ((1 << 40) - 1)).to(tl.int32)
            hi -= BLOCK
        use = L * 0 + 1
        if best_b >= MIN_BACK:
            if GATE:
                use = tl.load(pref_ptr) ^ (((step + r) % explore) == 0).to(tl.int32)
            arm = 2 - use
        if (best_b >= MIN_BACK) & (use != 0):
            n = tl.minimum(L - best_q, K)
            j = tl.arange(0, KP)
            mj = j < n
            # a placeholder
            tok = tl.maximum(tl.load(base + best_q + j, mask=mj, other=0), 0)
            tl.store(draft_ptr + r * K + j, tok.to(tl.int64), mask=mj)
            if HAS_EXT:
                if L - best_q >= K + EXT:
                    eq = best_q + K
            if HAS_Q:
                if tl.load(sampled_ptr + r) != 0:
                    c = tl.arange(0, TOPKP)
                    off2 = (r * K + j)[:, None] * TOPK + c[None, :]
                    m2 = mj[:, None] & (c[None, :] < TOPK)
                    tl.store(cand_ptr + off2, tl.broadcast_to(tok.to(tl.int64)[:, None], (KP, TOPKP)), mask=m2)
                    tl.store(q_ptr + off2, tl.full((KP, TOPKP), 1.0, tl.float32), mask=m2)
    tl.store(arm_ptr + r, arm)
    if HAS_EXT:
        # copy tokens K..K+EXT-1
        e = tl.arange(0, EXT)
        okx = eq >= 0
        xt = tl.maximum(tl.load(base + eq + e, mask=(e < EXT) & okx, other=0), 0)
        tl.store(ext_ptr + r * EXT + e, xt.to(ext_ptr.dtype.element_ty))
        tl.store(ext_ok_ptr + r, okx.to(tl.int32))


@triton.jit(do_not_specialize=["bs", "count"])
def _ngram_commit_kernel(
    hist_ptr, hist_stride, pool_ptr, prefix_ptr, out_ptr, clen_ptr, arm_ptr, stat_ptr, pref_ptr, bs, count, last,
    W: tl.constexpr, WP: tl.constexpr, BB: tl.constexpr,
):
    """One program for the batch: each row's committed block goes into its history at prefix + 1; then the
    self-gate's window takes the commit lengths of the first `count` rows, by the arm each row took."""
    j = tl.arange(0, WP)
    cs = tl.full((), 0.0, tl.float32)
    cn = tl.full((), 0.0, tl.float32)
    ds = tl.full((), 0.0, tl.float32)
    dn = tl.full((), 0.0, tl.float32)
    i = tl.full((), 0, tl.int32)
    while i < bs:
        rows = i + tl.arange(0, BB)
        mr = rows < bs
        m2 = mr[:, None] & (j[None, :] < W)
        pool = tl.load(pool_ptr + rows, mask=mr, other=0).to(tl.int64)
        pre = tl.load(prefix_ptr + rows, mask=mr, other=0).to(tl.int64)
        tok = tl.load(out_ptr + (rows * W)[:, None] + j[None, :], mask=m2, other=0)
        col = tl.minimum(pre[:, None] + 1 + j[None, :], last)
        tl.store(hist_ptr + pool[:, None] * hist_stride + col, tok.to(tl.int32), mask=m2)
        mc = rows < count
        arm = tl.load(arm_ptr + rows, mask=mc, other=0)
        n = tl.load(clen_ptr + rows, mask=mc, other=0).to(tl.float32)
        c = (arm == 1).to(tl.float32)
        d = (arm == 2).to(tl.float32)
        cs += tl.sum(n * c, 0)
        cn += tl.sum(c, 0)
        ds += tl.sum(n * d, 0)
        dn += tl.sum(d, 0)
        i += BB
    if count > 0:
        s0 = tl.load(stat_ptr)
        s1 = tl.load(stat_ptr + 1)
        s2 = tl.load(stat_ptr + 2)
        s3 = tl.load(stat_ptr + 3)
        f = tl.minimum(2048.0 / (s1 + s3), 1.0)  # a window of ~2048
        s0 = s0 * f + cs
        s1 = s1 * f + cn
        s2 = s2 * f + ds
        s3 = s3 * f + dn
        tl.store(stat_ptr, s0)
        tl.store(stat_ptr + 1, s1)
        tl.store(stat_ptr + 2, s2)
        tl.store(stat_ptr + 3, s3)
        tl.store(pref_ptr, (s0 * s3 >= s2 * s1).to(tl.int32))


def ngram_override(hist, pool_idx, lens, draft, cand=None, q=None, sampled=None,
                   ng=3, back=16, min_back=4, block=1024, gate=None, arm=None, add=0, cap=1 << 30,
                   ext=None, ext_ok=None):
    """In place on draft [bs, K] (and cand/q [bs, K, top_k] if sampled) where hist[pool_idx[r], :L] matches,
    L = min(lens[r] + add, cap). arm int32 [bs] gets 0 (no match) / 1 (copied) / 2 (match, DFlash kept).
    gate = (pref int32 [1], arm, step, explore): the self-gate; without it every match is copied.
    ext [bs, 8] (draft's dtype) / ext_ok int32 [bs], optional, both or neither: on a row that copies (arm 1) with
    L - best_q >= K + 8, ext[r] = copy tokens K..K+7 and ext_ok[r] = 1; every other row gets zeros and ext_ok 0."""
    assert ng == 3, "the kernel unrolls a 3-token key"
    assert back >= min_back
    assert (ext is None) == (ext_ok is None), "ext and ext_ok go together"
    bs, k = draft.shape
    if bs == 0:
        return draft
    has_q = cand is not None
    topk = cand.shape[-1] if has_q else 1
    if gate is None:
        nogate = (lens, arm if arm is not None else torch.empty(bs, dtype=torch.int32, device=draft.device), 0, 1)
    # Without ext no extra argument
    extra = {}
    if ext is not None:
        assert ext.shape == (bs, 8) and ext.dtype == draft.dtype and ext.is_contiguous()
        assert ext_ok.shape == (bs,) and ext_ok.dtype == torch.int32 and ext_ok.is_contiguous()
        extra = dict(ext_ptr=ext, ext_ok_ptr=ext_ok, HAS_EXT=True, EXT=8)
    _ngram_override_kernel[(bs,)](
        hist, hist.stride(0), pool_idx, lens, draft,
        cand if has_q else draft, q if has_q else draft, sampled if has_q else lens, *(gate or nogate),
        GATE=gate is not None, HAS_Q=has_q, K=k, KP=triton.next_power_of_2(k), TOPK=topk,
        TOPKP=triton.next_power_of_2(topk), NG=ng, BACK=back, MIN_BACK=min_back, BLOCK=block, ADD=add, CAP=cap,
        **extra,
    )
    return draft


class NgramDraftHistory:
    """GPU token history per req_to_token row: hist[row, :seq_len + 1] = committed prefix + bonus token.
    Prefill copies the prompt from the host (radix prefixes skip input_ids); verify scatters its run on device."""

    def __init__(self, num_rows: int, width: int, device, group=None, min_back: int = 9, explore: int = 16):
        self.width = width
        # Self-gate
        self.stat = torch.tensor([18.0, 4.0, 18.0, 4.0], device=device)
        self.gated = explore > 0  # explore 0
        self.pref = torch.ones(1, dtype=torch.int32, device=device)  # 1 = copy
        self.arm = torch.zeros(num_rows, dtype=torch.int32, device=device)  # per batch row, this step
        self._armed = False  # arm holds this step's
        self.step, self.explore = 0, explore
        self.hist = torch.zeros((num_rows, width + 16), dtype=torch.int32, device=device)
        self.ok = True
        self.min_back = min_back  # key (3 tokens) +
        self.group = group  # the TP ranks

    def _fail(self, where, ex):
        """An error turns the override off on this rank; override() still joins the broadcast (rank 0's drafts)."""
        self.ok = False
        logger.warning("n-gram draft override off on this rank (%s): %r", where, ex)

    def on_extend(self, *args):
        if self.ok:
            try:
                self._on_extend(*args)
            except Exception as ex:
                self._fail("extend", ex)

    def prewarm(self, k, top_k, long=False):
        """Boot: compile every kernel variant on a one-row dummy batch, so none compiles under traffic.
        long=True also compiles the ext (8 more copy tokens) override variants and the commit for a 16-wide block."""
        try:
            dev = self.hist.device
            z = torch.zeros(1, dtype=torch.int64, device=dev)
            draft = torch.zeros((1, k), dtype=torch.int64, device=dev)
            block = torch.zeros((1, k + 1), dtype=torch.int64, device=dev)
            one = torch.ones(1, dtype=torch.int32, device=dev)
            self._override(z, z, draft)
            if top_k:
                cand = torch.zeros((1, k, top_k), dtype=torch.int64, device=dev)
                self._override(z, z, draft, cand, cand.float())
            if long:
                ext = torch.zeros((1, 8), dtype=torch.int64, device=dev)
                ext_ok = torch.zeros(1, dtype=torch.int32, device=dev)
                self._override(z, z, draft, ext=ext, ext_ok=ext_ok)
                if top_k:
                    self._override(z, z, draft, cand, cand.float(), ext=ext, ext_ok=ext_ok)
                self._armed = True
                self._on_commit(z, z, torch.zeros((1, 16), dtype=torch.int64, device=dev), one)  # zeros into hist[0, 1:17]
            self._armed = True
            self._on_commit(z, z, block, one)  # zeros into hist[0, 1:k
            self.step = 0
        except Exception as ex:
            self._fail("prewarm", ex)

    def override(self, req_pool_indices, prefix_lens, draft_next, selector_sample=None, ext=None, ext_ok=None):
        """ext [bs, 8] (draft's dtype) / ext_ok int32 [bs], optional pair: the 8 copy tokens after the K drafted ones
        on rows that copied with enough history (see ngram_override); written (or zeroed) on every call."""
        self._armed = False
        assert (ext is None) == (ext_ok is None), "ext and ext_ok go together"
        outs = self._outputs(draft_next, selector_sample)
        if not outs:
            if ext is not None:  # decided from shapes/dtypes only
                ext.zero_()
                ext_ok.zero_()
            return
        ran = False
        if self.ok:
            try:
                self._override(req_pool_indices, prefix_lens, *outs, ext=ext, ext_ok=ext_ok)
                self._armed = True
                ran = True
            except Exception as ex:
                self._fail("override", ex)
        if ext is not None:
            if not ran:  # never leave last step's
                ext.zero_()
                ext_ok.zero_()
            outs = outs + (ext, ext_ok)
        # Every rank takes rank 0's
        if self.group is not None:
            for t in outs:
                self.group.broadcast(t, src=0)

    def on_commit(self, *args):
        if self.ok:
            try:
                self._on_commit(*args)
            except Exception as ex:
                self._fail("commit", ex)

    def _on_extend(self, reqs, prefix_lens, extend_lens, req_pool_indices, next_token_ids):
        for req, p, n in zip(reqs, prefix_lens, extend_lens):
            end = min(int(p) + int(n), self.width)
            row_now = req.kv.req_pool_idx
            row, done = getattr(req, "_ngram_hist", (None, 0))
            start = min(done, end) if row == row_now else 0  # a re-prefill may land
            # origin_input_ids + output_ids
            buf = array.array("q", req.full_untruncated_fill_ids[start:end])
            if len(buf):
                ids = torch.frombuffer(buf, dtype=torch.int64)
                # multimodal placeholder ids
                tok = torch.where(ids >> 31 == 0, ids, -1).to(torch.int32)
                if self.hist.is_cuda:
                    tok = tok.pin_memory()  # rider_gate: ok >64KB pageable H2D syncs stream
                self.hist[row_now, start : start + len(buf)] = tok.to(self.hist.device, non_blocking=True)
            req._ngram_hist = (row_now, end)
        # Pinned staging
        pin = self.hist.is_cuda
        seq = torch.tensor([int(p) + int(n) for p, n in zip(prefix_lens, extend_lens)], pin_memory=pin)
        seq = seq.to(self.hist.device, non_blocking=pin)
        self.hist[req_pool_indices.long(), seq.clamp(max=self.width)] = next_token_ids.to(torch.int32)

    @staticmethod
    def _outputs(draft_next, selector_sample):
        """Tensors an override may write, from shapes/dtypes only (same on every rank); () = keep DFlash's drafts."""
        if draft_next.shape[0] == 0 or draft_next.dtype != torch.int64 or not draft_next.is_contiguous():
            return ()
        if selector_sample is None:
            return (draft_next,)
        cand, q = selector_sample
        if cand.shape[:2] != draft_next.shape or not (cand.is_contiguous() and q.is_contiguous()) or q.dtype != torch.float32:
            return ()  # can't keep the sampled
        return (draft_next, cand, q)

    def _override(self, req_pool_indices, prefix_lens, draft_next, cand=None, q=None, ext=None, ext_ok=None):
        bs = draft_next.shape[0]
        sampled = None if cand is None else torch.ones((bs,), dtype=torch.int8, device=draft_next.device)
        gate = None
        if self.gated:
            self.step += 1
            gate = (self.pref, self.arm, self.step, self.explore)
        ngram_override(  # history length = prefix
            self.hist, req_pool_indices, prefix_lens, draft_next, cand, q, sampled,
            min_back=self.min_back, gate=gate, arm=self.arm, add=1, cap=self.width, ext=ext, ext_ok=ext_ok,
        )

    def _on_commit(self, req_pool_indices, prefix_lens, out_tokens, commit_lens):
        bs, w = out_tokens.shape
        assert out_tokens.dtype == torch.int64 and out_tokens.is_contiguous()
        # a step without an override
        count, self._armed = (bs if self.gated and self._armed else 0), False
        _ngram_commit_kernel[(1,)](
            self.hist, self.hist.stride(0), req_pool_indices, prefix_lens, out_tokens, commit_lens, self.arm, self.stat,
            self.pref, bs, count, self.width + 15, W=w, WP=triton.next_power_of_2(w), BB=32, num_warps=1,
        )
