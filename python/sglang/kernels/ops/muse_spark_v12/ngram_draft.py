"""Conversation-local proposals for DFlash's seven non-anchor draft tokens.

A request that is copying its own context -- a file it was given, a block it
already wrote -- usually repeats it verbatim, so the earlier continuation can
stand in for DFlash's block with no extra weights and no extra target work.
hist[r] keeps the committed token text of the request occupying pool row r.
The target verifier still decides what commits: a proposal that does not
match the target's greedy tokens is rejected like any other draft, so only
acceptance moves, never the output.

hist[r, :prefix_len] holds committed tokens and hist[r, prefix_len] the
latest bonus token. known_lens[r] counts that bonus, and both kernels touch
a row only when its length agrees with the prefix the worker reports, so a
miss (reset request, mixed batch, skipped step) is silent and keeps DFlash.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _commit_history(
    HIST, KNOWN_LENS, OUT, REQ, PREFIX_LENS, COMMIT_LENS,
    hist_stride, out_stride,
    ROWS: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.load(REQ + b).to(tl.int64)
    valid_row = (r > 0) & (r < ROWS)
    known = tl.load(KNOWN_LENS + r, mask=valid_row, other=0)
    pl = tl.load(PREFIX_LENS + b)
    cl = tl.load(COMMIT_LENS + b)
    end = pl + 1 + cl
    ready = valid_row & (known == pl + 1) & (pl >= 0)
    ready &= (cl >= 1) & (cl <= BLOCK) & (end <= hist_stride)
    off = tl.arange(0, BLOCK)
    mask = ready & (off < cl)
    tok = tl.load(OUT + b * out_stride + off, mask=mask, other=0)
    tl.store(HIST + r * hist_stride + pl + 1 + off,
             tok.to(HIST.dtype.element_ty), mask=mask)
    tl.store(KNOWN_LENS + r, tl.where(ready, end, 0), mask=valid_row)


@triton.jit
def _ngram_inject(
    HIST, KNOWN_LENS, REQ, SEQ_LENS, DRAFT,
    hist_stride, draft_stride,
    ROWS: tl.constexpr,
    SUF: tl.constexpr, MIN_MATCH: tl.constexpr, MAX_EXT: tl.constexpr,
    DRAFT_LEN: tl.constexpr, BP: tl.constexpr, BLOCK_S: tl.constexpr,
    HEAD_ONLY: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.load(REQ + b).to(tl.int64)
    valid_row = (r > 0) & (r < ROWS)
    known = tl.load(KNOWN_LENS + r, mask=valid_row, other=0)
    n = tl.load(SEQ_LENS + b) + 1
    ready = valid_row & (n >= SUF) & (n <= hist_stride) & (known == n)
    base = HIST + r * hist_stride
    si = tl.arange(0, SUF)
    suf = tl.load(base + n - SUF + si, mask=ready, other=-3)
    suf0 = tl.load(base + n - SUF, mask=ready, other=-3)
    limit = tl.where(ready, n - 2 * SUF, 0)

    best = tl.full([], -1, tl.int64)
    for s0 in range(0, limit, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        sm = s < limit
        # One token per position first: a SUF-gram match implies it, so the
        # common no-match pass reads n tokens, not n*SUF.
        head = tl.load(base + s, mask=sm, other=-7)
        cand0 = sm & (head == suf0)
        if tl.max(cand0.to(tl.int32), axis=0) > 0:
            # Only survivors read the full suffix window.
            cand = tl.load(base + s[:, None] + si[None, :],
                           mask=cand0[:, None], other=-7)
            hit = (tl.sum((cand == suf[None, :]).to(tl.int32), axis=1) == SUF) & cand0
            mlen = tl.full((BLOCK_S,), SUF, tl.int32)
            alive = hit & (s >= 1)
            for j in tl.static_range(MAX_EXT):
                ref = tl.load(base + tl.maximum(n - SUF - 1 - j, 0))
                ok = alive & (s - 1 - j >= 0) & (
                    tl.load(base + s - 1 - j, mask=alive & (s - 1 - j >= 0), other=-9)
                    == ref
                )
                mlen += ok.to(tl.int32)
                alive = ok
            valid = hit & (mlen >= MIN_MATCH) & (s + SUF + DRAFT_LEN <= n)
            best = tl.maximum(best, tl.max(tl.where(valid, s, -1), 0))

    di = tl.arange(0, BP)
    mask = (best >= 0) & (di < DRAFT_LEN)
    prop = tl.load(base + best + SUF + di, mask=mask, other=0)
    if HEAD_ONLY:
        # Take the block only where the drafter's first token already agrees,
        # so a spurious repeat can cost at most the tokens it replaces.
        head = tl.load(base + best + SUF, mask=best >= 0, other=-1)
        cur = tl.load(DRAFT + b * draft_stride + 1, mask=best >= 0, other=-2)
        mask = mask & (head.to(tl.int64) == cur)
    tl.store(DRAFT + b * draft_stride + 1 + di,
             prop.to(DRAFT.dtype.element_ty), mask=mask)


class OkcNgramDrafter:
    def __init__(self, rows: int, max_ctx: int, device, block_size: int = 8,
                 suf: int = 8, min_match: int = 12, max_ext: int = 24,
                 head_only: bool = False):
        self.rows = rows
        self.max_ctx = max_ctx
        self.block_size = block_size
        self.suf, self.min_match, self.max_ext = suf, min_match, max_ext
        self.head_only = head_only
        self.device = device
        self.hist = torch.zeros(rows, max_ctx, dtype=torch.int32, device=device)
        self.known_lens = torch.zeros(rows, dtype=torch.int32, device=device)

    @torch.no_grad()
    def prewarm(self) -> None:
        req = torch.zeros(1, dtype=torch.int64, device=self.device)
        seq = torch.zeros(1, dtype=torch.int64, device=self.device)
        draft = torch.zeros(1, self.block_size, dtype=torch.long, device=self.device)
        out = torch.zeros_like(draft)
        cl = torch.ones(1, dtype=torch.int32, device=self.device)
        self.inject(draft, req, seq)
        self.commit(req, seq, out, cl)

    @torch.no_grad()
    def on_extend(self, batch, next_token_ids: torch.Tensor) -> None:
        # Extend carries CPU metadata; decode matching never synchronizes it.
        # One padded H2D carries every request's committed prefix and the
        # known_lens/bonus writes are async afterwards.
        if batch.req_pool_indices_cpu is None or batch.seq_lens_cpu is None:
            return
        rows = batch.req_pool_indices_cpu.tolist()
        seq_lens = batch.seq_lens_cpu.tolist()
        dev = self.hist.device
        # A mixed batch serves running decodes through this path too. Their
        # history advances by the single token sampled this step; without that
        # commit their known length would lag for the rest of the conversation
        # and the drafter would stay silent.
        running = batch.mix_running_indices_cpu
        decode_pool = set(running.tolist()) if running is not None else set()
        valid = []
        max_len = 0
        for i, req in enumerate(batch.reqs):
            r, length = rows[i], seq_lens[i]
            if r in decode_pool:
                continue
            ids = req.full_untruncated_fill_ids
            if not (0 <= length < self.max_ctx) or len(ids) < length:
                continue
            valid.append((i, r, length, ids))
            max_len = max(max_len, length)
        vals = torch.zeros(len(rows), dtype=torch.int32)
        ext_idx = [i for i in range(len(rows)) if rows[i] not in decode_pool]
        if valid:
            # Copy only this chunk's committed prefix, not the unprocessed
            # tail. full_untruncated_fill_ids is array("q"): frombuffer views
            # it as int64 and one vectorized .to(int32) replaces a
            # per-element Python conversion measured at ~0.57 ms per 8K row.
            staging = torch.zeros(len(valid), max_len, dtype=torch.int32)
            for j, (_, _, length, ids) in enumerate(valid):
                if length:
                    staging[j, :length] = torch.frombuffer(
                        ids, dtype=torch.int64
                    )[:length].to(torch.int32)
                vals[valid[j][0]] = length + 1
        if ext_idx:
            # Rewrite only the extending rows: the running rows below must be
            # committed against the known length they already carry.
            self.known_lens.index_put_(
                (batch.req_pool_indices_cpu[ext_idx].to(dev),), vals[ext_idx].to(dev)
            )
        if valid:
            # One pageable metadata pack instead of three separate H2D copies.
            meta = torch.tensor(
                [[i for (i, _, _, _) in valid],
                 [ln for (_, _, ln, _) in valid],
                 [r for (_, r, _, _) in valid]],
                dtype=torch.int64, device=dev,
            )
            vidx, lens_t, vrows = meta[0], meta[1], meta[2]
            gpu_staging = staging.to(dev)
            # A gather plus one masked store instead of a launch per request;
            # measured 12-28x faster than row-by-row slice assignment.
            cols = torch.arange(max_len, device=dev, dtype=torch.int64).unsqueeze(0)
            dest = (vrows.unsqueeze(1), cols.expand(len(valid), max_len))
            keep = cols < lens_t.unsqueeze(1)
            self.hist[dest] = torch.where(keep, gpu_staging, self.hist[dest])
            bonus = next_token_ids.to(device=dev, dtype=self.hist.dtype)
            self.hist[vrows, lens_t] = bonus[vidx]
        dec_idx = [i for i in range(len(rows)) if rows[i] in decode_pool]
        if dec_idx:
            # A running decode in a mixed batch commits exactly the one token
            # sampled here, at the prefix its history already agrees with.
            cpu_idx = torch.tensor(dec_idx, dtype=torch.int64)
            self.commit(
                batch.req_pool_indices_cpu[cpu_idx].to(dev),
                batch.seq_lens_cpu[cpu_idx].to(dev) - 1,
                next_token_ids.to(torch.int64)[
                    torch.tensor(dec_idx, dtype=torch.int64, device=dev)
                ].unsqueeze(1),
                torch.ones(len(dec_idx), dtype=torch.int32, device=dev),
            )

    @torch.no_grad()
    def inject(self, draft_tokens: torch.Tensor, req_pool: torch.Tensor,
               prefix_lens: torch.Tensor) -> None:
        bs = draft_tokens.shape[0]
        if bs == 0 or draft_tokens.shape[1] != self.block_size:
            return
        _ngram_inject[(bs,)](
            self.hist, self.known_lens, req_pool, prefix_lens, draft_tokens,
            self.hist.stride(0), draft_tokens.stride(0), ROWS=self.rows,
            SUF=self.suf, MIN_MATCH=self.min_match, MAX_EXT=self.max_ext,
            DRAFT_LEN=self.block_size - 1, BP=triton.next_power_of_2(self.block_size),
            BLOCK_S=1024, HEAD_ONLY=self.head_only, num_warps=4,
        )

    @torch.no_grad()
    def commit(self, req_pool: torch.Tensor, prefix_lens: torch.Tensor,
               out_tokens: torch.Tensor, commit_lens: torch.Tensor) -> None:
        bs = req_pool.shape[0]
        if bs == 0:
            return
        _commit_history[(bs,)](
            self.hist, self.known_lens, out_tokens, req_pool,
            prefix_lens, commit_lens, self.hist.stride(0), out_tokens.stride(0),
            ROWS=self.rows, BLOCK=triton.next_power_of_2(self.block_size),
            num_warps=1,
        )
