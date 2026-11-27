import weakref
from array import array

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs


@triton.jit
def gram_bit(a, b, c, d, BITS: tl.constexpr):  # a 4-gram's bit in a request's seen set
    h = a.to(tl.int64) * 73856093 ^ b.to(tl.int64) * 19349663
    h = h ^ c.to(tl.int64) * 83492791 ^ d.to(tl.int64) * 50331653
    return (h ^ (h >> 17) ^ (h >> 31)) & (BITS - 1)


@triton.jit
def seen_kernel(hist, rows, lens, seen, WIDTH: tl.constexpr, BITS: tl.constexpr):
    r = tl.program_id(0)
    row = tl.load(rows + r).to(tl.int64)
    base, bits = hist + row * WIDTH, seen + row * (BITS // 32)
    lo = tl.program_id(1).to(tl.int64) * 4096
    n = tl.load(lens + r).to(tl.int64)
    # The host may lag one verify step. Discard the previous owner's unstaged suffix.
    tail = lo + tl.arange(0, 4096)
    tl.store(base + tail, -1, mask=(tail >= n) & (tail < WIDTH))
    if BITS == 0:
        return
    hi = tl.minimum(lo + 4096, n - 3)
    for start in range(lo, hi, 1024):
        offs = start + tl.arange(0, 1024)
        ok = offs < hi
        t0 = tl.load(base + offs, mask=ok, other=0)
        t1 = tl.load(base + offs + 1, mask=ok, other=0)
        t2 = tl.load(base + offs + 2, mask=ok, other=0)
        t3 = tl.load(base + offs + 3, mask=ok, other=0)
        g = gram_bit(t0, t1, t2, t3, BITS)
        tl.atomic_or(bits + (g >> 5), (1 << (g & 31)).to(tl.int32), mask=ok)


@triton.jit
def _search_kernel(
    hist,
    rows,
    prefix_lens,
    bonus,
    state,
    top,
    KEY: tl.constexpr,
    WIDTH: tl.constexpr,
    CTRL: tl.constexpr,
):
    """Find the two latest full-key and control-suffix matches in this history chunk."""
    batch, chunk, chunks = tl.program_id(0), tl.program_id(1), tl.num_programs(1)
    row = tl.load(rows + batch).to(tl.int64)
    prefix = tl.load(prefix_lens + batch).to(tl.int64)
    bonus_id = tl.load(bonus + batch).to(tl.int32)
    base, meta = hist + row * WIDTH, state + row * 6
    lo = chunk.to(tl.int64) * 4096
    key_start = prefix - KEY + 1
    hi = tl.minimum(lo + 4096, key_start)
    control_pos = tl.where(bonus_id >= CTRL, KEY - 1, -1)
    for i in tl.static_range(KEY - 1):
        token = tl.load(base + key_start + i, mask=key_start >= 0, other=-1)
        control_pos = tl.where(
            (token >= CTRL) & (control_pos < KEY - 1), i, control_pos
        )
    opening = (control_pos >= 1) & (control_pos < KEY - 1)
    found, previous = tl.full((), -1, tl.int64), tl.full((), -1, tl.int64)
    opening_last, opening_prev = tl.full((), -1, tl.int64), tl.full((), -1, tl.int64)
    for start in range(lo, hi, 1024):
        offs = start + tl.arange(0, 1024)
        ok, opening_ok = offs < hi, (offs < hi) & opening
        for i in tl.static_range(KEY - 1):
            key = tl.load(base + key_start + i)
            ok &= tl.load(base + offs + i, mask=ok, other=-1) == key
            ka = (
                tl.load(base + offs + i, mask=opening_ok & (i >= control_pos), other=-1)
                == key
            )
            opening_ok &= ka | (i < control_pos)
        ok &= tl.load(base + offs + KEY - 1, mask=ok, other=-1) == bonus_id
        opening_ok &= (
            tl.load(base + offs + KEY - 1, mask=opening_ok, other=-1) == bonus_id
        )
        c1 = tl.max(tl.where(ok, offs, -1), axis=0)
        c2 = tl.max(tl.where(ok & (offs < c1), offs, -1), axis=0)
        # Each search block starts after the previous block's matches.
        previous = tl.where(c2 >= 0, c2, tl.where(c1 >= 0, found, previous))
        found = tl.maximum(found, c1)
        a1 = tl.max(tl.where(opening_ok, offs, -1), axis=0)
        a2 = tl.max(tl.where(opening_ok & (offs < a1), offs, -1), axis=0)
        opening_prev = tl.where(
            a2 >= 0, a2, tl.where(a1 >= 0, opening_last, opening_prev)
        )
        opening_last = tl.maximum(opening_last, a1)
    if found >= 0:
        tl.atomic_max(meta + 4, found.to(tl.int32))
    # Publish the two latest full-key matches followed by the two suffix matches.
    tl.store(top + row * 4 * chunks + chunk, found.to(tl.int32))
    tl.store(top + row * 4 * chunks + chunks + chunk, previous.to(tl.int32))
    tl.store(top + row * 4 * chunks + 2 * chunks + chunk, opening_last.to(tl.int32))
    tl.store(top + row * 4 * chunks + 3 * chunks + chunk, opening_prev.to(tl.int32))


@triton.jit
def _splice_kernel(
    hist,
    rows,
    prefix_lens,
    bonus,
    state,
    top,
    draft,
    out,
    out_stride,
    alt,
    seen,
    KEY: tl.constexpr,
    WIDTH: tl.constexpr,
    NP: tl.constexpr,
    NBLK: tl.constexpr,
    NPAD: tl.constexpr,
    BITS: tl.constexpr,
):
    """Choose between a history continuation and the draft using per-request feedback.
    State columns 0 and 1 score fresh matches and continued copies. Columns 2 to 4
    store the prior match, prior block start and latest search hit. Column 5 packs
    match, continued-copy and lookup-source bits, with the agreement length above bit 11."""
    NDRAFT: tl.constexpr = KEY - 1  # the drafter's; NBLK: the block's (a copy runs on)
    r = tl.program_id(0)
    row = tl.load(rows + r).to(tl.int64)
    prefix = tl.load(prefix_lens + r).to(tl.int64)
    bonus_id = tl.load(bonus + r).to(tl.int32)
    base, meta, arow = hist + row * WIDTH, state + row * 6, alt + row * NDRAFT
    match = tl.load(meta + 4).to(tl.int64)
    tl.store(meta + 4, -1)
    prev_match, block_start, flags = (
        tl.load(meta + 2).to(tl.int64),
        tl.load(meta + 3).to(tl.int64),
        tl.load(meta + 5),
    )
    i = tl.arange(0, NPAD)
    draft_mask, block_mask = i < NDRAFT, i < NBLK
    verified = tl.load(base + block_start + i, mask=draft_mask, other=0).to(tl.int32)
    prev_alt = tl.load(arow + i, mask=draft_mask, other=0)
    first_diff = tl.min(
        tl.where(draft_mask & (verified != prev_alt), i + 1, NDRAFT + 1), axis=0
    )
    alt_chg = tl.load(arow + first_diff - 1, mask=first_diff <= NDRAFT, other=-1)
    commit = prefix - block_start + 1
    alt_accept = tl.minimum(commit, first_diff) + (
        (first_diff == commit) & (alt_chg == bonus_id)
    )
    if flags & 1:
        delta = (commit - alt_accept) * (2 * ((flags >> 2) & 1) - 1)
        tl.atomic_add(meta + ((flags >> 1) & 1), delta.to(tl.int32))
    t, tm = prev_match + commit, draft_mask & (prev_match >= 0)
    kd = tl.load(base + prefix - NDRAFT + i, mask=tm, other=0) != tl.load(
        base + t + i, mask=tm, other=0
    )
    continues = (tl.sum(kd.to(tl.int32), axis=0) == 0) & (
        tl.load(base + t + NDRAFT, mask=prev_match >= 0, other=-1) == bonus_id
    )
    q, j = tl.arange(0, NP), tl.arange(0, KEY)
    suffix_hits = tl.load(top + row * 4 * NP + 2 * NP + q)
    sa = tl.max(suffix_hits, axis=0)
    other_hits = tl.maximum(
        tl.load(top + row * 4 * NP + 3 * NP + q),
        tl.where(suffix_hits < sa, suffix_hits, -1),
    )
    sb = tl.max(other_hits, axis=0).to(tl.int64)
    pa, pb = sa.to(tl.int64) + KEY + j, sb + KEY + j
    kc = (sb >= 0) & (pa <= prefix)
    vc = tl.where(
        pa == prefix, bonus_id, tl.load(base + pa, mask=kc & (pa < prefix), other=0)
    )
    vb = tl.load(base + pb, mask=kc, other=-1)
    alike = tl.sum((kc & (vc == vb)).to(tl.int32), axis=0) == KEY
    match = tl.where(
        continues, t, tl.where(match >= 0, match, tl.where(alike, sa.to(tl.int64), -1))
    )
    has = match >= 0
    copying = has & (prev_match >= 0) & (match == prev_match + commit)
    copy = copying.to(tl.int32)
    score = tl.load(meta + copy)
    use_lookup = has & ((score > 0) | (copying & (score == 0)))
    src = match + KEY + i
    valid = block_mask & has & (src <= prefix)
    cont = tl.where(
        src == prefix,
        bonus_id,
        tl.load(base + src, mask=valid & (src < prefix), other=0),
    )
    valid &= cont >= 0  # A copy can reach a gap in the staged history.
    draft_ids = tl.load(draft + r * NDRAFT + i, mask=draft_mask, other=0).to(tl.int32)
    same = (
        tl.sum((draft_mask & ~(valid & (cont == draft_ids))).to(tl.int32), axis=0) == 0
    )
    use_lookup |= has & same & (tl.load(meta + 1) >= 0)
    blk = tl.where(use_lookup & valid, cont, draft_ids)
    tl.store(out + r * out_stride + i, blk.to(out.dtype.element_ty), mask=block_mask)
    tl.store(arow + i, tl.where(use_lookup | ~valid, draft_ids, cont), mask=draft_mask)
    tl.store(base + prefix, bonus_id)
    tl.store(base + prefix + 1 + i, blk, mask=block_mask & (prefix + 1 + i < WIDTH))
    o1 = tl.load(top + row * 4 * NP + q)
    s0 = tl.max(o1, axis=0)
    o2 = tl.maximum(tl.load(top + row * 4 * NP + NP + q), tl.where(o1 < s0, o1, -1))
    m2 = tl.max(o2, axis=0).to(tl.int64)
    pa, pb = s0.to(tl.int64) + KEY + i, m2 + KEY + i
    ka = (m2 >= 0) & (pa <= prefix)
    va = tl.where(
        pa == prefix, bonus_id, tl.load(base + pa, mask=ka & (pa < prefix), other=0)
    )
    agreement = tl.min(
        tl.where(ka & (va != tl.load(base + pb, mask=ka, other=0)), i, NPAD), 0
    )
    # If the continuations agree throughout, count only positions actually compared.
    agreement = tl.minimum(agreement, tl.sum(ka.to(tl.int32), 0))
    tl.store(
        meta + 5,
        has.to(tl.int32) | copy * 2 | use_lookup.to(tl.int32) * 4 | agreement << 12,
    )
    tl.store(meta + 2, match.to(tl.int32))
    tl.store(meta + 3, (prefix + 1).to(tl.int32))
    if BITS > 0:
        j = tl.arange(0, NPAD)
        e = prefix - j
        new = (e >= block_start) & (e >= 3)
        t3 = tl.where(j == 0, bonus_id, tl.load(base + e, mask=new & (j > 0), other=0))
        t2 = tl.load(base + e - 1, mask=new, other=0)
        t1 = tl.load(base + e - 2, mask=new, other=0)
        g = gram_bit(tl.load(base + e - 3, mask=new, other=0), t1, t2, t3, BITS)
        bits = seen + row * (BITS // 32)
        tl.atomic_or(bits + (g >> 5), (1 << (g & 31)).to(tl.int32), mask=new)


@triton.jit(do_not_specialize=["src", "rows", "dst", "n"])
def _to_host(
    src, rows, dst, n, FC: tl.constexpr, STRIDE: tl.constexpr, GATHER: tl.constexpr
):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    m, o = i < n, i
    if GATHER:  # src[rows[i], FC]
        o = tl.load(rows + i, mask=m, other=0).to(tl.int64) * STRIDE + FC
    tl.store(dst + i, tl.load(src + o, mask=m, other=0).to(tl.int32), mask=m)


def to_host(src, dst, rows=None, fc=0, stride=1):
    """A few int32s into pinned host memory, stored from an SM: a copy engine's
    device-to-host copy would queue behind bulk DMA (a KV write-back)."""
    n, g = dst.numel(), rows is not None
    _to_host[(triton.cdiv(n, 32),)](
        src, rows if g else src, dst, n, FC=fc, STRIDE=stride, GATHER=g
    )


class DFlashPromptLookup:
    FLAGS, FROM_LOOKUP = 5, 4

    def __init__(self, req_to_token, block_size, device, full=0, tokenizer=None):
        self.key, self.device, self.hist = block_size, device, None
        ids = sorted(getattr(tokenizer, "added_tokens_decoder", None) or ())
        end = [i for i in ids if i >= len(tokenizer) - len(ids)]
        self.ctrl = end[0] if end else 1 << 30
        self.nblk = (full or block_size) - 1
        self.npad = triton.next_power_of_2(self.nblk)
        self.bits = 1 << 22 if envs.SGLANG_ENABLE_DFLASH_TOKEN_TREE.get() else 0
        self.ensure_capacity(req_to_token)

    def ensure_capacity(self, req_to_token):
        if self.hist is not None and self.hist.shape == req_to_token.shape:
            return self
        (rows, self.width), d = req_to_token.shape, self.key - 1
        i32 = dict(dtype=torch.int32, device=self.device)
        self.hist = torch.zeros((rows, self.width), **i32)
        self._reset = torch.tensor([0, 0, -1, 0, -1, 0], **i32)
        self.state = self._reset.expand(rows, 6).clone()
        self.np = triton.next_power_of_2(triton.cdiv(self.width, 4096))
        self.top = torch.full((rows, 4 * self.np), -1, **i32)
        self._alt, self._owner = torch.empty((rows, d), **i32), {}
        self.seen = torch.zeros((rows, max(self.bits // 32, 1)), **i32)
        pin, k, nr = self.hist.is_cuda, max(1, min(rows, 32)), 2 * max(rows, 64)
        self._stage = torch.empty((k, self.width), dtype=torch.int32, pin_memory=pin)
        self._meta = torch.empty((8, nr), dtype=torch.int64, pin_memory=pin)
        self._mgpu = torch.empty(nr, dtype=torch.int64, device=self.device)
        self._ev = [torch.cuda.Event() for _ in range(k)] if pin else None
        self._mev = [torch.cuda.Event() for _ in range(8)] if pin else None
        self._cur = self._mcur = 0
        return self

    def forget(self, reqs):
        for r in reqs:
            r._want_wide = False
            self._owner.pop(r.kv.req_pool_idx, None)

    def stage(self, reqs, busy=None):
        rst, lens, pin = [], [], self.hist.is_cuda
        stm = torch.cuda.current_stream(self.hist.device) if pin else None
        for r in reqs:
            row, ep = r.kv.req_pool_idx, getattr(r, "retraction_count", 0)
            owner = self._owner.get(row)
            if row is None or (
                owner is not None and owner[0]() is r and owner[1] == ep
            ):
                continue
            if busy is not None and not busy():
                break
            a, b = r.origin_input_ids, r.output_ids
            n = min(len(a) + len(b), self.width)
            if n:
                s = self._cur % len(self._stage)
                self._cur += 1
                if self._ev is not None and not self._ev[s].query():
                    self._ev[s].synchronize()
                src = self._stage[s, :n]
                dst, k = src.numpy(), min(len(a), n)
                if k:
                    dst[:k] = memoryview(a)[:k] if isinstance(a, array) else a[:k]
                if n > k:
                    dst[k:] = (
                        memoryview(b)[: n - k] if isinstance(b, array) else b[: n - k]
                    )
                self.hist[row, :n].copy_(src, non_blocking=pin)
                if self._ev is not None:
                    self._ev[s].record(stm)
            self._owner[row] = (weakref.ref(r), ep)
            r._want_wide = False
            rst.append(row)
            lens.append(n)
        if rst:
            m, ms = len(rst), self._mcur & 7
            self._mcur += 1
            if self._mev is not None and not self._mev[ms].query():
                self._mev[ms].synchronize()
            hm, gm = self._meta[ms, : 2 * m], self._mgpu[: 2 * m]
            hm_np = hm.numpy()
            hm_np[:m], hm_np[m:] = rst, lens
            gm.copy_(hm, non_blocking=pin)
            if self._mev is not None:
                self._mev[ms].record(stm)
            idx = gm[:m]
            self.state[idx] = self._reset
            if self.bits:
                self.seen[idx] = self._reset[0]
            grid = (m, triton.cdiv(self.width, 4096))
            seen_kernel[grid](
                self.hist, idx, gm[m:], self.seen, WIDTH=self.width, BITS=self.bits
            )

    def fill_block(self, reqs, rows, prefix, bonus, draft, out):
        self.stage(reqs)
        a = (self.hist, *(t.contiguous() for t in (rows, prefix, bonus)), self.state)
        a, bs = (*a, self.top), draft.shape[0]
        kw = dict(KEY=self.key, WIDTH=self.width)
        _search_kernel[(bs, self.np)](*a, **kw, CTRL=self.ctrl)
        dc, st = draft.contiguous(), out.stride(0)
        nd = dict(NP=self.np, NBLK=self.nblk, NPAD=self.npad, BITS=self.bits)
        _splice_kernel[(bs,)](*a, dc, out, st, self._alt, self.seen, **nd, **kw)


_BATCH = ("reqs", "req_pool_indices", "seq_lens", "seq_lens_cpu")


class WideVerify:
    """Packs a lookup request's running copy as up to w / u 8-row verify units a step, under the graph's unit cap."""

    def __init__(self, unit_bs: int, full_bs: int):
        self.u, self.w = unit_bs, full_bs
        self.t = full_bs // unit_bs - 1  # tail units a request can add
        self.k, self.tails, self.prev, self.ev = 0, [], None, torch.cuda.Event()
        hb = torch.zeros((4, 2, 64), dtype=torch.int32).pin_memory()
        self._hb, self._hs = list(hb), 0
        self._hev = [torch.cuda.Event() for _ in range(4)]
        x = torch.zeros(6, dtype=torch.int32, device="cuda")
        to_host(x, hb[0, 0, :4])  # both forms compiled before serving
        to_host(x, hb[0, 1, :1], x[:1].long(), DFlashPromptLookup.FLAGS, 6)
        self._hev[0].record()

    def slice_draft(self, ids, pos, loc):
        self.full_pos, self.full_loc = pos, loc
        return tuple(x[:, : self.u].contiguous() for x in (ids, pos, loc))

    def pick(self, wkr, batch, lookup, full_tokens):
        n, u = len(batch.reqs), self.u
        tails, s = [0] * n, (self._hs + 1) % 4
        self._hs, ev = s, self._hev[s]
        if not ev.query():
            ev.synchronize()
        if self._hb[s].shape[1] < n:
            self._hb[s] = torch.zeros((2, triton.cdiv(n, 4) * 4)).int().pin_memory()
        hb = self._hb[s][:, :n]
        hb.zero_()
        if lookup is not None:
            to_host(lookup.state, hb[0], batch.req_pool_indices, lookup.FLAGS, 6)
        ev.record()
        prev, self.prev = self.prev, (list(batch.reqs), tails, hb, s)
        if (
            lookup is not None
            and wkr._can_skip_verify_logits(batch, batch.sampling_info)
            and not wkr._need_mamba_verify_commit
        ):
            from sglang.srt.runtime_context import get_exec

            mr = wkr.target_worker.model_runner
            dcg = get_exec().graph.cuda_graph_config.decode
            cap = min(
                int(max(dcg.bs) if dcg.bs else (dcg.max_bs or 32)),
                mr.req_to_token_pool.size,
            )
            rem = max(0, cap - n)
            if rem and prev is not None:
                self.ev.synchronize()
                for r, f, c, t in zip(prev[0], *prev[2].tolist(), prev[1]):
                    sp, lk = r.sampling_params, f & DFlashPromptLookup.FROM_LOOKUP
                    left = (sp.max_new_tokens - len(r.output_ids) - c - 1) // u
                    w = 0
                    # Ramp, speed only (set from served reads): early whole-block copies at t>0 ask 4t+3.
                    if lk and c >= u * (1 + t):
                        if not getattr(r, "_want_wide", 0):  # the run's first block
                            r._wide_head = len(r.output_ids) <= 3 * u
                        w = 4 * t + 3 if t and r._wide_head else t + 1
                        w = max(w, ((f >> 12) - c) // u)
                    r._want_wide = max(0, min(self.t, w, left))
            ctx = mr.model_config.context_len - self.w
            want = [
                min(
                    self.t,
                    int(getattr(r, "_want_wide", 0)),
                    max(0, (ctx - int(r.kv.kv_committed_len)) // u - 1),
                )
                for r in batch.reqs
            ]
            for lvl in range(1, self.t + 1):
                for i, wn in enumerate(want):
                    if wn >= lvl and rem > 0:
                        tails[i] += 1
                        rem -= 1
        self.tails, self.k, self.full_tokens = tails, sum(tails), full_tokens
        return full_tokens[:, : self.u].contiguous()

    def _units(self, x):
        return x.reshape(x.shape[0], -1, self.u)  # [requests, units, rows]

    def expand_verify(self, wkr, batch, draft_in, tok_head, pos, loc, plan):
        # Each tail block needs its owner's request and KV pool index in the verify ForwardBatch.
        # Once prepare_for_verify builds it, restore_batch puts back the per-request fields.
        self._saved = [getattr(batch, a) for a in _BATCH]
        rq, rp, sl, sc = self._saved
        if not self.k:
            return tok_head.reshape(-1), pos, loc, plan
        u, dev = self.u, tok_head.device
        wi = [i for i, t in enumerate(self.tails) for _ in range(t)]
        wj = [j + 1 for t in self.tails for j in range(t)]
        ic = torch.tensor([wi, wj], dtype=torch.long, pin_memory=True)
        wc, jc = ic[0], ic[1]
        iv = ic.to(dev, non_blocking=True)
        wd, jd = self.wide_dev, self.tail_dev = iv[0], iv[1]
        self.tok_tail = tt = self._units(self.full_tokens)[wd, jd]
        pt = self._units(self.full_pos)[wd, jd]
        lt = self._units(self.full_loc)[wd, jd]
        ids = torch.cat([tok_head.reshape(-1), tt.reshape(-1)])
        self._pos = (pos, pt.reshape(-1))
        pos = torch.cat(self._pos)
        loc = torch.cat([loc, lt.reshape(-1)])
        batch.reqs = rq + [rq[i] for i in wi]
        batch.req_pool_indices = torch.cat([rp, rp.index_select(0, wd)])
        batch.seq_lens = torch.cat([sl, sl.index_select(0, wd) + (u * jd).to(sl.dtype)])
        pc = None
        if sc is not None:
            pc = torch.cat([sc, sc.index_select(0, wc) + (u * jc).to(sc.dtype)])
            batch.seq_lens_cpu = pc
        elif (nk := draft_in.nxt_kv_lens_cpu) is not None:
            pc = torch.cat([nk, nk.index_select(0, wc)])
            batch.seq_lens_cpu = pc - u
        plan = wkr.target_worker.model_runner.kv_index_translator.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            seq_lens_cpu=pc,
            write_virtual=loc,
            read_extent=u,
        )
        return ids, pos, loc, plan

    def restore_batch(self, batch) -> None:
        for a, v in zip(_BATCH, self._saved):
            setattr(batch, a, v)
        batch.out_cache_loc = self.full_loc.reshape(-1)

    def widen(self, tok_head, pred, bs, path):
        u, w, k, ft = self.u, self.w, self.k, self.full_tokens
        if not k:
            return tok_head, pred[:bs].contiguous()
        ft[:, :u].copy_(tok_head)
        ft[:, u:].fill_(-1)
        pf = pred.new_zeros((bs, w))
        pf[:, :u].copy_(pred[:bs])
        wd, jd = self.wide_dev, self.tail_dev
        self._units(ft)[wd, jd] = self.tok_tail
        self._units(pf)[wd, jd] = pred[bs:]
        if path is not None:  # the tail units are chains
            r = torch.arange(bs * u, (bs + k) * u, device=path.device)
            path[bs * u : (bs + k) * u] = r
        return ft, pf

    def notify(self, commit_lens):
        """The step's commit lengths go to the host as soon as accept has them: the next pick waits for them."""
        to_host(commit_lens, self.prev[2][1])
        self._hev[self.prev[3]].record()
        self.ev.record()

    def finish(self, pos, commit_lens, out_tokens):
        u, cl = self.u, commit_lens
        cu = cl.clamp(max=u)
        if self.k:
            pos = torch.cat(self._pos)
            tail = cl.index_select(0, self.wide_dev) - (u * self.tail_dev).to(cl.dtype)
            cu = torch.cat([cu, tail.clamp(min=0, max=u)])
        if out_tokens.shape[1] < self.w:
            pad = out_tokens.new_zeros((out_tokens.shape[0], self.w))
            pad[:, : out_tokens.shape[1]] = out_tokens
            out_tokens = pad
        return pos, cu, out_tokens
