# Prompt-lookup fill of the DFlash draft block.
#
# DFlash proposes a block of tokens and the target verifies every one of them,
# so the choice of proposal cannot change which tokens greedy verification
# accepts. When a model re-emits spans it has already seen (tool output, file
# contents, its own earlier code), the block's tail slots can be read from the
# request's own context: after DFlash has proposed, this module looks the
# trailing n-gram up in the request's token history; where the lookup agrees
# with DFlash's first proposals it fills the slots after them, and where the
# context match is long it proposes the whole continuation. Nothing outside the
# request is consulted.
#
# No host synchronization on the decode path: the token buffer is appended on
# the device (bonus token at block start, accepted tokens after verify) and the
# lookup runs as one Triton program per request. The slow torch path exists for
# the startup self-test and as a reference; a mismatch disables the fill.
#
# Proposals reach the target only through the TP broadcast from rank 0 that the
# worker runs after step(), so a rank that disabled itself still verifies the
# same block as the others, and any state error here can only cost acceptance.
import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - platforms without triton
    _HAS_TRITON = False

KEY = 8  # trailing n-gram length, bonus token included; picked on an offline replay of coding transcripts
AGREE = 1  # DFlash slots that must agree with the lookup before its tail is used
LONG = 16  # context match length that lets the lookup replace the whole block
BACK = LONG - KEY  # extra tokens compared backwards for the long-match test
TAIL = 7  # draft slots after the bonus (block of 8)
SCAN = 2048  # positions per scan block
STAT_EVERY = 16  # one eligible step in this many is checked for fills; arbitrary, keeps the cost near zero
LOG_EVERY = 4096  # steps between counter lines; each line is one host read
LOG_FIRST = 128  # first counter line; doubles up to LOG_EVERY, since a short run may never reach it


if _HAS_TRITON:

    @triton.jit
    def _pl_step_kernel(
        tok_ptr,
        len_ptr,
        slot_ptr,
        draft_ptr,
        prefix_ptr,
        L,
        do_fill,
        K: tl.constexpr,
        BACK: tl.constexpr,
        TAIL: tl.constexpr,
        SCAN: tl.constexpr,
        AGREE_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        slot = tl.load(slot_ptr + row).to(tl.int64)
        base = tok_ptr + slot * L
        n0 = tl.load(len_ptr + slot)
        bonus = tl.load(draft_ptr + row * (TAIL + 1)).to(tl.int32)
        # Append the bonus token (block slot 0) when it fits.
        fits = n0 + TAIL + 1 < L
        tl.store(base + n0, bonus, mask=fits)
        n = n0 + 1
        tl.store(len_ptr + slot, n, mask=fits)
        # A buffer out of step with the committed length (seq_lens) must not feed the key.
        go = fits & (do_fill != 0) & (n - K > 0) & (n0 == tl.load(prefix_ptr + row))
        # Trailing key: the last K tokens, bonus last. Candidate positions p in
        # [0, last) satisfy p + K <= n - 1, so a continuation token exists.
        last = tl.where(go, n - K, 0)
        best = -1
        nblk = (last + SCAN - 1) // SCAN
        for b in range(0, nblk):
            offs = b * SCAN + tl.arange(0, SCAN)
            ok = offs < last
            m = ok
            for i in tl.static_range(K):
                kt = tl.load(base + n - K + i, mask=go, other=-3)
                t = tl.load(base + offs + i, mask=ok, other=-1)
                m = m & (t == kt)
            bb = tl.max(tl.where(m, offs, -1), axis=0)
            best = tl.maximum(best, bb)
        found = go & (best >= 0)
        # Long match: extend the agreement backwards past the key.
        ext = 0
        alive = found
        for t in tl.static_range(1, BACK + 1):
            inb = alive & (best - t >= 0) & (n - K - t >= 0)
            a = tl.load(base + best - t, mask=inb, other=-1)
            c = tl.load(base + n - K - t, mask=inb, other=-2)
            alive = inb & (a == c)
            ext += alive.to(tl.int32)
        long = found & (ext >= BACK)
        # Agreement of DFlash's proposals with the continuation.
        agree = found
        m_agree = 0
        for j in tl.static_range(TAIL):
            vj = found & (best + K + j <= n - 1)
            cj = tl.load(base + best + K + j, mask=vj, other=-1)
            dj = tl.load(draft_ptr + row * (TAIL + 1) + 1 + j).to(tl.int32)
            agree = agree & vj & (cj == dj)
            m_agree += agree.to(tl.int32)
        use_tail = found & (m_agree >= AGREE_C)
        for j in tl.static_range(TAIL):
            vj = found & (best + K + j <= n - 1)
            cj = tl.load(base + best + K + j, mask=vj, other=-1)
            w = vj & (long | (use_tail & (j >= m_agree)))
            tl.store(draft_ptr + row * (TAIL + 1) + 1 + j, cj.to(tl.int64), mask=w)

    @triton.jit
    def _pl_accept_kernel(
        tok_ptr,
        len_ptr,
        slot_ptr,
        out_ptr,
        acc_ptr,
        L,
        TAIL: tl.constexpr,
    ):
        row = tl.program_id(0)
        slot = tl.load(slot_ptr + row).to(tl.int64)
        base = tok_ptr + slot * L
        n = tl.load(len_ptr + slot)
        a = tl.load(acc_ptr + row).to(tl.int32)
        a = tl.minimum(tl.maximum(a, 0), TAIL)
        fits = n + TAIL + 1 < L
        for j in tl.static_range(TAIL):
            v = fits & (j < a)
            t = tl.load(out_ptr + row * (TAIL + 1) + j, mask=v, other=0).to(tl.int32)
            tl.store(base + n + j, t, mask=v)
        tl.store(len_ptr + slot, n + a, mask=fits)


def step_reference(tok: torch.Tensor, lens: torch.Tensor, slots, draft: torch.Tensor, do_fill: bool, prefix_lens=None):
    """Torch twin of _pl_step_kernel (any device): appends the bonus, fills the block in place."""
    L = tok.shape[1]
    for row, slot in enumerate(slots.tolist()):
        n0 = int(lens[slot])
        if n0 + TAIL + 1 >= L:
            continue
        tok[slot, n0] = int(draft[row, 0])
        n = n0 + 1
        lens[slot] = n
        if not do_fill or (prefix_lens is not None and n0 != int(prefix_lens[row])):
            continue
        last = n - KEY
        if last <= 0:
            continue
        seq = tok[slot, :n]
        key = seq[n - KEY:]
        win = seq[:last + KEY - 1].unfold(0, KEY, 1)[:last]
        hit = (win == key).all(dim=1).nonzero()
        if hit.numel() == 0:
            continue
        best = int(hit[-1])
        ext = 0
        for t in range(1, BACK + 1):
            if best - t < 0 or int(seq[best - t]) != int(seq[n - KEY - t]):
                break
            ext += 1
        long = ext >= BACK
        valid = [best + KEY + j <= n - 1 for j in range(TAIL)]
        cont = [int(seq[best + KEY + j]) if valid[j] else -1 for j in range(TAIL)]
        m_agree = 0
        for j in range(TAIL):
            if valid[j] and cont[j] == int(draft[row, 1 + j]):
                m_agree += 1
            else:
                break
        use_tail = m_agree >= AGREE
        for j in range(TAIL):
            if valid[j] and (long or (use_tail and j >= m_agree)):
                draft[row, 1 + j] = cont[j]


def accept_reference(tok: torch.Tensor, lens: torch.Tensor, slots, out_tokens: torch.Tensor, accept_len: torch.Tensor):
    """Torch twin of _pl_accept_kernel: appends the accepted drafted tokens (not the new bonus)."""
    L = tok.shape[1]
    for row, slot in enumerate(slots.tolist()):
        n = int(lens[slot])
        a = min(max(int(accept_len[row]), 0), TAIL)
        if n + TAIL + 1 >= L:
            continue
        if a > 0:
            tok[slot, n:n + a] = out_tokens[row, :a].to(torch.int32)
        lens[slot] = n + a


class PromptLookupState:
    """Per-slot token ids of the running requests, on the device, and the block fill."""

    def __init__(self, num_slots: int, max_len: int, device):
        self.device = device
        self.max_len = int(max_len)
        self.tok = torch.zeros((int(num_slots), self.max_len), dtype=torch.int32, device=device)
        self.lens = torch.zeros((int(num_slots),), dtype=torch.int32, device=device)
        # slot -> (request, pool row generation) of the history in tok[slot]. The generation counter
        # restarts when the pool is cleared; the request reference keeps the identity exact.
        self._owner: dict[int, tuple] = {}
        self.enabled = _HAS_TRITON and device.type == "cuda"
        self.steps = 0
        self.eligible_steps = 0
        self.selector_steps = 0
        self.rows_checked = 0
        self.rows_filled = torch.zeros((), dtype=torch.int64, device=device)
        if self.enabled:
            self.enabled = self._self_test()
        logger.info("DFlash prompt lookup: %s", "enabled" if self.enabled else "disabled")

    def _self_test(self) -> bool:
        """Triton vs the torch twin with every outcome forced; a mismatch disables the fill."""
        try:
            g = torch.Generator(device="cpu").manual_seed(1234)
            rows, L = 8, 4096
            tok = torch.randint(0, 50, (rows + 1, L), generator=g).to(torch.int32)
            # One row per outcome, in block order: long match in the second scan block; short match
            # with the bare minimum of agreement and an older decoy; short match DFlash contradicts;
            # no match; shorter than the key; at the context limit; overlap with a short continuation;
            # a long match behind a buffer that is out of step with the committed length.
            short = KEY + 2
            n0 = 3000 + short - 1
            tok[1, 3000:3400] = tok[1, 2200:2600]
            tok[2, 3000:3000 + short] = tok[2, 2300:2300 + short]
            tok[2, 10:10 + KEY] = tok[2, 2300 + short - KEY:2300 + short]
            tok[3, 3000:3000 + short] = tok[3, 100:100 + short]
            tok[7, 1000:1060] = tok[7, 1000:1003].repeat(20)
            tok[8, 3000:3400] = tok[8, 2200:2600]
            lens = torch.tensor([0, 3300, n0, n0, 300, KEY - 1, L - TAIL - 1, 1059, 3300], dtype=torch.int32)
            slots = torch.arange(1, rows + 1)
            prefix = lens[1:].clone()
            prefix[7] -= 1
            for do_fill in (True, False):
                draft = torch.randint(0, 50, (rows, TAIL + 1), generator=g).to(torch.int64)
                draft[0, 0] = tok[1, 3300]
                draft[1, 0] = tok[2, n0]
                draft[1, 1:1 + AGREE] = tok[2, 2300 + short:2300 + short + AGREE]
                draft[2, 0] = tok[3, n0]
                draft[2, 1] = 99
                draft[6, 0] = tok[7, 1059]
                draft[7, 0] = tok[8, 3300]
                before = draft.clone()
                pre = prefix.to(torch.int64 if do_fill else torch.int32).to(self.device)
                a = (tok.clone().to(self.device), lens.clone().to(self.device), draft.clone().to(self.device))
                b = (tok.clone().to(self.device), lens.clone().to(self.device), draft.clone().to(self.device))
                self._step_triton(a[0], a[1], slots.to(self.device), a[2], do_fill, pre)
                step_reference(b[0], b[1], slots, b[2], do_fill, pre)
                acc = torch.tensor([3, 0, 7, 1, 2, 1, -1, 2], dtype=torch.int32)
                out = torch.randint(0, 50, (rows, TAIL + 1), generator=g).to(torch.int64)
                self._accept_triton(a[0], a[1], slots.to(self.device), out.to(self.device), acc.to(self.device))
                accept_reference(b[0], b[1], slots, out, acc)
                torch.cuda.synchronize()
                filled = (b[2].cpu() != before).any(dim=1).tolist()
                if filled != [do_fill, do_fill, False, False, False, False, do_fill, False]:
                    logger.warning("DFlash prompt lookup self-test did not reach its cases: %s", filled)
                    return False
                if not (torch.equal(a[0].cpu(), b[0].cpu()) and torch.equal(a[1].cpu(), b[1].cpu())
                        and torch.equal(a[2].cpu(), b[2].cpu())):
                    logger.warning("DFlash prompt lookup self-test mismatch (do_fill=%s)", do_fill)
                    return False
            return True
        except Exception as e:  # pragma: no cover
            logger.warning("DFlash prompt lookup self-test failed: %s", e)
            return False

    def _step_triton(self, tok, lens, slots, draft, do_fill: bool, prefix_lens):
        bs = int(draft.shape[0])
        if bs == 0:
            return
        _pl_step_kernel[(bs,)](tok, lens, slots, draft, prefix_lens, tok.shape[1], 1 if do_fill else 0,
                               K=KEY, BACK=BACK, TAIL=TAIL, SCAN=SCAN, AGREE_C=AGREE)

    def _accept_triton(self, tok, lens, slots, out_tokens, accept_len):
        bs = int(out_tokens.shape[0])
        if bs == 0:
            return
        _pl_accept_kernel[(bs,)](tok, lens, slots, out_tokens, accept_len, tok.shape[1], TAIL=TAIL)

    def _disable(self, where: str, e: Exception):
        self.enabled = False
        logger.warning("DFlash prompt lookup disabled after a failure in %s: %s", where, e)

    def fill_from_reqs(self, reqs, req_pool_indices_cpu: torch.Tensor, generations: torch.Tensor):
        """At prefill: each request's prompt plus its committed output (retracted requests resume with both).

        Runs after the target prefill launch, on CPU indices and a pinned non-blocking copy, so it
        adds no stream drain in front of that launch. A request that keeps its pool row is never
        rebuilt: a repeated chunk has nothing new, and in a mixed batch host output lags the device.
        """
        if not self.enabled or len(reqs) == 0:
            return
        try:
            for req, slot in zip(reqs, req_pool_indices_cpu.tolist()):
                generation = int(generations[slot])
                owner = self._owner.get(slot)
                if owner is not None and owner[0] is req and owner[1] == generation:
                    continue
                self._owner[slot] = (req, generation)
                self.lens[slot] = 0
                n_out = len(req.output_ids)
                n = len(req.origin_input_ids) + n_out
                if n + TAIL + 1 >= self.max_len:
                    continue
                ids = _as_int32(req.origin_input_ids)
                if n_out:
                    ids = torch.cat((ids, _as_int32(req.output_ids)))
                if self.device.type == "cuda":
                    ids = ids.pin_memory()
                self.tok[slot, :n].copy_(ids, non_blocking=True)
                self.lens[slot] = n
        except Exception as e:
            self._disable("fill_from_reqs", e)

    def step(self, req_pool_indices: torch.Tensor, draft_tokens: torch.Tensor, do_fill: bool, prefix_lens: torch.Tensor,
             selector: bool = False):
        """After DFlash proposed: append the bonus and, if do_fill, rewrite the block's tail in place.

        On any failure the block is restored, so this rank proposes exactly what DFlash drafted.
        """
        if not self.enabled:
            return
        keep = draft_tokens.clone() if do_fill else None
        try:
            self._step_triton(self.tok, self.lens, req_pool_indices, draft_tokens, do_fill, prefix_lens)
            self._count(draft_tokens, keep, selector)
        except Exception as e:
            if keep is not None:
                draft_tokens.copy_(keep)
            self._disable("step", e)

    def _count(self, draft_tokens: torch.Tensor, keep, selector: bool):
        self.steps += 1
        self.eligible_steps += keep is not None
        self.selector_steps += selector
        if keep is not None and self.eligible_steps % STAT_EVERY == 0:
            self.rows_checked += int(draft_tokens.shape[0])
            self.rows_filled = self.rows_filled + (draft_tokens != keep).any(dim=1).sum()
        doubling = LOG_FIRST <= self.steps < LOG_EVERY and self.steps & (self.steps - 1) == 0
        if doubling or self.steps % LOG_EVERY == 0:
            logger.info(
                "DFlash prompt lookup: steps %d, eligible %d, selector %d, rows checked %d, filled %d",
                self.steps, self.eligible_steps, self.selector_steps, self.rows_checked, int(self.rows_filled),
            )

    def accepted(self, req_pool_indices: torch.Tensor, out_tokens: torch.Tensor, accept_len: torch.Tensor):
        if not self.enabled:
            return
        try:
            self._accept_triton(self.tok, self.lens, req_pool_indices, out_tokens, accept_len)
        except Exception as e:
            self._disable("accepted", e)


def _as_int32(ids) -> torch.Tensor:
    return torch.from_numpy(np.asarray(ids, dtype=np.int32))


class _Disabled:
    """Stands in when the state cannot be built: every hook is a no-op, the TP broadcast still runs."""

    enabled = False

    def fill_from_reqs(self, reqs, req_pool_indices_cpu, generations):
        pass

    def step(self, req_pool_indices, draft_tokens, do_fill, prefix_lens, selector=False):
        pass

    def accepted(self, req_pool_indices, out_tokens, accept_len):
        pass


def make_state(num_slots: int, max_len: int, device, block_size: int):
    if block_size != TAIL + 1:
        return _Disabled()
    try:
        return PromptLookupState(num_slots=num_slots, max_len=max_len, device=device)
    except Exception as e:
        logger.warning("DFlash prompt lookup not built: %s", e)
        return _Disabled()
