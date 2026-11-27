"""Prompt-lookup drafting alongside DFlash, for greedy rows: greedy verify commits the target's argmax either way,
so only the accept length changes, and a chained block counts only when every token before it was accepted."""

from collections import deque
from typing import Dict, List, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.mem_cache.allocation_sizing import get_dflash_lookup_max_blocks
from sglang.srt.utils import async_d2h, async_h2d

MIN_MATCH = 4
MIN_AGREE = 2  # a wrong swap costs accept length, never a token; 1 is wrong too often
AGREE_MATCH = 12  # and under 12 it costs more in text that copies little than it gains
_SPAN = 16  # suffix tokens compared per candidate match
_CHUNK = 1024  # candidate match ends per search program


@triton.jit
def _search_kernel(
    ids,
    stride,
    draft_tokens,
    prefix_lens,
    slots,
    best,
    SPAN: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * CHUNK
    # History length; the anchor sits at index n.
    n = tl.load(prefix_lens + row).to(tl.int32)
    if start < n:
        base = ids + tl.load(slots + row).to(tl.int64) * stride
        e = start + tl.arange(0, CHUNK)  # candidate match ends
        run = e < n
        m = tl.zeros([CHUNK], tl.int32)
        for i in tl.static_range(SPAN):
            if i == 0:
                want = tl.load(draft_tokens + row * BLOCK_SIZE).to(tl.int32)
            else:
                want = tl.load(base + n - i, mask=n >= i, other=-1)
            got = tl.load(base + e - i, mask=run & (e >= i), other=-2)
            run = run & (got == want)
            m += run.to(tl.int32)
        # Longest match wins, then the most recent: one order-independent max per program.
        key = tl.where(m >= 3, (m.to(tl.int64) << 32) | e.to(tl.int64), 0)
        tl.atomic_max(best + row, tl.max(key, axis=0))


@triton.jit
def _history_at(base, pos, n, anchor, valid):
    # Token at history ``pos``: the anchor at ``n``, -1 where not ``valid`` or past it.
    tok = tl.load(base + pos, mask=valid & (pos < n), other=-1)
    return tl.where(valid & (pos == n), anchor, tok)


@triton.jit
def _splice_kernel(
    ids,
    stride,
    draft_tokens,
    prefix_lens,
    slots,
    greedy,
    best,
    prev_prop,
    prev_pos,
    vocab_size,
    num_blocks,
    chains,
    hits,
    MIN_MATCH: tl.constexpr,
    MIN_AGREE: tl.constexpr,
    AGREE_MATCH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CHAIN_SIZE: tl.constexpr,
    PADDED_CHAIN_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    base = ids + slot * stride
    n = tl.load(prefix_lens + row).to(tl.int32)
    # Chain slots: 0 is the anchor, 1..BLOCK_SIZE - 1 the drafts, then the chained blocks,
    # the rest padding. The row verifies the first ``width``.
    width = tl.load(num_blocks + row).to(tl.int32) * BLOCK_SIZE
    k = tl.arange(0, PADDED_CHAIN_SIZE)
    in_block = k < BLOCK_SIZE
    in_chain = k < CHAIN_SIZE
    block = tl.load(draft_tokens + row * BLOCK_SIZE + k, mask=in_block, other=0).to(
        tl.int32
    )
    anchor = tl.sum(tl.where(k == 0, block, 0), axis=0)

    # Did the previous proposal (slot k at position p + k) match every token committed since, anchor included?
    # -2 is the slot after the last one it verified: the bonus of a full accept, never proposed.
    p = tl.load(prev_pos + slot)
    pos = p + k
    check = (p >= 0) & (k > 0) & in_chain & (pos <= n)
    prop = tl.load(prev_prop + slot * CHAIN_SIZE + k, mask=in_chain, other=-1)
    miss = check & (prop != -2) & (prop != _history_at(base, pos, n, anchor, check))
    copy_ok = (p >= 0) & (tl.sum(miss.to(tl.int32), axis=0) == 0)

    key = tl.load(best + row)
    m = (key >> 32).to(tl.int32)
    e = (key & 0xFFFFFFFF).to(tl.int32)
    found = m >= 3
    # The history after the match, slot k continuing at position n + k.
    cont = _history_at(
        base, e + k, n, anchor, found & in_chain & (k > 0) & (e + k <= n)
    )
    # History keeps raw prompt ids, which may exceed the target's vocab (multimodal placeholders); drop those.
    in_vocab = tl.sum((in_block & (cont >= vocab_size)).to(tl.int32), axis=0) == 0
    # DFlash's own first drafts equal to a long match's proposal vouch for it like a matched one before.
    lead = in_block & (k > 0) & (k <= MIN_AGREE)
    agree = tl.sum((lead & (block != cont)).to(tl.int32), axis=0) == 0
    vouched = copy_ok | (agree & (m >= AGREE_MATCH))
    use = (tl.load(greedy + row) != 0) & vouched & (m >= MIN_MATCH) & in_vocab
    final = tl.where(use & (cont >= 0), cont, block)
    tl.store(draft_tokens + row * BLOCK_SIZE + k, final.to(tl.int64), mask=in_block)
    # A chained slot has no draft to fall back on: without a usable history token it repeats the anchor,
    # a real id that is rarely right. -1 past the row's blocks is never accepted.
    chained = tl.where(use & (cont >= 0) & (cont < vocab_size), cont, anchor)
    verified = tl.where(in_block, final, tl.where(k < width, chained, -1))
    # The verified tokens become history; the committed prefix stays valid, the rest is overwritten later.
    tl.store(base + n + k, verified, mask=k < width)
    if CHAIN_SIZE > BLOCK_SIZE:
        tl.store(chains + row * CHAIN_SIZE + k, verified.to(tl.int64), mask=in_chain)
        tl.store(hits + row, use.to(tl.uint8))
    tl.store(
        prev_prop + slot * CHAIN_SIZE + k, tl.where(k == width, -2, cont), mask=in_chain
    )
    tl.store(prev_pos + slot, tl.where(found, n, -1))
    tl.store(best + row, 0)


class ChainRows:
    # Verify rows of a step whose requests chain blocks: every request's own block, in batch order,
    # then one row per chained block, the same request one more block along.

    def __init__(
        self,
        *,
        num_blocks: List[int],
        prefix_bounds: List[int],
        block_size: int,
        max_blocks: int,
        device: torch.device,
    ):
        bs = len(num_blocks)
        chained = [(i, j) for i, n in enumerate(num_blocks) for j in range(1, n)]
        reqs = list(range(bs)) + [i for i, _ in chained]
        blocks = [0] * bs + [j for _, j in chained]
        self.block_size = block_size
        self.max_blocks = max_blocks
        # Host upper bound of each row's prefix length.
        self.seq_lens_cpu = torch.tensor([prefix_bounds[i] for i in reqs])
        staged = async_h2d(num_blocks + reqs + blocks, dtype=torch.int64, device=device)
        # [bs] blocks per request; then per row its request and its block index in the chain.
        self.num_blocks, self.reqs, self.blocks = staged.split(
            [bs, len(reqs), len(reqs)]
        )

    def seq_lens(self, prefix_lens: torch.Tensor) -> torch.Tensor:
        ahead = (self.blocks * self.block_size).to(prefix_lens.dtype)
        return prefix_lens[self.reqs] + ahead

    def per_row(self, chains: torch.Tensor) -> torch.Tensor:
        # ``[bs, chain_size]`` chains as ``[num_rows, block_size]`` rows.
        return chains.view(-1, self.max_blocks, self.block_size)[self.reqs, self.blocks]

    def per_request(self, rows: torch.Tensor, *, fill: int) -> torch.Tensor:
        # ``[num_rows, block_size]`` rows as ``[bs, chain_size]`` chains, ``fill`` where no row is.
        bs = self.num_blocks.numel()
        chains = rows.new_full((bs, self.max_blocks, self.block_size), fill)
        chains[self.reqs, self.blocks] = rows
        return chains.view(bs, -1)

    def commit_lens(self, commit_lens: torch.Tensor) -> torch.Tensor:
        ahead = (self.blocks * self.block_size).to(commit_lens.dtype)
        return (commit_lens[self.reqs] - ahead).clamp(0, self.block_size)


class DFlashPromptLookup:
    def __init__(
        self,
        *,
        num_slots: int,
        context_len: int,
        block_size: int,
        vocab_size: int,
        device: torch.device,
        max_rows: int = 0,
    ):
        # ``max_rows``: the most rows a verify batch may hold; 0 keeps every request to one block.
        self.block_size = block_size
        self.max_rows = max_rows
        self.max_blocks = get_dflash_lookup_max_blocks() if max_rows else 1
        self.chain_size = block_size * self.max_blocks
        self.vocab_size = vocab_size
        # Per-slot token histories, shaped like ``req_to_token``.
        self.ids = torch.zeros(
            (num_slots, context_len + block_size), dtype=torch.int32, device=device
        )
        self.prev_prop = torch.full(
            (num_slots, self.chain_size), -1, dtype=torch.int32, device=device
        )
        self.prev_pos = torch.full((num_slots,), -1, dtype=torch.int32, device=device)
        self.best = torch.zeros(num_slots, dtype=torch.int64, device=device)
        # [bs, chain_size]: each request's verified block, then its chained blocks; -1 past them.
        self.chains = torch.empty(
            (num_slots, self.chain_size), dtype=torch.int64, device=device
        )
        # [bs]: whether the request's step verified the lookup proposal.
        self.hits = torch.zeros(num_slots, dtype=torch.uint8, device=device)
        self._one_block = torch.ones(num_slots, dtype=torch.int64, device=device)
        # Decode steps the scheduler has not processed: [requests, their blocks, ``hits`` on the host].
        self._steps = deque()
        # Per slot: [blocks its next step may verify, blocks of its last step].
        self._grants: Dict[int, List[int]] = {}
        # Two pinned buffers in turn: pageable copies would wait for the stream; reuse waits for its readers.
        self._staging = [
            torch.empty(0, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._staged = [torch.get_device_module(device).Event() for _ in range(2)]
        self._turn = 0

    def write_prompts(self, prompts) -> None:
        # At extend: each ``(slot, tokens)`` request's tokens so far (``array('q')``); no previous proposal.
        self._turn ^= 1
        self._staged[self._turn].synchronize()
        total = sum(len(tokens) for _, tokens in prompts)
        if self._staging[self._turn].numel() < total:
            self._staging[self._turn] = torch.empty(
                max(total, 2 * self._staging[self._turn].numel()),
                dtype=torch.int32,
                pin_memory=True,
            )
        stage = self._staging[self._turn]
        offset = 0
        for slot, tokens in prompts:
            n = len(tokens)
            if n:
                part = stage[offset : offset + n]
                part.copy_(torch.frombuffer(tokens, dtype=torch.int64))
                self.ids[slot, :n].copy_(part, non_blocking=True)
                offset += n
            # fill_ passes the value to the kernel; item assignment copies from pageable memory and waits.
            self.prev_pos[slot].fill_(-1)
            self._grants.pop(slot, None)
        self._staged[self._turn].record()

    def plan_chain(self, *, reqs, max_chained: int) -> Optional[ChainRows]:
        # None when every request verifies one block; ``max_chained`` caps the batch's chained blocks.
        # Host state only: the same on every rank, with no wait for the step in flight.
        block_size = self.block_size
        num_blocks, bounds = [], []
        for req in reqs:
            grant = self._grants.setdefault(req.kv.req_pool_idx, [1, 0])
            # A step in flight commits all it verified at most.
            in_flight = grant[1] if self._steps else 0
            reserved = req.kv.kv_allocated_len
            room = (reserved - req.kv.kv_committed_len) // block_size - in_flight
            if room < 1:
                raise RuntimeError("DFLASH verify block outside its KV reservation")
            num_left = req.sampling_params.max_new_tokens - len(req.output_ids)
            # Blocks left to generate, less those in flight: a chain ends where one block may.
            blocks = min(
                grant[0], 1 + max_chained, -(-num_left // block_size) - in_flight, room
            )
            grant[1] = blocks = max(blocks, 1)
            max_chained -= blocks - 1
            num_blocks.append(blocks)
            bounds.append(reserved - block_size)
        self._steps.append([reqs, num_blocks, None])
        if sum(num_blocks) == len(reqs):
            return None
        return ChainRows(
            num_blocks=num_blocks,
            prefix_bounds=bounds,
            block_size=block_size,
            max_blocks=self.max_blocks,
            device=self.ids.device,
        )

    def on_verify_done(self, num_correct_drafts: List[int]) -> None:
        # The scheduler processed the oldest decode step in flight, so its ``hits`` are on the host.
        if not self._steps:
            return
        reqs, num_blocks, hits = self._steps.popleft()
        for req, blocks, hit, correct in zip(
            reqs, num_blocks, hits.tolist(), num_correct_drafts
        ):
            grant = self._grants.get(req.kv.req_pool_idx)
            # The scheduler settles no result for a finished or retracted request.
            if grant is not None and not (req.finished() or req.is_retracted):
                full = hit and correct + 1 == blocks * self.block_size
                grant[0] = min(blocks + 1, self.max_blocks) if full else 1

    def splice(
        self,
        draft_tokens: torch.Tensor,
        prefix_lens: torch.Tensor,
        slots: torch.Tensor,
        greedy: torch.Tensor,
        num_blocks: Optional[torch.Tensor] = None,
    ) -> None:
        # Rewrite ``draft_tokens`` ``[bs, block_size]`` (anchor first) in place where prompt lookup wins.
        # ``greedy`` ``[bs]`` (bool, contiguous): read in place as bytes.
        # ``num_blocks`` ``[bs]`` (int64): the blocks each request verifies this step, one by default.
        bs = draft_tokens.shape[0]
        stride = self.ids.stride(0)
        _search_kernel[(bs, triton.cdiv(self.ids.shape[1], _CHUNK))](
            self.ids,
            stride,
            draft_tokens,
            prefix_lens,
            slots,
            self.best,
            SPAN=_SPAN,
            CHUNK=_CHUNK,
            BLOCK_SIZE=self.block_size,
        )
        _splice_kernel[(bs,)](
            self.ids,
            stride,
            draft_tokens,
            prefix_lens,
            slots,
            greedy.view(torch.uint8),
            self.best,
            self.prev_prop,
            self.prev_pos,
            self.vocab_size,
            self._one_block if num_blocks is None else num_blocks,
            self.chains,
            self.hits,
            MIN_MATCH=MIN_MATCH,
            MIN_AGREE=MIN_AGREE,
            AGREE_MATCH=AGREE_MATCH,
            BLOCK_SIZE=self.block_size,
            CHAIN_SIZE=self.chain_size,
            PADDED_CHAIN_SIZE=triton.next_power_of_2(self.chain_size),
        )
        if self.max_blocks > 1:
            # Enqueued ahead of the step's result copy, which the scheduler waits for.
            self._steps[-1][2] = async_d2h(self.hits[:bs])
