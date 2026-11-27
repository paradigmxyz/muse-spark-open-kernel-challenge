"""Request-local exact suffix proposals for the linear DFlash verifier."""

import weakref

import torch
import triton
import triton.language as tl


@triton.jit
def _seed(
    History,
    Lengths,
    Slots,
    Prefix,
    Tokens,
    Query,
    Capacity: tl.constexpr,
    Width: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    prefix = tl.load(Prefix + row)
    length = tl.load(Lengths + slot)
    valid = ((length == prefix) | (length == prefix + 1)) & (prefix < Capacity)
    seed = tl.load(Tokens + row * Width)
    tl.store(History + slot * Capacity + prefix, seed, mask=valid)
    tl.store(Query + row, tl.where(valid, prefix + 1, 0))


@triton.jit(do_not_specialize=["Workers"])
def _match(
    History,
    Slots,
    Query,
    Greedy,
    Scores,
    Capacity: tl.constexpr,
    Tiles: tl.constexpr,
    Workers,
    Block: tl.constexpr,
    Minimum: tl.constexpr,
    Maximum: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    n = tl.load(Query + row)
    greedy = tl.load(Greedy + row)
    best = tl.full((), 0, tl.int32)
    slot = tl.load(Slots + row)
    while greedy & (n > Minimum) & (tile * Block < n):
        end = tile * Block + tl.arange(0, Block)
        live = (end >= Minimum) & (end < n)
        matched = tl.full((Block,), 0, tl.int32)
        depth = 1
        while (depth <= Maximum) & (tl.sum(live.to(tl.int32), 0) > 0):
            tail = tl.load(History + slot * Capacity + n - depth)
            earlier = tl.load(
                History + slot * Capacity + end - depth, mask=live, other=-1
            )
            live = live & (earlier == tail)
            matched += live.to(tl.int32)
            depth += 1
            live = live & (end >= depth) & (n >= depth)
        # For equal lengths, the earliest end is also the earliest start.
        score = matched * (Capacity + 1) + Capacity - end
        best = tl.maximum(best, tl.max(tl.where(matched >= Minimum, score, 0), 0))
        tile += Workers
    tl.store(Scores + row * Tiles + tl.program_id(1), best)


@triton.jit(do_not_specialize=["Workers"])
def _select(
    History,
    Slots,
    Query,
    Scores,
    Tokens,
    Selected,
    Capacity: tl.constexpr,
    Tiles: tl.constexpr,
    Workers,
    Reduce: tl.constexpr,
    Vocab: tl.constexpr,
    Width: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.arange(0, Reduce)
    score = tl.max(tl.load(Scores + row * Tiles + tile, tile < Workers, 0), 0)
    selected = score > 0
    end = Capacity - score % (Capacity + 1)
    n = tl.load(Query + row)
    slot = tl.load(Slots + row)
    col = tl.arange(0, Block)
    valid = selected & (col < Width - 1) & (end + col < n)
    token = tl.load(History + slot * Capacity + end + col, valid, 0)
    valid = valid & (token >= 0) & (token < Vocab)
    tl.store(Tokens + row * Width + col + 1, token, valid)
    tl.store(Selected + row, selected)


@triton.jit
def _commit(
    History,
    Lengths,
    Slots,
    Prefix,
    Tokens,
    Counts,
    Capacity: tl.constexpr,
    Width: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    start = tl.load(Prefix + row) + 1
    old = tl.load(Lengths + slot)
    count = tl.load(Counts + row)
    valid = ((old == start - 1) | (old == start)) & (start + count <= Capacity)
    col = tl.arange(0, Block)
    token = tl.load(Tokens + row * Width + col, col < count, 0)
    tl.store(
        History + slot * Capacity + start + col,
        token,
        valid & (col < count),
    )
    tl.store(Lengths + slot, tl.where(valid, start + count, 0))


@triton.jit
def _point_mass(
    Tokens,
    Selected,
    Ids,
    Probs,
    Width: tl.constexpr,
    Candidates: tl.constexpr,
    Block: tl.constexpr,
):
    row, step = tl.program_id(0), tl.program_id(1)
    if tl.load(Selected + row):
        token = tl.load(Tokens + row * Width + step + 1)
        k = tl.arange(0, Block)
        # Distinct zero-mass entries prevent duplicate scatter destinations.
        other = tl.where(k - 1 < token, k - 1, k)
        ids = tl.where(k == 0, token, other)
        offset = (row * (Width - 1) + step) * Candidates + k
        tl.store(Ids + offset, ids, k < Candidates)
        tl.store(Probs + offset, (k == 0).to(tl.float32), k < Candidates)


class DFlashLookup:
    def __init__(self, slots, capacity, max_batch, device, vocab_size):
        self.vocab_size = vocab_size
        self.capacity = capacity
        self.tiles = min(256, triton.cdiv(capacity, 256))
        self.owners = {}
        self.history = torch.zeros((slots, capacity), dtype=torch.int32, device=device)
        self.lengths = torch.zeros(slots, dtype=torch.int32, device=device)
        self.query = torch.empty(max_batch, dtype=torch.int32, device=device)
        self.scores = torch.empty(
            (max_batch, self.tiles), dtype=torch.int32, device=device
        )
        self.selected = torch.empty(max_batch, dtype=torch.bool, device=device)

    def reset(self, reqs, input_ids, prefix_lens, extend_lens):
        offset = 0
        for req, prefix, count in zip(reqs, prefix_lens, extend_lens, strict=True):
            slot = req.kv.req_pool_idx
            end = prefix + count
            owner = self.owners.get(slot)
            if owner is None or owner[0]() is not req or prefix != owner[1]:
                if end:
                    tokens = torch.frombuffer(
                        req.full_untruncated_fill_ids, dtype=torch.int64, count=end
                    ).to(dtype=torch.int32)
                    if self.history.is_cuda:
                        tokens = tokens.pin_memory()
                    self.history[slot, :end].copy_(tokens, non_blocking=True)
            else:
                self.history[slot, prefix:end].copy_(input_ids[offset : offset + count])
            self.owners[slot] = (weakref.ref(req), end)
            self.lengths[slot] = end
            offset += count

    def select(self, slots, prefix, tokens, greedy, selector_sample=None):
        bs, width = tokens.shape
        _seed[(bs,)](
            self.history,
            self.lengths,
            slots,
            prefix,
            tokens,
            self.query,
            self.capacity,
            width,
        )
        workers = min(self.tiles, max(8, triton.cdiv(256, bs)))
        _match[(bs, workers)](
            self.history,
            slots,
            self.query,
            greedy,
            self.scores,
            self.capacity,
            self.tiles,
            workers,
            256,
            12,
            64,
        )
        _select[(bs,)](
            self.history,
            slots,
            self.query,
            self.scores,
            tokens,
            self.selected,
            self.capacity,
            self.tiles,
            workers,
            256,
            self.vocab_size,
            width,
            triton.next_power_of_2(width - 1),
        )
        if selector_sample is not None:
            ids, probs = selector_sample
            _point_mass[(bs, width - 1)](
                tokens,
                self.selected,
                ids,
                probs,
                width,
                ids.shape[-1],
                triton.next_power_of_2(ids.shape[-1]),
            )

    def commit(self, slots, prefix, tokens, counts):
        _commit[(tokens.shape[0],)](
            self.history,
            self.lengths,
            slots,
            prefix,
            tokens,
            counts,
            self.capacity,
            tokens.shape[1],
            triton.next_power_of_2(tokens.shape[1]),
        )

    def warmup(self, width, candidates=None):
        device = self.history.device
        slots = torch.zeros(1, dtype=torch.int64, device=device)
        prefix = torch.zeros(1, dtype=torch.int64, device=device)
        tokens = torch.zeros((1, width), dtype=torch.int64, device=device)
        greedy = torch.ones(1, dtype=torch.bool, device=device)
        counts = torch.zeros(1, dtype=torch.int32, device=device)
        sample = None
        if candidates is not None:
            ids = torch.zeros(
                (1, width - 1, candidates), dtype=torch.int64, device=device
            )
            sample = (ids, torch.zeros_like(ids, dtype=torch.float32))
        self.select(slots, prefix, tokens, greedy, sample)
        self.commit(slots, prefix, tokens, counts)
        self.clear()

    def clear(self):
        self.owners.clear()
        self.lengths.zero_()
