import torch
import triton
import triton.language as tl
MATCH_SIZES = (2, 3, 4, 6, 8, 12, 16, 24, 32)
_POS_BITS = 40
LOOKUP_TREE = (3, 3)
TREE_BLOCK = 8
@triton.jit
def _suffix_match_kernel(tokens_ptr, width, slots_ptr, lens_ptr, keys_ptr, MAX_K: tl.constexpr, POS_BITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    n = tl.load(lens_ptr + row)
    start = tl.program_id(1) * BLOCK
    if start < n - 1:
        ctx = tokens_ptr + tl.load(slots_ptr + row).to(tl.int64) * width
        end = start + tl.arange(0, BLOCK)
        alive = end < n - 1
        m = tl.zeros([BLOCK], dtype=tl.int32)
        for j in tl.static_range(MAX_K):
            ok = alive & (end >= j)
            q = tl.load(ctx + tl.maximum(n - 1 - j, 0))
            t = tl.load(ctx + end - j, mask=ok, other=-2)
            alive = ok & (t == q)
            m += alive.to(tl.int32)
        k = tl.where(m >= 2, 2, 0)
        k = tl.where(m >= 3, 3, k)
        k = tl.where(m >= 4, 4, k)
        k = tl.where(m >= 6, 6, k)
        k = tl.where(m >= 8, 8, k)
        k = tl.where(m >= 12, 12, k)
        k = tl.where(m >= 16, 16, k)
        k = tl.where(m >= 24, 24, k)
        k = tl.where(m >= 32, 32, k)
        key = tl.where(k > 0, (k.to(tl.int64) << POS_BITS) | end.to(tl.int64), -1)
        tl.atomic_max(keys_ptr + row, tl.max(key, axis=0))
@triton.jit
def _lookup_fork(tokens_ptr, width, slots_ptr, prefix_ptr, keys_ptr, draft, row, CHAIN: tl.constexpr,
                 MIN_MATCH: tl.constexpr, POS_BITS: tl.constexpr, B: tl.constexpr):
    key = tl.load(keys_ptr + row)
    prefix = tl.load(prefix_ptr + row).to(tl.int64)
    end = key & ((1 << POS_BITS) - 1)
    cont = tokens_ptr + tl.load(slots_ptr + row).to(tl.int64) * width + end
    cont_len = tl.where(key >= 0, tl.minimum(prefix - end, B - 1), 0)
    fork = tl.full((), 0, tl.int64)
    live = key >= 0
    for d in tl.static_range(1, CHAIN + 1):
        live = live & (tl.load(cont + d, mask=d <= cont_len, other=-1) == tl.load(draft + d))
        fork += live.to(tl.int64)
    use = ((key >> POS_BITS) >= MIN_MATCH) & (cont_len > fork)
    return prefix, cont, cont_len, fork, use
@triton.jit
def _tree_draft_kernel(tokens_ptr, width, slots_ptr, prefix_ptr, keys_ptr, draft_ptr, branch_ptr, block_ptr, fork_ptr, mask_ptr,
    pos_ptr, CHAIN: tl.constexpr, MIN_MATCH: tl.constexpr, POS_BITS: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    draft = draft_ptr + row * B
    prefix, cont, cont_len, fork, use = _lookup_fork(tokens_ptr, width, slots_ptr, prefix_ptr, keys_ptr, draft, row, CHAIN, MIN_MATCH, POS_BITS, B)
    branch = branch_ptr + row * B
    second_fork = tl.load(branch)
    second_last = tl.load(branch + 1)
    second = (second_fork < second_last) & (second_last < B - 1) & (2 * second_last > second_fork + B - 2)
    last = tl.where(use, fork + (B - 1 - CHAIN), tl.where(second, second_last, B - 1))
    fork = tl.where(use, fork, tl.where(second, second_fork, B - 1))
    i = tl.arange(0, B)
    other = i > last
    looked = (i > fork) & (i <= tl.minimum(last, tl.where(use, cont_len, 0)))
    replaced = tl.load(draft + i - (last - fork), mask=other, other=0)
    tok = tl.where(other, tl.where(use, replaced, tl.load(branch + i - last + 1, mask=other, other=0)), tl.load(draft + i))
    tl.store(block_ptr + row * B + i, tl.where(looked, tl.load(cont + i, mask=looked, other=0).to(tl.int64), tok))
    one = tl.full([B], 1, tl.int64)
    other_path = ((one << (fork + 1)) - 1) | (((one << tl.maximum(i - last, 0)) - 1) << (last + 1))
    tl.store(fork_ptr + row * 2, fork)
    tl.store(fork_ptr + row * 2 + 1, last)
    ancestors = tl.where(other, other_path, (one << (i + 1)) - 1)
    tl.store(mask_ptr + row * B + i, ancestors.to(tl.uint8))
    tl.store(pos_ptr + row * B + i, prefix + tl.where(other, i - (last - fork), i))
@triton.jit
def _tree_path_kernel(block_ptr, target_ptr, fork_ptr, loc_ptr, tokens_ptr, width, slots_ptr, prefix_ptr, rows_ptr, path_ptr,
    target_out_ptr, loc_out_ptr, B: tl.constexpr):
    row = tl.program_id(0)
    base = row * B
    fork = tl.load(fork_ptr + row * 2)
    last = tl.load(fork_ptr + row * 2 + 1)
    forked = last < B - 1
    other = forked & (tl.load(block_ptr + base + fork + 1, mask=forked, other=0) != tl.load(target_ptr + base + fork, mask=forked, other=0))
    p = tl.arange(0, B)
    last = tl.where(other, fork + (B - 1 - last), last)
    rows = tl.where(other & (p > fork) & (p <= last), p + (B - 1 - last), p).to(tl.int64)
    last_row = tl.where(other, B - 1, last)
    stop = (tl.load(target_ptr + base + last_row) == 0).to(tl.int64)
    path = tl.where(p <= last, tl.load(block_ptr + base + rows), stop)
    tl.store(rows_ptr + base + p, rows)
    tl.store(path_ptr + base + p, path)
    tl.store(target_out_ptr + base + p, tl.load(target_ptr + base + rows).to(tl.int64))
    tl.store(loc_out_ptr + base + p, tl.load(loc_ptr + base + rows))
    record = tokens_ptr + tl.load(slots_ptr + row).to(tl.int64) * width + tl.load(prefix_ptr + row).to(tl.int64)
    tl.store(record + p, path.to(tl.int32))
@triton.jit
def _parent_tree_draft_kernel(tokens_ptr, width, slots_ptr, prefix_ptr, keys_ptr, draft_ptr, tree_ptr, block_ptr, parent_ptr, mask_ptr,
    pos_ptr, CHAIN: tl.constexpr, MIN_MATCH: tl.constexpr, POS_BITS: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    draft = draft_ptr + row * B
    prefix, cont, cont_len, fork, use = _lookup_fork(
        tokens_ptr, width, slots_ptr, prefix_ptr, keys_ptr, draft, row, CHAIN, MIN_MATCH, POS_BITS, B
    )
    last = fork + (B - 1 - CHAIN)
    i = tl.arange(0, B)
    other = i > last
    looked = (i > fork) & (i <= tl.minimum(last, tl.where(use, cont_len, 0)))
    replaced = tl.load(draft + i - (last - fork), mask=other, other=0)
    tree = tree_ptr + row * 2 * B
    tok = tl.where(use, tl.where(other, replaced, tl.load(draft + i)), tl.where(i == 0, tl.load(draft), tl.load(tree + i)))
    tl.store(block_ptr + row * B + i, tl.where(looked, tl.load(cont + i, mask=looked, other=0).to(tl.int64), tok))
    drafted_parent = tl.where(i == 0, -1, tl.minimum(tl.maximum(tl.load(tree + B + i), 0), i - 1))
    parent = tl.where(use, tl.where(i == last + 1, fork, i - 1), drafted_parent)
    ancestors = tl.where(i == 0, 1, 0).to(tl.int64)
    depth = tl.zeros([B], dtype=tl.int64)
    for j in tl.static_range(1, B):
        up = tl.sum(tl.where(i == j, parent, 0), axis=0)
        ancestors = tl.where(i == j, tl.sum(tl.where(i == up, ancestors, 0), axis=0) | (1 << j), ancestors)
        depth = tl.where(i == j, tl.sum(tl.where(i == up, depth, 0), axis=0) + 1, depth)
    tl.store(parent_ptr + row * B + i, parent.to(tl.int64))
    tl.store(mask_ptr + row * B + i, ancestors.to(tl.uint8))
    tl.store(pos_ptr + row * B + i, prefix + depth)

@triton.jit
def _parent_tree_path_kernel(block_ptr, target_ptr, parent_ptr, loc_ptr, tokens_ptr, width, slots_ptr, prefix_ptr, rows_ptr, path_ptr,
    target_out_ptr, loc_out_ptr, B: tl.constexpr):
    row = tl.program_id(0)
    base = row * B
    i = tl.arange(0, B)
    parent = tl.load(parent_ptr + base + i)
    match = tl.load(block_ptr + base + i) == tl.load(target_ptr + base + tl.maximum(parent, 0))
    accepted = i == 0
    ancestors = tl.where(i == 0, 1, 0).to(tl.int64)
    for j in tl.static_range(1, B):
        up = tl.sum(tl.where(i == j, parent, 0), axis=0)
        ok = tl.sum(tl.where(i == up, accepted.to(tl.int32), 0), axis=0) > 0
        accepted = tl.where(i == j, ok & match, accepted)
        ancestors = tl.where(i == j, tl.sum(tl.where(i == up, ancestors, 0), axis=0) | (1 << j), ancestors)
    leaf = tl.max(tl.where(accepted, i, 0), axis=0)
    on = (tl.sum(tl.where(i == leaf, ancestors, 0), axis=0) >> i) & 1
    last = tl.sum(on, axis=0) - 1
    at = (on[None, :] == 1) & ((tl.cumsum(on, axis=0) - 1)[None, :] == i[:, None])
    rows = tl.where(i <= last, tl.sum(tl.where(at, i[None, :], 0), axis=1), i).to(tl.int64)
    stop = (tl.load(target_ptr + base + leaf) == 0).to(tl.int64)
    path = tl.where(i <= last, tl.load(block_ptr + base + rows), stop)
    tl.store(rows_ptr + base + i, rows)
    tl.store(path_ptr + base + i, path)
    tl.store(target_out_ptr + base + i, tl.load(target_ptr + base + rows).to(tl.int64))
    tl.store(loc_out_ptr + base + i, tl.load(loc_ptr + base + rows))
    record = tokens_ptr + tl.load(slots_ptr + row).to(tl.int64) * width + tl.load(prefix_ptr + row).to(tl.int64)
    tl.store(record + i, path.to(tl.int32))
class RequestTokenLookup:
    def __init__(self, num_slots, width, num_draft, device):
        self.tokens = torch.zeros((num_slots, width), dtype=torch.int32, device=device)
        self.num_draft = num_draft
        self._keys = torch.empty((num_slots,), dtype=torch.int64, device=device)
        self._offs = torch.arange(num_draft, device=device)
        if num_draft + 1 == TREE_BLOCK:
            row = torch.zeros((1,), dtype=torch.int64, device=device)
            block = torch.zeros((1, TREE_BLOCK), dtype=torch.int64, device=device)
            for tree in (None, torch.zeros((1, 2, TREE_BLOCK), dtype=torch.int64, device=device)):
                self.tree_path(row, row, self.draft_tree(row, row, block, tree=tree)[0], block, block, block)
    def fill(self, reqs):
        for req in reqs:
            n = req.extend_end
            src = torch.frombuffer(req.full_untruncated_fill_ids, dtype=torch.int64)[:n]
            self.tokens[req.kv.req_pool_idx, :n].copy_(src.to(torch.int32).pin_memory(), non_blocking=True)
    def _match_keys(self, slots, lens):
        bs = slots.shape[0]
        keys = self._keys[:bs].fill_(-1)
        block = 1024
        _suffix_match_kernel[(bs, triton.cdiv(self.tokens.shape[1], block))](
            self.tokens, self.tokens.shape[1], slots, lens, keys, MAX_K=MATCH_SIZES[-1], POS_BITS=_POS_BITS, BLOCK=block)
        return keys
    def propose(self, slots, lens):
        keys = self._match_keys(slots, lens)
        match = torch.where(keys >= 0, keys >> _POS_BITS, 0)
        end = keys & ((1 << _POS_BITS) - 1)
        idx = end[:, None] + 1 + self._offs
        cont_len = torch.where(keys >= 0, (lens - 1 - end).clamp(max=self.num_draft), 0)
        cont = self.tokens[slots[:, None], idx.clamp(max=self.tokens.shape[1] - 1)]
        return match, cont, cont_len
    def draft(self, slots, prefix_lens, block_tokens, min_match):
        if min_match is not None:
            self.tokens[slots, prefix_lens] = block_tokens[:, 0].to(torch.int32)
            match, cont, cont_len = self.propose(slots, prefix_lens + 1)
            use = (match >= min_match)[:, None] & (self._offs[None, :] < cont_len[:, None])
            drafts = block_tokens[:, 1:]
            drafts.copy_(torch.where(use, cont.to(drafts.dtype), drafts))
        pos = prefix_lens[:, None] + torch.arange(block_tokens.shape[1], device=slots.device)
        self.tokens[slots[:, None], pos] = block_tokens.to(torch.int32)
    def draft_tree(self, slots, prefix_lens, block_tokens, branch=None, tree=None):
        bs, block = block_tokens.shape
        self.tokens[slots, prefix_lens] = block_tokens[:, 0].to(torch.int32)
        keys = self._match_keys(slots, prefix_lens + 1)
        mask = torch.empty((bs * block,), dtype=torch.uint8, device=slots.device)
        positions = torch.empty((bs * block,), dtype=torch.int64, device=slots.device)
        drafted = block_tokens.clone()
        if tree is not None:
            kernel, fork = _parent_tree_draft_kernel, torch.empty_like(block_tokens)
        else:
            kernel, fork = _tree_draft_kernel, torch.empty((bs, 2), dtype=torch.int64, device=slots.device)
            tree = torch.full_like(block_tokens, block - 1) if branch is None else branch
        kernel[(bs,)](
            self.tokens, self.tokens.shape[1], slots, prefix_lens, keys, drafted, tree, block_tokens, fork, mask,
            positions, CHAIN=LOOKUP_TREE[0], MIN_MATCH=LOOKUP_TREE[1], POS_BITS=_POS_BITS, B=block, num_warps=1,
        )
        return fork, mask, positions

    def tree_path(self, slots, prefix_lens, fork, block_tokens, target, loc):
        bs, block = block_tokens.shape
        rows = torch.empty((bs, block), dtype=torch.int64, device=slots.device)
        tokens, target_path = torch.empty_like(rows), torch.empty_like(rows)
        path_loc = torch.empty((bs * block,), dtype=torch.int64, device=slots.device)
        kernel = _parent_tree_path_kernel if fork.shape[1] == block else _tree_path_kernel
        kernel[(bs,)](
            block_tokens, target, fork, loc, self.tokens, self.tokens.shape[1], slots, prefix_lens,
            rows, tokens, target_path, path_loc, B=block, num_warps=1,
        )
        return rows, tokens, target_path, path_loc
