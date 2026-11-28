"""DFlash's fixed 8-row verify tree: selector-ranked siblings replace at most two chain-tail rows.
At most one leaf is accepted; stock tree links/accept/KV commit preserve greedy output."""
import logging
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.reconstruct_tree import reconstruct_indices_from_tree_mask_func
from sglang.kernels.ops.speculative.spec_tree import verify_tree_greedy_func
from sglang.srt.layers.muse_sm90 import verify_hook

logger = logging.getLogger(__name__)


def warm(pool, device, max_batch):
    """Warm stock tree links, accept and KV move for every verify bucket; slot 0 moves onto itself."""
    tree = DFlashTree(max_batch, 8, device, verify_hook.tree_table(device))
    for bs in range(1, max_batch + 1):
        seq = torch.zeros((bs,), dtype=torch.int64, device=device)
        block = torch.zeros((bs, 8), dtype=torch.int64, device=device)
        tree.positions(seq)
        tree.accept(block, block)
        tree.commit(SimpleNamespace(seq_lens=seq, out_cache_loc=block.view(-1), return_logprob=False),
                    SimpleNamespace(hidden_states=None), SimpleNamespace(get_kvcache=lambda: pool))


@triton.jit
def _pick_kernel(scores_ptr, cand_ptr, on_ptr, tokens_ptr, table_ptr, mask_ptr, SLOTS: tl.constexpr, K: tl.constexpr):
    """One program per request: walks the greedy chain, keeps the two best alternatives of slots 0..SLOTS-2 by reach *
    softmax probability, writes leaf tokens over the chain's tail, the kernels' table and the tree mask. A request
    that is off, or has a NaN score, keeps the chain."""
    row = tl.program_id(0)
    L: tl.constexpr = SLOTS + 1
    k = tl.arange(0, K)
    prev, reach, tail = 0, 1.0, 1.0
    v1, e1, t1, v2, e2, t2 = 0.0, 0, 0, 0.0, 0, 0
    for e in tl.static_range(SLOTS):
        base = (row * SLOTS + e) * K
        s = tl.load(scores_ptr + (base + prev) * K + k).to(tl.float32)
        best = tl.max(s, axis=0)
        prev = tl.min(tl.where(s == best, k, K - 1), axis=0)  # the first maximum, as the selector's walk
        p = tl.exp(s - best)
        z = tl.sum(p, axis=0)
        if e < SLOTS - 1:
            alt = tl.where(k == prev, -1.0, p / z * reach)
            for _ in tl.static_range(2):
                va = tl.max(alt, axis=0)
                ia = tl.min(tl.where(alt == va, k, K - 1), axis=0)
                ta = tl.load(cand_ptr + base + ia)
                alt = tl.where(k == ia, -1.0, alt)
                top, sec = va > v1, va > v2
                v2 = tl.where(top, v1, tl.where(sec, va, v2))
                e2 = tl.where(top, e1, tl.where(sec, e, e2))
                t2 = tl.where(top, t1, tl.where(sec, ta, t2))
                v1, e1, t1 = tl.where(top, va, v1), tl.where(top, e, e1), tl.where(top, ta, t1)
        else:
            tail = reach
        reach = reach / z
    # One leaf when the best alternative beats the last chain row, two when the second also beats the row before.
    m1 = (tl.load(on_ptr + row) != 0) & (v1 > reach)
    m2 = m1 & (v2 > tail)
    j = tl.arange(0, L)
    leaf = (m1 & (j == SLOTS)) | (m2 & (j == SLOTS - 1))
    two = m2 & (j == SLOTS)
    pe = tl.where(two, e2, e1)  # a leaf's parent: the chain row its slot continues
    tl.store(tokens_ptr + row * SLOTS + j - 1, tl.where(two, t2, t1), mask=leaf)
    amask = tl.where(leaf, (2 << pe) - 1 + (1 << j), (2 << j) - 1)
    t = table_ptr + (row * L + j) * 2
    tl.store(t, tl.where(leaf, pe + 1, j).to(tl.uint8))
    tl.store(t + 1, amask.to(tl.uint8))
    tl.store(mask_ptr + (row * L + j[:, None]) * L + j[None, :], ((amask[:, None] >> j[None, :]) & 1).to(tl.uint8))


class DFlashTree:
    """The pick's buffers (their addresses are baked into the draft graph) and the host steps of a tree verify."""

    @classmethod
    def build(cls, target_model, max_bs, block, device):
        """Build only for Muse SM90, supported TP heads, 8-row blocks and tree8 off; otherwise log and decline."""
        from sglang.srt.models.muse_spark import MuseSparkTextForCausalLM

        table = None
        if not isinstance(target_model, MuseSparkTextForCausalLM):
            why = f"{type(target_model).__name__} is not a Muse Spark model"
        elif {(a.tp_q_head_num, a.tp_k_head_num, a.head_dim) for a in target_model.modules()
              if hasattr(a, "tp_k_head_num")} != {(16, 2, 64)}:
            why = "per-rank heads are not the verify kernels' 16 q, 2 kv of 64"
        elif block != 8 or max_bs > verify_hook.TREE_ROWS - 2:
            why = f"block {block}, max batch {max_bs}"
        elif not verify_hook.is_sm90():
            why = "not SM90"
        elif (table := verify_hook.tree_table(device)) is None:
            why = "`tree8` stock path"
        if table is None:
            logger.info("DFlash tree off (%s): verify blocks stay chains", why)
            return None
        return cls(max_bs, block, table.device, table)  # the table's device: the key the verify kernels use

    def __init__(self, n, block, device, table):
        self.block, self.table, self.state, self.steps, self.requests = block, table, False, 0, 0
        self.on = torch.zeros((n,), dtype=torch.bool, device=device)  # set by the host before the draft replay
        self.mask = torch.zeros((n * block * block,), dtype=torch.uint8, device=device)
        self.pos = torch.zeros((n * block,), dtype=torch.int64, device=device)
        self.links = torch.zeros((3, n, block), dtype=torch.int64, device=device)
        self.predict = torch.zeros((n * block,), dtype=torch.int32, device=device)
        self.accept_index = torch.zeros((n, block), dtype=torch.int32, device=device)
        self.accept_num = torch.zeros((n,), dtype=torch.int32, device=device)
        self.base = torch.arange(n, device=device) * block
        self.bits, self.seen = ((2 << torch.arange(block, device=device)) - 1).to(torch.uint8), set()
        self.stats = torch.zeros((2,), dtype=torch.int64, device=device)

    def set(self, bs: int, on: bool) -> bool:
        """Host switch the pick reads; a tree also needs verify_hook.tree_ok. Each new state is logged once."""
        why = (on, verify_hook._WARM[0], verify_hook._TREE_OFF[0])
        on = on and verify_hook.tree_ok(bs)
        if why not in self.seen:
            self.seen.add(why)
            logger.info("DFlash tree on=%s: plain greedy step %s, verify kernels built %s, stock attention seen %s", on, *why)
        if on != self.state:
            self.state = on
            self.on.fill_(on)
        return on

    def pick(self, scores, candidate_ids, tokens):
        """In the draft graph, after the chain walk wrote `tokens`."""
        bs, slots, k = candidate_ids.shape
        _pick_kernel[(bs,)](scores.contiguous(), candidate_ids.contiguous(), self.on, tokens, self.table, self.mask,
                            SLOTS=slots, K=k, num_warps=1)

    def chain(self):
        """An eager draft step runs no pick: the kernels' table goes back to the chain."""
        verify_hook.tree_table(self.table.device, reset=True)

    def positions(self, seq_lens):
        """After the draft: the verify positions (seq + depth) and the retrieve links, from the tree mask."""
        bs, b = seq_lens.numel(), self.block
        ri, nt, ns = self.links[:, :bs].unbind(0)
        reconstruct_indices_from_tree_mask_func(self.mask[: bs * b * b], seq_lens, self.pos[: bs * b], ri, nt, ns, bs, b)
        return self.pos[: bs * b]

    def accept(self, candidates, target_predict):
        """Return (accepted drafts, commit lengths, bonus, tokens, None); retain accepted rows for commit."""
        bs, b = candidates.shape
        if verify_hook._TREE_OFF[0]:
            # A layer of this very verify ran the stock attention, which reads the block as a chain: chain rows are
            # still exact, so only the leaves are dropped (tree_ok keeps every later step a chain).
            candidates = candidates.masked_fill(self.table[:bs, :, 1] != self.bits, -1)
        path, n = self.accept_index[:bs].fill_(-1), self.accept_num[:bs]
        ri, nt, ns = self.links[:, :bs].unbind(0)
        verify_tree_greedy_func(predicts=self.predict[: bs * b], accept_index=path, accept_token_num=n,
                                candidates=candidates, retrieve_index=ri, retrieve_next_token=nt,
                                retrieve_next_sibling=ns, target_predict=target_predict)
        rows = path.long().clamp_(min=0)
        last = n.long()[:, None]
        out_tokens = self.predict[: bs * b].long()[rows]
        self.src, self.tgt = rows.gather(1, last)[:, 0], self.base[:bs] + n
        # Blocks with a leaf and accepted leaves, sampled every 64th step (x 64, on the device: no sync): an estimate.
        if self.steps % 64 == 0:
            self.stats += 64 * torch.stack(((self.table[:bs, -1, 1] != 255).sum(), (self.src != self.tgt).sum()))
        self.steps += 1
        self.requests += bs
        if self.steps % 512 == 0:
            logger.info("DFlash tree: %d request steps; tree blocks, accepted leaves = %s", self.requests, self.stats.tolist())
        return n, n + 1, out_tokens.gather(1, last)[:, 0], out_tokens, None

    def commit(self, batch, logits_output, allocator):
        """Only the final accepted row can be a leaf: move its KV, hidden state and optional logits into the prefix."""
        loc = batch.out_cache_loc
        allocator.get_kvcache().move_kv_cache(loc[self.tgt], loc[self.src])
        with torch.inference_mode():
            for t in (logits_output.hidden_states, logits_output.next_token_logits if batch.return_logprob else None):
                if t is not None:
                    t[self.tgt] = t[self.src]
