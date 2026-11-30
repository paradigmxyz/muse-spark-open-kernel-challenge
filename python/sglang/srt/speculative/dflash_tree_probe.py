import heapq
import logging
import time
from typing import Dict, List, Optional, Sequence, Tuple

import msgspec
import torch

logger = logging.getLogger(__name__)

TREE_PROBE_WARMUP = "dflash_tree_probe"
SIBLING_WIDTHS = (2, 4, 8, 16)
CONTINUATION_CAPS = (0, 1, 3, 7)
_PROBE_TIME_LIMIT_S = 120.0
_LOG_EVERY_STEPS = 25
_BUDGET_TOP_SHAPES = 6
CONFIDENCE_CUTS = (0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02)
DDTREE_BUDGETS = (7, 11, 15)


def selector_path_indices(*, candidate_ids: torch.Tensor, path_tokens: torch.Tensor):
    hits = candidate_ids == path_tokens[:, None]
    return hits.int().argmax(dim=-1), bool(hits.any(dim=-1).all())


def sibling_rank(
    *,
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    path_indices: torch.Tensor,
    depth: int,
    token: int,
) -> Optional[int]:
    hits = (candidate_ids[depth] == token).nonzero()
    if hits.numel() == 0:
        return None
    row = scores[0, 0] if depth == 0 else scores[depth, int(path_indices[depth - 1])]
    return 1 + int((row > row[int(hits[0, 0])]).sum())


def best_continuation(
    *, candidate_ids: torch.Tensor, scores: torch.Tensor, depth: int, token: int
) -> List[int]:
    index = int((candidate_ids[depth] == token).nonzero()[0, 0])
    tokens = []
    for next_depth in range(depth + 1, candidate_ids.shape[0]):
        index = int(scores[next_depth, index].argmax())
        tokens.append(int(candidate_ids[next_depth, index]))
    return tokens


def drafted_confidence(*, scores: torch.Tensor, path_indices: torch.Tensor) -> torch.Tensor:
    gamma = scores.shape[0]
    rows = torch.stack(
        [scores[0, 0]] + [scores[d, int(path_indices[d - 1])] for d in range(1, gamma)]
    ).float()
    probs = torch.softmax(rows, dim=-1).gather(1, path_indices.view(-1, 1).long()).view(-1)
    return probs.cumprod(0)


def verify_cut(*, confidence: torch.Tensor, cut: float) -> int:
    below = (confidence < cut).nonzero()
    return int(below[0, 0]) if below.numel() else int(confidence.numel())


def ddtree_paths(
    *, candidate_ids: torch.Tensor, scores: torch.Tensor, budget: int
) -> List[Tuple[int, ...]]:
    gamma, width = candidate_ids.shape
    logp = torch.log_softmax(scores.float(), dim=-1)
    lp, order = logp.tolist(), logp.argsort(dim=-1, descending=True).tolist()
    ids = candidate_ids.tolist()
    heap = [(-lp[0][0][order[0][0][0]], 0, 0, 0, 0, (), 0.0)]
    paths: List[Tuple[int, ...]] = []
    pushed = 1
    while heap and len(paths) < budget:
        neg_score, _, depth, row, rank, parent, parent_score = heapq.heappop(heap)
        cand = order[depth][row][rank]
        path = parent + (ids[depth][cand],)
        paths.append(path)
        if rank + 1 < width:
            sibling = order[depth][row][rank + 1]
            entry = (-(parent_score + lp[depth][row][sibling]), pushed, depth, row, rank + 1)
            heapq.heappush(heap, entry + (parent, parent_score))
            pushed += 1
        if depth + 1 < gamma:
            child = order[depth + 1][cand][0]
            entry = (neg_score - lp[depth + 1][cand][child], pushed, depth + 1, cand, 0)
            heapq.heappush(heap, entry + (path, -neg_score))
            pushed += 1
    return paths


def tree_accept(*, paths: Sequence[Tuple[int, ...]], output: Sequence[int]) -> int:
    nodes = set(paths)
    depth = 0
    while depth < len(output) and tuple(output[: depth + 1]) in nodes:
        depth += 1
    return depth


def tree_nodes(*, gamma: int, width: int, cap: int) -> int:
    return gamma + (width - 1) * sum(1 + min(cap, gamma - 1 - d) for d in range(gamma))


class BudgetShape(msgspec.Struct, frozen=True):

    chain_len: int
    depth: int
    width: int
    cap: int


def budget_shapes(gamma: int) -> List[BudgetShape]:
    shapes = []
    for chain_len in range(1, gamma):
        spare = gamma - chain_len
        for depth in range(chain_len):
            for cap in range(0, gamma - depth):
                for width in range(2, 17):
                    if (width - 1) * (1 + cap) <= spare:
                        shapes.append(BudgetShape(chain_len=chain_len, depth=depth, width=width, cap=cap))
    return shapes


def budget_gain(
    *, shape: BudgetShape, correct_hist: Sequence[int], branches: Sequence["_Branch"]
) -> int:
    loss = sum((n - shape.chain_len) * count for n, count in enumerate(correct_hist) if n > shape.chain_len)
    gain = sum(
        1 + min(b.matched, shape.cap)
        for b in branches
        if b.depth == shape.depth and b.rank <= shape.width
    )
    return gain - loss


class _Branch(msgspec.Struct, kw_only=True):

    continuation: List[int]
    rank: int = 0
    depth: int = -1
    matched: int = 0
    open: bool = True

    def advance(self, committed: Sequence[int]) -> None:
        for token in committed:
            if not self.open:
                return
            if self.matched < len(self.continuation) and token == self.continuation[self.matched]:
                self.matched += 1
            else:
                self.open = False
        if self.matched == len(self.continuation):
            self.open = False


class _TreeEval(msgspec.Struct, kw_only=True):

    paths: List[Tuple[int, ...]]
    chain_accept: int
    output: List[int]


class _Slot(msgspec.Struct):
    last_token: int
    open_branches: List[_Branch] = []
    open_trees: List[_TreeEval] = []


class DflashTreeProbe:

    def __init__(self, *, max_rows: int):
        self._max_rows = max_rows
        self.active = True
        self._started_at: Optional[float] = None
        self._steps = 0
        self._rows = 0
        self._skipped_rows = 0
        self._committed_tokens = 0
        self._mismatch_rows = 0
        self._branches: List[_Branch] = []
        self._missing = 0
        self._slots: Dict[int, _Slot] = {}
        self._gamma = 0
        self._correct_hist: List[int] = []
        self._cut_drafts = [0] * len(CONFIDENCE_CUTS)
        self._cut_tokens = [0] * len(CONFIDENCE_CUTS)
        self._tree_rows = 0
        self._tree_dropped = 0
        self._tree_is_chain = 0
        self._tree_gain = [0] * len(DDTREE_BUDGETS)

    def observe(
        self,
        *,
        slots: torch.Tensor,
        draft_tokens: torch.Tensor,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        accept_len: torch.Tensor,
        out_tokens: torch.Tensor,
    ) -> None:
        if self._started_at is None:
            self._started_at = time.monotonic()
        slots, draft, cands, lattice, accepted, out = (
            t.cpu() for t in (slots, draft_tokens, candidate_ids, scores, accept_len, out_tokens)
        )
        self._gamma = draft.shape[1] - 1
        for row in range(draft.shape[0]):
            self._observe_row(
                slot=int(slots[row]),
                draft=draft[row],
                candidate_ids=cands[row],
                scores=lattice[row].float(),
                accept_len=int(accepted[row]),
                committed=out[row, : int(accepted[row]) + 1].tolist(),
            )
        self._steps += 1
        done = self._rows >= self._max_rows or (
            time.monotonic() - self._started_at > _PROBE_TIME_LIMIT_S
        )
        if done or self._steps % _LOG_EVERY_STEPS == 0:
            self._log(final=done)
        if done:
            self.active = False
            self._slots = {}

    def _observe_row(self, *, slot, draft, candidate_ids, scores, accept_len, committed):
        anchor = int(draft[0])
        state = self._slots.get(slot)
        continued = state is not None and state.last_token == anchor
        if continued:
            for branch in state.open_branches:
                branch.advance(committed)
        elif state is not None:
            self._tree_dropped += len(state.open_trees)
        branches = [b for b in state.open_branches if b.open] if continued else []
        trees = self._advance_trees(state.open_trees, committed) if continued else []
        self._slots[slot] = _Slot(
            last_token=committed[-1], open_branches=branches, open_trees=trees
        )

        path_indices, on_lattice = selector_path_indices(
            candidate_ids=candidate_ids, path_tokens=draft[1:]
        )
        if not on_lattice:
            self._skipped_rows += 1
            return
        self._rows += 1
        self._committed_tokens += len(committed)
        if len(self._correct_hist) <= self._gamma:
            self._correct_hist.extend([0] * (self._gamma + 1 - len(self._correct_hist)))
        self._correct_hist[min(accept_len, self._gamma)] += 1
        confidence = drafted_confidence(scores=scores, path_indices=path_indices)
        for i, cut in enumerate(CONFIDENCE_CUTS):
            kept = verify_cut(confidence=confidence, cut=cut)
            self._cut_drafts[i] += kept
            self._cut_tokens[i] += min(accept_len, kept) + 1
        paths = ddtree_paths(
            candidate_ids=candidate_ids, scores=scores, budget=max(DDTREE_BUDGETS)
        )
        chain = [tuple(draft[1 : 2 + d].tolist()) for d in range(self._gamma)]
        self._tree_is_chain += sorted(paths[: self._gamma]) == sorted(chain)
        tree = _TreeEval(paths=paths, chain_accept=accept_len, output=[])
        self._slots[slot].open_trees.extend(self._advance_trees([tree], committed))
        if accept_len >= self._gamma:
            return
        self._mismatch_rows += 1
        rank = sibling_rank(
            candidate_ids=candidate_ids,
            scores=scores,
            path_indices=path_indices,
            depth=accept_len,
            token=committed[-1],
        )
        if rank is None:
            self._missing += 1
            return
        branch = _Branch(
            rank=rank,
            depth=accept_len,
            continuation=best_continuation(
                candidate_ids=candidate_ids,
                scores=scores,
                depth=accept_len,
                token=committed[-1],
            ),
        )
        self._branches.append(branch)
        if branch.open:
            branches.append(branch)

    def _advance_trees(self, trees: List[_TreeEval], committed: Sequence[int]) -> List[_TreeEval]:
        still_open = []
        for tree in trees:
            tree.output.extend(committed)
            if len(tree.output) < self._gamma:
                still_open.append(tree)
                continue
            self._tree_rows += 1
            for i, budget in enumerate(DDTREE_BUDGETS):
                accepted = tree_accept(paths=tree.paths[:budget], output=tree.output[: self._gamma])
                self._tree_gain[i] += accepted - tree.chain_accept
        return still_open

    def _log(self, *, final: bool) -> None:
        rows = max(self._rows, 1)
        chain = self._committed_tokens / rows
        mismatches = max(self._mismatch_rows, 1)
        hit_rates = " ".join(
            f"top{w}={sum(b.rank <= w for b in self._branches) / mismatches:.3f}"
            for w in SIBLING_WIDTHS
        )
        logger.info(
            "DFLASH tree probe%s: %d steps, %d rows (%d off-lattice), chain %.3f tokens/step, "
            "first-mismatch rows %d, target token among candidates: %s, not a candidate %.3f",
            " final" if final else "",
            self._steps,
            self._rows,
            self._skipped_rows,
            chain,
            self._mismatch_rows,
            hit_rates,
            self._missing / mismatches,
        )
        for width in SIBLING_WIDTHS:
            cells = []
            for cap in CONTINUATION_CAPS:
                gain = sum(
                    1 + min(b.matched, cap) for b in self._branches if b.rank <= width
                ) / rows
                nodes = tree_nodes(gamma=self._gamma, width=width, cap=cap)
                cells.append(f"cap{cap}: +{gain:.3f} ({(chain + gain) / chain:.3f}x, {nodes} nodes)")
            logger.info("DFLASH tree probe width %d: %s", width, "; ".join(cells))
        self._log_budget(rows=rows, chain=chain)
        self._log_ddtree(rows=rows, chain=chain)
        logger.info(
            "DFLASH tree probe confidence cut (verify rows/step, tokens/step; chain %d rows, %.3f tokens): %s",
            self._gamma + 1,
            chain,
            "; ".join(
                f"<{cut}: {1 + d / rows:.2f} rows {t / rows:.3f} tok"
                for cut, d, t in zip(CONFIDENCE_CUTS, self._cut_drafts, self._cut_tokens)
            ),
        )

    def _log_budget(self, *, rows: int, chain: float) -> None:
        scored = sorted(
            (
                (budget_gain(shape=s, correct_hist=self._correct_hist, branches=self._branches), s)
                for s in budget_shapes(self._gamma)
            ),
            key=lambda gs: -gs[0],
        )[:_BUDGET_TOP_SHAPES]
        logger.info(
            "DFLASH tree probe within %d nodes: correct-draft histogram %s; best shapes %s",
            self._gamma,
            self._correct_hist,
            "; ".join(
                f"chain {s.chain_len} + {s.width - 1} sibling(s) at depth {s.depth} cap {s.cap}: "
                f"{gain / rows:+.3f} tokens/step ({(chain + gain / rows) / chain:.3f}x)"
                for gain, s in scored
            ),
        )

    def _log_ddtree(self, *, rows: int, chain: float) -> None:
        scored = max(self._tree_rows, 1)
        logger.info(
            "DFLASH tree probe ddtree (selector best-first, greedy outputs): %d rows scored, "
            "%d dropped, %d-node tree == chain on %.3f of rows; %s",
            self._tree_rows,
            self._tree_dropped,
            self._gamma,
            self._tree_is_chain / rows,
            "; ".join(
                f"{budget} nodes: {gain / scored:+.3f} tokens/step ({(chain + gain / scored) / chain:.3f}x)"
                for budget, gain in zip(DDTREE_BUDGETS, self._tree_gain)
            ),
        )
