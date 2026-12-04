from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

DEFAULT_MIN_NGRAM_LEN = 3
DEFAULT_MAX_NGRAM_LEN = 32
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

SOURCE_PRIORITY: Dict[str, int] = {
    "agreement": 4,
    "context_4gram": 3,
    "context_3gram": 2,
    "dflash_subseq": 1,
}


class TokenTrieNode:
    """Node in an in-memory token prefix trie."""

    __slots__ = ("children", "positions", "is_leaf")

    def __init__(self) -> None:
        self.children: Dict[int, TokenTrieNode] = {}
        self.positions: List[int] = []
        self.is_leaf: bool = False


class TokenTrie:
    """High-speed in-memory token prefix trie for conversation context."""

    def __init__(self, max_depth: int = 16) -> None:
        self.root = TokenTrieNode()
        self.max_depth = max_depth

    def insert(self, token_seq: Sequence[int], end_pos: int) -> None:
        """Insert a token sequence ending at end_pos into the trie."""
        node = self.root
        depth = 0
        for tok in token_seq:
            if depth >= self.max_depth:
                break
            tok_int = int(tok)
            if tok_int not in node.children:
                node.children[tok_int] = TokenTrieNode()
            node = node.children[tok_int]
            depth += 1
        node.positions.append(end_pos)
        node.is_leaf = True

    def find_node(self, prefix: Sequence[int]) -> Optional[TokenTrieNode]:
        """Find the trie node corresponding to a prefix sequence."""
        node = self.root
        for tok in prefix:
            tok_int = int(tok)
            if tok_int not in node.children:
                return None
            node = node.children[tok_int]
        return node


@dataclass(slots=True)
class MatchCandidate:
    """Represents a candidate n-gram match found in conversation history."""

    position: int
    match_len: int
    continuation: List[int]
    confidence: float
    agreement_tokens: int
    source: str


@dataclass(slots=True)
class RefinementResult:
    """Result of n-gram refinement for candidate draft tokens."""

    replacement_tokens: List[int]
    start_index: int
    match_len: int
    confidence: float
    source: str


class RequestNgramIndex:
    """Maintains token history and n-gram indices for a single active request."""

    def __init__(
        self,
        rid: str,
        min_ngram_len: int = DEFAULT_MIN_NGRAM_LEN,
        max_ngram_len: int = DEFAULT_MAX_NGRAM_LEN,
    ) -> None:
        self.rid = rid
        self.min_ngram_len = min_ngram_len
        self.max_ngram_len = max_ngram_len
        self.tokens: List[int] = []
        self.ngram_3: Dict[Tuple[int, int, int], List[int]] = {}
        self.ngram_4: Dict[Tuple[int, int, int, int], List[int]] = {}
        self.last_indexed_pos: int = 0

    def build_from_prompt(self, prompt_tokens: Sequence[int]) -> None:
        """Bulk-index the prompt tokens."""
        self.tokens = [int(t) for t in prompt_tokens]
        toks = self.tokens
        n = len(toks)
        ngram_3 = self.ngram_3
        ngram_4 = self.ngram_4
        for i in range(2, n):
            k3 = (toks[i - 2], toks[i - 1], toks[i])
            lst3 = ngram_3.get(k3)
            if lst3 is None:
                ngram_3[k3] = [i]
            else:
                lst3.append(i)
        for i in range(3, n):
            k4 = (toks[i - 3], toks[i - 2], toks[i - 1], toks[i])
            lst4 = ngram_4.get(k4)
            if lst4 is None:
                ngram_4[k4] = [i]
            else:
                lst4.append(i)
        self.last_indexed_pos = n

    def append_tokens(self, new_tokens: Sequence[int]) -> None:
        """Incrementally index newly accepted generation tokens."""
        if not new_tokens:
            return
        start = max(0, len(self.tokens) - 3)
        self.tokens.extend(int(t) for t in new_tokens)
        toks = self.tokens
        n = len(toks)
        ngram_3 = self.ngram_3
        ngram_4 = self.ngram_4
        for i in range(max(2, start + 2), n):
            k3 = (toks[i - 2], toks[i - 1], toks[i])
            lst3 = ngram_3.get(k3)
            if lst3 is None:
                ngram_3[k3] = [i]
            else:
                lst3.append(i)
        for i in range(max(3, start + 3), n):
            k4 = (toks[i - 3], toks[i - 2], toks[i - 1], toks[i])
            lst4 = ngram_4.get(k4)
            if lst4 is None:
                ngram_4[k4] = [i]
            else:
                lst4.append(i)
        self.last_indexed_pos = n

    def _compute_match_confidence(
        self,
        match_len: int,
        agree_count: int,
        occurrences: int,
        pos: int,
        total_tokens: int,
    ) -> float:
        """Compute normalized confidence score [0.0, 1.0] for a match candidate."""
        # Base confidence scales with n-gram length (3 -> 0.65, 4 -> 0.80, 5+ -> 0.92+)
        if match_len == 3:
            base = 0.65
        elif match_len == 4:
            base = 0.80
        elif match_len == 5:
            base = 0.90
        else:
            base = 0.96

        # Agreement with DFlash drafter adds substantial confidence
        agreement_boost = min(0.20, agree_count * 0.08)

        # Uniqueness in prompt/history is strongly predictive in code
        uniqueness_boost = 0.10 if occurrences == 1 else (0.04 if occurrences <= 3 else 0.0)

        # Recency bonus for local variable / function definitions
        recency_boost = 0.04 * (pos / max(1, total_tokens))

        return min(1.0, base + agreement_boost + uniqueness_boost + recency_boost)

    def query_refinement(
        self,
        context: Sequence[int],
        dflash_candidates: Sequence[int],
        draft_len: int = 7,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> Optional[RefinementResult]:
        """Find matching conversation n-grams and refine or propose continuation tokens."""
        if len(self.tokens) < self.min_ngram_len or not dflash_candidates:
            return None

        candidates: List[MatchCandidate] = []
        total_toks = len(self.tokens)
        ctx = [int(t) for t in context]
        df = [int(t) for t in dflash_candidates]
        anchor = ctx[-1] if ctx else None

        # Strategy 1: Agreement Match (Context + Anchor + DFlash Candidate 0)
        if len(ctx) >= 2 and anchor is not None and len(df) >= 1:
            q_aggr = (ctx[-2], anchor, df[0])
            if q_aggr in self.ngram_3:
                occ_list = self.ngram_3[q_aggr]
                for p in reversed(occ_list[-4:]):  # Prioritize recent occurrences
                    # Extend backward to verify true match length
                    ext_back = 0
                    while (
                        ext_back + 3 < len(ctx)
                        and p - 2 - ext_back > 0
                        and self.tokens[p - 2 - ext_back] == ctx[-3 - ext_back]
                    ):
                        ext_back += 1
                    match_len = 3 + ext_back

                    # Extract conversation continuation
                    rem = draft_len - 1
                    cont = self.tokens[p + 1 : p + 1 + rem]
                    if not cont:
                        continue

                    # Count how many subsequent DFlash tokens agree
                    agree = 0
                    for k in range(min(len(cont), len(df) - 1)):
                        if df[1 + k] == cont[k]:
                            agree += 1
                        else:
                            break

                    total_match_len = match_len + agree
                    conf = self._compute_match_confidence(
                        match_len=total_match_len,
                        agree_count=agree + 1,  # +1 for df[0]
                        occurrences=len(occ_list),
                        pos=p,
                        total_tokens=total_toks,
                    )

                    candidates.append(
                        MatchCandidate(
                            position=p,
                            match_len=total_match_len,
                            continuation=cont,
                            confidence=conf,
                            agreement_tokens=agree + 1,
                            source="agreement",
                        )
                    )

        # Strategy 2: Context Extension Match (Context ending at anchor)
        if len(ctx) >= 4 and anchor is not None:
            q4 = (ctx[-4], ctx[-3], ctx[-2], anchor)
            if q4 in self.ngram_4:
                occ_list = self.ngram_4[q4]
                for p in reversed(occ_list[-3:]):
                    rem = draft_len
                    cont = self.tokens[p + 1 : p + 1 + rem]
                    if not cont:
                        continue
                    agree = 0
                    for k in range(min(len(cont), len(df))):
                        if df[k] == cont[k]:
                            agree += 1
                        else:
                            break
                    conf = self._compute_match_confidence(
                        match_len=4,
                        agree_count=agree,
                        occurrences=len(occ_list),
                        pos=p,
                        total_tokens=total_toks,
                    )
                    candidates.append(
                        MatchCandidate(
                            position=p,
                            match_len=4,
                            continuation=cont,
                            confidence=conf,
                            agreement_tokens=agree,
                            source="context_4gram",
                        )
                    )
        elif len(ctx) >= 3 and anchor is not None:
            q3 = (ctx[-3], ctx[-2], anchor)
            if q3 in self.ngram_3:
                occ_list = self.ngram_3[q3]
                for p in reversed(occ_list[-3:]):
                    rem = draft_len
                    cont = self.tokens[p + 1 : p + 1 + rem]
                    if not cont:
                        continue
                    agree = 0
                    for k in range(min(len(cont), len(df))):
                        if df[k] == cont[k]:
                            agree += 1
                        else:
                            break
                    conf = self._compute_match_confidence(
                        match_len=3,
                        agree_count=agree,
                        occurrences=len(occ_list),
                        pos=p,
                        total_tokens=total_toks,
                    )
                    candidates.append(
                        MatchCandidate(
                            position=p,
                            match_len=3,
                            continuation=cont,
                            confidence=conf,
                            agreement_tokens=agree,
                            source="context_3gram",
                        )
                    )

        # Strategy 3: DFlash Subsequence Match (Anchor + DFlash 0 + DFlash 1)
        if anchor is not None and len(df) >= 2:
            q_df = (anchor, df[0], df[1])
            if q_df in self.ngram_3:
                occ_list = self.ngram_3[q_df]
                for p in reversed(occ_list[-3:]):
                    rem = draft_len - 2
                    cont = self.tokens[p + 1 : p + 1 + rem]
                    if not cont:
                        continue
                    agree = 0
                    for k in range(min(len(cont), len(df) - 2)):
                        if df[2 + k] == cont[k]:
                            agree += 1
                        else:
                            break
                    conf = self._compute_match_confidence(
                        match_len=3,
                        agree_count=agree + 2,  # +2 for df[0] and df[1]
                        occurrences=len(occ_list),
                        pos=p,
                        total_tokens=total_toks,
                    )
                    candidates.append(
                        MatchCandidate(
                            position=p,
                            match_len=3,
                            continuation=cont,
                            confidence=conf,
                            agreement_tokens=agree + 2,
                            source="dflash_subseq",
                        )
                    )

        if not candidates:
            return None

        # Select best candidate by confidence, grounded source priority, match length, and recency
        best = max(
            candidates,
            key=lambda c: (
                c.confidence,
                SOURCE_PRIORITY.get(c.source, 0),
                c.match_len,
                c.agreement_tokens,
                c.position,
            ),
        )
        if best.confidence < confidence_threshold:
            return None

        # Determine start index in draft_tokens (1-based, index 0 is anchor)
        if best.source == "agreement":
            # df[0] matched, agree tokens matched, refine starting after agreement
            diverge_idx = best.agreement_tokens  # 1 + agree
            start_idx = 1 + diverge_idx
            replacement = best.continuation[diverge_idx - 1 :]
            if not replacement:
                return None
            return RefinementResult(
                replacement_tokens=replacement,
                start_index=start_idx,
                match_len=best.match_len,
                confidence=best.confidence,
                source=best.source,
            )
        elif best.source in ("context_4gram", "context_3gram"):
            # Context ending at anchor matched
            diverge_idx = best.agreement_tokens
            if diverge_idx > 0:
                start_idx = 1 + diverge_idx
                replacement = best.continuation[diverge_idx:]
            else:
                # Propose full block continuation if confidence is strong
                if best.confidence < 0.75:
                    return None
                start_idx = 1
                replacement = best.continuation
            if not replacement:
                return None
            return RefinementResult(
                replacement_tokens=replacement,
                start_index=start_idx,
                match_len=best.match_len,
                confidence=best.confidence,
                source=best.source,
            )
        elif best.source == "dflash_subseq":
            # df[0] and df[1] matched
            diverge_idx = best.agreement_tokens - 2
            start_idx = 3 + diverge_idx
            replacement = best.continuation[diverge_idx:]
            if not replacement:
                return None
            return RefinementResult(
                replacement_tokens=replacement,
                start_index=start_idx,
                match_len=best.match_len,
                confidence=best.confidence,
                source=best.source,
            )

        return None


class ConversationNgramManager:
    """Worker-level manager for conversation n-gram refinement during speculative decoding.

    Maintains in-memory token indices per request, intercepts DFlash draft tokens,
    refines candidates via high-confidence n-gram continuations, and tracks acceptance metrics.
    """

    def __init__(
        self,
        enabled: bool = True,
        min_ngram_len: int = DEFAULT_MIN_NGRAM_LEN,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_cache_size: int = 1024,
    ) -> None:
        self.enabled = enabled
        self.min_ngram_len = min_ngram_len
        self.confidence_threshold = confidence_threshold
        self.max_cache_size = max_cache_size
        self._indices: OrderedDict[str, RequestNgramIndex] = OrderedDict()

        # Telemetry & Performance Counters
        self.total_queries: int = 0
        self.total_refinements: int = 0
        self.total_refined_tokens: int = 0
        self.match_len_sum: int = 0

    def get_or_create_index(self, req: Any) -> RequestNgramIndex:
        """Get or initialize the n-gram index for a request."""
        rid = getattr(req, "rid", str(id(req)))
        if rid in self._indices:
            self._indices.move_to_end(rid)
            idx = self._indices[rid]
        else:
            if len(self._indices) >= self.max_cache_size:
                self._indices.popitem(last=False)
            idx = RequestNgramIndex(
                rid=rid,
                min_ngram_len=self.min_ngram_len,
            )
            # Initialize with prompt tokens
            prompt_ids = getattr(req, "origin_input_ids_unpadded", None)
            if prompt_ids is None:
                prompt_ids = getattr(req, "origin_input_ids", None)
            if prompt_ids:
                idx.build_from_prompt(list(prompt_ids))
            # Also append existing output tokens if any
            output_ids = getattr(req, "output_ids", None)
            if output_ids:
                idx.append_tokens(list(output_ids))
            self._indices[rid] = idx
        return idx

    def register_prefill(self, batch: Any) -> None:
        """Register prompt tokens during prefill / extend phase."""
        if not self.enabled or not hasattr(batch, "reqs"):
            return
        for req in batch.reqs:
            self.get_or_create_index(req)

    def record_accepted_tokens(
        self,
        batch: Any,
        out_tokens: Any,
        commit_lens: Any,
        bs: int,
    ) -> None:
        """Update active request indices with newly accepted tokens after verification."""
        if not self.enabled or not hasattr(batch, "reqs") or bs <= 0:
            return
        n_reqs = min(bs, len(batch.reqs))
        if n_reqs <= 0:
            return

        # Batch D2H transfer once per step instead of per-request syncs.
        commit_lens_host = (
            commit_lens[:n_reqs].cpu().tolist()
            if hasattr(commit_lens, "cpu")
            else [int(commit_lens[i]) for i in range(n_reqs)]
        )
        out_tokens_host = (
            out_tokens[:n_reqs].cpu().tolist()
            if hasattr(out_tokens, "cpu")
            else (
                out_tokens[:n_reqs].tolist()
                if hasattr(out_tokens, "tolist")
                else out_tokens
            )
        )

        for i in range(n_reqs):
            commit_len = int(commit_lens_host[i])
            if commit_len <= 0:
                continue
            req = batch.reqs[i]
            idx = self.get_or_create_index(req)
            row = [int(t) for t in out_tokens_host[i][:commit_len]]
            idx.append_tokens(row)

    def refine_draft_tokens(
        self,
        draft_tokens: Any,
        batch: Any,
        bs: int,
    ) -> int:
        """Inspect and refine DFlash candidate tokens in-place using conversation n-grams.

        Returns the number of sequences refined in this step.
        """
        if not self.enabled or not hasattr(batch, "reqs") or bs <= 0:
            return 0
        n_reqs = min(bs, len(batch.reqs))
        if n_reqs <= 0:
            return 0

        self.total_queries += n_reqs
        refinements_applied = 0
        block_size = draft_tokens.shape[1] if hasattr(draft_tokens, "shape") else len(draft_tokens[0])

        # Batch D2H transfer once per step instead of per-token int() syncs.
        draft_host = (
            draft_tokens[:n_reqs].cpu().tolist()
            if hasattr(draft_tokens, "cpu")
            else [list(draft_tokens[i]) for i in range(n_reqs)]
        )
        is_torch_tensor = HAS_TORCH and torch is not None and isinstance(draft_tokens, torch.Tensor)
        pending_writes: List[Tuple[int, int, int, List[int]]] = []

        for i in range(n_reqs):
            req = batch.reqs[i]
            idx = self.get_or_create_index(req)

            # Build recent context ending with anchor
            output_ids = getattr(req, "output_ids", None)
            input_ids = getattr(req, "origin_input_ids_unpadded", None)
            if input_ids is None:
                input_ids = getattr(req, "origin_input_ids", None)

            hist_tail = list(output_ids[-8:]) if output_ids else []
            if len(hist_tail) < 8 and input_ids:
                need = 8 - len(hist_tail)
                ctx = list(input_ids[-need:]) + hist_tail
            else:
                ctx = hist_tail

            row_host = draft_host[i]
            anchor = int(row_host[0])
            if not ctx or ctx[-1] != anchor:
                ctx.append(anchor)

            # Extract DFlash candidate tokens (columns 1..block_size-1)
            df_candidates = [int(t) for t in row_host[1:block_size]]

            result = idx.query_refinement(
                context=ctx,
                dflash_candidates=df_candidates,
                draft_len=len(df_candidates),
                confidence_threshold=self.confidence_threshold,
            )

            if result is not None:
                # Preserve draft_tokens[:, 0] (bonus token) unconditionally.
                start_k = max(1, result.start_index)
                rep = result.replacement_tokens
                end_k = min(block_size, start_k + len(rep))
                slice_len = end_k - start_k
                if slice_len <= 0:
                    continue

                if is_torch_tensor:
                    pending_writes.append((i, start_k, end_k, rep[:slice_len]))
                else:
                    for offset in range(slice_len):
                        draft_tokens[i, start_k + offset] = rep[offset]

                refinements_applied += 1
                self.total_refinements += 1
                self.total_refined_tokens += slice_len
                self.match_len_sum += result.match_len

        if pending_writes:
            for i, start_k, end_k, rep_slice in pending_writes:
                rep_tensor = torch.tensor(
                    rep_slice,
                    dtype=draft_tokens.dtype,
                    device=draft_tokens.device,
                )
                draft_tokens[i, start_k:end_k].copy_(rep_tensor, non_blocking=True)

        return refinements_applied

    def get_metrics(self) -> Dict[str, Any]:
        """Return diagnostic metrics and estimated throughput gain."""
        ref_rate = self.total_refinements / max(1, self.total_queries)
        avg_match = self.match_len_sum / max(1, self.total_refinements)
        avg_refined_per_hit = self.total_refined_tokens / max(1, self.total_refinements)
        # Empirical boost model: each refined token in a hit adds ~0.7 to final acceptance
        est_boost_tokens = ref_rate * avg_refined_per_hit * 0.70
        return {
            "total_queries": self.total_queries,
            "total_refinements": self.total_refinements,
            "total_refined_tokens": self.total_refined_tokens,
            "refinement_rate": ref_rate,
            "avg_match_len": avg_match,
            "avg_refined_per_hit": avg_refined_per_hit,
            "estimated_acceptance_boost": est_boost_tokens,
        }
