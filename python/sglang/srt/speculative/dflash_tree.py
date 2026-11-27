import torch

from sglang.kernels.ops.speculative.dflash import (
 _tree_commit_kernel,
 _tree_fork_kernel,
 _tree_positions_kernel,
)

CHAIN = 56
# Fork by value: a branch's first row counts 4x the selector's p and each next row 0.75 of the one before. The p is
# overconfident: in per-draft counts that a test build of this server logged at start-up, on greedy requests over
# this package's Python sources, Python's pydoc topics and a code-review chat, drafts at p 0.5-0.9 were right 40-60%
# of the time and drafts at p >= 0.9 wrong about twice as often as 1 - p. 4 and 0.75 were chosen offline on a replay
# model of those counts (weighted 0.4 code / 0.6 prose and chat), fitted on one random half of the counts and scored
# on the other. They only change which drafts are proposed; a draft is accepted only where it is the target's argmax.
_BY_VALUE_WEIGHT = 4.0
_BY_VALUE_NEXT_ROW = 0.75


def fork(*, scores, candidate_ids, tokens, ok, code, rows: int, by_value: bool) -> None:
 bs, gamma, k = candidate_ids.shape
 _tree_fork_kernel[(bs,)](
  scores.contiguous(), candidate_ids, tokens, ok, code, G=gamma, K=k, ROWS=rows,
  LAM=_BY_VALUE_WEIGHT if by_value else 0.0, A=_BY_VALUE_NEXT_ROW,
 )


def verify_positions(*, code, use_suffix, positions_2d) -> torch.Tensor:
 out = torch.empty_like(positions_2d)
 _tree_positions_kernel[(code.shape[0],)](
  code, code if use_suffix is None else use_suffix, positions_2d, out, HAS_SUFFIX=use_suffix is not None
 )
 return out.view(-1)


def commit(*, perm, req_to_token, req_pool_indices, prefix_lens, cache_loc_2d, draft_cache_loc, hidden) -> None:
 rows = hidden.view(-1, hidden.shape[-1])
 _tree_commit_kernel[(perm.shape[0],)](
  perm, req_to_token, req_to_token.stride(0), req_pool_indices, prefix_lens, cache_loc_2d, draft_cache_loc,
  rows, rows.stride(0), rows.shape[1], BH=1024,
 )
