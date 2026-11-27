from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.srt.utils import async_h2d_stack

MAX_MATCH = 16
_MIN_MATCH = 8
# Arbitrary: the shortest match whose continuation is grafted into the tree verify's branch rows (replay of 120
# public SWE-bench agent trajectories: 4 kept most of the gain of 3 on fewer steps).
_GRAFT_MATCH = 4
_SCAN_BLOCK = 1024
_SCAN_SPLIT = 64
# Picked on a replay of 120 public SWE-bench agent trajectories (held-out halves by trajectory): the weight of the
# past in the moving average, and a starting edge under 1, so a new request tries the suffix only where it agrees
# with DFLASH's first token. Any values are exact: the target verifies every draft.
_EDGE_DECAY = 0.6
_EDGE_PRIOR = 0.5
_MAX_HISTORY_BYTES = 1 << 30


@triton.jit
def _record_commit_kernel(
 HISTORY,
 REQ_POOL_INDICES,
 PREFIX_LENS,
 OUT_TOKENS,
 COMMIT_LENS,
 EDGES,
 HAS_SUFFIX,
 USE_SUFFIX,
 PROPOSALS,
 history_stride,
 out_stride,
 max_len,
 num_drafts,
 decay,
 BLOCK: tl.constexpr,
 SCORE: tl.constexpr,
):
 i = tl.program_id(0)
 slot = tl.load(REQ_POOL_INDICES + i).to(tl.int64)
 start = tl.load(PREFIX_LENS + i).to(tl.int64) + 1
 n = tl.load(COMMIT_LENS + i)
 j = tl.arange(0, BLOCK)
 pos = start + j
 tokens = tl.load(OUT_TOKENS + i * out_stride + j, mask=j < n, other=0)
 tl.store(
  HISTORY + slot * history_stride + pos,
  tokens.to(tl.int32),
  mask=(j < n) & (pos < max_len),
 )
 if SCORE:
  if tl.load(HAS_SUFFIX + i):
   lim = tl.minimum(n, num_drafts)
   ok = j < lim
   suffix = tl.load(PROPOSALS + i * 2 * BLOCK + j, mask=ok, other=-1)
   dflash = tl.load(PROPOSALS + i * 2 * BLOCK + BLOCK + j, mask=ok, other=-1)
   lead_suffix = tl.min(tl.where(ok & (suffix != tokens), j, lim), axis=0)
   lead_dflash = tl.min(tl.where(ok & (dflash != tokens), j, lim), axis=0)
   used = tl.load(USE_SUFFIX + i)
   a = tl.where(used, n - 1, lead_suffix).to(tl.float32)
   d = tl.where(used, lead_dflash, n - 1).to(tl.float32)
   e = tl.load(EDGES + slot)
   tl.store(EDGES + slot, decay * e + (1.0 - decay) * (a - d))


@triton.jit
def _suffix_match_kernel(
 HISTORY,
 REQ_POOL_INDICES,
 PREFIX_LENS,
 SCORES,
 history_stride,
 min_match,
 num_drafts,
 MAX_MATCH: tl.constexpr,
 BLOCK: tl.constexpr,
 SPLIT: tl.constexpr,
):
 i = tl.program_id(0)
 part = tl.program_id(1)
 slot = tl.load(REQ_POOL_INDICES + i).to(tl.int64)
 last = tl.load(PREFIX_LENS + i).to(tl.int64)
 row = HISTORY + slot * history_stride
 num_candidates = last - num_drafts + 1
 per_part = (num_candidates + SPLIT - 1) // SPLIT
 lo = part * per_part
 hi = tl.minimum(lo + per_part, num_candidates)
 best = tl.zeros((), dtype=tl.int64)
 for base in range(0, per_part, BLOCK):
  p = lo + base + tl.arange(0, BLOCK)
  valid = p < hi
  match = tl.zeros((BLOCK,), dtype=tl.int64)
  alive = valid
  for j in tl.static_range(MAX_MATCH):
   ok = alive & (p - j >= 0)
   cand = tl.load(row + p - j, mask=ok, other=-1)
   ref = tl.load(row + last - j, mask=last - j >= 0, other=-2)
   alive = ok & (cand == ref)
   match += alive.to(tl.int64)
  score = tl.where(match >= min_match, (match << 32) | p, 0)
  best = tl.maximum(best, tl.max(score, axis=0))
 tl.atomic_max(SCORES + i, best)


@triton.jit
def _choose_proposal_kernel(
 HISTORY,
 REQ_POOL_INDICES,
 SCORES,
 DRAFT_TOKENS,
 USE_SUFFIX,
 EDGES,
 HAS_SUFFIX,
 PROPOSALS,
 CODE,
 history_stride,
 draft_stride,
 num_drafts,
 vocab_size,
 min_match,
 BLOCK: tl.constexpr,
 GRAFT: tl.constexpr,
):
 i = tl.program_id(0)
 score = tl.load(SCORES + i)
 tl.store(SCORES + i, tl.zeros((), dtype=tl.int64))
 slot = tl.load(REQ_POOL_INDICES + i).to(tl.int64)
 p = score & 0xFFFFFFFF
 j = tl.arange(0, BLOCK)
 suffix = tl.load(
  HISTORY + slot * history_stride + p + 1 + j,
  mask=(j < num_drafts) & (score > 0),
  other=0,
 )
 known = tl.max(suffix, axis=0) < vocab_size
 has_suffix = (score >> 32 >= min_match) & known
 dflash = tl.load(
  DRAFT_TOKENS + i * draft_stride + 1 + j, mask=j < num_drafts, other=-1
 )
 tl.store(PROPOSALS + i * 2 * BLOCK + j, suffix, mask=j < num_drafts)
 tl.store(PROPOSALS + i * 2 * BLOCK + BLOCK + j, dflash, mask=j < num_drafts)
 tl.store(HAS_SUFFIX + i, has_suffix)
 e = tl.load(EDGES + slot)
 first_suffix = tl.sum(tl.where(j == 0, suffix, 0), axis=0)
 first_dflash = tl.sum(tl.where(j == 0, dflash, 0), axis=0)
 use = has_suffix & (e > 0) & ((e >= 1.0) | (first_suffix == first_dflash))
 tl.store(
  DRAFT_TOKENS + i * draft_stride + 1 + j,
  suffix.to(tl.int64),
  mask=(j < num_drafts) & use,
 )
 tl.store(USE_SUFFIX + i, use)
 if GRAFT:
  # A shorter match, or one the edge declined, on a request the DFLASH fork forked: its continuation takes the
  # branch rows (dflash_tree.py) from the first row where it leaves the DFLASH chain (a confident chain keeps
  # its rows: corpus replay, grafting only forked requests gained more than grafting every one).
  # At most 5 chain rows, so a graft has at least 2 of the 7 draft rows; code < 56 (dflash_tree.CHAIN =
  # 7 * 8 + 0, a plain chain): only requests the fork forked.
  code = tl.load(CODE + i)
  chain = tl.minimum(code // 8, 5)
  k = tl.min(tl.where((j < chain) & (suffix != dflash), j, chain), axis=0)
  graft = (score > 0) & known & ~use & (k < chain) & (code < 56)
  on = graft & (j >= chain) & (j < num_drafts)
  tail = tl.load(HISTORY + slot * history_stride + p + 1 + k - chain + j, mask=on, other=0)
  tl.store(DRAFT_TOKENS + i * draft_stride + 1 + j, tail.to(tl.int64), mask=on)
  tl.store(CODE + i, chain * 8 + k, mask=graft)


class DFlashSuffixDrafter:
 def __init__(
  self,
  *,
  num_slots: int,
  max_len: int,
  block_size: int,
  vocab_size: int,
  device: torch.device,
 ) -> None:
  self.max_len = max_len
  self.num_drafts = block_size - 1
  self.block = triton.next_power_of_2(block_size)
  self.vocab_size = vocab_size
  self.history = torch.zeros(
   (num_slots, max_len), dtype=torch.int32, device=device
  )
  self.scores = torch.zeros((num_slots,), dtype=torch.int64, device=device)
  self.edges = torch.full(
   (num_slots,), _EDGE_PRIOR, dtype=torch.float32, device=device
  )
  self.has_suffix = torch.zeros((num_slots,), dtype=torch.bool, device=device)
  self.use_suffix = torch.zeros((num_slots,), dtype=torch.bool, device=device)
  self.proposals = torch.zeros(
   (num_slots, 2 * self.block), dtype=torch.int64, device=device
  )
  self._proposed = False

 @classmethod
 def create(
  cls, *, req_to_token: torch.Tensor, block_size: int, vocab_size: int
 ) -> Optional[DFlashSuffixDrafter]:
  num_slots, max_context_len = req_to_token.shape
  max_len = max_context_len + block_size + 1
  if num_slots * max_len * 4 > _MAX_HISTORY_BYTES:
   return None
  return cls(
   num_slots=num_slots,
   max_len=max_len,
   block_size=block_size,
   vocab_size=vocab_size,
   device=req_to_token.device,
  )

 def record_prompts(
  self,
  *,
  reqs,
  req_pool_indices: torch.Tensor,
  seq_lens: torch.Tensor,
  bonus_tokens: torch.Tensor,
 ) -> None:
  if not reqs:
   return
  fills = [
   np.frombuffer(req.get_fill_ids(), dtype=np.int64)[: self.max_len - 1]
   for req in reqs
  ]
  ids = np.minimum(np.concatenate(fills), self.vocab_size).astype(np.int32)
  tokens = async_h2d_stack([torch.from_numpy(ids)], device=self.history.device)[0]
  offset = 0
  for req, fill in zip(reqs, fills):
   end = offset + len(fill)
   self.history[req.kv.req_pool_idx, : len(fill)] = tokens[offset:end]
   offset = end
  slots = req_pool_indices.to(torch.int64)
  self.edges.index_fill_(0, slots, _EDGE_PRIOR)
  pos = seq_lens.to(torch.int64).clamp(max=self.max_len - 1)
  self.history[slots, pos] = bonus_tokens.to(torch.int32)

 def propose(
  self,
  *,
  draft_tokens: torch.Tensor,
  req_pool_indices: torch.Tensor,
  prefix_lens: torch.Tensor,
  tree_code: Optional[torch.Tensor] = None,
 ) -> None:
  bs = draft_tokens.shape[0]
  if bs == 0:
   return
  _suffix_match_kernel[(bs, _SCAN_SPLIT)](
   self.history,
   req_pool_indices,
   prefix_lens,
   self.scores,
   self.history.stride(0),
   _MIN_MATCH if tree_code is None else _GRAFT_MATCH,
   self.num_drafts,
   MAX_MATCH=MAX_MATCH,
   BLOCK=_SCAN_BLOCK,
   SPLIT=_SCAN_SPLIT,
  )
  _choose_proposal_kernel[(bs,)](
   self.history,
   req_pool_indices,
   self.scores,
   draft_tokens,
   self.use_suffix,
   self.edges,
   self.has_suffix,
   self.proposals,
   self.scores if tree_code is None else tree_code,
   self.history.stride(0),
   draft_tokens.stride(0),
   self.num_drafts,
   self.vocab_size,
   _MIN_MATCH,
   BLOCK=self.block,
   GRAFT=tree_code is not None,
  )
  self._proposed = True

 def record_commit(
  self,
  *,
  req_pool_indices: torch.Tensor,
  prefix_lens: torch.Tensor,
  out_tokens: torch.Tensor,
  commit_lens: torch.Tensor,
 ) -> None:
  score, self._proposed = self._proposed, False
  bs = out_tokens.shape[0]
  if bs == 0:
   return
  _record_commit_kernel[(bs,)](
   self.history,
   req_pool_indices,
   prefix_lens,
   out_tokens,
   commit_lens,
   self.edges,
   self.has_suffix,
   self.use_suffix,
   self.proposals,
   self.history.stride(0),
   out_tokens.stride(0),
   self.max_len,
   self.num_drafts,
   _EDGE_DECAY,
   BLOCK=self.block,
   SCORE=score,
  )
