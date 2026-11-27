"""Request-local token lookup for DFLASH speculative decoding.

The index holds only the request's own tokens (its windowed prompt tail and committed output): no server-wide or
cross-request state; states are keyed by rid and freed on ``note_request_finished``. Deterministic pure Python.
"""
from __future__ import annotations
from bisect import insort
from typing import Dict, List, Optional, Sequence, Tuple
__all__ = [
 "RequestLookupState",
 "SENTINEL",
 "WINDOW_TOKENS",
 "create_lookup_state",
 "lookup_build_chunk",
 "lookup_catch_up",
 "lookup_propose",
 "align_lookup_slots",
 "lookup_state_size",
 "LONG_MATCH_CAP",
 "align_lookup_slots_long",
 "choose_verify_width",
 "dflash_decode_reserve",
 "long_verify_width",
 "long_window_tokens",
 "lookup_propose_long",
 "ragged_fit_widths",
 "ragged_row_width",
]
SENTINEL = -1
WINDOW_TOKENS = 16
NUM_SLOTS = 7
MAX_POSITIONS_PER_KEY = 8
class RequestLookupState:
 __slots__ = ("rid", "m", "window", "chunk", "tokens", "prompt_len", "positions", "out_done", "built")
 def __init__(self, rid: str, m: int, window: int, chunk: int) -> None:
  if not 1 <= m <= 64:
   raise ValueError("lookup n-gram length m must be in 1..64")
  if window < 1:
   raise ValueError("lookup window must be >= 1")
  if chunk < 1:
   raise ValueError("lookup build chunk must be >= 1")
  self.rid = rid
  self.m = m
  self.window = window
  self.chunk = chunk
  self.tokens: List[int] = []
  self.prompt_len = 0
  self.positions: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
  self.out_done = 0
  self.built = 0
 def _insert_range(self, start: int, end: int) -> None:
  t = self.tokens
  m = self.m
  positions = self.positions
  lo = max(start, m - 1)
  for pos in range(lo, end):
   key = tuple(t[pos - m + 1 : pos + 1])
   lst = positions.get(key)
   if lst is None:
    positions[key] = (pos,)
   elif (len(lst) < MAX_POSITIONS_PER_KEY or pos > lst[0]) and pos not in lst:
    lst = list(lst)
    insort(lst, pos)
    positions[key] = tuple(lst[-MAX_POSITIONS_PER_KEY:])
 def _rebuild_from_stream(self) -> None:
  t = self.tokens
  self.positions = {}
  self._insert_range(self.prompt_len, len(t))
  lo = self.prompt_len
  while lo > 0:
   hi = lo
   lo = max(0, hi - self.chunk)
   self._insert_range(lo, hi)
  self.built = 0
def create_lookup_state(
 rid: str,
 prompt_tokens: Sequence[int],
 *,
 m: int = 4,
 window: int = 16384,
 chunk: int = 4096,
 output_tokens: Optional[Sequence[int]] = None,
) -> RequestLookupState:
 state = RequestLookupState(rid, m=m, window=window, chunk=chunk)
 tail = list(prompt_tokens[-window:])
 state.tokens = tail
 state.prompt_len = len(tail)
 state.built = max(0, state.prompt_len - chunk)
 state._insert_range(state.built, state.prompt_len)
 if output_tokens:
  lookup_catch_up(state, output_tokens)
 return state
def lookup_build_chunk(state: RequestLookupState) -> bool:
 if state.built <= 0:
  return True
 lo = max(0, state.built - state.chunk)
 hi = state.built
 state._insert_range(lo, hi)
 state.built = lo
 return state.built <= 0
def lookup_catch_up(state: RequestLookupState, output_tokens: Sequence[int]) -> None:
 n = len(output_tokens)
 if n < state.out_done:
  state.tokens = state.tokens[: state.prompt_len]
  state.tokens.extend(int(x) for x in output_tokens)
  state.out_done = n
  state._rebuild_from_stream()
  return
 if n == state.out_done:
  return
 t = state.tokens
 positions = state.positions
 m = state.m
 cap = MAX_POSITIONS_PER_KEY
 for x in output_tokens[state.out_done:n]:
  t.append(int(x))
  pos = len(t) - 1
  key = tuple(t[pos - m + 1 : pos + 1])
  lst = positions.get(key)
  positions[key] = (pos,) if lst is None else (lst[1:] if len(lst) >= cap else lst) + (pos,)
 state.out_done = n
def lookup_propose(state: RequestLookupState) -> Optional[Tuple[List[int], int, int]]:
 t = state.tokens
 L = len(t)
 m = state.m
 if L < m + 1:
  return None
 plist = state.positions.get(tuple(t[L - m : L]))
 if not plist:
  return None
 p = -1
 for cand in reversed(plist):
  if cand <= L - 2:
   p = cand
   break
 if p < 0:
  return None
 a = L - 1 - p
 n = min(WINDOW_TOKENS, a + 1)
 b = t[p : p + n]
 if len(b) < WINDOW_TOKENS:
  b = b + [SENTINEL] * (WINDOW_TOKENS - len(b))
 return b, L, a
def align_lookup_slots(b: Sequence[int], L_host: int, a: int, anchor: int, c_raw: int) -> Optional[List[Optional[int]]]:
 a = min(a, 15)
 if L_host <= 0 or a <= 0:
  return None
 if len(b) < WINDOW_TOKENS:
  return None
 anchor_idx = min(max(c_raw, 0), 15)
 if b[anchor_idx] != anchor:
  return None
 out: List[Optional[int]] = []
 for j in range(1, NUM_SLOTS + 1):
  if c_raw + j <= a:
   out.append(b[min(max(c_raw + j, 0), 15)])
  else:
   out.append(None)
 if all(x is None for x in out):
  return None
 return out
def lookup_state_size(state: RequestLookupState) -> int:
 t = state.tokens
 size = len(t) * 8
 for lst in state.positions.values():
  size += 120 + len(lst) * 8
 return size
LONG_MATCH_CAP = 64
def long_verify_width(block_size: int, max_width: int = 0) -> int:
 if block_size < 2:
  raise ValueError(f"DFLASH long verify needs block_size >= 2, got {block_size}")
 if not max_width:
  return 2 * block_size
 if max_width % block_size or not 2 * block_size <= max_width <= LONG_MATCH_CAP:
  raise ValueError(
   f"DFLASH long verify max width {max_width}: need a multiple of the block "
   f"{block_size} in [{2 * block_size}, {LONG_MATCH_CAP}]"
  )
 return max_width
def long_window_tokens(width: int) -> int:
 return 2 * width
def dflash_decode_reserve(block_size: int, long_verify: bool, max_width: int = 0) -> int:
 if block_size <= 0:
  raise ValueError(f"DFLASH invalid speculative_num_draft_tokens={block_size}.")
 return 2 * (long_verify_width(block_size, max_width) if long_verify else block_size)
def _long_match(state: RequestLookupState) -> Optional[Tuple[int, int]]:
 t = state.tokens
 L = len(t)
 m = state.m
 if L < m + 1:
  return None
 plist = state.positions.get(tuple(t[L - m : L]))
 if not plist:
  return None
 p = -1
 for cand in reversed(plist):
  if cand <= L - 2:
   p = cand
   break
 if p < 0:
  return None
 n = 0
 while n < LONG_MATCH_CAP and p - n >= 0 and t[p - n] == t[L - 1 - n]:
  n += 1
 return p, n
def lookup_propose_long(state: RequestLookupState, window: int) -> Optional[Tuple[List[int], int, int, int]]:
 if window < WINDOW_TOKENS:
  raise ValueError(f"long lookup window must be >= {WINDOW_TOKENS}, got {window}")
 got = _long_match(state)
 if got is None:
  return None
 p, match_len = got
 t = state.tokens
 L = len(t)
 a = L - 1 - p
 n = min(window, a + 1)
 b = t[p : p + n]
 if len(b) < window:
  b = b + [SENTINEL] * (window - len(b))
 return b, L, a, match_len
def ragged_row_width(a: int, match_len: int, *, block: int, max_width: int, alpha: float, min_match: int) -> int:
 """A row's own verify width, keyed to the row's own match only (never to load)."""
 if match_len < min_match:
  return block
 w = -(-max(2 * block, int(alpha * match_len)) // block) * block
 w = min(w, max_width, a // block * block)
 return w if w >= 2 * block else block
def ragged_fit_widths(widths: Sequence[int], *, block: int, max_tokens: int) -> Optional[List[int]]:
 left = max_tokens - block * len(widths)
 if left < 0:
  return None
 out = []
 for w in widths:
  extra = min(w - block, left // block * block)
  out.append(block + extra)
  left -= extra
 return out
def choose_verify_width(qualifies: Sequence[bool], *, allowed: bool, narrow: int, wide: int) -> int:
 return wide if allowed and any(qualifies) else narrow
def align_lookup_slots_long(
 b: Sequence[int],
 L_host: int,
 a: int,
 anchor: int,
 c_raw: int,
 num_slots: int,
 window: int,
) -> Optional[List[Optional[int]]]:
 a = min(a, window - 1)
 if L_host <= 0 or a <= 0:
  return None
 if len(b) < window:
  return None
 anchor_idx = min(max(c_raw, 0), window - 1)
 if b[anchor_idx] != anchor:
  return None
 out: List[Optional[int]] = []
 for j in range(1, num_slots + 1):
  if c_raw + j <= a:
   out.append(b[min(max(c_raw + j, 0), window - 1)])
  else:
   out.append(None)
 if all(x is None for x in out):
  return None
 return out
