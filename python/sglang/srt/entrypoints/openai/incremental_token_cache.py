import json
import sys
import threading
from array import array
from collections import OrderedDict
class IncrementalTokenCache:
 def __init__(self, tokenizer, fallback=None, max_entries=64, max_bytes=64 << 20):
  self.tokenizer = tokenizer
  self.fallback = fallback or tokenizer.encode
  self.max_entries = max_entries
  self.max_bytes = max_bytes
  self.cache = OrderedDict()
  self.size = self.hits = self.misses = 0
  self.lock = threading.Lock()
  self.backend = getattr(tokenizer, "backend_tokenizer", None)
  self.enabled = False
  if (
   not getattr(tokenizer, "is_fast", False)
   or type(tokenizer).__name__
   not in ("PreTrainedTokenizerFast", "TokenizersBackend")
   or self.backend is None
   ):
   return
  b = self.backend
  if (
   b.normalizer is not None
   or type(b.model).__name__ != "BPE"
   or b.model.dropout not in (None, 0)
   or b.pre_tokenizer is None
   or b.post_processor is None
   ):
   return
  self.pre_state = b.pre_tokenizer.__getstate__()
  self.post_state = b.post_processor.__getstate__()
  pre = json.loads(self.pre_state)
  post = json.loads(self.post_state)
  parts = pre.get("pretokenizers", [])
  if (
   pre.get("type") != "Sequence"
   or [p.get("type") for p in parts] != ["Split", "ByteLevel"]
   or parts[1].get("add_prefix_space") is not False
   or post.get("type") != "ByteLevel"
   ):
   return
  self.added = b.get_added_tokens_decoder()
  if any(
   not t.special or t.normalized or t.lstrip or t.rstrip or t.single_word
   for t in self.added.values()
   ):
   return
  by_text = {t.content: tid for tid, t in self.added.items()}
  self.markers = ("<|eot|>", "<|eom|>")
  for marker in self.markers:
   if marker not in by_text:
    return
   for other in by_text:
    if other != marker and (
     marker in other
     or any(
     other.endswith(marker[:n]) or other.startswith(marker[-n:])
     for n in range(1, len(marker))
     )
     ):
     return
  self.marker_ids = {by_text[m] for m in self.markers}
  self.vocab_size = b.get_vocab_size()
  self.enabled = True
 def _compatible(self, kwargs):
  b, t = self.backend, self.tokenizer
  return (
   self.enabled
   and not kwargs.keys() - {"add_special_tokens"}
   and type(kwargs.get("add_special_tokens", True)) is bool
   and t.backend_tokenizer is b
   and not getattr(t, "split_special_tokens", False)
   and not b.encode_special_tokens
   and b.normalizer is None
   and type(b.model).__name__ == "BPE"
   and b.model.dropout in (None, 0)
   and b.truncation is None
   and b.padding is None
   and b.pre_tokenizer is not None
   and b.post_processor is not None
   and b.pre_tokenizer.__getstate__() == self.pre_state
   and b.post_processor.__getstate__() == self.post_state
   and b.get_vocab_size() == self.vocab_size
   and b.get_added_tokens_decoder() == self.added
   )
 def encode(self, text, **kwargs):
  if not isinstance(text, str) or not self._compatible(kwargs):
   return self.fallback(text, **kwargs)
  with self.lock:
   prefix = max(
    (p for p in self.cache if text.startswith(p)), key=len, default=None
    )
   cached = self.cache.get(prefix)
   if cached is not None:
    self.cache.move_to_end(prefix)
    self.hits += 1
   else:
    self.misses += 1
  if cached is None:
   ids = self.fallback(text, **kwargs)
  else:
   tail_ids = self.backend.encode(
    text[len(prefix) :], add_special_tokens=False
    ).ids
   ids = list(cached[0])
   ids.extend(tail_ids)
  end = 0
  for marker in self.markers:
   start = text.rfind(marker)
   if start >= 0:
    end = max(end, start + len(marker))
  if not end:
   return ids
  count = len(ids)
  while count and ids[count - 1] not in self.marker_ids:
   count -= 1
  if not count:
   return ids
  new_prefix = text[:end]
  packed = (
   array("I", ids[:count])
   if cached is None
   else cached[0] + array("I", tail_ids[: count - len(cached[0])])
   )
  cost = sys.getsizeof(new_prefix) + sys.getsizeof(packed) + 256
  if cost > self.max_bytes or self.max_entries <= 0:
   return ids
  with self.lock:
   for key in {prefix, new_prefix}:
    old = self.cache.pop(key, None)
    if old is not None:
     self.size -= old[1]
   while self.cache and (
    len(self.cache) >= self.max_entries or self.size + cost > self.max_bytes
    ):
    _, (_, old_cost) = self.cache.popitem(last=False)
    self.size -= old_cost
   self.cache[new_prefix] = (packed, cost)
   self.size += cost
  return ids
