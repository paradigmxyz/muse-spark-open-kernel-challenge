import json
import re
import sys
from array import array
from collections import OrderedDict
from contextlib import nullcontext
class SpecialBoundaryTokenCache:
 def __init__(self, tokenizer, max_bytes=64 * 1024 * 1024, fallback=None, lock=None):
  self.tokenizer = tokenizer
  self.fallback = fallback or tokenizer.encode
  self.backend = getattr(tokenizer, "backend_tokenizer", None)
  self.max_bytes = max_bytes
  self.size = 0
  self.cache = OrderedDict()
  self.lock = lock if lock is not None else nullcontext()
  self.enabled = False
  self.hits = self.misses = 0
  if (
   not getattr(tokenizer, "is_fast", False)
   or self.backend is None
   or type(tokenizer).__name__
   not in ("PreTrainedTokenizerFast", "TokenizersBackend")
   ):
   return
  b = self.backend
  if b.normalizer is not None or type(b.model).__name__ != "BPE":
   return
  if (
   b.model.dropout not in (None, 0)
   or b.post_processor is None
   or b.pre_tokenizer is None
   ):
   return
  self.pre_state = b.pre_tokenizer.__getstate__()
  self.post_state = b.post_processor.__getstate__()
  pre = json.loads(self.pre_state)
  post = json.loads(self.post_state)
  if (
   pre.get("type") != "Sequence"
   or post.get("type") != "ByteLevel"
   or not pre.get("pretokenizers")
   or any(
   x.get("type") not in ("Split", "ByteLevel")
   for x in pre["pretokenizers"]
   )
   or any(
   x.get("type") == "ByteLevel" and x.get("add_prefix_space")
   for x in pre.get("pretokenizers", ())
   )
   ):
   return
  markers = ("<|eot|>", "<|eom|>")
  added = b.get_added_tokens_decoder()
  by_text = {v.content: v for v in added.values()}
  for marker in markers:
   token = by_text.get(marker)
   if (
    token is None
    or not token.special
    or any(
    (token.single_word, token.lstrip, token.rstrip, token.normalized)
    )
    ):
    return
   for other in by_text:
    if other != marker and (
     marker in other
     or any(other.endswith(marker[:n]) for n in range(1, len(marker)))
     ):
     return
  self.vocab_size = b.get_vocab_size(with_added_tokens=False)
  self.added_tokens = added
  self.pattern = re.compile("|".join(map(re.escape, markers)))
  self.enabled = True
 def encode(self, text, **kwargs):
  t, b = self.tokenizer, self.backend
  if (
   not self.enabled
   or not isinstance(text, str)
   or len(text) < 4096
   or kwargs.keys() - {"add_special_tokens"}
   or type(kwargs.get("add_special_tokens", True)) is not bool
   or t.backend_tokenizer is not b
   or b.get_vocab_size(with_added_tokens=False) != self.vocab_size
   or b.get_added_tokens_decoder() != self.added_tokens
   or b.normalizer is not None
   or b.model.dropout not in (None, 0)
   or b.truncation is not None
   or b.padding is not None
   or b.encode_special_tokens
   or b.pre_tokenizer.__getstate__() != self.pre_state
   or b.post_processor.__getstate__() != self.post_state
   ):
   return self.fallback(text, **kwargs)
  ends = [m.end() for m in self.pattern.finditer(text)]
  if not ends or len(ends) > 256:
   return self.fallback(text, **kwargs)
  if ends[-1] != len(text):
   ends.append(len(text))
  result = []
  begin = 0
  for end in ends:
   piece = text[begin:end]
   with self.lock:
    cached = self.cache.get(piece)
    if cached is None:
     self.misses += 1
    else:
     self.hits += 1
     self.cache.move_to_end(piece)
   if cached is None:
    ids = b.encode(piece, add_special_tokens=False).ids
    cost = sys.getsizeof(piece) + len(ids) * 4 + 256
    if cost <= self.max_bytes:
     packed = array("I", ids)
     with self.lock:
      old = self.cache.pop(piece, None)
      if old is not None:
       self.size -= old[1]
      while self.cache and (
       self.size + cost > self.max_bytes or len(self.cache) >= 4096
       ):
       _, (_, old_cost) = self.cache.popitem(last=False)
       self.size -= old_cost
      self.cache[piece] = (packed, cost)
      self.size += cost
    result.extend(ids)
   else:
    result.extend(cached[0])
   begin = end
  return result
