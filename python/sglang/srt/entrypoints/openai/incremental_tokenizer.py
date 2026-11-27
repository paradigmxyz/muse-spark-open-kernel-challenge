"""Incremental chat-prompt tokenization for multi-turn conversations.

Later turns of an agentic conversation re-send the whole history, so stock re-encodes the full rendered prompt
(~110 ms per 70K-token turn). The rendered text of the previous turn, cut after its last ``<|start|>`` header, is a
prefix of the new render, and HF fast tokenizers split unconditionally at added (special) tokens, so
``ids(prefix) + encode(suffix) == encode(full)`` exactly. An LRU of (prefix text, prefix ids) per recent prompt makes
a later turn cost one prefix compare plus the encode of the new text.

The split argument holds only when the boundary token is a plain special token, so the cache is used only if the
tokenizer is fast, has no normalizer and its ``<|start|>`` token has no lstrip / rstrip / normalized flags.
SGLANG_INCREMENTAL_CHAT_TOKENIZE=0 disables it.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

from sglang.srt.entrypoints.openai.parallel_prompt_encode import parallel_prompt_encode
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
_MAX_ENTRIES = 256
_BOUNDARY = "<|start|>"


def _boundary_id(tokenizer):
    """The boundary's token id when the exact-split argument holds for this tokenizer, else None."""
    if not envs.SGLANG_INCREMENTAL_CHAT_TOKENIZE.get() or not getattr(tokenizer, "is_fast", False):
        return None
    try:
        bid = tokenizer.convert_tokens_to_ids(_BOUNDARY)
        if not isinstance(bid, int) or bid < 0 or bid == getattr(tokenizer, "unk_token_id", -1):
            return None
        tok = tokenizer.added_tokens_decoder.get(bid)
        if tok is None or tok.lstrip or tok.rstrip or tok.normalized:
            return None
        if tokenizer.backend_tokenizer.normalizer is not None:
            return None
    except Exception:  # noqa: BLE001
        return None
    return bid


class PrefixTokenizer:
    _logged = False

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.bid = _boundary_id(tokenizer)
        self.enabled = self.bid is not None
        self.cache: OrderedDict[str, list] = OrderedDict()  # prefix text -> prefix ids (lists are never mutated)
        self._lock = threading.Lock()  # chat conversion runs on executor threads
        if not PrefixTokenizer._logged:  # one line per process, not one per serving handler
            logger.info("Incremental chat tokenization %s", "on" if self.enabled else "off")
            PrefixTokenizer._logged = True

    def encode(self, text: str, **kw) -> list:
        # Whatever is not served from a cached prefix goes through the stock (parallel) prompt encode.
        if not self.enabled or kw.get("add_special_tokens", False):
            return parallel_prompt_encode(self.tok, text, kw)
        pre_ids, n = None, 0
        with self._lock:
            for pre in reversed(self.cache):  # most recent first
                if text.startswith(pre):
                    self.cache.move_to_end(pre)
                    pre_ids, n = self.cache[pre], len(pre)
                    break
        # the encode runs outside the lock: it is the long part and releases the GIL
        if pre_ids is None:
            ids = parallel_prompt_encode(self.tok, text, kw)
        else:
            ids = pre_ids + (parallel_prompt_encode(self.tok, text[n:], kw) if len(text) > n else [])
        self._insert(text, ids)
        return ids

    def _insert(self, text: str, ids: list) -> None:
        cut = text.rfind(_BOUNDARY)
        if cut < 0:
            return
        cut += len(_BOUNDARY)
        # the boundary is one special token, so its last index in ids locates the prefix exactly
        try:
            k = len(ids) - ids[::-1].index(self.bid)
        except ValueError:
            return
        pre = text[:cut]
        with self._lock:
            self.cache[pre] = ids[:k]
            self.cache.move_to_end(pre)
            while len(self.cache) > _MAX_ENTRIES:
                self.cache.popitem(last=False)
