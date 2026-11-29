# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Incremental encoding of rendered chat prompts.

In a multi-turn conversation the messages of turn n + 1 start with the messages
of turn n, and the rendered prompt usually starts with the earlier rendered
prompt. Encoding the whole conversation again on every turn costs tens of
milliseconds for long conversations. This cache keeps, for the most recent
prompts, the token ids of the rendered text up to its last added (special)
token, and encodes only the new suffix of a later prompt whose messages start
with exactly the cached prompt's messages (same tools and template arguments)
and whose rendered text starts with the cached text.

Exactness: a Hugging Face fast tokenizer splits its input at added tokens before
any other step when the added tokens are not normalized or stripped, there is no
normalizer, and the pre-tokenizer only splits (Split / ByteLevel without a prefix
space). Then, for a text cut right after a complete added-token match that no
other added-token match overlaps, encode(text) == encode(head) + encode(tail).
The cache is used only when all of that holds: the tokenizer's configuration is
checked once and a split test on some of its added tokens must pass; a cached head is
cut from the prompt's ids only after the part after the cut was encoded afresh
and found equal to those ids' tail, with the added token's id right before the
cut; a lookup is used only if no added-token match in the new text overlaps the
cut. Any failed check means a full encode. A prompt without a matching entry is
encoded in full, so every cached head descends from a full encoding by checked
extensions. The cache holds request inputs (the rendered prompt text, a key of
its messages and its token ids) only, never any model output; at most ``size``
prompts are kept, least recently used out first.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from sglang.srt.entrypoints.openai.parallel_prompt_encode import parallel_prompt_encode

logger = logging.getLogger(__name__)

# Rendered prompts remembered (a few per concurrent conversation is enough: a
# conversation's next turn extends its latest prompt).
DEFAULT_SIZE = 64


class ChatPrefixEncodeCache:
    """tokenizer.encode(text, **kwargs) with reuse of the ids of an earlier prompt's head."""

    def __init__(self, tokenizer, encode_kwargs: Dict[str, Any], size: int = DEFAULT_SIZE):
        self.tokenizer = tokenizer
        self.kwargs = dict(encode_kwargs)
        self.size = size
        self.lock = threading.Lock()
        # ((context, messages) key, head text, head ids, start of the head's last added token), oldest first
        self.entries: List[Tuple[Tuple, str, Tuple[int, ...], int]] = []
        self.added: Dict[str, int] = {}
        reason = self._unsupported_reason() if size > 0 else "size 0"
        self.enabled = reason is None
        if self.enabled:
            self.lengths = sorted({len(x) for x in self.added}, reverse=True)
            self.first_chars = {x[0] for x in self.added}
            logger.info("Chat prompt prefix encode cache on (%d added tokens, %d prompts)", len(self.added), size)
        else:
            logger.info("Chat prompt prefix encode cache off (%s)", reason)

    def _unsupported_reason(self) -> Optional[str]:
        tk, kw = self.tokenizer, self.kwargs
        try:
            bt = tk.backend_tokenizer
            decoder = bt.get_added_tokens_decoder()
            self.added = {t.content: i for i, t in decoder.items() if t.content}
            pre = json.loads(bt.pre_tokenizer.__getstate__()) if bt.pre_tokenizer else {}
            if not self.added or bt.normalizer is not None or getattr(bt.model, "dropout", None):
                return "tokenizer has a normalizer, dropout or no added tokens"
            if getattr(tk, "split_special_tokens", True):
                return "tokenizer splits special tokens"
            if any(t.lstrip or t.rstrip or t.single_word or t.normalized for t in decoder.values()):
                return "added tokens are stripped or normalized"
            if any(x.get("type") not in ("Split", "ByteLevel") or x.get("add_prefix_space")
                   for x in pre.get("pretokenizers", [pre]) if x):
                return "pre-tokenizer does more than split"
            if tk.encode("", **kw):
                return "the empty text encodes to tokens"
            for x in sorted(self.added, key=self.added.get)[:4]:
                for a in ("", " ", "\nq"):
                    for z in ("", " a\n", "\n\n ", "é"):
                        if tk.encode(a + x + z, **kw) != tk.encode(a + x, **kw) + tk.encode(z, **kw):
                            return "split test failed"
        except Exception as e:  # noqa: BLE001 - any surprise disables the cache
            return repr(e)
        return None

    def _cut_is_clean(self, text: str, start: int, end: int) -> bool:
        """No added-token match in ``text`` other than [start, end) overlaps the cut at ``end``."""
        for i in range(max(0, start - self.lengths[0] + 1), end):
            if text[i] not in self.first_chars:
                continue
            for n in self.lengths:
                if start < i + n <= len(text) and (i, i + n) != (start, end) and text[i:i + n] in self.added:
                    return False
        return True

    def _head_of(self, tk, text: str, ids: List[int]) -> Optional[Tuple[str, Tuple[int, ...], int]]:
        """The entry for ``text`` (whose ids are ``ids``): cut after its last added token, checked."""
        i, ends = len(text), None
        while not ends:
            i = max(text.rfind(f, 0, i) for f in self.first_chars)
            if i < 0:
                return None
            ends = [i + n for n in self.lengths if i + n <= len(text) and text[i:i + n] in self.added]
        end = ends[0]
        tail = tk.encode(text[end:], **self.kwargs)
        k = len(ids) - len(tail)
        if k < 1 or ids[k - 1] != self.added[text[i:end]] or ids[k:] != tail or not self._cut_is_clean(text, i, end):
            return None
        return text[:end], tuple(ids[:k]), i

    def encode(self, text: str, encode_kwargs: Dict[str, Any], context: Optional[bytes] = None,
               messages: Optional[Tuple[bytes, ...]] = None, tokenizer=None) -> List[int]:
        """The ids of ``text`` (rendered from ``messages`` under ``context``: serialized template,
        tools and template arguments; serialized messages); without a key the text is encoded in full.
        ``tokenizer``: the caller's copy of the same tokenizer (default: the one given at construction)."""
        tk = tokenizer or self.tokenizer
        if not self.enabled or encode_kwargs != self.kwargs or context is None or messages is None:
            return parallel_prompt_encode(tk, text, encode_kwargs)
        with self.lock:
            hit = None
            for e in self.entries:
                (ctx, msgs), head = e[0], e[1]
                if (ctx == context and len(msgs) <= len(messages) and messages[:len(msgs)] == msgs
                        and len(head) <= len(text) and (hit is None or len(head) > len(hit[1])) and text.startswith(head)):
                    hit = e
        if hit is not None and self._cut_is_clean(text, hit[3], len(hit[1])):
            ids = [*hit[2], *tk.encode(text[len(hit[1]):], **self.kwargs)]
        else:
            ids = parallel_prompt_encode(tk, text, self.kwargs)
        head = self._head_of(tk, text, ids)
        entry = ((context, messages), *head) if head else None
        with self.lock:
            # Least recently used first out; a hit is replaced by its extension.
            kept = [e for e in self.entries if e is not hit][-(self.size - 1):] if self.size > 1 else []
            self.entries = kept + ([entry] if entry else [])
        return ids
