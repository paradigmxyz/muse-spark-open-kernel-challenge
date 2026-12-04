"""Bounded reuse of exact tokenization prefixes ending at atomic added tokens."""

import hashlib
import json
import logging
import re
import sys
import threading
from array import array
from collections import OrderedDict

from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
    _build_plan,
    _cuts_at,
    _post_processor_safe,
    _pre_tokenizer_safe,
    parallel_prompt_encode,
)
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def _marker_pattern(markers):
    """Compile a longest-match trie once for the immutable tokenizer.

    Shared prefixes are tested once instead of once per token alternative.
    Keep the regex engine's search so long gaps run in C, including Unicode.
    Building bottom-up avoids recursion limits for long added tokens.
    """
    children = [{}]
    terminal = [False]
    for marker in markers:
        node = 0
        for char in marker:
            child = children[node].get(char)
            if child is None:
                child = len(children)
                children[node][char] = child
                children.append({})
                terminal.append(False)
            node = child
        terminal[node] = True
    patterns = [""] * len(children)
    for node in range(len(children) - 1, -1, -1):
        branches = [
            re.escape(char) + patterns[child]
            for char, child in sorted(children[node].items())
        ]
        pattern = "|".join(branches)
        if len(branches) > 1:
            pattern = "(?:" + pattern + ")"
        if terminal[node] and branches:
            pattern = "(?:" + pattern + ")?"
        patterns[node] = pattern
    return re.compile(patterns[0]) if markers else None


class ChatTokenCache:
    """One cache per immutable tokenizer, shared safely by request threads.

    The byte budget includes retained text, compact ids, keys and the LRU
    container, measured with sys.getsizeof. It excludes transient encode
    buffers, allocator fragmentation and the tokenizer's immutable state.
    Prompt text is private process memory and is never serialized.
    """

    def __init__(self, backend, max_bytes=64 << 20, tokenizer=None):
        """Initialize bounded prefix storage and reject unsafe tokenizer boundaries."""
        self._lock = threading.RLock()
        self.backend = backend
        self.tokenizer = tokenizer
        self.max_bytes = max(0, max_bytes)
        self.entries = OrderedDict()
        self.payload_bytes = 0
        self.specials = {}
        self.markers = None
        if not self.max_bytes:
            return
        config = json.loads(backend.to_str())
        model = config.get("model", {})
        tokens = config.get("added_tokens", [])
        if (
            not _pre_tokenizer_safe(config.get("pre_tokenizer"))
            or config.get("normalizer") not in (None, {"type": "NFC"})
            or not _post_processor_safe(config.get("post_processor"))
            or model.get("type") != "BPE"
            or model.get("dropout") is not None
            or config.get("truncation") is not None
            or config.get("padding") is not None
            or any(
                t.get("normalized")
                or t.get("single_word")
                or t.get("lstrip")
                or t.get("rstrip")
                for t in tokens
            )
        ):
            return
        contents = {t["content"] for t in tokens}
        prefixes = {s[:n] for s in contents for n in range(1, len(s) + 1)}
        for token in tokens:
            text = token["content"]
            if not text or not token.get("special"):
                continue
            # A longer added token must not straddle a cached boundary.
            if not _cuts_at(text, contents):
                continue
            if any(text[-n:] in prefixes for n in range(1, len(text))):
                continue
            self.specials[token["id"]] = text
        self.markers = _marker_pattern(tuple(self.specials.values()))

    @classmethod
    def for_tokenizer(cls, tokenizer, *, enabled=False):
        """Build a cache for a supported immutable tokenizer, or return None."""
        if not (enabled or envs.SGLANG_ENABLE_CHAT_TOKEN_CACHE.get()):
            return None
        try:
            # Share the stock HF encode identity and backend safety checks.
            plan = _build_plan(tokenizer)
            if plan is None:
                return None
            cache = cls(plan[0], tokenizer=tokenizer)
            return cache if cache.specials else None
        except Exception:
            logger.debug(
                "Chat token cache unavailable; using stock encoding", exc_info=True
            )
            return None

    @property
    def retained_bytes(self):
        """Return retained payload and LRU-container bytes under the cache lock."""
        with self._lock:
            return self.payload_bytes + sys.getsizeof(self.entries)

    @staticmethod
    def _size(key, value):
        """Count the retained key and value objects for budget accounting."""
        return sum(sys.getsizeof(obj) for obj in (key, *key, value, *value))

    def _remove(self, key):
        """Remove an entry and subtract its retained payload while holding the lock."""
        value = self.entries.pop(key)
        self.payload_bytes -= self._size(key, value)

    def _lookup_locked(self, text):
        """Verify candidate prefix text under the lock without changing the LRU order."""
        if self.markers is None:
            return None, "", ()
        digest = hashlib.sha256()
        previous = 0
        boundaries = []
        for match in self.markers.finditer(text):
            end = match.end()
            digest.update(text[previous:end].encode("utf-8"))
            boundaries.append((end, digest.digest()))
            previous = end
        for key in reversed(boundaries):
            value = self.entries.get(key)
            # A digest only narrows the search; verify the entire text.
            if value is not None and text.startswith(value[0]):
                return key, *value
        return None, "", ()

    def encode(self, text, encode_kwargs=None):
        """Return add_special_tokens=False ids, or None for the stock path."""
        encode_kwargs = encode_kwargs or {}
        if (
            set(encode_kwargs) - {"add_special_tokens"}
            or encode_kwargs.get("add_special_tokens", False)
            or not self.specials
            or self.backend.encode_special_tokens
            or self.backend.truncation is not None
            or self.backend.padding is not None
        ):
            return None
        with self._lock:
            key, prefix, prefix_ids = self._lookup_locked(text)
            if key is not None:
                self.entries.move_to_end(key)
        # Retained values are immutable; encoding must not serialize requests.
        suffix = text[len(prefix) :]
        if self.tokenizer is not None and (
            not prefix
            or len(suffix) >= envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        ):
            encoded_ids = parallel_prompt_encode(
                self.tokenizer, suffix, {"add_special_tokens": False}
            )
            # Stock returns ids without offsets. Atomic raw added tokens match
            # independently of surrounding text, so the final marker in text
            # and its final id identify the same reusable boundary. No second
            # encoding is needed to populate the cache.
            last = None
            for match in self.markers.finditer(suffix):
                last = match
            boundaries = []
            if last is not None:
                for i in range(len(encoded_ids) - 1, -1, -1):
                    if self.specials.get(encoded_ids[i]) == last.group():
                        boundaries.append((i, last.start(), last.end()))
                        break
        else:
            encoded = self.backend.encode(suffix, add_special_tokens=False)
            encoded_ids = encoded.ids
            boundaries = [
                (i, *encoded.offsets[i])
                for i in range(len(encoded_ids) - 1, -1, -1)
                if encoded_ids[i] in self.specials
            ]
        ids = list(prefix_ids) + encoded_ids
        for i, start, end in boundaries:
            marker = self.specials[encoded_ids[i]]
            if text[len(prefix) + start : len(prefix) + end] != marker:
                continue
            boundary = len(prefix) + end
            cached_text = text[:boundary]
            cached_ids = array("I", ids[: len(prefix_ids) + i + 1])
            if cached_ids.itemsize != 4:
                break
            new_key = (boundary, hashlib.sha256(cached_text.encode("utf-8")).digest())
            value = (cached_text, cached_ids)
            # Keep useful entries when a single prompt exceeds the budget.
            if (
                self._size(new_key, value)
                + sys.getsizeof(OrderedDict([(new_key, value)]))
                > self.max_bytes
            ):
                break
            with self._lock:
                if new_key in self.entries:
                    self._remove(new_key)
                if key in self.entries and key != new_key and boundary > len(prefix):
                    self._remove(key)
                self.entries[new_key] = value
                self.payload_bytes += self._size(new_key, value)
                while self.entries and self.retained_bytes > self.max_bytes:
                    self._remove(next(iter(self.entries)))
            break
        return ids
