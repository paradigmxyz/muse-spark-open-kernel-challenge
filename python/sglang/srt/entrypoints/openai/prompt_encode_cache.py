"""Incremental encoding of rendered chat prompts.

Each chat turn re-sends the whole conversation (~150 ms to encode at 80K
tokens). A fast tokenizer encodes the text between its added tokens piece by
piece, so with no normalizer, no stripping added tokens and no prefix space,
encode(a + SPECIAL + b) == encode(a) + [id(SPECIAL)] + encode(b). Memoizing
each piece makes a turn encode only its new text; a BOS from add_special_tokens
is a fixed wrapper probed once. Ids equal a full encode by construction, backed
by a startup self-test, checks of the first and every 64th call and auto-off on
a mismatch. Byte-level ids decode back to the text, so the decode is skipped.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from array import array
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from transformers import PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

# Places where splitting or decode cleanup could change ids or text.
_SELF_TEST_PIECES = (
    "Hello world.|  two leading spaces|trailing  |\n\nnew\nlines\n|x=1;y=22;z=333|"
    "数字123四五|emoji \U0001f642 ok|it's we're I'll| a , b .|"
).split("|")
_NO_WRAPPER: Tuple[List[int], List[int]] = ([], [])


def _prepends_space(pre_tokenizer: Optional[Dict[str, Any]]) -> bool:
    if not pre_tokenizer:
        return False
    if pre_tokenizer.get("type") == "Sequence":
        return any(_prepends_space(p) for p in pre_tokenizer.get("pretokenizers", []))
    if pre_tokenizer.get("add_prefix_space"):
        return True
    return pre_tokenizer.get("prepend_scheme", "never") != "never"


def _composable_added_ids(tokenizer: PreTrainedTokenizerFast) -> Dict[str, int]:
    """Added-token ids if encoding composes at added tokens, else {}."""
    backend = tokenizer.backend_tokenizer
    if tokenizer.split_special_tokens or backend.normalizer is not None:
        return {}
    pre = backend.pre_tokenizer
    if pre is not None and _prepends_space(json.loads(pre.__getstate__())):
        return {}
    added = tokenizer.added_tokens_decoder.items()
    if any(t.lstrip or t.rstrip or t.single_word for _, t in added):
        return {}
    return {t.content: int(i) for i, t in added}


class ChatPromptEncodeCache:
    """Per-segment memo of ``tokenizer.encode`` for rendered chat prompts."""

    def __init__(
        self,
        *,
        tokenizer: PreTrainedTokenizerFast,
        added_ids: Dict[str, int],
        max_tokens: int,
        verify_first: int = 4,
        verify_every: int = 64,
    ) -> None:
        self._tokenizer = tokenizer
        self._added_ids = added_ids
        # Longest first: ``re`` takes the first alternative that matches, which
        # then equals the leftmost-longest match the tokenizer's splitter uses.
        alternatives = sorted(added_ids, key=len, reverse=True)
        self._split = re.compile("(" + "|".join(map(re.escape, alternatives)) + ")")
        self._segments: OrderedDict[str, array] = OrderedDict()
        self._num_tokens = 0
        self._max_tokens = max_tokens
        self._verify_first = verify_first
        self._verify_every = verify_every
        self._num_calls = 0
        self._wrappers: Dict[tuple, Optional[Tuple[List[int], List[int]]]] = {}
        self._lock = threading.Lock()
        self.enabled = True
        self._round_trips = False

    @classmethod
    def create(
        cls, tokenizer: Any, *, max_tokens: int = 4_000_000, **kwargs: Any
    ) -> Optional[ChatPromptEncodeCache]:
        """A cache for ``tokenizer``, or None when its encoding may not compose."""
        if not isinstance(tokenizer, PreTrainedTokenizerFast) or max_tokens <= 0:
            return None
        try:
            added_ids = _composable_added_ids(tokenizer)
        except Exception as e:  # unknown tokenizer layout: stay on full encodes
            logger.debug("Chat prompt encode cache unavailable: %s", e)
            return None
        if not added_ids:
            return None
        cache = cls(
            tokenizer=tokenizer, added_ids=added_ids, max_tokens=max_tokens, **kwargs
        )
        return cache if cache._self_test() else None

    def encode(self, text: str, encode_kwargs: Dict[str, Any]) -> List[int]:
        """``tokenizer.encode(text, **encode_kwargs)``, reusing cached segments."""
        wrapper = self._wrapper(encode_kwargs) if self.enabled else None
        if wrapper is None:
            return self._tokenizer.encode(text, **encode_kwargs)
        with self._lock:
            ids = wrapper[0] + self._encode_segments(text) + wrapper[1]
            self._num_calls += 1
            verify = self._should_verify(self._num_calls)
        if verify:
            expected = self._tokenizer.encode(text, **encode_kwargs)
            if expected != ids:
                logger.warning("Chat prompt encode cache disagrees; disabling it.")
                with self._lock:
                    self.enabled = False
                    self._segments.clear()
                return expected
        return ids

    def decode(self, ids: List[int], text: str, encode_kwargs: Dict[str, Any]) -> str:
        """``tokenizer.decode(ids)`` for the ids ``encode(text, encode_kwargs)`` gave."""
        usable = self.enabled and self._round_trips
        if not (usable and self._wrapper(encode_kwargs) == _NO_WRAPPER):
            return self._tokenizer.decode(ids)
        if self._should_verify(self._num_calls):
            decoded = self._tokenizer.decode(ids)
            self._round_trips = decoded == text
            return decoded
        return text

    def _should_verify(self, call: int) -> bool:
        return call <= self._verify_first or call % self._verify_every == 0

    def _encode_segments(self, text: str) -> List[int]:
        out = array("i")
        # split() alternates text segments (even indices) and added tokens (odd).
        for i, piece in enumerate(self._split.split(text)):
            if i % 2:
                out.append(self._added_ids[piece])
                continue
            if not piece:
                continue
            ids = self._segments.get(piece)
            if ids is None:
                ids = array(
                    "i", self._tokenizer.encode(piece, add_special_tokens=False)
                )
                self._segments[piece] = ids
                self._num_tokens += len(ids)
                while self._num_tokens > self._max_tokens and len(self._segments) > 1:
                    self._num_tokens -= len(self._segments.popitem(last=False)[1])
            else:
                self._segments.move_to_end(piece)
            out.extend(ids)
        return out.tolist()

    def _wrapper(self, encode_kwargs: Dict[str, Any]) -> Optional[Tuple[List, List]]:
        """Ids encode adds before and after the text, or None if not a fixed pair."""
        key = tuple(sorted(encode_kwargs.items()))
        if key in self._wrappers:
            return self._wrappers[key]
        self._wrappers[key] = None
        if set(encode_kwargs) <= {"add_special_tokens"}:
            probe = _SELF_TEST_PIECES[0]
            bare = self._tokenizer.encode(probe, add_special_tokens=False)
            full = self._tokenizer.encode(probe, **encode_kwargs)
            empty = self._tokenizer.encode("", **encode_kwargs)
            for i in range(len(full) - len(bare) + 1):
                pair = (full[:i], full[i + len(bare) :])
                if full[i : i + len(bare)] == bare and pair[0] + pair[1] == empty:
                    self._wrappers[key] = pair
                    break
        return self._wrappers[key]

    def _self_test(self) -> bool:
        specials = sorted(self._added_ids)[:4]
        text = "".join(
            p + specials[i % len(specials)] for i, p in enumerate(_SELF_TEST_PIECES)
        )
        try:
            expected = self._tokenizer.encode(text, add_special_tokens=False)
            ok = all(self._encode_segments(text) == expected for _ in range(2))
            self._round_trips = ok and self._tokenizer.decode(expected) == text
        except Exception:
            ok = False
        self._segments.clear()
        self._num_tokens = 0
        return ok
