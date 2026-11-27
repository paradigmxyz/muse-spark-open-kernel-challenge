import json
import os
import sys
import threading
import weakref
from collections import OrderedDict
from itertools import chain

from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerBase

from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
    _added_spans,
    _alternation,
)
from sglang.srt.environ import envs

_CACHE_BYTES = 64 * 1024 * 1024
_ENTRY_BYTES = _CACHE_BYTES // 8
_CACHE_ENTRIES = 1 << 16
_encoders = weakref.WeakKeyDictionary()


def _reset_after_fork():
    global _encoders
    _encoders = weakref.WeakKeyDictionary()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def uses_prompt_layout(tokenizer):
    return (
        envs.SGLANG_PARALLEL_PROMPT_ENCODE.get()
        and isinstance(getattr(tokenizer, "_tokenizer", None), Tokenizer)
        and getattr(tokenizer, "is_fast", False)
        and type(tokenizer).encode is PreTrainedTokenizerBase.encode
        and not ({"encode", "_encode_plus"} & vars(tokenizer).keys())
        and type(tokenizer)._encode_plus.__module__
        == "transformers.tokenization_utils_tokenizers"
    )


def _byte_level_pipeline(state):
    pre = json.loads(state)
    if pre.get("type") == "ByteLevel":
        return not pre.get("add_prefix_space")
    steps = pre.get("pretokenizers", ())
    if pre.get("type") != "Sequence" or len(steps) != 2:
        return False
    split, letters = steps
    return (
        split.get("type") == "Split"
        and split.get("behavior") == "Isolated"
        and not split.get("invert")
        and letters.get("type") == "ByteLevel"
        and not letters.get("add_prefix_space")
        and not letters.get("use_regex")
    )


class _PromptLayouts:
    def __init__(self, backend, state, added):
        self.backend = backend
        self.state = state
        self.added = added
        self.raw = _alternation([t.content for t in added.values() if not t.normalized])
        self.normalized = _alternation(
            [t.content for t in added.values() if t.normalized]
        )
        self.special_ids = {
            token.content: token_id for token_id, token in added.items()
        }
        self.cache = OrderedDict()
        self.bytes = 0
        self.lock = threading.Lock()

    def layout(self, text, pre_tokenizer):
        with self.lock:
            cached = self.cache.get(text)
            if cached is not None:
                self.cache.move_to_end(text)
                return cached[:2]

        words = {}
        parts = tuple(
            words.setdefault(word, word)
            for word, _ in pre_tokenizer.pre_tokenize_str(text)
        )
        distinct = tuple(words)
        size = (
            sys.getsizeof(text)
            + sys.getsizeof(parts)
            + sys.getsizeof(distinct)
            + sum(map(sys.getsizeof, distinct))
        )
        if size <= _ENTRY_BYTES:
            with self.lock:
                if text not in self.cache:
                    self.cache[text] = (parts, distinct, size)
                    self.bytes += size
                while self.bytes > _CACHE_BYTES or len(self.cache) > _CACHE_ENTRIES:
                    _, (_, _, removed) = self.cache.popitem(last=False)
                    self.bytes -= removed
        return parts, distinct

    def encode(self, text, pre_tokenizer, model):
        ids, word_ids, cursor = [], {}, 0
        lookup = model.token_to_id if getattr(model, "ignore_merges", False) else None
        spans = _added_spans(text, self.raw, self.normalized)
        for start, end in chain(spans, ((len(text), len(text)),)):
            if start > cursor:
                parts, words = self.layout(text[cursor:start], pre_tokenizer)
                for word in words:
                    if word not in word_ids:
                        known = lookup(word) if lookup is not None and word else None
                        word_ids[word] = (
                            (known,)
                            if known is not None
                            else tuple(token.id for token in model.tokenize(word))
                        )
                ids.extend(chain.from_iterable(map(word_ids.__getitem__, parts)))
            if end > start:
                ids.append(self.special_ids[text[start:end]])
            cursor = end
        return ids


def _layouts_for(tokenizer, backend, state):
    added = backend.get_added_tokens_decoder()
    try:
        cached = _encoders.get(tokenizer)
    except TypeError:
        return None
    if (
        cached is not None
        and cached.backend is backend
        and cached.state == state
        and cached.added == added
    ):
        return cached
    pre, post = state
    if (
        not _byte_level_pipeline(pre)
        or (post is not None and json.loads(post).get("type") != "ByteLevel")
        or any(
            not t.content or t.lstrip or t.rstrip or t.single_word
            for t in added.values()
        )
        or len({t.content for t in added.values()}) != len(added)
    ):
        return None
    layouts = _PromptLayouts(backend, state, added)
    _encoders[tokenizer] = layouts
    return layouts


def encode_chat_prompt(tokenizer, text, encode_kwargs):
    if (
        not isinstance(text, str)
        or len(text) < envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        or set(encode_kwargs) - {"add_special_tokens"}
        or not isinstance(encode_kwargs.get("add_special_tokens", True), bool)
        or not uses_prompt_layout(tokenizer)
    ):
        return tokenizer.encode(text, **encode_kwargs)

    backend = tokenizer._tokenizer
    model = backend.model
    pre = backend.pre_tokenizer
    post = backend.post_processor
    if (
        not isinstance(model, BPE)
        or model.dropout is not None
        or pre is None
        or backend.normalizer is not None
        or backend.truncation is not None
        or backend.padding is not None
        or backend.encode_special_tokens
        or getattr(tokenizer, "split_special_tokens", False)
    ):
        return tokenizer.encode(text, **encode_kwargs)

    try:
        state = (pre.__getstate__(), None if post is None else post.__getstate__())
    except Exception:
        return tokenizer.encode(text, **encode_kwargs)
    layouts = _layouts_for(tokenizer, backend, state)
    if layouts is None:
        return tokenizer.encode(text, **encode_kwargs)
    return layouts.encode(text, pre, model)
