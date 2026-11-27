"""Memoize rendered-prompt pieces for a configured serving tokenizer.

Registration requires a fixed model vocabulary and merge table.
Register after configuration; unregister before retraining or replacing the model.
Backend replacement or changes to the surrounding pipeline disable the cache.
"""

import json
import logging
import os
import re
import sys
import threading
import weakref
from array import array
from collections import OrderedDict

from sglang.srt.entrypoints.openai import parallel_prompt_encode as prompt_splitter
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Limits apply independently to each live tokenizer.
_MAX_CACHE_BYTES = 128 << 20
_MAX_ENTRY_BYTES = 16 << 20
_MAX_ENTRIES = 8192
_ENTRY_OVERHEAD = 256
_encoders = weakref.WeakKeyDictionary()
_encoders_lock = threading.Lock()
_failure_logged = False


def _after_fork():
    global _encoders, _encoders_lock, _failure_logged
    _encoders = weakref.WeakKeyDictionary()
    _encoders_lock = threading.Lock()
    _failure_logged = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _stock_backend(tokenizer):
    """Return the native backend only when the HF encode path is unmodified."""
    try:
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast
    except ImportError:
        return None

    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        return None
    if (
        PreTrainedTokenizerFast._encode_plus.__module__
        != "transformers.tokenization_utils_tokenizers"
    ):
        return None
    methods = {
        "encode": PreTrainedTokenizerBase.encode,
        "_get_padding_truncation_strategies": (
            PreTrainedTokenizerBase._get_padding_truncation_strategies
        ),
        "_encode_plus": PreTrainedTokenizerFast._encode_plus,
        "_convert_encoding": PreTrainedTokenizerFast._convert_encoding,
        "set_truncation_and_padding": (
            PreTrainedTokenizerFast.set_truncation_and_padding
        ),
        "_eventual_warn_about_too_long_sequence": (
            PreTrainedTokenizerBase._eventual_warn_about_too_long_sequence
        ),
    }
    if any(
        name in vars(tokenizer) or getattr(type(tokenizer), name, None) is not method
        for name, method in methods.items()
    ):
        return None
    backend = getattr(tokenizer, "_tokenizer", None)
    if (
        type(backend) is not Tokenizer
        or vars(backend)
        or tokenizer.split_special_tokens
        or backend.encode_special_tokens
        or backend.padding is not None
        or backend.truncation is not None
    ):
        return None
    return backend


class _Encoder:
    def __init__(self, backend):
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.cached_bytes = 0
        cfg = json.loads(backend.to_str())
        model = cfg.get("model") or {}
        self.plan = None
        if model.get("type") not in {"BPE", "WordPiece", "WordLevel", "Unigram"}:
            return
        if model.get("dropout") is not None:
            return
        plan = prompt_splitter._build_backend_plan(backend, cfg)
        if plan is None:
            return
        backend, specials_added, pattern, npattern, intra = plan
        if pattern is None and npattern is None:
            return
        self.signature = _pipeline_signature(backend)
        self.added_snapshot = backend.get_added_tokens_decoder()
        added = self.added_snapshot.values()
        pattern = _literal_pattern(t.content for t in added if not t.normalized)
        npattern = (
            _literal_pattern(t.content for t in added if t.normalized)
            if backend.normalizer is None
            else None
        )
        self.plan = backend, specials_added, pattern, npattern, intra
        # Defer this import: the batch helper uses this module's cache.
        from sglang.srt.entrypoints.openai import (
            incremental_prompt_encode_specials as specials,
        )

        self.single_specials = specials._confirmed_specials(
            backend, cfg.get("post_processor")
        )

    def valid_for(self, backend):
        # Check cheap settings before materializing the native added-token snapshot.
        # Dictionary equality checks its size, IDs, and every AddedToken option.
        registered_backend, *_ = self.plan
        return (
            registered_backend is backend
            and self.signature == _pipeline_signature(backend)
            and self.added_snapshot == backend.get_added_tokens_decoder()
        )

    def encode(self, text, prefix=()):
        _, _, pattern, npattern, _ = self.plan
        pieces, start = [], 0
        for _, end in prompt_splitter._added_spans(text, pattern, npattern):
            pieces.append(text[start:end])
            start = end
        if start < len(text):
            pieces.append(text[start:])
        if len(pieces) < 2:
            return None
        known = {}
        with self.lock:
            for piece in pieces:
                entry = self.cache.get(piece)
                if entry is not None:
                    self.cache.move_to_end(piece)
                    known[piece] = entry[0]
        missing = list(dict.fromkeys(piece for piece in pieces if piece not in known))
        if missing:
            known.update(self._encode_missing(missing))
        ids = list(prefix)
        for piece in pieces:
            # Unpack native-width IDs into ordinary Python integers for the result.
            ids.extend(memoryview(known[piece]).cast("I"))
        return ids

    def _encode_missing(self, pieces):
        backend, *_ = self.plan
        encodings = backend.encode_batch(pieces, add_special_tokens=False)
        # Cache immutable packed IDs, not Python integers or mutable arrays.
        encoded = {
            piece: array("I", enc.ids).tobytes()
            for piece, enc in zip(pieces, encodings)
        }
        with self.lock:
            for piece, ids in encoded.items():
                size = sys.getsizeof(piece) + sys.getsizeof(ids) + _ENTRY_OVERHEAD
                if (
                    size > min(_MAX_ENTRY_BYTES, _MAX_CACHE_BYTES)
                    or piece in self.cache
                ):
                    continue
                while self.cache and (
                    self.cached_bytes + size > _MAX_CACHE_BYTES
                    or len(self.cache) >= _MAX_ENTRIES
                ):
                    self.cached_bytes -= self.cache.popitem(last=False)[1][1]
                self.cache[piece] = ids, size
                self.cached_bytes += size
        return encoded


def _literal_pattern(tokens):
    """Factor literal alternatives by prefix, retaining leftmost-longest matching.

    A terminal's empty alternative follows its children so longer matches win.
    Factoring avoids retrying every token with the same prefix at each text position.
    """
    root = {}
    for token in tokens:
        if token:
            node = root
            for char in token:
                node = node.setdefault(char, {})
            node[None] = None
    if not root:
        return None

    def emit(node):
        prefix = []
        while len(node) == 1 and None not in node:
            char, node = next(iter(node.items()))
            prefix.append(char)
        branches = [
            re.escape(char) + emit(child)
            for char, child in node.items()
            if char is not None
        ]
        if None in node:
            branches.append("")
        return re.escape("".join(prefix)) + (
            "(?:" + "|".join(branches) + ")" if len(branches) > 1 else branches[0]
        )

    return re.compile(emit(root))


def _pipeline_signature(backend):
    """Check mutable pipeline settings without serializing the fixed vocabulary."""
    model = backend.model
    model_options = tuple(
        getattr(model, name, None)
        for name in (
            "dropout",
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "fuse_unk",
            "byte_fallback",
            "ignore_merges",
            "max_input_chars_per_word",
        )
    )
    components = tuple(
        component.__getstate__() if component is not None else None
        for component in (
            backend.normalizer,
            backend.pre_tokenizer,
            backend.post_processor,
        )
    )
    return type(model), model_options, components


def register_incremental_prompt_cache(tokenizer):
    """Opt a configured serving tokenizer into caching for its fixed-model lifetime.

    Drain in-flight encodes and unregister before changing or training the model.
    HF encode calls can change padding, truncation, or split-special-token settings.
    Those settings are checked on every cache access.
    """
    try:
        unregister_incremental_prompt_cache(tokenizer)
        if not envs.SGLANG_INCREMENTAL_PROMPT_ENCODE.get():
            return
        backend = _stock_backend(tokenizer)
        if backend is None:
            return
        encoder = _Encoder(backend)
        if encoder.plan is None:
            return
        logger.info(
            "Incremental prompt encoding cache enabled for %s: "
            "%s MiB per configured tokenizer, at most %s entries.",
            type(tokenizer).__name__,
            _MAX_CACHE_BYTES >> 20,
            _MAX_ENTRIES,
        )
        # Publish only after inspection and startup logging have succeeded.
        with _encoders_lock:
            _encoders[tokenizer] = encoder
    except Exception:
        _log_failure_once(
            "Incremental prompt encoding disabled: tokenizer registration failed."
        )
        return


def unregister_incremental_prompt_cache(tokenizer):
    """Discard all cached IDs before reconfiguring a registered tokenizer."""
    with _encoders_lock:
        try:
            _encoders.pop(tokenizer, None)
        except TypeError:
            pass


def try_incremental_prompt_encode(tokenizer, text, encode_kwargs):
    """Return exact IDs, or None to leave the existing encoder in control."""
    try:
        encoder = _encoder_for(tokenizer, text, encode_kwargs)
        if encoder is None:
            return None
        _, specials_added, *_ = encoder.plan
        if encode_kwargs.get("add_special_tokens", True) and specials_added:
            return None
        ids = encoder.encode(text)
        if ids is not None:
            tokenizer._eventual_warn_about_too_long_sequence(ids, None, True)
        return ids
    except Exception:
        # A failed request must not disable caching for other clients.
        _log_failure_once(
            "Incremental prompt encoding failed; using the existing encoder."
        )
        return None


def _log_failure_once(message):
    global _failure_logged
    if not _failure_logged:
        _failure_logged = True
        try:
            logger.warning(message, exc_info=True)
        except Exception:
            # Optional cache diagnostics must not prevent startup or fallback.
            pass


def _encoder_for(tokenizer, text, encode_kwargs):
    if (
        not envs.SGLANG_INCREMENTAL_PROMPT_ENCODE.get()
        or not isinstance(text, str)
        or len(text) < envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        or set(encode_kwargs) - {"add_special_tokens"}
        or type(encode_kwargs.get("add_special_tokens", True)) is not bool
    ):
        return None
    backend = _stock_backend(tokenizer)
    if backend is None:
        return None
    with _encoders_lock:
        try:
            encoder = _encoders.get(tokenizer)
        except TypeError:
            return None
    if encoder is None:
        return None
    if not encoder.valid_for(backend):
        unregister_incremental_prompt_cache(tokenizer)
        return None
    return encoder
