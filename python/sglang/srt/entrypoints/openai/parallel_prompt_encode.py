r"""Encode a long rendered chat prompt in parallel with ids identical to
``tokenizer.encode(text, **encode_kwargs)``.

A HF fast tokenizer first splits the text at added tokens and runs the
normalizer, pre-tokenizer and model on each piece in between independently.
Cutting the text right after an added-token match therefore cannot change the
ids, so the pieces go through the backend's ``encode_batch``, which runs on the
tokenizers (rayon) thread pool.

A single message is often most of the prompt, so long gaps between added
tokens are also cut at pre-token boundaries, but only for the exact
Split-regex + ByteLevel + BPE pipeline of GLM / Llama-3 style tokenizers
(``_INTRA_SPLIT_REGEX``). For that regex, a match containing a letter ends at
the last letter of a run (only the ``'s``-style and ``?\p{L}+`` alternatives
contain letters) and a match containing ``\n`` never continues into a letter,
so "letter|space letter" and "\n|letter" are always pre-token boundaries.
Truncating a chunk after a letter cannot change any match; after ``\n`` the
only lookahead that could flip (``\s+(?!\S)``) is shadowed by the earlier
``\s*[\r\n]+`` alternative. BPE never merges across pre-tokens.

Any configuration where that argument does not hold falls back to the original
encode: slow or wrapped tokenizers, specials added by the post-processor,
post-processors that can rewrite sequence ids, lstrip / rstrip / single_word
added tokens, pre-tokenizers that treat the first piece of a sequence
differently (Metaspace), split_special_tokens, and truncation or padding left
enabled on the backend.

``encode_prompt_segments`` serves renderers that hand over the prompt as
segments with their special tokens on their own. Those are the cut points, so
the prompt is not scanned and no length threshold applies, and the ids of the
text between them are cached per tokenizer: text that recurs across requests,
like the system prompt, the tool list and earlier turns, is encoded once.

Gated by SGLANG_PARALLEL_PROMPT_ENCODE and SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.
"""

import bisect
import json
import logging
import os
import re
import threading
import time
import weakref
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from typing import Any, Dict, List, NamedTuple, Optional

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Adjacent pieces are merged up to this size; tiny inputs only add per-input
# overhead in encode_batch.
_MIN_CHUNK_CHARS = 2048
_MAX_CHUNKS = 64

# Per tokenizer; a text longer than the entry limit is encoded but not kept.
_SEGMENT_CACHE_MAX_TOKENS = 1 << 20
_SEGMENT_CACHE_MAX_ENTRY_TOKENS = _SEGMENT_CACHE_MAX_TOKENS // 8

# Pre-tokenizers that act on each piece independently of its position in the
# sequence. Metaspace (prepend_scheme="first") and anything unknown are not.
_SAFE_PRE_TOKENIZERS = {
    "ByteLevel",
    "Split",
    "Digits",
    "Punctuation",
    "Whitespace",
    "WhitespaceSplit",
    "BertPreTokenizer",
    "CharDelimiterSplit",
    "UnicodeScripts",
}

_ID_PRESERVING_POST_PROCESSORS = {
    "BertProcessing",
    "ByteLevel",
    "RobertaProcessing",
}

# Pre-token regex for which the intra-gap cut points below were verified.
_INTRA_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# ASCII letters only: Python and Oniguruma agree on them for \p{L}.
_INTRA_CUT = re.compile(r"(?<=[A-Za-z])(?= [A-Za-z])|(?<=\n)(?=[A-Za-z])")

_plans = weakref.WeakKeyDictionary()
_segment_encoders = weakref.WeakKeyDictionary()
# None: not yet checked; False: encode_batch consumed only one CPU (rayon
# disabled, e.g. after a fork). The PID prevents inheriting the parent's result.
_parallel_pid = os.getpid()
_parallel_ok = None
# Thread runs per prompt if TOKENIZERS_PARALLELISM is off; encode_batch drops the GIL.
_ENCODE_RUNS = 8
_thread_pool = None
_thread_slot = threading.Lock()


def _encode_in_threads(tokenizer, text, encode_kwargs, backend, split_args):
    global _thread_pool
    # One prompt at a time: concurrent ones already run on the executor's threads.
    if not _thread_slot.acquire(blocking=False):
        return tokenizer.encode(text, **encode_kwargs)
    try:
        chunks = split_prompt(text, *split_args)
        if len(chunks) < 2:
            return tokenizer.encode(text, **encode_kwargs)
        if _thread_pool is None:
            _thread_pool = ThreadPoolExecutor(
                max_workers=_ENCODE_RUNS, thread_name_prefix="prompt-encode"
            )
        step = -(-len(chunks) // min(_ENCODE_RUNS, os.cpu_count() or 1))
        runs = [chunks[i : i + step] for i in range(0, len(chunks), step)]
        batches = _thread_pool.map(
            lambda run: backend.encode_batch(run, add_special_tokens=False), runs
        )
        return [i for encodings in batches for e in encodings for i in e.ids]
    finally:
        _thread_slot.release()


def _pre_tokenizer_safe(cfg):
    if cfg is None:
        return True
    if cfg.get("type") == "Sequence":
        return all(_pre_tokenizer_safe(c) for c in cfg.get("pretokenizers", []))
    return cfg.get("type") in _SAFE_PRE_TOKENIZERS


def _template_post_processor_safe(cfg):
    sequences = 0
    for item in cfg.get("single", []):
        if not isinstance(item, dict) or len(item) != 1:
            return False
        if isinstance(item.get("SpecialToken"), dict):
            continue
        sequence = item.get("Sequence")
        if not isinstance(sequence, dict) or sequence.get("id") != "A":
            return False
        sequences += 1
    return sequences == 1


def _post_processor_safe(cfg):
    if cfg is None:
        return True
    processor_type = cfg.get("type")
    if processor_type == "Sequence":
        return all(_post_processor_safe(c) for c in cfg.get("processors", []))
    if processor_type == "TemplateProcessing":
        return _template_post_processor_safe(cfg)
    return processor_type in _ID_PRESERVING_POST_PROCESSORS


def _intra_cut_safe(cfg):
    pre = cfg.get("pre_tokenizer") or {}
    subs = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not subs or len(subs) != 2:
        return False
    split, bl = subs
    model = cfg.get("model") or {}
    return (
        cfg.get("normalizer") is None
        and split.get("type") == "Split"
        and split.get("pattern") == {"Regex": _INTRA_SPLIT_REGEX}
        and split.get("behavior") == "Isolated"
        and not split.get("invert")
        and bl.get("type") == "ByteLevel"
        and not bl.get("add_prefix_space")
        and not bl.get("use_regex")
        and model.get("type") == "BPE"
        and model.get("dropout") is None
    )


def _alternation(tokens):
    if not tokens:
        return None
    # Longest first: Python's leftmost-first alternation then equals the
    # backend's leftmost-longest added-token match.
    alts = sorted(set(tokens), key=len, reverse=True)
    return re.compile("|".join(re.escape(t) for t in alts))


def _build_plan(tokenizer):
    """Return (backend, specials_added, pattern, normalized_pattern, intra)
    or None."""
    try:
        from transformers import PreTrainedTokenizerBase
    except ImportError:
        return None
    backend = getattr(tokenizer, "_tokenizer", None)
    if not getattr(tokenizer, "is_fast", False) or backend is None:
        return None
    if not hasattr(backend, "encode_batch") or not hasattr(backend, "to_str"):
        return None
    # Only the stock HF fast path: encode -> _encode_plus -> backend.encode_batch.
    if type(tokenizer).encode is not PreTrainedTokenizerBase.encode:
        return None
    if "encode" in vars(tokenizer) or "_encode_plus" in vars(tokenizer):
        return None
    enc_plus = type(tokenizer)._encode_plus
    if enc_plus.__module__ != "transformers.tokenization_utils_tokenizers":
        return None
    if getattr(tokenizer, "split_special_tokens", False):
        return None
    try:
        cfg = json.loads(backend.to_str())
    except Exception:
        return None
    if not _pre_tokenizer_safe(cfg.get("pre_tokenizer")):
        return None
    if not _post_processor_safe(cfg.get("post_processor")):
        return None
    added = backend.get_added_tokens_decoder().values()
    if any(t.lstrip or t.rstrip or t.single_word for t in added):
        return None
    raw = [t.content for t in added if not t.normalized and t.content]
    normed = [t.content for t in added if t.normalized and t.content]
    pattern = _alternation(raw)
    # Normalized added tokens are matched on normalized text in a second pass.
    # Without a normalizer that text is the original, so their ends are cut
    # points too; with one, only the first-pass (raw) tokens are used.
    npattern = _alternation(normed) if backend.normalizer is None else None
    intra = _INTRA_CUT if _intra_cut_safe(cfg) else None
    if pattern is None and npattern is None and intra is None:
        return None
    pp = backend.post_processor
    specials_added = pp.num_special_tokens_to_add(False) if pp is not None else 0
    return backend, specials_added, pattern, npattern, intra


def _plan_for(tokenizer):
    try:
        return _plans[tokenizer]
    except KeyError:
        pass
    except TypeError:
        return _build_plan(tokenizer)
    plan = _build_plan(tokenizer)
    _plans[tokenizer] = plan
    return plan


def _added_spans(text, pattern, npattern):
    """(start, end) of the backend's added-token matches (first pass, then
    second pass inside the gaps), in ascending order."""
    if pattern is None:
        if npattern is None:
            return []
        return [m.span() for m in npattern.finditer(text)]
    spans, pos = [], 0
    for m in pattern.finditer(text):
        if npattern is not None:
            spans.extend(m2.span() for m2 in npattern.finditer(text, pos, m.start()))
        spans.append(m.span())
        pos = m.end()
    if npattern is not None:
        spans.extend(m2.span() for m2 in npattern.finditer(text, pos))
    return spans


def split_prompt(text, pattern, npattern, intra=None, max_chunks=_MAX_CHUNKS):
    """Split text into at most ~max_chunks pieces at added-token ends and, if
    intra is given, at its matches strictly inside the gaps between them."""
    n = len(text)
    target = max(_MIN_CHUNK_CHARS, -(-n // max_chunks))
    chunks, start, pos = [], 0, 0
    for s, e in _added_spans(text, pattern, npattern) + [(n, n)]:
        # Gap [pos, s): both characters around an intra cut must lie in it.
        while intra is not None:
            m = intra.search(text, max(start + target, pos + 1), s)
            if m is None:
                break
            chunks.append(text[start : m.start()])
            start = m.start()
        if e - start >= target and e < n:
            chunks.append(text[start:e])
            start = e
        pos = e
    chunks.append(text[start:])
    return chunks


def parallel_prompt_encode(tokenizer, text, encode_kwargs=None):
    """Drop-in for ``tokenizer.encode(text, **encode_kwargs)``."""
    global _parallel_ok, _parallel_pid, _thread_pool, _thread_slot
    pid = os.getpid()
    if pid != _parallel_pid:
        _parallel_pid = pid
        _parallel_ok = None
        _thread_pool, _thread_slot = None, threading.Lock()
    encode_kwargs = encode_kwargs or {}
    if (
        _parallel_ok is False
        or not envs.SGLANG_PARALLEL_PROMPT_ENCODE.get()
        or not isinstance(text, str)
        or len(text) < envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        or set(encode_kwargs) - {"add_special_tokens"}
    ):
        return tokenizer.encode(text, **encode_kwargs)
    plan = _plan_for(tokenizer)
    if plan is None:
        return tokenizer.encode(text, **encode_kwargs)
    backend, specials_added, pattern, npattern, intra = plan
    if encode_kwargs.get("add_special_tokens", True) and specials_added:
        return tokenizer.encode(text, **encode_kwargs)
    if (
        backend.truncation is not None
        or backend.padding is not None
        or backend.encode_special_tokens
    ):
        return tokenizer.encode(text, **encode_kwargs)
    if os.environ.get("TOKENIZERS_PARALLELISM") == "false":
        return _encode_in_threads(
            tokenizer, text, encode_kwargs, backend, (pattern, npattern, intra)
        )
    chunks = split_prompt(text, pattern, npattern, intra)
    if len(chunks) < 2:
        return tokenizer.encode(text, **encode_kwargs)

    check = _parallel_ok is None
    if check:
        w0, c0 = time.perf_counter(), time.process_time()
    encodings = backend.encode_batch(chunks, add_special_tokens=False)
    if check:
        wall, cpu = time.perf_counter() - w0, time.process_time() - c0
        # Rayon worker CPU adds up well beyond wall time. Serial stays near 1.0;
        # 1.5 leaves headroom for scheduler and measurement noise.
        _parallel_ok = not (wall > 0.005 and cpu < 1.5 * wall)
        if not _parallel_ok:
            logger.warning(
                "parallel_prompt_encode: tokenizers encode_batch runs serially in "
                "this process (TOKENIZERS_PARALLELISM off or process forked after "
                "tokenizers used its pool); using the original encode."
            )
    return list(chain.from_iterable(e.ids for e in encodings))


def _cuts_at(token, added_tokens):
    """Whether encoding the whole prompt matches ``token`` wherever a renderer
    put it, whatever text surrounds it: no added token contains it, and none
    can begin in the text before it and end inside it."""
    prefixes = tuple(token[:i] for i in range(1, len(token) + 1))
    return not any(
        (other != token and token in other) or other[1:].endswith(prefixes)
        for other in added_tokens
    )


class _SegmentEncoder:
    def __init__(self, plan):
        (
            self.backend,
            self.specials_added,
            self.pattern,
            self.npattern,
            self.intra,
        ) = plan
        added = self.backend.get_added_tokens_decoder()
        self.added_tokens = [t.content for t in added.values() if t.content]
        self.raw_ids = {
            t.content: i for i, t in added.items() if t.content and not t.normalized
        }
        self.max_cut_len = max(map(len, self.raw_ids), default=0)
        self.cuts = {}
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.cached_tokens = 0

    def cut_id(self, segment):
        token_id = self.raw_ids.get(segment)
        if token_id is None:
            return None
        cuts = self.cuts.get(segment)
        if cuts is None:
            cuts = self.cuts[segment] = _cuts_at(segment, self.added_tokens)
        return token_id if cuts else None

    def encode(self, segments):
        layout, run = [], []
        for segment in segments:
            if len(segment) <= self.max_cut_len:
                token_id = self.cut_id(segment)
                if token_id is not None:
                    if run:
                        layout.append("".join(run))
                        run = []
                    layout.append(token_id)
                    continue
            if segment:
                run.append(segment)
        if run:
            layout.append("".join(run))

        texts = [item for item in layout if isinstance(item, str)]
        known = {}
        with self.lock:
            for text in texts:
                ids = self.cache.get(text)
                if ids is not None:
                    self.cache.move_to_end(text)
                    known[text] = ids
        missing = list(dict.fromkeys(text for text in texts if text not in known))
        if missing:
            known.update(self._encode(missing))

        ids = []
        for item in layout:
            if isinstance(item, str):
                ids.extend(known[item])
            else:
                ids.append(item)
        return ids

    def _encode(self, texts):
        min_chars = envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        chunks, counts = [], []
        for text in texts:
            pieces = (
                split_prompt(text, self.pattern, self.npattern, self.intra)
                if len(text) >= min_chars
                else [text]
            )
            chunks.extend(pieces)
            counts.append(len(pieces))
        encodings = self.backend.encode_batch(chunks, add_special_tokens=False)
        encoded, start = {}, 0
        for text, count in zip(texts, counts):
            encoded[text] = tuple(
                chain.from_iterable(e.ids for e in encodings[start : start + count])
            )
            start += count

        with self.lock:
            for text, ids in encoded.items():
                if (
                    text not in self.cache
                    and len(ids) <= _SEGMENT_CACHE_MAX_ENTRY_TOKENS
                ):
                    self.cache[text] = ids
                    self.cached_tokens += len(ids)
            while self.cached_tokens > _SEGMENT_CACHE_MAX_TOKENS:
                self.cached_tokens -= len(self.cache.popitem(last=False)[1])
        return encoded


def _segment_encoder_for(tokenizer):
    try:
        return _segment_encoders[tokenizer]
    except KeyError:
        pass
    except TypeError:
        return None
    plan = _plan_for(tokenizer)
    encoder = None if plan is None else _SegmentEncoder(plan)
    _segment_encoders[tokenizer] = encoder
    return encoder


def encode_prompt_segments(tokenizer, segments, encode_kwargs=None):
    """Drop-in for ``parallel_prompt_encode(tokenizer, "".join(segments),
    encode_kwargs)``."""
    encode_kwargs = encode_kwargs or {}
    encoder = None
    if envs.SGLANG_PARALLEL_PROMPT_ENCODE.get() and not (
        set(encode_kwargs) - {"add_special_tokens"}
    ):
        encoder = _segment_encoder_for(tokenizer)
    if (
        encoder is None
        or (encode_kwargs.get("add_special_tokens", True) and encoder.specials_added)
        or encoder.backend.truncation is not None
        or encoder.backend.padding is not None
        or encoder.backend.encode_special_tokens
    ):
        return parallel_prompt_encode(tokenizer, "".join(segments), encode_kwargs)
    return encoder.encode(segments)


def common_prefix_len(a: str, b: str) -> int:
    """len(os.path.commonprefix([a, b])), comparing doubling blocks."""
    n = min(len(a), len(b))
    if a.startswith(b) or b.startswith(a):
        return n
    lo, step = 0, 4096
    while lo < n:
        hi = min(lo + step, n)
        if a[lo:hi] != b[lo:hi]:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if a[lo:mid] == b[lo:mid]:
                    lo = mid
                else:
                    hi = mid
            return lo
        lo, step = hi, step * 2
    return n


def trie_regex(words: List[str]) -> str:
    """Trie regex matching any of ``words``, none a prefix of another."""
    trie: dict = {}
    for word in words:
        node = trie
        for ch in word:
            node = node.setdefault(ch, {})

    def emit(node):
        alts = [re.escape(ch) + emit(child) for ch, child in node.items()]
        if len(alts) < 2:
            return alts[0] if alts else ""
        return "(?:" + "|".join(alts) + ")"

    return emit(trie)


class _Entry(NamedTuple):
    text: str
    ids: array
    ends_char: array  # Char offsets just past each added token.
    ends_tok: array  # Token indices just past each added token.


_EMPTY = _Entry("", array("q"), array("i"), array("i"))


class PrefixEncodeCache:
    """Encodes from the last added token shared with a recent prompt (none nested)."""

    capacity = 128
    max_tokens = 1 << 24
    min_chars = 4096

    def __init__(self, tokenizer: Any, encode_kwargs: Dict[str, Any]):
        self.tokenizer = tokenizer
        self.encode_kwargs = encode_kwargs
        # Keyed by id(), least recently used first.
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._tokens = 0
        self._lock = threading.Lock()
        reason = self._check_tokenizer()
        self.enabled = reason is None
        if not self.enabled:
            logger.info("Incremental chat prompt encoding is off: %s", reason)

    def _encode(self, text):
        return parallel_prompt_encode(self.tokenizer, text, self.encode_kwargs)

    def _check_tokenizer(self) -> Optional[str]:
        plan = _plan_for(self.tokenizer)
        # _plan_for vets the rest (see module docstring).
        if plan is None:
            return "not a stock HF fast tokenizer"
        backend = plan[0]
        if backend.normalizer is not None:
            return "a normalizer"
        if getattr(backend.model, "dropout", None):
            return "BPE dropout"
        added = dict(sorted(backend.get_added_tokens_decoder().items()))
        if not added:
            return "no added tokens"
        toks = added.values()
        if any(t.normalized for t in toks):
            return "a normalized added token"
        contents = [t.content for t in toks]
        ordered = sorted(contents)
        source = trie_regex(contents)
        # With no prefixes, a token containing another has a second match in it.
        lookahead = re.compile(f"(?={source})")
        if (
            not ordered[0]
            or any(b.startswith(a) for a, b in zip(ordered, ordered[1:]))
            or any(len(lookahead.findall(c)) != 1 for c in contents)
        ):
            return "an added token is a substring of another"
        if self._encode(""):  # e.g. a BOS added by the post-processor.
            return 'encode("") yields tokens'
        self._pattern = re.compile(source)
        self._added_ids = frozenset(added)
        return None

    def encode(self, text: str, encode_kwargs: Dict[str, Any]) -> array:
        """``tokenizer.encode(text, **encode_kwargs)``, reusing a cached prefix."""
        if not (
            self.enabled
            and encode_kwargs == self.encode_kwargs
            and len(text) >= self.min_chars
        ):
            return array(
                "q", parallel_prompt_encode(self.tokenizer, text, encode_kwargs)
            )
        best, best_len = _EMPTY, 0
        with self._lock:
            for entry in reversed(self._entries.values()):
                et = entry.text
                if (
                    best_len < min(len(et), len(text))
                    and et[best_len] == text[best_len]
                ):
                    n = common_prefix_len(et, text)
                    if n > best_len:
                        best, best_len = entry, n
        k = bisect.bisect_right(best.ends_char, best_len)
        b, j = (best.ends_char[k - 1], best.ends_tok[k - 1]) if k else (0, 0)
        suffix_ids = self._encode(text[b:])
        entry = _Entry(text, best.ids[:j], best.ends_char[:k], best.ends_tok[:k])
        entry.ids.extend(suffix_ids)
        ids = entry.ids[:]  # The caller may truncate its ids in place.
        entry.ends_char.extend(m.end() for m in self._pattern.finditer(text, b))
        added = self._added_ids
        entry.ends_tok.extend(j + i + 1 for i, t in enumerate(suffix_ids) if t in added)
        # Plain text encoded to an added-token id would misalign the two lists.
        if len(entry.ends_char) != len(entry.ends_tok):
            return ids
        with self._lock:
            if k and id(best) in self._entries:
                if k == len(best.ends_char):
                    # Entry holds all of best that a later prompt could reuse.
                    self._tokens -= len(self._entries.pop(id(best)).ids)
                else:
                    self._entries.move_to_end(id(best))
            self._entries[id(entry)] = entry
            self._tokens += len(entry.ids)
            while len(self._entries) > self.capacity or self._tokens > self.max_tokens:
                self._tokens -= len(self._entries.popitem(last=False)[1].ids)
        return ids
