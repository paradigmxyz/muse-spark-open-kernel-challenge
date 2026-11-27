r"""Exact prefix reuse when tokenizing prompts that extend earlier prompts.

Multi-turn clients resend the whole conversation every turn, so the prompt of
turn k+1 repeats the prompt of turn k almost entirely, and on long contexts the
full re-encode dominates the CPU time of the request path. This cache returns
ids identical to ``tokenizer.encode(text, add_special_tokens=...)`` while
encoding only the part of ``text`` that no earlier prompt had.

Why it is exact. A HF fast tokenizer first splits its input at added-token
matches (Aho-Corasick, leftmost-longest, on the raw text), then normalizes,
pre-tokenizes and runs the model on each piece in between, one piece at a
time; the post-processor only wraps special tokens around the result. Let
``core`` be that encode without the post-processor's specials. If ``p`` is the
end of a match in the backend's match set for ``T`` (a "cut"), the matching of
``T[:p]`` and of ``T[p:]`` reproduces the matching of ``T`` on either side, so

    core(T) == core(T[:p]) + core(T[p:]).

The cache keeps, per encoded prompt, its core ids and the id count at its cuts.
For a new prompt it finds the cuts of the new text itself, looks up the deepest
cut that a cached prompt also has, with the same ordinal and the same text
before it (checked by comparing the strings, not only their hashes), reuses
the ids up to there and encodes only the rest. A cut is never transferred from
one text to another: it must be a cut of both, and below a common cut the two
texts have the same cuts because they have the same matching.

Tokenizers outside that argument are refused by :func:`build_plan`: slow or
wrapped tokenizers, added tokens with lstrip / rstrip / single_word,
pre-tokenizers that treat the first piece of a sequence differently
(Metaspace), BPE dropout, post-processors that may rewrite ids,
``split_special_tokens``; truncation, padding or ``encode_special_tokens`` left
on the backend, or an added vocabulary that changed, are checked per call. The
plan is also checked against the tokenizer's own ``encode`` and ``__call__`` on
probe texts when it is built. Every refusal returns None, and the caller runs
its original encode.

Per process and per tokenizer, LRU-bounded by bytes, thread-safe. A prompt that
extends a cached one replaces it in the index, so a conversation holds one
entry. Gated by SGLANG_TOKENIZE_PREFIX_CACHE_MB (0 turns it off) and
SGLANG_TOKENIZE_PREFIX_CACHE_MIN_CHARS.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import sys
import threading
import weakref
from array import array
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Cut-to-cut segments are merged into chunks of at least this many characters
# before encoding, and only chunk ends are remembered as reuse points. The last
# cut of a prompt always ends a chunk: that is where the next turn diverges.
_MIN_CHUNK_CHARS = 1024

# Approximate bookkeeping bytes per remembered cut (index slot, key tuple and
# array cells) and per entry, charged against the byte budget.
_BYTES_PER_CUT = 160
_BYTES_PER_ENTRY = 512

# Pre-tokenizers that act on each piece independently of its position in the
# sequence. Metaspace (prepend_scheme="first") and anything unknown are not.
_SAFE_PRE_TOKENIZERS = frozenset(
    {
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
)
_ID_PRESERVING_POST_PROCESSORS = frozenset(
    {"BertProcessing", "ByteLevel", "RobertaProcessing"}
)
# The stock fast-tokenizer encode: __call__ / encode on PreTrainedTokenizerBase,
# _encode_plus / _batch_encode_plus in the backend module (v5 and v4 names).
_BASE_METHODS = ("__call__", "_call_one", "encode", "encode_plus", "batch_encode_plus")
_BACKEND_METHODS = ("_encode_plus", "_batch_encode_plus")
_STOCK_BACKEND_MODULES = frozenset(
    {
        "transformers.tokenization_utils_tokenizers",
        "transformers.tokenization_utils_fast",
    }
)


def _pre_tokenizer_safe(cfg) -> bool:
    if cfg is None:
        return True
    if cfg.get("type") == "Sequence":
        return all(_pre_tokenizer_safe(c) for c in cfg.get("pretokenizers") or [])
    return cfg.get("type") in _SAFE_PRE_TOKENIZERS


def _template_post_processor_safe(cfg) -> bool:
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


def _post_processor_safe(cfg) -> bool:
    if cfg is None:
        return True
    processor_type = cfg.get("type")
    if processor_type == "Sequence":
        return all(_post_processor_safe(c) for c in cfg.get("processors") or [])
    if processor_type == "TemplateProcessing":
        return _template_post_processor_safe(cfg)
    return processor_type in _ID_PRESERVING_POST_PROCESSORS


def _literal_matcher(tokens: Sequence[str]) -> Optional[re.Pattern]:
    """A regex whose ``finditer`` yields the leftmost-longest non-overlapping
    matches of ``tokens``, i.e. the backend's added-token matches.

    Built as a character trie, so a match attempt costs the token length rather
    than one try per added token (checkpoints reserve thousands of them).
    Siblings start with distinct characters and a terminal node makes its
    continuation a greedy optional group, so the longest token wins.
    """
    tokens = sorted({t for t in tokens if t})
    if not tokens:
        return None
    trie: Dict[Any, Any] = {}
    for token in tokens:
        node = trie
        for ch in token:
            node = node.setdefault(ch, {})
        node[None] = None  # end of a token; None never collides with a char

    def emit(node) -> str:
        branches = []
        for ch in sorted(k for k in node if k is not None):
            run, child = [ch], node[ch]
            while None not in child and len(child) == 1:
                ((nxt, child),) = child.items()
                run.append(nxt)
            branches.append(re.escape("".join(run)) + emit(child))
        if not branches:
            return ""
        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        return "(?:" + body + ")?" if None in node else body

    try:
        return re.compile(emit(trie))
    except (RecursionError, OverflowError, re.error):
        # Longest first: leftmost-first alternation is then leftmost-longest.
        alts = sorted(tokens, key=len, reverse=True)
        return re.compile("|".join(re.escape(t) for t in alts))


def _find_cuts(text: str, raw, norm) -> List[int]:
    """Ends of the backend's added-token matches in ``text``, ascending: raw
    (non-normalized) tokens on the whole text, then normalized ones inside the
    gaps (only used without a normalizer, where those gaps are the raw text)."""
    if raw is None:
        return [m.end() for m in norm.finditer(text)]
    if norm is None:
        return [m.end() for m in raw.finditer(text)]
    cuts, pos = [], 0
    for m in raw.finditer(text):
        cuts.extend(n.end() for n in norm.finditer(text, pos, m.start()))
        cuts.append(m.end())
        pos = m.end()
    cuts.extend(n.end() for n in norm.finditer(text, pos))
    return cuts


def _chain_keys(text: str, cuts: Sequence[int]) -> List[int]:
    """keys[i] identifies text[:cuts[i]] together with its cut layout."""
    keys, key, prev = [], 0, 0
    for cut in cuts:
        key = hash((key, text[prev:cut]))
        keys.append(key)
        prev = cut
    return keys


def _split_specials(full: List[int], core: List[int]):
    """All (prefix, suffix) with ``full == prefix + core + suffix``."""
    n, m = len(full), len(core)
    return {
        (tuple(full[:k]), tuple(full[k + m :]))
        for k in range(n - m + 1)
        if full[k : k + m] == core
    }


@dataclasses.dataclass(frozen=True)
class TokenizePlan:
    """What the cache needs to know about one tokenizer; see :func:`build_plan`."""

    backend: Any
    raw_matcher: Optional[re.Pattern]
    norm_matcher: Optional[re.Pattern]
    vocab_size: int
    # Specials the post-processor wraps around the core ids when asked to add
    # them. None: not established, so add_special_tokens=True is not served.
    prefix_ids: Optional[Tuple[int, ...]] = None
    suffix_ids: Optional[Tuple[int, ...]] = None

    def cuts(self, text: str) -> List[int]:
        return _find_cuts(text, self.raw_matcher, self.norm_matcher)

    def backend_state_ok(self) -> bool:
        backend = self.backend
        return (
            backend.truncation is None
            and backend.padding is None
            and not getattr(backend, "encode_special_tokens", False)
            and backend.get_vocab_size(with_added_tokens=True) == self.vocab_size
        )

    def encode_core(self, text: str) -> List[int]:
        """Core ids of ``text`` encoded piece by piece at every cut."""
        pieces, prev = [], 0
        for cut in self.cuts(text):
            pieces.append(text[prev:cut])
            prev = cut
        if prev < len(text) or not pieces:
            pieces.append(text[prev:])
        encodings = self.backend.encode_batch(pieces, add_special_tokens=False)
        return [i for e in encodings for i in e.ids]


def _probe_texts(tokens: Sequence[str]) -> List[str]:
    picks = sorted(tokens, key=lambda t: (len(t), t))[:6]
    words = ["Hello world", " it's 12345 ", "\n\n  x\t", "é中\U0001f642 ", "a"]
    texts = []
    for shift in range(2):
        parts = []
        for i, word in enumerate(words):
            parts.append(word)
            parts.append(picks[(i + shift) % len(picks)])
        texts.append("".join(parts[shift:]))
    return texts


def build_plan(tokenizer) -> Optional[TokenizePlan]:
    """The plan for ``tokenizer``, or None if the cache must not serve it."""
    try:
        return _build_plan(tokenizer)
    except Exception as e:  # never let the cache break tokenizer loading
        logger.debug("tokenize prefix cache: no plan (%r)", e)
        return None


def _build_plan(tokenizer) -> Optional[TokenizePlan]:
    try:
        from transformers import PreTrainedTokenizerBase
    except ImportError:
        return None
    backend = getattr(tokenizer, "_tokenizer", None)
    if not getattr(tokenizer, "is_fast", False) or backend is None:
        return None
    for name in ("encode_batch", "to_str", "get_added_tokens_decoder"):
        if not hasattr(backend, name):
            return None
    cls, own = type(tokenizer), vars(tokenizer)
    for name in _BASE_METHODS:
        base = getattr(PreTrainedTokenizerBase, name, None)
        if name in own or (base is not None and getattr(cls, name, None) is not base):
            return None
    for name in _BACKEND_METHODS:
        fn = getattr(cls, name, None)
        if name in own or (
            fn is not None
            and getattr(fn, "__module__", None) not in _STOCK_BACKEND_MODULES
        ):
            return None
    if getattr(tokenizer, "split_special_tokens", False):
        return None
    cfg = json.loads(backend.to_str())
    if not _pre_tokenizer_safe(cfg.get("pre_tokenizer")):
        return None
    if not _post_processor_safe(cfg.get("post_processor")):
        return None
    if (cfg.get("model") or {}).get("dropout") is not None:
        return None  # BPE dropout: even the full encode is not deterministic
    added = list(backend.get_added_tokens_decoder().values())
    if any(t.lstrip or t.rstrip or t.single_word for t in added):
        return None
    raw = [t.content for t in added if not t.normalized and t.content]
    normed = [t.content for t in added if t.normalized and t.content]
    raw_matcher = _literal_matcher(raw)
    # Normalized added tokens are matched on normalized text; only without a
    # normalizer is that the raw text, so only then are their ends cuts too.
    norm_matcher = _literal_matcher(normed) if backend.normalizer is None else None
    if raw_matcher is None and norm_matcher is None:
        return None
    plan = TokenizePlan(
        backend=backend,
        raw_matcher=raw_matcher,
        norm_matcher=norm_matcher,
        vocab_size=backend.get_vocab_size(with_added_tokens=True),
    )
    # Pin the plan to what the tokenizer itself returns on probe texts, and
    # learn the specials the post-processor adds around the core ids.
    splits = None
    for probe in _probe_texts(raw + normed):
        core = list(tokenizer.encode(probe, add_special_tokens=False))
        if plan.encode_core(probe) != core:
            return None
        full = list(tokenizer.encode(probe))
        if list(tokenizer([probe])["input_ids"][0]) != full:
            return None
        found = _split_specials(full, core)
        splits = found if splits is None else splits & found
    if len(splits) == 1:
        ((prefix, suffix),) = splits
        plan = dataclasses.replace(plan, prefix_ids=prefix, suffix_ids=suffix)
    return plan


class _Entry:
    """One encoded prompt. Immutable once inserted, so readers need no lock."""

    __slots__ = (
        "text",
        "ids",
        "cut_pos",
        "cut_ord",
        "cut_tok",
        "cut_key",
        "nbytes",
        "live",
        "serial",
    )

    def __init__(self, text, ids, cut_pos, cut_ord, cut_tok, cut_key):
        self.text = text
        self.ids = ids  # core ids, array("I")
        # Remembered cuts: char position, ordinal among all cuts of the text,
        # core ids before it, and chain key.
        self.cut_pos = cut_pos
        self.cut_ord = cut_ord
        self.cut_tok = cut_tok
        self.cut_key = cut_key
        self.nbytes = (
            sys.getsizeof(text)
            + ids.itemsize * len(ids)
            + _BYTES_PER_CUT * len(cut_pos)
            + _BYTES_PER_ENTRY
        )
        self.live = 0  # index slots pointing here
        self.serial = 0


class TokenizePrefixCache:
    """Prefix-reusing ``encode`` for one tokenizer; see the module docstring."""

    def __init__(self, plan: TokenizePlan, max_bytes: int, min_chars: int = 0):
        self.plan = plan
        self.max_bytes = max_bytes
        self.min_chars = min_chars
        self._lock = threading.Lock()
        self._index: Dict[int, Tuple[_Entry, int]] = {}
        self._by_text: Dict[str, _Entry] = {}
        self._lru: "OrderedDict[int, _Entry]" = OrderedDict()
        self._bytes = 0
        self._serial = 0
        self.stats = dict.fromkeys(
            (
                "exact_hits",
                "prefix_hits",
                "misses",
                "reused_tokens",
                "encoded_chars",
                "evictions",
            ),
            0,
        )

    def __len__(self) -> int:
        return len(self._lru)

    @property
    def nbytes(self) -> int:
        return self._bytes

    def clear(self) -> None:
        with self._lock:
            self._index.clear()
            self._by_text.clear()
            self._lru.clear()
            self._bytes = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> Optional[List[int]]:
        """``tokenizer.encode(text, add_special_tokens=...)``, or None if this
        call is not served (the caller then runs its own encode)."""
        plan = self.plan
        if len(text) < self.min_chars or not plan.backend_state_ok():
            return None
        prefix = suffix = ()
        if add_special_tokens:
            if plan.prefix_ids is None:
                return None
            prefix, suffix = plan.prefix_ids, plan.suffix_ids
        ids = self._core_ids(text).tolist()
        if prefix:
            ids[:0] = prefix
        if suffix:
            ids.extend(suffix)
        return ids

    def _core_ids(self, text: str) -> array:
        with self._lock:
            entry = self._by_text.get(text)
            if entry is not None:
                self._touch(entry)
                self.stats["exact_hits"] += 1
                return entry.ids

        cuts = self.plan.cuts(text)
        keys = _chain_keys(text, cuts)
        base, k, j = None, -1, -1
        with self._lock:
            for jj in range(len(cuts) - 1, -1, -1):
                hit = self._index.get(keys[jj])
                if hit is None:
                    continue
                cand, kk = hit
                if cand.cut_pos[kk] == cuts[jj] and cand.cut_ord[kk] == jj:
                    base, k, j = cand, kk, jj
                    self._touch(cand)
                    break
        # The key only finds the candidate; the strings decide.
        if base is not None and not base.text.startswith(text[: cuts[j]]):
            base, k, j = None, -1, -1

        entry = self._build_entry(text, cuts, keys, base, k, j)
        with self._lock:
            if base is None:
                self.stats["misses"] += 1
            else:
                self.stats["prefix_hits"] += 1
                self.stats["reused_tokens"] += base.cut_tok[k]
            self.stats["encoded_chars"] += len(text) - (cuts[j] if base else 0)
            self._insert(entry)
        return entry.ids

    def _build_entry(self, text, cuts, keys, base, k, j) -> _Entry:
        if base is None:
            ids = array("I")
            cut_pos, cut_ord, cut_tok, cut_key = (array("q") for _ in range(4))
            start, first = 0, 0
        else:
            ids = base.ids[: base.cut_tok[k]]
            cut_pos = base.cut_pos[: k + 1]
            cut_ord = base.cut_ord[: k + 1]
            cut_tok = base.cut_tok[: k + 1]
            cut_key = base.cut_key[: k + 1]
            start, first = cuts[j], j + 1

        chunks, ends, chunk_start, last = [], [], start, len(cuts) - 1
        for o in range(first, len(cuts)):
            if cuts[o] - chunk_start >= _MIN_CHUNK_CHARS or o == last:
                chunks.append(text[chunk_start : cuts[o]])
                ends.append(o)
                chunk_start = cuts[o]
        tail = text[chunk_start:]
        if tail:
            chunks.append(tail)
        encodings = (
            self.plan.backend.encode_batch(chunks, add_special_tokens=False)
            if chunks
            else []
        )
        for encoding, o in zip(encodings, ends):
            ids.extend(encoding.ids)
            cut_pos.append(cuts[o])
            cut_ord.append(o)
            cut_tok.append(len(ids))
            cut_key.append(keys[o])
        if tail:
            ids.extend(encodings[-1].ids)
        return _Entry(text, ids, cut_pos, cut_ord, cut_tok, cut_key)

    # The methods below run under self._lock.

    def _touch(self, entry: _Entry) -> None:
        if entry.serial in self._lru:
            self._lru.move_to_end(entry.serial)

    def _insert(self, entry: _Entry) -> None:
        if entry.nbytes > self.max_bytes:
            return
        self._serial += 1
        entry.serial = self._serial
        self._lru[entry.serial] = entry
        self._bytes += entry.nbytes
        index = self._index
        for kk, key in enumerate(entry.cut_key):
            old = index.get(key)
            if old is not None and old[0] is not entry:
                self._release(old[0])
            index[key] = (entry, kk)
            entry.live += 1
        same = self._by_text.get(entry.text)
        if same is not None and same is not entry:
            self._drop(same)
        self._by_text[entry.text] = entry
        while self._bytes > self.max_bytes and self._lru:
            _, victim = self._lru.popitem(last=False)
            self._bytes -= victim.nbytes
            self._unlink(victim)
            self.stats["evictions"] += 1

    def _release(self, entry: _Entry) -> None:
        """A newer prompt took one of ``entry``'s index slots (it has the same
        prefix there); once it holds none, nothing can find it."""
        entry.live -= 1
        if entry.live <= 0:
            self._drop(entry)

    def _drop(self, entry: _Entry) -> None:
        if self._lru.pop(entry.serial, None) is None:
            return
        self._bytes -= entry.nbytes
        self._unlink(entry)

    def _unlink(self, entry: _Entry) -> None:
        if self._by_text.get(entry.text) is entry:
            del self._by_text[entry.text]
        if entry.live > 0:
            index = self._index
            for key in entry.cut_key:
                slot = index.get(key)
                if slot is not None and slot[0] is entry:
                    del index[key]
            entry.live = 0


_caches: "weakref.WeakKeyDictionary[Any, Optional[TokenizePrefixCache]]" = (
    weakref.WeakKeyDictionary()
)
_caches_lock = threading.Lock()


def get_tokenize_prefix_cache(tokenizer) -> Optional[TokenizePrefixCache]:
    """The process-wide cache for ``tokenizer``; None if disabled or unsupported."""
    if tokenizer is None:
        return None
    try:
        return _caches[tokenizer]
    except KeyError:
        pass
    except TypeError:  # not weak-referenceable
        return None
    from sglang.srt.environ import envs

    cache = None
    budget_mb = envs.SGLANG_TOKENIZE_PREFIX_CACHE_MB.get()
    if budget_mb > 0:
        plan = build_plan(tokenizer)
        if plan is not None:
            cache = TokenizePrefixCache(
                plan,
                max_bytes=budget_mb << 20,
                min_chars=envs.SGLANG_TOKENIZE_PREFIX_CACHE_MIN_CHARS.get(),
            )
            logger.info(
                "Tokenize prefix cache enabled for %s (%d MiB, add_special_tokens=%s)",
                type(tokenizer).__name__,
                budget_mb,
                "served" if plan.prefix_ids is not None else "not served",
            )
        else:
            logger.info(
                "Tokenize prefix cache unavailable for %s; using the plain encode",
                type(tokenizer).__name__,
            )
    with _caches_lock:
        return _caches.setdefault(tokenizer, cache)


def prefix_cached_encode(tokenizer, text, encode_kwargs=None) -> Optional[List[int]]:
    """``tokenizer.encode(text, **encode_kwargs)`` through the prefix cache, or
    None when the cache does not serve this call."""
    if not isinstance(text, str) or (
        encode_kwargs and set(encode_kwargs) - {"add_special_tokens"}
    ):
        return None
    cache = get_tokenize_prefix_cache(tokenizer)
    if cache is None:
        return None
    add_special_tokens = (encode_kwargs or {}).get("add_special_tokens", True)
    try:
        return cache.encode(text, add_special_tokens=bool(add_special_tokens))
    except Exception:
        logger.exception("Tokenize prefix cache failed; disabling it")
        with _caches_lock:
            _caches[tokenizer] = None
        return None
