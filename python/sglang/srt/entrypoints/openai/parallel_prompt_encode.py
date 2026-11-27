r"""Encode a long rendered chat prompt in parallel with ids identical to
``tokenizer.encode(text, **encode_kwargs)``.

A HF fast tokenizer first splits the text at added tokens and runs the
normalizer, pre-tokenizer and model on each piece in between independently.
Cutting the text right after an added-token match therefore cannot change the
ids, so the pieces go through the backend's ``encode_batch``, which runs on the
tokenizers (rayon) thread pool.

The ids of each chunk are cached per tokenizer. Chunks are cut at a fixed size,
so prompts that share a prefix, like successive turns of a conversation, share
their leading chunks and a new turn only encodes the text after them, also
where the pool is off (TOKENIZERS_PARALLELISM=false in a multimodal server).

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
encode: slow or wrapped tokenizers, specials other than a fixed wrap (a BOS),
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

import json
import logging
import re
import threading
import weakref
from array import array
from collections import OrderedDict
from itertools import chain

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Adjacent pieces are merged up to this size; tiny inputs only add per-input
# overhead in encode_batch.
_MIN_CHUNK_CHARS = 2048
_MAX_CHUNKS = 64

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


def _trie_regex(tokens):
    """The alternation of ``tokens`` as a trie: a match attempt costs one
    token's length, not one try per token. A token's end is a greedy optional
    group, so the longest token that matches at a position wins."""
    trie = {}
    for token in set(tokens):
        node = trie
        for ch in token:
            node = node.setdefault(ch, {})
        node[None] = None  # a token ends here

    def pattern(node):
        branches = [
            re.escape(ch) + pattern(nxt) for ch, nxt in node.items() if ch is not None
        ]
        if not branches:
            return ""
        ends_here = None in node
        if len(branches) == 1 and not ends_here:
            return branches[0]
        group = "(?:" + "|".join(branches) + ")"
        return group + "?" if ends_here else group

    return pattern(trie)


def _alternation(tokens):
    if not tokens:
        return None
    try:
        return re.compile(_trie_regex(tokens))
    except (RecursionError, re.error):
        pass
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


def split_prompt(
    text, pattern, npattern, intra=None, max_chunks=_MAX_CHUNKS, target=None
):
    """Split text into at most ~max_chunks pieces at added-token ends and, if
    intra is given, at its matches strictly inside the gaps between them.

    With a fixed ``target`` a cut depends only on the text up to it (and the few
    characters a match looks ahead), so texts sharing a prefix are cut alike.
    """
    n = len(text)
    if target is None:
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


def _chunks_for(tokenizer, text, encode_kwargs):
    """(encoder, (prefix, suffix), chunks) where the ids of ``tokenizer.encode(
    text, **encode_kwargs)`` are prefix + the ids of each chunk + suffix, or
    None where that does not apply."""
    if (
        not envs.SGLANG_PARALLEL_PROMPT_ENCODE.get()
        or not isinstance(text, str)
        or len(text) < envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        or set(encode_kwargs) - {"add_special_tokens"}
    ):
        return None
    encoder = _segment_encoder_for(tokenizer)
    if encoder is None or encoder.backend_rewrites_ids():
        return None
    specials = encoder.specials_around(encode_kwargs)
    if specials is None:
        return None
    # Fixed-size cuts, so this prompt's leading chunks are an earlier turn's.
    chunks = split_prompt(
        text, encoder.pattern, encoder.npattern, encoder.intra, target=_MIN_CHUNK_CHARS
    )
    return (encoder, specials, chunks) if len(chunks) > 1 else None


def chunked_prompt_encode(tokenizer, text, encode_kwargs=None):
    """The ids of ``tokenizer.encode(text, **encode_kwargs)``, encoded chunk by
    chunk with cached chunks reused, or None where that path does not apply."""
    found = _chunks_for(tokenizer, text, encode_kwargs or {})
    return found and found[0].encode_chunks(found[2], *found[1])


def chunked_prompt_call(tokenizer, text):
    """``chunked_prompt_encode`` for callers of ``tokenizer([text])``: None
    unless that is the base class's call, which encodes as ``encode`` does."""
    from transformers import PreTrainedTokenizerBase

    if type(tokenizer).__call__ is not PreTrainedTokenizerBase.__call__:
        return None
    return chunked_prompt_encode(tokenizer, text)


def parallel_prompt_encode(tokenizer, text, encode_kwargs=None):
    """Drop-in for ``tokenizer.encode(text, **encode_kwargs)``."""
    ids = chunked_prompt_encode(tokenizer, text, encode_kwargs)
    if ids is None:
        return tokenizer.encode(text, **(encode_kwargs or {}))
    return ids


def _decode_joins_bytes(tokenizer):
    """Whether ``tokenizer.decode(ids)`` is the unmodified HF fast path over a
    ByteLevel decoder: the bytes of all tokens, decoded as UTF-8 in one go."""
    cls, decoder = type(tokenizer), type(tokenizer._tokenizer.decoder)
    return (
        (decoder.__module__, decoder.__name__) == ("tokenizers.decoders", "ByteLevel")
        and not getattr(tokenizer, "clean_up_tokenization_spaces", False)
        and not {"decode", "_decode"} & set(vars(tokenizer))
        and cls.decode.__module__ == "transformers.tokenization_utils_base"
        and cls._decode.__module__ == cls._encode_plus.__module__
    )


def decodes_to_itself(tokenizer, text, encode_kwargs=None):
    """Whether ``tokenizer.decode(tokenizer.encode(text, **encode_kwargs))`` is
    known to be ``text``, without that decode: it is when each chunk decodes to
    itself (checked once per cached chunk) and none holds U+FFFD, which bytes
    that are only valid across a chunk edge would have decoded to."""
    found = _chunks_for(tokenizer, text, encode_kwargs or {})
    if found is None or found[1] != ((), ()) or not _decode_joins_bytes(tokenizer):
        return False
    return found[0].round_trips(found[2])


def _cuts_at(token, added_tokens):
    """Whether encoding the whole prompt matches ``token`` wherever a renderer
    put it, whatever text surrounds it: no added token contains it, and none
    can begin in the text before it and end inside it."""
    prefixes = tuple(token[:i] for i in range(1, len(token) + 1))
    return not any(
        (other != token and token in other) or other[1:].endswith(prefixes)
        for other in added_tokens
    )


def _specials_wrap(backend):
    """The (prefix, suffix) ids the post-processor puts around one sequence,
    read off two probes that must agree; None when they are inconclusive."""
    wraps = set()
    for probe in ("a", "hello world"):
        raw = backend.encode(probe, add_special_tokens=False).ids
        full = backend.encode(probe, add_special_tokens=True).ids
        n = len(raw)
        cut = next(
            (i for i in range(len(full) - n + 1) if full[i : i + n] == raw), None
        )
        if not raw or cut is None:
            return None
        wraps.add((tuple(full[:cut]), tuple(full[cut + n :])))
    return wraps.pop() if len(wraps) == 1 else None


# Not read off the post-processor yet.
_UNREAD = object()


class _Ids(array):
    """The cached ids of a text; ``exact`` once known to decode back to it."""

    exact = False


class _SegmentEncoder:
    """Per-tokenizer LRU cache of text -> ids, for texts whose ids inside a
    prompt equal their own encode without specials: a run between cut tokens,
    or a chunk cut at the backend's own split points."""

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
        self.wrap = _UNREAD
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.cached_tokens = 0

    def backend_rewrites_ids(self):
        """Truncation, padding and encode_special_tokens live on the backend,
        not in the plan, so they are checked per call."""
        backend = self.backend
        return (
            backend.truncation is not None
            or backend.padding is not None
            or backend.encode_special_tokens
        )

    def specials_around(self, encode_kwargs):
        """(prefix, suffix) ids an encode with these kwargs puts around the
        text, or None when the post-processor's could not be read."""
        if not (encode_kwargs.get("add_special_tokens", True) and self.specials_added):
            return (), ()
        if self.wrap is _UNREAD:
            self.wrap = _specials_wrap(self.backend)
        return self.wrap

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
        known = self._lookup(texts)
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

    def encode_chunks(self, chunks, prefix=(), suffix=()):
        """Ids of ``prefix + encode("".join(chunks)) + suffix`` for chunks cut
        at the backend's split points; only uncached chunks are encoded."""
        known = self._lookup(chunks)
        missing = [chunk for chunk in dict.fromkeys(chunks) if chunk not in known]
        if missing:
            encodings = self.backend.encode_batch(missing, add_special_tokens=False)
            fresh = {chunk: e.ids for chunk, e in zip(missing, encodings)}
            self._store(fresh)
            known.update(fresh)
        ids = list(prefix)
        for chunk in chunks:
            ids.extend(known[chunk])
        ids.extend(suffix)
        return ids

    def round_trips(self, chunks):
        """Whether every chunk is cached with ids that decode back to it."""
        known = self._lookup(chunks)
        for chunk in chunks:
            ids = known.get(chunk)
            if ids is None:
                return False
            if not ids.exact:
                if "\ufffd" in chunk or self.backend.decode(list(ids), False) != chunk:
                    return False
                ids.exact = True
        return True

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
            encoded[text] = list(
                chain.from_iterable(e.ids for e in encodings[start : start + count])
            )
            start += count
        self._store(encoded)
        return encoded

    def _lookup(self, texts):
        known = {}
        with self.lock:
            for text in texts:
                ids = self.cache.get(text)
                if ids is not None:
                    self.cache.move_to_end(text)
                    known[text] = ids
        return known

    def _store(self, encoded):
        # Ids are kept as 4-byte arrays: a long conversation is ~100K of them.
        max_tokens = envs.SGLANG_PARALLEL_PROMPT_ENCODE_CACHE_TOKENS.get()
        with self.lock:
            for text, ids in encoded.items():
                if text not in self.cache and len(ids) <= max_tokens // 8:
                    self.cache[text] = _Ids("I", ids)
                    self.cached_tokens += len(ids)
            while self.cached_tokens > max_tokens:
                self.cached_tokens -= len(self.cache.popitem(last=False)[1])


def prepare_prompt_encode(tokenizer):
    """Build the tokenizer's plan now rather than on the first long prompt."""
    if envs.SGLANG_PARALLEL_PROMPT_ENCODE.get():
        _segment_encoder_for(tokenizer)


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
        or encoder.backend_rewrites_ids()
    ):
        return parallel_prompt_encode(tokenizer, "".join(segments), encode_kwargs)
    return encoder.encode(segments)
