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
encode: slow or wrapped tokenizers, post-processors that can rewrite sequence
ids, lstrip / rstrip / single_word added tokens, pre-tokenizers that treat the
first piece of a sequence differently (Metaspace), split_special_tokens, and
truncation or padding left enabled on the backend.

The text between cut points is cached per tokenizer, so text that recurs
across requests (the system prompt, the tool list, earlier turns) is encoded
once. ``parallel_prompt_encode`` cuts after every added-token match for the
cache; long misses are then cut further for ``encode_batch``.
``encode_prompt_segments`` serves renderers that hand over the prompt as
segments with their special tokens on their own. Those are the cut points, so
the prompt is not scanned and no length threshold applies.

Specials from a post-processor (``add_special_tokens``) are a fixed prefix and
suffix around the one sequence the safe post-processors allow, so they are
added around the cached ids. Nothing depends on rayon actually running in
parallel (multimodal servers turn it off): the cache pays off either way.

``cached_prompt_decode`` answers ``tokenizer.decode`` of those ids without
decoding them. A ByteLevel decoder maps each id to its bytes and decodes the
joined bytes as UTF-8 once. A piece whose ids decode back to the piece has
bytes that are its own UTF-8, so if every piece does, the whole prompt's ids
decode to the prompt. Each piece is checked once, when it is first seen.

Gated by SGLANG_PARALLEL_PROMPT_ENCODE and SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.
"""

import json
import re
import threading
import weakref
from array import array
from collections import OrderedDict
from itertools import chain

from sglang.srt.environ import envs

# Adjacent pieces are merged up to this size; tiny inputs only add per-input
# overhead in encode_batch.
_MIN_CHUNK_CHARS = 2048
_MAX_CHUNKS = 64

# Per tokenizer; a text longer than the entry limit is encoded but not kept.
# Arbitrary: room for dozens of concurrent 100K-token conversations, so their
# turns do not evict each other, at 4 bytes a token (32 MiB).
_SEGMENT_CACHE_MAX_TOKENS = 1 << 23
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
    # Only the stock HF fast path: encode / __call__ -> _encode_plus ->
    # backend.encode_batch.
    if type(tokenizer).encode is not PreTrainedTokenizerBase.encode:
        return None
    if type(tokenizer).__call__ is not PreTrainedTokenizerBase.__call__:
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
    ids = cached_prompt_encode(tokenizer, text, encode_kwargs)
    return ids if ids is not None else tokenizer.encode(text, **(encode_kwargs or {}))


def _cached_path_encoder(tokenizer, text, encode_kwargs):
    if (
        not envs.SGLANG_PARALLEL_PROMPT_ENCODE.get()
        or not isinstance(text, str)
        or len(text) < envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        or set(encode_kwargs) - {"add_special_tokens"}
    ):
        return None
    encoder = _segment_encoder_for(tokenizer)
    if encoder is None or not encoder.usable():
        return None
    return encoder


def _cut_after_added_tokens(text, encoder):
    pieces, start = [], 0
    for _, end in _added_spans(text, encoder.pattern, encoder.npattern):
        pieces.append(text[start:end])
        start = end
    pieces.append(text[start:])
    return [piece for piece in pieces if piece]


def cached_prompt_encode(tokenizer, text, encode_kwargs=None):
    """The ids of ``tokenizer.encode(text, **encode_kwargs)`` from the cut and
    cached path, or None where that path does not apply."""
    encode_kwargs = encode_kwargs or {}
    encoder = _cached_path_encoder(tokenizer, text, encode_kwargs)
    if encoder is None:
        return None
    return encoder.wrap_specials(
        encoder.encode_texts(_cut_after_added_tokens(text, encoder)),
        encode_kwargs.get("add_special_tokens", True),
    )


def cached_prompt_decode(tokenizer, text, encode_kwargs=None):
    """``text`` if it is what ``tokenizer.decode(parallel_prompt_encode(tokenizer,
    text, encode_kwargs))`` returns, known from the cache; otherwise None."""
    encode_kwargs = encode_kwargs or {}
    encoder = _cached_path_encoder(tokenizer, text, encode_kwargs)
    if (
        encoder is None
        or not encoder.decode_joins_pieces
        or tokenizer.clean_up_tokenization_spaces
        or (encode_kwargs.get("add_special_tokens", True) and encoder.specials_added)
    ):
        return None
    pieces = _cut_after_added_tokens(text, encoder)
    return text if encoder.pieces_decode_to_themselves(tokenizer, pieces) else None


def _decode_joins_pieces(tokenizer):
    """Whether ``tokenizer.decode`` is the backend's ByteLevel decode of all
    ids at once, so a concatenation of ids decodes to the joined decodes of
    pieces that are each valid UTF-8."""
    from tokenizers import decoders
    from transformers import PreTrainedTokenizerBase

    cls = type(tokenizer)
    return (
        isinstance(tokenizer._tokenizer.decoder, decoders.ByteLevel)
        and cls.decode is PreTrainedTokenizerBase.decode
        and cls._decode.__module__ == "transformers.tokenization_utils_tokenizers"
        and "decode" not in vars(tokenizer)
        and "_decode" not in vars(tokenizer)
    )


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
    def __init__(self, plan, decode_joins_pieces=False):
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
        self.affixes = None
        self.decode_joins_pieces = decode_joins_pieces
        # Cached text -> whether its cached ids decode back to it.
        self.round_trips = {}

    def usable(self):
        return (
            self.backend.truncation is None
            and self.backend.padding is None
            and not self.backend.encode_special_tokens
        )

    def wrap_specials(self, ids, add_special_tokens):
        """Add what the post-processor adds around a single sequence: the safe
        post-processors add a fixed prefix and suffix, read off one probe."""
        if not (add_special_tokens and self.specials_added):
            return ids
        if self.affixes is None:
            body = self.backend.encode("a", add_special_tokens=False).ids
            full = self.backend.encode("a", add_special_tokens=True).ids
            start = next(
                i
                for i in range(len(full) - len(body) + 1)
                if full[i : i + len(body)] == body
            )
            self.affixes = (full[:start], full[start + len(body) :])
        prefix, suffix = self.affixes
        return prefix + ids + suffix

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

        known = self._lookup([item for item in layout if isinstance(item, str)])
        ids = []
        for item in layout:
            if isinstance(item, str):
                ids.extend(known[item])
            else:
                ids.append(item)
        return ids

    def pieces_decode_to_themselves(self, tokenizer, pieces):
        with self.lock:
            verdicts = [self.round_trips.get(piece) for piece in pieces]
        if False in verdicts:
            return False
        unchecked = list(
            dict.fromkeys(p for p, verdict in zip(pieces, verdicts) if verdict is None)
        )
        if not unchecked:
            return True
        known = self._lookup(unchecked)
        checked = {p: tokenizer.decode(list(known[p])) == p for p in unchecked}
        with self.lock:
            # Verdicts live only as long as their piece's cache entry.
            self.round_trips.update(
                (p, ok) for p, ok in checked.items() if p in self.cache
            )
        return all(checked.values())

    def encode_texts(self, texts):
        """The concatenated ids of texts that each start and end at a cut point."""
        known = self._lookup(texts)
        return list(chain.from_iterable(known[text] for text in texts))

    def _lookup(self, texts):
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
        return known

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
            encoded[text] = array(
                "I",
                chain.from_iterable(e.ids for e in encodings[start : start + count]),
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
                text, ids = self.cache.popitem(last=False)
                self.cached_tokens -= len(ids)
                self.round_trips.pop(text, None)
        return encoded


def _segment_encoder_for(tokenizer):
    try:
        return _segment_encoders[tokenizer]
    except KeyError:
        pass
    except TypeError:
        return None
    plan = _plan_for(tokenizer)
    encoder = (
        None
        if plan is None
        else _SegmentEncoder(
            plan, decode_joins_pieces=_decode_joins_pieces(tokenizer)
        )
    )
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
    if encoder is None or not encoder.usable():
        return parallel_prompt_encode(tokenizer, "".join(segments), encode_kwargs)
    return encoder.wrap_specials(
        encoder.encode(segments), encode_kwargs.get("add_special_tokens", True)
    )
