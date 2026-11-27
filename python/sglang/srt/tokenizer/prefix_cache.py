"""Re-tokenize only the new tail of a prompt that extends an earlier one.

Multi-turn chat clients resend the whole conversation on every turn, so the
server tokenizes the same history again and again: about 1 us per token with a
Hugging Face fast tokenizer, i.e. ~80 ms of event-loop time per turn of an
80K-token conversation, all of it before the first token.

A fast tokenizer splits its input on added tokens before normalization,
pre-tokenization and BPE, and encodes the pieces between them independently. So
if a new text shares a prefix with a cached one, and an added token's match ends
at character ``end`` inside that prefix, then

    encode(new) == cached_ids[:n] + encode(new[end:], add_special_tokens=False)

where ``n`` counts the cached ids up to and including that token. With a
ByteLevel decoder, decoding splits the same way after an ASCII added token.
Cuts are made only after "anchor" tokens for which this is exact:

* no added token contains the anchor's text or overlaps it (a proper suffix of
  one equal to a proper prefix of the other), so every occurrence of the text is
  matched as the anchor, whatever comes after it;
* the anchor strips no whitespace and needs no word boundary, so its match
  never reaches into the tail;
* nothing depends on a piece's absolute position (Metaspace's "first" scheme
  does), and post-processing only prepends ids.

These are read from the tokenizer and then checked by encoding probe strings
around the anchors. A tokenizer that fails a check never uses the cache.

A multimodal chat request is encoded twice: the chat template's rendered text
without special tokens, then the same text again with them in the
TokenizerManager. If post-processing only prepends ids (a template of special
tokens followed by the sequence, no truncation or padding), the second call is
``encode("", True) + encode(text, False)`` and is answered from the first.
"""

from __future__ import annotations

import bisect
import json
import logging
import re
import threading
import weakref
from array import array
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Shorter prompts tokenize in a few milliseconds; caching them only adds churn.
_MIN_CHARS = 16384
# Candidate entries share this many leading characters with the new text.
_KEY_CHARS = 1024
_MAX_CANDIDATES = 32
_COMPARE_CHUNK = 4096

_PROBE_ANCHORS = 32
_PROBE_LEFT = ("", "x", " ", "\n", "a b", "é", "12", "x\n\n", "<")
_PROBE_RIGHT = ("", " ", "  x", "\n", "\n\nx", "'s", "x", "1", "é", "|>", "\U0001f600")


class _Entry:
    __slots__ = (
        "key",
        "bucket",
        "text",
        "ids",
        "ends",
        "counts",
        "decoded",
        "decoded_ends",
    )

    def __init__(self, bucket, text, ids, ends, counts):
        self.key = -1
        self.bucket: Tuple[bool, str] = bucket
        self.text: str = text
        self.ids: array = ids
        # Anchor i ends at character ends[i] of text, after counts[i] ids.
        self.ends: List[int] = ends
        self.counts: List[int] = counts
        # decoded[: decoded_ends[i]] == tokenizer.decode(ids[: counts[i]]).
        self.decoded: str = ""
        self.decoded_ends: List[int] = []


class PrefixCachingEncoder:
    """``tokenizer.encode`` / ``decode`` with the same results, reusing earlier prompts."""

    def __init__(self, tokenizer, anchors: Dict[str, int], decode_anchors, budget: int):
        self._tokenizer = tokenizer
        self._anchor_of = anchors
        self._anchor_ids = frozenset(anchors.values())
        self._anchor_re = re.compile(
            "|".join(re.escape(t) for t in sorted(anchors, key=len, reverse=True))
        )
        # Anchors after which decode may cut (None: never).
        self.decode_anchors: Optional[frozenset] = decode_anchors
        self._specials = {
            flag: len(tokenizer.encode("", add_special_tokens=flag))
            for flag in (False, True)
        }
        # encode(t, True) == special_prefix + encode(t, False) for every t (None: unknown).
        self.special_prefix: Optional[List[int]] = None
        self._budget = budget
        self._tokens = 0
        self._next_key = 0
        self._lru: OrderedDict[int, _Entry] = OrderedDict()
        self._buckets: Dict[Tuple[bool, str], OrderedDict[int, _Entry]] = {}
        # Chat requests are encoded in thread-pool workers (serving_base.handle_request) while the
        # TokenizerManager encodes on the event loop: the lock guards the cache, never a tokenizer call.
        self._lock = threading.Lock()
        # The entry of this thread's latest encode, for its decode.
        self._local = threading.local()

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        if len(text) < _MIN_CHARS:
            return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
        bucket = (add_special_tokens, text[:_KEY_CHARS])
        with self._lock:
            if add_special_tokens and self.special_prefix is not None:
                twin = self._same_text(text)
                if twin is not None:
                    return self.special_prefix + twin.ids.tolist()
            parent, cut = self._longest_prefix(bucket, text)
            if parent is not None:
                end, count = parent.ends[cut], parent.counts[cut]
                ids = parent.ids[:count].tolist()
                ends, counts = parent.ends[: cut + 1], parent.counts[: cut + 1]
                kept = min(cut + 1, len(parent.decoded_ends))
                decoded_ends = parent.decoded_ends[:kept]
                decoded = parent.decoded[: decoded_ends[-1]] if kept else ""
        if parent is None:
            ids = self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
            ends, counts = self._scan(text, ids, 0, self._specials[add_special_tokens])
        else:
            ids += self._tokenizer.encode(text[end:], add_special_tokens=False)
            tail_ends, tail_counts = self._scan(text, ids, end, count)
            ends, counts = ends + tail_ends, counts + tail_counts
        entry = _Entry(bucket, text, array("i", ids), ends, counts)
        if parent is not None:
            entry.decoded_ends, entry.decoded = decoded_ends, decoded
        with self._lock:
            if parent is not None and cut == len(parent.ends) - 1:
                # The new entry has every cut point of its parent.
                self._remove(parent)
            self._insert(entry)
        self._local.last = entry
        return ids

    def decode(self, ids: List[int]) -> str:
        """``tokenizer.decode(ids)``, reusing the prompt this thread's latest ``encode`` saw."""
        entry = getattr(self._local, "last", None)
        if (
            self.decode_anchors is None
            or entry is None
            or len(ids) != len(entry.ids)
            or entry.ids != array("i", ids)
        ):
            return self._tokenizer.decode(ids)
        with self._lock:
            decoded_ends = list(entry.decoded_ends)
            decoded = entry.decoded
        done = len(decoded_ends)
        start = entry.counts[done - 1] if done else 0
        pieces = [decoded]
        length = len(decoded)
        for count in entry.counts[done:]:
            if ids[count - 1] not in self.decode_anchors:
                break
            piece = self._tokenizer.decode(ids[start:count])
            pieces.append(piece)
            length += len(piece)
            decoded_ends.append(length)
            start = count
        decoded = "".join(pieces)
        with self._lock:
            if len(decoded_ends) > len(entry.decoded_ends):
                entry.decoded_ends, entry.decoded = decoded_ends, decoded
        return decoded + self._tokenizer.decode(ids[start:])

    def _same_text(self, text: str) -> Optional[_Entry]:
        """The cached entry encoded without special tokens from exactly ``text``."""
        candidates = self._buckets.get((False, text[:_KEY_CHARS]))
        if candidates:
            for _, entry in zip(range(_MAX_CANDIDATES), reversed(candidates.values())):
                if len(entry.text) == len(text) and entry.text == text:
                    return entry
        return None

    def _longest_prefix(self, bucket, text) -> Tuple[Optional[_Entry], int]:
        best, best_cut, best_end = None, -1, 0
        candidates = self._buckets.get(bucket)
        if candidates:
            for _, entry in zip(range(_MAX_CANDIDATES), reversed(candidates.values())):
                if entry.ends[-1] <= best_end:
                    continue
                shared = _common_prefix_len(entry.text, text)
                cut = bisect.bisect_right(entry.ends, shared) - 1
                if cut >= 0 and entry.ends[cut] > best_end:
                    best, best_cut, best_end = entry, cut, entry.ends[cut]
        return best, best_cut

    def _scan(self, text: str, ids: List[int], start: int, skip: int):
        """Anchors in text[start:] and ids[skip:]; none if the two disagree."""
        positions = [i for i in range(skip, len(ids)) if ids[i] in self._anchor_ids]
        matches = list(self._anchor_re.finditer(text, start))
        if len(matches) != len(positions) or any(
            self._anchor_of[m.group()] != ids[i] for m, i in zip(matches, positions)
        ):
            # Not expected after the startup checks; offer no cut in this text.
            return [], []
        return [m.end() for m in matches], [i + 1 for i in positions]

    def _insert(self, entry: _Entry) -> None:
        if not entry.ends:
            return
        entry.key = self._next_key
        self._next_key += 1
        self._buckets.setdefault(entry.bucket, OrderedDict())[entry.key] = entry
        self._lru[entry.key] = entry
        self._tokens += len(entry.ids)
        while self._tokens > self._budget:
            self._remove(next(iter(self._lru.values())))

    def _remove(self, entry: _Entry) -> None:
        if self._lru.pop(entry.key, None) is None:
            return
        candidates = self._buckets[entry.bucket]
        del candidates[entry.key]
        if not candidates:
            del self._buckets[entry.bucket]
        self._tokens -= len(entry.ids)


def _common_prefix_len(a: str, b: str) -> int:
    if b.startswith(a):
        return len(a)
    n = min(len(a), len(b))
    lo = 0
    while lo < n and a[lo : lo + _COMPARE_CHUNK] == b[lo : lo + _COMPARE_CHUNK]:
        lo += _COMPARE_CHUNK
    hi = min(lo + _COMPARE_CHUNK, n)
    while lo < hi:  # a[:lo] == b[:lo]; the first difference is before hi (or hi == n)
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


_encoders: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def get_prefix_caching_encoder(tokenizer) -> Optional[PrefixCachingEncoder]:
    """The shared encoder of ``tokenizer``, or None if it does not qualify."""
    try:
        return _encoders[tokenizer]
    except KeyError:
        pass
    except TypeError:  # not weak-referenceable
        return None
    encoder = None
    budget = envs.SGLANG_TOKENIZER_PREFIX_CACHE_TOKENS.get()
    if budget > 0:
        try:
            encoder = _build(tokenizer, budget)
        except Exception as e:
            logger.info("Tokenizer prefix cache off: %s", e)
    _encoders[tokenizer] = encoder
    return encoder


def _build(tokenizer, budget: int) -> Optional[PrefixCachingEncoder]:
    from tokenizers import Tokenizer

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        not isinstance(backend, Tokenizer)
        or getattr(tokenizer, "split_special_tokens", False)
        or getattr(backend, "encode_special_tokens", False)
    ):
        return None
    spec = json.loads(backend.to_str())
    if "Metaspace" in json.dumps([spec.get("normalizer"), spec.get("pre_tokenizer")]):
        return None
    added = backend.get_added_tokens_decoder()
    texts = [t.content for t in added.values()]
    prefixes = {t[:i] for t in texts for i in range(1, len(t))}
    suffixes = {t[i:] for t in texts for i in range(1, len(t))}
    anchors = {}
    for token_id, token in added.items():
        text = token.content
        if (
            text
            and not (token.lstrip or token.rstrip or token.single_word)
            and not (token.normalized and spec.get("normalizer") is not None)
            and not any(text in other and text != other for other in texts)
            and not any(
                text[:i] in suffixes or text[i:] in prefixes
                for i in range(1, len(text))
            )
        ):
            anchors[text] = token_id
    if not anchors:
        return None
    decode_anchors = None
    if (spec.get("decoder") or {}).get("type") == "ByteLevel":
        decode_anchors = frozenset(i for t, i in anchors.items() if t.isascii()) or None
    encoder = PrefixCachingEncoder(tokenizer, anchors, decode_anchors, budget)
    if _post_processor_prepends_only(spec):
        encoder.special_prefix = tokenizer.encode("", add_special_tokens=True)
    if not _probe(tokenizer, encoder, sorted(anchors.items(), key=lambda a: a[1])):
        return None
    logger.info(
        "Tokenizer prefix cache on: %d anchor tokens, decode %s, special-token re-encode %s",
        len(anchors),
        "on" if encoder.decode_anchors else "off",
        "on" if encoder.special_prefix is not None else "off",
    )
    return encoder


def _post_processor_prepends_only(spec) -> bool:
    """Adding special tokens only prepends ids, the same for every text."""
    if spec.get("truncation") is not None or spec.get("padding") is not None:
        return False
    processor = spec.get("post_processor")
    if processor is None:
        return True
    parts = (
        processor.get("processors", [])
        if processor.get("type") == "Sequence"
        else [processor]
    )
    for part in parts:
        if part.get("type") == "ByteLevel":
            continue
        single = part.get("single") or []
        if (
            part.get("type") != "TemplateProcessing"
            or not single
            or set(single[-1]) != {"Sequence"}
            or any(set(piece) != {"SpecialToken"} for piece in single[:-1])
        ):
            return False
    return True


def _probe(tokenizer, encoder: PrefixCachingEncoder, anchors) -> bool:
    """Check both split identities on strings around a spread of anchors."""
    encode, decode = tokenizer.encode, tokenizer.decode
    for text, token_id in anchors[:: max(1, len(anchors) // _PROBE_ANCHORS)]:
        for left in _PROBE_LEFT:
            head = left + text
            for right in _PROBE_RIGHT:
                tail = encode(right, add_special_tokens=False)
                for flag in (False, True):
                    head_ids = encode(head, add_special_tokens=flag)
                    ids = encode(head + right, add_special_tokens=flag)
                    if head_ids[-1:] != [token_id] or ids != head_ids + tail:
                        return False
                prefix = encoder.special_prefix
                if prefix is not None and ids != prefix + encode(
                    head + right, add_special_tokens=False
                ):
                    encoder.special_prefix = None
                decodable = (
                    encoder.decode_anchors and token_id in encoder.decode_anchors
                )
                if decodable and decode(ids) != decode(head_ids) + decode(tail):
                    encoder.decode_anchors = None
    return True
