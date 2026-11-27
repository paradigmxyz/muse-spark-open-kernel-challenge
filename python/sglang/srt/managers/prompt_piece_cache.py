"""Encode a prompt piece by piece between special tokens, reusing each piece's ids. Exact only where every added token is special, unstripped and unnormalized: create() returns None otherwise. Shared across requests."""

import re
import threading
from array import array
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from transformers import PreTrainedTokenizerBase

_SPECIAL = re.compile(r"(<\|[^<>|]*\|>)")


class PromptPieceCache:
    def __init__(self, *, tokenizer, encode_kwargs: Dict[str, Any], special_ids: Dict[str, int], max_bytes: int):
        self._tokenizer = tokenizer
        self._encode_kwargs = encode_kwargs
        self._special_ids = special_ids
        self._max_bytes = max_bytes
        self._bytes = 0
        self._pieces: OrderedDict[str, array] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def create(cls, *, tokenizer, encode_kwargs: Dict[str, Any], max_bytes: int) -> Optional["PromptPieceCache"]:
        if max_bytes <= 0 or not isinstance(tokenizer, PreTrainedTokenizerBase):
            return None
        added = list(tokenizer.added_tokens_decoder.values())
        if not added or tokenizer.encode("", **encode_kwargs):
            return None
        if any(not t.special or t.lstrip or t.rstrip or t.normalized or t.single_word for t in added):
            return None
        if not all(_SPECIAL.fullmatch(t.content) for t in added):
            return None
        special_ids = {t.content: tokenizer.convert_tokens_to_ids(t.content) for t in added}
        if len(special_ids) < 2:
            return None
        cache = cls(tokenizer=tokenizer, encode_kwargs=encode_kwargs, special_ids=special_ids, max_bytes=max_bytes)
        a, b = sorted(special_ids)[:2]
        probe = f"{a}user{b}\n  hi there <| not special |> x{a} {b}\n"
        if cache.encode(probe) != list(tokenizer.encode(probe, **encode_kwargs)):
            return None
        cache._pieces.clear()
        cache._bytes = 0
        return cache

    def encode(self, text: str) -> List[int]:
        pieces = self._split(text)
        found = {}
        with self._lock:
            for p in pieces:
                if p not in self._special_ids and p not in found and p in self._pieces:
                    self._pieces.move_to_end(p)
                    found[p] = self._pieces[p]
        missing = [p for p in dict.fromkeys(pieces) if p not in self._special_ids and p not in found]
        if missing:
            for p, ids in zip(missing, self._tokenizer(missing, **self._encode_kwargs)["input_ids"]):
                found[p] = array("i", ids)
        out: List[int] = []
        for p in pieces:
            sid = self._special_ids.get(p)
            if sid is not None:
                out.append(sid)
            else:
                out.extend(found[p])
        with self._lock:
            for p in missing:
                if p not in self._pieces:
                    self._put(p, found[p])
        return out

    def _split(self, text: str) -> List[str]:
        out, buf = [], ""
        for i, p in enumerate(_SPECIAL.split(text)):
            if i % 2 and p in self._special_ids:
                if buf:
                    out.append(buf)
                    buf = ""
                out.append(p)
            else:
                buf += p
        if buf:
            out.append(buf)
        return out

    @staticmethod
    def _cost(piece: str, ids: array) -> int:
        return len(piece) + 4 * len(ids) + 200

    def _put(self, piece: str, ids: array) -> None:
        cost = self._cost(piece, ids)
        if cost > self._max_bytes:
            return
        self._pieces[piece] = ids
        self._bytes += cost
        while self._bytes > self._max_bytes:
            old, old_ids = self._pieces.popitem(last=False)
            self._bytes -= self._cost(old, old_ids)
