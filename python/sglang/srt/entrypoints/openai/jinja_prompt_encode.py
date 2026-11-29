"""Cache prompt token IDs across raw added-token boundaries."""

import json
import logging
import threading
import weakref

from sglang.srt.entrypoints.openai import parallel_prompt_encode as parallel_module
from sglang.srt.entrypoints.openai.jinja_tokenizer_state import fingerprint
from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
    _build_plan,
    _SegmentEncoder,
    parallel_prompt_encode,
)
from sglang.srt.environ import envs

# Scale the minimum prompt length with the cost of checking added-token state.
JINJA_PROMPT_REUSE_FLOOR_CHARS = 4096
CHARS_PER_ADDED_TOKEN = 32
_SELF_TEST_TOKEN_LIMIT = 256
_SELF_TEST_SPREAD = 16
_SELF_TEST_EDGE = 8

logger = logging.getLogger(__name__)
_encoders = weakref.WeakKeyDictionary()
_load_lock = threading.Lock()
_MISSING = object()
_fingerprints = weakref.WeakKeyDictionary()
_disabled_logs = weakref.WeakKeyDictionary()
_cli_overrides = weakref.WeakKeyDictionary()
_min_reuse_chars = weakref.WeakKeyDictionary()
_text_encoders = weakref.WeakKeyDictionary()


def _enabled(tokenizer=None):
    try:
        cli = _cli_overrides.get(tokenizer)
    except TypeError:
        cli = None
    reuse = envs.SGLANG_JINJA_PROMPT_REUSE.get() if cli is None else cli == "on"
    return envs.SGLANG_PARALLEL_PROMPT_ENCODE.get() and reuse


def configure_jinja_prompt_reuse(tokenizer, cli=None):
    """Qualify the tokenizer after processor initialization."""
    if tokenizer is not None:
        try:
            _cli_overrides[tokenizer] = cli
        except TypeError:
            logger.info(
                "Jinja prompt input reuse disabled: unsupported tokenizer identity"
            )
            return
        qualify_jinja_prompt_reuse(tokenizer)


class _SelfTestMismatch(ValueError):
    pass


def _segments(text, pattern):
    start = 0
    for match in pattern.finditer(text):
        if start < match.start():
            yield text[start : match.start()]
        yield match.group()
        start = match.end()
    if start < len(text):
        yield text[start:]


def _pre_safe(cfg):
    if cfg is None:
        return True
    if cfg.get("type") == "Sequence":
        return all(_pre_safe(p) for p in cfg.get("pretokenizers", []))
    return cfg.get("type") != "ByteLevel" or not cfg.get("add_prefix_space")


def _qualified_encoder(tokenizer):
    from tokenizers import Tokenizer

    backend = getattr(tokenizer, "_tokenizer", None)
    if type(backend) is not Tokenizer:
        raise ValueError("unsupported backend")
    # Read pipeline state without serializing the BPE vocabulary and merges.
    cfg = {}
    for name in ("normalizer", "pre_tokenizer", "post_processor"):
        component = getattr(backend, name)
        cfg[name] = None if component is None else json.loads(component.__getstate__())
    cfg["model"] = {
        "type": type(backend.model).__name__,
        "dropout": getattr(backend.model, "dropout", None),
    }
    plan = _build_plan(tokenizer, cfg)
    if plan is None:
        raise ValueError("unsupported HF fast encode/pipeline")
    backend, _, pattern, _, _ = plan
    added = [
        {
            name: getattr(t, name)
            for name in (
                "content",
                "special",
                "normalized",
                "lstrip",
                "rstrip",
                "single_word",
            )
        }
        for t in backend.get_added_tokens_decoder().values()
    ]
    if (
        not added
        or pattern is None
        or any(
            not t.get("content")
            or any(t.get(k) for k in ("normalized", "lstrip", "rstrip", "single_word"))
            for t in added
        )
    ):
        raise ValueError("no raw boundaries or context-sensitive added tokens")
    normalizer = cfg.get("normalizer")
    if normalizer is not None and normalizer.get("type") not in {
        "NFC",
        "NFD",
        "NFKC",
        "NFKD",
    }:
        raise ValueError("unsupported normalizer")
    if not _pre_safe(cfg.get("pre_tokenizer")):
        raise ValueError("position-sensitive pre-tokenizer")
    pp = cfg.get("post_processor")
    identity_template = pp is not None and (
        pp.get("type") == "TemplateProcessing"
        and pp.get("single") == [{"Sequence": {"id": "A", "type_id": 0}}]
        and not pp.get("special_tokens")
    )
    if pp is not None and pp.get("type") != "ByteLevel" and not identity_template:
        raise ValueError("nontrivial post-processor")
    model = cfg.get("model") or {}
    if model.get("type") != "BPE" or model.get("dropout") is not None:
        raise ValueError("unsupported or stochastic model")
    if backend.truncation or backend.padding or backend.encode_special_tokens:
        raise ValueError("backend truncation/padding/split-specials enabled")
    # The backend extracts raw added tokens before normalizing each gap.
    encoder = _SegmentEncoder((backend, 0, pattern, None, None))
    if not any(encoder.cut_id(t) is not None for t in _self_test_tokens(encoder)):
        raise ValueError("no unambiguous standalone added token")
    _self_test(tokenizer, encoder)
    return encoder


def _self_test_tokens(encoder):
    tokens = sorted(encoder.raw_ids)
    if len(tokens) > _SELF_TEST_TOKEN_LIMIT:
        indices = set(range(_SELF_TEST_EDGE)) | set(
            range(len(tokens) - _SELF_TEST_EDGE, len(tokens))
        )
        indices.update(
            i * (len(tokens) - 1) // (_SELF_TEST_SPREAD - 1)
            for i in range(_SELF_TEST_SPREAD)
        )
        tokens = [tokens[i] for i in sorted(indices)]
    return tokens


def _self_test_samples(encoder):
    tokens = _self_test_tokens(encoder)
    a, b = tokens[0], tokens[-1]
    samples = [
        "",
        a,
        a + a + b,
        a + b + a + b,
        "e\u0301" + a + "\u0301\u0327a\u200d\U0001f4bb" + b + "\u1100\u1161",
        " \t\r\n\u00a0" + a + " \t\n\n" + b + "\r\n ",
        a + '{"tool_calls":[{"name":"f","arguments":{"x":"\\u0301"}}]}' + b,
        "def f(x):\n    return x + '\u96ea'\n" + a + "```\n\t# end\n```" + b,
        "x" * 8192 + a + "y" * 8192 + b,
    ]
    samples.extend("x " + t + "\t\u0301y" + t + t for t in tokens)
    return samples


def _self_test(tokenizer, encoder):
    for text in _self_test_samples(encoder):
        for special in (False, True):
            stock = tokenizer.encode(text, add_special_tokens=special)
            reused = encoder.encode(_segments(text, encoder.pattern))
            if stock != reused:
                raise _SelfTestMismatch("startup exact-id self-test MISMATCH")
    encoder.cache.clear()
    encoder.cached_tokens = encoder.cached_bytes = 0


def _qualified_text_encoder(tokenizer, encoder):
    from transformers import PreTrainedTokenizerBase

    call = type(tokenizer).__call__
    if call is not PreTrainedTokenizerBase.__call__ or "__call__" in vars(tokenizer):
        raise ValueError("tokenizer __call__ is overridden")
    for text in _self_test_samples(encoder):
        if tokenizer([text])["input_ids"][0] != tokenizer.encode(text):
            raise _SelfTestMismatch("startup tokenizer([text]) != encode(text)")
    plan = (encoder.backend, 0, encoder.pattern, None, None)
    return _SegmentEncoder(plan, compact=True)


def _clear(encoder):
    if encoder is not None:
        with encoder.lock:
            encoder.cache.clear()
            encoder.cached_tokens = encoder.cached_bytes = 0


def qualify_jinja_prompt_reuse(tokenizer):
    """Return a qualified encoder if the tokenizer state still matches."""
    if not _enabled(tokenizer):
        if tokenizer not in _disabled_logs:
            logger.info("Jinja prompt input reuse disabled: switch off")
            _disabled_logs[tokenizer] = True
        return None
    try:
        # Read once because invalidation can remove the entry.
        encoder = _encoders.get(tokenizer, _MISSING)
    except TypeError:
        return None
    if encoder is None:
        return None
    if encoder is not _MISSING and _fingerprints.get(tokenizer) == fingerprint(
        tokenizer
    ):
        return encoder
    with _load_lock:
        current = fingerprint(tokenizer)
        if tokenizer in _encoders and _fingerprints.get(tokenizer) == current:
            return _encoders[tokenizer]
        if tokenizer in _encoders:
            _clear(_text_encoders.pop(tokenizer, None))
            old = _encoders.pop(tokenizer)
            if old is not None:
                with old.lock:
                    old.cache.clear()
                    old.cached_tokens = old.cached_bytes = 0
            # The parallel fallback also caches plans by tokenizer identity.
            parallel_module._plans.pop(tokenizer, None)
            parallel_module._segment_encoders.pop(tokenizer, None)
            # Native retraining can leave stale BPE cache entries. Skip the
            # self-test to avoid changing that cache before fallback.
            logger.warning("Jinja prompt input reuse disabled: tokenizer state changed")
            encoder = None
        else:
            try:
                if current is None:
                    raise ValueError(
                        "unsupported tokenizer state or too many added tokens"
                    )
                encoder = _qualified_encoder(tokenizer)
                _min_reuse_chars[tokenizer] = max(
                    JINJA_PROMPT_REUSE_FLOOR_CHARS,
                    CHARS_PER_ADDED_TOKEN * len(current[2]),
                )
            except Exception as exc:
                log = (
                    logger.warning
                    if isinstance(exc, _SelfTestMismatch)
                    else logger.info
                )
                log("Jinja prompt input reuse disabled: %s", exc)
                encoder = None
            else:
                logger.info(
                    "Jinja prompt input reuse qualified (%d MiB input LRU)",
                    encoder.max_cache_bytes >> 20,
                )
        _text_encoders[tokenizer] = _text_twin(tokenizer, encoder)
        _encoders[tokenizer] = encoder
        _fingerprints[tokenizer] = current
        return encoder


def _text_twin(tokenizer, encoder):
    if encoder is None:
        return None
    try:
        twin = _qualified_text_encoder(tokenizer, encoder)
        logger.info(
            "Text prompt input reuse qualified (/generate, %d MiB compact LRU)",
            twin.max_cache_bytes >> 20,
        )
        return twin
    except Exception as exc:
        log = logger.warning if isinstance(exc, _SelfTestMismatch) else logger.info
        log("Text prompt input reuse disabled: %s", exc)
        return None


def _reuse_encoder(tokenizer, text, kwargs):
    if not isinstance(text, str) or len(text) < JINJA_PROMPT_REUSE_FLOOR_CHARS:
        return None
    try:
        minimum = _min_reuse_chars.get(tokenizer)
    except TypeError:
        return None
    if minimum is not None and len(text) < minimum:
        return None
    if not _enabled(tokenizer) or set(kwargs) - {"add_special_tokens"}:
        return None
    encoder = qualify_jinja_prompt_reuse(tokenizer)
    if (
        encoder is None
        or len(text) < _min_reuse_chars[tokenizer]
        or tokenizer._tokenizer is not encoder.backend
        or tokenizer.split_special_tokens
        or encoder.backend.truncation is not None
        or encoder.backend.padding is not None
        or encoder.backend.encode_special_tokens
    ):
        return None
    return encoder


def encode_jinja_prompt(tokenizer, text, encode_kwargs=None):
    """Encode a rendered chat prompt, reusing cached segments when eligible."""
    kwargs = encode_kwargs if encode_kwargs is not None else {}
    encoder = _reuse_encoder(tokenizer, text, kwargs)
    if encoder is None:
        return parallel_prompt_encode(tokenizer, text, encode_kwargs)
    return encoder.encode(_segments(text, encoder.pattern))


def encode_text_prompt(tokenizer, text):
    """Encode a raw text prompt with segment reuse, or return None for fallback."""
    encoder = _reuse_encoder(tokenizer, text, {})
    if encoder is None:
        return None
    try:
        twin = _text_encoders.get(tokenizer)
    except TypeError:
        return None
    if twin is None or twin.backend is not encoder.backend:
        return None
    return twin.encode(_segments(text, twin.pattern))
