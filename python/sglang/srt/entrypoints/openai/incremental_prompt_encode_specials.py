"""Reuse registered prompt pieces for a default single-text HF batch call.

Only fixed single-sequence special-token wrappers are supported.
The returned batch contains IDs only, for callers that discard every other HF output.
"""

from sglang.srt.entrypoints.openai import incremental_prompt_encode as prompt_cache
from sglang.srt.environ import envs


def _processor_specials(cfg):
    """Read a fixed prefix/suffix from an ID-preserving single-sequence processor."""
    if cfg is None or cfg.get("type") == "ByteLevel":
        return (), ()
    kind = cfg.get("type")
    if kind == "Sequence":
        wrapper = ((), ())
        for child in cfg["processors"]:
            current = _processor_specials(child)
            if current is None:
                return None
            if current != ((), ()):
                # Multiple special-adding processors are deliberately unsupported.
                if wrapper != ((), ()):
                    return None
                wrapper = current
        return wrapper
    if kind in {"BertProcessing", "RobertaProcessing"}:
        return (cfg["cls"][1],), (cfg["sep"][1],)
    if kind != "TemplateProcessing":
        return None
    prefix, suffix, seen_sequence = [], [], False
    for item in cfg["single"]:
        if set(item) == {"Sequence"}:
            if seen_sequence or item["Sequence"]["id"] != "A":
                return None
            seen_sequence = True
        elif set(item) == {"SpecialToken"}:
            token = cfg["special_tokens"][item["SpecialToken"]["id"]]
            (suffix if seen_sequence else prefix).extend(token["ids"])
        else:
            return None
    return (tuple(prefix), tuple(suffix)) if seen_sequence else None


def _confirmed_specials(backend, cfg):
    """Confirm a supported wrapper against the backend at registration."""
    try:
        wrapper = _processor_specials(cfg)
        if wrapper is None:
            return None
        prefix, suffix = wrapper
        if any(type(i) is not int or not 0 <= i < 1 << 32 for i in prefix + suffix):
            return None
        processor = backend.post_processor
        count = (
            processor.num_special_tokens_to_add(False) if processor is not None else 0
        )
        if len(prefix) + len(suffix) != count:
            return None
        samples = ["", "a b\né"]
        added = backend.get_added_tokens_decoder()
        if added:
            samples.append(next(iter(added.values())).content)
        plain = backend.encode_batch(samples, add_special_tokens=False)
        special = backend.encode_batch(samples, add_special_tokens=True)
        if any(
            list(prefix) + a.ids + list(suffix) != b.ids for a, b in zip(plain, special)
        ):
            return None
        return wrapper
    except Exception:
        # A wrapper-probe failure must not disable the ordinary rendered-prompt cache.
        return None


def _stock_batch_call(tokenizer):
    from transformers import PreTrainedTokenizerBase

    if (
        "__call__" in vars(tokenizer)
        or getattr(type(tokenizer), "__call__", None)
        is not PreTrainedTokenizerBase.__call__
        or getattr(tokenizer, "_in_target_context_manager", False) is not False
        or hasattr(tokenizer, "_switch_to_input_mode")
        or hasattr(tokenizer, "_switch_to_target_mode")
    ):
        return False
    # Custom containers may have side effects during HF's mask/type-ID selection.
    names = tokenizer.model_input_names
    return type(names) in (list, tuple) and all(type(name) is str for name in names)


def try_incremental_batch_ids(tokenizer, texts, tokenizer_kwargs):
    """Return the exact default HF call's input_ids, or None for its original call."""
    try:
        if (
            not envs.SGLANG_INCREMENTAL_PROMPT_ENCODE.get()
            or not envs.SGLANG_INCREMENTAL_PROMPT_ENCODE_SPECIALS.get()
            or type(texts) is not list
            or len(texts) != 1
            or type(texts[0]) is not str
            or type(tokenizer_kwargs) is not dict
            or tokenizer_kwargs
            or not _stock_batch_call(tokenizer)
        ):
            return None
        encoder = prompt_cache._encoder_for(
            tokenizer, texts[0], {"add_special_tokens": False}
        )
        if encoder is None or encoder.single_specials is None:
            return None
        prefix, suffix = encoder.single_specials
        ids = encoder.encode(texts[0], prefix)
        if ids is None:
            return None
        ids.extend(suffix)
        tokenizer._eventual_warn_about_too_long_sequence(ids, None, True)
        return [ids]
    except Exception:
        prompt_cache._log_failure_once(
            "Incremental batch prompt encoding failed; "
            "using the existing tokenizer call."
        )
        return None
