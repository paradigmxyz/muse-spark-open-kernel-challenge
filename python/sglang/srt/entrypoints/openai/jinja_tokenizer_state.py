"""Tokenizer state used to detect changes that invalidate segment reuse."""

MAX_ADDED_TOKENS = 8192
_BPE_FIELDS = (
    "dropout",
    "unk_token",
    "continuing_subword_prefix",
    "end_of_word_suffix",
    "fuse_unk",
    "byte_fallback",
    "ignore_merges",
)


def fingerprint(tokenizer):
    """Return tokenizer state, or None if unsupported.

    BPE vocabulary contents and merge rules are excluded.
    """
    try:
        from tokenizers import Tokenizer, models

        backend = getattr(tokenizer, "_tokenizer", None)
        if type(backend) is not Tokenizer:
            return None
        model = backend.model
        if type(model) is not models.BPE:
            return None
        size = backend.get_vocab_size(with_added_tokens=True)
        # The size difference excludes added tokens already in the base vocabulary.
        if size - backend.get_vocab_size(with_added_tokens=False) > MAX_ADDED_TOKENS:
            return None
        decoder = backend.get_added_tokens_decoder()
        if len(decoder) > MAX_ADDED_TOKENS:
            return None
        added = tuple(
            (i, t.content, t.special, t.normalized, t.lstrip, t.rstrip, t.single_word)
            for i, t in sorted(decoder.items())
        )
        states = []
        for name in ("normalizer", "pre_tokenizer", "post_processor"):
            component = getattr(backend, name)
            states.append(None if component is None else component.__getstate__())
        return (
            backend,
            size,
            added,
            *states,
            *(getattr(model, n) for n in _BPE_FIELDS),
        )
    except Exception:
        return None
