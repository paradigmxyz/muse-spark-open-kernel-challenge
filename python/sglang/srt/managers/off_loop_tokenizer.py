"""Runs the tokenizer call of a long text prompt on a worker thread instead of
the event loop."""

import asyncio
import logging
from functools import partial
from typing import Any, Dict, List, Optional

from tokenizers import Tokenizer
from transformers import BatchEncoding, PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

# About 1k tokens, a few ms of encode; a shorter prompt keeps the call on the
# event loop. Arbitrary.
_MIN_OFF_LOOP_CHARS = 4096

_first_use_logged = False


def can_tokenize_off_loop(tokenizer: Any, text: str) -> bool:
    """True for a text of at least _MIN_OFF_LOOP_CHARS and a transformers fast
    tokenizer whose Rust backend has no truncation or padding set."""
    cls = type(tokenizer)
    # The transformers call path over the Rust backend, which releases the GIL
    # while it encodes; a class with its own __call__ or _encode_plus is left out.
    if (
        len(text) < _MIN_OFF_LOOP_CHARS
        or not isinstance(tokenizer, PreTrainedTokenizerFast)
        or cls.__call__ is not PreTrainedTokenizerFast.__call__
        or cls._encode_plus is not PreTrainedTokenizerFast._encode_plus
    ):
        return False
    backend = tokenizer.backend_tokenizer
    # The call writes these three to the backend when they differ from what it
    # asks for. Off the loop only while they already match, so that a worker
    # thread makes no change to the backend other callers share.
    return (
        isinstance(backend, Tokenizer)
        and backend.truncation is None
        and backend.padding is None
        and backend.encode_special_tokens == tokenizer.split_special_tokens
    )


async def tokenize_off_loop(
    tokenizer: PreTrainedTokenizerFast,
    tokenizer_input: List[str],
    tokenizer_kwargs: Dict[str, Any],
) -> Optional[BatchEncoding]:
    """Run tokenizer(tokenizer_input, **tokenizer_kwargs) on a thread of the
    loop's default executor; None when that call raised."""
    global _first_use_logged
    if not _first_use_logged:
        _first_use_logged = True
        logger.info("Tokenizing long text prompts on worker threads")
    try:
        # The executor serving_base runs the request conversion on.
        return await asyncio.get_running_loop().run_in_executor(
            None, partial(tokenizer, tokenizer_input, **tokenizer_kwargs)
        )
    except Exception:
        logger.exception(
            "Tokenizer call on a worker thread failed; calling it on the event loop"
        )
        return None
