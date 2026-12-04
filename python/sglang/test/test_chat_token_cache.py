"""Unit tests for the chat token prefix cache.

Self-contained: builds a small synthetic BPE tokenizer with the
``tokenizers`` package, so no model download or server is needed.
"""

import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

from sglang.srt.entrypoints.openai.chat_token_cache import ChatTokenCache

MARKER = "<" + "|im_end|>"  # a chat turn boundary added token


def make_tokenizer():
    """Build a deterministic local tokenizer with atomic added tokens."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    vocab["<unk>"] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(MARKER, normalized=False)])
    return tok


def stock_ids(tok, text):
    """Return stock tokenizer ids without inserting special tokens."""
    return tok.encode(text, add_special_tokens=False).ids


def lookup(cache, text):
    with cache._lock:
        return cache._lookup_locked(text)


class TestChatTokenCache(unittest.TestCase):
    """Check exact prefix reuse, unsafe boundaries, and cache resource limits."""

    def test_left_overlapping_added_token_is_not_a_boundary(self):
        """Verify left overlapping added token is not a boundary."""
        tok = make_tokenizer()
        tok.add_tokens([AddedToken("x<|im", normalized=False)])
        cache = ChatTokenCache(tok)
        self.assertNotIn(MARKER, cache.specials.values())
        self.assertIsNone(cache.encode("x" + MARKER + "suffix"))

    def test_left_overlap_cannot_reuse_an_earlier_marker_id(self):
        """Verify left overlap cannot reuse an earlier marker id."""
        tok = make_tokenizer()
        tok.add_tokens([AddedToken("x<|im", normalized=False)])
        text = "prefix" + MARKER + "x" + MARKER
        from sglang.srt.entrypoints.openai import chat_token_cache as module

        # ~END~ is rejected on the right: '~' is also its prefix.
        # With MARKER rejected on the left, no safe boundary remains.
        tok.add_special_tokens([AddedToken("~END~", normalized=False)])
        cache = ChatTokenCache(tok, tokenizer=object())
        self.assertFalse(cache.specials)
        with patch.object(module, "parallel_prompt_encode") as encode:
            self.assertIsNone(cache.encode(text))
            self.assertIsNone(cache.encode(text + "tail"))
            encode.assert_not_called()

        # A safe sentinel keeps the cache active. "first" does not end in
        # "x", so stock produces an earlier MARKER id. Neither cold nor
        # repeated calls may reuse that id as the final marker.
        text = "first" + MARKER + "x" + MARKER
        tok.add_special_tokens([AddedToken("&&FIN", normalized=False)])
        cache = ChatTokenCache(tok, tokenizer=object())
        self.assertIn("&&FIN", cache.specials.values())
        self.assertNotIn(MARKER, cache.specials.values())
        with patch.object(
            module,
            "parallel_prompt_encode",
            side_effect=lambda _, s, kw: stock_ids(tok, s),
        ):
            for probe in (text, text + "tail", text, text + "tail"):
                self.assertEqual(cache.encode(probe), stock_ids(tok, probe))
            self.assertFalse(cache.entries)

    def test_repeated_turns_return_stock_ids(self):
        """Verify repeated turns return stock ids."""
        tok = make_tokenizer()
        cache = ChatTokenCache(tok)
        self.assertTrue(cache.specials)
        text = "shared context" + MARKER
        for turn in range(4):
            text += f" turn {turn}" + MARKER
            for probe in (text, text + "new suffix", text + "branch" + MARKER):
                self.assertEqual(cache.encode(probe), stock_ids(tok, probe))

    def test_hit_encodes_only_the_suffix(self):
        """Verify hit encodes only the suffix."""
        tok = make_tokenizer()
        cache = ChatTokenCache(tok)
        prefix = "one" + MARKER
        cache.encode(prefix)
        calls = []

        class CountingBackend:
            """Count backend encodes to distinguish prefix reuse from full encoding."""

            def __getattr__(self, name):
                """Delegate attribute access to the wrapped tokenizer backend."""
                return getattr(tok, name)

            def encode(self, text, **kwargs):
                """Encode text through the wrapped backend for the cache regression."""
                calls.append(text)
                return tok.encode(text, **kwargs)

        cache.backend = CountingBackend()
        self.assertEqual(cache.encode(prefix + "two"), stock_ids(tok, prefix + "two"))
        self.assertEqual(calls, ["two"])

    def test_byte_budget_bounds_retained_memory(self):
        """Verify byte budget bounds retained memory."""
        tok = make_tokenizer()
        cache = ChatTokenCache(tok, max_bytes=4096)
        for n in range(40):
            text = f"conversation {n} " + "x" * 200 + MARKER
            self.assertEqual(cache.encode(text), stock_ids(tok, text))
            self.assertLessEqual(cache.retained_bytes, 4096)

    def test_concurrent_conversations(self):
        """Verify concurrent conversations."""
        tok = make_tokenizer()
        cache = ChatTokenCache(tok, max_bytes=8192)
        barrier = threading.Barrier(4)

        # The barrier proves the cache lock is not held during the suffix
        # encode: simultaneous encodes from request threads must proceed.
        class BlockingBackend:
            """Synchronize encodes to detect serialization under the cache lock."""

            def __getattr__(self, name):
                """Delegate attribute access to the wrapped tokenizer backend."""
                return getattr(tok, name)

            def encode(self, text, **kwargs):
                """Encode text through the wrapped backend for the cache regression."""
                barrier.wait(timeout=15)
                return tok.encode(text, **kwargs)

        cache.encode("shared" + MARKER)
        cache.backend = BlockingBackend()

        def conversation(index):
            """Run one conversation and compare its cached ids with stock."""
            text = "shared" + MARKER
            for turn in range(10):
                text += f" branch {index} turn {turn}" + MARKER
                self.assertEqual(cache.encode(text), stock_ids(tok, text))

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(conversation, range(4)))

    def test_lookup_without_markers_is_a_miss(self):
        """Verify lookup without markers is a miss."""
        cache = ChatTokenCache(make_tokenizer(), max_bytes=0)
        self.assertEqual(lookup(cache, "anything"), (None, "", ()))

    def test_unsupported_runtime_states_fall_back(self):
        """Verify unsupported runtime states fall back."""
        tok = make_tokenizer()
        cache = ChatTokenCache(tok)
        tok.enable_truncation(10)
        self.assertIsNone(cache.encode("a"))
        tok.no_truncation()
        tok.enable_padding(length=8)
        self.assertIsNone(cache.encode("a"))
        tok.no_padding()
        tok.encode_special_tokens = True
        self.assertIsNone(cache.encode("a"))
        self.assertIsNone(ChatTokenCache(tok, max_bytes=0).encode("a"))

    def test_overlapping_added_tokens_are_not_cached(self):
        """Verify overlapping added tokens are not cached."""
        tok = make_tokenizer()
        tok.add_special_tokens([AddedToken(MARKER + "long", normalized=False)])
        cache = ChatTokenCache(tok)
        # A boundary inside a longer added token must not be a cache key.
        self.assertNotIn(MARKER, cache.specials.values())
        for text in (MARKER, MARKER + "long", "a" + MARKER + "long"):
            self.assertEqual(cache.encode(text), stock_ids(tok, text))

    def test_disable_spellings_without_transformers(self):
        """Verify disable spellings without transformers."""
        for value in ("0", "false", "no", "FALSE", "NO"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"SGLANG_ENABLE_CHAT_TOKEN_CACHE": value}),
            ):
                # Disabled must return before inspecting a tokenizer.
                self.assertIsNone(ChatTokenCache.for_tokenizer(object()))

    def test_factory_requires_opt_in(self):
        """Do not inspect tokenizers unless the operator enables the cache."""
        from sglang.srt.entrypoints.openai import chat_token_cache as module

        with patch.dict(os.environ, {}, clear=True):
            with patch.object(module, "_build_plan", return_value=None) as plan:
                self.assertIsNone(ChatTokenCache.for_tokenizer(object()))
                plan.assert_not_called()
                self.assertIsNone(ChatTokenCache.for_tokenizer(object(), enabled=True))
                plan.assert_called_once()

    def test_factory_environment_opt_in(self):
        """Keep environment activation for deployments outside the flags file."""
        from sglang.srt.entrypoints.openai import chat_token_cache as module

        with patch.dict(os.environ, {"SGLANG_ENABLE_CHAT_TOKEN_CACHE": "1"}):
            with patch.object(module, "_build_plan", return_value=None) as plan:
                self.assertIsNone(ChatTokenCache.for_tokenizer(object()))
                plan.assert_called_once()

    def test_disable_switch(self):
        """Verify disable switch."""
        try:
            from transformers import PreTrainedTokenizerFast
        except ImportError:
            self.skipTest("transformers is not installed")
        fast = PreTrainedTokenizerFast(tokenizer_object=make_tokenizer())
        if ChatTokenCache.for_tokenizer(fast, enabled=True) is None:
            self.skipTest("this tokenizer wrapper is not supported by the cache")
        with patch.dict(os.environ, {"SGLANG_ENABLE_CHAT_TOKEN_CACHE": "0"}):
            self.assertIsNone(ChatTokenCache.for_tokenizer(fast))


class TestParallelComposition(unittest.TestCase):
    """Check that prefix reuse composes with stock parallel encoding."""

    def test_unknown_encode_kwargs_use_stock(self):
        """Verify unknown encode kwargs use stock."""
        cache = ChatTokenCache(make_tokenizer())
        self.assertIsNone(cache.encode("text", {"unexpected": True}))
        self.assertIsNone(cache.encode("text", {"add_special_tokens": True}))

    def test_cold_parallel_and_warm_suffix_ids(self):
        """Verify cold parallel and warm suffix ids."""
        from sglang.srt.entrypoints.openai import parallel_prompt_encode as stock

        tok = make_tokenizer()
        calls = []

        class Backend:
            """Expose backend calls used by the parallel encoding regression."""

            def __getattr__(self, name):
                """Delegate attribute access to the wrapped tokenizer backend."""
                return getattr(tok, name)

            def encode_batch(self, chunks, **kwargs):
                """Record batched encoding so the test can verify stock composition."""
                calls.append(list(chunks))
                return tok.encode_batch(chunks, **kwargs)

        class Wrapper:
            """Expose a tokenizer interface for the stock parallel encoding path."""

            def encode(self, text, **kwargs):
                """Encode text through the wrapped backend for the cache regression."""
                return tok.encode(text, **kwargs).ids

        wrapper = Wrapper()
        cache = ChatTokenCache(tok, tokenizer=wrapper)
        plan = (Backend(), 0, cache.markers, None, None)
        prefix = ("é漢字 " * 600 + MARKER) * 3
        with (
            patch.object(stock, "_plan_for", return_value=plan),
            patch.object(stock, "_parallel_ok", True),
            patch.dict(
                os.environ,
                {
                    "SGLANG_PARALLEL_PROMPT_ENCODE": "1",
                    "SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS": "2048",
                },
            ),
        ):
            # Cold really reaches stock encode_batch with multiple chunks.
            self.assertEqual(cache.encode(prefix), stock_ids(tok, prefix))
            self.assertEqual(len(calls), 1)
            self.assertGreater(len(calls[0]), 1)
            self.assertEqual(lookup(cache, prefix)[1], prefix)
            # Small suffix uses reuse; large suffix composes with stock again.
            self.assertEqual(
                cache.encode(prefix + "tail"), stock_ids(tok, prefix + "tail")
            )
            self.assertEqual(len(calls), 1)
            suffix = ("another " * 600 + MARKER) * 2
            text = prefix + suffix
            self.assertEqual(cache.encode(text), stock_ids(tok, text))
            self.assertEqual(len(calls), 2)
            self.assertEqual("".join(calls[-1]), suffix)
            self.assertEqual(lookup(cache, text)[1], text)
            self.assertEqual(cache.encode(text), stock_ids(tok, text))
            self.assertEqual(len(calls), 2)


class TestMarkerIndex(unittest.TestCase):
    """Check literal marker matching across edits and shared prefixes."""

    def test_split_markers_plain_text_and_edited_messages(self):
        """Verify split markers plain text and edited messages."""
        tok = make_tokenizer()
        cache = ChatTokenCache(tok)
        texts = (
            "plain text",
            "Unicode é漢字🙂",
            "prefix" + MARKER[:-2],
            "prefix" + MARKER,
            "prefix" + MARKER + "tail",
            "edited" + MARKER + "tail",
            "prefix" + MARKER + "branch",
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(cache.encode(text), stock_ids(tok, text))

    def test_shared_prefixes_and_literal_matching(self):
        """Verify shared prefixes and literal matching."""
        from sglang.srt.entrypoints.openai.chat_token_cache import _marker_pattern

        markers = ("a", "ab", "abc", "a[b", "é|x")
        pattern = _marker_pattern(markers)
        text = "abc ab a a[b é|x"
        self.assertEqual(
            [m.group() for m in pattern.finditer(text)],
            ["abc", "ab", "a", "a[b", "é|x"],
        )
        self.assertIsNone(_marker_pattern(()))


class TestChatTokenCacheFailure(unittest.TestCase):
    """Check stock fallback when cache construction fails."""

    def test_factory_failure_returns_stock_fallback(self):
        """Verify factory failure returns stock fallback."""
        from sglang.srt.entrypoints.openai import chat_token_cache as module

        class BrokenBackend:
            """Expose a backend whose configuration cannot be read."""

            def to_str(self):
                """Raise a backend failure to exercise the stock fallback."""
                raise OSError("backend serialization failed")

        with (
            patch.object(module, "_build_plan", return_value=(BrokenBackend(),)),
            patch.dict(os.environ, {"SGLANG_ENABLE_CHAT_TOKEN_CACHE": "true"}),
            self.assertLogs(module.logger, level="DEBUG") as logs,
        ):
            self.assertIsNone(ChatTokenCache.for_tokenizer(object()))
        self.assertIn("using stock encoding", logs.output[0])

    def test_plan_failure_returns_stock_fallback(self):
        """Verify plan failure returns stock fallback."""
        from sglang.srt.entrypoints.openai import chat_token_cache as module

        with (
            patch.object(
                module, "_build_plan", side_effect=OSError("backend unavailable")
            ),
            patch.dict(os.environ, {"SGLANG_ENABLE_CHAT_TOKEN_CACHE": "true"}),
            self.assertLogs(module.logger, level="DEBUG"),
        ):
            self.assertIsNone(ChatTokenCache.for_tokenizer(object()))


if __name__ == "__main__":
    unittest.main()
