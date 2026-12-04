"""Explicit attention-layer opt-in and pool hook dispatch of the fused FP8 KV store.

PoolHookDispatch executes the real ``MHATokenToKVPool._set_kv_buffer_fused_fp8``
and patches only its writer and capability boundaries.
"""

import types
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache import memory_pool


class FusedFp8KvStoreOptInTest(unittest.TestCase):
    def test_attention_requires_explicit_opt_in(self):
        stock = RadixAttention(2, 64, 0.125, 2, 0)
        enabled = RadixAttention(2, 64, 0.125, 2, 0, use_fused_fp8_kv_store=True)
        self.assertFalse(stock.use_fused_fp8_kv_store)
        self.assertTrue(enabled.use_fused_fp8_kv_store)

    def test_pool_dispatch_respects_attention_opt_in(self):
        pool = SimpleNamespace(
            _check_physical_write_loc=Mock(),
            size=32,
            page_size=1,
            start_layer=0,
            is_quantized_kv_cache=False,
            dtype=torch.float8_e4m3fn,
            store_dtype=torch.float8_e4m3fn,
            use_hnd=False,
            _set_kv_buffer_fused_fp8=Mock(return_value=True),
            _store_kv_layer=Mock(),
        )
        k = torch.ones(1, 2, 64, dtype=torch.bfloat16)
        loc = torch.tensor([0], dtype=torch.int64)
        for opted_in, fused_accepts in ((False, True), (True, True), (True, False)):
            layer = RadixAttention(2, 64, 0.125, 2, 0, use_fused_fp8_kv_store=opted_in)
            pool._set_kv_buffer_fused_fp8.reset_mock()
            pool._set_kv_buffer_fused_fp8.return_value = fused_accepts
            pool._store_kv_layer.reset_mock()
            with patch.object(memory_pool, "maybe_detect_oob"):
                memory_pool.MHATokenToKVPool.set_kv_buffer(pool, layer, loc, k, k)
            self.assertEqual(pool._set_kv_buffer_fused_fp8.call_count, int(opted_in))
            self.assertEqual(
                pool._store_kv_layer.call_count,
                int(not (opted_in and fused_accepts)),
            )


class PoolHookDispatch(unittest.TestCase):
    """The ``memory_pool`` hook dispatch: the eligible geometry fuses and
    every other one stays on the unmodified stock path."""

    @staticmethod
    def _hook():
        """Execute the real pool method; patch only its external boundaries."""
        from sglang.srt.mem_cache import memory_pool

        calls = []
        probe = types.SimpleNamespace(answer=True, can_use=True)

        def try_cast_store(*args, **kwargs):
            calls.append((args, kwargs))
            return probe.answer

        def hook(pool, *args):
            with (
                mock.patch.object(memory_pool, "_is_cuda", True),
                mock.patch.object(
                    memory_pool, "can_use_store_cache", lambda *args: probe.can_use
                ),
                mock.patch.object(memory_pool, "try_cast_store", try_cast_store),
            ):
                return memory_pool.MHATokenToKVPool._set_kv_buffer_fused_fp8(
                    pool, *args
                )

        return hook, calls, probe

    def _pool(self, **over):
        pool = types.SimpleNamespace(
            device="cuda",
            size=39,
            page_size=1,
            kv_cache_layout="nhd",
            dtype=torch.float8_e4m3fn,
            store_dtype=torch.uint8,
            row_dim=128,
            v_row_dim=96,
            k_buffer=[torch.zeros(40, 128, dtype=torch.uint8)],
            v_buffer=[torch.zeros(40, 96, dtype=torch.uint8)],
            device_module=types.SimpleNamespace(
                is_current_stream_capturing=lambda: False
            ),
        )
        for key, value in over.items():
            setattr(pool, key, value)
        return pool

    def _args(self):
        return (
            0,
            torch.arange(4, dtype=torch.int64),
            torch.randn(4, 128, dtype=torch.bfloat16),
            torch.randn(4, 96, dtype=torch.bfloat16),
            None,
            None,
            None,
        )

    def test_eligible_geometry_calls_the_fused_path(self):
        hook, calls, _ = self._hook()
        pool = self._pool()
        self.assertTrue(hook(pool, *self._args()))
        ((args, kwargs),) = calls
        self.assertIs(args[2], pool.k_buffer[0])
        self.assertIs(args[3], pool.v_buffer[0])
        self.assertEqual(kwargs["row_bytes"], 128)
        self.assertEqual(kwargs["v_row_bytes"], 96)
        self.assertEqual(kwargs["size_limit"], 40)

    def test_ineligible_geometry_returns_false(self):
        hook, calls, _ = self._hook()
        mask = torch.zeros(4, dtype=torch.bool)
        for over, dcp in (
            (dict(device="cpu", device_module=object()), None),
            (dict(kv_cache_layout="hnd"), None),
            (dict(kv_cache_layout="vectorized_5d"), None),
            (dict(store_dtype=torch.float8_e4m3fn), None),
            (dict(dtype=torch.bfloat16), None),
            (dict(), mask),
        ):
            pool = self._pool(**over)
            args = list(self._args())
            args[-1] = dcp
            self.assertFalse(hook(pool, *args), (over, dcp))
        self.assertEqual(calls, [])

    def test_false_from_the_module_keeps_stock(self):
        hook, calls, probe = self._hook()
        probe.answer = False
        self.assertFalse(hook(self._pool(), *self._args()))
        self.assertEqual(len(calls), 1)

    def test_cold_capture_skips_the_writer_probe(self):
        hook, calls, probe = self._hook()
        probe.can_use = False
        pool = self._pool()
        self.assertFalse(hook(pool, *self._args()))
        pool.device_module.is_current_stream_capturing = lambda: True
        self.assertTrue(hook(pool, *self._args()))
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
