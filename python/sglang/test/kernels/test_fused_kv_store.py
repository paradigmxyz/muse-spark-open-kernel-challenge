"""Which attention backends take the fused QK-norm KV store."""

import importlib.util
import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention import muse_spark_qk_norm_rope_store as fq
from sglang.srt.layers.attention import flashattention_backend as fa
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.test.test_utils import CustomTestCase

FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16


def _pool(dtype=FP8):
    return types.SimpleNamespace(dtype=dtype)


def _fa3(**overrides):
    backend = object.__new__(fa.FlashAttentionBackend)
    fields = dict(
        fa_impl_ver=3,
        use_mla=False,
        fa_skip_kv_cache=False,
        kv_cache_is_mxfp8=False,
        kv_cache_dtype=FP8,
        _kv_shard_pool=None,
        _supports_fp8_store=True,
        _fused_kv_store_enabled=True,
        kv_index_translator=types.SimpleNamespace(is_translating=False),
    )
    fields.update(overrides)
    for name, value in fields.items():
        setattr(backend, name, value)
    return backend


def _trtllm(**overrides):
    backend = object.__new__(TRTLLMHAAttnBackend)
    fields = dict(data_type=FP8, is_xqa_impl=False)
    fields.update(overrides)
    for name, value in fields.items():
        setattr(backend, name, value)
    return backend


class TestSupportsFusedKvStore(CustomTestCase):
    def test_base_declines_and_has_no_cache_loc(self):
        backend = object.__new__(AttentionBackend)
        self.assertFalse(AttentionBackend.supports_fused_kv_store(backend, _pool()))
        self.assertFalse(AttentionBackend.fused_store_sizes_from_qk)
        with self.assertRaises(NotImplementedError):
            AttentionBackend._get_layer_cache_loc(backend, None, None)

    def test_flash_attention(self):
        memory = types.SimpleNamespace(enable_unified_memory=False)
        with mock.patch.object(fa, "get_memory", return_value=memory):
            self.assertTrue(_fa3().supports_fused_kv_store(_pool()))
            self.assertTrue(
                _fa3(kv_cache_dtype=BF16).supports_fused_kv_store(_pool(BF16))
            )
            for overrides in (
                {"fa_impl_ver": 4},
                {"use_mla": True},
                {"fa_skip_kv_cache": True},
                {"kv_cache_is_mxfp8": True},
                {"_kv_shard_pool": object()},
                {"kv_index_translator": types.SimpleNamespace(is_translating=True)},
                {"kv_cache_dtype": BF16},
            ):
                with self.subTest(overrides):
                    self.assertFalse(_fa3(**overrides).supports_fused_kv_store(_pool()))
        self.assertTrue(fa.FlashAttentionBackend.fused_store_sizes_from_qk)

    def test_flash_attention_fp8_needs_sm89(self):
        memory = types.SimpleNamespace(enable_unified_memory=False)
        with mock.patch.object(fa, "get_memory", return_value=memory):
            old = _fa3(_supports_fp8_store=False)
            self.assertFalse(old.supports_fused_kv_store(_pool()))
            old.kv_cache_dtype = BF16
            self.assertTrue(old.supports_fused_kv_store(_pool(BF16)))

    def test_flash_attention_unified_memory_declines(self):
        memory = types.SimpleNamespace(enable_unified_memory=True)
        with mock.patch.object(fa, "get_memory", return_value=memory):
            self.assertFalse(_fa3().supports_fused_kv_store(_pool()))

    def test_trtllm(self):
        self.assertTrue(_trtllm().supports_fused_kv_store(_pool()))
        self.assertTrue(_trtllm(data_type=BF16).supports_fused_kv_store(_pool(BF16)))
        self.assertFalse(_trtllm().supports_fused_kv_store(_pool(BF16)))
        self.assertFalse(_trtllm(is_xqa_impl=True).supports_fused_kv_store(_pool()))
        self.assertTrue(
            _trtllm(data_type=BF16, is_xqa_impl=True).supports_fused_kv_store(
                _pool(BF16)
            )
        )
        self.assertFalse(TRTLLMHAAttnBackend.fused_store_sizes_from_qk)

    def test_fa3_switch_off_keeps_its_own_write(self):
        self.assertFalse(
            _fa3(_fused_kv_store_enabled=False).supports_fused_kv_store(_pool())
        )

    @unittest.skipUnless(
        importlib.util.find_spec("flash_attn_interface"),
        "needs the MUSA FlashAttention",
    )
    def test_musa_declines(self):
        from sglang.srt.hardware_backend.musa.attention.flashattention_backend import (
            MusaFlashAttentionBackend,
        )

        backend = object.__new__(MusaFlashAttentionBackend)
        self.assertFalse(backend.supports_fused_kv_store(_pool()))


class TestLayerCacheLoc(CustomTestCase):
    """A fused store writes a sliding-window layer through the locations
    init_forward_metadata translated, and a full layer through out_cache_loc."""

    def _batch_and_swa_loc(self):
        out = torch.arange(1, 5)
        swa = torch.arange(101, 107)  # padded longer, as a piecewise prefill leaves it
        return types.SimpleNamespace(out_cache_loc=out), swa

    def test_flash_attention(self):
        batch, swa = self._batch_and_swa_loc()
        backend = _fa3(
            use_sliding_window_kv_pool=True,
            token_to_kv_pool=types.SimpleNamespace(
                layers_mapping={0: (0, True), 1: (0, False)}
            ),
            forward_metadata=types.SimpleNamespace(swa_out_cache_loc=swa),
        )
        swa_layer, full_layer = (
            types.SimpleNamespace(layer_id=0),
            types.SimpleNamespace(layer_id=1),
        )
        self.assertTrue(
            torch.equal(backend._get_layer_cache_loc(swa_layer, batch), swa[:4])
        )
        self.assertIs(
            backend._get_layer_cache_loc(full_layer, batch), batch.out_cache_loc
        )
        backend.use_sliding_window_kv_pool = False
        self.assertIs(
            backend._get_layer_cache_loc(swa_layer, batch), batch.out_cache_loc
        )

    def test_trtllm_through_the_base(self):
        batch, swa = self._batch_and_swa_loc()
        backend = _trtllm(
            _swa_kv_pool=types.SimpleNamespace(
                layers_mapping={0: (0, True), 1: (0, False)}
            ),
            forward_metadata=types.SimpleNamespace(swa_out_cache_loc=swa),
        )
        swa_layer, full_layer = (
            types.SimpleNamespace(layer_id=0),
            types.SimpleNamespace(layer_id=1),
        )
        self.assertTrue(
            torch.equal(backend._get_layer_cache_loc(swa_layer, batch), swa[:4])
        )
        self.assertIs(
            backend._get_layer_cache_loc(full_layer, batch), batch.out_cache_loc
        )
        backend.forward_metadata.swa_out_cache_loc = swa[:3]
        with self.assertRaises(AssertionError):
            backend._get_layer_cache_loc(swa_layer, batch)


class TestModelStoreCap(CustomTestCase):
    """The model offers FA3 a FusedKVStore below fq.FUSED_STORE_MAX_ROWS sized rows
    (16 + 2 heads per token: 3,640 tokens; 14 + 2: 4,095 tokens, where the cap's
    strict bound shows) and separate launches from there, and above head_dim 64 at
    any size."""

    def test_cap(self):
        from sglang.srt.models import muse_spark as ms

        attn = object.__new__(ms.MuseSpark1xAttention)
        for name, value in dict(
            attn=types.SimpleNamespace(k_scale=None, v_scale=None),
            layer_idx=0,
            num_kv_heads=2,
            head_dim=64,
        ).items():
            object.__setattr__(attn, name, value)
        pool = types.SimpleNamespace(
            get_key_buffer=lambda i: torch.zeros(8, 2, 64, dtype=FP8),
            get_value_buffer=lambda i: torch.zeros(8, 2, 64, dtype=FP8),
        )
        mode = types.SimpleNamespace(
            is_decode=lambda: True, is_target_verify=lambda: False
        )
        batch = types.SimpleNamespace(forward_mode=mode, dcp_kv_mask=None)
        cases = (
            (16, 3640, 64, True),
            (16, 3641, 64, False),
            (14, 4095, 64, True),
            (14, 4096, 64, False),
            (16, 8, 96, False),
            (16, 8, 128, False),
        )
        for num_heads, tokens, head_dim, offered in cases:
            object.__setattr__(attn, "num_heads", num_heads)
            object.__setattr__(attn, "head_dim", head_dim)
            backend = types.SimpleNamespace(
                supports_fused_kv_store=lambda pool: True,
                fused_store_sizes_from_qk=True,
                _get_layer_cache_loc=lambda layer, fb, n=tokens: torch.zeros(n),
            )
            with (
                self.subTest(num_heads=num_heads, tokens=tokens, head_dim=head_dim),
                mock.patch.object(
                    ms,
                    "get_memory",
                    return_value=types.SimpleNamespace(enable_unified_memory=False),
                ),
                mock.patch.object(ms, "get_attn_backend", return_value=backend),
                mock.patch.object(ms, "get_token_to_kv_pool", return_value=pool),
                mock.patch.object(ms, "is_cp_active", return_value=False),
            ):
                store = attn._fused_kv_store(batch)
                if offered:
                    self.assertIsInstance(store, fq.FusedKVStore)
                    self.assertEqual(store.sizing_heads, num_heads + 2)
                else:
                    self.assertIsNone(store)
        self.assertTrue(3640 * 18 < fq.FUSED_STORE_MAX_ROWS <= 3641 * 18)
        self.assertTrue(4095 * 16 < fq.FUSED_STORE_MAX_ROWS == 4096 * 16)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFusedStoreBits(CustomTestCase):
    """The store sized as the launch without one, against that launch: q, the K
    cache rows and the V cache rows byte for byte, at the BLOCK_M band edges for 16
    q heads, 2 KV heads and head_dim 64 (rows of 18 and 20 per token), and at 3,640
    tokens, the largest the model offers a store."""

    TOKENS = (51, 52, 56, 57, 409, 410, 455, 456, 3640)

    def test_store_matches_the_launch_without_one(self):
        hq, hkv, d = 16, 2, 64
        op = fq.FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=1e-6)
        gen = torch.Generator(device="cuda").manual_seed(0)
        cos_sin = torch.randn(4096, d, device="cuda", generator=gen)
        for tokens in self.TOKENS:
            qkv = torch.randn(
                tokens, (hq + 2 * hkv) * d, device="cuda", generator=gen
            ).to(BF16)
            v = qkv[:, (hq + hkv) * d :]
            positions = torch.randint(0, 4096, (tokens,), device="cuda", generator=gen)
            for dtype in (FP8, BF16):
                for rope in (False, True):
                    with self.subTest(tokens=tokens, dtype=dtype, rope=rope):
                        pos, cs = (positions, cos_sin) if rope else (None, None)
                        q_ref, k_ref = op._forward_triton(qkv, pos, cs)
                        # Slot zero is the padding slot the kernel never writes.
                        slots = (
                            1
                            + torch.randperm(2 * tokens, device="cuda", generator=gen)[
                                :tokens
                            ]
                        )
                        k_cache = torch.zeros(
                            2 * tokens + 1, hkv * d, device="cuda", dtype=dtype
                        )
                        v_cache = torch.zeros_like(k_cache)
                        store = fq.FusedKVStore(
                            k_cache, v_cache, slots, sizing_heads=hq + hkv
                        )
                        q, k = op._forward_triton(qkv, pos, cs, store)
                        for got, want in (
                            (q, q_ref.to(dtype)),
                            (k, k_ref),
                            (k_cache[slots], k_ref.to(dtype)),
                            (v_cache[slots], v.to(dtype)),
                        ):
                            self.assertTrue(
                                torch.equal(
                                    got.view(torch.uint8), want.view(torch.uint8)
                                )
                            )


if __name__ == "__main__":
    unittest.main()
