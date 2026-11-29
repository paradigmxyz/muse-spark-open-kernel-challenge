"""The Muse fused QK-norm KV store on an FP8 E4M3 cache behind FlashAttention.

With unity scales the backend writes ``k.to(e4m3)`` / ``v.to(e4m3)`` and casts q
the same way; the fused op must write the same cache bytes and return the same
FP8 q for every BF16 input, including overflow, infinities and NaN.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.models.muse_spark import MuseSpark1xAttention
from sglang.test.test_utils import CustomTestCase

FP8, D, Q_HEADS, KV_HEADS = torch.float8_e4m3fn, 64, 16, 2
WIDTH = 2 * Q_HEADS * D + 2 * KV_HEADS * D
V_COLS = slice(Q_HEADS * D + KV_HEADS * D, Q_HEADS * D + 2 * KV_HEADS * D)


def _layer(window=-1, k_scale=None, v_scale=None):
    layer = SimpleNamespace(layer_id=3, is_cross_attention=False, head_dim=D)
    layer.v_head_dim, layer.tp_k_head_num, layer.tp_v_head_num = D, KV_HEADS, KV_HEADS
    layer.sliding_window_size, layer.k_scale, layer.v_scale = window, k_scale, v_scale
    return layer


def _backend(dtype=FP8, mxfp8=False, swa=False):
    kv = tuple(torch.zeros(64, KV_HEADS, D, dtype=dtype) for _ in "kv")
    b = SimpleNamespace(kv_cache_dtype=dtype, kv_cache_is_mxfp8=mxfp8, use_mla=False)
    b._kv_shard_pool, b.fa_skip_kv_cache = None, False
    b.use_sliding_window_kv_pool = swa
    b.kv_index_translator = SimpleNamespace(is_translating=False)
    swa_loc = torch.tensor([7, 8, 9]) if swa else None
    b.forward_metadata = SimpleNamespace(swa_out_cache_loc=swa_loc)
    b.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda layer_id: kv)
    return b


def _batch(mode="verify"):
    b = SimpleNamespace(out_cache_loc=torch.tensor([1, 2, 3]), dcp_kv_mask=None)
    b.out_cache_loc_is_physical, b.attn_cp_metadata = True, None
    b.forward_mode = SimpleNamespace(is_context_parallel_extend=lambda: False)
    b.forward_mode.is_decode = lambda: mode == "decode"
    b.forward_mode.is_target_verify = lambda: mode == "verify"
    return b


def _write_buffers(backend, layer, **kwargs):
    return FlashAttentionBackend.get_fused_kv_write_buffers(
        backend, layer, _batch(), **kwargs
    )


class TestFlashAttentionFusedKvWriteBuffers(CustomTestCase):
    def test_fp8_only_as_an_allowed_plain_cast_bf16_unchanged(self):
        k, v, loc = _write_buffers(_backend(), _layer(), allow_fp8=True)
        self.assertEqual(k.dtype, FP8)
        self.assertEqual(v.shape, (64, KV_HEADS, D))
        self.assertEqual(loc.tolist(), [1, 2, 3])
        # (backend, layer, allow_fp8 or None to omit it, buffer dtype or None)
        for backend, layer, allow, want in (
            (_backend(), _layer(), None, None),
            (_backend(torch.bfloat16), _layer(), False, torch.bfloat16),
            (_backend(torch.bfloat16), _layer(), True, torch.bfloat16),
            (_backend(mxfp8=True), _layer(), True, None),
            (_backend(), _layer(k_scale=torch.ones(1)), True, None),
            (_backend(), _layer(v_scale=torch.ones(1)), True, None),
        ):
            kwargs = {} if allow is None else {"allow_fp8": allow}
            got = _write_buffers(backend, layer, **kwargs)
            self.assertEqual(got and got[0].dtype, want, (backend, layer, allow))

    def test_sliding_layer_writes_swa_slots(self):
        for window, want in ((127, [7, 8, 9]), (-1, [1, 2, 3])):
            loc = _write_buffers(_backend(swa=True), _layer(window), allow_fp8=True)[2]
            self.assertEqual(loc.tolist(), want)


class TestMuseBackendKvStore(CustomTestCase):
    def test_decode_and_verify_with_unity_scales_only(self):
        for mode, k_scale, fused in (
            ("decode", None, True),
            ("verify", None, True),
            ("extend", None, False),
            ("verify", torch.ones(1), False),
        ):
            calls = []

            def get(layer, forward_batch, *, allow_fp8=False):
                calls.append(allow_fp8)
                k = torch.zeros(16, KV_HEADS, D, dtype=FP8)
                return k, k.clone(), forward_batch.out_cache_loc

            attn = MuseSpark1xAttention.__new__(MuseSpark1xAttention)
            torch.nn.Module.__init__(attn)
            attn.attn = SimpleNamespace(k_scale=k_scale, v_scale=None)
            backend = SimpleNamespace(get_fused_kv_write_buffers=get)
            got = attn._backend_kv_store(backend, _batch(mode))
            self.assertEqual(got is not None, fused, mode)
            self.assertEqual(calls, [True] if fused else [], mode)
            if fused:
                self.assertEqual(got[0].shape, (16, KV_HEADS * D))


def _fused_op():
    from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (
        FusedQKNorm,
    )

    return FusedQKNorm(head_dim=D, num_q_heads=Q_HEADS, num_kv_heads=KV_HEADS, eps=1e-6)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestFusedStoreMatchesBackendCast(CustomTestCase):
    """The fused op's cache bytes and FP8 q equal the backend's separate casts."""

    def _case(self, rows, rope, slots=4096, v_values=None):
        from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl

        g = torch.Generator(device="cuda").manual_seed(rows)
        cuda = {"device": "cuda", "generator": g}
        qkv = (torch.randn(rows, WIDTH, **cuda) * 3).to(torch.bfloat16)
        if v_values is not None:
            qkv[:, V_COLS] = v_values.view(rows, KV_HEADS * D)
        positions = torch.randint(0, 8192, (rows,), **cuda)
        cos_sin = torch.randn(8192, D, **cuda) if rope else None
        pos = positions if rope else None
        # Distinct live slots, the last rows as CUDA-graph padding (slot 0).
        loc = torch.randperm(slots - 1, **cuda)[:rows] + 1
        if v_values is None:
            loc[rows - rows // 4 :] = 0
        op = _fused_op()
        ref_k, ref_v = (
            torch.randint(0, 256, (slots, KV_HEADS * D), **cuda).to(torch.uint8)
            for _ in "kv"
        )
        got_k, got_v = ref_k.clone(), ref_v.clone()
        q, k = op(qkv, pos, cos_sin)
        k8, v8 = (t.to(FP8).view(torch.uint8) for t in (k, qkv[:, V_COLS]))
        _set_kv_buffer_impl(
            k8, v8, ref_k, ref_v, loc, KV_HEADS * D, torch.uint8, torch.cuda, slots
        )
        ref_q = q.to(FP8)
        store = (got_k.view(FP8), got_v.view(FP8), loc)
        got_q, _ = op(qkv, pos, cos_sin, kv_store=store, saturate_fp8=False)
        live = loc[loc != 0]
        self.assertEqual(got_q.dtype, FP8)
        self.assertTrue(torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)))
        self.assertTrue(torch.equal(got_k[live], ref_k[live]))
        self.assertTrue(torch.equal(got_v[live], ref_v[live]))
        # Rows no live token writes are untouched by the fused op.
        untouched = torch.ones(slots, dtype=torch.bool, device="cuda")
        untouched[loc] = False
        self.assertTrue(torch.equal(got_k[untouched], ref_k[untouched]))

    def test_every_bf16_value(self):
        # All 65,536 BF16 bit patterns as V: subnormals, ties, 448..480 and
        # beyond, +-inf and NaNs of both signs.
        values = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda")
        values = values.to(torch.int16).view(torch.bfloat16)
        rows = values.numel() // (KV_HEADS * D)
        for rope in (True, False):
            with self.subTest(rope=rope):
                self._case(rows, rope, slots=2 * rows, v_values=values)

    def test_saturating_default_unchanged(self):
        op = _fused_op()
        qkv = torch.randn(4, WIDTH, device="cuda").to(torch.bfloat16) * 1000
        loc = torch.arange(1, 5, device="cuda")
        got = [torch.zeros(8, KV_HEADS * D, device="cuda", dtype=FP8) for _ in "kv"]
        ref = [t.clone() for t in got]
        op(qkv, kv_store=(*got, loc))
        op.forward_native(qkv, kv_store=(*ref, loc))
        for a, b in zip(got, ref):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
        self.assertFalse(torch.isnan(got[1].float()).any())

    def test_rows(self):
        for rows in (1, 7, 8, 28, 32, 112, 224, 256):
            for rope in (True, False):
                with self.subTest(rows=rows, rope=rope):
                    self._case(rows, rope)


if __name__ == "__main__":
    unittest.main()
