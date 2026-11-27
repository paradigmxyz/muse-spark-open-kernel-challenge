"""DFlash verify's draft KV compute on a side stream: off unless Muse Spark's hook
(or the operator) turns it on; a side-stream failure leaves the fused path; the helper
orders any later use of its workspace after a pending side stream; one writer."""

import contextlib
import os
import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.speculative import fused_kv_materialize as fkv
from sglang.srt.arg_groups import muse_spark_hook as hook
from sglang.srt.environ import envs
from sglang.srt.speculative import dflash_worker_v2 as dw
from sglang.test.test_utils import CustomTestCase

SWITCH = "SGLANG_ENABLE_DFLASH_DRAFT_KV_SIDE_STREAM"
MUSE = "MuseSparkForConditionalGeneration"
BF16 = torch.bfloat16


class TestSwitchDefault(CustomTestCase):
    """Every switch in Muse Spark's defaults table: set for Muse Spark, left at its
    default for another model, and an explicit value wins."""

    def _after_hook(self, arch, environ):
        args = types.SimpleNamespace(
            model_path="m",
            trust_remote_code=False,
            revision=None,
            model_config_parser=None,
            quantization=None,
        )
        config = types.SimpleNamespace(architectures=[arch])
        with (
            mock.patch.dict(os.environ, environ, clear=True),
            mock.patch.object(hook, "resolving_view", lambda a: a),
            mock.patch.object(hook, "parse_connector_type", return_value=None),
            mock.patch.object(hook, "get_config", return_value=config),
        ):
            table = hook.MUSE_SPARK_ENV_DEFAULTS
            before = {field.name: field.get() for field, _ in table}
            hook.apply_muse_spark_env_defaults(args)
            return before, {field.name: field.get() for field, _ in table}

    def test_the_side_stream_is_in_the_table(self):
        names = [field.name for field, _ in hook.MUSE_SPARK_ENV_DEFAULTS]
        self.assertIn(SWITCH, names)
        self.assertFalse(envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_SIDE_STREAM.default)

    def test_another_model_keeps_every_default(self):
        before, after = self._after_hook("LlamaForCausalLM", {})
        self.assertEqual(after, before)

    def test_muse_spark_sets_every_switch(self):
        _, after = self._after_hook(MUSE, {})
        want = {field.name: value for field, value in hook.MUSE_SPARK_ENV_DEFAULTS}
        self.assertEqual(after, want)

    def test_an_explicit_value_wins(self):
        table = hook.MUSE_SPARK_ENV_DEFAULTS
        explicit = {field.name: "0" if value else "1" for field, value in table}
        _, after = self._after_hook(MUSE, explicit)
        self.assertEqual(after, {field.name: not value for field, value in table})


class _Stream:
    """A stand-in for a CUDA stream that records what it was asked to wait for."""

    def __init__(self):
        self.waited = []

    def wait_stream(self, other):
        self.waited.append(other)


class TestHelperPairing(CustomTestCase):
    def _helper(self, hint):
        helper = object.__new__(fkv.FusedKVMaterializeHelper)
        helper.max_position_hint = hint
        helper.device = torch.device("cpu")
        helper._pending_stream = None
        return helper

    def test_no_position_hint_declines(self):
        helper = self._helper(None)
        self.assertIsNone(
            helper.start_on_stream(
                _Stream(),
                project=lambda t: t,
                target_hidden=torch.zeros(1, 4),
                positions=torch.zeros(1, dtype=torch.int64),
            )
        )

    def test_materialize_joins_a_pending_stream_first(self):
        helper = self._helper(8)
        side, current = _Stream(), _Stream()
        helper._pending_stream = side
        with mock.patch.object(torch.cuda, "current_stream", return_value=current):
            helper.materialize(
                torch.zeros(0, 4), torch.zeros(0, dtype=torch.int64), None
            )
        self.assertEqual(current.waited, [side])
        self.assertIsNone(helper._pending_stream)


def _worker(helper, stream, pool=None):
    attn = types.SimpleNamespace(k_scale=None, v_scale=None)
    w = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(device=torch.device("cpu")),
        draft_model_runner=types.SimpleNamespace(token_to_kv_pool=pool),
        draft_model=types.SimpleNamespace(
            project_target_hidden=lambda t: t,
            layers=[types.SimpleNamespace(self_attn=types.SimpleNamespace(attn=attn))],
        ),
        _fused_kv_helper=helper,
        _use_fused_kv_materialize=True,
        lilicorr=None,
        draft_parallel_layout=types.SimpleNamespace(tp_group=None, disable_cp=False),
        _draft_kv_stream=stream,
    )
    for name in (
        "_disable_draft_kv_stream",
        "_draft_kv_writer",
        "_append_target_hidden_fused",
        "_prewarm_draft_kv_stream",
    ):
        setattr(w, name, types.MethodType(getattr(dw.DFlashWorkerV2, name), w))
    return w


class TestWorkerFallback(CustomTestCase):
    def _layers(self, n=8):
        return [(0, torch.zeros(n, 1, 4), torch.zeros(n, 1, 4))]

    def test_start_failure_keeps_the_fused_path(self):
        helper = mock.Mock(max_position_hint=8)
        helper.start_on_stream.side_effect = RuntimeError("side stream")
        w = _worker(helper, _Stream())
        with (
            mock.patch.object(torch.cuda, "current_stream", return_value=_Stream()),
            mock.patch.object(dw, "draft_tp_context", contextlib.nullcontext),
        ):
            got = dw.DFlashWorkerV2._start_draft_kv_compute(
                w,
                hidden_states=torch.zeros(8, 4, dtype=BF16),
                positions=torch.zeros(8, dtype=torch.int64),
                num_tokens=8,
            )
        self.assertIsNone(got)
        self.assertIsNone(w._draft_kv_stream)
        self.assertIs(w._fused_kv_helper, helper)
        self.assertTrue(w._use_fused_kv_materialize)

    def test_finish_failure_keeps_the_fused_path(self):
        helper = mock.Mock()
        helper.finish_on_stream.side_effect = RuntimeError("write")
        w = _worker(helper, _Stream())
        w._draft_kv_writer = mock.Mock(wraps=w._draft_kv_writer)
        loc = torch.zeros(1, 8, dtype=torch.int64)
        lens = torch.ones(1, dtype=torch.int32)
        with mock.patch.object(dw, "draft_tp_context", contextlib.nullcontext):
            done = dw.DFlashWorkerV2._finish_draft_kv_compute(
                w, self._layers(), cache_loc_2d=loc, commit_lens=lens
            )
        (flat, loc_2d, commit), _ = w._draft_kv_writer.call_args
        self.assertTrue(torch.equal(flat, loc.reshape(-1)))
        self.assertIs(loc_2d, loc)
        self.assertIs(commit, lens)
        self.assertFalse(done)
        self.assertIsNone(w._draft_kv_stream)
        self.assertIs(w._fused_kv_helper, helper)
        self.assertTrue(w._use_fused_kv_materialize)

    def test_finish_keeps_the_serial_checks(self):
        w = _worker(mock.Mock(), _Stream())
        for loc, lens in (
            (torch.zeros(1, 7, dtype=torch.int64), torch.ones(1, dtype=torch.int32)),
            (torch.zeros(8, dtype=torch.int64), torch.ones(1, dtype=torch.int32)),
            (torch.zeros(2, 4, dtype=torch.int64), torch.ones(1, dtype=torch.int32)),
        ):
            with self.subTest(shape=tuple(loc.shape)), self.assertRaises(ValueError):
                dw.DFlashWorkerV2._finish_draft_kv_compute(
                    w, self._layers(), cache_loc_2d=loc, commit_lens=lens
                )

    def test_prewarm_makes_the_side_streams_workspace(self):
        helper = types.SimpleNamespace(flat_kv_weight_t=torch.zeros(4, 6))
        _worker(helper, None)._prewarm_draft_kv_stream()  # no stream: nothing to do
        side, current, entered, handles = _Stream(), _Stream(), [], []

        @contextlib.contextmanager
        def on(stream):
            entered.append(stream)
            yield

        with (
            mock.patch.object(torch.cuda, "stream", on),
            mock.patch.object(torch.cuda, "current_stream", return_value=current),
            mock.patch.object(
                torch.cuda, "current_blas_handle", lambda: handles.append(entered[-1])
            ),
        ):
            w = _worker(helper, side)
            w._prewarm_draft_kv_stream()
        self.assertEqual(entered, [side])
        self.assertEqual(handles, [side])
        self.assertEqual(current.waited, [side])
        self.assertIs(w._draft_kv_stream, side)
        with (
            mock.patch.object(torch.cuda, "stream", on),
            mock.patch.object(torch.cuda, "current_blas_handle", side_effect=OSError),
        ):
            w._prewarm_draft_kv_stream()
        self.assertIsNone(w._draft_kv_stream)  # a failure clears only the stream
        self.assertIs(w._fused_kv_helper, helper)

    def test_one_writer_for_both_paths(self):
        pool = mock.Mock()
        layers = self._layers()

        def materialize(ctx_hidden, positions, write_layer_kv):
            for layer_idx, k, v in layers:
                write_layer_kv(layer_idx, k, v)

        w = _worker(types.SimpleNamespace(materialize=materialize), None, pool)
        loc_2d = torch.zeros(1, 8, dtype=torch.int64)
        lens = torch.ones(1, dtype=torch.int32)
        w._append_target_hidden_fused(
            torch.zeros(8, 4), torch.zeros(8), loc_2d.reshape(-1), loc_2d, lens
        )
        self.assertEqual(pool.set_kv_buffer_prefix_valid.call_count, 1)
        w._append_target_hidden_fused(
            torch.zeros(8, 4), torch.zeros(8), loc_2d.reshape(-1)
        )
        self.assertEqual(pool.set_kv_buffer.call_count, 1)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestSideStreamBits(CustomTestCase):
    """The committed K and V as BF16 pool bytes, whole pool, against the serial
    materialize, with the side stream busy before its compute, at 1 request of 16
    tokens and 3, 12 and 33 requests of 8 (5 layers, 1 KV head of 128, 8,192 context
    and 4,096 target hidden)."""

    LAYERS, HEADS, DIM, CTX, AUX, SLOTS = 5, 1, 128, 8192, 4096, 4096

    def _pool(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        p = MHATokenToKVPool.__new__(MHATokenToKVPool)
        shape = (self.SLOTS, self.HEADS, self.DIM)
        p.k_buffer = [torch.zeros(shape, device="cuda", dtype=BF16) for _ in range(5)]
        p.v_buffer = [torch.zeros(shape, device="cuda", dtype=BF16) for _ in range(5)]
        p.dtype = p.store_dtype = BF16
        p.start_layer, p.head_num = 0, self.HEADS
        p.head_dim = p.v_head_dim = self.DIM
        p.row_dim = p.v_row_dim = self.HEADS * self.DIM
        return p

    def _worker(self, rotary, stream):
        gen = torch.Generator(device="cuda").manual_seed(3)
        layers = []
        for i in range(self.LAYERS):
            weight = torch.randn(
                self.DIM * self.HEADS * 4, self.CTX, device="cuda", generator=gen
            ).to(BF16)
            k_norm = types.SimpleNamespace(
                weight=torch.rand(self.DIM, device="cuda", generator=gen),
                variance_epsilon=1e-5,
            )
            attn = types.SimpleNamespace(
                num_kv_heads=self.HEADS,
                head_dim=self.DIM,
                rotary_emb=rotary,
                q_size=self.DIM * self.HEADS * 2,
                kv_size=self.DIM * self.HEADS,
                qkv_proj=types.SimpleNamespace(weight=weight * 0.01),
                k_norm=k_norm,
                attn=types.SimpleNamespace(k_scale=None, v_scale=None, layer_id=i),
            )
            layers.append(types.SimpleNamespace(self_attn=attn))
        helper = fkv.FusedKVMaterializeHelper(
            layers=layers,
            rotary_emb=rotary,
            num_kv_heads=self.HEADS,
            head_dim=self.DIM,
            device=torch.device("cuda"),
            max_position_hint=4096,
        )
        w_fc = torch.randn(self.CTX, self.AUX, device="cuda", generator=gen).to(BF16)
        w = _worker(helper, stream, self._pool())
        w.model_runner.device = torch.device("cuda")
        w.draft_model = types.SimpleNamespace(
            project_target_hidden=lambda t: torch.nn.functional.linear(t, w_fc * 0.01),
            layers=layers,
        )
        w._logged_padding_trim = False
        return w

    def test_side_stream_matches_the_serial_materialize(self):
        from sglang.srt.layers.rotary_embedding.factory import get_rope

        rotary = get_rope(self.DIM, self.DIM, 4096, 10000).to("cuda")
        ref, side = (
            self._worker(rotary, None),
            self._worker(rotary, torch.cuda.Stream()),
        )
        gen = torch.Generator(device="cuda").manual_seed(0)
        busy = torch.randn(8192, 8192, device="cuda", generator=gen).to(BF16)
        for bs, block in ((1, 16), (3, 8), (12, 8), (33, 8)):
            with self.subTest(bs=bs, block=block):
                m = bs * block
                hidden = torch.randn(m, self.AUX, device="cuda", generator=gen).to(BF16)
                positions = torch.arange(m, device="cuda", dtype=torch.int64) + 100
                loc = torch.randperm(self.SLOTS, device="cuda", generator=gen)[:m]
                commit = torch.randint(
                    1, block + 1, (bs,), device="cuda", generator=gen
                )
                commit = commit.to(torch.int32)
                dw.DFlashWorkerV2._append_target_hidden_to_draft_kv_by_loc(
                    ref,
                    target_hidden=hidden,
                    cache_loc=loc,
                    cache_loc_2d=loc.view(bs, block),
                    positions=positions,
                    commit_lens=commit,
                )
                # Busy the side stream first, long enough that a finish without its
                # wait very likely reads unwritten workspace.
                with torch.cuda.stream(side._draft_kv_stream):
                    for _ in range(10):
                        torch.mm(busy, busy)
                pending = dw.DFlashWorkerV2._start_draft_kv_compute(
                    side, hidden_states=hidden, positions=positions, num_tokens=m
                )
                self.assertIsNotNone(pending)
                helper = side._fused_kv_helper
                self.assertIs(helper._pending_stream, side._draft_kv_stream)
                self.assertTrue(
                    dw.DFlashWorkerV2._finish_draft_kv_compute(
                        side,
                        pending,
                        cache_loc_2d=loc.view(bs, block),
                        commit_lens=commit,
                    )
                )
                self.assertIsNone(helper._pending_stream)
                torch.cuda.synchronize()
                pools = [w.draft_model_runner.token_to_kv_pool for w in (ref, side)]
                for a, b in zip(
                    pools[0].k_buffer + pools[0].v_buffer,
                    pools[1].k_buffer + pools[1].v_buffer,
                ):
                    self.assertTrue(
                        torch.equal(a.view(torch.int16), b.view(torch.int16))
                    )
                self.assertTrue(any(bool(t.any()) for t in pools[1].k_buffer))

    def test_side_stream_waits_for_the_forward_stream(self):
        from sglang.srt.layers.rotary_embedding.factory import get_rope

        rotary = get_rope(self.DIM, self.DIM, 4096, 10000).to("cuda")
        ref, side = (
            self._worker(rotary, None),
            self._worker(rotary, torch.cuda.Stream()),
        )
        gen = torch.Generator(device="cuda").manual_seed(1)
        bs, block = 3, 8
        m = bs * block
        hidden = torch.randn(m, self.AUX, device="cuda", generator=gen).to(BF16)
        positions = torch.arange(m, device="cuda", dtype=torch.int64) + 100
        loc = torch.randperm(self.SLOTS, device="cuda", generator=gen)[:m]
        commit = torch.full((bs,), block, device="cuda", dtype=torch.int32)
        dw.DFlashWorkerV2._append_target_hidden_to_draft_kv_by_loc(
            ref,
            target_hidden=hidden,
            cache_loc=loc,
            cache_loc_2d=loc.view(bs, block),
            positions=positions,
            commit_lens=commit,
        )
        torch.cuda.synchronize()
        # One side-stream round first, so the raced one makes no first allocation,
        # cuBLAS workspace or launch, each of which can hold the host until the forward
        # stream drains. Then the side pool is cleared.
        warm = dw.DFlashWorkerV2._start_draft_kv_compute(
            side, hidden_states=hidden, positions=positions, num_tokens=m
        )
        self.assertTrue(
            dw.DFlashWorkerV2._finish_draft_kv_compute(
                side, warm, cache_loc_2d=loc.view(bs, block), commit_lens=commit
            )
        )
        pool = side.draft_model_runner.token_to_kv_pool
        for t in pool.k_buffer + pool.v_buffer:
            t.zero_()
        torch.cuda.synchronize()
        # The input is written on the forward stream behind a one-thread spin of about
        # 0.1 s, which leaves the other SMs free, so a side stream that does not wait
        # for the forward stream reads zeros.
        staged = torch.zeros_like(hidden)
        written = torch.cuda.Event()
        torch.cuda._sleep(200_000_000)
        staged.copy_(hidden)
        written.record()
        pending = dw.DFlashWorkerV2._start_draft_kv_compute(
            side, hidden_states=staged, positions=positions, num_tokens=m
        )
        self.assertIsNotNone(pending)
        # Else the race never ran: the input was written before the side work queued.
        self.assertFalse(written.query(), "the forward stream drained before the start")
        self.assertTrue(
            dw.DFlashWorkerV2._finish_draft_kv_compute(
                side, pending, cache_loc_2d=loc.view(bs, block), commit_lens=commit
            )
        )
        torch.cuda.synchronize()
        pools = [w.draft_model_runner.token_to_kv_pool for w in (ref, side)]
        for a, b in zip(
            pools[0].k_buffer + pools[0].v_buffer,
            pools[1].k_buffer + pools[1].v_buffer,
        ):
            self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))


if __name__ == "__main__":
    unittest.main()
