"""The Muse by-rows paths on the real classes: MuseSparkTextForCausalLM built on CPU as the server builds
it at start-up (a dense layer and a sparse layer, 16 experts, world-1 gloo; CPU stand-ins only for the
CUDA side stream and the rotary kernel), and the decisions and forwards run on its real modules."""

import contextlib
import types
import unittest
from unittest import mock

import torch
from torch import nn

import sglang.srt.layers.linear as linear
import sglang.srt.models.muse_spark as ms
from sglang.srt.configs.muse_spark import MuseSparkTextConfig
from sglang.srt.environ import envs
from sglang.srt.layers.communication import muse_spark_moe_proj_by_rows as by_rows
from sglang.srt.layers.communication import muse_spark_moe_stream_by_rows as sbr
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_forward
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase


def _real_lm(hopper=False):
    config = MuseSparkTextConfig(
        hidden_size=256,
        intermediate_size=512,
        moe_hidden_size=128,  # unlike hidden_size, so the MoE has its pooler and unpooler
        moe_intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_hidden_layers=2,
        mlp_layer_types=[
            "dense",
            "sparse",
        ],  # a dense layer, so _layer_takes' dense branch runs
        num_local_experts=16,
        num_experts_per_tok=2,
        vocab_size=512,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
    )
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(torch.cuda, "Stream", lambda *a, **k: None)
        )
        stack.enter_context(
            mock.patch.object(ms, "get_rope", lambda *a, **k: nn.Identity())
        )
        if (
            hopper
        ):  # the switches are read once, at construction, on the device they run on
            stack.enter_context(mock.patch.object(ms, "is_cuda", lambda: True))
            stack.enter_context(
                mock.patch.object(ms, "get_device_capability", lambda *a: (9, 0))
            )
        return ms.MuseSparkTextForCausalLM(config)


def _moes(lm):
    return [
        layer_.mlp for layer_ in lm.model.language_model.layers if layer_.is_moe_layer
    ]


def _ca(takes):
    return types.SimpleNamespace(disabled=False, should_custom_ar=lambda x: takes)


class TestRealClass(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()
        cls.lm = _real_lm()

    def tearDown(self):
        sbr.end_stream_by_rows()

    def test_reduce_scatter_needs_by_rows(self):
        """S2m's sum is a reduce-scatter only with by-rows on: the rows it keeps are by-rows'."""
        with (
            envs.SGLANG_ENABLE_MUSE_SPARK_MOE_PROJ_BY_ROWS.override(False),
            envs.SGLANG_ENABLE_MUSE_SPARK_MOE_REDUCE_SCATTER.override(True),
        ):
            moes = _moes(_real_lm(hopper=True))
        self.assertTrue(moes)
        self.assertFalse(any(m._reduce_scatter_enabled for m in moes))
        with (
            envs.SGLANG_ENABLE_MUSE_SPARK_MOE_PROJ_BY_ROWS.override(True),
            envs.SGLANG_ENABLE_MUSE_SPARK_MOE_REDUCE_SCATTER.override(True),
        ):
            moes = _moes(_real_lm(hopper=True))
        self.assertTrue(all(m._reduce_scatter_enabled for m in moes))

    def _unpool(self, moe, ca_takes):
        """moe._reduce_and_unpool, the real method, as at TP 2: which sum it took."""
        calls, x = [], torch.randn(16, moe.post_expert_proj.weight.shape[1])
        group = types.SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            ca_comm=_ca(ca_takes),
            reduce_scatter_tensor=lambda out, inp: (
                calls.append("reduce_scatter"),
                out.copy_(inp[: out.shape[0]]),
            ),
            all_gather=lambda s, dim: torch.cat([s, s], dim),
        )
        with (
            mock.patch.object(moe, "tp_size", 2),
            mock.patch.object(by_rows, "_should_proj_by_rows", lambda **kw: True),
            mock.patch.object(
                by_rows, "get_parallel", lambda: types.SimpleNamespace(tp_group=group)
            ),
            mock.patch.object(by_rows, "bf16_gemm_dispatch", lambda a, w, b: a @ w.T),
            mock.patch.object(
                ms, "bf16_gemm_dispatch", lambda a, w, b: a @ w.T
            ),  # CUDA-only op
            mock.patch.object(
                ms,
                "tensor_model_parallel_all_reduce",
                lambda t: calls.append("all_reduce") or t,
            ),
        ):
            moe._reduce_and_unpool(x)
        return calls

    def test_unpool_sum_follows_the_switch_and_the_custom_all_reduce(self):
        with (
            envs.SGLANG_ENABLE_MUSE_SPARK_MOE_PROJ_BY_ROWS.override(True),
            envs.SGLANG_ENABLE_MUSE_SPARK_MOE_REDUCE_SCATTER.override(True),
        ):
            on = _moes(_real_lm(hopper=True))[0]
        with (
            envs.SGLANG_ENABLE_MUSE_SPARK_MOE_PROJ_BY_ROWS.override(False),
            envs.SGLANG_ENABLE_MUSE_SPARK_MOE_REDUCE_SCATTER.override(True),
        ):
            off = _moes(_real_lm(hopper=True))[0]
        self.assertEqual(self._unpool(on, ca_takes=False), ["reduce_scatter"])
        # F1: where stock's all-reduce goes to the custom all-reduce (FP32 accumulation),
        # the rows keep it rather than reduce-scatter in BF16 per hop.
        self.assertEqual(self._unpool(on, ca_takes=True)[0], "all_reduce")
        self.assertEqual(self._unpool(off, ca_takes=False)[0], "all_reduce")

    def test_s2m_checks_the_tensor_stock_all_reduces(self):
        """F1: the custom all-reduce question is asked of the tensor stock's all-reduce would take, the unpadded
        expert output on the TP group, not the padded rows or this rank's shard."""
        seen = []
        x = torch.randn(15, 8)  # 15 rows at TP 2: padded to 16, 8 a rank
        group = types.SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            ca_comm=types.SimpleNamespace(
                disabled=False,
                should_custom_ar=lambda t: (
                    seen.append((tuple(t.shape), t.data_ptr())) or True
                ),
            ),
            reduce_scatter_tensor=lambda out, inp: out.copy_(inp[: out.shape[0]]),
            all_gather=lambda s, dim: torch.cat([s, s], dim),
        )
        with (
            mock.patch.object(by_rows, "_should_proj_by_rows", lambda **kw: True),
            mock.patch.object(
                by_rows, "get_parallel", lambda: types.SimpleNamespace(tp_group=group)
            ),
        ):
            got = by_rows.moe_reduce_scatter_proj_by_rows(
                moe_tp_size=1, x=x, proj=types.SimpleNamespace(weight=torch.eye(8))
            )
        self.assertIsNone(
            got, "the custom all-reduce takes it: stock's all-reduce stays"
        )
        self.assertEqual(seen, [((15, 8), x.data_ptr())])

    def test_every_layer_takes_guard_refuses(self):
        """_layer_takes on the real decoder layers: each guard alone turns it off."""
        layer = next(
            layer_
            for layer_ in self.lm.model.language_model.layers
            if layer_.is_moe_layer
        )
        moe, op = layer.mlp, layer.mlp._routing_op()
        base = [
            mock.patch.object(moe, "_proj_by_rows_enabled", True),
            mock.patch.object(layer, "operator_dtype", torch.bfloat16),
        ]
        flips = {
            "by-rows off": (moe, "_proj_by_rows_enabled", False),
            "fp32 operator": (layer, "operator_dtype", torch.float32),
            "expert TP": (moe, "moe_tp_size", 2),
            "no pooler": (moe, "pre_expert_proj", None),
            "no unpooler": (moe, "post_expert_proj", None),
            "router not fp32": (moe, "router_in_fp32", False),
            "padding mask": (op, "num_valid_tokens", 7),
            "capture buffer": (op, "sol_topk_out", torch.zeros(1)),
            "id map": (op, "local_expert_mapping", torch.zeros(1)),
        }
        with contextlib.ExitStack() as stack:
            for p in base:
                stack.enter_context(p)
            self.assertTrue(sbr._layer_takes(layer), "the baseline takes")
            for name, (obj, attr, value) in flips.items():
                with mock.patch.object(obj, attr, value):
                    self.assertFalse(sbr._layer_takes(layer), name)
            with mock.patch.object(
                moe.gate, "weight", nn.Parameter(moe.gate.weight.to(torch.bfloat16))
            ):
                self.assertFalse(sbr._layer_takes(layer), "gate not fp32")
            dense = next(
                (
                    layer_
                    for layer_ in self.lm.model.language_model.layers
                    if not layer_.is_moe_layer
                ),
                None,
            )
            self.assertIsNotNone(dense, "the config has a dense layer")
            self.assertFalse(sbr._layer_takes(dense), "dense layer")

    def test_attention_sums_into_rows_without_its_all_reduce(self):
        """MuseSpark1xAttention.forward, the real body, with the o sum by rows: o_proj skips
        its all-reduce and the partial goes to exactly one reduce-scatter."""
        attn = self.lm.model.language_model.layers[0].self_attn
        calls, t = [], 3
        q_out = attn.o_proj.input_size

        class FakeAttn(
            nn.Module
        ):  # the attention kernel only; the body around it is real
            def forward(self, q, k, v, fb, save_kv_cache=True):
                return torch.zeros(t, q_out)

        with (
            mock.patch.object(attn, "attn", FakeAttn()),
            mock.patch.object(attn, "rotary_emb", None),
            mock.patch.object(attn, "_fused_qk_norm", None),
            mock.patch.object(
                linear, "get_group_rank_size", lambda g: (0, 2)
            ),  # as at TP 2
            mock.patch.object(attn.o_proj, "input_is_parallel", True),
            mock.patch.object(
                linear,
                "tensor_model_parallel_all_reduce",
                lambda x: calls.append("all_reduce") or x,
            ),
            mock.patch.object(
                ms.get_parallel().tp_group,
                "all_reduce",
                lambda x: calls.append("all_reduce") or x,
            ),
            mock.patch.object(
                ms,
                "o_reduce_scatter_rows",
                lambda p: calls.append("reduce_scatter") or p,
            ),
        ):
            hidden = torch.zeros(t, attn.qkv_proj.input_size)
            batch = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND)
            with get_forward().scoped(moe_o_reduce_scatter=True):
                attn.forward(torch.arange(t), hidden, batch)
            self.assertEqual(calls, ["reduce_scatter"])
            calls.clear()
            attn.forward(torch.arange(t), hidden, batch)
            self.assertEqual(
                calls, ["all_reduce"], "off: stock's all-reduce, no reduce-scatter"
            )

    def test_o_decision_refuses_the_custom_all_reduce(self):
        """F1 for stage 3: enter_stream_by_rows on the real layers reads o_proj's partial shape."""
        layers = self.lm.model.language_model.layers
        seen = []

        def parallel(takes):
            def ca_takes(x):
                seen.append((tuple(x.shape), x.dtype, x.device.type))
                return takes

            g = types.SimpleNamespace(
                world_size=8,
                rank_in_group=0,
                ca_comm=types.SimpleNamespace(
                    disabled=False, should_custom_ar=ca_takes
                ),
            )
            return types.SimpleNamespace(tp_group=g, attn_tp_group=g)

        for takes in (False, True):
            with (
                mock.patch.object(sbr, "_takes", lambda *a: True),
                mock.patch.object(sbr, "_log_first", lambda m: None),
                mock.patch.object(sbr, "get_parallel", lambda: parallel(takes)),
            ):
                sbr.enter_stream_by_rows(
                    True, layers, torch.zeros(4096, 1), None, o_reduce_scatter=True
                )
            self.assertEqual(get_forward().moe_o_reduce_scatter, not takes)
            sbr.end_stream_by_rows()
        o_proj = layers[0].self_attn.o_proj
        self.assertEqual(
            seen[0], ((4096, o_proj.output_size), o_proj.weight.dtype, "meta")
        )

    def test_takes_refuses_attention_context_parallel(self):
        """F2: the rows a rank keeps are its TP rows only when attention's group is the TP group."""
        tp = types.SimpleNamespace(world_size=8, rank_in_group=3)
        for attn, want in (
            (types.SimpleNamespace(world_size=8, rank_in_group=3), True),
            (types.SimpleNamespace(world_size=4, rank_in_group=3), False),
            (types.SimpleNamespace(world_size=8, rank_in_group=1), False),
        ):
            with mock.patch.object(
                sbr,
                "get_parallel",
                lambda attn=attn: types.SimpleNamespace(
                    tp_group=tp, attn_tp_group=attn
                ),
            ):
                self.assertEqual(sbr._attn_group_is_tp(), want)
        layers = self.lm.model.language_model.layers
        stream = types.SimpleNamespace(shape=(16384, 256), is_cuda=True, device="cuda")
        batch = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        for group_ok in (True, False):
            with (
                mock.patch.object(
                    sbr, "get_parallel", lambda: types.SimpleNamespace(tp_group=tp)
                ),
                mock.patch.object(
                    sbr.torch.cuda, "get_device_capability", lambda d: (9, 0)
                ),
                mock.patch.object(
                    sbr, "get_forward", lambda: types.SimpleNamespace(sp_active=False)
                ),
                mock.patch.object(
                    sbr,
                    "get_flags",
                    lambda: types.SimpleNamespace(
                        dp=types.SimpleNamespace(enabled=False)
                    ),
                ),
                mock.patch.object(sbr, "_attn_group_is_tp", lambda: group_ok),
                mock.patch.object(ms, "_use_split_bf16_router", lambda m: True),
                mock.patch.object(sbr, "_layer_takes", lambda layer_: True),
            ):
                self.assertEqual(sbr._takes(True, layers, stream, batch), group_ok)

    def test_a_forward_that_throws_clears_the_flags(self):
        """F3: MuseSpark1xModel.forward, the real body, raising inside a layer after the
        stream went by rows: both flags are off afterwards."""
        model = self.lm.model.language_model

        def boom(*a, **k):
            raise RuntimeError("layer failed")

        with (
            mock.patch.object(sbr, "_takes", lambda *a: True),
            mock.patch.object(sbr, "_o_takes", lambda *a: True),
            mock.patch.object(sbr, "_log_first", lambda m: None),
            mock.patch.object(model.layers[0], "forward", boom),
        ):
            with self.assertRaises(RuntimeError):
                model.forward(
                    torch.zeros(3, dtype=torch.long),
                    torch.arange(3),
                    types.SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                )
        self.assertFalse(get_forward().moe_stream_by_rows)
        self.assertFalse(get_forward().moe_o_reduce_scatter)


if __name__ == "__main__":
    unittest.main()
