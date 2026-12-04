"""Tests for srt/layers/muse_spark/muse_spark_marlin_prefill_moe.py (Muse NVFP4 prefill MoE on Marlin).

The layout tests check that the dequantization kernel inverts what
``prepare_moe_nvfp4_layer_for_marlin`` stores: the block scales go through the real
marlin_utils_fp4 helpers, and the weights through ``gptq_marlin_repack`` on an SM90
GPU, or else through the Marlin reference packer of sglang.test.test_marlin_utils
with the Triton kernel run by the Triton interpreter on CPU.
The tests that run the whole path (CUDA graph capture, reference GEMMs) need SM90.
The rank-contract tests (decision equality across ranks, loud refusal of a rank
whose preparation falls outside the contract, and a per-step gate that reads no
rank-varying source) all run on CPU with stand-in tensors.

Run: python -m unittest sglang.test.test_muse_spark_marlin_prefill_moe
"""

import contextlib
import math
import os
import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.muse_spark import muse_spark_marlin_prefill_moe as prefill_moe
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    _permute_moe_fp4_scales_for_marlin,
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.test_marlin_utils import get_weight_perm, marlin_weights

ON_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
DEVICE = "cuda" if ON_SM90 else "cpu"
ENV = "SGLANG_MUSE_PREFILL_MOE_DISABLE"
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])


def _fb(mode):
    """Stand-in for ForwardBatch with only the field use_for reads."""
    return types.SimpleNamespace(forward_mode=mode)


# Small Muse-like expert layer: hidden 256, intermediate 128, 4 local experts.
EXPERTS, HIDDEN, INTER, TOP_K = 4, 256, 128, 4

# An arbitrary cost-model threshold for the decision tests, and a token count
# above every threshold used here: the gate logic is what is exercised, so the
# numbers are picked neutral — any other values would test the same thing.
GATE, ABOVE = 2048, 1 << 20


@contextlib.contextmanager
def _cost_threshold(tokens=GATE):
    """Control cost inputs without overriding the production admission policy."""
    with (
        mock.patch.dict(os.environ, {ENV: "0"}),
        mock.patch.object(prefill_moe, "_sm90_device_rates", return_value=(1e12, 1e12)),
        mock.patch.object(prefill_moe, "min_tokens_for", return_value=tokens) as cost,
    ):
        yield cost


def _checkpoint(n, k, gen):
    """ModelOpt NVFP4 tensors of one projection, plus their exact Marlin BF16 decode."""
    q = torch.randint(0, 16, (EXPERTS, n, k), generator=gen, dtype=torch.uint8)
    packed = q[..., 0::2] | (q[..., 1::2] << 4)
    # Block scales across 2**-9..2**3: some fall below 1/64, where Marlin's BF16
    # decode underflows to zero.
    log2 = torch.rand((EXPERTS, n, k // 16), generator=gen) * 12 - 9
    scale = torch.exp2(log2).to(torch.float8_e4m3fn)
    s = scale.float()
    s_dec = torch.where(s >= 2.0**-6, s * 128, torch.zeros_like(s))
    w_ref = (E2M1[q.long()] * s_dec.repeat_interleave(16, dim=-1)).to(torch.bfloat16)
    return packed, scale, w_ref


def _marlin_weight(packed, n, k):
    """int32 [E, k/16, 2n] as _repack_moe_fp4_weight_for_marlin lays it out."""
    q = torch.stack([packed & 15, packed >> 4], dim=-1).flatten(-2).to(torch.int32)
    ref = torch.stack(
        [
            marlin_weights(q[e].T.contiguous(), k, n, 4, get_weight_perm(4))
            for e in range(EXPERTS)
        ]
    )
    if not ON_SM90:
        return ref
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        _repack_moe_fp4_weight_for_marlin,
    )

    perm = torch.empty(0, dtype=torch.int, device="cuda")
    out = _repack_moe_fp4_weight_for_marlin(
        packed.cuda(), num_experts=EXPERTS, size_n=n, size_k=k, perm=perm
    )
    assert torch.equal(out.cpu(), ref), (
        "gptq_marlin_repack no longer matches the Marlin reference packer"
    )
    return out


def _marlin_scale(scale, n, k):
    out = _permute_moe_fp4_scales_for_marlin(
        scale.to(torch.bfloat16),
        num_experts=EXPERTS,
        size_n=n,
        size_k=k,
        group_size=16,
        process_scales=nvfp4_marlin_process_scales,
    )
    return out.to(DEVICE)


def _dequant(qweight, scales, out, offs, **kw):
    if ON_SM90:
        prefill_moe.dequant_chunk(qweight, scales, out, offs, **kw)
        return
    from triton.runtime.interpreter import InterpretedFunction

    interpreted = InterpretedFunction(prefill_moe._dequant_kernel.fn)
    with mock.patch.object(prefill_moe, "_dequant_kernel", interpreted):
        prefill_moe.dequant_chunk(qweight, scales, out, offs, **kw)


class TestMarlinLayoutInverse(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(0)
        # Expert 1 has no rows: the kernel must leave its slice untouched.
        self.offs = torch.tensor([3, 3, 9, 12], dtype=torch.int32, device=DEVICE)

    def _check(self, n, k, chunks):
        packed, scale, w_ref = _checkpoint(n, k, self.gen)
        qweight, scales = _marlin_weight(packed, n, k), _marlin_scale(scale, n, k)
        for rows, half, base0, base1 in chunks:
            out = torch.full(
                (EXPERTS, rows, k), float("nan"), dtype=torch.bfloat16, device=DEVICE
            )
            _dequant(
                qweight,
                scales,
                out,
                self.offs,
                n_full=n,
                half=half,
                base0=base0,
                base1=base1,
            )
            want = torch.cat(
                [w_ref[:, base0 : base0 + half], w_ref[:, base1 : base1 + rows - half]],
                dim=1,
            )
            got = out.cpu()
            for e in (0, 2, 3):
                self.assertTrue(
                    torch.equal(got[e], want[e]),
                    f"expert {e} chunk {(rows, half, base0, base1)}",
                )
            self.assertTrue(got[1].isnan().all(), "an expert without rows was written")

    def test_w13_gate_up_chunks(self):
        n = 2 * INTER
        # Whole matrix, then two chunks that each pair gate rows with the matching up
        # rows.
        self._check(
            n,
            HIDDEN,
            [(n, INTER, 0, INTER), (INTER, 64, 0, INTER), (INTER, 64, 64, INTER + 64)],
        )

    def test_w2_column_chunks(self):
        self._check(HIDDEN, INTER, [(HIDDEN, HIDDEN, 0, 0), (128, 128, 128, 0)])

    def test_global_scale(self):
        gs = torch.rand(EXPERTS, generator=self.gen) * 1e-3 + 1e-5
        layer = types.SimpleNamespace(
            w13_weight_scale_2=nvfp4_marlin_process_global_scale(gs.to(torch.bfloat16)),
            w2_weight_scale_2=nvfp4_marlin_process_global_scale(
                (2 * gs).to(torch.bfloat16)
            ),
        )
        g1, g2 = prefill_moe.global_scales(layer)
        self.assertTrue(
            torch.equal(g1.float(), gs.to(torch.bfloat16).float() * 2.0**-7)
        )
        self.assertTrue(
            torch.equal(g2.float(), (2 * gs).to(torch.bfloat16).float() * 2.0**-7)
        )


def _scales_only_layer():
    return types.SimpleNamespace(
        w13_weight=types.SimpleNamespace(device=torch.device("cpu")),
        num_local_experts=EXPERTS,
        global_num_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        top_k=TOP_K,
        w13_weight_scale_2=torch.ones(EXPERTS, dtype=torch.bfloat16),
        w2_weight_scale_2=torch.ones(EXPERTS, dtype=torch.bfloat16),
    )


def _fake_marlin_layer(scale_value=1.0):
    """A layer the REAL ``_unsupported_reason`` accepts, without a GPU.

    The six Marlin tensors are stand-ins with only the fields the checker reads
    (``device.type``, ``shape``, ``dtype``); their shapes are exactly what TP/EP
    partitioning leaves on every rank of a healthy group. ``scale_value`` varies
    the expert values the way EP does across ranks: the decision must not care.
    Each layer gets its own device stand-in, so a test can report a different
    capability per rank by keying on ``id(tensor.device)``.
    """

    def fake(shape, dtype):
        return types.SimpleNamespace(
            device=types.SimpleNamespace(type="cuda"), shape=shape, dtype=dtype
        )

    return types.SimpleNamespace(
        num_local_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        top_k=TOP_K,
        global_num_experts=EXPERTS,
        moe_tp_size=1,
        w13_weight=fake((EXPERTS, HIDDEN // 16, 4 * INTER), torch.int32),
        w2_weight=fake((EXPERTS, INTER // 16, 2 * HIDDEN), torch.int32),
        w13_weight_scale=fake((EXPERTS, HIDDEN // 16, 2 * INTER), torch.float8_e4m3fn),
        w2_weight_scale=fake((EXPERTS, INTER // 16, HIDDEN), torch.float8_e4m3fn),
        w13_weight_scale_2=torch.full((EXPERTS,), scale_value, dtype=torch.bfloat16),
        w2_weight_scale_2=torch.full((EXPERTS,), scale_value, dtype=torch.bfloat16),
    )


def routing(tokens, top_k, experts, global_experts, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.rand((tokens, global_experts), generator=g).topk(top_k, dim=1).indices
    ids = torch.where(ids < experts, ids, -1).to(torch.int32).contiguous()
    s = torch.rand((tokens, top_k), generator=g) + 0.05
    return ids.to(DEVICE), (s / s.sum(1, keepdim=True)).contiguous().to(DEVICE)


def norm_params(hidden, seed, weight_first):
    g = torch.Generator().manual_seed(seed)
    w = (1 + 0.25 * torch.randn((hidden,), generator=g)).to(torch.bfloat16)
    return dict(norm_weight=w.to(DEVICE), eps=1e-6, weight_first=weight_first)


def scales(experts, exact, seed):
    """Per-expert BF16 global scales; ``exact`` = powers of two, else full mantissas."""
    g = torch.Generator().manual_seed(seed)
    e = torch.arange(experts, dtype=torch.float32)
    if exact:
        return torch.exp2(-3 - e % 4).to(dtype=torch.bfloat16, device=DEVICE)
    return ((1 + torch.randint(0, 128, (experts,), generator=g) / 128) * 0.37).to(
        dtype=torch.bfloat16, device=DEVICE
    )


def same_bytes(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def stock_finalize(expert_outputs, scores, norm, ids):
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    return fused_post_expert_norm_weighted_sum(
        expert_outputs, scores, slot_expert_ids=ids, **norm
    )


@unittest.skipUnless(ON_SM90, "needs an SM90 GPU")
class TestV4Finalize(unittest.TestCase):
    def run_case(self, tokens, top_k, experts, hidden, nch, weight_first, exact, seed):
        ids, s = routing(tokens, top_k, experts, max(2 * experts, 2 * top_k), seed)
        order = prefill_moe._expert_order(ids, experts)
        rows = tokens * top_k
        g = torch.Generator().manual_seed(seed + 1)
        cw = hidden // nch
        ys = [
            (torch.randn((rows + 1, cw), generator=g) * 3).to(
                dtype=torch.bfloat16, device=DEVICE
            )
            for _ in range(nch)
        ]
        live = int(order.offs[-1]) if experts else 0
        for y in ys:  # rows past the live ones are never meant to be read
            y[live:] = float("nan")
        g2 = scales(experts, exact, seed)
        norm = norm_params(hidden, seed, weight_first)
        out = torch.full(
            (rows + 1, hidden), float("nan"), dtype=torch.bfloat16, device=DEVICE
        )
        moves = dict(
            perm=order.perm, sorted_ids=order.key_sorted, offs=order.offs, rows=rows
        )
        for c, y in enumerate(ys):
            prefill_moe._row_pass(
                prefill_moe._RowOp.SCATTER,
                y,
                out,
                cols=cw,
                dst_col0=c * cw,
                scale=g2,
                **moves,
            )
        ref = stock_finalize(out[:rows].view(tokens, top_k, hidden), s, norm, ids)
        got = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=DEVICE
        )
        prefill_moe.finalize_sorted_rows(ys, order.slot_row, ids, g2, s, got, **norm)
        self.assertTrue(ref.isfinite().all())
        self.assertTrue(
            same_bytes(ref, got), (tokens, hidden, nch, weight_first, exact)
        )

    def test_chunkings_and_norm_forms(self):
        cases = [
            (9, 4, 3, 256, 1, True, True),
            (9, 4, 3, 256, 2, True, False),
            (17, 8, 4, 256, 4, False, False),
            (13, 4, 5, 192, 3, True, False),
            (6, 8, 2, 128, 2, False, True),
            (33, 8, 4, 512, 4, True, False),
        ]
        for i, case in enumerate(cases):
            self.run_case(*case, seed=100 + i)

    def test_rejects_unsupported_chunking(self):
        ids, s = routing(4, 2, 2, 4, 7)
        order = prefill_moe._expert_order(ids, 2)
        ys = [
            torch.zeros((9, 32), dtype=torch.bfloat16, device=DEVICE) for _ in range(5)
        ]
        out = torch.empty((4, 160), dtype=torch.bfloat16, device=DEVICE)
        with self.assertRaises(ValueError):
            prefill_moe.finalize_sorted_rows(
                ys,
                order.slot_row,
                ids,
                scales(2, True, 0),
                s,
                out,
                **norm_params(160, 0, True),
            )


class TestDecision(unittest.TestCase):
    def test_default_uses_cost_crossover(self):
        layer = _scales_only_layer()
        with (
            _cost_threshold() as cost,
            mock.patch.object(prefill_moe, "_unsupported_reason", return_value=None),
        ):
            os.environ.pop(ENV, None)
            prefill_moe.prepare(layer)
        cost.assert_called_once()
        self.assertEqual(layer._prefill_moe_min_tokens, GATE)
        self.assertFalse(prefill_moe.use_for(layer, 1, _fb(ForwardMode.EXTEND)))

    def test_disable_bypasses_cost_model(self):
        layer = _scales_only_layer()
        with _cost_threshold() as cost:
            os.environ[ENV] = "true"
            prefill_moe.prepare(layer)
        cost.assert_not_called()
        self.assertFalse(prefill_moe.use_for(layer, ABOVE, _fb(ForwardMode.EXTEND)))

    def test_memory_rate_uses_clock_and_bus(self):
        self.assertEqual(prefill_moe._dram_rate(1000000, 1024), 172.8e9)
        self.assertEqual(prefill_moe._dram_rate(2000000, 512), 172.8e9)
        self.assertEqual(prefill_moe._dram_rate(1000000, 512), 86.4e9)

    def test_invalid_memory_metadata_retains_marlin(self):
        for value in (0, -1, None, "unknown", float("nan"), float("inf")):
            self.assertIsNone(prefill_moe._dram_rate(value, 512))
            self.assertIsNone(prefill_moe._dram_rate(1000000, value))

    def test_sm90_fixture_topology_on_cpu(self):
        # Exercise the SAME fixture used by TestPathOnSM90. Only CUDA/layout
        # boundaries are doubles; the topology fields and guard are real.
        def marlin_tensor(n, k, dtype, width):
            return types.SimpleNamespace(
                device=types.SimpleNamespace(type="cuda"),
                shape=(EXPERTS, k // 16, width * n),
                dtype=dtype,
            )

        with (
            mock.patch.object(torch.Tensor, "cuda", lambda tensor: tensor),
            mock.patch(
                __name__ + "._marlin_weight",
                side_effect=lambda p, n, k: marlin_tensor(n, k, torch.int32, 2),
            ),
            mock.patch(
                __name__ + "._marlin_scale",
                side_effect=lambda s, n, k: marlin_tensor(n, k, torch.float8_e4m3fn, 1),
            ),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            mock.patch.object(prefill_moe, "_grouped_mm_fn", return_value=object()),
        ):
            layer, _, _ = _sm90_layer(torch.Generator().manual_seed(1))
            self.assertEqual(layer.moe_tp_size, 1)
            self.assertIsNone(prefill_moe._unsupported_reason(layer))

    def test_threshold_and_per_layer_state(self):
        a, b = _scales_only_layer(), _scales_only_layer()
        reasons = {id(a): None, id(b): "unsupported"}
        with (
            _cost_threshold() as cost,
            mock.patch.object(
                prefill_moe, "_unsupported_reason", lambda layer: reasons[id(layer)]
            ),
        ):
            prefill_moe.prepare(a)
            prefill_moe.prepare(b)
            self.assertFalse(prefill_moe.use_for(a, GATE - 1, _fb(ForwardMode.EXTEND)))
            self.assertTrue(prefill_moe.use_for(a, GATE, _fb(ForwardMode.EXTEND)))
            self.assertFalse(prefill_moe.use_for(b, ABOVE, _fb(ForwardMode.EXTEND)))
            # Each layer keeps its own decision: re-preparing b does not touch a.
            reasons[id(b)] = None
            cost.return_value = GATE // 2
            prefill_moe.prepare(b)
            self.assertTrue(prefill_moe.use_for(b, GATE // 2, _fb(ForwardMode.EXTEND)))
            self.assertFalse(prefill_moe.use_for(a, GATE // 2, _fb(ForwardMode.EXTEND)))
            os.environ[ENV] = "1"
            prefill_moe.prepare(a)
            self.assertFalse(prefill_moe.use_for(a, ABOVE, _fb(ForwardMode.EXTEND)))
            self.assertIsNone(a._prefill_moe_global_scales)
            self.assertTrue(prefill_moe.use_for(b, ABOVE, _fb(ForwardMode.EXTEND)))

    def test_derives_threshold_from_device_rates(self):
        """prepare derives the threshold from shapes and device rates.

        ``_sm90_device_rates`` stands in for the property reader, mocked to fixed
        rates so the test is deterministic on any machine. Two layers of the same
        shapes derive the same threshold — the derivation is a pure function of
        rank-invariant inputs — and where the rates are not derivable, the rank
        refuses loudly and keeps Marlin.
        """
        rates = (1.0e12, 1.0e12)
        want = prefill_moe.min_tokens_for(
            EXPERTS, EXPERTS, HIDDEN, INTER, TOP_K, *rates
        )
        self.assertGreaterEqual(want, prefill_moe._BREAK_EVEN_MARGIN)
        good, twin = _fake_marlin_layer(), _fake_marlin_layer()
        with (
            mock.patch.dict(os.environ, {ENV: "0"}),
            mock.patch.object(prefill_moe, "_sm90_device_rates", lambda: rates),
            mock.patch.object(prefill_moe, "_unsupported_reason", lambda layer: None),
        ):
            prefill_moe.prepare(good)
            prefill_moe.prepare(twin)
        self.assertEqual(good._prefill_moe_min_tokens, want)
        self.assertEqual(twin._prefill_moe_min_tokens, want)
        self.assertIsNotNone(good._prefill_moe_global_scales)
        refused = _fake_marlin_layer()
        with (
            mock.patch.dict(os.environ, {ENV: "0"}),
            mock.patch.object(prefill_moe, "_sm90_device_rates", lambda: None),
            mock.patch.object(prefill_moe, "_unsupported_reason", lambda layer: None),
        ):
            prefill_moe.prepare(refused)
        self.assertEqual(refused._prefill_moe_min_tokens, 0)
        self.assertIsNone(refused._prefill_moe_global_scales)

    def test_min_tokens_formula(self):
        """Routed-row threshold: E_local cancels when E_total stays put.

        The local count is a multiple of 16 so the modelled byte ratio is an
        integer. Doubling it then doubles the ceiled row count exactly, and
        the formula's division by E_local leaves the token threshold equal.
        E_total is not equal to E_local, so a formula that still divides only
        by top_k cannot satisfy the recomputation below.
        """
        e, g, h, i, k, r, bw = 16, 128, HIDDEN, INTER, TOP_K, 1.0e12, 1.0e12
        got = prefill_moe.min_tokens_for(e, g, h, i, k, r, bw)
        fixed_s = (e * 3 * i * (h // 2 + h // 16) + 2 * e * 3 * i * h) / bw
        saving_s = (2.0 * h * (2 * i) + 2.0 * i * h) / (2.0 * r)
        rows = math.ceil(fixed_s / saving_s)
        self.assertEqual(
            got,
            math.ceil(prefill_moe._BREAK_EVEN_MARGIN * rows * g / (k * e)),
        )
        self.assertEqual(got, prefill_moe.min_tokens_for(e, g, 2 * h, 2 * i, k, r, bw))
        self.assertEqual(got, prefill_moe.min_tokens_for(2 * e, g, h, i, k, r, bw))
        self.assertLess(prefill_moe.min_tokens_for(e, g, h, i, 2 * k, r, bw), got)
        self.assertGreater(prefill_moe.min_tokens_for(e, g, h, i, k, 2 * r, bw), got)
        self.assertLess(prefill_moe.min_tokens_for(e, g, h, i, k, r, 2 * bw), got)
        self.assertGreaterEqual(prefill_moe.min_tokens_for(1, g, h, i, k, r, bw), 1)

    def test_unprepared_layer_keeps_marlin(self):
        self.assertFalse(
            prefill_moe.use_for(types.SimpleNamespace(), ABOVE, _fb(ForwardMode.EXTEND))
        )

    def test_forward_mode_gate(self):
        """Decode, verify and idle dispatches keep Marlin even above the threshold.

        use_for is evaluated once when a CUDA graph is captured and the captured
        kernels are what replays, so a mode admitted at capture time would run
        the grouped-GEMM path for that graph forever; only extend-style passes
        (the upstream is_extend_without_speculative, the gate the prefill row-split
        uses) may take it, and a caller without a forward batch keeps Marlin.
        """
        layer = _scales_only_layer()
        with (
            mock.patch.object(prefill_moe, "_unsupported_reason", lambda layer: None),
            _cost_threshold(),
        ):
            prefill_moe.prepare(layer)
        may = (ForwardMode.EXTEND, ForwardMode.MIXED, ForwardMode.SPLIT_PREFILL)
        never = (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.IDLE,
            ForwardMode.DRAFT_EXTEND_V2,
            ForwardMode.PREBUILT,
        )
        for mode in may:
            self.assertTrue(prefill_moe.use_for(layer, ABOVE, _fb(mode)), mode.name)
        for mode in never:
            self.assertFalse(prefill_moe.use_for(layer, ABOVE, _fb(mode)), mode.name)
        self.assertFalse(prefill_moe.use_for(layer, ABOVE, None))
        self.assertFalse(prefill_moe.use_for(layer, ABOVE, types.SimpleNamespace()))
        self.assertFalse(prefill_moe.use_for(layer, GATE - 1, _fb(ForwardMode.EXTEND)))

    def test_decision_is_identical_across_ranks(self):
        """The decision is a pure function of rank-invariant inputs, so no vote is needed.

        The threshold follows shapes and device rates; the torch build and device
        capability are one process image, and TP/EP partitioning makes the
        Marlin shapes equal; the forward mode and padded token count describe
        the same batch on every rank. Two ranks therefore decide identically.
        """
        ranks = [_scales_only_layer(), _scales_only_layer()]
        with (
            mock.patch.object(prefill_moe, "_unsupported_reason", lambda layer: None),
            _cost_threshold(),
        ):
            for layer in ranks:
                self.assertFalse(hasattr(layer, "_prefill_moe_min_tokens"))
                prefill_moe.prepare(layer)
        modes = (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
            ForwardMode.SPLIT_PREFILL,
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            None,
        )
        for tokens in (1, GATE - 1, GATE, GATE + 1, ABOVE):
            for mode in modes:
                fb = None if mode is None else _fb(mode)
                want = prefill_moe.use_for(ranks[0], tokens, fb)
                self.assertEqual(
                    prefill_moe.use_for(ranks[1], tokens, fb), want, (tokens, mode)
                )

    def test_divergent_rank_retains_marlin(self):
        """Unsupported shapes and capabilities retain Marlin independently."""
        good, odd_shape, old_gpu = (
            _fake_marlin_layer(),
            _fake_marlin_layer(),
            _fake_marlin_layer(),
        )
        # The EP ranks hold different experts; make the healthy rank's expert
        # values differ from what prepare() of a sibling rank would read.
        good.w13_weight_scale_2 *= 2
        odd_shape.w13_weight = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cuda"), shape=(2, 3), dtype=torch.int32
        )
        # One capability per rank, keyed by each layer's device stand-in.
        capability = {
            id(good.w13_weight.device): (9, 0),
            id(odd_shape.w13_weight.device): (9, 0),
            id(old_gpu.w13_weight.device): (8, 0),
        }
        with (
            _cost_threshold(),
            mock.patch.object(
                torch.cuda,
                "get_device_capability",
                lambda device=None: capability[id(device)],
            ),
        ):
            prefill_moe.prepare(good)
            prefill_moe.prepare(odd_shape)
            prefill_moe.prepare(old_gpu)
        self.assertTrue(prefill_moe.use_for(good, ABOVE, _fb(ForwardMode.EXTEND)))
        for divergent in (odd_shape, old_gpu):
            self.assertEqual(divergent._prefill_moe_min_tokens, 0, divergent)
            self.assertFalse(
                prefill_moe.use_for(divergent, ABOVE, _fb(ForwardMode.EXTEND))
            )

    def test_use_for_reads_nothing_rank_varying(self):
        """The per-step gate consults only its arguments and the prepared state.

        Sources that can vary by rank (rank queries, device queries) are poisoned
        while the gate runs: a gate that reached for one of them could disagree
        across ranks on a batch every rank sees, and this test fails loudly
        instead of letting that diverge silently.
        """
        layer = _fake_marlin_layer()
        with (
            _cost_threshold(),
            mock.patch.object(
                torch.cuda, "get_device_capability", lambda device=None: (9, 0)
            ),
        ):
            prefill_moe.prepare(layer)
        self.assertEqual(layer._prefill_moe_min_tokens, GATE)

        def poisoned(name):
            def fail(*args, **kwargs):
                raise AssertionError(f"use_for consulted a rank-varying source: {name}")

            return fail

        sources = [
            (torch.cuda, n)
            for n in (
                "get_device_capability",
                "current_device",
                "is_available",
                "get_device_properties",
                "device_count",
                "set_device",
            )
        ] + [
            (torch.distributed, n)
            for n in ("get_rank", "get_world_size", "all_reduce", "all_gather")
        ]
        want = {
            ForwardMode.EXTEND: True,
            ForwardMode.DECODE: False,
            ForwardMode.TARGET_VERIFY: False,
        }
        with contextlib.ExitStack() as stack:
            for mod, name in sources:
                stack.enter_context(
                    mock.patch.object(mod, name, poisoned(f"{mod.__name__}.{name}"))
                )
            for mode, expected in want.items():
                self.assertIs(
                    prefill_moe.use_for(layer, ABOVE, _fb(mode)), expected, mode.name
                )

    def test_prepare_is_local_and_cheap(self):
        """No collective, rank query, self-test, graph capture or memory query at load."""
        layer = _scales_only_layer()

        def forbidden(*args, **kwargs):
            raise AssertionError("prepare() must only read configuration")

        with (
            mock.patch.object(prefill_moe, "_unsupported_reason", lambda layer: None),
            mock.patch.object(prefill_moe, "expert_outputs", forbidden),
            mock.patch.object(torch.distributed, "all_reduce", forbidden),
            mock.patch.object(torch.distributed, "get_rank", forbidden),
            mock.patch.object(torch.distributed, "get_world_size", forbidden),
            mock.patch.object(torch.cuda, "mem_get_info", forbidden),
            mock.patch.object(torch.cuda, "CUDAGraph", forbidden),
            _cost_threshold(),
        ):
            prefill_moe.prepare(layer)
        self.assertEqual(layer._prefill_moe_min_tokens, GATE)

    def test_invalid_top_k_keeps_marlin(self):
        for top_k in (-1, 0, EXPERTS + 1):
            with self.subTest(top_k=top_k), _cost_threshold() as cost:
                layer = _fake_marlin_layer()
                layer.top_k = top_k
                self.assertEqual(
                    prefill_moe._unsupported_reason(layer),
                    "top_k must be between one and the global expert count",
                )
                prefill_moe.prepare(layer)
                cost.assert_not_called()
                self.assertEqual(layer._prefill_moe_min_tokens, 0)
                self.assertFalse(layer._prefill_moe_fused_finalize)
                self.assertFalse(
                    prefill_moe.use_for(layer, ABOVE, _fb(ForwardMode.EXTEND))
                )
                self.assertFalse(
                    prefill_moe.use_finalized_for(layer, ABOVE, _fb(ForwardMode.EXTEND))
                )

    def test_cpu_layer_is_unsupported(self):
        layer = types.SimpleNamespace(w13_weight=torch.empty(1, dtype=torch.int32))
        self.assertIsNotNone(prefill_moe._unsupported_reason(layer))


def _sm90_layer(gen):
    """Marlin tensors of a small layer, as prepare_moe_nvfp4_layer_for_marlin leaves them."""
    p13, s13, w13 = _checkpoint(2 * INTER, HIDDEN, gen)
    p2, s2, w2 = _checkpoint(HIDDEN, INTER, gen)
    gs13 = torch.rand(EXPERTS, generator=gen) * 1e-2 + 1e-3
    gs2 = torch.rand(EXPERTS, generator=gen) * 1e-2 + 1e-3
    layer = types.SimpleNamespace(
        num_local_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        moe_tp_size=1,
        global_num_experts=EXPERTS,
        top_k=TOP_K,
        w13_weight=_marlin_weight(p13, 2 * INTER, HIDDEN),
        w2_weight=_marlin_weight(p2, HIDDEN, INTER),
        w13_weight_scale=_marlin_scale(s13, 2 * INTER, HIDDEN),
        w2_weight_scale=_marlin_scale(s2, HIDDEN, INTER),
        w13_weight_scale_2=nvfp4_marlin_process_global_scale(
            gs13.to(torch.bfloat16)
        ).cuda(),
        w2_weight_scale_2=nvfp4_marlin_process_global_scale(
            gs2.to(torch.bfloat16)
        ).cuda(),
    )
    return layer, w13.cuda(), w2.cuda()


@unittest.skipUnless(ON_SM90, "needs an SM90 GPU")
class TestPathOnSM90(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(1)
        self.layer, self.w13, self.w2 = _sm90_layer(gen)
        self.assertIsNone(prefill_moe._unsupported_reason(self.layer))
        with _cost_threshold(64):
            prefill_moe.prepare(self.layer)
        tokens, top_k = 512, 4
        self.x = torch.randn((tokens, HIDDEN), generator=gen).to(torch.bfloat16).cuda()
        ids = torch.randint(
            -1, EXPERTS, (tokens, top_k), generator=gen, dtype=torch.int32
        )
        ids[ids == 1] = 2  # expert 1 gets no rows
        self.ids = ids.cuda()
        self.live = self.ids >= 0

    def test_graph_replay_matches_eager(self):
        eager = prefill_moe.expert_outputs(self.layer, self.x, self.ids)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            prefill_moe.expert_outputs(self.layer, self.x, self.ids)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = prefill_moe.expert_outputs(self.layer, self.x, self.ids)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(captured[self.live], eager[self.live]))

    def test_matches_per_expert_reference(self):
        """Same rounding points, per-expert torch matmuls: only the accumulation order differs.

        The bound catches layout, routing and scatter errors (they are O(1)); it is
        not an accuracy claim against Marlin.
        """
        g1, g2 = prefill_moe.global_scales(self.layer)
        silu_and_mul = prefill_moe._silu_and_mul()
        out = prefill_moe.expert_outputs(self.layer, self.x, self.ids)
        for e in range(EXPERTS):
            tok, slot = (self.ids == e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            h1 = ((self.x[tok] @ self.w13[e].T) * g1[e]).to(torch.bfloat16)
            act = torch.empty((tok.numel(), INTER), dtype=torch.bfloat16, device="cuda")
            silu_and_mul(h1, act)
            y = ((act @ self.w2[e].T) * g2[e]).to(torch.bfloat16)
            got = out[tok, slot].float()
            err = (got - y.float()).norm() / y.float().norm()
            self.assertLess(float(err), 5e-3, f"expert {e}")


def _bits(t):
    return t.contiguous().view(torch.int16)


@unittest.skipUnless(ON_SM90, "needs an SM90 GPU")
class TestV3PiecesOnSM90(unittest.TestCase):
    """The fused epilogue and the counting order change no byte."""

    setUp = TestPathOnSM90.setUp

    def test_fused_epilogue_matches_separate_kernels(self):
        self.assertIsNotNone(prefill_moe._scale_silu_module())
        fused = prefill_moe.expert_outputs(self.layer, self.x, self.ids)
        with mock.patch.object(prefill_moe, "_scale_silu_module", lambda: None):
            separate = prefill_moe.expert_outputs(self.layer, self.x, self.ids)
        self.assertTrue(
            torch.equal(_bits(fused[self.live]), _bits(separate[self.live]))
        )

    def test_expert_order_matches_stable_sort(self):
        gen = torch.Generator().manual_seed(2)
        cases = [self.ids, torch.full_like(self.ids, -1), torch.zeros_like(self.ids)]
        for rows in (1, 1023, 1024, 1025, 3001):
            ids = torch.randint(-1, EXPERTS, (rows, TOP_K), generator=gen)
            cases.append(ids.to(torch.int32).cuda())
        for ids in cases:
            key_sorted, perm, offs = prefill_moe._expert_order(ids, EXPERTS)[:3]
            key = (
                ids.reshape(-1)
                .to(torch.int32)
                .masked_fill(ids.reshape(-1) < 0, EXPERTS)
            )
            want_sorted, want_perm = torch.sort(key, stable=True)
            counts = torch.bincount(key.long(), minlength=EXPERTS + 1)[:EXPERTS]
            self.assertTrue(torch.equal(key_sorted, want_sorted))
            self.assertTrue(torch.equal(perm, want_perm.to(torch.int32)))
            self.assertTrue(torch.equal(offs, torch.cumsum(counts, 0).to(torch.int32)))


if __name__ == "__main__":
    unittest.main()
