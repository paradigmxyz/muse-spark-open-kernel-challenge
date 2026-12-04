"""CPU tests for okc_prefill: python -I test_okc_prefill.py (no GPU). Needs torch + numpy; uses layout.py of okc_nvfp4."""
import contextlib
import importlib.util
import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "okc_nvfp4"))
import layout as L  # noqa: E402

sys.path.insert(0, HERE)
import dq_ref  # noqa: E402


def load_pf():
    spec = importlib.util.spec_from_file_location("okc_prefill_t", os.path.join(HERE, "__init__.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rand_expert(n, k, gen, smin=8):
    codes = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.uint8)
    sb = torch.randint(smin, 0x7F, (n, k // 16), generator=gen, dtype=torch.uint8)  # e4m3 magnitudes, no NaN
    return codes, sb.view(torch.float8_e4m3fn).float()


class TestDq(unittest.TestCase):
    def test_kernel_math_matches_layout_dense(self):
        gen = torch.Generator().manual_seed(1)
        n, k, E = 128, 256, 2
        q, sbytes, dense = [], [], []
        for _ in range(E):
            codes, scales = rand_expert(n, k, gen)
            q.append(L.pack_marlin_weights(codes))
            sbytes.append(L.process_scales(scales))
            dense.append(L.dense_dequant(codes, scales))
        q, sbytes = torch.stack(q), torch.stack(sbytes)
        out = torch.zeros(2, n, k, dtype=torch.bfloat16)
        dq_ref.dq_run(q, sbytes, torch.tensor([1, 0], dtype=torch.int32), out)
        for zi, e in enumerate((1, 0)):
            ref = dense[e].float().to(torch.bfloat16).double()
            self.assertTrue(torch.equal(dense[e].float().double(), dense[e]))  # exact in fp32
            self.assertTrue(torch.equal(ref, dense[e]))  # and in bf16
            self.assertTrue(torch.equal(out[zi].double(), ref), f"expert {e}")

    def test_matches_kernel_lane_emulation(self):
        gen = torch.Generator().manual_seed(2)
        n, k = 64, 128
        codes, scales = rand_expert(n, k, gen, smin=40)
        q, sb = L.pack_marlin_weights(codes), L.process_scales(scales)
        out = torch.zeros(1, n, k, dtype=torch.bfloat16)
        dq_ref.dq_run(q[None], sb[None], torch.tensor([0], dtype=torch.int32), out)
        self.assertTrue(torch.equal(out[0].double(), L.emulate_dense(q, sb, n)))

    def test_scale_byte_formula_all_bytes(self):
        for b in range(0x80):
            ref = L.kernel_scale_bits(torch.tensor(b)).item()
            self.assertEqual(dq_ref.scale_value(b) * 128.0, torch.tensor(ref << 16, dtype=torch.int64).to(torch.int32).view(torch.float32).item())


class FakeHw:
    """The real _Hw scratch layout on CPU with no-op streams/events; built by the module's own alloc()."""

    def __init__(self, pf, k, inter_n, topk, tb, rt, w_bytes):
        class _S:
            def wait_stream(self, s): pass
            def wait_event(self, e): pass

        class _E:
            def record(self, s): pass

        self.__class__ = type("FakeHw2", (FakeHw, pf._Hw), {})
        self.alloc(torch.device("cpu"), k, inter_n, topk, tb, rt, w_bytes)
        self.stream, self.ready, self.done = _S(), [_E(), _E()], [_E(), _E()]
        self._s = _S()

    def current(self):
        return self._s

    def hold(self, t):
        pass

    def on_side(self):
        return contextlib.nullcontext()


class Obj:
    pass


class TestPipeline(unittest.TestCase):
    def test_run_matches_reference_semantics(self):
        pf = load_pf()
        gen = torch.Generator().manual_seed(3)
        E, K, I, T, topk, lo = 4, 128, 128, 40, 4, 2  # local experts = global ids 2..5 of 8
        w13c, w13s, w2c, w2s, W13, W2 = [], [], [], [], [], []
        for _ in range(E):
            c, s = rand_expert(2 * I, K, gen, smin=40)
            w13c.append(L.pack_marlin_weights(c)); w13s.append(L.process_scales(s)); W13.append(L.dense_dequant(c, s))
            c, s = rand_expert(K, I, gen, smin=40)
            w2c.append(L.pack_marlin_weights(c)); w2s.append(L.process_scales(s)); W2.append(L.dense_dequant(c, s))
        ex = Obj()
        ex.num_local_experts = E
        ex.w13_weight, ex.w2_weight = torch.stack(w13c), torch.stack(w2c)
        ex.w13_weight_scale = torch.stack(w13s).view(torch.float8_e4m3fn)
        ex.w2_weight_scale = torch.stack(w2s).view(torch.float8_e4m3fn)
        g13 = torch.tensor([0.013, 0.02, 0.011, 0.03], dtype=torch.bfloat16)
        g2 = torch.tensor([0.05, 0.04, 0.021, 0.017], dtype=torch.bfloat16)
        ex.w13_weight_scale_2, ex.w2_weight_scale_2 = g13 * 2.0**119, g2 * 2.0**119
        x = torch.randn(T, K, generator=gen).to(torch.bfloat16)
        gids = torch.stack([torch.randperm(8, generator=gen)[:topk] for _ in range(T)]).to(torch.int32)
        lid = torch.where((gids >= lo) & (gids < lo + E), gids - lo, torch.full_like(gids, -1)).to(torch.int32)
        pf._MODS["dq"] = type("M", (), {"run": staticmethod(dq_ref.dq_run)})()
        ex.hidden_size, ex.top_k, ex._expert_map = K, topk, None
        eb = 3 * I * K * 2
        made = []
        pf._make_hw = lambda dev, k, i, t: made.append(FakeHw(pf, k, i, t, 16, 24, 2 * eb)) or made[-1]  # 3 token blocks, several row tiles
        pf._silu_and_mul = lambda y, o: o.copy_((torch.nn.functional.silu(y[:, :I].float()) * y[:, I:].float()).to(torch.bfloat16))
        sc = torch.rand(T, topk, generator=gen)
        for nb in (1, 2):
            pf._HW.clear()
            cap = torch.zeros(T, topk, K, dtype=torch.bfloat16)
            seen = []

            def fin(eo, s_, l_, t0, t1):
                cap[t0:t1] = eo
                seen.append((t0, t1))
                return eo[:, 0]

            out = pf._final_tiled(ex, x, sc, lid, nb, fin)
            self.assertEqual(tuple(out.shape), (T, K))
            self.assertEqual(seen, [(0, 16), (16, 32), (32, 40)])
            self.assertEqual(len(pf._HW), 1)  # one persistent scratch, created once
            checked = 0
            for tok in range(T):
                for sl in range(topk):
                    e = int(lid[tok, sl])
                    if e < 0:
                        continue
                    h = (x[tok].float() @ W13[e].float().T).to(torch.bfloat16)
                    h = (h.float() * g13[e].float()).to(torch.bfloat16)
                    it = (torch.nn.functional.silu(h[:I].float()) * h[I:].float()).to(torch.bfloat16)
                    y = (it.float() @ W2[e].float().T).to(torch.bfloat16)
                    y = (y.float() * g2[e].float()).to(torch.bfloat16)
                    ok, rel, mx = pf._close(cap[tok, sl][None], y[None])
                    self.assertLess(rel, 5e-3, (nb, tok, sl, rel))
                    checked += 1
            self.assertGreater(checked, 20)

    def test_scratch_budget_at_production_size(self):
        pf = load_pf()
        k = inter = 4096
        topk = 8
        sizes = (pf._TB * topk * k, pf._W_BYTES // 2, pf._RT * k, pf._RT * inter)
        persistent = sum(sizes) * 2
        eb = 3 * inter * k * 2
        self.assertEqual(eb, 96 << 20)
        self.assertGreaterEqual((pf._W_BYTES // 2) // eb, 1)  # nbuf=2 -> one expert per buffer
        gemm_outputs = 3 * pf._RT * 2 * inter * 2  # at most three live tiles of [rt, 2*inter] bf16
        finalize = pf._TB * k * 2
        self.assertLess(persistent + gemm_outputs + finalize + (16 << 20), 1 << 30)

    def test_block_size_default_and_override_table(self):
        pf = load_pf()
        self.assertEqual(pf._default_block_size(16384, 8, 32), 64)
        self.assertEqual(pf._default_block_size(1, 8, 32), 8)
        pf._ST.update(bs_status="enabled", bs_table=[32, 0, 0, 0])
        self.assertEqual(pf.block_size_override(400), 32)
        self.assertIsNone(pf.block_size_override(256))
        self.assertIsNone(pf.block_size_override(800))
        self.assertIsNone(pf.block_size_override(4000))


if __name__ == "__main__":
    unittest.main()
