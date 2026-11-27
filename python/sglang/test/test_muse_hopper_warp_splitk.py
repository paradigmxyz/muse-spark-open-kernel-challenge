"""SM90 warp split-K BF16 GEMM path (opt-in per call site)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization import unquant as uq

P = mock.patch.object
ENV = uq.envs.SGLANG_ENABLE_HOPPER_BF16_WARP_SPLITK_GEMM
BF, G = torch.bfloat16, uq.hopper_warp_splitk_gemm_or_none


def _xw(m, n, k, dtype=BF):
    return torch.randn(m, k).to(dtype), torch.randn(n, k).to(dtype)


def _ptr(v):
    return P(torch.Tensor, "data_ptr", lambda self: v)


class TestGate(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def run(a, b, out, pdl, tactic):
            if a.stride() != (a.shape[1], 1):
                raise ValueError("stride")
            self.calls.append((tuple(a.shape), tuple(b.shape), pdl, tactic, a.stride()))
            return out.copy_(a.float() @ b.float())

        for p in (
            P(uq, "_run_hopper_warp_splitk", run),
            P(uq, "_hopper_warp_splitk_tactic", lambda m, n, k: ("t", m)),
            P(torch.cuda, "is_current_stream_capturing", lambda: False),
            P(uq, "_hopper_warp_splitk_seen", set()),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_allowlisted_shapes_and_rows(self):
        with _ptr(0):
            for n, k in uq._HOPPER_WARP_SPLITK_SHAPES:
                for m in (1, 7, 28, 32):
                    self.assertTrue(uq._hopper_warp_splitk_ok(*_xw(m, n, k), None), (m, n, k))

    def test_refused(self):
        ok, F = uq._hopper_warp_splitk_ok, self.assertFalse
        x, w = _xw(7, 2304, 8192)
        with _ptr(0):
            F(ok(*_xw(33, 2304, 8192), None))  # M > 32
            F(ok(*_xw(7, 2048, 8192), None))  # shape
            F(ok(*_xw(7, 2304, 8192, torch.float16), None))  # dtype
            F(ok(x, w, torch.zeros(2304)))  # bias
            F(ok(x.t().contiguous().t(), w, None))  # layout
        with _ptr(16):
            F(ok(x, w, None))  # alignment

    def test_disabled_without_kernel(self):
        x, w = _xw(7, 2304, 8192)
        with P(uq, "_run_hopper_warp_splitk", None):
            self.assertFalse(uq._hopper_warp_splitk_ok(x, w, None))
            self.assertIsNone(G(x, w))

    def test_apply_needs_opt_in(self):
        x, w = _xw(7, 2304, 8192)
        layer = SimpleNamespace(weight=w)
        method = uq.UnquantizedLinearMethod()
        with _ptr(0), P(uq, "use_intel_amx_backend", lambda layer: False):
            method.apply(layer, x)
            self.assertEqual(self.calls, [])
            layer.allow_hopper_warp_splitk = True
            out = method.apply(layer, x)
        self.assertEqual([c[:4] for c in self.calls], [((7, 8192), (8192, 2304), True, ("t", 7))])
        self.assertEqual(tuple(out.shape), (7, 2304))

    def test_single_row_with_any_row_stride(self):
        x = torch.randn(1, 2 * 8192).to(BF)[:, :8192]
        self.assertTrue(x.is_contiguous())
        self.assertNotEqual(x.stride(), (8192, 1))
        with _ptr(0):
            out = G(x, _xw(1, 2304, 8192)[1])
        self.assertEqual((self.calls[-1][0], self.calls[-1][4]), ((1, 8192), (8192, 1)))
        self.assertEqual(tuple(out.shape), (1, 2304))

    def test_gemm_or_none_keeps_leading_dims(self):
        x, w = _xw(7, 512, 8192)
        with _ptr(0):
            out = G(x.view(1, 7, 8192), w)
        self.assertEqual(tuple(out.shape), (1, 7, 512))


class TestFirstCallFallback(unittest.TestCase):
    def test_failure_on_first_eager_call_turns_the_path_off(self):
        def boom(*args):
            raise RuntimeError("build")

        x, w = _xw(7, 2304, 8192)
        with P(uq, "_run_hopper_warp_splitk", boom), P(uq, "_hopper_warp_splitk_tactic", lambda *a: "t"):
            with P(uq, "_hopper_warp_splitk_seen", set()), _ptr(0), P(torch.cuda, "is_current_stream_capturing", bool):
                out = G(x, w)
                self.assertIsNone(uq._run_hopper_warp_splitk)
                self.assertIsNone(G(x, w))
        self.assertEqual(tuple(out.shape), (7, 2304))


class TestRequest(unittest.TestCase):
    def test_probe_runs_once_and_only_on_request(self):
        calls = []
        with P(uq, "_hopper_warp_splitk_requested", False), P(uq, "_init_hopper_warp_splitk", lambda: calls.append(1)):
            for _ in "ab":
                uq.request_hopper_warp_splitk()
        self.assertEqual(calls, [1])


class TestInit(unittest.TestCase):
    def _init(self, enabled, cap, get_exec=uq.get_exec):
        with P(ENV, "get", lambda: enabled), P(uq, "_is_cuda", True), P(torch.cuda, "is_available", lambda: True), P(
            torch.cuda, "get_device_capability", lambda *a: cap
        ):
            with P(uq, "get_exec", get_exec):
                uq._init_hopper_warp_splitk()
        self.assertIsNone(uq._run_hopper_warp_splitk)

    def test_off_when_disabled_or_not_sm90(self):
        self._init(False, (9, 0))
        self._init(True, (10, 0))

    def test_probe_failure_keeps_cublas(self):
        exec_ = SimpleNamespace(deterministic=SimpleNamespace(enable_deterministic_inference=False))
        with mock.patch.dict("sys.modules", {"flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk": None}):
            self._init(True, (9, 0), lambda: exec_)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), "needs SM90")
class TestKernelOnHopper(unittest.TestCase):
    def _gemm(self, x, w, out=None):
        from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import default_tactic, run_warp_splitk_dense

        out = torch.empty(x.shape[0], w.shape[0], dtype=BF, device="cuda") if out is None else out
        return run_warp_splitk_dense(x, w.t(), out, True, default_tactic(x.shape[0], *w.shape))

    def test_accuracy_and_row_invariance(self):
        torch.manual_seed(0)
        for n, k in sorted(uq._HOPPER_WARP_SPLITK_SHAPES):
            w = (torch.randn(n, k, device="cuda") * 0.02).to(BF)
            x = torch.randn(32, k, device="cuda").to(BF)
            ref = x.double() @ w.double().t()
            full = self._gemm(x, w)
            err, err_cub = ((y.double() - ref).abs().max().item() for y in (full, torch.mm(x, w.t())))
            self.assertLessEqual(err, 2 * err_cub + 1e-6, (n, k))
            for m in (1, 7, 8, 14, 21, 28):
                part = self._gemm(x[:m].contiguous(), w)
                self.assertTrue(torch.equal(part.view(torch.int16), full[:m].view(torch.int16)), (n, k, m))

    def test_graph_replay_matches_eager(self):
        w = torch.randn(2304, 8192, device="cuda").to(BF)
        x = torch.randn(7, 8192, device="cuda").to(BF)
        eager = self._gemm(x, w)
        out = torch.empty_like(eager)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._gemm(x, w, out)
        for _ in range(3):
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, eager))


if __name__ == "__main__":
    unittest.main()
