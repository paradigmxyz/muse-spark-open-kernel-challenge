"""CPU unit tests for the okc_nvfp4 weight adapter: python -I test_layout.py (no pytest, no GPU)."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout as L  # noqa: E402


def oracle_perm():
    """Independent oracle: sglang/test/test_marlin_utils.get_weight_perm(4) and marlin_weights (copied)."""
    pl = []
    for i in range(32):
        p1 = []
        col = i // 4
        for block in (0, 1):
            for row in (2 * (i % 4), 2 * (i % 4) + 1, 2 * (i % 4 + 4), 2 * (i % 4 + 4) + 1):
                p1.append(16 * row + col + 8 * block)
        for j in range(4):
            pl.extend([p + 256 * j for p in p1])
    perm = np.array(pl).reshape((-1, 8))[:, [0, 2, 4, 6, 1, 3, 5, 7]].ravel()
    return torch.from_numpy(perm)


def oracle_pack(codes_nk):
    n, k = codes_nk.shape
    q_w = codes_nk.t().contiguous().to(torch.int64)  # [K, N]
    q_w = q_w.reshape(k // 16, 16, n // 16, 16).permute(0, 2, 1, 3).reshape(k // 16, n * 16)
    perm = oracle_perm()
    q_w = q_w.reshape(-1, perm.numel())[:, perm].reshape(q_w.shape).numpy().astype(np.uint32)
    out = np.zeros((q_w.shape[0], q_w.shape[1] // 8), dtype=np.uint32)
    for i in range(8):
        out |= q_w[:, i::8] << (4 * i)
    return torch.from_numpy(out.astype(np.int32))


def rand_scales(n, kg, gen, low=8):
    b = torch.randint(low, 0x7F, (n, kg), generator=gen, dtype=torch.uint8)  # positive normal e4m3, >= 2^-6 for low=8
    return b.view(torch.float8_e4m3fn)


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(7)

    def test_pack_matches_marlin_oracle(self):
        codes = torch.randint(0, 16, (128, 96), generator=self.gen, dtype=torch.uint8)
        self.assertTrue(torch.equal(L.pack_marlin_weights(codes), oracle_pack(codes)))

    def test_pack_roundtrip_exact(self):
        codes = torch.randint(0, 16, (192, 64), generator=self.gen, dtype=torch.uint8)
        self.assertTrue(torch.equal(L.unpack_marlin_weights(L.pack_marlin_weights(codes), 192), codes))

    def test_scale_roundtrip_exact(self):
        for low in (1, 8):  # includes subnormal e4m3 (bytes 1..7): the transform itself stays lossless
            s = rand_scales(128, 8, self.gen, low)
            b = L.process_scales(s)
            self.assertTrue(torch.equal(L.unprocess_scales(b), s.float().t().t()))

    def test_kernel_decode_equals_dense_dequant(self):
        n, k = 128, 128
        codes = torch.randint(0, 16, (n, k), generator=self.gen, dtype=torch.uint8)
        s = rand_scales(n, k // 16, self.gen)
        w = L.emulate_dense(L.pack_marlin_weights(codes), L.process_scales(s), n)
        ref = L.dense_dequant(codes, s.float())
        self.assertTrue(torch.equal(w, ref), float((w - ref).abs().max()))

    def test_subnormal_scales_diverge_like_stock(self):
        n, k = 64, 64
        codes = torch.randint(1, 8, (n, k), generator=self.gen, dtype=torch.uint8)
        s = torch.full((n, k // 16), 3, dtype=torch.uint8).view(torch.float8_e4m3fn)  # < 2^-6
        w = L.emulate_dense(L.pack_marlin_weights(codes), L.process_scales(s), n)
        self.assertLess(float(w.abs().max()), 1e-6)  # Marlin treats them as ~0; the kernel inherits that

    def test_pair_scale_decode_matches_scb(self):
        # every (byte1, byte3) pair: dqs(q) low/high half must equal scb() of byte 1 / byte 3, for both PRMT lane shifts
        b = torch.arange(256, dtype=torch.int64)
        b1, b3 = torch.meshgrid(b, b, indexing="ij")
        for shift in (0, 8):  # even sub-tiles use dqs(sw << 8): bytes 0 and 2 move to positions 1 and 3
            q = (b1 << (8 + 0)) | (b3 << 24)
            qq = (q >> shift) if shift else q
            src = (b1 << 0) | (b3 << 16) if shift else q
            pr = L.dqs_pair(((src << shift) & 0xFFFFFFFF) if shift else src)
            self.assertTrue(torch.equal(pr & 0xFFFF, L.kernel_scale_bits(b1)))
            self.assertTrue(torch.equal((pr >> 16) & 0xFFFF, L.kernel_scale_bits(b3)))

    def test_real_dims_one_expert(self):
        n, k = 4096, 4096
        codes = torch.randint(0, 16, (n, k), generator=self.gen, dtype=torch.uint8)
        s = rand_scales(n, k // 16, self.gen)
        q = L.pack_marlin_weights(codes)
        self.assertEqual(tuple(q.shape), (k // 16, n * 2))
        self.assertTrue(torch.equal(L.unpack_marlin_weights(q, n), codes))
        self.assertTrue(torch.equal(L.unprocess_scales(L.process_scales(s)), s.float().t().t()))
        sub = slice(0, 128)  # decode emulation on the first 128 rows / first 128 k (tiles are independent)
        w = L.emulate_dense(L.pack_marlin_weights(codes[sub, :128]), L.process_scales(s[sub, :8]), 128)
        self.assertTrue(torch.equal(w, L.dense_dequant(codes[sub, :128], s[sub, :8].float())))

    def test_global_scale_bf16_roundtrip(self):
        gs = torch.tensor([0.0123, 1.7e-3, 3.1], dtype=torch.float32).to(torch.bfloat16)
        proc = gs * (2.0 ** 119)  # nvfp4_marlin_process_global_scale for bf16: exact power-of-two scaling
        self.assertTrue(torch.equal(proc / (2.0 ** 119), gs))

    def test_reference_small(self):
        e, n, k, t = 4, 64, 64, 5
        w13 = torch.randn(e, 2 * n, k, generator=self.gen)
        w2 = torch.randn(e, k, n, generator=self.gen)
        x = torch.randn(t, k, generator=self.gen).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(8, generator=self.gen)[:8] for _ in range(t)]).to(torch.int32)
        sc = torch.rand(t, 8, generator=self.gen)
        nw = (1 + 0.1 * torch.randn(k, generator=self.gen)).to(torch.bfloat16)
        gs = torch.full((e,), 0.01)
        out = L.reference_moe(x, ids, sc, w13, w2, nw, 1e-8, True, 2, e, gs, gs)
        self.assertTrue(torch.isfinite(out).all())
        out_none = L.reference_moe(x, ids + 100, sc, w13, w2, nw, 1e-8, True, 2, e, gs, gs)
        self.assertEqual(float(out_none.abs().sum()), 0.0)

    def test_skew_guard_prefix_and_unit_map(self):
        nb1, nb2 = 64, 32  # gemm1 / gemm2 tile-pair counts at K = N = 4096
        cases = {
            "empty": [0] * 32,
            "all_local_cold": [1] * 32,
            "one_hot_31": [31] + [0] * 31,
            "one_hot_32": [32] + [3] * 5 + [0] * 26,
            "one_hot_33": [0, 33] + [2] * 6 + [0] * 24,
            "one_hot_128": [5] * 3 + [128] + [0] * 28,
            "one_hot_231": [231] + [1] * 3 + [0] * 28,
            "one_hot_256": [0] * 31 + [256],
            "two_hot": [200, 0, 33, 7, 0, 90] + [0] * 26,
            "all_hot": [40] * 32,
        }
        for name, cnts in cases.items():
            meta = L.v4d_skew_meta(cnts, nb1, nb2)
            self.assertEqual(meta["hot"], int(any(c > 32 for c in cnts)), name)
            for stage, nb in (("1", nb1), ("2", nb2)):
                want = sorted((e, p * 32, n) for e, c in enumerate(cnts) for p in range(-(-c // 32)) for n in range(nb))
                for grid in (1, 7, 264):  # one CTA, an odd grid, 2 CTAs per SM x 132
                    got = sorted(L.v4d_stage_tiles(cnts, nb, stage, grid))
                    self.assertEqual(got, want, (name, stage, grid))  # every (expert, tile, nb) exactly once, none invalid
                self.assertEqual(meta["tot" + stage], len(want), (name, stage))

    def test_skew_guard_remote_ids_and_scratch(self):
        gen = torch.Generator().manual_seed(11)
        for lo, nloc in ((0, 32), (32, 32), (96, 32), (0, 16)):
            ids = torch.randint(0, 256, (97, 8), generator=gen)
            cnt = L.v4d_route_counts(ids, lo, nloc)
            self.assertEqual(sum(cnt), int(((ids >= lo) & (ids < lo + nloc)).sum()))
            self.assertTrue(all(c == 0 for c in cnt[nloc:]))
            want = sorted((e, p * 32, n) for e, c in enumerate(cnt) for p in range(-(-c // 32)) for n in range(64))
            self.assertEqual(sorted(L.v4d_stage_tiles(cnt, 64, "1", 264)), want)
        here = os.path.dirname(os.path.abspath(__file__))
        cu = open(os.path.join(here, "okc_v4d.cu"), encoding="utf-8").read()
        py = open(os.path.join(here, "__init__.py"), encoding="utf-8").read()
        import re
        m_ints = int(re.search(r"M_INTS = (\d+)", cu).group(1))
        self.assertEqual(m_ints, int(re.search(r"_META_INTS = (\d+)", py).group(1)))
        self.assertEqual(m_ints, 98 + 1 + 1 + 2 + 32 + 32)  # [98] small, [99] hot, [100..101] totals, two 32-entry prefix tables
        self.assertGreaterEqual(int(re.search(r"M_PBASE2 = (\d+)", cu).group(1)) + 32, m_ints)

    def test_v4d_dispatch_flag(self):
        self.assertTrue(L.v4d_small([2, 3, 1, 4]))           # T8-like: one pass each
        self.assertTrue(L.v4d_small([4] * 30 + [12, 11]))    # T128-like: 2 of 32 experts need 2 passes
        self.assertFalse(L.v4d_small([9] * 16 + [8] * 16))   # T256-like: half of the experts above 8
        self.assertFalse(L.v4d_small([200, 3, 5, 1]))        # skewed: one hot expert
        self.assertTrue(L.v4d_small([]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
