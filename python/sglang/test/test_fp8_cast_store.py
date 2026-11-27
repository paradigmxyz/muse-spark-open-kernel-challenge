"""Byte and API contracts for fused conversion and cache stores."""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.kvcache import fp8_cast_store as MOD


def _cast_row(t):
    """Use the real stock CUDA cast as the byte reference."""
    return t.float().to(torch.float8_e4m3fn).view(torch.uint8).clone()


class _Box:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _cuda_fixture(
    m=5,
    dk=8,
    dv=8,
    dtype=torch.bfloat16,
    scales="none",
    loc_dtype=torch.int64,
    padded=False,
    mode="unique",
    seed=17,
):
    """Small rows with finite extremes, infinities and a NaN."""
    torch.manual_seed(seed)
    cap = m + 4
    pitch = max(dk, dv) + (8 if padded else 0)
    src = torch.randn((m, pitch * 2), dtype=dtype)
    edges = torch.tensor(
        [0.0, -0.0, 448.0, -448.0, 1.0, -1.0, float("inf"), float("nan")],
        dtype=dtype,
    )
    width = min(dk, edges.numel())
    src[:, :width] = edges[:width]
    src[:, pitch : pitch + min(dv, width)] = edges[: min(dv, width)]
    k = src[:, :dk]
    v = src[:, pitch : pitch + dv]
    loc = torch.arange(1, m + 1, dtype=loc_dtype)
    if m:
        loc[0] = 0
    if mode == "padding":
        loc.zero_()
    if mode == "duplicate" and m > 3:
        loc[3] = loc[2]
        src[3].copy_(src[2])
    if mode == "conflict" and m > 3:
        # Same destination, different payloads: neither the stock scatter
        # nor this kernel defines a winner for that race on hardware.
        loc[3] = loc[2]
        src[3].fill_(2.0)
    buf = torch.zeros(m * 2, dtype=loc_dtype)
    buf[::2] = loc
    loc = buf[::2]
    ck = torch.full((cap, pitch if padded else dk), 123, dtype=torch.uint8)
    cv = torch.full((cap, pitch if padded else dv), 45, dtype=torch.uint8)
    kc = ck[:, :dk]
    vc = cv[:, :dv]
    ks = vs = None
    if scales == "scalar":
        ks, vs = 1.25, 0.5
    elif scales == "tensor":
        ks = torch.tensor([1.25], dtype=torch.float32)
        vs = torch.tensor([0.5], dtype=torch.float32)
    return _Box(
        src=src,
        k=k,
        v=v,
        loc=loc,
        ck=ck,
        cv=cv,
        kc=kc,
        vc=vc,
        ks=ks,
        vs=vs,
        cap=cap,
        size_limit=cap,
        m=m,
        dk=dk,
        dv=dv,
        pitch=pitch,
    )


def _fixture(**kwargs):
    with torch.device("cuda"):
        return _cuda_fixture(**kwargs)


def _expect(fx):
    """Stock-order in-place scales, then the stock cast at the valid slots."""
    src = fx.src.clone()
    k = src[:, : fx.dk]
    v = src[:, fx.pitch : fx.pitch + fx.dv]
    if fx.ks is not None:
        k.div_(fx.ks)
    if fx.vs is not None:
        v.div_(fx.vs)
    kb = _cast_row(k)
    vb = _cast_row(v)
    ck = fx.ck.clone()
    cv = fx.cv.clone()
    kc = ck[:, : fx.dk]
    vc = cv[:, : fx.dv]
    for row in range(fx.m):
        slot = int(fx.loc[row])
        if 0 < slot < fx.size_limit:
            kc[slot].copy_(kb[row])
            vc[slot].copy_(vb[row])
    return src, ck, cv


def _call(fx):
    """Call the registered CUDA operator without replacing its guards."""
    return MOD.try_cast_store(
        fx.k,
        fx.v,
        fx.kc,
        fx.vc,
        fx.loc,
        fx.ks,
        fx.vs,
        row_bytes=fx.dk,
        v_row_bytes=fx.dv,
        size_limit=fx.size_limit,
    )


def _snap(fx):
    return (
        fx.src.view(torch.uint8).clone(),
        fx.ck.clone(),
        fx.cv.clone(),
    )


@unittest.skipUnless(
    torch.cuda.is_available() and MOD._hw_satfinite_cast(torch.empty(0, device="cuda")),
    "requires CUDA >= 13 and compute capability >= 8.9 for satfinite cast",
)
class CastStoreTests(unittest.TestCase):
    def setUp(self):
        MOD._ready = frozenset()

    def test_matches_reference_for_both_source_dtypes(self):
        cases = [
            dict(
                dtype=torch.bfloat16, scales="none", loc_dtype=torch.int64, padded=False
            ),
            dict(
                dtype=torch.bfloat16,
                scales="scalar",
                loc_dtype=torch.int32,
                padded=True,
            ),
            dict(
                dtype=torch.bfloat16,
                scales="tensor",
                loc_dtype=torch.int64,
                padded=False,
            ),
            dict(
                dtype=torch.float16, scales="none", loc_dtype=torch.int64, padded=True
            ),
            dict(
                dtype=torch.float16,
                scales="scalar",
                loc_dtype=torch.int32,
                padded=False,
            ),
        ]
        for kwargs in cases:
            fx = _fixture(**kwargs)
            src, ck, cv = _expect(fx)
            self.assertTrue(_call(fx), kwargs)
            self.assertTrue(
                torch.equal(fx.src.view(torch.uint8), src.view(torch.uint8)), kwargs
            )
            self.assertTrue(torch.equal(fx.ck, ck), kwargs)
            self.assertTrue(torch.equal(fx.cv, cv), kwargs)

    def test_slot_zero_duplicate_padding_and_empty(self):
        fx = _fixture(mode="duplicate")
        src, ck, cv = _expect(fx)
        self.assertTrue(_call(fx))
        self.assertTrue(torch.equal(fx.ck, ck))
        self.assertTrue(torch.equal(fx.cv, cv))
        self.assertTrue(torch.equal(fx.src.view(torch.uint8), src.view(torch.uint8)))
        held = _fixture(mode="padding")
        before = held.ck.clone()
        self.assertTrue(_call(held))
        self.assertTrue(torch.equal(held.ck, before))
        self.assertTrue(torch.equal(held.cv, torch.full_like(held.cv, 45)))
        empty = _fixture(m=0, dk=8, dv=8)
        self.assertTrue(_call(empty))
        self.assertTrue(torch.equal(empty.ck, torch.full_like(empty.ck, 123)))

    def test_scalar_and_tensor_scales_match_stock(self):
        for dtype in (torch.bfloat16, torch.float16):
            for scales in ("scalar", "tensor"):
                fx = _fixture(dtype=dtype, scales=scales, padded=True)
                expected = _expect(fx)
                self.assertTrue(_call(fx))
                self.assertTrue(
                    torch.equal(fx.src.view(torch.uint8), expected[0].view(torch.uint8))
                )
                self.assertTrue(torch.equal(fx.ck, expected[1]))
                self.assertTrue(torch.equal(fx.cv, expected[2]))

    def test_cpu_inputs_fall_back_without_mutation(self):
        with torch.device("cpu"):
            fx = _cuda_fixture()
        before = _snap(fx)
        self.assertFalse(_call(fx))
        after = _snap(fx)
        for actual, expected in zip(after, before):
            self.assertTrue(torch.equal(actual, expected))

    def test_unsupported_inputs_stay_untouched(self):
        def rejected(mutate):
            fx = _fixture()
            mutate(fx)
            before = _snap(fx)
            self.assertFalse(_call(fx))
            self.assertTrue(torch.equal(fx.src.view(torch.uint8), before[0]))
            self.assertTrue(torch.equal(fx.ck, before[1]))
            self.assertTrue(torch.equal(fx.cv, before[2]))

        fx = _fixture()
        before = _snap(fx)
        with mock.patch.object(MOD, "_hw_satfinite_cast", return_value=False):
            self.assertFalse(_call(fx))
        self.assertTrue(torch.equal(fx.ck, before[1]))
        fx = _fixture()
        before = _snap(fx)
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            self.assertFalse(_call(fx))
        self.assertTrue(torch.equal(fx.src.view(torch.uint8), before[0]))
        rejected(lambda fx: setattr(fx, "k", fx.k.float()))
        rejected(lambda fx: setattr(fx, "v", fx.v.half()))
        rejected(
            lambda fx: setattr(
                fx,
                "kc",
                torch.empty((fx.cap, fx.dk), dtype=torch.uint8, device="cuda").view(
                    torch.float8_e4m3fn
                ),
            )
        )
        rejected(lambda fx: setattr(fx, "loc", fx.loc.float()))
        rejected(lambda fx: setattr(fx, "loc", fx.loc.view(-1, 1)))
        rejected(lambda fx: setattr(fx, "loc", torch.cat([fx.loc, fx.loc])))
        rejected(lambda fx: setattr(fx, "kc", fx.kc[:-1]))
        rejected(lambda fx: setattr(fx, "v", fx.v[:, ::2]))
        rejected(lambda fx: setattr(fx, "vc", fx.kc))

    def test_cold_capture_uses_stock_until_the_specialization_is_warm(self):
        fx = _fixture()
        before = _snap(fx)
        torch.cuda.synchronize()
        cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold):
            accepted = _call(fx)
        self.assertFalse(accepted)
        self.assertTrue(torch.equal(fx.ck, before[1]))
        self.assertTrue(torch.equal(fx.src.view(torch.uint8), before[0]))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertTrue(_call(fx))
        torch.cuda.current_stream().wait_stream(stream)
        again = _fixture()
        expected = _expect(again)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            accepted = _call(again)
        self.assertTrue(accepted)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(again.src.view(torch.uint8), expected[0].view(torch.uint8))
        )
        self.assertTrue(torch.equal(again.ck, expected[1]))
        self.assertTrue(torch.equal(again.cv, expected[2]))


if __name__ == "__main__":
    unittest.main()
