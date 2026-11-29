"""The Muse decode expert kernel. Without a GPU: the shape predicate refuses what the kernel cannot take, warm takes the seam's
arguments, and decode_expert_outputs hands the kernel the bank in place with the right shapes, dtypes and id count. On Hopper:
the kernel against stock's _marlin_expert_outputs on a Marlin layer loaded as the model loads it."""

import pytest
import torch

import sglang.kernels.ops.moe.muse_decode_experts as mde

SHAPES = dict(
    top_k=8,
    hidden_size=4096,
    intermediate_size=4096,
    num_local_experts=32,
    num_global_experts=256,
)


@pytest.fixture
def hopper(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    return torch.device("cuda", 0)


@pytest.mark.parametrize(
    "tokens, ok",
    [(7, False), (8, True), (16, True), (17, False), (32, False), (256, False)],
)
def test_token_bounds(hopper, tokens, ok):
    assert (
        mde.decode_experts_supported(num_tokens=tokens, device=hopper, **SHAPES) is ok
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("top_k", 6),
        ("hidden_size", 2048),
        ("intermediate_size", 2048),
        ("num_local_experts", 16),
        ("num_global_experts", 16),
    ],
)
def test_shape_refusals(hopper, field, value):
    assert not mde.decode_experts_supported(
        num_tokens=16, device=hopper, **{**SHAPES, field: value}
    )


def test_arch_refusals(monkeypatch):
    assert not mde.decode_experts_supported(
        num_tokens=16, device=torch.device("cpu"), **SHAPES
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
    assert not mde.decode_experts_supported(
        num_tokens=16, device=torch.device("cuda", 0), **SHAPES
    )


class _Fake:
    def __init__(self):
        self.calls = []

    def run(self, *args):
        self.calls.append(args)


@pytest.fixture
def fake(monkeypatch):
    f = _Fake()
    monkeypatch.setattr(mde, "_module", lambda: f)
    monkeypatch.setattr(
        mde,
        "_counters",
        lambda device: (
            torch.zeros(64, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: type("P", (), {"multi_processor_count": 132})(),
    )
    return f


def _bank():
    e8 = torch.float8_e4m3fn
    return dict(
        w13=torch.zeros(32, 256, 16384, dtype=torch.int32),
        w13_scale=torch.zeros(32, 256, 8192, dtype=e8),
        w13_scale_2=torch.ones(32, dtype=torch.bfloat16),
        w2=torch.zeros(32, 256, 8192, dtype=torch.int32),
        w2_scale=torch.zeros(32, 256, 4096, dtype=e8),
        w2_scale_2=torch.ones(32, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("with_map", [True, False])
def test_launch_arguments(fake, ids_dtype, with_map):
    t = 12
    x = torch.zeros(t, 4096, dtype=torch.bfloat16)
    ids = torch.zeros(t, 8, dtype=ids_dtype)
    emap = torch.full((256,), -1, dtype=torch.int32) if with_map else None
    bank = _bank()
    out, lids = mde.decode_expert_outputs(
        hidden_states=x,
        topk_ids=ids,
        expert_map=emap,
        num_local_experts=32,
        intermediate_size=4096,
        **bank,
    )
    assert out.shape == (t, 8, 4096) and out.dtype == torch.bfloat16
    assert lids.shape == (t, 8) and lids.dtype == torch.int32
    (args,) = fake.calls
    (
        hs,
        ids_a,
        emap_a,
        w13,
        w13s,
        w13g,
        w2,
        w2s,
        w2g,
        inter,
        done1,
        fin,
        out_a,
        lid_a,
        num_ids,
        sms,
    ) = args
    assert hs is x and ids_a is ids and ids_a.dtype == ids_dtype
    assert (
        w13.data_ptr() == bank["w13"].data_ptr()
        and w2.data_ptr() == bank["w2"].data_ptr()
    )  # in place, no copy
    assert w13s.dtype == torch.uint8 and w13s.data_ptr() == bank["w13_scale"].data_ptr()
    assert w2s.dtype == torch.uint8 and w2s.data_ptr() == bank["w2_scale"].data_ptr()
    assert w13g.shape == (32,) and w2g.shape == (32,)
    assert (
        inter.shape == (512, 4096)
        and out_a.shape == (t * 8, 4096)
        and lid_a.shape == (t * 8,)
    )
    assert out_a.data_ptr() == out.data_ptr() and lid_a.data_ptr() == lids.data_ptr()
    assert num_ids == (256 if with_map else 32)
    assert (emap_a.numel() == 256) is with_map
    assert sms == 132


def test_warm_takes_the_seams_arguments(fake):
    mde.warm(token_counts=range(8, 257), device=torch.device("cpu"), **SHAPES)


class _FakeRun:
    """Writes what a correct launch writes for zero input: zero rows and stock's local ids."""

    def __init__(self, mode="ok"):
        self.mode, self.calls = mode, 0

    def run(self, hs, ids, emap, *rest):
        self.calls += 1
        if self.mode == "raise":
            raise RuntimeError("tensor map 0 failed")
        out, lid, num_ids = rest[9], rest[10], rest[11]
        out.zero_()
        mapping = emap if emap.numel() else torch.arange(num_ids, dtype=torch.int32)
        lid.copy_(mapping[ids.long()].flatten())
        if self.mode == "bad_ids":
            lid.add_(1)
        if self.mode == "bad_rows":
            out[0, 0] = 1.0


def _prepare(monkeypatch, mode="ok", code=200, with_map=True):
    f = _FakeRun(mode)
    monkeypatch.setattr(mde, "_module", lambda: f)
    monkeypatch.setattr(
        mde,
        "_counters",
        lambda device: (
            torch.zeros(64, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: type("P", (), {"multi_processor_count": 132})(),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    bank = _bank()
    bank["w13_scale"].view(torch.uint8).fill_(200)
    bank["w2_scale"].view(torch.uint8).fill_(200)
    bank["w2_scale"].view(torch.uint8)[3, 7, 11] = code
    emap = None
    if with_map:
        emap = torch.full((256,), -1, dtype=torch.int32)
        emap[64:96] = torch.arange(32, dtype=torch.int32)
    ok = mde.prepare_layer(
        expert_map=emap, num_local_experts=32, intermediate_size=4096, **bank
    )
    return ok, f.calls


@pytest.mark.parametrize("with_map", [True, False])
def test_prepare_admits_a_good_layer(monkeypatch, with_map):
    assert _prepare(monkeypatch, with_map=with_map) == (True, 1)


@pytest.mark.parametrize("code", [1, 0x40, 127])
def test_prepare_refuses_subnormal_scale_codes_without_launching(monkeypatch, code):
    assert _prepare(monkeypatch, code=code) == (False, 0)


def test_prepare_keeps_zero_and_normal_codes(monkeypatch):
    assert _prepare(monkeypatch, code=0)[0] and _prepare(monkeypatch, code=128)[0]


@pytest.mark.parametrize("mode", ["raise", "bad_ids", "bad_rows"])
def test_prepare_turns_off_without_raising(monkeypatch, mode):
    assert _prepare(monkeypatch, mode=mode) == (False, 1)


def test_scan_finds_a_code_in_the_last_chunk():
    codes = torch.full((32, 256, 4096), 200, dtype=torch.uint8)
    codes[31, 255, 4095] = 5
    assert mde._has_subnormal_codes(codes)
    codes[31, 255, 4095] = 0
    assert not mde._has_subnormal_codes(codes)


_ON_HOPPER = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
_ZERO_EXPERT, _ZERO_ROWS = (
    3,
    slice(320, 328),
)  # a local expert's w2 rows given zero block scales


def _stock_layer(offset, gen):
    """MuseSpark1xFp4Experts on Marlin, loaded as the model loads it: random e2m1 words, normal E4M3 block scales, FP32 global
    scales near 2^-10 (gate and up equal), then process_weights_after_loading. One expert's w2 rows get zero block scales."""
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    from sglang.srt.runtime_context import get_flags

    flags = get_flags().moe
    old_backend, old_dtype = flags.runner_backend, torch.get_default_dtype()
    flags.runner_backend = MoeRunnerBackend.MARLIN
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            layer = MuseSpark1xFp4Experts(
                num_experts=SHAPES["num_global_experts"],
                num_local_experts=SHAPES["num_local_experts"],
                local_expert_offset=offset,
                hidden_size=SHAPES["hidden_size"],
                intermediate_size=SHAPES["intermediate_size"],
                top_k=SHAPES["top_k"],
                quant_config=ModelOptFp4Config(
                    is_checkpoint_nvfp4_serialized=True,
                    group_size=16,
                    use_per_token_activation=False,
                ),
            )
        torch.set_default_dtype(old_dtype)
        up = torch.exp2(-10.0 + 2 * torch.rand(32, generator=gen, device="cuda") - 1)
        down = torch.exp2(-10.0 + 2 * torch.rand(32, generator=gen, device="cuda") - 1)
        ckpt = {  # the checkpoint's tensors, as the loader copies them in
            "gate_up_proj_weight_scale_2": torch.stack([up, up], dim=1),
            "down_proj_weight_scale_2": down,
            "gate_up_proj_input_scale": torch.ones((32, 2), device="cuda"),
            "down_proj_input_scale": torch.ones((32,), device="cuda"),
        }
        for name in ("gate_up_proj", "down_proj"):
            shape = getattr(layer, name).shape
            ckpt[name] = torch.randint(0, 256, shape, generator=gen, device="cuda")
            codes = torch.randint(
                8,
                127,
                getattr(layer, name + "_weight_scale").shape,
                generator=gen,
                device="cuda",
            )
            if name == "down_proj":
                codes[_ZERO_EXPERT, _ZERO_ROWS] = 0
            ckpt[name + "_weight_scale"] = codes.to(torch.uint8).view(
                torch.float8_e4m3fn
            )
        for name, t in ckpt.items():
            getattr(layer, name).data.copy_(t)
        layer.quant_method.process_weights_after_loading(layer)
    finally:
        torch.set_default_dtype(old_dtype)
        flags.runner_backend = old_backend
    return layer


@pytest.mark.skipif(not _ON_HOPPER, reason="needs a Hopper GPU")
@pytest.mark.parametrize("tokens", [8, 12, 16])
def test_gpu_against_stock(tokens):
    gen = torch.Generator(device="cuda").manual_seed(1000 + tokens)
    layer = _stock_layer(64, gen)  # EP rank 2 of 8: global experts 64..95
    bank = dict(
        w13=layer.w13_weight,
        w13_scale=layer.w13_weight_scale,
        w13_scale_2=layer.w13_weight_scale_2,
        w2=layer.w2_weight,
        w2_scale=layer.w2_weight_scale,
        w2_scale_2=layer.w2_weight_scale_2,
    )
    sizes = dict(num_local_experts=32, intermediate_size=4096)
    assert mde.prepare_layer(expert_map=layer._expert_map, **bank, **sizes)
    x = torch.randn((tokens, 4096), generator=gen, device="cuda").to(torch.bfloat16)
    ids = torch.rand((tokens, 256), generator=gen, device="cuda").topk(8).indices
    if not bool((ids[0] == 64 + _ZERO_EXPERT).any()):
        ids[0, 0] = 64 + _ZERO_EXPERT
    scores = torch.rand((tokens, 8), generator=gen, device="cuda")
    want, want_ids = layer._marlin_expert_outputs(x, scores, ids)

    def run():
        return mde.decode_expert_outputs(
            hidden_states=x, topk_ids=ids, expert_map=layer._expert_map, **bank, **sizes
        )

    got, got_ids = run()
    again, _ = run()
    assert torch.equal(got_ids, want_ids)
    live = want_ids >= 0
    s, p = want[live], got[live]
    # Another FP32 summation order flips about 1% of outputs by one BF16 step.
    assert float((s.view(torch.int16) == p.view(torch.int16)).double().mean()) >= 0.95
    assert float((p.double() - s.double()).norm() / s.double().norm()) <= 2e-3
    assert torch.equal(again[live].view(torch.int16), p.view(torch.int16))
    zero = want_ids == _ZERO_EXPERT
    assert bool(zero.any()) and bool((want[zero][:, _ZERO_ROWS] == 0).all())
    assert torch.equal(
        got[zero][:, _ZERO_ROWS].view(torch.int16),
        want[zero][:, _ZERO_ROWS].view(torch.int16),
    )
