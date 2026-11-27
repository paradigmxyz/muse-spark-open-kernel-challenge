"""The row-wise RMSNorm in torch's order: its CPU statistics emulation, its predicate, the module's hook,
and on a Hopper GPU the kernel bit for bit against F.rms_norm, eager and captured."""

import pytest
import torch
import torch.nn.functional as F

import sglang.srt.layers.muse_spark.muse_spark_layers as ml
from sglang.kernels.ops.layernorm import muse_spark_rms_norm_rows as rn

H = 4096


_THREADS, _VEC = 128, 4


def _stats_reference(x):
    """The kernel's mean of squares per row on the CPU, in its exact order (fp32; v * v is exact for bf16 v)."""
    x = x.detach().to("cpu", torch.bfloat16).float()
    m, h = x.shape
    per = h // (_THREADS * _VEC)
    v = x.view(m, per, _THREADS, _VEC)
    s = torch.zeros(m, _THREADS, dtype=torch.float32)
    for j in range(per):
        for i in range(_VEC):
            s = s + v[:, j, :, i] * v[:, j, :, i]
    lanes = s.view(m, 4, 32)
    for off in (16, 8, 4, 2, 1):
        shifted = torch.cat((lanes[..., off:], lanes[..., 32 - off :]), dim=-1)
        lanes = lanes + shifted
    w = lanes[..., 0]
    w0, w1 = w[:, 0] + w[:, 2], w[:, 1] + w[:, 3]
    return (w0 + w1) / float(h)


def _x(m, h=H, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(m, h, generator=g) * 3).to(torch.bfloat16)


@pytest.mark.parametrize("m, h", [(1, 4096), (8, 4096), (5, 8192), (3, 512)])
def test_stats_reference_against_fp64(m, h):
    x = _x(m, h, seed=m)
    got = _stats_reference(x)
    exact = (x.double() ** 2).mean(-1)
    assert bool(((got.double() - exact).abs() <= exact * h * 2 * torch.finfo(torch.float32).eps).all())


def test_stats_reference_order_is_pinned():
    # A strictly sequential running sum over the row rounds differently on some row.
    x = _x(64, seed=3)
    seq = (x.float() ** 2).cumsum(-1)[:, -1] / H
    assert not torch.equal(_stats_reference(x), seq)


class _Fake:
    def __init__(self, shape, dtype=torch.bfloat16, cuda=True, contiguous=True, ptr=0):
        self.shape, self.dtype, self.is_cuda = torch.Size(shape), dtype, cuda
        self.device = torch.device("cuda", 0) if cuda else torch.device("cpu")
        self._contiguous, self._ptr = contiguous, ptr

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr


@pytest.fixture
def hopper(monkeypatch):
    cap = {"value": (9, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap["value"])
    rn._is_hopper.cache_clear()
    yield cap
    rn._is_hopper.cache_clear()


def test_eligible_accepts(hopper):
    # Exact at any row count, so no row cap.
    for m in (1, 8, 256, 257, 16384):
        assert rn.rms_norm_rows_eligible(_Fake((m, H)), _Fake((H,)), H)


@pytest.mark.parametrize(
    "x, w, h, cap",
    [
        (_Fake((0, H)), _Fake((H,)), H, (9, 0)),
        (_Fake((8, H), dtype=torch.float32), _Fake((H,)), H, (9, 0)),
        (_Fake((8, H)), _Fake((H,), dtype=torch.float32), H, (9, 0)),
        (_Fake((8, H), cuda=False), _Fake((H,), cuda=False), H, (9, 0)),
        (_Fake((8, H), contiguous=False), _Fake((H,)), H, (9, 0)),
        (_Fake((8, H), ptr=2), _Fake((H,)), H, (9, 0)),
        (_Fake((8, 640)), _Fake((640,)), 640, (9, 0)),
        (_Fake((8, 16384)), _Fake((16384,)), 16384, (9, 0)),
        (_Fake((8, H)), _Fake((H,)), H, (10, 0)),
        (_Fake((2, 4, H)), _Fake((H,)), H, (9, 0)),
    ],
)
def test_eligible_refuses(hopper, x, w, h, cap):
    hopper["value"] = cap
    assert not rn.rms_norm_rows_eligible(x, w, h)


def test_eligible_refuses_no_weight(hopper):
    assert not rn.rms_norm_rows_eligible(_Fake((8, H)), None, H)


def test_eligible_refuses_rocm(hopper, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.4")
    rn._is_hopper.cache_clear()
    assert not rn.rms_norm_rows_eligible(_Fake((8, H)), _Fake((H,)), H)


def test_compile_guard_comes_first(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not rn.rms_norm_rows_eligible(object(), object(), H)


def _norm(monkeypatch, enabled):
    monkeypatch.setenv("SGLANG_ENABLE_MUSE_SPARK_RMS_NORM_ROWS", "1" if enabled else "0")
    n = ml.MuseSpark1xRMSNorm(64, eps=1e-6)
    n.weight.data.copy_(torch.randn(64))
    return n


def _spy(monkeypatch, ok=True):
    calls = []
    monkeypatch.setattr(ml, "_is_cpu", False)
    monkeypatch.setattr(ml, "rms_norm_rows_eligible", lambda x, w, h: ok)
    monkeypatch.setattr(ml, "rms_norm_rows", lambda x, w, eps: calls.append(eps) or x)
    return calls


def test_hook_on_takes_the_kernel(monkeypatch):
    n = _norm(monkeypatch, True)
    calls = _spy(monkeypatch)
    n(torch.randn(8, 64).to(torch.bfloat16))
    assert calls == [1e-6]


def test_hook_off_is_stock(monkeypatch):
    n = _norm(monkeypatch, False)
    calls = _spy(monkeypatch)
    x = torch.randn(8, 64)
    assert torch.equal(n(x), F.rms_norm(x, (64,), n.weight, 1e-6)) and calls == []


def test_hook_skips_a_freshly_computed_weight(monkeypatch):
    # Zero-centred gamma without a frozen weight computes weight + center just before the norm.
    monkeypatch.setenv("SGLANG_ENABLE_MUSE_SPARK_RMS_NORM_ROWS", "1")
    n = ml.MuseSpark1xRMSNorm(64, eps=1e-6, zero_centered_gamma=True)
    n.weight.data.copy_(torch.randn(64))
    calls = _spy(monkeypatch)
    n(torch.randn(8, 64).to(torch.bfloat16))
    assert calls == []
    n.precompute_effective_weight()
    n(torch.randn(8, 64).to(torch.bfloat16))
    assert calls == [1e-6]


def test_hook_refused_is_stock(monkeypatch):
    n = _norm(monkeypatch, True)
    calls = _spy(monkeypatch, ok=False)
    x = torch.randn(8, 64)
    assert torch.equal(n(x), F.rms_norm(x, (64,), n.weight, 1e-6)) and calls == []


def test_switch_defaults_on(monkeypatch):
    monkeypatch.delenv("SGLANG_ENABLE_MUSE_SPARK_RMS_NORM_ROWS", raising=False)
    assert ml.envs.SGLANG_ENABLE_MUSE_SPARK_RMS_NORM_ROWS.get() is True


_hopper_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="needs a Hopper GPU",
)


@_hopper_gpu
@pytest.mark.parametrize("m", [1, 2, 8, 17, 64, 256, 1000, 16384])
@pytest.mark.parametrize("h", [512, 2048, 4096, 8192])
def test_kernel_bit_equal_to_torch(m, h):
    x = _x(m, h, seed=m + h).cuda()
    w = (torch.randn(h, generator=torch.Generator().manual_seed(h)) * 0.1 + 1).to(torch.bfloat16).cuda()
    assert torch.equal(rn.rms_norm_rows(x, w, 1e-6), F.rms_norm(x, (h,), w, 1e-6))


@_hopper_gpu
def test_kernel_bit_equal_on_extreme_values():
    # NaN, infinities, subnormals and zeros row by row: bit patterns compared, NaNs included.
    x = _x(8, seed=9).cuda()
    x[1, 7] = float("nan")
    x[2, 3] = float("inf")
    x[3, 5] = float("-inf")
    x[4] = torch.full((H,), 1e-40).to(torch.bfloat16)
    x[5] = 0
    x[6, :16] = 3.0e38
    w = (torch.randn(H, generator=torch.Generator().manual_seed(1)) * 0.1 + 1).to(torch.bfloat16).cuda()
    ours, stock = rn.rms_norm_rows(x, w, 1e-6), F.rms_norm(x, (H,), w, 1e-6)
    assert torch.equal(ours.view(torch.int16), stock.view(torch.int16))


@_hopper_gpu
def test_module_bit_equal_and_captured(monkeypatch):
    # The kernel must actually run, eager and inside the capture, not stock's F.rms_norm under it.
    calls = []
    real = ml.rms_norm_rows
    monkeypatch.setattr(ml, "rms_norm_rows", lambda x, w, eps: calls.append(torch.cuda.is_current_stream_capturing()) or real(x, w, eps))
    n = ml.MuseSpark1xRMSNorm(H, eps=1e-6, zero_centered_gamma=True).cuda().to(torch.bfloat16)
    n.weight.data.normal_(0, 0.05)
    n.precompute_effective_weight()
    x = _x(8, seed=5).cuda()
    stock = F.rms_norm(x, (H,), n._get_effective_weight(), 1e-6)
    state = torch.cuda.get_rng_state()
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.stream(stream):
        n(x)
        with torch.cuda.graph(graph, stream=stream):
            out = n(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, stock) and torch.equal(torch.cuda.get_rng_state(), state)
    assert False in calls and True in calls
