import torch
import triton
import triton.language as tl
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_in_cuda_graph
try:
    from triton.language.extra import libdevice
except ImportError:
    from triton.language.extra.cuda import libdevice
ENABLED = True
_HIDDEN = 4096
_MAX_TOKENS = 32768
_EPS = 1e-5
_SELF_TEST_TOKENS = (1, 2, 8, 16, 32, 64, 128, 256, 753, 2048)
_MAX_ULPS_OF_PEAK = 2.0**-6
@triton.jit
def _rms_norm_kernel(x_ptr, w_ptr, out_ptr, eps, H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    x = tl.load(x_ptr + t * H + offs).to(tl.float32)
    ms = tl.sum(x * x, 0) / H
    n = x * libdevice.rsqrt(ms + eps)
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(out_ptr + t * H + offs, (n * w).to(tl.bfloat16))
def _supported(norm, x: torch.Tensor, w) -> bool:
    return (
        w is not None
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[1] == _HIDDEN
        and w.shape == (_HIDDEN,)
        and 0 < x.shape[0] <= _MAX_TOKENS
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    )
def _stock(norm, x: torch.Tensor) -> torch.Tensor:
    return norm(x)
def _run(norm, x: torch.Tensor) -> torch.Tensor:
    w = norm._get_effective_weight()
    if not _supported(norm, x, w):
        return norm(x)
    out = torch.empty_like(x)
    _rms_norm_kernel[(x.shape[0],)](x, w, out, norm.eps, H=_HIDDEN, num_warps=8)
    return out
def _build():
    return _run
def _make_norm(device):
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
    norm = MuseSpark1xRMSNorm(_HIDDEN, eps=_EPS, has_weight=True, zero_centered_gamma=True, residual_id=2).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(_HIDDEN, device=device) * 0.1)
    norm.precompute_effective_weight()
    return norm
def _self_test(run, **_) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device)
    gen.manual_seed(11)
    norm = _make_norm(device)
    for tokens in _SELF_TEST_TOKENS:
        x = (torch.randn(tokens, _HIDDEN, generator=gen, device=device) * 2.0).to(torch.bfloat16)
        what = f"pre_expert_norm T={tokens}"
        want = norm(x)
        got = run(norm, x)
        check_close(got, want, tol=1e-3, what=what)
        worst = (got.float() - want.float()).abs().max().item()
        if not worst <= want.float().abs().max().item() * _MAX_ULPS_OF_PEAK:
            raise AssertionError(f"{what}: largest difference {worst:.3e} is more than a few ulps")
        check_close(run_in_cuda_graph(lambda: run(norm, x)), got, tol=0.0, what=what + " in a CUDA graph (must equal the eager launch)")
    transposed = (torch.randn(_HIDDEN, 8, generator=gen, device=device) * 2.0).to(torch.bfloat16).t()
    check_close(run(norm, transposed), norm(transposed), tol=0.0, what="pre_expert_norm non-contiguous input")
    buf = (torch.randn(8 * _HIDDEN + 8, generator=gen, device=device) * 2.0).to(torch.bfloat16)
    shifted = buf[1 : 1 + 8 * _HIDDEN].view(8, _HIDDEN)
    check_close(run(norm, shifted), norm(shifted), tol=0.0, what="pre_expert_norm misaligned input")
COMPONENT = Component(name="pre_expert_norm", enabled=ENABLED, build=_build, self_test=_self_test)
def pre_expert_norm(norm, x: torch.Tensor) -> torch.Tensor:
    return COMPONENT.call(_stock, norm, x)
