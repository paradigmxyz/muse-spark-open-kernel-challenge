import torch
import torch.nn.functional as F
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.layers.muse_spark_opt import dense_algo
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_in_cuda_graph
ENABLED = True
_FFI = "muse_d2/d2_ffi.cuh"
_PLANS = {(4096, 8192): {8: (2, 12, 4), 16: (2, 11, 4), 32: (4, 4, 4), 64: (2, 6, 2)}}
_TOLERANCE = 2e-3
def _bucket(m: int) -> int:
    return 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 0
@cache_once
def _module():
    return load_jit("muse_d2", cuda_files=[_FFI], cuda_wrappers=[("run", "MuseD2::run")], extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a"])
class _D2:
    def __init__(self) -> None:
        self.run = _module().run
        self.err = torch.zeros(1, dtype=torch.int32, device=torch.device("cuda", torch.cuda.current_device()))
    def __call__(self, x: torch.Tensor, weight: torch.Tensor, bias=None) -> torch.Tensor:
        plan = None
        if bias is None and x.dim() == 2 and weight.dim() == 2 and x.dtype == weight.dtype == torch.bfloat16 and x.shape[0] > 0:
            plan = _PLANS.get(tuple(weight.shape), {}).get(_bucket(x.shape[0]))
        if (plan is None or not (x.is_cuda and weight.is_contiguous() and x.stride(1) == 1 and x.stride(0) % 8 == 0)
                or x.data_ptr() % 16 or weight.data_ptr() % 16):
            return F.linear(x, weight, bias)
        out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
        self.run(weight, x, out, self.err, x.shape[0], weight.shape[0], x.shape[1], x.stride(0), _bucket(x.shape[0]), *plan, 0, 1)
        return out
def _build():
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("measured on sm_90 only")
    return _D2()
def _self_test(run, **_) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device)
    gen.manual_seed(7)
    for (n, k), by_n in _PLANS.items():
        weight = (torch.randn(n, k, generator=gen, device=device) * 0.02).to(torch.bfloat16)
        for N in by_n:
            for m in sorted({N, N - 3, N // 2 + 1}):
                x = torch.randn(m, k, generator=gen, device=device).to(torch.bfloat16)
                check_close(run(x, weight), F.linear(x, weight), tol=_TOLERANCE, what=f"dense d2 {n}x{k} m={m}")
            cols = torch.randint(0, k, (N,), generator=gen, device=device)
            onehot = torch.zeros(N, k, dtype=torch.bfloat16, device=device)
            onehot[torch.arange(N, device=device), cols] = 1.0
            if not torch.equal(run(onehot, weight), weight[:, cols].t()):
                raise AssertionError(f"dense d2 {n}x{k} N={N}: one-hot read-back is not exact")
            x = torch.randn(N, k, generator=gen, device=device).to(torch.bfloat16)
            got = run_in_cuda_graph(lambda: run(x, weight))
            check_close(got, F.linear(x, weight), tol=_TOLERANCE, what=f"dense d2 {n}x{k} N={N} in a CUDA graph")
    x = torch.randn(8, 4096, generator=gen, device=device).to(torch.bfloat16)
    weight = torch.randn(2304, 4096, generator=gen, device=device).to(torch.bfloat16)
    check_close(run(x, weight), F.linear(x, weight), tol=0.0, what="dense d2 unplanned shape")
    torch.cuda.synchronize()
    if int(run.err.item()):
        raise AssertionError("dense d2: kernel error flag set (a stage wait timed out)")
COMPONENT = Component(name="dense", enabled=ENABLED, build=_build, self_test=_self_test)
def linear(x: torch.Tensor, weight: torch.Tensor, bias=None) -> torch.Tensor:
    out = dense_algo.linear(x, weight, bias)
    if out is not None:
        return out
    return COMPONENT.call(F.linear, x, weight, bias)
