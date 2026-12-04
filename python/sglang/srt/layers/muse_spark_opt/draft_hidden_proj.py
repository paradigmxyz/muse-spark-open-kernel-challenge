import torch
import torch.nn.functional as F
from torch import nn
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_in_cuda_graph
ENABLED = True
_SELF_TEST_BS = (1, 2, 4, 5, 16, 32)
_TOLERANCE = 1e-2
def _block(hidden: torch.Tensor):
    if hidden.dim() != 3 or hidden.shape[0] == 0 or hidden.shape[1] == 0:
        return None
    bs, slots, width = hidden.shape
    block = slots + 1
    if hidden.stride() != (block * width, width, 1) or hidden.storage_offset() < width:
        return None
    start = hidden.storage_offset() - width
    if (start + bs * block * width) * hidden.element_size() > hidden.untyped_storage().nbytes():
        return None
    return hidden.as_strided((bs * block, width), (width, 1), start)
def _supported(proj, hidden: torch.Tensor) -> bool:
    return (
        isinstance(proj, nn.Linear)
        and proj.bias is None
        and proj.weight.dtype == torch.bfloat16
        and hidden.dtype == torch.bfloat16
        and hidden.dim() == 3
        and hidden.shape[-1] == proj.weight.shape[1]
    )
def _stock(proj, hidden: torch.Tensor) -> torch.Tensor:
    return proj(hidden)
def _run(proj, hidden: torch.Tensor) -> torch.Tensor:
    block = _block(hidden) if _supported(proj, hidden) else None
    if block is None:
        return proj(hidden)
    bs, slots, _ = hidden.shape
    return F.linear(block, proj.weight).view(bs, slots + 1, -1)[:, 1:, :]
def _build():
    return _run
def _self_test(run, **_) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device)
    gen.manual_seed(99)
    proj = nn.Linear(8192, 256, bias=False, device=device, dtype=torch.bfloat16).requires_grad_(False)
    with torch.no_grad():
        proj.weight.normal_(0.0, 0.02, generator=gen)
    for bs in _SELF_TEST_BS:
        full = torch.randn(bs * 8, 8192, generator=gen, device=device).to(torch.bfloat16)
        hidden = full.view(bs, 8, -1)[:, 1:, :]
        want = proj(hidden)
        what = f"selector hidden projection bs={bs}"
        got = run(proj, hidden)
        if got.shape != want.shape:
            raise AssertionError(f"{what}: shape {tuple(got.shape)}")
        check_close(got.contiguous(), want, tol=_TOLERANCE, what=what)
        check_close(run_in_cuda_graph(lambda: run(proj, hidden)), want, tol=_TOLERANCE, what=what + " in a CUDA graph")
    lone = torch.randn(3, 7, 8192, generator=gen, device=device).to(torch.bfloat16)
    if _block(lone) is not None or not torch.equal(run(proj, lone), proj(lone)):
        raise AssertionError("a contiguous input did not go to stock")
COMPONENT = Component(name="draft_hidden_proj", enabled=ENABLED, build=_build, self_test=_self_test, rank_local_fallback=False)
def load() -> None:
    COMPONENT.load()
def draft_hidden_proj(proj, hidden: torch.Tensor) -> torch.Tensor:
    return COMPONENT.call(_stock, proj, hidden)
