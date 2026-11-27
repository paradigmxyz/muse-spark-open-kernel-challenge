import torch
import torch.nn.functional as F
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_in_cuda_graph
ENABLED = True
_SELF_TEST_TOKENS = (8, 32, 128, 256)
_TOLERANCE = 1e-2
def _weights(draft_model):
    params = []
    for layer in draft_model.layers:
        for conv in (layer.attention_conv, layer.mlp_conv):
            if conv is not None:
                params.append(conv.kernel_projection.weight)
    return params
def _column_major(w: torch.Tensor) -> torch.Tensor:
    return w.t().contiguous().t()
def _eligible(w: torch.Tensor) -> bool:
    return w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_cuda and w.is_contiguous()
def _build():
    return _column_major
def _self_test(run, *, draft_model, **_) -> None:
    params = _weights(draft_model)
    if not params or not all(_eligible(w) for w in params):
        raise RuntimeError(f"{len(params)} weights, eligible: {[_eligible(w) for w in params]}")
    device = params[0].device
    gen = torch.Generator(device=device)
    gen.manual_seed(77)
    for w in {tuple(p.shape): p for p in params}.values():
        w_col = run(w)
        assert torch.equal(w_col, w) and w_col.stride() == (1, w.shape[0])
        for m in _SELF_TEST_TOKENS:
            x = torch.randn(m, w.shape[1], generator=gen, device=device).to(torch.bfloat16)
            want = F.linear(x, w)
            what = f"column-major {tuple(w.shape)} m={m}"
            check_close(F.linear(x, w_col), want, tol=_TOLERANCE, what=what)
            got = run_in_cuda_graph(lambda: F.linear(x, w_col))
            check_close(got, want, tol=_TOLERANCE, what=what + " in a CUDA graph")
COMPONENT = Component(name="draft_weight_layout", enabled=ENABLED, build=_build, self_test=_self_test)
def load(*, draft_model) -> int:
    COMPONENT.load(draft_model=draft_model)
    if not COMPONENT.active:
        return 0
    changed = 0
    with torch.no_grad():
        for w in _weights(draft_model):
            if _eligible(w):
                w.data = _column_major(w.data)
                changed += 1
    return changed
