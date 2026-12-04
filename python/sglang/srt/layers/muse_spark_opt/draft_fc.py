import torch
import torch.nn.functional as F
from torch import nn
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_in_cuda_graph, run_phases
ENABLED = True
_SELF_TEST_TOKENS = (1, 8, 32, 256, 2048)
_TOLERANCE = 1e-2
def _group():
    from sglang.srt.distributed import get_tp_group
    return get_tp_group()
def _supported(fc, x: torch.Tensor, world: int) -> bool:
    w = fc.weight
    return (
        world > 1
        and isinstance(fc, nn.Linear)
        and fc.bias is None
        and w.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[0] > 0
        and x.shape[1] == w.shape[1]
        and w.shape[0] % world == 0
        and w.is_contiguous()
    )
def _local(fc, x: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    n = fc.weight.shape[0] // world
    return F.linear(x, fc.weight[rank * n : (rank + 1) * n])
def _stock(fc, x: torch.Tensor) -> torch.Tensor:
    return fc(x)
def _run(fc, x: torch.Tensor) -> torch.Tensor:
    group = _group()
    if not _supported(fc, x, group.world_size):
        return fc(x)
    return group.all_gather(_local(fc, x, group.rank_in_group, group.world_size), dim=-1)
def _build():
    return _run
def _self_test(run, *, fc, **_) -> None:
    group = _group()
    rank, world = group.rank_in_group, group.world_size
    device = fc.weight.device
    n = fc.weight.shape[0] // world
    def prepare():
        probe = torch.zeros(1, fc.weight.shape[1], dtype=torch.bfloat16, device=device)
        if not _supported(fc, probe, world):
            raise RuntimeError(f"fc {tuple(fc.weight.shape)} {fc.weight.dtype} bias={fc.bias is not None} at tp={world}")
        gen = torch.Generator(device=device)
        gen.manual_seed(1234)
        cases = []
        for m in _SELF_TEST_TOKENS:
            x = torch.randn(m, fc.weight.shape[1], generator=gen, device=device).to(torch.bfloat16)
            whole = F.linear(x, fc.weight)
            what = f"draft fc slice m={m}"
            check_close(_local(fc, x, rank, world), whole[:, rank * n : (rank + 1) * n], tol=_TOLERANCE, what=what)
            got = run_in_cuda_graph(lambda: _local(fc, x, rank, world))
            check_close(got, whole[:, rank * n : (rank + 1) * n], tol=_TOLERANCE, what=what + " in a CUDA graph")
            cases.append((m, x, whole))
        return cases
    def collectives(cases):
        return [run(fc, x) for _, x, _ in cases]
    def compare(cases, gathered):
        for (m, _, whole), got in zip(cases, gathered):
            check_close(got, whole, tol=_TOLERANCE, what=f"draft fc gathered m={m}")
    run_phases(prepare=prepare, collectives=collectives, compare=compare)
COMPONENT = Component(
    name="draft_fc",
    enabled=ENABLED,
    build=_build,
    self_test=_self_test,
    rank_local_fallback=False,
    collective_self_test=True,
)
def load(*, fc) -> None:
    COMPONENT.load(fc=fc)
def draft_fc(fc, x: torch.Tensor) -> torch.Tensor:
    return COMPONENT.call(_stock, fc, x)
