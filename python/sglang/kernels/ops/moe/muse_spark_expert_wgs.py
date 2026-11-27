"""Bounded large-token provider for the existing Muse Spark expert bank.

One fixed workspace per CUDA device is created during weight qualification, before
KV sizing and graph capture. All layers share it sequentially, just as the Keell
workspace; concurrent streams must not share either provider's workspace.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterator

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from sglang.kernels.ops.moe.muse_spark_expert_wgmma import ExpertBank

MIN_TOKENS = 512
MAX_TOKENS = 4096
MAX_ROWS = 36864


def chunks(tokens: int) -> Iterator[tuple[int, int, bool]]:
    """Whole-row slices, selecting Keell for a short final tail."""
    for start in range(0, tokens, MAX_TOKENS):
        stop = min(tokens, start + MAX_TOKENS)
        yield start, stop, stop - start >= MIN_TOKENS


@cache_once
def _jit_module():
    from sglang.kernels.ops.moe.muse_spark_expert_wgmma import _deadline

    with _deadline(300):
        return load_jit(
            "muse_spark_expert_wgs",
            cuda_files=["muse_spark/expert_wgs.cuh"],
            cuda_wrappers=[("prepare", "MuseSparkExpertWgs::prepare"), ("run", "MuseSparkExpertWgs::run")],
        )


@dataclass
class _Workspace:
    zbuf: torch.Tensor
    route_row: torch.Tensor
    row_route: torch.Tensor
    xt: torch.Tensor
    it: torch.Tensor
    ls0: torch.Tensor
    grid: int

    def tensor_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in
                   (self.zbuf, self.route_row, self.row_route, self.xt, self.it, self.ls0))


_workspaces: dict[torch.device, _Workspace] = {}


def prepare(bank: ExpertBank) -> None:
    """Initialize on the owning device once, during load; no duplicate weight bank."""
    dev = bank.gate_up_w.device
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("WGS preparation must finish before graph capture")
        if dev in _workspaces:
            return
        _jit_module().prepare(bank.gate_up_w)
        i32 = dict(dtype=torch.int32, device=dev)
        # All-eight-routes-local capacity, including padding for 32 experts.
        ws = _Workspace(
            zbuf=torch.zeros(65 + MAX_ROWS // 128, **i32),
            route_row=torch.empty(MAX_TOKENS * 8, **i32),
            row_route=torch.empty(MAX_ROWS, **i32),
            xt=torch.empty(8192 * MAX_ROWS, dtype=torch.uint8, device=dev),
            it=torch.empty(8192 * MAX_ROWS, dtype=torch.uint8, device=dev),
            ls0=torch.zeros(1, **i32),
            grid=torch.cuda.get_device_properties(dev).multi_processor_count,
        )
        _workspaces[dev] = ws


def forward(bank: ExpertBank, hidden: torch.Tensor, local_ids: torch.Tensor,
            out: torch.Tensor | None, keell: Callable) -> torch.Tensor:
    """One output allocation and slices shared by both providers; no runtime replay."""
    tokens = hidden.shape[0]
    if out is None:
        out = torch.empty((tokens, 8, 4096), dtype=torch.bfloat16, device=hidden.device)
    assert tuple(out.shape) == (tokens, 8, 4096) and out.dtype == torch.bfloat16
    assert out.device == hidden.device and out.is_contiguous()
    if tokens == 0:
        return out
    # Preparation is a load-time obligation, never an implicit decode allocation.
    ws = _workspaces[hidden.device]
    for start, stop, large in chunks(tokens):
        x, ids, y = hidden[start:stop], local_ids[start:stop], out[start:stop]
        if large:
            _jit_module().run(x, ids, y, bank.gate_up_w, bank.down_w,
                              bank.gate_up_scale, bank.down_scale, ws.zbuf,
                              ws.route_row, ws.row_route, ws.xt, ws.it, ws.ls0, ws.grid)
        else:
            keell(bank, x, ids, out=y)
    return out
