from __future__ import annotations
import copy
import logging
from typing import Iterable, Optional
import torch
from sglang.srt.layers.communication.muse_spark_collectives import pynccl_on, tp_vote
logger = logging.getLogger(__name__)
class FcColumnSplit:
    def __init__(self, fc: torch.nn.Module, group) -> None:
        cols = fc.weight.shape[0] // group.world_size
        start = group.rank_in_group * cols
        block = fc.weight.data[start : start + cols]
        assert block.is_contiguous()
        self._local = copy.copy(fc)
        self._local._parameters = dict(fc._parameters)
        self._local._parameters["weight"] = torch.nn.Parameter(block, requires_grad=False)
        self._group = group
        self._cols = cols
        self.verified: frozenset = frozenset()
        self.bitwise = 0
    def covers(self, num_rows: int) -> bool:
        return True
    def local(self, x: torch.Tensor) -> torch.Tensor:
        out = self._local(x)
        return out[0] if isinstance(out, tuple) else out
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with pynccl_on(self._group):
            return self._group.all_gather(self.local(x), dim=-1)
def splittable(fc: torch.nn.Module, group) -> Optional[str]:
    if group is None or group.world_size <= 1:
        return "no TP group"
    weight = getattr(fc, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype not in (torch.bfloat16, torch.float16):
        return "quantized or missing dense weight"
    if getattr(fc, "bias", None) is not None:
        return "fc has a bias"
    if weight.shape[0] % group.world_size:
        return f"hidden {weight.shape[0]} not divisible by TP {group.world_size}"
    return None
def build(fc: torch.nn.Module, group, rows: Iterable[int]) -> Optional[FcColumnSplit]:
    reason = splittable(fc, group)
    if reason is not None:
        logger.info("DFLASH fc TP split off: %s", reason)
        return None
    rows = sorted(set(int(m) for m in rows if m > 0))
    split = FcColumnSplit(fc, group)
    device = fc.weight.device
    differ = torch.zeros(len(rows), dtype=torch.int32, device=device)
    report = []
    gen = torch.Generator(device=device)
    for i, m in enumerate(rows):
        local, full = None, None
        try:
            gen.manual_seed(1234 + m)
            x = torch.randn(m, fc.weight.shape[1], generator=gen, device=device).to(fc.weight.dtype)
            full = fc(x)
            full = full[0] if isinstance(full, tuple) else full
            local = split.local(x)
            del x
        except Exception as e:  # noqa: BLE001
            report.append(f"M={m}: raised {type(e).__name__}: {e}")
        if local is None:
            local = torch.zeros(m, split._cols, dtype=fc.weight.dtype, device=device)
        with pynccl_on(group):
            gathered = group.all_gather(local, dim=-1)
        e = 1 if full is None else (gathered.float() - full).abs().max()
        differ[i] = 0 if e == 0 else 1 if full is not None and e <= full.abs().max().float() / 100 else 2
        del local, full, gathered
    vote = tp_vote(differ.tolist(), group=group)
    split.verified = frozenset(m for m, d in zip(rows, vote) if d < 2)
    split.bitwise = vote.count(0)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info(
        "DFLASH fc TP split self-test: tol at %d/%d row counts (bitwise %d) %s; every M iff all pass%s",
        len(split.verified), len(rows), split.bitwise, sorted(split.verified), ("; " + "; ".join(report)) if report else "",
    )
    return split if len(split.verified) == len(rows) else None
