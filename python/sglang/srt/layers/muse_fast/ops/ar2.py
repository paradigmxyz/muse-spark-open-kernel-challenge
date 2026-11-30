
from __future__ import annotations

import functools
from typing import Optional

import torch

from sglang.srt.layers.muse_fast.ops._build import load_ext

T_MAX = 256
_ST: dict = {}


@functools.lru_cache(maxsize=1)
def _ext():
    return load_ext("ar2", ("ar2.cu",))


def init(comm) -> None:
    from sglang.srt.environ import envs

    if _ST or not envs.SGLANG_MUSE_FAST_AR2_PUSH.get() or not comm.mc or comm.world < 2:
        return
    _ext()
    half = comm.world * T_MAX * 4096 * 2
    buf = comm.alloc("ar2", 2 * half)
    dev = buf.local.device
    _ST.update(buf=buf, half=half, world=comm.world, rank=comm.rank,
               ph=torch.zeros(1, dtype=torch.int32, device=dev), cnt=torch.zeros(1, dtype=torch.int32, device=dev),
               out=torch.empty((T_MAX, 4096), dtype=torch.bfloat16, device=dev))


def push_args(T: int) -> Optional[tuple]:
    if not _ST or not 0 < T <= T_MAX:
        return None
    return (_ST["buf"].mc_ptr, _ST["ph"], _ST["half"], _ST["rank"])


def reduce(T: int) -> torch.Tensor:
    s = _ST
    out = s["out"][:T]
    _ext().ar2_sum(s["buf"].local, s["ph"], s["cnt"], s["world"], T, s["half"], out)
    return out
