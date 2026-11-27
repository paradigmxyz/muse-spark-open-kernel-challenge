
from __future__ import annotations

import functools
from typing import Optional, Sequence

import torch

from sglang.srt.layers.muse_fast.ops._build import load_ext


@functools.lru_cache(maxsize=1)
def _ext():
    return load_ext("spx", ("spx.cu",))


def signal(ptrs: Sequence[int], rank: int, epoch: Optional[torch.Tensor] = None, value: int = 1) -> None:
    _ext().signal(list(ptrs), rank, epoch, value)


def wait(flags: torch.Tensor, n: int, epoch: torch.Tensor, err: torch.Tensor) -> None:
    _ext().wait(flags, n, epoch, err)


def bump(epoch: torch.Tensor) -> None:
    _ext().bump(epoch)


def wait_value(t: torch.Tensor, value: int) -> None:
    _ext().wait_value(t.data_ptr(), value)


def write_value(t: torch.Tensor, value: int) -> None:
    _ext().write_value(t.data_ptr(), value)


def copy2d(dst: int, dpitch: int, src: int, spitch: int, width: int, height: int) -> None:
    _ext().copy2d(dst, dpitch, src, spitch, width, height)


def scatter(src: torch.Tensor, r0: int, n: int, off: torch.Tensor, rpo: int, ld: int, base: torch.Tensor) -> None:
    _ext().scatter(src, r0, n, off, rpo, ld, base)
