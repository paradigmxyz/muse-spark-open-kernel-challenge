
from __future__ import annotations

import functools
from typing import NamedTuple, Optional

import torch

from sglang.srt.layers.muse_fast.ops._build import load_ext

SMALL_T = 40
SMALL_T_PREFILL = 56
A1_T_MAX = 512
T_MAX = 16640


class MoeWeights(NamedTuple):
    w13p: torch.Tensor
    w2p: torch.Tensor
    gs13: torch.Tensor
    gs2: torch.Tensor
    fast: bool


@functools.lru_cache(maxsize=1)
def _ext():
    return load_ext("moe_large", ("moe_large.cu",))


@functools.lru_cache(maxsize=1)
def _ext_a1():
    return load_ext("moe_large_a1", ("ar2.cuh", "moe_large_a1.cu"))


def relayout(gate_up, gate_up_sf, gate_up_s2, down, down_sf, down_s2) -> MoeWeights:
    ext = _ext()
    E, dev = gate_up.shape[0], gate_up.device
    flag = torch.zeros(1, dtype=torch.int32, device=dev)
    w13p = torch.empty((E, 32, 64, 9216), dtype=torch.uint8, device=dev)
    w2p = torch.empty((E, 16, 64, 9216), dtype=torch.uint8, device=dev)
    gs13 = torch.empty((E,), dtype=torch.float32, device=dev)
    gs2 = torch.empty((E,), dtype=torch.float32, device=dev)
    ext.relayout(gate_up.view(torch.uint8), gate_up_sf.view(torch.uint8), w13p, flag, 13)
    ext.relayout(down.view(torch.uint8), down_sf.view(torch.uint8), w2p, flag, 2)
    fast = int(flag.item()) == 0
    gs13.copy_(gate_up_s2.reshape(E, 2)[:, 0].float())
    gs2.copy_(down_s2.reshape(E).float())
    return MoeWeights(w13p, w2p, gs13, gs2, fast)


@functools.lru_cache(maxsize=1)
def _small_mod():
    try:
        from sglang.srt.layers.muse_fast.ops import moe_small
    except ImportError as e:
        if e.name not in ("sglang.srt.layers.muse_fast.ops.moe_small", "sglang.srt.layers.muse_fast.ops"):
            raise
        return None
    return moe_small


def _small():
    return getattr(_small_mod(), "moe_small", None)


_BUFS: dict = {}
_RETIRED: list = []
_A1_STATE: dict = {}


def _state_ints(T: int) -> int:
    mb = 8 * T // 128 + 32
    return ((1160 + mb + 3) & ~3) + mb * 384 + 520 * T


def _dev(device) -> torch.device:
    device = torch.device(device)
    return device if device.index is not None else torch.device("cuda", torch.cuda.current_device())


def init_state(device, t_max: int = T_MAX):
    device = _dev(device)
    _ext()
    _ext_a1()
    if device not in _A1_STATE:
        _A1_STATE[device] = torch.zeros(16384 + 8 * A1_T_MAX * 16, dtype=torch.int32, device=device)
    small_init = getattr(_small_mod(), "moe_small_init", None)
    if small_init is not None:
        small_init(device)
    cur = _BUFS.get(device)
    if cur is None or cur[2] < t_max:
        if cur is not None:
            _RETIRED.append(cur)
        rows = max(2 * 8 * t_max, 32 * min(t_max, A1_T_MAX) + 1024)
        cur = (torch.zeros(_state_ints(t_max), dtype=torch.int32, device=device),
               torch.empty(rows * 4096, dtype=torch.bfloat16, device=device), t_max)
        _BUFS[device] = cur
    return cur


def _bufs(device, T: int):
    cur = _BUFS.get(device)
    if cur is None or cur[2] < T:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("muse_fast moe: call init_state() before CUDA graph capture")
        cur = init_state(device, max(T, T_MAX))
    return cur


def moe_large(pn, ids, tw, local_start: int, w: MoeWeights, post_w, out=None, n_valid=None) -> torch.Tensor:
    T = pn.shape[0]
    if out is None:
        out = torch.empty((T, 4096), dtype=torch.bfloat16, device=pn.device)
    if T == 0:
        return out
    state, work, _ = _bufs(pn.device, T)
    _ext().moe_large(pn, ids, tw, local_start, w.w13p, w.w2p, w.gs13, w.gs2, w.fast, post_w, out, n_valid, state, work)
    return out


def moe_large_a1(pn, ids, tw, local_start: int, w: MoeWeights, post_w, out=None, n_valid=None, ar2=None) -> torch.Tensor:
    T = pn.shape[0]
    assert T <= A1_T_MAX
    if out is None:
        out = torch.empty((T, 4096), dtype=torch.bfloat16, device=pn.device)
    if T == 0:
        return out
    _, work, _ = _bufs(pn.device, T)
    st = _A1_STATE[_dev(pn.device)]
    _ext_a1().moe_large_a1(pn, ids, tw, local_start, w.w13p, w.w2p, w.gs13, w.gs2, w.fast, post_w, out, n_valid, st, work,
                           *((0, None, 0, 0) if ar2 is None else ar2))
    return out


def moe(pn: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor, local_start: int, w: MoeWeights, post_w: torch.Tensor,
        out: Optional[torch.Tensor] = None, n_valid: Optional[torch.Tensor] = None, verify: bool = False,
        ar2=None) -> torch.Tensor:
    T = pn.shape[0]
    if 0 < T <= (SMALL_T if verify else SMALL_T_PREFILL):
        small = _small()
        if small is not None:
            return small(pn, ids, tw, local_start, w, post_w, out, n_valid, ar2=ar2)
    if verify and 0 < T <= A1_T_MAX:
        return moe_large_a1(pn, ids, tw, local_start, w, post_w, out=out, n_valid=n_valid, ar2=ar2)
    assert ar2 is None, "AR2 push is a verify-path option (moe_small / moe_large_a1)"
    return moe_large(pn, ids, tw, local_start, w, post_w, out, n_valid)
