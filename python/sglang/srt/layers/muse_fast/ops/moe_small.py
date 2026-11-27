
from __future__ import annotations

import torch

from sglang.srt.layers.muse_fast.ops._build import load_ext

T_MAX = 56
_STATE_INTS = 258
_STATES: dict = {}


def _ext():
    return load_ext("moe_small", ("ar2.cuh", "moe_small.cu"))


def moe_small_init(device) -> None:
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.index not in _STATES:
        assert not torch.cuda.is_current_stream_capturing(), "moe_small_init must run before graph capture"
        _ext()
        _STATES[device.index] = (
            torch.zeros(_STATE_INTS, dtype=torch.int32, device=device),
            torch.empty((8 * T_MAX, 4096), dtype=torch.bfloat16, device=device),
            torch.empty((8 * T_MAX, 4096), dtype=torch.bfloat16, device=device),
            torch.empty((8 * T_MAX, 256), dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
        )


def moe_small(
    pn: torch.Tensor,
    ids: torch.Tensor,
    tw: torch.Tensor,
    local_start: int,
    w,
    post_w: torch.Tensor,
    out: torch.Tensor | None = None,
    n_valid: torch.Tensor | None = None,
    ar2=None,
) -> torch.Tensor:
    T = pn.shape[0]
    assert 1 <= T <= T_MAX and pn.shape[1] == 4096 and ids.shape == (T, 8) and tw.shape == (T, 8)
    moe_small_init(pn.device)
    state, inter, y, ssp, empty = _STATES[pn.device.index]
    if out is None:
        out = torch.empty((T, 4096), dtype=torch.bfloat16, device=pn.device)
    _ext().moe_small(
        pn, ids, tw, w.w13p, w.w2p, w.gs13, w.gs2, post_w, inter, y, out, ssp, state,
        empty if n_valid is None else n_valid, int(local_start), bool(w.fast),
        *((0, None, 0, 0) if ar2 is None else ar2),
    )
    return out
