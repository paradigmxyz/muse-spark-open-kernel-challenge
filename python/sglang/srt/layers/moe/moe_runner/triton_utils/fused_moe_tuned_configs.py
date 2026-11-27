"""BF16-tuned H200 tiles (E=32, N=4096) preserve accumulation order.
Other entries use the base table.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_config_file_name,
    get_moe_configs,
)

_TUNED_MAP: Dict[Tuple[Any, ...], Optional[Dict[int, Any]]] = {}


def get_tuned_or_stock_moe_configs(
    E: int,
    N: int,
    dtype: Optional[str],
    block_n: Optional[int] = 0,
    block_k: Optional[int] = 0,
    per_channel_quant: bool = False,
    down_moe: bool = False,
) -> Optional[Dict[int, Any]]:
    """Return tiles by token count, or None for heuristics."""
    base_cfg = get_moe_configs(
        E,
        N,
        dtype,
        block_n,
        block_k,
        per_channel_quant=per_channel_quant,
        down_moe=down_moe,
    )
    if base_cfg is None:
        return None
    key = (E, N, dtype, block_n, block_k, per_channel_quant, down_moe)
    if key not in _TUNED_MAP:
        fname = get_config_file_name(
            E, N, dtype, [block_n, block_k], per_channel_quant, down_moe=down_moe
        )
        p = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "configs", "tuned_moe", fname
        )
        if os.path.exists(p):
            with open(p) as f:
                _TUNED_MAP[key] = {
                    **base_cfg,
                    **{int(k): v for k, v in json.load(f).items()},
                }
        else:
            _TUNED_MAP[key] = base_cfg
        # One wave streams weights for 4 to 28 active experts.
        t = {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_warps": 4,
            "num_stages": 4,
        }
        tiles = {
            "E=32,N=4096,device_name=NVIDIA_H200.json": {
                8: t,
                32: {**t, "BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 1},
            },
            "E=32,N=4096,device_name=NVIDIA_H200_down.json": {
                8: {**t},
                32: {**t, "GROUP_SIZE_M": 1},
            },
        }
        _TUNED_MAP[key] = {**_TUNED_MAP[key], **tiles.get(fname, {})}
    return _TUNED_MAP[key]
