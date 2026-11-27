"""Static placement of Muse Spark's NVFP4 and layer-0 BF16 experts across EP ranks.

Each rank loads n experts in ascending global-id order (Marlin/SM90). Tables require matching
model type, layer/expert counts and EP size. SGLANG_MUSE_SPARK_EXPERT_PLACEMENT selects a
table; 0 uses the default contiguous partition."""

from __future__ import annotations

import functools
import json
import logging
import os
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_DEFAULT_TABLE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "muse_spark_expert_placement.json"
)


@functools.cache
def _read_table(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


@functools.cache
def _log_table_once(path: str, key: tuple, table_key: tuple) -> None:
    if key == table_key:
        logger.info(
            "Muse Spark expert placement: %s (%d layers placed)",
            path,
            len(_read_table(path)["layers"]),
        )
    else:
        logger.warning(
            "Muse Spark expert placement %s is for %s, not %s; keeping the default layout",
            path,
            table_key,
            key,
        )


def _table_path() -> Optional[str]:
    value = envs.SGLANG_MUSE_SPARK_EXPERT_PLACEMENT.get()
    if value == "0":
        return None
    path = value or _DEFAULT_TABLE
    return path if os.path.exists(path) else None


def local_expert_ids(
    *,
    model_type: str,
    num_hidden_layers: int,
    layer_idx: int,
    num_experts: int,
    ep_size: int,
    ep_rank: int,
) -> Optional[list[int]]:
    path = _table_path()
    if path is None or ep_size == 1:
        return None
    table = _read_table(path)
    key = (model_type, num_hidden_layers, num_experts, ep_size)
    table_key = tuple(
        table[k] for k in ("model_type", "num_hidden_layers", "num_experts", "ep_size")
    )
    _log_table_once(path, key, table_key)
    if key != table_key:
        return None
    ranks = table["layers"].get(str(layer_idx))
    if ranks is None:
        return None
    if len(ranks) != num_experts:
        raise ValueError(
            f"{path}: layer {layer_idx} places {len(ranks)} experts, not {num_experts}"
        )
    if any(ranks.count(str(r)) != num_experts // ep_size for r in range(ep_size)):
        raise ValueError(
            f"{path}: layer {layer_idx} must give every EP rank {num_experts // ep_size} experts"
        )
    return [e for e, r in enumerate(ranks) if r == str(ep_rank)]


def expert_map(num_experts: int, local_ids: list[int]) -> torch.Tensor:
    out = torch.full((num_experts,), -1, dtype=torch.int32)
    out[torch.tensor(local_ids, dtype=torch.long)] = torch.arange(
        len(local_ids), dtype=torch.int32
    )
    return out


def select_local_experts(
    loaded_weight: torch.Tensor, local_ids: torch.Tensor
) -> torch.Tensor:
    """This rank's experts of a checkpoint expert stack, in local slot order."""
    return loaded_weight.index_select(0, local_ids.to(loaded_weight.device))
