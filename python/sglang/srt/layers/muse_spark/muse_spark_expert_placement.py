"""Static placement of Muse Spark's routed experts across expert-parallel ranks.

Under EP, rank r owns the physical expert slots [r * E / ep, (r + 1) * E / ep). By default
physical slot p holds logical expert p, so each rank's prefill work is the routes to one
contiguous block of experts; popular experts that sit in the same block make that rank the one
every other rank waits for at the reduce-scatter after the experts. A placement table
(``muse_spark_expert_placement.json``: per layer, the rank holding each logical expert, every
rank's slots listing its experts in ascending order; balanced offline from measured routing
loads) moves experts between ranks. The model applies it at exactly two points:

* weight loading: each rank copies the experts its slots name out of the stacked checkpoint
  tensors (an ``index_select`` instead of the contiguous ``narrow``);
* routing: the fused router maps each selected logical expert to its physical slot as it
  writes the top-k ids (its ``local_expert_mapping`` hook).

Which experts a token uses, their weights and the routing scores are unchanged; only the rank
that computes each expert moves, so per-expert outputs are the same and only the order in which
the ranks' partial sums are added differs.
"""

from __future__ import annotations

import functools
import json
import os
from typing import Optional, Tuple

import torch

_TABLE = os.path.join(os.path.dirname(__file__), "muse_spark_expert_placement.json")


@functools.lru_cache(maxsize=None)
def _tables(num_experts: int, ep_size: int) -> dict:
    if not os.path.exists(_TABLE):
        return {}
    with open(_TABLE) as handle:
        data = json.load(handle)
    if data.get("num_experts") != num_experts or data.get("ep_size") != ep_size:
        return {}
    tables = {}
    for layer, ranks in (data.get("layers") or {}).items():
        # ranks[e]: the EP rank (one digit) that holds logical expert e.
        if len(ranks) != num_experts or any(
            ranks.count(str(r)) != num_experts // ep_size for r in range(ep_size)
        ):
            raise ValueError(
                f"Muse Spark expert placement for layer {layer} does not give each of the "
                f"{ep_size} ranks {num_experts // ep_size} of {num_experts} experts"
            )
        tables[int(layer)] = tuple(
            e for r in range(ep_size) for e in range(num_experts) if ranks[e] == str(r)
        )
    return tables


def physical_slots(
    layer: int, num_experts: int, ep_size: int
) -> Optional[Tuple[int, ...]]:
    """The logical expert in each physical slot of ``layer``; None keeps the contiguous layout."""
    if ep_size <= 1:
        return None
    return _tables(num_experts, ep_size).get(layer)


def logical_to_physical(slots: Tuple[int, ...]) -> torch.Tensor:
    """Inverse of ``slots``: the physical slot of each logical expert."""
    mapping = torch.empty(len(slots), dtype=torch.int32, device="cpu")
    mapping[torch.tensor(slots, dtype=torch.long)] = torch.arange(len(slots), dtype=torch.int32)
    return mapping
