"""Static expert placement for Muse Spark under expert parallelism.

The contiguous split leaves some ranks with far more routed tokens than others, and every rank waits for the
slowest at the MoE collective. The table next to this file gives, per MoE layer, the rank holding each expert
(one digit per expert); the model applies it as a relabeling at load, so results do not change.

Idea and table (fitted to agentic coding traffic): ZhimaoL's Open Kernel Challenge serving patch, Apache-2.0.
"""

import functools
import json
import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)

_PLACEMENT_PATH = os.path.join(os.path.dirname(__file__), "muse_spark_expert_placement.json")


@functools.lru_cache(maxsize=1)
def _placement() -> Optional[dict]:
    """The table, or None when it cannot be read (every rank reads the same file and decides alike)."""
    try:
        with open(_PLACEMENT_PATH) as f:
            table = json.load(f)
        int(table["ep_size"]), int(table["num_experts"]), table["owner"].items()
        return table
    except Exception as exc:
        logger.warning("Muse expert placement: table unreadable (%s), contiguous experts", exc)
        return None


def rank_experts(*, layer_idx: int, num_experts: int, ep_size: int) -> Optional[List[List[int]]]:
    """Per EP rank, the ascending global ids of the experts it holds in ``layer_idx``; None keeps the
    contiguous split (no table for this layer or shape, or a row that is not an even assignment)."""
    table = _placement()
    if table is None or table["ep_size"] != ep_size or table["num_experts"] != num_experts:
        return None
    owner = table["owner"].get(str(layer_idx))
    if not isinstance(owner, str) or len(owner) != num_experts or not owner.isdigit():
        return None
    ranks = [[e for e, r in enumerate(owner) if int(r) == rank] for rank in range(ep_size)]
    if any(len(ids) != num_experts // ep_size for ids in ranks):
        return None
    return ranks
