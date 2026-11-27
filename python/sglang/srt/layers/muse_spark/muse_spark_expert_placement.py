"""Static expert -> EP-rank placement for Muse Spark's Marlin EP experts (offline frozen table, no load switch).

Only which rank holds an expert changes: routing, the router's expert ids, every expert's weights and the expert math
are unchanged; the cross-rank sum of the per-rank partials regroups (a summation-order change).
"""
from __future__ import annotations
import functools
import hashlib
import json
import logging
from pathlib import Path
from typing import Optional
import torch
logger = logging.getLogger(__name__)
# The table is fixed text shipped with the code. It was fitted offline on expert routes recorded while serving our
# own synthetic code-prompt conversations (even conversation ids) and scored on the odd ids; no evaluation prompt
# or route was used. Its "provenance" field says the same.
TABLE_FILE = Path(__file__).with_name("muse_spark_expert_placement_ep8.json")
TABLE_SCHEMA = "muse_spark_expert_placement_v2"
TABLE_EP_SIZE = 8
TABLE_NUM_EXPERTS = 256
def _rank_digits_order(layer: int, digits: str) -> tuple[int, ...]:
 flat = digits.replace(" ", "")
 local = TABLE_NUM_EXPERTS // TABLE_EP_SIZE
 owned = [[e for e, r in enumerate(flat) if r == str(k)] for k in range(TABLE_EP_SIZE)]
 if len(flat) != TABLE_NUM_EXPERTS or any(len(o) != local for o in owned):
  raise RuntimeError(f"{TABLE_FILE.name} layer {layer}: needs {local} rank digits per rank 0-7")
 return tuple(e for o in owned for e in o)
@functools.lru_cache(maxsize=None)
def _decoded_table() -> dict[int, tuple[int, ...]]:
 doc = json.loads(TABLE_FILE.read_text())
 if (doc.get("schema") != TABLE_SCHEMA or doc.get("ep_size") != TABLE_EP_SIZE or doc.get("num_experts") != TABLE_NUM_EXPERTS):
  raise RuntimeError(f"{TABLE_FILE.name}: not a {TABLE_SCHEMA} table for EP " f"{TABLE_EP_SIZE} x {TABLE_NUM_EXPERTS} experts")
 layers = sorted(int(k) for k in doc["layers"])
 orders = {layer: _rank_digits_order(layer, doc["layers"][str(layer)]) for layer in layers}
 raw = b"".join(bytes(orders[layer]) for layer in layers)
 if hashlib.sha256(raw).hexdigest() != doc.get("table_sha256"):
  raise RuntimeError(
   f"{TABLE_FILE.name} is corrupt: its table does not hash to its "
   "table_sha256. Regenerate it with the placement generator."
  )
 for layer, order in orders.items():
  if sorted(order) != list(range(TABLE_NUM_EXPERTS)):
   raise RuntimeError(f"{TABLE_FILE.name} layer {layer} is not a permutation of " f"{TABLE_NUM_EXPERTS} experts")
 return orders
def table_sha256() -> str:
 return json.loads(TABLE_FILE.read_text())["table_sha256"]
def owned_experts(layer_idx: int, num_experts: int, ep_size: int, ep_rank: int) -> Optional[tuple[int, ...]]:
 if ep_size != TABLE_EP_SIZE or num_experts != TABLE_NUM_EXPERTS:
  return None
 order = _decoded_table().get(layer_idx)
 if order is None:
  return None
 local = num_experts // ep_size
 return order[ep_rank * local : (ep_rank + 1) * local]
def apply_expert_placement(experts, owned: tuple[int, ...]) -> None:
 if not getattr(experts, "use_marlin", False) or experts._expert_map is None:
  raise ValueError(
   "Static expert placement needs the Marlin backend under expert "
   "parallelism: the TRT-LLM runner addresses experts by a contiguous "
   "local_expert_offset."
  )
 num_local = experts.num_local_experts
 num_global = experts.global_num_experts
 owned = tuple(int(e) for e in owned)
 if (len(owned) != num_local or len(set(owned)) != len(owned) or min(owned) < 0 or max(owned) >= num_global):
  raise ValueError(f"Expert placement must name {num_local} distinct experts in " f"[0, {num_global}), got {owned}")
 expert_map = torch.full((num_global,), -1, dtype=torch.int32)
 expert_map[torch.tensor(owned, dtype=torch.long)] = torch.arange(num_local, dtype=torch.int32)
 experts._expert_map.copy_(expert_map)
 experts.placed_expert_ids = owned
 experts.local_expert_offset = None
 _log_once()
@functools.lru_cache(maxsize=None)
def _log_once() -> None:
 layers = _decoded_table()
 logger.info("Muse expert placement on: static EP8 table %s (layers %d-%d)", table_sha256()[:16], min(layers), max(layers))
