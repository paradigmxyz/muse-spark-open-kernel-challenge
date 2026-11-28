import json
import os
from functools import lru_cache
from typing import Optional
import torch
_PROFILE_FILE = os.path.join(os.path.dirname(__file__), "muse_spark_expert_placement.json")
@lru_cache(maxsize=1)
def _load_profile() -> Optional[dict]:
    if not os.path.isfile(_PROFILE_FILE):
        return None
    with open(_PROFILE_FILE) as f:
        return json.load(f)
def physical_to_logical(*, layer_id: int, num_layers: int, num_experts: int, ep_size: int) -> Optional[torch.Tensor]:
    profile = _load_profile()
    if profile is None or (num_layers, num_experts, ep_size) != (profile["num_layers"], profile["num_experts"], profile["ep_size"],):
        return None
    slots = torch.arange(num_experts)
    swaps = profile["swaps"][layer_id]
    for a, b in zip(swaps[::2], swaps[1::2]):
        slots[[a, b]] = slots[[b, a]]
    return slots
