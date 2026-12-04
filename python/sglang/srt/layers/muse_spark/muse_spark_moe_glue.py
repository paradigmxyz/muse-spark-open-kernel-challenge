"""Kill-switchable micro-fusions on the Muse Spark MoE glue path.

Two value-preserving changes, both behind ``OKC_MOE_GLUE`` (default on):

(i) The routing kernel only builds ``packed_topk_ids`` when the expert backend
    reads it.  The Marlin path drops the packed tensor, so it is not built
    there; the FlashInfer TRT-LLM path keeps it.
(ii) Under expert parallelism the routing kernel can emit local expert ids
    directly through its existing ``local_expert_mapping`` input, which removes
    the per-layer ``expert_map[topk_ids]`` gather.  The map must be applied
    exactly once, and only when every consumer of ``topk_ids`` this forward
    expects local ids: the routed-experts capturer and the sequence-parallel
    dispatcher both need global ids, so they keep the stock gather path.

The helpers are pure tensor/bool logic so they can be unit-tested on CPU
without importing SGLang or Triton.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

# Read once at import: a check run can bisect a text mismatch by relaunching
# with OKC_MOE_GLUE=0, which restores the stock glue path.
OKC_MOE_GLUE = os.environ.get("OKC_MOE_GLUE", "1").strip().lower() not in (
    "0",
    "false",
    "off",
    "no",
)


def want_packed_topk(use_marlin: bool) -> bool:
    """Whether the router must also emit packed top-k ids.

    ``packed_topk_ids`` is consumed by the FlashInfer TRT-LLM runner; the
    Marlin path drops it.  With the switch off the stock ``want_packed=True``
    is restored.
    """
    if not OKC_MOE_GLUE:
        return True
    return not use_marlin


def routing_local_expert_mapping(
    expert_map: Optional[torch.Tensor],
    *,
    use_marlin: bool,
    sp_enabled: bool,
    capturer_active: bool,
) -> Optional[torch.Tensor]:
    """The global->local map to install on the routing kernel, or ``None``.

    ``None`` means the kernel keeps emitting global ids and the experts layer
    applies ``expert_map[topk_ids]`` itself, exactly as stock does.  The map is
    only handed to the kernel on the Marlin path (the only path that gathers
    today), when expert parallelism actually has a map, and when no consumer
    needs global ids.
    """
    if not OKC_MOE_GLUE or not use_marlin or expert_map is None:
        return None
    if sp_enabled or capturer_active:
        # Both consumers read topk_ids as global ids; keep the stock path.
        return None
    return expert_map
