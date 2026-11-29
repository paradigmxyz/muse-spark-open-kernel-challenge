from __future__ import annotations

import logging
from typing import Callable, Optional, Sequence

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def all_ranks(ok: bool, cpu_group) -> bool:
 flag = torch.tensor([int(ok)], dtype=torch.int32, device="cpu")
 if dist.is_initialized():
  dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
 return bool(flag.item())


def first_failed_step(
 *,
 what: str,
 steps: Sequence[tuple[str, Callable[[], Optional[str]]]],
 cpu_group,
 rank: int,
) -> Optional[tuple[str, str]]:
 for name, step in steps:
  try:
   reason = step()
  except Exception as e:
   reason = repr(e)
  if reason is not None:
   logger.warning(
    "%s unavailable on rank %d (%s): %s", what, rank, name, reason
   )
  if not all_ranks(reason is None, cpu_group):
   return name, reason or "another rank declined"
 return None
