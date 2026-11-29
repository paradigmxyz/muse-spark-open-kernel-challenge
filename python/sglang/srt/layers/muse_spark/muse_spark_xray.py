from __future__ import annotations
import logging
import torch
logger = logging.getLogger(__name__)
_status: dict[str, str] = {}
_logged = False
def record(name: str, status: str) -> None:
    _status[name] = status
def log_summary() -> None:
    global _logged
    if _logged:
        return
    _logged = True
    if not _status or (torch.distributed.is_initialized() and torch.distributed.get_rank() != 0):
        return
    body = "; ".join(f"{name}: {status}" for name, status in sorted(_status.items()))
    logger.info("Muse fast paths: %s |end", body)
