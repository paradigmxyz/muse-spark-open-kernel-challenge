"""Token sharding around Muse's replicated FFN projections on Hopper."""

import logging
import os

import torch
import torch.nn.functional as F

from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.model_executor.forward_batch_info import ForwardMode

_ENABLED = os.getenv("SGLANG_MUSE_PREFILL_SP", "1").lower() not in ("0", "false", "off")
_STATUS = {"calls": 0, "max_tokens": 0, "logged": False}
_MAX_REDUCTION_BYTES = 528 * 1024**2


def status_text():
    return f"sp_prefill={_STATUS['calls']}/{_STATUS['max_tokens']}"


def log_status():
    if not _STATUS["logged"]:
        _STATUS["logged"] = True
        logging.getLogger(__name__).warning("MUSE_PREFILL_SP: %s (FP32 sums, stock EP partials)", status_text())


def for_batch(batch, hidden):


    p = get_parallel()
    if (not _ENABLED or not hidden.is_cuda or hidden.dtype != torch.bfloat16
            or batch.forward_mode != ForwardMode.EXTEND
            or getattr(batch, "is_extend_in_batch", False)
            or getattr(p, "enable_layernorm_sp", False) or get_forward().sp_active
            or p.attn_dp_enabled or p.attn_tp_size != p.tp_size
            or p.tp_size <= 1 or p.moe_ep_size != p.tp_size
            or getattr(p, "attn_dcp_size", 1) != 1
            or getattr(p, "pp_size", 1) != 1 or getattr(p, "attn_cp_size", 1) != 1
            or torch.cuda.get_device_capability(hidden.device) != (9, 0)):
        return None
    n = hidden.shape[0]
    padded = -(-n // p.tp_size) * p.tp_size
    if n < 4096 or padded * hidden.shape[1] * 4 > _MAX_REDUCTION_BYTES:
        return None
    _STATUS["calls"] += 1
    _STATUS["max_tokens"] = max(_STATUS["max_tokens"], n)
    return TokenShard(p.tp_group, n)


class TokenShard:
    """A shape-only collective plan, local to one forward (also graph capture)."""

    def __init__(self, group, tokens):
        self.group = group
        self.tokens = tokens
        self.rows = -(-tokens // group.world_size)
        self.padded = self.rows * group.world_size

    def pad(self, x):
        if x.shape[0] == self.padded:
            return x
        return F.pad(x, (0, 0, 0, self.padded - x.shape[0]))

    def shard(self, x):
        start = self.group.rank_in_group * self.rows
        return self.pad(x)[start:start + self.rows].contiguous()

    def gather(self, x):
        out = x.new_empty((self.padded, *x.shape[1:]))
        self.group.all_gather_into_tensor(out, x.contiguous())
        return out[:self.tokens]

    def reduce(self, partial):



        full = self.pad(partial).contiguous()
        slots = torch.empty_like(full)
        self.group.all_to_all_single(slots.view(-1), full.view(-1))
        peer_rows = slots.view(self.group.world_size, self.rows, *full.shape[1:])
        return peer_rows.sum(dim=0, dtype=torch.float32).to(partial.dtype)
