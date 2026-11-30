"""Gathered sequence parallelism for Muse Spark prefill on the Marlin MoE path.

LayerNorm SP (layernorm_sp.py) keeps the residual stream token-sharded across the
TP group. Its MoE step needs the FlashInfer A2A dispatcher; gathered SP serves the
TP == EP Marlin layout instead. It all-gathers the pooled expert input and the
routing, runs the stock local experts on every token, and reduce-scatters the
per-rank partial sums back to the token shard. That is the stock all-reduce split
in two, so the norms, pooler, router and unpooler run on 1/tp of the tokens.

Torch only, so the gate and the collective sequence can be tested off-GPU.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)

# Router-exact gate (#59 6647252579): smaller 1/8 shards flip ~5e-5 of rows' experts; shorter prefills stay stock.
GATHERED_SP_MIN_TOKENS = 16384


def gathered_sp_applies(
    *,
    is_muse: bool,
    tp_size: int,
    moe_ep_size: int,
    moe_tp_size: int,
    attn_dp_size: int,
    pp_size: int,
    moe_runner_backend: Optional[str],
) -> bool:
    """Whether the experts return a local partial that sums to the full output across TP."""
    return (
        is_muse
        and tp_size > 1
        and moe_ep_size == tp_size
        and moe_tp_size == 1
        and attn_dp_size == 1
        and pp_size == 1
        and moe_runner_backend == "marlin"
    )


def sp_engages(
    *,
    enabled: bool,
    is_extend: bool,
    num_tokens: Optional[int],
    min_tokens: int,
) -> bool:
    """SP gate for one forward; every TP rank sees the same inputs, so they agree."""
    if not (enabled and is_extend):
        return False
    if min_tokens == 0:
        return True
    if num_tokens is None:
        raise ValueError("A token-gated SP forward needs its token count.")
    return num_tokens >= min_tokens


def _all_gather_rows(
    shard: torch.Tensor, *, all_gather: Callable, world_size: int
) -> torch.Tensor:
    shard = shard.contiguous()
    full = shard.new_empty((shard.shape[0] * world_size, *shard.shape[1:]))
    all_gather(output=full, input=shard)
    return full


def _pack_routing(topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    # Expert ids are exact in float32 below 2**24.
    return torch.cat([topk_scores.to(torch.float32), topk_ids.to(torch.float32)], dim=1)


def _unpack_routing(
    routing: torch.Tensor, *, top_k: int, scores_dtype, ids_dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = routing[:, :top_k].to(scores_dtype).contiguous()
    ids = routing[:, top_k:].to(ids_dtype).contiguous()
    return scores, ids


def run_gathered_experts(
    *,
    expert_input: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    all_gather: Callable,
    reduce_scatter: Callable,
    world_size: int,
) -> torch.Tensor:
    """[M_pad / tp, H] shard in, this rank's shard of the summed expert output out.

    ``experts_fn(x, scores, ids)`` returns this rank's partial over its local
    experts for every row of ``x``; ``all_gather`` / ``reduce_scatter`` take
    ``output=`` and ``input=`` like GroupCoordinator's tensor collectives.
    """
    x_full = _all_gather_rows(
        expert_input, all_gather=all_gather, world_size=world_size
    )
    routing = _all_gather_rows(
        _pack_routing(topk_scores, topk_ids),
        all_gather=all_gather,
        world_size=world_size,
    )
    scores, ids = _unpack_routing(
        routing,
        top_k=topk_ids.shape[1],
        scores_dtype=topk_scores.dtype,
        ids_dtype=topk_ids.dtype,
    )
    partial = experts_fn(x_full, scores, ids).contiguous()
    shard = partial.new_empty((expert_input.shape[0], *partial.shape[1:]))
    reduce_scatter(output=shard, input=partial)
    return shard


def _start_beat(line, name: str, period_s: float = 20.0) -> None:
    """Re-log ``line()`` every ``period_s`` on a daemon thread: a run ends decode-only,
    and a serve check returns only the log's last 16,000 characters."""
    import threading
    from time import sleep

    def run() -> None:
        while True:
            sleep(period_s)
            logger.info(line())

    threading.Thread(target=run, name=name, daemon=True).start()


class GatheredSpStats:
    """Prefill forwards that engaged SP vs. were eligible but under the token gate.

    Plain ints, no GPU work. Prefill CUDA graphs replay without re-running the
    model's Python, so this is fed from the eager side of the model runner. It
    logs the first engaged forward, every ``log_every``-th engaged one and at
    most every ``log_interval_s`` seconds after, so the newest counts sit near
    the end of a log that a serve check truncates to its tail.
    """

    def __init__(self, log_every: int = 64, log_interval_s: float = 5.0) -> None:
        self.engaged = 0
        self.declined = 0
        self.log_every = log_every
        self.log_interval_s = log_interval_s
        self._last_log = None
        self.min_tokens = 0
        self._beat = False

    def line(self) -> str:
        return "[sp-prefill] engaged=%d declined=%d min_tokens=%d" % (
            self.engaged,
            self.declined,
            self.min_tokens,
        )

    def record(self, engaged: bool, min_tokens: int) -> None:
        self.min_tokens = min_tokens
        if not self._beat:
            self._beat = True
            _start_beat(self.line, "okc-sp-prefill-beat")
        if engaged:
            self.engaged += 1
            due = self.engaged == 1 or self.engaged % self.log_every == 0
        else:
            self.declined += 1
            due = self.declined == 1
        now = time.monotonic()
        if not due and self._last_log is not None:
            due = now - self._last_log >= self.log_interval_s
        if due:
            self._last_log = now
            logger.info(self.line())
