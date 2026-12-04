"""All-gather / reduce-scatter expert hand-off for Muse Spark LayerNorm SP prefill.

Under sequence parallelism each TP rank holds 1/tp of the tokens, while with
expert parallelism and no all-to-all every rank's local experts need all of
them. This hand-off all-gathers the normed expert input and the routing
(top-k weights and ids) to the full padded sequence, runs the local experts
exactly as the replicated path does, and reduce-scatters the per-rank partial
sums back to this rank's shard. The bytes match the replicated path's single
expert all-reduce (all-reduce = reduce-scatter + all-gather).

Used when the MoE runner has no SP dispatcher (Marlin, which includes the
board's own expert kernels behind it). ``prepare`` runs a startup self-test of
the collectives against the replicated all-reduce on every TP rank; if any
rank fails, LayerNorm SP is turned off for the process, before CUDA graph
capture, and every pass takes the replicated path.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# The startup self-test covers the smallest SP pass and the usual 16K chunk.
_SELFTEST_TOKENS = (2048, 16384)
# A row-order bug gives errors of order 1; another reduction order gives BF16
# rounding differences only.
_SELFTEST_REL_TOL = 2.0**-6


def _tp_group():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_group


def gather_rows(x: torch.Tensor, group=None) -> torch.Tensor:
    """All-gather equal ``[rows, ...]`` shards along dim 0 (padding rows kept)."""
    group = group if group is not None else _tp_group()
    x = x.contiguous()
    output = x.new_empty((x.shape[0] * group.world_size, *x.shape[1:]))
    group.all_gather_into_tensor(output, x)
    return output


def gather_routing(
    topk_scores: torch.Tensor, topk_ids: torch.Tensor, group=None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """All-gather the shard's top-k weights and ids, in one collective when both are 4-byte."""
    if (
        topk_scores.element_size() == 4
        and topk_ids.element_size() == 4
        and topk_scores.shape == topk_ids.shape
    ):
        # Bit-preserving: the FP32 weights travel as their int32 bit pattern.
        packed = torch.cat(
            (topk_scores.contiguous().view(torch.int32), topk_ids.contiguous().view(torch.int32)),
            dim=1,
        )
        full = gather_rows(packed, group)
        top_k = topk_scores.shape[1]
        scores = full[:, :top_k].contiguous().view(topk_scores.dtype)
        ids = full[:, top_k:].contiguous().view(topk_ids.dtype)
        return scores, ids
    return gather_rows(topk_scores, group), gather_rows(topk_ids, group)


def reduce_scatter_rows(partial: torch.Tensor, group=None) -> torch.Tensor:
    """Sum the per-rank ``[T_pad, H]`` partials and keep this rank's row shard."""
    group = group if group is not None else _tp_group()
    partial = partial.contiguous()
    output = partial.new_empty((partial.shape[0] // group.world_size, *partial.shape[1:]))
    group.reduce_scatter_tensor(output, partial)
    return output


def forward_gathered(
    run_experts: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    expert_input: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    group=None,
) -> torch.Tensor:
    """Shard in, shard out: gather, run this rank's experts on every token, reduce-scatter."""
    full_input = gather_rows(expert_input, group)
    full_scores, full_ids = gather_routing(topk_scores, topk_ids, group)
    partial = run_experts(full_input, full_scores, full_ids)
    return reduce_scatter_rows(partial, group)


def _surrogate_experts(rank: int, num_experts: int):
    """A per-rank stand-in for the local experts: depends on the row, its ids and weights."""

    def run(x: torch.Tensor, scores: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        local = ((ids % 8) == rank).to(torch.float32)
        weight = (scores.float() * local).sum(dim=1, keepdim=True)
        return (x.float() * (weight + 0.125 * (rank + 1))).to(x.dtype)

    return run


@torch.no_grad()
def run_selftest(
    group, hidden: int, top_k: int, num_experts: int, device, sizes=_SELFTEST_TOKENS
) -> Tuple[bool, List[str]]:
    """SP hand-off vs replicated (all-reduce, then this rank's rows) on surrogate experts."""
    world, rank = group.world_size, group.rank_in_group
    run = _surrogate_experts(rank, num_experts)
    ok = True
    notes = []
    for size in sizes:
        size = -(-size // world) * world
        rows = size // world
        gen = torch.Generator(device=device)
        gen.manual_seed(20261113)
        x = torch.randn(size, hidden, generator=gen, device=device).to(torch.bfloat16)
        scores = torch.rand(size, top_k, generator=gen, device=device)
        ids = torch.randint(0, num_experts, (size, top_k), generator=gen, device=device)
        ids = ids.to(torch.int32)
        shard = slice(rank * rows, (rank + 1) * rows)
        ref = group.all_reduce(run(x, scores, ids))[shard]
        got_scores, got_ids = gather_routing(scores[shard], ids[shard], group)
        routing_exact = torch.equal(got_scores, scores) and torch.equal(got_ids, ids)
        input_exact = torch.equal(gather_rows(x[shard], group), x)
        got = forward_gathered(run, x[shard], scores[shard], ids[shard], group)
        exact = torch.equal(got, ref)
        rel = float(
            (got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30)
        )
        good = (
            routing_exact
            and input_exact
            and bool(torch.isfinite(got).all())
            and rel <= _SELFTEST_REL_TOL
        )
        ok = ok and good
        notes.append(
            f"T {size}: gathers {'exact' if routing_exact and input_exact else 'WRONG'}, "
            f"reduce-scatter vs all-reduce {'exact' if exact else f'rel {rel:.2e}'} "
            f"-> {'PASS' if good else 'FAIL'}"
        )
    return ok, notes


def _all_ranks_agree(group, ok: bool) -> bool:
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return bool(flag.item())


def prepare(*, hidden: int, top_k: int, num_experts: int) -> bool:
    """Self-test the hand-off on every TP rank; False (on all ranks) means turn SP off."""
    group = _tp_group()
    t0 = time.time()
    notes: List[str] = []
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        ok, notes = run_selftest(group, hidden, top_k, num_experts, device)
    except Exception as exc:  # keep the replicated path on any failure
        ok = False
        notes.append(f"ERROR {type(exc).__name__}: {str(exc)[-300:]}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    agreed = _all_ranks_agree(group, ok)
    if group.rank_in_group == 0 or not ok:
        logger.warning(
            "[sp-moe] gather/reduce-scatter self-test %s on rank %d (all ranks: %s, "
            "%.1f s): %s. %s",
            "PASS" if ok else "FAIL",
            group.rank_in_group,
            "PASS" if agreed else "FAIL",
            time.time() - t0,
            "; ".join(notes),
            "LayerNorm SP prefill ON" if agreed else "LayerNorm SP turned OFF (replicated path)",
        )
    return agreed
