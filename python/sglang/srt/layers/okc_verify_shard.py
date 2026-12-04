"""Column-sliced Muse pooler and unpooler at verify sizes on Hopper (gemm_ag).

Under TP with expert parallelism the MoE pooler (``pre_expert_proj``) and
unpooler (``post_expert_proj``) are replicated ``nn.Linear`` layers, so every
rank reads the whole BF16 weight for every small batch. Stock already runs
these two GEMMs as a column-sliced GEMM + multicast all-gather (``gemm_ag``) on
Blackwell, and on Hopper only for the unpooler at up to 8 tokens. Here Hopper
takes the same path for both, for batches of 1 to ``MAX_TOKENS`` rows: each
rank reads its N/world rows of the weight and the gather copies the slices
exactly.

This covers decode, target verify and short extends. It never applies to a
LayerNorm SP pass (the callers check ``sp_active``), and the SP threshold
(``--layernorm-sp-min-tokens``) is far above the cap, so the SP prefill path is
unchanged.

The path is admitted only after a self-test of ``gemm_ag`` against the
replicated GEMM at every M from 1 to the cap passes on every TP rank, from
``post_load_weights`` before CUDA graph capture. Eligibility is agreed over the
CPU group before any rank runs the collective, and the switch never changes
afterwards; any failure keeps the stock path on every rank.

Environment knobs (read once at import):
  SGLANG_OKC_VERIFY_SHARD=0                  keep the stock replicated GEMMs
  SGLANG_OKC_VERIFY_SHARD_MAX_TOKENS=256     largest sliced batch (max 512)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


REQUESTED = _env_flag("SGLANG_OKC_VERIFY_SHARD", True)
# 256 covers a full 32-user verify step (32 requests x 8 draft tokens).
MAX_TOKENS = max(
    0, min(512, int(os.environ.get("SGLANG_OKC_VERIFY_SHARD_MAX_TOKENS", "256")))
)
# A row-order or slicing bug gives errors of order 1; a different GEMM kernel
# gives BF16 rounding differences (at most about 2^-8 relative).
_SELFTEST_REL_TOL = 2.0**-6

# Set only by ``prepare`` after the self-test passed on every rank.
ENABLED = False
_PREPARED_FOR: Optional[int] = None
_NOTED = False


def _tp_group():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_group


def hopper_wanted() -> bool:
    """Whether to reserve and self-test the Hopper gemm_ag path (same on every rank)."""
    return (
        REQUESTED
        and MAX_TOKENS > 0
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    )


def pooler_sliced(x: torch.Tensor) -> bool:
    """Whether this batch takes the sliced pooler (gemm_ag_supported still applies).

    The unpooler needs no hook: once ``prepare`` admits the cap,
    ``gemm_ag_supported`` accepts it on Hopper in stock's unpooler branch.
    """
    global _NOTED
    if not (ENABLED and x.shape[0] <= MAX_TOKENS):
        return False
    if not _NOTED:
        _NOTED = True
        try:
            rank = _tp_group().rank_in_group
        except Exception:
            rank = 0
        if rank == 0:
            logger.warning(
                "[verify-shard] engaged: pooler and unpooler gemm_ag at T %d (cap %d)",
                x.shape[0],
                MAX_TOKENS,
            )
    return True


def _default_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # The same dispatcher the stock replicated path calls.
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    return bf16_gemm_dispatch(x, weight, None)


def _compare(got: torch.Tensor, ref: torch.Tensor) -> Tuple[bool, bool, float, float]:
    """(passed, bit-identical, max relative error, fraction of changed elements)."""
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return False, False, float("inf"), 1.0
    if bool(torch.equal(got, ref)):
        return True, True, 0.0, 0.0
    diff = (got.float() - ref.float()).abs()
    scale = ref.float().abs().max().clamp_min(1e-30)
    rel = float(diff.max() / scale)
    changed = float((got != ref).float().mean())
    passed = bool(torch.isfinite(got).all()) and rel <= _SELFTEST_REL_TOL
    return passed, False, rel, changed


@torch.no_grad()
def run_selftest(
    *,
    pre_weight: torch.Tensor,
    post_weight: torch.Tensor,
    sizes: List[int],
    sliced: Callable,
    gemm: Optional[Callable] = None,
) -> Tuple[bool, List[str]]:
    """Sliced GEMM + all-gather (``sliced(x, weight)``) vs the replicated GEMM at each M.

    ``x`` must be identical on every rank, as it is in serving (the pooler input
    and the all-reduced expert sum), so every rank draws it from the same seed.
    """
    gemm = gemm if gemm is not None else _default_gemm
    device = pre_weight.device
    ok = True
    worst = {"pooler": (0.0, 0.0), "unpooler": (0.0, 0.0)}
    exact = {"pooler": 0, "unpooler": 0}
    failed = []
    gen = torch.Generator(device=device)
    gen.manual_seed(20261114)
    for size in sizes:
        for name, weight in (("pooler", pre_weight), ("unpooler", post_weight)):
            x = torch.randn(size, weight.shape[1], generator=gen, device=device)
            x = x.to(torch.bfloat16)
            passed, is_exact, rel, changed = _compare(sliced(x, weight), gemm(x, weight))
            exact[name] += int(is_exact)
            worst[name] = max(worst[name], (rel, changed))
            if not passed:
                ok = False
                failed.append(f"{name} T {size} rel {rel:.2e}")
    notes = [
        f"T {sizes[0]}-{sizes[-1]} ({len(sizes)} sizes): "
        + ", ".join(
            f"{n} exact {exact[n]}/{len(sizes)}, worst rel {worst[n][0]:.2e} changed {worst[n][1]:.2e}"
            for n in ("pooler", "unpooler")
        )
        + (f"; FAIL {failed[:4]}" if failed else " -> PASS")
    ]
    return ok, notes


def _all_ranks_agree(group, ok: bool) -> bool:
    if group.world_size == 1:
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return bool(flag.item())


def _module_eligible(moe) -> bool:
    pre = getattr(moe, "pre_expert_proj", None)
    post = getattr(moe, "post_expert_proj", None)
    return (
        isinstance(pre, torch.nn.Linear)
        and isinstance(post, torch.nn.Linear)
        and pre.bias is None
        and post.bias is None
        and getattr(moe, "tp_size", 1) in (4, 8)
        and getattr(moe, "moe_tp_size", None) == 1
        and pre.weight.dtype == torch.bfloat16
        and post.weight.dtype == torch.bfloat16
        and pre.weight.is_cuda
    )


def _eligible(group, moe) -> bool:
    """Local, collective-free check that gemm_ag admits every size on this rank."""
    from sglang.kernels.ops.communication import muse_spark_all_gather as ag

    comm = group.ca_comm
    pre, post = moe.pre_expert_proj.weight, moe.post_expert_proj.weight
    ag.set_hopper_max_tokens(MAX_TOKENS)
    try:
        for size in (1, MAX_TOKENS):
            for weight in (pre, post):
                x = torch.empty(
                    size, weight.shape[1], dtype=torch.bfloat16, device=weight.device
                )
                if not ag.gemm_ag_supported(comm, x, weight):
                    return False
        return True
    finally:
        ag.set_hopper_max_tokens(0)


def _selftest(group, moe) -> Tuple[bool, List[str]]:
    from sglang.kernels.ops.communication import muse_spark_all_gather as ag
    from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag

    try:
        eligible = _eligible(group, moe)
    except Exception:
        eligible = False
    # Every rank must agree before any rank runs the collective kernel.
    if not _all_ranks_agree(group, eligible):
        return False, ["gemm_ag not eligible on every rank (multicast or push capacity)"]
    comm = group.ca_comm
    ag.set_hopper_max_tokens(MAX_TOKENS)
    try:
        ok, notes = run_selftest(
            pre_weight=moe.pre_expert_proj.weight,
            post_weight=moe.post_expert_proj.weight,
            sizes=list(range(1, MAX_TOKENS + 1)),
            sliced=lambda x, w: gemm_ag(comm, x, w),
        )
    except Exception as exc:
        ok, notes = False, [f"ERROR {type(exc).__name__}: {str(exc)[-300:]}"]
    finally:
        ag.set_hopper_max_tokens(0)
        torch.cuda.synchronize()
    return ok, notes


def prepare(model) -> None:
    """From ``post_load_weights``, before CUDA graph capture: self-test, then the switch.

    Every TP rank must call this, since the self-test runs collectives. It takes
    the same branches on every rank (same model, same layout, same device).
    """
    global ENABLED, _PREPARED_FOR
    if _PREPARED_FOR == id(model):
        return
    _PREPARED_FOR = id(model)
    ENABLED = False
    if not hopper_wanted():
        logger.info("[verify-shard] off (not Hopper, cap 0 or SGLANG_OKC_VERIFY_SHARD=0)")
        return
    group = _tp_group()
    if group.world_size == 1:
        return
    moes = [m for m in model.modules() if _module_eligible(m)]
    if not moes:
        logger.info("[verify-shard] no eligible MoE layer; stock pooler")
        return
    moe = moes[len(moes) // 2]
    t0 = time.time()
    ok, notes = _selftest(group, moe)
    torch.cuda.empty_cache()
    agreed = _all_ranks_agree(group, ok)
    if agreed:
        from sglang.kernels.ops.communication import muse_spark_all_gather as ag

        ag.set_hopper_max_tokens(MAX_TOKENS)
        ENABLED = True
    if group.rank_in_group == 0 or not ok:
        logger.warning(
            "[verify-shard] rank %d, %.1f s: %s (self-test %s here, T 1-%d). %s",
            group.rank_in_group,
            time.time() - t0,
            "ON" if ENABLED else "OFF",
            "PASS" if ok else "FAIL",
            MAX_TOKENS,
            "; ".join(notes),
        )
