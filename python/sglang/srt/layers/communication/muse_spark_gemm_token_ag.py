"""Token-sharded bf16 GEMM + NCCL all-gather for a replicated projection at prefill M.

``out = x @ weight.T`` where ``x`` is identical on every TP rank (an all-reduced tensor)
and every rank needs the full result. Rank r runs the bf16 GEMM dispatcher on its
contiguous ``M / world`` row block of ``x`` with the full, unchanged weight; one NCCL
all-gather on the TP group's pynccl communicator concatenates the blocks in rank order.
No arithmetic crosses ranks.

The path is off until ``prepare_token_shard`` has passed on every rank of a TP group of
8 (SM90). After that it is taken only while a CUDA graph is being captured inside
``graph_capture()`` (pynccl enabled for the session and the current stream capturing),
so the eager warm-up forwards before each capture, eager prefill and decode keep the
stock GEMM, and every rank makes the same choice for the same captured shape.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)

MIN_TOKENS = 4096  # same cutoff as the dequant + grouped GEMM prefill path
# Which projections are sharded: "both", "pre" (before the experts only) or
# "post" (after the experts only).
SHARD_PROJECTIONS = "both"
SHARD_PRE = SHARD_PROJECTIONS in ("both", "pre")  # pre_expert_proj:  [T, 8192] -> [T, 4096]
SHARD_POST = SHARD_PROJECTIONS in ("both", "post")  # post_expert_proj: [T, 4096] -> [T, 8192]
_WORLD = 8
_PROBE_ROWS = 16384  # the largest prefill graph bucket (chunked prefill size)
_PROBE_WIDTHS = (4096, 8192)  # output widths of the two projections
_TIMED_ITERS = 6


class _State:
    tested = False
    enabled = False
    used = False
    world = 1
    rank = 0
    comm = None


_STATE = _State()


def _local_rows(x, weight, world, rank):
    # This rank's contiguous row block of x @ weight.T, through the stock dispatcher
    # (cuBLAS on SM90 for any M >= 2).
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    per = x.shape[0] // world
    return bf16_gemm_dispatch(x[rank * per : (rank + 1) * per].contiguous(), weight, None)


def _all_gather_rows(comm, out, local):
    # ncclAllGather writes rank r's block at offset r: out is the row-ordered result.
    # pynccl ops return without doing anything while the communicator is disabled, so
    # enable it explicitly (graph_capture() has it enabled already).
    with comm.change_state(enable=True):
        comm.all_gather(out, local)


def _gemm_token_ag(x, weight, world, rank, comm):
    # No try/except here: this runs under capture, and a rank that silently took another
    # branch would leave the other seven waiting in the all-gather.
    local = _local_rows(x, weight, world, rank)
    out = torch.empty(
        (local.shape[0] * world, local.shape[1]), dtype=local.dtype, device=local.device
    )
    _all_gather_rows(comm, out, local)
    return out


def token_shard_supported(x: torch.Tensor, weight: torch.Tensor, post: bool) -> bool:
    """Shapes, dtypes and process state only, never tensor values: the same on every rank."""
    s = _STATE
    if not s.enabled or not (SHARD_POST if post else SHARD_PRE):
        return False
    if torch.compiler.is_compiling():
        return False
    if (
        x.dim() != 2
        or weight.dim() != 2
        or x.shape[0] < MIN_TOKENS
        or x.shape[0] % s.world != 0
        or x.shape[1] != weight.shape[1]
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        return False
    # Graph capture only: graph_capture() enables pynccl for the whole session (eager
    # serving keeps it disabled), and within the session the stream is capturing only
    # outside the eager warm-up forwards that precede each capture.
    return not s.comm.disabled and torch.cuda.is_current_stream_capturing()


def gemm_token_ag(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    s = _STATE
    if not s.used:
        # CPU-only, once per process; the same line on every rank (the same bucket is
        # captured first everywhere): tells "enabled" from "actually captured".
        s.used = True
        logger.info(
            "Token-sharded prefill projection captured: first use at %d tokens, "
            "weight [%d, %d]",
            x.shape[0],
            weight.shape[0],
            weight.shape[1],
        )
    return _gemm_token_ag(x, weight, s.world, s.rank, s.comm)


# ----------------------------------------------------------------------------- start-up


def _entry_reason(tp_group) -> Optional[str]:
    # Decides whether this rank takes part in the start-up protocol at all. Every input is
    # the same on all ranks of the group (the source, the group's size), so either every
    # rank enters or none does.
    if not (SHARD_PRE or SHARD_POST):
        return f"no projection selected (SHARD_PROJECTIONS={SHARD_PROJECTIONS!r})"
    if tp_group is None or getattr(tp_group, "world_size", 1) != _WORLD:
        return "TP world size is not 8"
    if getattr(tp_group, "cpu_group", None) is None:
        return "TP group has no CPU group"
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return "torch.distributed is not initialized"
    return None


def _layout_reason(tp_group, parallel) -> Optional[str]:
    # A pure function of the launch configuration; a failure here is still followed by
    # the first vote, so a rank that disagrees cannot strand the others.
    if not torch.cuda.is_available():
        return "no CUDA"
    if torch.cuda.get_device_capability()[0] != 9:
        return "not an SM90 GPU"
    if parallel is None:
        return "no parallel layout"
    want = (
        ("tp_size", _WORLD),
        ("moe_tp_size", 1),
        ("moe_ep_size", _WORLD),
        ("attn_tp_size", _WORLD),
        ("pp_size", 1),
    )
    for name, value in want:
        if getattr(parallel, name, None) != value:
            return f"{name} is not {value}"
    comm = getattr(tp_group, "pynccl_comm", None)
    if comm is None or not getattr(comm, "available", False):
        return "no pynccl communicator"
    dev = getattr(comm, "device", None)
    if (
        not isinstance(dev, torch.device)
        or dev.type != "cuda"
        or dev.index != torch.cuda.current_device()
    ):
        return "pynccl communicator is not on the current device"
    symm = getattr(tp_group, "is_symmetric_memory_enabled", None)
    if callable(symm) and symm():
        return "symmetric memory is enabled"
    if torch.cuda.is_current_stream_capturing():
        return "called during CUDA graph capture"
    return None


class _Buffers:
    pass


def _prepare(comm, world, rank) -> _Buffers:
    """Phase A, local only: every tensor phase B uses, and the GEMM checks."""
    dev, bf16 = comm.device, torch.bfloat16
    b = _Buffers()
    # Exact data: entries in {-1, 0, 1} and K = 256 keep every partial sum an integer of
    # magnitude <= 256, exact in bf16 and fp32, so any kernel and any summation order
    # gives the same bits. Seeded CPU generator: the same data on every rank.
    g = torch.Generator().manual_seed(20261115)
    x = torch.randint(-1, 2, (world * 8, 256), generator=g).float()
    w = torch.randint(-1, 2, (128, 256), generator=g).float()
    exact = (x @ w.t()).to(bf16)
    b.x_small = x.to(device=dev, dtype=bf16)
    b.w_small = w.to(device=dev, dtype=bf16)
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    b.ref_small = bf16_gemm_dispatch(b.x_small, b.w_small, None)
    if not torch.equal(b.ref_small.cpu(), exact):
        raise RuntimeError("bf16 GEMM dispatcher does not reproduce the exact product")
    b.local_small = _local_rows(b.x_small, b.w_small, world, rank)
    if not torch.equal(b.local_small, b.ref_small[rank * 8 : (rank + 1) * 8]):
        raise RuntimeError("row-block GEMM differs from the full GEMM")
    b.out_small = torch.empty(
        (b.local_small.shape[0] * world, b.local_small.shape[1]),
        dtype=b.local_small.dtype,
        device=b.local_small.device,
    )
    # The real message sizes of the largest bucket, each rank's block stamped rank + 1.
    per = _PROBE_ROWS // world
    b.local_big = [
        torch.full((per, n), float(rank + 1), dtype=bf16, device=dev)
        for n in _PROBE_WIDTHS
    ]
    b.out_big = [
        torch.empty((_PROBE_ROWS, n), dtype=bf16, device=dev) for n in _PROBE_WIDTHS
    ]
    torch.cuda.synchronize(dev)
    return b


def _gather_all(comm, b) -> list:
    """Phase B: a fixed list of all-gathers on the tensors of phase A, nothing else."""
    dev = comm.device
    _all_gather_rows(comm, b.out_small, b.local_small)
    torch.cuda.synchronize(dev)
    best = []
    for local, out in zip(b.local_big, b.out_big):
        t_best = float("inf")
        for i in range(_TIMED_ITERS):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _all_gather_rows(comm, out, local)
            torch.cuda.synchronize(dev)
            if i:  # the first call pays any lazy NCCL setup
                t_best = min(t_best, time.perf_counter() - t0)
        best.append(t_best)
    return best


def _compare(b, world) -> Optional[str]:
    """Phase C, local: the gathered rows against the full GEMM and the rank stamps."""
    if b.out_small.shape != b.ref_small.shape or not torch.equal(b.out_small, b.ref_small):
        return "gathered row blocks differ from the full GEMM"
    stamp = torch.arange(1, world + 1, dtype=torch.float32)
    for n, out in zip(_PROBE_WIDTHS, b.out_big):
        blocks = out.view(world, -1)
        lo = blocks.amin(dim=1).float().cpu()
        hi = blocks.amax(dim=1).float().cpu()
        if not (torch.equal(lo, stamp) and torch.equal(hi, stamp)):
            return f"rank-stamp mismatch at n={n}"
    return None


def _vote(tp_group, ok: bool) -> bool:
    """True only if every rank voted ok (gloo MIN over the CPU group barrier() uses)."""
    try:
        flag = torch.tensor([1 if ok else 0], dtype=torch.int64)
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
        )
        return int(flag.item()) == 1
    except Exception as e:
        logger.warning("Token-shard vote raised %r", e)
        return False


# The same gloo MIN vote for other start-up decisions of the model (one call per decision, on every rank).
vote_all_ranks = _vote


def _protocol(tp_group, parallel) -> Optional[str]:
    """Every rank that enters runs: phase A, vote, [phase B, phase C], vote.

    A local failure becomes a "no" vote, never a skipped step; phase B runs only when
    every rank passed phase A, so all ranks issue the same collectives or none.
    """
    world, rank = tp_group.world_size, tp_group.rank_in_group
    b = None
    try:
        reason = _layout_reason(tp_group, parallel)
        if reason is None:
            b = _prepare(tp_group.pynccl_comm, world, rank)
    except Exception as e:
        reason = f"local check raised {e!r}"
    if not _vote(tp_group, reason is None):
        return reason or "another rank failed the local checks"

    comm = tp_group.pynccl_comm
    best = None
    try:
        best = _gather_all(comm, b)
        reason = _compare(b, world)
    except Exception as e:
        reason = f"all-gather check raised {e!r}"
    if best is not None:
        parts = []
        for n, t in zip(_PROBE_WIDTHS, best):
            mb = _PROBE_ROWS * n * 2 / 1e6
            busbw = (world - 1) / world * mb / 1e3 / t
            parts.append(f"{mb:.0f} MB {t * 1e3:.3f} ms busbw {busbw:.0f} GB/s")
        logger.info("Token-shard probe rank=%d: nccl_all_gather %s", rank, "; ".join(parts))
    del b
    if not _vote(tp_group, reason is None):
        return reason or "another rank failed the all-gather check"
    return None


def _gemm_probe(dev, rank) -> None:
    # Log only. Never used to choose a path.
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    bf16 = torch.bfloat16
    parts = []
    for k, n in ((8192, 4096), (4096, 8192)):
        x = torch.full((_PROBE_ROWS, k), 0.5, dtype=bf16, device=dev)
        w = torch.full((n, k), 0.25, dtype=bf16, device=dev)
        ms = []
        for rows in (_PROBE_ROWS, _PROBE_ROWS // _WORLD):
            best = float("inf")
            for i in range(4):
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                y = bf16_gemm_dispatch(x[:rows], w, None)
                torch.cuda.synchronize(dev)
                if i:
                    best = min(best, time.perf_counter() - t0)
                del y
            ms.append(best * 1e3)
        parts.append(f"K={k} N={n} full {ms[0]:.3f} ms shard {ms[1]:.3f} ms")
        del x, w
    logger.info("Token-shard probe rank=%d: gemm %s", rank, "; ".join(parts))


def _free_gb(dev) -> float:
    return torch.cuda.mem_get_info(dev)[0] / 2**30


def prepare_token_shard(tp_group, parallel=None) -> None:
    """Decide once per process, eagerly, before any CUDA graph capture. Never raises.

    On any failure, on any rank, every rank keeps the stock GEMM path.
    """
    s = _STATE
    if s.tested:
        return
    s.tested = True
    t_start = time.perf_counter()
    rank = getattr(tp_group, "rank_in_group", 0)
    free0 = None
    try:
        reason = _entry_reason(tp_group)
    except Exception as e:
        reason = f"entry check raised {e!r}"
    if reason is not None:
        logger.warning(
            "Disabling token-sharded prefill projections (stock GEMM path): %s", reason
        )
        return
    try:
        if rank == 0 and torch.cuda.is_available():
            free0 = _free_gb(torch.cuda.current_device())
    except Exception:
        free0 = None
    try:
        reason = _protocol(tp_group, parallel)
    except Exception as e:  # not expected: _protocol handles its own failures
        reason = f"self-test raised {e!r}"
    if reason is None:
        s.world = tp_group.world_size
        s.rank = tp_group.rank_in_group
        s.comm = tp_group.pynccl_comm
        s.enabled = True
        logger.info(
            "Token-sharded prefill projections enabled: world=%d min_tokens=%d "
            "variant=%s pre=%s post=%s transport=nccl_all_gather",
            s.world,
            MIN_TOKENS,
            SHARD_PROJECTIONS,
            SHARD_PRE,
            SHARD_POST,
        )
        try:
            _gemm_probe(s.comm.device, s.rank)
        except Exception as e:
            logger.warning("Token-shard gemm probe skipped: %r", e)
    else:
        logger.warning(
            "Disabling token-sharded prefill projections (stock GEMM path): %s", reason
        )
    try:
        # Return the self-test's scratch to the driver before the KV cache is sized.
        torch.cuda.empty_cache()
        if free0 is not None:
            logger.info(
                "Token-shard probe rank=0: self-test %.2f s, free GPU memory %.2f GB "
                "before, %.2f GB after",
                time.perf_counter() - t_start,
                free0,
                _free_gb(torch.cuda.current_device()),
            )
    except Exception:
        pass


__all__ = [
    "MIN_TOKENS",
    "SHARD_PROJECTIONS",
    "gemm_token_ag",
    "prepare_token_shard",
    "token_shard_supported",
    "vote_all_ranks",
]
