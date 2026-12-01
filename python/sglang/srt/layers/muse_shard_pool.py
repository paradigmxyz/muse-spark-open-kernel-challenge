"""Token-sharded pooler / unpooler for prefill chunks above the decode projection limit.

The pooler (hidden -> expert hidden) and unpooler (expert hidden -> hidden) are replicated GEMMs: every TP rank computes
all T rows. Their rows are independent, so each rank computes T/world rows and the full result is rebuilt with an
all-gather (pooler: [T, 4096], unpooler: [T, 8192]).

Bitwise: a row of a GEMM depends on how the BLAS reduces over K, and cuBLAS picks split-K (another reduction order) for
small M only. calibrate() finds, per weight shape, the row count M0 from which every M gives the same rows as a
full-chunk GEMM (--chunked-prefill-size rows); the sharded path
then runs only when the stock GEMM (M = T) is in that range, and each rank's slice is
zero padded to at least M0 rows, so its rows are bitwise the stock rows. It also runs only when that padded slice is
at most T/2 rows (else the padded slice costs what the full GEMM does). M0 is the max over the TP group, so every rank
takes the same path.

The unpooler keeps the all-reduce, then each rank unpools only its rows. Only chunked prefill is sharded (the
calibration range is the chunk size). SGLANG_MUSE_SPARK_SHARD_POOL=0 keeps the stock replicated path.
"""
import logging
from typing import Callable

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS as _GEMM_AG_MAX_TOKENS
from sglang.srt.environ import envs
from sglang.srt.layers.communication import muse_spark_sprs as sprs

MODE = int(envs.SGLANG_MUSE_SPARK_SHARD_POOL.get())  # 0: off
MIN_TOKENS = _GEMM_AG_MAX_TOKENS + 1  # decode / small-chunk projections (gemm_ag) keep their own path
CAL_MAX = 0  # the largest EXTEND chunk (chunk_cap()), set by calibrate(); larger T keeps the stock path, 0 = off
DENSE = 4096  # every M up to here is checked; above it every 61st (cuBLAS split-K is a small-M choice)
CAL_BYTES = 1 << 30  # calibration's x [CAL_MAX, k] + out [CAL_MAX, n] above this: that shape keeps the stock path
_M0 = {}  # (n, k) -> min rows (None: never shard this shape)


def chunk_cap() -> int:
    """The most rows one EXTEND forward can carry: the server's --chunked-prefill-size, or 0 when chunking is off
    (None / -1) or too small to shard (unbounded chunks would need an unbounded calibration: stock path)."""
    try:
        from sglang.srt.runtime_context import get_schedule

        n = int(get_schedule().chunked_prefill_size or 0)
    except Exception:  # noqa: BLE001 - no schedule (e.g. a unit test): stock path
        n = 0
    return n if n > MIN_TOKENS else 0


def calibrate(group, n: int, k: int, gemm: Callable, device=None) -> None:
    """Find M0 for weight [n, k] once (about 1 s per shape on an H200); call at model init on every rank."""
    global CAL_MAX
    if not CAL_MAX:
        CAL_MAX = chunk_cap()  # same server args on every rank, so the same value
    if MODE == 0 or not CAL_MAX or (n, k) in _M0 or group.world_size == 1:
        return
    if CAL_MAX * (n + k) * 2 > CAL_BYTES:  # same on every rank (same shape and chunk size)
        _M0[(n, k)] = None
        return
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    g = torch.Generator(device=dev).manual_seed(1234)
    w = (torch.randn(n, k, generator=g, device=dev) * 0.02).to(torch.bfloat16)
    x = torch.randn(CAL_MAX, k, generator=g, device=dev).to(torch.bfloat16)
    ref = gemm(x, w)[:16]
    ms = list(range(16, DENSE + 1)) + list(range(DENSE + 61, CAL_MAX, 61)) + [CAL_MAX - 1]
    bad = torch.zeros(len(ms), dtype=torch.bool, device=dev)
    for i, m in enumerate(ms):
        bad[i] = (gemm(x[:m], w)[:16] != ref).any()
    worst = max([m for m, b in zip(ms, bad.tolist()) if b], default=0)
    m0 = torch.tensor([worst + 1], dtype=torch.int64, device=dev)
    if torch.distributed.is_initialized():  # same M0 on every rank, so every rank takes the same path
        torch.distributed.all_reduce(m0, op=torch.distributed.ReduceOp.MAX, group=getattr(group, "device_group", None))
    m0 = int(m0.item())
    _M0[(n, k)] = m0 if m0 <= CAL_MAX // 2 else None  # sharding must leave room for a win
    if group.rank_in_group == 0:
        logging.getLogger(__name__).info("muse_shard_pool [%d, %d]: M0 %s", n, k, _M0[(n, k)])
    del w, x, ref


def active(group, x: torch.Tensor, weight: torch.Tensor) -> bool:
    m0 = _M0.get(tuple(weight.shape))
    t = sprs.T if sprs.ACTIVE else x.shape[0]  # with sequence-parallel boundaries x can be this rank's rows of T
    return (
        MODE != 0
        and m0 is not None
        and group.world_size > 1
        and x.dim() == 2
        and MIN_TOKENS <= t <= CAL_MAX
        and 2 * max(-(-t // group.world_size), m0) <= t  # padded slice <= half the rows, else no win
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    )


def _rows(x: torch.Tensor, rank: int, world: int, rows: int) -> torch.Tensor:
    """This rank's ceil(T / world) rows of x, zero padded to `rows` (>= ceil(T / world))."""
    t = x.shape[0]
    c = -(-t // world)
    part = x[rank * c : min((rank + 1) * c, t)]
    if part.shape[0] == rows:
        return part
    out = x.new_zeros((rows,) + x.shape[1:])
    out[: part.shape[0]] = part
    return out


def _local(x: torch.Tensor, weight: torch.Tensor, rank: int, world: int, gemm: Callable) -> torch.Tensor:
    c = -(-x.shape[0] // world)
    return gemm(_rows(x, rank, world, max(c, _M0[tuple(weight.shape)])), weight)[:c]


def _gather(group, local: torch.Tensor, t: int) -> torch.Tensor:
    out = torch.empty((local.shape[0] * group.world_size,) + local.shape[1:], dtype=local.dtype, device=local.device)
    group.all_gather_into_tensor(out, local.contiguous())
    return out[:t]


def _own(mine: torch.Tensor, weight: torch.Tensor, gemm: Callable) -> torch.Tensor:
    """_local's GEMM (same padded M) on this rank's rows, given as sprs.my_rows lays them out"""
    return gemm(_rows(mine, 0, 1, max(mine.shape[0], _M0[tuple(weight.shape)])), weight)[: mine.shape[0]]


def pool(group, x: torch.Tensor, weight: torch.Tensor, gemm: Callable) -> torch.Tensor:
    """gemm(x, weight) with the rows split over the group; x is the same on every rank, or this rank's rows (SPRS-1b)."""
    if sprs.ACTIVE and x.shape[0] != sprs.T:
        return _gather(group, _own(x, weight, gemm), sprs.T)
    return _gather(group, _local(x, weight, group.rank_in_group, group.world_size, gemm), x.shape[0])


def reduce_unpool(group, partial: torch.Tensor, weight: torch.Tensor, gemm: Callable) -> torch.Tensor:
    """gemm(sum over ranks of partial, weight), each rank unpooling its rows only."""
    world, rank, t = group.world_size, group.rank_in_group, partial.shape[0]
    if sprs.ACTIVE:  # this rank's rows, reduced in stock's order; the FFN boundary runs on them
        return _own(sprs.reduce_scatter(partial), weight, gemm)
    return _gather(group, _local(group.all_reduce(partial), weight, rank, world, gemm), t)
