"""Overlap gathered sequence parallelism's attention collectives with their GEMMs.

Gathered SP (muse_spark_gathered_sp.py) runs the attention projections as an all-gather
then a GEMM (qkv_proj) and a GEMM then a reduce-scatter (o_proj), each a separate NCCL call
on the compute stream. torch's symmetric-memory fused ops pipeline the same two steps in 8
rank-sized pieces: the peer copies run on a second stream while cuBLAS multiplies the pieces
already received (torch/distributed/_symmetric_memory, torch 2.14.1, the version
python/pyproject.toml pins). The three MoE collectives stay NCCL: their consumer, the Marlin
experts, reloads its weights per piece.

Three things make this safe to ship without a node to try it on:
  * The fused ops' P2P workspace is allocated once, at the largest SP forward, before any
    CUDA graph is captured (a captured graph bakes the workspace address in, and torch refuses
    to grow it during capture). A shape that would not fit takes the NCCL path.
  * prepare() runs the real ops, eagerly and inside a CUDA graph capture and replay, against
    NCCL at the largest SP forward's qkv_proj and o_proj shapes. Every rank must pass, agreed by
    an all-reduce, or the whole group stays on NCCL.
  * SGLANG_OKC_SP_OVERLAP=0 turns it off.

The sizing, gate and engagement-line logic is stdlib only, so it can be tested off-GPU.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

ENV_NAME = "SGLANG_OKC_SP_OVERLAP"
_OFF_VALUES = frozenset({"0", "false", "off", "no"})
# NCCL's bf16 ring rounds at each of 7 hops at K = 8192 (about 1.5e-2 of the max); a wrong piece is O(1).
_SELFTEST_TOL = 5e-2


def overlap_env_enabled(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(ENV_NAME, "1").strip().lower() not in _OFF_VALUES


def rows_per_rank(num_tokens: int, world_size: int) -> int:
    """Rows of one rank's shard: SP pads the token count up to a multiple of the group."""
    return -(-num_tokens // world_size)


def bytes_needed(
    kind: str, num_tokens: int, world_size: int, width: int, itemsize: int = 2
) -> int:
    """Bytes of P2P workspace one fused call needs.

    "ag" (fused_all_gather_matmul): this rank's shard, [rows, width = K].
    "rs" (fused_matmul_reduce_scatter): two chunk buffers, [rows, width = N] each.
    """
    chunk = rows_per_rank(num_tokens, world_size) * width * itemsize
    if kind == "ag":
        return chunk
    if kind == "rs":
        return 2 * chunk
    raise ValueError(f"unknown collective kind {kind!r}")


def workspace_bytes(
    max_tokens: int, world_size: int, hidden_size: int, itemsize: int = 2
) -> int:
    """The workspace to allocate: the larger of the two fused calls at the largest SP forward."""
    return max(
        bytes_needed(kind, max_tokens, world_size, hidden_size, itemsize)
        for kind in ("ag", "rs")
    )


class _State:
    prepared = False
    ready = False
    reason = "unprepared"
    capacity = 0
    world_size = 0
    hidden_size = 0


_state = _State()


def is_ready() -> bool:
    return _state.ready


def reason() -> str:
    return _state.reason


def fits(
    kind: str,
    *,
    num_tokens: Optional[int],
    world_size: int,
    width: int,
    itemsize: int = 2,
    ready: Optional[bool] = None,
    capacity: Optional[int] = None,
) -> bool:
    """Whether one fused call of this shape may run: prepared, and inside the workspace."""
    if not (_state.ready if ready is None else ready):
        return False
    cap = _state.capacity if capacity is None else capacity
    if num_tokens is None or num_tokens <= 0 or cap <= 0:
        return False
    return bytes_needed(kind, num_tokens, world_size, width, itemsize) <= cap


def forward_uses_overlap(
    num_tokens: Optional[int],
    *,
    world_size: Optional[int] = None,
    hidden_size: Optional[int] = None,
    ready: Optional[bool] = None,
    capacity: Optional[int] = None,
) -> bool:
    """Whether a SP forward of this token count runs both attention collectives fused.

    The same inputs the linears read (token count, hidden size, the TP group), so the
    per-forward count matches what the captured graph for that bucket does.
    """
    world = _state.world_size if world_size is None else world_size
    hidden = _state.hidden_size if hidden_size is None else hidden_size
    return all(
        fits(
            kind,
            num_tokens=num_tokens,
            world_size=world,
            width=hidden,
            ready=ready,
            capacity=capacity,
        )
        for kind in ("ag", "rs")
    )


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


class SpOverlapStats:
    """SP-engaged forwards that ran the attention collectives fused vs. on NCCL.

    Plain ints, no GPU work: prefill graphs replay without the model's Python, so the
    count is made per forward from the decision the captured graph embodies. Logs the
    first forward, every ``log_every``-th fused one, and at most every ``log_interval_s``
    seconds after, so the newest counts sit near the end of a truncated log.
    """

    def __init__(
        self,
        log_every: int = 64,
        log_interval_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.symm = 0
        self.nccl = 0
        self.log_every = log_every
        self.log_interval_s = log_interval_s
        self._clock = clock
        self._last_log = None
        self._args = (False, "unprepared", 0)
        self._beat = False
        self._verdict_logged = False

    @staticmethod
    def format_line(
        symm: int, nccl: int, ready: bool, why: str, capacity_bytes: int
    ) -> str:
        return "[sp-overlap] mode=%s symm_fwd=%d nccl_fwd=%d cap_mib=%d why=%s" % (
            "symm_mem" if ready else "nccl",
            symm,
            nccl,
            capacity_bytes >> 20,
            why,
        )

    def line(self) -> str:
        return self.format_line(self.symm, self.nccl, *self._args)

    def record(self, fused: bool, ready: bool, why: str, capacity_bytes: int) -> None:
        self._args = (ready, why, capacity_bytes)
        if not self._beat:
            self._beat = True
            _start_beat(self.line, "okc-sp-overlap-beat")
        if fused:
            self.symm += 1
            due = self.symm == 1 or self.symm % self.log_every == 0
        else:
            self.nccl += 1
            due = self.nccl == 1
        now = self._clock()
        if not due and self._last_log is not None:
            due = now - self._last_log >= self.log_interval_s
        if due:
            self._last_log = now
            logger.info(self.line())

    def log_verdict_once(self, ready: bool, why: str, capacity_bytes: int) -> None:
        """Log the prepare() verdict once and count nothing: a serve check keeps only
        the startup log's tail, and prepare()'s own line comes before it."""
        if self._verdict_logged:
            return
        self._verdict_logged = True
        logger.info(self.format_line(self.symm, self.nccl, ready, why, capacity_bytes))


_stats = SpOverlapStats()


def record_forward(engaged: bool, num_tokens: Optional[int]) -> None:
    """Count one SP-engaged forward. One that did not engage SP counts nothing; the
    first such forward (the warmup request's) logs the prepare() verdict."""
    if not engaged:
        _stats.log_verdict_once(_state.ready, _state.reason, _state.capacity)
        return
    _stats.record(
        forward_uses_overlap(num_tokens), _state.ready, _state.reason, _state.capacity
    )


def _disable(why: str) -> bool:
    _state.ready = False
    _state.reason = why
    logger.info("[sp-overlap] disabled: %s", why)
    return False


def _agree(ok: bool, device_group) -> bool:
    """True only when every rank of the group says ok."""
    import torch
    import torch.distributed as dist

    flag = torch.tensor(
        [1 if ok else 0], dtype=torch.int32, device=torch.cuda.current_device()
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=device_group)
    return bool(flag.item())


def _max_rel_err(out, ref) -> float:
    ref_f = ref.float()
    scale = ref_f.abs().max().clamp_min(1e-6)
    return float(((out.float() - ref_f).abs().max() / scale).item())


def _selftest_cases(
    device_group, world_size: int, rank: int, *, rows, k_in, n_out, k_loc, n_full
):
    """AG-matmul and matmul-RS calls at qkv_proj's and o_proj's shapes, with their NCCL answers."""
    import torch
    import torch.distributed as dist

    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev)
    gen.manual_seed(20260 + rank)
    name = device_group.group_name

    def rnd(*shape):
        return torch.randn(*shape, device=dev, dtype=torch.bfloat16, generator=gen)

    a_shard = rnd(rows, k_in)
    w_col = rnd(n_out, k_in)
    gathered = torch.empty(rows * world_size, k_in, device=dev, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(gathered, a_shard, group=device_group)
    ag_ref = gathered @ w_col.t()

    a_full = rnd(rows * world_size, k_loc)
    w_row = rnd(n_full, k_loc)
    partial = a_full @ w_row.t()
    rs_ref = torch.empty(rows, n_full, device=dev, dtype=torch.bfloat16)
    dist.reduce_scatter_tensor(rs_ref, partial, op=dist.ReduceOp.SUM, group=device_group)
    del gathered, partial

    def ag_fused():
        _, outs = torch.ops.symm_mem.fused_all_gather_matmul(
            a_shard.contiguous(),
            [w_col.t()],
            gather_dim=0,
            group_name=name,
            return_A=False,
        )
        return outs[0]

    def rs_fused():
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            a_full, w_row.t(), "sum", scatter_dim=0, group_name=name
        )

    return [("all_gather_matmul", ag_fused, ag_ref), ("matmul_reduce_scatter", rs_fused, rs_ref)]


def _run_selftest(device_group, world_size: int, rank: int, shapes) -> Optional[str]:
    """Eager, then graph capture and replay. Returns a short failure code, or None."""
    import torch

    cases = _selftest_cases(device_group, world_size, rank, **shapes)
    eager_ok = True
    for label, fn, ref in cases:
        err = _max_rel_err(fn(), ref)
        torch.cuda.synchronize()
        if not err < _SELFTEST_TOL:
            eager_ok = False
            logger.warning("[sp-overlap] eager %s rel_err=%.3g on rank %d", label, err, rank)
    if not _agree(eager_ok, device_group):
        return "eager_mismatch"
    graph = torch.cuda.CUDAGraph()
    captured = None
    capture_ok = True
    try:
        with torch.cuda.graph(graph):
            captured = [fn() for _, fn, _ in cases]
    except Exception as exc:
        capture_ok = False
        logger.warning("[sp-overlap] graph capture failed on rank %d: %r", rank, exc)
    if not _agree(capture_ok, device_group):
        return "capture_failed"
    graph.replay()
    torch.cuda.synchronize()
    replay_ok = True
    for (label, _, ref), out in zip(cases, captured):
        err = _max_rel_err(out, ref)
        if not err < _SELFTEST_TOL:
            replay_ok = False
            logger.warning("[sp-overlap] replay %s rel_err=%.3g on rank %d", label, err, rank)
    return None if replay_ok else "replay_mismatch"


def prepare(
    *,
    device_group,
    world_size: int,
    rank: int,
    hidden_size: int,
    max_tokens: int,
    qkv_width: int,
    o_in_width: int,
) -> bool:
    """Allocate the workspace and self-test; call on every rank of the TP group, before graph capture.

    qkv_width and o_in_width are one rank's qkv_proj output and o_proj input columns.
    """
    if _state.prepared:
        return _state.ready
    _state.prepared = True
    _state.world_size = world_size
    _state.hidden_size = hidden_size
    if not overlap_env_enabled():
        return _disable("env_off")
    need = workspace_bytes(max_tokens, world_size, hidden_size)
    ok = True
    try:
        import torch.distributed._symmetric_memory as symm_mem

        symm_mem.get_symm_mem_workspace(device_group.group_name, min_size=need)
    except Exception as exc:
        ok = False
        logger.warning("[sp-overlap] workspace allocation failed on rank %d: %r", rank, exc)
    if not _agree(ok, device_group):
        return _disable("workspace_unavailable")
    why = None
    shapes = dict(
        rows=rows_per_rank(max_tokens, world_size),
        k_in=hidden_size,
        n_out=qkv_width,
        k_loc=o_in_width,
        n_full=hidden_size,
    )
    try:
        why = _run_selftest(device_group, world_size, rank, shapes)
    except Exception as exc:
        logger.warning("[sp-overlap] selftest raised on rank %d: %r", rank, exc)
        why = "selftest_raised"
    import torch

    # The selftest's ~1 GB goes back to the driver before the KV pool is sized.
    torch.cuda.empty_cache()
    if not _agree(why is None, device_group):
        return _disable(why or "selftest_failed_on_peer")
    _state.capacity = need
    _state.ready = True
    _state.reason = "ok"
    logger.info(
        "[sp-overlap] ready: workspace %d MiB for %d tokens, hidden %d, tp %d",
        need >> 20,
        max_tokens,
        hidden_size,
        world_size,
    )
    return True
