"""Token-row sharding of Muse Spark prefill across the TP group.

Stock computes the pooler, unpooler, router, norms and FP32 residual boundaries for
every token on every rank. A ``RowShard`` gives each rank ``ceil(M / world)``
consecutive token rows instead; the last ranks are zero padded. Row-wise ops on a
shard produce the rows the replicated op would; only the collectives move data
between ranks. The shard depends only on the token count, so every rank (and every
replay of a captured prefill graph bucket) takes the same branch.
"""

from __future__ import annotations

import functools
import logging
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Callable, Iterator, Optional

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.layers.muse_spark import muse_spark_startup_report as startup_report

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
        DedupedCudaGraphRegistry,
    )

logger = logging.getLogger(__name__)


class RowShard:
    """Rows ``[start, start + rows)`` of an ``M``-row prefill batch."""

    __slots__ = ("group", "num_tokens", "rows", "start")

    def __init__(self, group: GroupCoordinator, num_tokens: int):
        self.group = group
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // group.world_size)
        self.start = group.rank_in_group * self.rows

    def local(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's ``[rows, ...]`` slice of a replicated ``[M, ...]`` tensor."""
        return _pad_rows(x[self.start : self.start + self.rows], self.rows)

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """All-gather every rank's ``[rows, ...]`` slice into the ``[M, ...]`` tensor."""
        out = x.new_empty((self.rows * self.group.world_size, *x.shape[1:]))
        self.group.all_gather_into_tensor(out, x.contiguous())
        return out[: self.num_tokens]

    def gather_rows(
        self, *tensors: Optional[torch.Tensor]
    ) -> tuple[Optional[torch.Tensor], ...]:
        """``gather`` for several ``[rows, n_i]`` tensors of any dtypes, in one collective."""
        present = [t for t in tensors if t is not None]
        packed = torch.cat([t.contiguous().view(torch.uint8) for t in present], dim=1)
        widths = [t.shape[1] * t.element_size() for t in present]
        gathered = iter(self.gather(packed).split(widths, dim=1))
        # A fresh copy: a column slice's byte offset need not align to its dtype.
        return tuple(
            None
            if t is None
            else next(gathered)
            .clone(memory_format=torch.contiguous_format)
            .view(t.dtype)
            for t in tensors
        )

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        """Sum the ranks' partial ``[M, ...]`` tensors; keep this rank's ``[rows, ...]``."""
        # Where stock's all-reduce of x would take the custom all-reduce, which sums the
        # partials once in FP32, reduce in FP32 too; NCCL rounds to x.dtype after each hop.
        ca_comm = self.group.ca_comm
        sum_fp32 = (
            x.dtype != torch.float32
            and ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_ar(x)
        )
        return self._reduce_scatter(x, sum_fp32=sum_fp32)

    def _reduce_scatter(self, x: torch.Tensor, *, sum_fp32: bool) -> torch.Tensor:
        partial = x.float() if sum_fp32 else x.contiguous()
        partial = _pad_rows(partial, self.rows * self.group.world_size)
        out = partial.new_empty((self.rows, *partial.shape[1:]))
        self.group.reduce_scatter_tensor(out, partial)
        return out.to(x.dtype)


def _pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    if x.shape[0] == rows:
        return x
    return F.pad(x, (0, 0, 0, rows - x.shape[0]))


# ===== Load-time self-test =====

# Prefill graph buckets on both sides of stock's custom all-reduce limit at width 8192 (1,024 tokens on H200).
SELF_TEST_TOKENS = (576, 2048)
_SELF_TEST_ROUNDS = 2


class _Inputs(msgspec.Struct, frozen=True):
    """Static inputs of one bucket's collectives; ``rows`` is the shard's row count."""

    partial: torch.Tensor  # bf16 [M, hidden]: this rank's summand
    hidden_rows: torch.Tensor  # bf16 [rows, hidden]
    expert_rows: torch.Tensor  # bf16 [rows, expert_hidden]
    scores: torch.Tensor  # fp32 [rows, top_k]
    ids: torch.Tensor  # int32 [rows, top_k]
    replicated: torch.Tensor  # bf16 [M, expert_hidden]


class _Case(msgspec.Struct, frozen=True):
    shard: RowShard
    inputs: _Inputs
    outputs: list[torch.Tensor]
    replay: Callable[[], None]


class _Session(msgspec.Struct, frozen=True):
    registry: Optional[DedupedCudaGraphRegistry]
    pool: object


def run_load_self_test(
    group: GroupCoordinator, *, hidden_size: int, expert_hidden_size: int, top_k: int
) -> bool:
    """Whether every TP rank's row-shard collectives, captured at two prefill graph buckets as the
    prefill graph runner captures them (deduplicated when stock dedup is on), replay alternately
    with exact results. Collective: every TP rank must call it, in the same order."""
    widths = (hidden_size, expert_hidden_size, top_k)
    cases: list[_Case] = []
    with _graph_session() as session:
        try:
            error = _attempt(lambda: _capture_cases(group, widths, session, cases))
            error = _agree(group, error)
            if error is None:
                error = _agree(group, _attempt(lambda: _replay_cases(cases)))
            executables = (
                session.registry.stats()[1] if session.registry is not None else None
            )
        finally:
            cases.clear()
    if group.rank_in_group == 0:
        if error is None:
            startup_report.log(
                logger,
                logging.INFO,
                "[muse-spark] prefill row-shard collectives replay exactly from %s CUDA graphs "
                "at M=%s (%s executable(s)); prefill sharding stays on",
                "deduplicated" if executables is not None else "plain",
                SELF_TEST_TOKENS,
                executables if executables is not None else len(SELF_TEST_TOKENS),
            )
        else:
            startup_report.log(
                logger,
                logging.WARNING,
                "[muse-spark] prefill row-shard collectives failed their CUDA graph self-test (%s); "
                "prefill sharding (both switches) off on every rank",
                error,
            )
    return error is None


@contextmanager
def _graph_session() -> Iterator[_Session]:
    """The prefill graph runner's capture setting: a side stream, one pool for every bucket, and
    stock's dedup registry when dedup is on. Frees everything on exit."""
    from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
        DedupedCudaGraphMixin,
    )

    registry = DedupedCudaGraphMixin().build_deduped_cuda_graph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            yield _Session(registry=registry, pool=torch.cuda.graph_pool_handle())
    finally:
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        if registry is not None:
            registry.close()
        torch.cuda.empty_cache()


def _attempt(step: Callable[[], Optional[str]]) -> Optional[str]:
    try:
        return step()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _agree(group: GroupCoordinator, error: Optional[str]) -> Optional[str]:
    """``error``, or a peer's failure: every rank learns whether all passed (MIN on the CPU group)."""
    if error is not None:
        logger.warning(
            "[muse-spark] TP rank %d: row-shard collective self-test: %s",
            group.rank_in_group,
            error,
        )
    passed = torch.tensor([int(error is None)], dtype=torch.int32)
    torch.distributed.all_reduce(
        passed, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    if error is None and passed.item() == 0:
        return "failed on another TP rank"
    return error


def _capture_cases(
    group: GroupCoordinator,
    widths: tuple[int, int, int],
    session: _Session,
    cases: list[_Case],
) -> Optional[str]:
    # Eager runs (which execute the collectives) all come before any capture, and a mismatch
    # does not stop the schedule: a rank that left it early would leave its peers waiting.
    # They take the eager serving path (torch.distributed NCCL), so its communicator is also
    # created here, before KV cache sizing, rather than at the first eager sharded prefill.
    error = None
    buckets = []
    for index, num_tokens in enumerate(SELF_TEST_TOKENS):
        shard = RowShard(group, num_tokens)
        inputs = _new_inputs(shard, widths)
        _fill(shard, inputs, salt=10 * index)
        outputs = _collectives(shard, inputs)
        error = error or _compare(shard, inputs, outputs, 10 * index, "eager")
        buckets.append((shard, inputs))
    # Captures run with pynccl on, as under graph_capture.
    pynccl = group.pynccl_comm
    with nullcontext() if pynccl is None else pynccl.change_state(enable=True):
        for shard, inputs in buckets:
            outputs, replay = _capture(
                functools.partial(_collectives, shard, inputs),
                registry=session.registry,
                pool=session.pool,
            )
            cases.append(
                _Case(shard=shard, inputs=inputs, outputs=outputs, replay=replay)
            )
    return error


def _replay_cases(cases: list[_Case]) -> Optional[str]:
    # Alternating buckets re-point a shared executable at every replay.
    error = None
    for round_index in range(_SELF_TEST_ROUNDS):
        for index, case in enumerate(cases):
            salt = 100 * (round_index + 1) + 10 * index
            _fill(case.shard, case.inputs, salt)
            case.replay()
            error = error or _compare(
                case.shard, case.inputs, case.outputs, salt, f"replay {round_index}"
            )
    return error


def _capture(
    body: Callable[[], list[torch.Tensor]],
    *,
    registry: Optional[DedupedCudaGraphRegistry],
    pool: object,
) -> tuple[list[torch.Tensor], Callable[[], None]]:
    # As BreakableCUDAGraphCapture: keep_graph for dedup, which instantiates at register.
    graph = torch.cuda.CUDAGraph(keep_graph=registry is not None)
    graph.capture_begin(pool=pool, capture_error_mode="global")
    try:
        outputs = body()
    finally:
        graph.capture_end()
    if registry is None:
        return outputs, graph.replay
    return outputs, registry.register(graph).replay


def _collectives(shard: RowShard, inputs: _Inputs) -> list[torch.Tensor]:
    """Each collective a sharded prefill forward issues through ``shard``."""
    gathered = shard.gather_rows(inputs.expert_rows, inputs.scores, None, inputs.ids)
    return [
        shard._reduce_scatter(inputs.partial, sum_fp32=True),
        shard._reduce_scatter(inputs.partial, sum_fp32=False),
        shard.gather(inputs.hidden_rows),
        *(t for t in gathered if t is not None),
        shard.gather(shard.local(inputs.replicated)),
    ]


def _new_inputs(shard: RowShard, widths: tuple[int, int, int]) -> _Inputs:
    hidden, expert_hidden, top_k = widths
    m, rows = shard.num_tokens, shard.rows

    def new(shape: tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=torch.cuda.current_device())

    return _Inputs(
        partial=new((m, hidden), torch.bfloat16),
        hidden_rows=new((rows, hidden), torch.bfloat16),
        expert_rows=new((rows, expert_hidden), torch.bfloat16),
        scores=new((rows, top_k), torch.float32),
        ids=new((rows, top_k), torch.int32),
        replicated=new((m, expert_hidden), torch.bfloat16),
    )


def _pattern(rows: torch.Tensor, cols: int, salt: int, modulus: int) -> torch.Tensor:
    """Integers in [-modulus // 2, modulus // 2] from global row, column and salt; exact in bf16 for
    modulus <= 257, and sums of 8 stay exact in any order for modulus <= 65."""
    columns = torch.arange(cols, dtype=torch.int32, device=rows.device)
    return (rows[:, None] * 7 + columns * 13 + salt) % modulus - modulus // 2


def _row_indices(
    shard: RowShard, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """int32 global indices of every row and of this rank's rows (padding included)."""
    every_row = torch.arange(shard.num_tokens, dtype=torch.int32, device=device)
    own_rows = torch.arange(
        shard.start, shard.start + shard.rows, dtype=torch.int32, device=device
    )
    return every_row, own_rows


def _fill(shard: RowShard, inputs: _Inputs, salt: int) -> None:
    device = inputs.partial.device
    rank = shard.group.rank_in_group
    every_row, own_rows = _row_indices(shard, device)
    hidden, expert_hidden = inputs.partial.shape[1], inputs.replicated.shape[1]
    top_k = inputs.ids.shape[1]
    inputs.partial.copy_(_pattern(every_row, hidden, salt + 31 * rank, 9))
    inputs.hidden_rows.copy_(_pattern(own_rows, hidden, salt + 1, 251))
    inputs.expert_rows.copy_(_pattern(own_rows, expert_hidden, salt + 2, 251))
    inputs.scores.copy_(_pattern(own_rows, top_k, salt + 3, 251) + 0.5)
    inputs.ids.copy_(_pattern(own_rows, top_k, salt + 4, 251))
    inputs.replicated.copy_(_pattern(every_row, expert_hidden, salt + 5, 251))


def _expected(shard: RowShard, inputs: _Inputs, salt: int) -> list[torch.Tensor]:
    hidden, expert_hidden = inputs.partial.shape[1], inputs.replicated.shape[1]
    top_k = inputs.ids.shape[1]
    every_row, own_rows = _row_indices(shard, inputs.partial.device)
    # Rows past the batch are the zero padding.
    total = (
        sum(
            _pattern(own_rows, hidden, salt + 31 * rank, 9)
            for rank in range(shard.group.world_size)
        )
        * (own_rows < shard.num_tokens)[:, None]
    )
    return [
        total.to(torch.bfloat16),
        total.to(torch.bfloat16),
        _pattern(every_row, hidden, salt + 1, 251).to(torch.bfloat16),
        _pattern(every_row, expert_hidden, salt + 2, 251).to(torch.bfloat16),
        (_pattern(every_row, top_k, salt + 3, 251) + 0.5).to(torch.float32),
        _pattern(every_row, top_k, salt + 4, 251).to(torch.int32),
        _pattern(every_row, expert_hidden, salt + 5, 251).to(torch.bfloat16),
    ]


_OUTPUT_NAMES = (
    "FP32 reduce-scatter",
    "BF16 reduce-scatter",
    "all-gather",
    "gather_rows (bf16)",
    "gather_rows (fp32)",
    "gather_rows (int32)",
    "local + all-gather",
)


def _compare(
    shard: RowShard,
    inputs: _Inputs,
    outputs: list[torch.Tensor],
    salt: int,
    when: str,
) -> Optional[str]:
    expected = _expected(shard, inputs, salt)
    for name, got, want in zip(_OUTPUT_NAMES, outputs, expected, strict=True):
        if got.dtype != want.dtype or not torch.equal(got, want):
            return f"{name} wrong in the {when} run at M={shard.num_tokens}"
    return None
