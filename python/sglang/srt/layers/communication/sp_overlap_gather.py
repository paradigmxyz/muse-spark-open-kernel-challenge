"""The collectives of sequence-parallel prefill on the copy engines, overlapped with their matmuls.

Under LayerNorm SP a column-parallel participant such as ``qkv_proj`` gathers
every rank's sequence shard and multiplies the whole sequence: an NCCL
all-gather, then one GEMM. Here each rank stages its shard in a
symmetric-memory buffer and pulls the peers' shards with device-to-device
copies, which the copy engines run without taking SMs, and the GEMM runs in row
groups of whole shards as each group lands, so the copies of the next group
overlap the GEMM of this one. The bytes moved are the same.

A row-parallel participant such as ``o_proj`` multiplies the whole sequence and
reduce-scatters the product over an NCCL ring. Here the copy engines push each
row group's shards into their ranks' inboxes, in the same buffer, under the
GEMM of the next group, and every rank then sums its rows as the ring does.

Bitwise equal to the plain path, or not taken. A group's output rows are the
rows the whole GEMM computes only if cuBLAS takes a kernel with the same
reduction order for both shapes (one without split-K), and a sum is NCCL's only
in its ring's order. The first call of a shape, outside CUDA graph capture,
runs random data both ways on every rank; among the group counts bitwise equal
on all ranks it times each against the plain path and takes the fastest if it
is faster. Otherwise, and for a shape first met inside a capture, the plain
collective stays.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# Below this many tokens two barriers and the staging copy cost about what the
# overlap can hide, and the plain collective stays.
MIN_TOKENS = 4096
# Row groups per matmul, tried in this order; a count must divide the TP size.
GROUPS = (8, 4, 2)
# The overlap must beat the plain path's eager time by this factor on the slowest rank.
MIN_SPEEDUP = 1.02

# Shape key -> what every rank agreed on: a gather's group count, a reduce-scatter's
# group count and ring step (0 and None: the plain path).
_choices: Dict[tuple, object] = {}
# (width, dtype) -> the workspace, or None where it is unavailable.
_workspaces: Dict[tuple, Optional["_Workspace"]] = {}
# (summands, dtype) -> their sum as one kernel, or None where chained adds stay.
_folds: Dict[tuple, object] = {}


class _Workspace:
    """This rank's staging rows in symmetric memory, views of every rank's, and a copy stream."""

    def __init__(self, group, rows: int, width: int, dtype: torch.dtype, device):
        from torch._C._distributed_c10d import _SymmetricMemory

        if torch.__version__ < "2.11.0":
            import torch.distributed._symmetric_memory as torch_symm_mem

            torch_symm_mem.enable_symm_mem_for_group(group.group_name)
        self.rows, self.width, self.dtype = rows, width, dtype
        nbytes = rows * width * torch.empty((), dtype=dtype).element_size()
        self._bytes = _SymmetricMemory.empty_strided_p2p(
            (nbytes,), [1], torch.uint8, device, group.group_name
        )
        self.handle = _SymmetricMemory.rendezvous(self._bytes)
        self.staged = [
            self.handle.get_buffer(peer, [rows, width], dtype)
            for peer in range(dist.get_world_size(group))
        ]
        self.storage = self.staged[dist.get_rank(group)]
        self.stream = torch.cuda.Stream(device=device)
        self.handle.barrier(channel=0)

    def fits(self, x: torch.Tensor) -> bool:
        return (
            x.shape[0] <= self.rows
            and x.shape[1] == self.width
            and x.dtype == self.dtype
        )


def group_order(rank: int, world: int, groups: int) -> List[List[int]]:
    """The ranks of each row group in the order this rank pulls them, its own group first.

    A group is ``world // groups`` consecutive ranks, whose shards are consecutive
    rows. Inside a group this rank starts at its own offset, so at each step of the
    pulls the TP ranks read from distinct peers.
    """
    size = world // groups
    own, offset = divmod(rank, size)
    return [
        [(own + step) % groups * size + (offset + i) % size for i in range(size)]
        for step in range(groups)
    ]


def group_rows(ranks: List[int], rows: int, num_tokens: int) -> Tuple[int, int]:
    """The output rows of a group: its shards' rows below ``num_tokens``."""
    return min(ranks) * rows, min((max(ranks) + 1) * rows, num_tokens)


def _capacity(rows: int, world: int) -> int:
    """Staging rows for the largest prefill a rank may shard, so the buffer never grows."""
    try:
        from sglang.srt.runtime_context import max_prefill_buffer_tokens

        tokens = max_prefill_buffer_tokens()
    except Exception:  # no published server context, as in a component test
        tokens = 0
    return max(rows, -(-tokens // world))


def _all_ranks(tp, values: List[int], op=dist.ReduceOp.MIN) -> List[int]:
    tensor = torch.tensor(values, dtype=torch.int64)
    dist.all_reduce(tensor, op=op, group=tp.cpu_group)
    return tensor.tolist()


def _micros(fn, reps: int = 3) -> int:
    """Eager time of ``fn`` in microseconds, after one call to warm it up."""
    fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    end.synchronize()
    return int(1000 * start.elapsed_time(end) / reps)


def _workspace(tp, x: torch.Tensor) -> Optional[_Workspace]:
    """The workspace for ``x``'s width and dtype; created on every rank at once (collective)."""
    key = (x.shape[1], x.dtype)
    if key not in _workspaces:
        # Peer copies need the TP group on one NVLink clique, which the custom
        # all-reduce has checked; every rank must agree before the rendezvous.
        ca_comm = tp.ca_comm
        usable = (
            ca_comm is not None
            and not getattr(ca_comm, "disabled", True)
            and getattr(ca_comm, "full_nvlink", True)
        )
        workspace = None
        if _all_ranks(tp, [int(usable)])[0]:
            # A gather stages one shard; a reduce-scatter's inbox takes one from every peer.
            rows = _capacity(x.shape[0], tp.world_size) * max(1, tp.world_size - 1)
            try:
                workspace = _Workspace(tp.cpu_group, rows, x.shape[1], x.dtype, x.device)
            except Exception as exc:  # e.g. no symmetric memory in this torch or driver
                logger.warning(
                    "LayerNorm SP gather stays on NCCL, TP rank %d: %r", tp.rank_in_group, exc
                )
            if not _all_ranks(tp, [int(workspace is not None)])[0]:
                workspace = None
        _workspaces[key] = workspace
    return _workspaces[key]


def _grouped(probe, weight, rows: int, world: int):
    """The plain path's matmul of ``probe``, and per count of GROUPS whether row groups give its bits."""
    whole = torch.nn.functional.linear(probe, weight)
    part = torch.empty_like(whole)
    passed = [0] * len(GROUPS)
    for i, groups in enumerate(GROUPS):
        if world % groups:
            continue
        for ranks in group_order(0, world, groups):
            lo, hi = group_rows(ranks, rows, probe.shape[0])
            if lo < hi:
                torch.mm(probe[lo:hi], weight.t(), out=part[lo:hi])
        passed[i] = int(torch.equal(part, whole))
    return whole, passed


def _fastest(tp, what: str, plain, overlap, counts: List[int], note: str = "") -> int:
    """Of ``counts``, the row groups whose ``overlap`` is fastest at the slowest rank, if it beats ``plain`` (else 0)."""
    choice, how = 0, "no peer access, or nothing bitwise equal to the plain path" + note
    if counts:
        times = [_micros(plain)] + [_micros(lambda g=g: overlap(g)) for g in counts]
        times = _all_ranks(tp, times, op=dist.ReduceOp.MAX)
        best = min(range(len(counts)), key=lambda i: times[i + 1])
        if times[best + 1] * MIN_SPEEDUP < times[0]:
            choice = counts[best]
        how = f"NCCL {times[0]} us, " + ", ".join(
            f"{g} row groups {t} us" for g, t in zip(counts, times[1:])
        )
    if tp.rank_in_group == 0 or len(_choices) < 2:
        # Every shape on the first rank; each other rank logs its first two.
        logger.info(
            "LayerNorm SP %s, TP rank %d: %s (%s)",
            *(what, tp.rank_in_group),
            f"copy engines, {choice} row groups{note}" if choice else "NCCL",
            how,
        )
    return choice


def _choose(tp, x: torch.Tensor, weight: torch.Tensor, num_tokens: int) -> int:
    """The row-group count every rank found bitwise equal and fastest, or 0 for the plain path."""
    rows, width = x.shape
    key = (rows, num_tokens, width, tuple(weight.shape), weight.stride(), x.dtype)
    if key in _choices:
        return _choices[key]
    if torch.cuda.is_current_stream_capturing():
        return 0  # decided by an eager call (each capture's warm-up runs one)
    world = tp.world_size
    workspace = _workspace(tp, x)
    passed = [0] * len(GROUPS)
    if workspace is not None and workspace.fits(x):
        generator = torch.Generator(device=x.device).manual_seed(0)
        probe = torch.randn(
            (num_tokens, width), dtype=x.dtype, device=x.device, generator=generator
        )
        passed = _grouped(probe, weight, rows, world)[1]
        del probe

    def plain():
        gathered = x.new_empty((rows * world, width))
        tp.all_gather_into_tensor(gathered, x)
        return torch.nn.functional.linear(gathered[:num_tokens], weight)

    _choices[key] = _fastest(
        tp,
        f"gather of {num_tokens} tokens into a {weight.shape[0]}-wide matmul",
        plain,
        lambda g: _gather_matmul(tp, workspace, x, weight, num_tokens, g),
        [g for g, ok in zip(GROUPS, _all_ranks(tp, passed)) if ok],
    )
    return _choices[key]


def _gather_matmul(tp, workspace, x, weight, num_tokens: int, groups: int):
    rank, world, rows = tp.rank_in_group, tp.world_size, x.shape[0]
    order = group_order(rank, world, groups)
    gathered = x.new_empty((rows * world, x.shape[1]))
    out = x.new_empty((num_tokens, weight.shape[0]))
    main = torch.cuda.current_stream()
    # No peer still reads this rank's previous shard; then every shard is staged.
    workspace.handle.barrier(channel=0)
    workspace.storage[:rows].copy_(x)
    workspace.handle.barrier(channel=0)
    workspace.stream.wait_stream(main)
    landed = []
    with torch.cuda.stream(workspace.stream):
        for ranks in order:
            for peer in ranks:
                if peer != rank:
                    gathered[peer * rows : (peer + 1) * rows].copy_(
                        workspace.staged[peer][:rows]
                    )
            event = torch.cuda.Event()
            event.record()
            landed.append(event)
    gathered[rank * rows : (rank + 1) * rows].copy_(x)
    weight_t = weight.t()
    for ranks, event in zip(order, landed):
        main.wait_event(event)
        lo, hi = group_rows(ranks, rows, num_tokens)
        if lo < hi:
            torch.mm(gathered[lo:hi], weight_t, out=out[lo:hi])
    # The copies are done before the next call's barrier and before ``gathered`` is freed.
    main.wait_stream(workspace.stream)
    return out


def _fold(parts: List[torch.Tensor]) -> torch.Tensor:
    """``parts`` summed left to right, each partial sum rounded to the dtype: a ring's reduction."""
    key = (len(parts), parts[0].dtype)
    if _folds.get(key):
        return _folds[key](*parts)
    out = torch.add(parts[0], parts[1])
    for part in parts[2:]:
        out.add_(part)
    if key not in _folds and not torch.cuda.is_current_stream_capturing():
        _folds[key] = None
        if parts[0].dtype == torch.bfloat16 and 2 < len(parts) <= 8:
            # The chain as one elementwise kernel: FP32 adds, each rounded to nearest even at BF16's 16 bits.
            step = (
                " s += (float)a{}; u = __float_as_uint(s);"
                " s = s == s ? __uint_as_float((u + 0x7fffu + (u >> 16 & 1u)) & 0xffff0000u) : s;"
            )
            code = "template <typename T> T sp_fold{}({}) {{ float s = (float)a0; unsigned u;{} return (T)s; }}"
            code = code.format(
                len(parts),
                ", ".join(f"T a{i}" for i in range(len(parts))),
                "".join(map(step.format, range(1, len(parts)))),
            )
            try:
                fold = torch.cuda.jiterator._create_jit_fn(code)
                if torch.equal(fold(*parts), out):
                    _folds[key] = fold
            except Exception:  # no run-time compiler in this build: the adds stay
                pass
    return out


def _ring_sum(inbox, own, world: int, step: int):
    """``own`` and the shards of ``inbox`` (the ranks after this one, in rank order) summed by a ring.

    The ring hands a partial sum ``step`` ranks on at a time and ends at this rank.
    """
    shards = inbox.split(own.shape[0])
    return _fold([shards[step * i % world - 1] for i in range(1, world)] + [own])


def _matmul_push(tp, workspace, x, weight, groups: int):
    """``x @ weight.T`` (``x`` without a weight) by row groups, each shard pushed to its rank's inbox.

    Returns this rank's inbox, complete, and its own rows.
    """
    rank, world = tp.rank_in_group, tp.world_size
    rows = x.shape[0] // world
    full = x if weight is None else x.new_empty((x.shape[0], weight.shape[0]))
    main = torch.cuda.current_stream()
    # Every rank has summed its last inbox, and no peer still reads a staged shard.
    workspace.handle.barrier(channel=0)
    order = group_order(rank, world, groups)
    for ranks in order[1:] + order[:1]:  # its own group last: its own rows are not sent
        if weight is not None:
            lo, hi = group_rows(ranks, rows, x.shape[0])
            torch.mm(x[lo:hi], weight.t(), out=full[lo:hi])
        workspace.stream.wait_stream(main)  # this group's copies run under the GEMM of the next
        with torch.cuda.stream(workspace.stream):
            for peer in ranks:
                if peer != rank:
                    slot = ((rank - peer) % world - 1) * rows
                    workspace.staged[peer][slot : slot + rows].copy_(
                        full[peer * rows : (peer + 1) * rows]
                    )
    main.wait_stream(workspace.stream)
    workspace.handle.barrier(channel=0)  # every rank's shards have landed
    return workspace.storage, full[rank * rows : (rank + 1) * rows]


def _choose_scatter(tp, x, weight):
    """(row groups, ring step) every rank found bitwise equal and fastest, or None for the plain path."""
    key = ("rs", tuple(x.shape), tuple(weight.shape), weight.stride(), x.dtype)
    if key in _choices:
        return _choices[key]
    if torch.cuda.is_current_stream_capturing():
        return None  # decided by an eager call, as a gather
    world, rows = tp.world_size, x.shape[0] // tp.world_size
    steps = sorted({1, world - 1})
    # Random rows that differ from rank to rank, so that the order of a sum shows.
    generator = torch.Generator(device=x.device).manual_seed(tp.rank_in_group)
    probe = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
    whole, passed = _grouped(probe, weight, rows, world)
    workspace = _workspace(tp, whole[:rows])
    ring = [0] * len(steps)
    if workspace is not None and workspace.fits(whole[rows:]):
        # NCCL's sum of this rank's rows, and the pushed shards summed in each ring order.
        nccl = whole.new_empty((rows, whole.shape[1]))
        tp.reduce_scatter_tensor(nccl, whole)
        inbox, own = _matmul_push(tp, workspace, whole, None, 1)
        ring = [int(torch.equal(_ring_sum(inbox, own, world, s), nccl)) for s in steps]
    del probe, whole
    passed = _all_ranks(tp, passed + ring)
    step = next((s for s, ok in zip(steps, passed[len(GROUPS) :]) if ok), 0)

    def plain():
        full = torch.nn.functional.linear(x, weight)
        out = full.new_empty((rows, full.shape[1]))
        tp.reduce_scatter_tensor(out, full)
        return out

    groups = _fastest(
        tp,
        f"reduce-scatter of {x.shape[0]} tokens after a {weight.shape[0]}-wide matmul",
        plain,
        lambda g: _ring_sum(*_matmul_push(tp, workspace, x, weight, g), world, step),
        [g for g, ok in zip(GROUPS, passed) if ok and step],
        f", ring step {step}",
    )
    _choices[key] = (groups, step) if groups else None
    return _choices[key]


def _unsupported(world: int, x, weight, tokens: int) -> bool:
    return (
        world not in (2, 4, 8)
        or tokens < MIN_TOKENS
        or torch.version.hip is not None
        or not x.is_cuda
        or x.dim() != 2
        or x.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype != x.dtype
    )


def all_gather_matmul(
    x: torch.Tensor, weight: torch.Tensor, num_tokens: int
) -> Optional[torch.Tensor]:
    """``all_gather(x)[:num_tokens] @ weight.T`` over the TP group, or None for the plain path.

    ``x`` is this rank's ``[rows, K]`` sequence shard (the token count padded to a
    multiple of the TP size, as the entry scatter pads it). The caller has checked
    that the plain path's matmul is ``F.linear`` with this weight and no bias.
    Every rank takes the same branch: the tests below depend only on shapes and on
    decisions all ranks agreed on.
    """
    tp = get_parallel().tp_group
    world = tp.world_size
    if _unsupported(world, x, weight, num_tokens) or num_tokens > x.shape[0] * world:
        return None
    x = x.contiguous()
    groups = _choose(tp, x, weight, num_tokens)
    if not groups:
        return None
    workspace = _workspaces[(x.shape[1], x.dtype)]
    return _gather_matmul(tp, workspace, x, weight, num_tokens, groups)


def matmul_reduce_scatter(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """``reduce_scatter(x @ weight.T)`` over the TP group, or None for the plain path.

    ``x`` holds every rank's rows; otherwise as ``all_gather_matmul``.
    """
    tp = get_parallel().tp_group
    world = tp.world_size
    if _unsupported(world, x, weight, x.shape[0]) or x.shape[0] % world:
        return None
    x = x.contiguous()
    choice = _choose_scatter(tp, x, weight)
    if choice is None:
        return None
    workspace = _workspaces[(weight.shape[0], x.dtype)]
    return _ring_sum(*_matmul_push(tp, workspace, x, weight, choice[0]), world, choice[1])
