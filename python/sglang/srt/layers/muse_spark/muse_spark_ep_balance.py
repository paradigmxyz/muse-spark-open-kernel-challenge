"""Exact load balancing for expert-parallel prefill.

Under TP + EP every rank holds the full routed batch but computes only its own
experts, and the expert all-reduce waits for the slowest rank. The routing is
replicated, so every rank derives the same plan: the tail rows of an
overloaded rank's busiest expert move to the least loaded rank, which receives
that expert's packed weights and adds those rows to its own partial sum. Every
routed (token, expert) pair is still computed exactly once with the same
weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class OffloadPiece:
    expert: int  # global expert id
    owner: int  # rank that holds the expert's weights
    helper: int  # rank that computes the moved rows
    begin: int  # moved rows: positions [begin, end) of the expert's slots,
    end: int  # in ascending slot order


def plan_offload(
    counts: Sequence[int],
    num_ranks: int,
    *,
    min_rows: int,
    transfer_rows: int,
    max_pieces: int,
    granularity: int = 128,
) -> List[OffloadPiece]:
    """Deterministic plan from global per-expert row counts.

    A rank's load is its rows with each expert's rows rounded up to whole
    ``granularity``-row tiles, as a grouped GEMM computes them. ``transfer_rows``
    is the cost of receiving one expert's weights, in rows of work, charged to
    the helper. Experts are owned contiguously by rank.
    """

    def tiles(rows: int) -> int:
        return -(-rows // granularity) * granularity

    per_rank = len(counts) // num_ranks
    kept = list(counts)
    load = [
        sum(tiles(count) for count in counts[r * per_rank : (r + 1) * per_rank])
        for r in range(num_ranks)
    ]
    pieces: List[OffloadPiece] = []
    while len(pieces) < max_pieces:
        mean = sum(load) / num_ranks
        busiest = max(range(num_ranks), key=lambda r: (load[r], -r))
        idlest = min(range(num_ranks), key=lambda r: (load[r], r))
        excess = load[busiest] - mean
        room = mean - load[idlest] - transfer_rows
        experts = range(busiest * per_rank, (busiest + 1) * per_rank)
        expert = max(experts, key=lambda e: (kept[e], -e))
        rows = int(min(excess, room, kept[expert])) // granularity * granularity
        if rows < min_rows:
            break
        pieces.append(
            OffloadPiece(expert, busiest, idlest, kept[expert] - rows, kept[expert])
        )
        before = tiles(kept[expert])
        kept[expert] -= rows
        load[busiest] -= before - tiles(kept[expert])
        load[idlest] += tiles(rows) + transfer_rows
    return pieces


_CONNECTED_GROUPS = set()


def create_communicator(group) -> None:
    """Create the group's NCCL communicator once while the model loads, so it
    counts before KV sizing (eager collectives would create it later)."""
    import torch

    if group.unique_name not in _CONNECTED_GROUPS:
        _CONNECTED_GROUPS.add(group.unique_name)
        torch.distributed.all_reduce(torch.zeros(1, device=group.device), group=group.device_group)


def _map_peers(tensors, group) -> Optional[List[List[int]]]:
    """Every rank's address of each of ``tensors`` (rank order), mapped into
    this process over CUDA IPC; None on every rank unless all ranks map all."""
    import ctypes

    import torch.distributed as dist

    from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    lib, world, peers = CudaRTLibrary(), group.world_size, None
    try:  # cudaIpcGetMemHandle takes the base of the containing allocation
        meta = []
        for tensor in tensors:
            base, address = ctypes.c_void_p(), ctypes.c_void_p(tensor.data_ptr())
            if ctypes.CDLL("libcuda.so.1").cuMemGetAddressRange_v2(ctypes.byref(base), None, address):
                raise RuntimeError("cuMemGetAddressRange failed")
            meta.append((lib.cudaIpcGetMemHandle(base), tensor.data_ptr() - base.value))
    except (OSError, RuntimeError):
        meta = None
    metas = [None] * world
    dist.all_gather_object(metas, meta, group=group.cpu_group)
    try:
        if None not in metas:
            peers = [
                [
                    tensor.data_ptr() if r == group.rank_in_group
                    else lib.cudaIpcOpenMemHandle(metas[r][i][0]).value + metas[r][i][1]
                    for r in range(world)
                ]
                for i, tensor in enumerate(tensors)
            ]
    except RuntimeError:
        peers = None
    mapped = [None] * world
    dist.all_gather_object(mapped, peers is not None, group=group.cpu_group)
    return peers if all(mapped) else None


class OffloadExchange:
    """Moves offloaded expert work for one MoE layer's packed experts.

    Built lazily in the eager prefill region at the same call on every rank,
    so its one-time all-gathers are matched. A helper pulls each piece's
    packed weights straight from the owner's copy with the copy engine: no
    collective, and no SM time on either rank. ``peers`` is None when the
    weights cannot be mapped; callers then plan no offload."""

    def __init__(self, experts, hopper, group, max_pieces: Optional[int] = None):
        import torch

        from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        self.max_pieces = max_pieces
        self.rank = group.rank_in_group
        self.world = group.world_size
        self.num_local = experts.num_local_experts
        self.hopper = hopper
        tables = torch.cat(
            (
                hopper.bases_a.to(torch.float32),
                hopper.bases_b.to(torch.float32),
                hopper.global_scale_a.to(torch.float32),
                hopper.global_scale_b.to(torch.float32),
            )
        ).contiguous()
        gathered = group.all_gather(tables.view(1, -1), dim=0)  # [world, 4 * E]
        e = self.num_local
        self.bases_a = gathered[:, :e].reshape(-1).to(torch.int32)
        self.bases_b = gathered[:, e : 2 * e].reshape(-1).to(torch.int32)
        self.scale_a = gathered[:, 2 * e : 3 * e].reshape(-1).to(torch.bfloat16)
        self.scale_b = gathered[:, 3 * e :].reshape(-1).to(torch.bfloat16)
        self.peers = _map_peers((hopper.w_a, hopper.w_b), group)
        self.stream = torch.cuda.Stream(hopper.w_a.device)
        self.cudart = CudaRTLibrary()  # its constructor scans /proc/self/maps

    def exchange(self, plan: List[OffloadPiece], stream=None):
        """Start pulling the packed weights of the pieces this rank helps with
        on ``stream`` (default: a side stream). Returns ({piece index: (w_a,
        w_b)}, done); the reading stream must wait for the event ``done``
        first. ``done`` is None when this rank pulls nothing."""
        import ctypes

        import torch

        w_a, w_b = self.hopper.w_a, self.hopper.w_b
        size_a, size_b = w_a.shape[1], w_b.shape[1]
        piece_bytes = size_a + size_b
        mine = [index for index, piece in enumerate(plan) if piece.helper == self.rank]
        if not mine:
            return {}, None
        # Sized for the largest plan so every layer reuses the same cached block.
        capacity = (len(plan) if self.max_pieces is None else self.max_pieces) * piece_bytes
        recv = torch.empty(max(len(mine) * piece_bytes, capacity), dtype=torch.uint8, device=w_a.device)
        stream = stream or self.stream
        stream.wait_stream(torch.cuda.current_stream())  # earlier reads of the block
        lib = self.cudart
        received = {}
        for slot, index in enumerate(mine):
            piece = plan[index]
            local = piece.expert - piece.owner * self.num_local
            peer_a, peer_b = (peers[piece.owner] for peers in self.peers)
            dst = recv[slot * piece_bytes : (slot + 1) * piece_bytes]
            for to, src, nbytes in (
                (dst.data_ptr(), peer_a + local * size_a, size_a),
                (dst.data_ptr() + size_a, peer_b + local * size_b, size_b),
            ):
                lib.CUDART_CHECK(
                    lib.lib.cudaMemcpyAsync(
                        ctypes.c_void_p(to), ctypes.c_void_p(src), ctypes.c_size_t(nbytes), 4,
                        ctypes.c_void_p(stream.cuda_stream),
                    )
                )
            received[index] = (dst[:size_a], dst[size_a:])
        done = torch.cuda.Event()
        done.record(stream)
        return received, done
