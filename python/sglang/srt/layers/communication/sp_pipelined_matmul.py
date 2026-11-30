"""SP prefill all-gather + matmul and matmul + reduce-scatter.

Same math as torch.ops.symm_mem.fused_all_gather_matmul / fused_matmul_reduce_
scatter (a GEMM per rank chunk, FP32 rank-order sum, one rounding) with one
barrier per step, none at entry or exit. In a call, a slot write waits for a
barrier every rank reaches after its last read of the slot. Between calls of a
method, SP attention runs a TP collective (this or NCCL), which no rank can
finish before every rank finished its pulls; graph replay keeps that order.
Each barrier is issued after the previous one completed: one channel serves.
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

_STAGE = 3  # all-gather input; slots 0-2 rotate as reduce-scatter chunks


@triton.jit
def _reduce_kernel(
    partials, peer, out, n, world: tl.constexpr, peer_rank: tl.constexpr
):
    # torch's reduce_partials_first_dim_kernel; chunk ``peer_rank`` over NVLink.
    offs = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
    mask = offs < n
    acc = tl.zeros((1024,), tl.float32)
    for r in tl.static_range(0, world):
        if r == peer_rank:
            vals = tl.load(peer + offs, mask=mask, other=0.0)
        else:
            vals = tl.load(partials + r * n + offs, mask=mask, other=0.0)
        acc += vals.to(tl.float32)
    tl.store(out + offs, acc.to(out.dtype.element_ty), mask=mask)


class SPPipelinedMatmul:
    """Collective: construct on every rank of ``group``, before graph capture."""

    def __init__(self, group, max_rows, width, dtype):
        import torch.distributed._symmetric_memory as symm_mem

        self.world, self.rank = dist.get_world_size(group), dist.get_rank(group)
        self.slot = (max_rows // self.world) * width
        self.buffer = symm_mem.empty(4 * self.slot, dtype=dtype, device="cuda")
        self.handle = symm_mem.rendezvous(self.buffer, group.group_name)
        # High priority: barriers dispatch before GEMM blocks ready with them.
        self.copy_streams = [torch.cuda.Stream(priority=-1) for _ in range(2)]
        self.gemm_stream = torch.cuda.Stream()  # chunk GEMMs overlap tails

    def _slot(self, rank, slot, shape):
        dtype = self.buffer.dtype
        return self.handle.get_buffer(rank, shape, dtype, slot * self.slot)

    def all_gather_matmul(self, shard, weight):
        """``all_gather(shard) @ weight.T``; one barrier, before peers pull."""
        (m, k), world, rank = shard.shape, self.world, self.rank
        main, copy = torch.cuda.current_stream(), self.copy_streams[0]
        out = shard.new_empty((m * world, weight.shape[0]))
        gathered = shard.new_empty((m * world, k))
        copy.wait_stream(main)
        with torch.cuda.stream(copy):
            self._slot(rank, _STAGE, (m, k)).copy_(shard)
            self.handle.barrier(channel=0)
        # A barrier launched next to a resident full-wave GEMM waits for it.
        main.wait_stream(copy)
        self.gemm_stream.wait_stream(copy)
        torch.mm(shard, weight.t(), out=out[rank * m : (rank + 1) * m])
        for step in range(1, world):
            src = (rank + step) % world
            rows = slice(src * m, (src + 1) * m)
            with torch.cuda.stream(copy):
                gathered[rows].copy_(self._slot(src, _STAGE, (m, k)))
            stream = self.gemm_stream if step % 2 else main
            stream.wait_stream(copy)
            with torch.cuda.stream(stream):
                torch.mm(gathered[rows], weight.t(), out=out[rows])
        main.wait_stream(self.gemm_stream)
        return out

    def matmul_reduce_scatter(self, x, weight):
        """``reduce_scatter(x @ weight.T)``. Barrier ``s`` follows GEMM ``s`` and
        pull ``s - 2``; pull ``s`` and GEMM ``s + 1`` (slot ``(s + 1) % 3``,
        last pulled in step ``s - 2``) wait for it."""
        world, rank, main = self.world, self.rank, torch.cuda.current_stream()
        m, n = x.shape[0] // world, weight.shape[0]
        chunks, partials = x.chunk(world), x.new_empty((world, m, n))
        released = None
        for step in range(1, world):
            if released is not None:  # also keeps barriers off resident GEMMs
                main.wait_event(released)
            out = self._slot(rank, step % 3, (m, n))
            torch.mm(chunks[(rank + step) % world], weight.t(), out=out)
            copy = self.copy_streams[step % 2]
            copy.wait_stream(main)
            with torch.cuda.stream(copy):
                self.handle.barrier(channel=0)
                released = torch.cuda.Event()
                released.record(copy)
                if step < world - 1:
                    src = (rank - step) % world
                    partials[src].copy_(self._slot(src, step % 3, (m, n)))
            if step == min(2, world - 1):
                torch.mm(chunks[rank], weight.t(), out=partials[rank])
        for copy in self.copy_streams:
            main.wait_stream(copy)
        out = x.new_empty((m, n))
        peer = (rank + 1) % world
        peer_chunk = self._slot(peer, (world - 1) % 3, (m, n))
        grid = (triton.cdiv(m * n, 1024),)
        _reduce_kernel[grid](partials, peer_chunk, out, m * n, world, peer)
        return out
