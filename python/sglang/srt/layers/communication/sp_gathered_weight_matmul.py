"""Sequence-parallel row-parallel linear through an all-to-all and a gathered weight.

All-to-all the input (this rank's ``M/tp`` rows, all ``K`` columns) and run one GEMM against the
full ``[N, K]`` weight, instead of a local GEMM over ``K/tp`` columns plus a reduce-scatter of BF16
partial sums: ``tp`` times fewer elements moved when ``N == K``. The weight gather runs ahead on a
copy engine. One GEMM accumulates all ``K`` products in FP32 and rounds once to BF16, at least as
close to an FP32 reference as rounding each rank's partial sum.

The all-to-all is an SM kernel, the weight gather ``cudaMemcpy2DAsync`` copies. Input buffers
alternate between two slots with one barrier per call: a rank passes call ``i + 1``'s barrier only
after all ranks finished call ``i - 1``'s GEMM, which read the slot call ``i + 1`` writes. 2D copies
cannot be retargeted by ``cudaGraphExecUpdate``, so CUDA graphs that hold them are not deduplicated.
"""

from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from cuda.bindings import runtime as _cudart
except ImportError:  # pragma: no cover
    _cudart = None


def _memcpy_2d(
    dst: int,
    dpitch: int,
    src: int,
    spitch: int,
    width: int,
    height: int,
    stream: torch.cuda.Stream,
) -> None:
    (err,) = _cudart.cudaMemcpy2DAsync(
        dst,
        dpitch,
        src,
        spitch,
        width,
        height,
        _cudart.cudaMemcpyKind.cudaMemcpyDefault,
        stream.cuda_stream,
    )
    if err != _cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemcpy2DAsync failed: {err}")


@triton.jit
def _push_rows(x, dst_ptrs, rows, lo, width, world, BLOCK: tl.constexpr):
    # Row lo + p // world goes to destination p % world, so all peers receive at once.
    d = tl.program_id(0) % world
    r = lo + tl.program_id(0) // world
    dst = tl.load(dst_ptrs + d).to(tl.pointer_type(x.dtype.element_ty))
    c = tl.arange(0, BLOCK)
    v = tl.load(x + (d * rows + r) * width + c, mask=c < width)
    tl.store(tl.multiple_of(dst, 16) + r * width * world + c, v, mask=c < width)


# Rows per rank from which the second half's all-to-all runs under the first half's GEMM (8xH200).
_PIPELINE_MIN_ROWS = 1024


def gathered_weight_matmul_supported() -> bool:
    if _cudart is None or not torch.cuda.is_available():
        return False
    try:
        from torch.distributed import _symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return True


class SPGatheredWeightRowParallel:
    """Owns the symmetric buffers of a stack of same-shape row-parallel linears.

    ``linears[i].weight`` (``[N, K/tp]``) is re-homed into symmetric memory. ``matmul(i, x)`` takes
    the full-sequence ``[M_pad, K/tp]`` input (``M_pad`` a multiple of tp) and returns this rank's
    ``[M_pad/tp, N]`` rows. Per call, same order on every rank: ``schedule_prefetch(i)`` /
    ``issue_prefetch()`` (after call ``i - 1``), ``wait_prefetch()``, ``matmul(i, x)``.
    """

    def __init__(
        self, linears: List[torch.nn.Module], group: dist.ProcessGroup, max_tokens: int
    ):
        import torch.distributed._symmetric_memory as symm_mem

        weight = linears[0].weight
        self.n, self.k_shard = weight.shape
        self.dtype = weight.dtype
        self.device = weight.device
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.k = self.k_shard * self.world
        self.esize = weight.element_size()
        if self.k_shard * self.esize % 16:
            raise ValueError("shards must be 16-byte aligned")
        self.block = triton.next_power_of_2(self.k_shard)
        self.max_rows = -(-max_tokens // self.world)

        self.weights = symm_mem.empty(
            (len(linears), self.n, self.k_shard), dtype=self.dtype, device=self.device
        )
        for i, linear in enumerate(linears):
            if linear.weight.shape != weight.shape or linear.weight.dtype != self.dtype:
                raise ValueError("gathered-weight linears must share shape and dtype")
            self.weights[i].copy_(linear.weight.data)
            linear.weight.data = self.weights[i]
        self.weight_handle = symm_mem.rendezvous(self.weights, group)
        self.inputs = symm_mem.empty(
            (2, self.max_rows, self.k), dtype=self.dtype, device=self.device
        )
        self.input_handle = symm_mem.rendezvous(self.inputs, group)
        # Per slot, where this rank's column block starts in each peer's input slot.
        col = self.rank * self.k_shard * self.esize
        peers = self.input_handle.buffer_ptrs
        table = [[p + col + s * self.inputs[0].nbytes for p in peers] for s in (0, 1)]
        self.push_ptrs = torch.tensor(table, dtype=torch.int64, device=self.device)
        self.full_weights = torch.empty(
            (2, self.n, self.k), dtype=self.dtype, device=self.device
        )
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.push_stream = torch.cuda.Stream(device=self.device)
        self.pipeline = self._slices_exact(group)
        self._scheduled: Optional[int] = None
        for handle, local in (
            (self.weight_handle, self.weights),
            (self.input_handle, self.inputs),
        ):
            if handle.buffer_ptrs[self.rank] != local.data_ptr():
                raise RuntimeError("unexpected symmetric-memory buffer layout")

    def num_layers(self) -> int:
        return self.weights.shape[0]

    def schedule_prefetch(self, index: int) -> None:
        """Mark layer ``index``'s gather as due; ``issue_prefetch`` launches it when the links are idle."""
        self._scheduled = index

    def issue_prefetch(self) -> None:
        if self._scheduled is not None:
            self.prefetch(self._scheduled)
            self._scheduled = None

    def prefetch(self, index: int) -> None:
        """Gather layer ``index``'s full weight into slot ``index % 2`` on the copy stream, ordered
        after the GEMM that last read the slot (call ``index - 2``).
        """
        stream = self.copy_stream
        stream.wait_stream(torch.cuda.current_stream())
        shard_bytes = self.k_shard * self.esize
        dst = self.full_weights[index % 2].data_ptr()
        offset = index * self.n * shard_bytes
        with torch.cuda.stream(stream):
            for step in range(self.world):
                src_rank = (self.rank + step) % self.world
                _memcpy_2d(
                    dst + src_rank * shard_bytes,
                    self.k * self.esize,
                    self.weight_handle.buffer_ptrs[src_rank] + offset,
                    shard_bytes,
                    shard_bytes,
                    self.n,
                    stream,
                )

    def wait_prefetch(self) -> None:
        torch.cuda.current_stream().wait_stream(self.copy_stream)

    def matmul(self, index: int, x: torch.Tensor) -> torch.Tensor:
        m_pad, k_shard = x.shape
        rows = m_pad // self.world
        if (
            k_shard != self.k_shard
            or rows * self.world != m_pad
            or rows > self.max_rows
        ):
            raise ValueError("input does not match the gathered-weight buffers")
        x = x.contiguous()
        slot = index % 2
        a, w = self.inputs[slot, :rows], self.full_weights[slot]
        split = rows // 2 if self.pipeline and rows >= _PIPELINE_MIN_ROWS else rows
        self._push(x, slot, rows, 0, split)
        if split == rows:
            return F.linear(a, w)
        pushed = torch.cuda.Event()
        pushed.record()

        # Queued after the first GEMM, which must reach the SMs first (else no gain in CUDA graphs).
        def push_rest():
            self.push_stream.wait_event(pushed)
            with torch.cuda.stream(self.push_stream):
                self._push(x, slot, rows, split, rows)
            torch.cuda.current_stream().wait_stream(self.push_stream)

        return self._sliced_linear(a, w, split, push_rest)

    def _push(self, x, slot: int, rows: int, lo: int, hi: int) -> None:
        _push_rows[((hi - lo) * self.world,)](
            x, self.push_ptrs[slot], rows, lo, self.k_shard, self.world, self.block
        )
        self.input_handle.barrier(channel=slot + (2 if lo else 0))

    def _sliced_linear(self, a, w, split: int, between=None) -> torch.Tensor:
        out = a.new_empty((a.shape[0], self.n))
        torch.mm(a[:split], w.t(), out=out[:split])
        if between is not None:
            between()
        torch.mm(a[split:], w.t(), out=out[split:])
        return out

    def _slices_exact(self, group: dist.ProcessGroup) -> bool:
        """Whether two row-piece GEMMs equal one GEMM bit for bit at every pipelined size."""
        a, w = self.inputs[0].normal_(), self.full_weights[0].normal_()
        ok = torch.tensor(1, device=self.device)
        for m in range(_PIPELINE_MIN_ROWS, self.max_rows + 1):
            ok &= (self._sliced_linear(a[:m], w, m // 2) == F.linear(a[:m], w)).all()
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        return bool(ok)
