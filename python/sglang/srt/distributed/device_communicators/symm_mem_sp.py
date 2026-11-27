# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel reduce-scatter and all-gather over one symmetric buffer: SM kernels store into peers'
buffers over NVLink, barriers inside. The reduce-scatter adds partials in NCCL's ring order, one bf16 rounding
a hop, so it matches a ring reduce-scatter bit for bit (``matches_nccl`` checks before use); with ``round_once``
it adds in fp32 and rounds once, the custom all-reduce's precision.
"""

import torch
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    _blockwise_barrier,
    _sync_threads,
)

MAX_WORLD = 8
# 16 warps x 8 bf16 (16 B) a thread; measured on 4 H200s (docs/sp_collectives_20261117.md).
_BLOCK = 4096
_NUM_WARPS = 16


@triton.jit
def _peer(p: tl.constexpr, b0, b1, b2, b3, b4, b5, b6, b7):
    r = b0
    if p == 1:
        r = b1
    if p == 2:
        r = b2
    if p == 3:
        r = b3
    if p == 4:
        r = b4
    if p == 5:
        r = b5
    if p == 6:
        r = b6
    if p == 7:
        r = b7
    return r


@triton.jit
def _reduce_scatter_kernel(
    x, out, b0, b1, b2, b3, b4, b5, b6, b7, pads, shard,
    RANK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr, ONCE: tl.constexpr,
):
    # Peers have left their previous use of the buffer before anyone writes it.
    _blockwise_barrier(pads, RANK, WORLD, sem="relaxed")
    _sync_threads()
    first = tl.program_id(0) * BLOCK
    step = tl.num_programs(0) * BLOCK
    for start in range(first, shard, step):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < shard
        for j in tl.static_range(1, WORLD):
            p = (RANK + j) % WORLD
            v = tl.load(x + p * shard + offs, mask=mask)
            dst = _peer(p, b0, b1, b2, b3, b4, b5, b6, b7)
            tl.store(dst + RANK * shard + offs, v, mask=mask)
    _sync_threads()
    _blockwise_barrier(pads, RANK, WORLD, sem="acq_rel")
    _sync_threads()
    own = _peer(RANK, b0, b1, b2, b3, b4, b5, b6, b7)
    for start in range(first, shard, step):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < shard
        # Ring order: rank+1 starts the chain, this rank adds last, bf16 rounding a hop; ONCE keeps fp32 to the store.
        acc = tl.load(own + ((RANK + 1) % WORLD) * shard + offs, mask=mask).to(tl.float32)
        for j in tl.static_range(2, WORLD):
            v = tl.load(own + ((RANK + j) % WORLD) * shard + offs, mask=mask)
            acc += v.to(tl.float32)
            if not ONCE:
                acc = acc.to(tl.bfloat16).to(tl.float32)
        v = tl.load(x + RANK * shard + offs, mask=mask)
        tl.store(out + offs, (acc + v.to(tl.float32)).to(tl.bfloat16), mask=mask)


@triton.jit
def _all_gather_kernel(
    x, b0, b1, b2, b3, b4, b5, b6, b7, pads, shard,
    RANK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr,
):
    _blockwise_barrier(pads, RANK, WORLD, sem="relaxed")
    _sync_threads()
    for start in range(tl.program_id(0) * BLOCK, shard, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < shard
        v = tl.load(x + offs, mask=mask)
        for j in tl.static_range(WORLD):
            dst = _peer((RANK + j) % WORLD, b0, b1, b2, b3, b4, b5, b6, b7)
            tl.store(dst + RANK * shard + offs, v, mask=mask)
    _sync_threads()
    _blockwise_barrier(pads, RANK, WORLD, sem="acq_rel")


class SymmMemSPCollectives:
    """One bf16 symmetric buffer of ``max_numel`` elements a rank, shared by the
    collectives below; a gather's result lives in it until the next call."""

    def __init__(self, *, device_group, max_numel: int, max_blocks: int):
        with torch.inference_mode(False), torch.no_grad():
            self.buf = symm_mem.empty(
                max_numel, dtype=torch.bfloat16, device=torch.cuda.current_device()
            )
        hdl = symm_mem.rendezvous(self.buf, device_group)
        self.rank, self.world_size = hdl.rank, hdl.world_size
        self.pads = hdl.signal_pad_ptrs_dev
        peers = [
            hdl.get_buffer(p, (max_numel,), torch.bfloat16)
            for p in range(self.world_size)
        ]
        self.peers = peers + peers[:1] * (MAX_WORLD - self.world_size)
        # Each CTA owns world_size uint32 slots of the signal pad.
        self.max_blocks = min(
            max_blocks, symm_mem.get_signal_pad_size() // (4 * self.world_size)
        )

    def fits(self, x: torch.Tensor, numel: int) -> bool:
        start = self.buf.data_ptr()
        return (
            x.dtype == torch.bfloat16
            and x.is_contiguous()
            and numel <= self.buf.numel()
            and numel % (16 * self.world_size) == 0
            and x.data_ptr() % 16 == 0
            and not start <= x.data_ptr() < start + self.buf.numel() * 2
        )

    def _launch(self, kernel, *args, shard: int, **consts) -> None:
        grid = (max(1, min(self.max_blocks, triton.cdiv(shard, _BLOCK))),)
        kernel[grid](
            *args, *self.peers, self.pads, shard,
            RANK=self.rank, WORLD=self.world_size, BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            **consts,
        )

    def reduce_scatter(
        self, out: torch.Tensor, full: torch.Tensor, *, round_once: bool = False
    ) -> None:
        self._launch(
            _reduce_scatter_kernel, full, out, shard=out.numel(), ONCE=round_once
        )

    def all_gather(self, shard: torch.Tensor) -> torch.Tensor:
        self._launch(_all_gather_kernel, shard, shard=shard.numel())
        rows = shard.shape[0] * self.world_size
        return self.buf[: shard.numel() * self.world_size].view(rows, *shard.shape[1:])

    def matches_nccl(self, *, reduce_scatter, all_gather, width: int) -> bool:
        """Bitwise check against the group's ``reduce_scatter`` and ``all_gather`` at a latency- and a bandwidth-bound
        size, on values over 2^-8..2^8; also compiles both kernels."""
        ok = True
        gen = torch.Generator(device=self.buf.device).manual_seed(1234 + self.rank)
        for rows in (16, 512):
            n = rows * self.world_size
            full = torch.randn(n, width, generator=gen, device=self.buf.device)
            scale = torch.randint(-8, 9, (n, 1), generator=gen, device=self.buf.device)
            full = (full * torch.exp2(scale.float())).to(torch.bfloat16)
            if not self.fits(full, full.numel()):
                return False
            ref = full.new_empty(rows, width)
            mine = torch.empty_like(ref)
            reduce_scatter(ref, full)
            self.reduce_scatter(mine, full)
            gathered = torch.empty_like(full)
            all_gather(gathered, ref)
            # Every rank launches every collective, or peers would wait at a kernel barrier.
            same_gather = torch.equal(gathered, self.all_gather(ref))
            ok = torch.equal(ref, mine) and same_gather and ok
            # Small integers add exactly at either precision, so the round-once sum has the ring's bits.
            whole = full.float().round_().clamp_(-8, 8).to(full.dtype)
            reduce_scatter(ref, whole)
            self.reduce_scatter(mine, whole, round_once=True)
            ok = torch.equal(ref, mine) and ok
        return ok
