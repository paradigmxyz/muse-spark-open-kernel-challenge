import logging
import math
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_MIN_BYTES, _MAX_BYTES = 16 << 20, 512 << 20


class MultimemReduceBuffer:
    """In-place multimem all-reduce of prefill activations: ~465 GB/s bus
    bandwidth on 8 H100/H200 vs ~345 for NCCL's ring, if the producer writes
    into ``output()``. FP32 sum, one rounding. Off outside [16, 512] MiB."""

    def __init__(self, group, max_bytes: int):
        self.buffer: Optional[torch.Tensor] = None
        if (
            not _MIN_BYTES <= max_bytes <= _MAX_BYTES
            or group.world_size not in (4, 6, 8)
            or torch.version.hip is not None
            or torch.cuda.get_device_capability()[0] < 9
        ):
            return
        try:
            import torch.distributed._symmetric_memory as symm_mem

            self.group_name = group.device_group.group_name
            buffer = symm_mem.empty(max_bytes // 2, dtype=torch.bfloat16, device="cuda")
            handle = symm_mem.rendezvous(buffer, self.group_name)
        except (ImportError, RuntimeError) as e:
            logger.info("Multimem all-reduce unavailable: %s", e)
            return
        if handle.multicast_ptr != 0:
            self.buffer, self.handle = buffer, handle
            self.rank, self.world_size = group.rank_in_group, group.world_size

    def output(self, shape: Sequence[int]) -> Optional[torch.Tensor]:
        """A bf16 view to write a partial sum into, or None (same on all ranks)."""
        numel = math.prod(shape)
        if (
            self.buffer is None
            or numel % 8  # 16-byte vectors
            or not _MIN_BYTES <= numel * 2 <= self.buffer.numel() * 2
            or torch.compiler.is_compiling()
        ):
            return None
        return self.buffer[:numel].view(shape)

    def all_reduce_(self, out: torch.Tensor) -> torch.Tensor:
        torch.ops.symm_mem.multimem_all_reduce_(out, "sum", self.group_name)
        return out

    def reduce_scatter(self, out: torch.Tensor) -> torch.Tensor:
        """This rank's block of rows of the sum of ``out`` (from :meth:`output`):
        bitwise those rows of :meth:`all_reduce_`, without its broadcast shot."""
        rows = out.shape[0] // self.world_size
        result = out.new_empty((rows, *out.shape[1:]))
        n16 = result.numel() // 8
        self.handle.barrier(channel=0)  # all partial sums written
        _multimem_ld_reduce_bf16[(triton.cdiv(n16, 1024),)](
            self.handle.multicast_ptr + self.rank * result.numel() * 2,
            result.view(torch.int32),
            n16,
            BLOCK=1024,
        )
        self.handle.barrier(channel=1)  # all read before the next write
        return result


@triton.jit
def _multimem_ld_reduce_bf16(mc_addr, out_ptr, n16, BLOCK: tl.constexpr):
    # 8 bf16 per lane, summed over ranks by the NVSwitch.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n16
    addr = mc_addr + tl.where(mask, offs, 0).to(tl.int64) * 16
    v0, v1, v2, v3 = tl.inline_asm_elementwise(
        "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        [addr],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )
    tl.store(out_ptr + offs * 4, v0, mask=mask)
    tl.store(out_ptr + offs * 4 + 1, v1, mask=mask)
    tl.store(out_ptr + offs * 4 + 2, v2, mask=mask)
    tl.store(out_ptr + offs * 4 + 3, v3, mask=mask)
