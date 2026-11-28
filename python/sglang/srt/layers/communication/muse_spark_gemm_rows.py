from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import torch
import torch.nn.functional as F
if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
MIN_TOKENS = 2048
def gemm_rows_supported(comm: Optional[PyNcclCommunicator], x: torch.Tensor, weight: torch.Tensor) -> bool:
    if comm is None or not comm.available:
        return False
    return (x.dim() == 2 and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and x.shape[0] >= MIN_TOKENS and x.shape[1] == weight.shape[1] and x.is_contiguous())
def _block_rows(comm: PyNcclCommunicator, num_tokens: int) -> int:
    return -(-num_tokens // comm.world_size)
def _gather_rows(comm: PyNcclCommunicator, block: torch.Tensor, weight: torch.Tensor, num_tokens: int,) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    local = bf16_gemm_dispatch(block, weight, None)
    out = torch.empty(comm.world_size * block.shape[0], weight.shape[0], dtype=local.dtype, device=local.device,)
    with comm.change_state(enable=True):
        comm.all_gather(output_tensor=out, input_tensor=local)
    return out[:num_tokens]
def gemm_rows(comm: PyNcclCommunicator, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    num_tokens = x.shape[0]
    rows = _block_rows(comm=comm, num_tokens=num_tokens)
    block = x[comm.rank * rows : (comm.rank + 1) * rows]
    if block.shape[0] < rows:
        block = F.pad(block, (0, 0, 0, rows - block.shape[0]))
    return _gather_rows(comm=comm, block=block, weight=weight, num_tokens=num_tokens)
def reduce_gemm_rows(comm: PyNcclCommunicator, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    num_tokens = x.shape[0]
    rows = _block_rows(comm=comm, num_tokens=num_tokens)
    if num_tokens < comm.world_size * rows:
        x = F.pad(x, (0, 0, 0, comm.world_size * rows - num_tokens))
    block = torch.empty(rows, x.shape[1], dtype=x.dtype, device=x.device)
    with comm.change_state(enable=True):
        comm.reduce_scatter(output_tensor=block, input_tensor=x)
    return _gather_rows(comm=comm, block=block, weight=weight, num_tokens=num_tokens)
