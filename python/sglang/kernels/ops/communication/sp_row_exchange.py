from __future__ import annotations
import os
from typing import TYPE_CHECKING, Optional
import torch
from sglang.kernels.jit.utils import (cache_once, is_arch_support_pdl, load_jit, make_cpp_args,)
from sglang.kernels.ops.communication.sp_row_gather import BLOCK_THREADS
if TYPE_CHECKING:
    from tvm_ffi.module import Module
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (CustomAllReduceV2,)
_VEC_BYTES = 16
_VEC_WORDS = 8
SP_PUSH_ROTATE = os.environ.get("SGLANG_SP_PUSH_ROTATE", "1") == "1"
@cache_once
def _jit_module(n: int, world_size: int, reduce: bool, block_threads: int) -> Module:
    args = make_cpp_args(n, world_size, reduce, block_threads, is_arch_support_pdl(), SP_PUSH_ROTATE)
    return load_jit("sp_row_exchange", *args, cuda_files=["distributed/sp_row_exchange.cuh"], cuda_wrappers=[("run", f"SpRowExchange<{args}>::run")],
     extra_cuda_cflags=["-O3"],)
def row_exchange_supported(comm: Optional[CustomAllReduceV2], full: torch.Tensor) -> bool:
    if comm is None or comm.disabled or comm.world_size < 2:
        return False
    if full.dim() != 2 or full.dtype != torch.bfloat16 or not full.is_contiguous():
        return False
    rows, n = full.shape
    return (rows >= comm.world_size and rows % comm.world_size == 0 and n >= _VEC_WORDS and n % _VEC_WORDS == 0 and full.data_ptr() % _VEC_BYTES == 0 and rows
     // comm.world_size * n * 2 <= comm.max_push_size and comm.config.num_push_blocks >= 2)
def row_reduce_scatter(comm: CustomAllReduceV2, full: torch.Tensor, *, block_threads: int = BLOCK_THREADS) -> torch.Tensor:
    world = comm.world_size
    out = full.new_empty((full.shape[0] // world, full.shape[1]))
    _jit_module(full.shape[1], world, True, block_threads).run(comm.obj, full, out)
    return out
def row_swap(comm: CustomAllReduceV2, full: torch.Tensor, *, block_threads: int = BLOCK_THREADS) -> torch.Tensor:
    world = comm.world_size
    out = full.new_empty((full.shape[0] // world, world * full.shape[1]))
    _jit_module(full.shape[1], world, False, block_threads).run(comm.obj, full, out)
    return out
