from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import torch
from sglang.kernels.jit.utils import (cache_once, is_arch_support_pdl, load_jit, make_cpp_args,)
if TYPE_CHECKING:
    from tvm_ffi.module import Module
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (CustomAllReduceV2,)
_VEC_BYTES = 16
_VEC_WORDS = 8
_SIDE_VALUES_PER_VEC = 3
BLOCK_THREADS = 512
def row_vectors(n: int, side: int = 0) -> int:
    return n // _VEC_WORDS + -(-2 * side // _SIDE_VALUES_PER_VEC)
def shard_bytes(num_rows: int, n: int, side: int = 0) -> int:
    return num_rows * row_vectors(n, side) * _VEC_BYTES
@cache_once
def _jit_module(n: int, world_size: int, side: int, block_threads: int) -> Module:
    args = make_cpp_args(n, world_size, side, block_threads, is_arch_support_pdl())
    return load_jit("sp_row_gather", *args, cuda_files=["distributed/sp_row_gather.cuh"], cuda_wrappers=[("run", f"SpRowGather<{args}>::run")],
     extra_cuda_cflags=["-O3"],)
def _is_row_tensor(x: torch.Tensor, dtype: torch.dtype) -> bool:
    return x.dim() == 2 and x.dtype == dtype and x.is_contiguous()
def row_gather_supported(comm: Optional[CustomAllReduceV2], local: torch.Tensor, side_a: Optional[torch.Tensor] = None, side_b: Optional[torch.Tensor] = None,) -> bool:
    if comm is None or comm.disabled or not comm.has_multicast or comm.world_size < 2:
        return False
    if not _is_row_tensor(local, torch.bfloat16) or local.shape[0] < 1:
        return False
    n = local.shape[1]
    side = 0
    if side_a is not None or side_b is not None:
        if side_a is None or side_b is None:
            return False
        if not _is_row_tensor(side_a, torch.float32) or not _is_row_tensor(side_b, torch.int32):
            return False
        side = side_a.shape[1]
        if side < 1 or side_a.shape != side_b.shape or side_a.shape[0] != local.shape[0]:
            return False
    return (n >= _VEC_WORDS and n % _VEC_WORDS == 0 and local.data_ptr() % _VEC_BYTES == 0 and shard_bytes(local.shape[0], n, side) <= comm.max_push_size and
     comm.config.num_push_blocks >= 2)
def row_gather(comm: CustomAllReduceV2, local: torch.Tensor, side_a: Optional[torch.Tensor] = None, side_b: Optional[torch.Tensor] = None, *, block_threads: int
 = BLOCK_THREADS,):
    world = comm.world_size
    out = local.new_empty((local.shape[0] * world, local.shape[1]))
    if side_a is None:
        _jit_module(local.shape[1], world, 0, block_threads).run(comm.obj, local, out, None, None, None, None)
        return out
    side = side_a.shape[1]
    out_a = side_a.new_empty((out.shape[0], side))
    out_b = side_b.new_empty((out.shape[0], side))
    _jit_module(local.shape[1], world, side, block_threads).run(comm.obj, local, out, side_a.view(torch.int32), side_b, out_a.view(torch.int32), out_b,)
    return out, out_a, out_b
