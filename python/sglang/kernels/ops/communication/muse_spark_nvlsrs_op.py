from __future__ import annotations
import torch
from tvm_ffi import Module
from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
@cache_once
def get_nvlsrs_module(dtype: torch.dtype, world_size: int) -> Module:
    args = make_cpp_args(dtype, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_nvlsrs_c",
        *args,
        cuda_files=["distributed/muse_spark_nvlsrs.cuh"],
        cuda_wrappers=[("reduce_scatter_rows", f"MuseRSRowsKernel<{args}>::run"),
                       ("all_gather_rows", f"MuseAGRowsKernel<{args}>::run")],
    )
def reduce_scatter_rows(comm, out: torch.Tensor, rows: int, k: int, err: torch.Tensor, bound_ns: int, trap: int) -> torch.Tensor:
    get_nvlsrs_module(out.dtype, comm.world_size).reduce_scatter_rows(comm, out, rows, k, err, bound_ns, trap)
    return out
def all_gather_rows(comm, out: torch.Tensor, inp: torch.Tensor, err: torch.Tensor, bound_ns: int, trap: int, grid: int = 0,
                    split: int = 0) -> torch.Tensor:
    get_nvlsrs_module(torch.bfloat16, comm.world_size).all_gather_rows(comm, out, inp, err, bound_ns, trap, grid, split)  # K1: grid > 0 = wide
    return out
