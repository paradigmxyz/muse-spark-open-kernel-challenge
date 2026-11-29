"""Cyclic peer copy-engine pulls of mapped o_proj shards into one full weight."""
from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def jit_module() -> Module:
    return load_jit(
        "muse_spark_o_proj_copy",
        cuda_files=["muse_spark/o_proj_copy.cuh"],
        cuda_wrappers=[("run", "MuseSparkOProjCopy::run")],
    )
