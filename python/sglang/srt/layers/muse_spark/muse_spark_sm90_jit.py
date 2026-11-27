"""Shared host-side checks of the Muse Spark SM90 kernels (muse_spark_sm90_attention, muse_spark_sm90_moe, muse_spark_sm90_router).

The kernels are JIT-built at model load by sglang.srt.utils.cpp_extension_loader, all at once by build_kernels. A
machine without the toolchain runs SGLang's own paths. The toolchain is looked up before any build, and anything a
build raises (a compile error, a full disk, a lock failure in the shared extension cache) is raised, so one rank
never falls back alone. The decision depends only on the machine, so every rank of a node takes the same path.
Multi-node TP/EP with different images per node (or a prebuilt cached extension on one node only) could still split
the ranks; that would need a collective decision across ranks.
"""

from __future__ import annotations

import functools
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch

from sglang.kernels.ops.attention import muse_spark_sm90_attention as attention_op
from sglang.kernels.ops.gemm import muse_spark_sm90_router as router_op
from sglang.kernels.ops.moe import muse_spark_sm90_moe as moe_op
from sglang.kernels.ops.moe import muse_spark_sm90_moe_prefill as moe_prefill_op
from sglang.srt.environ import envs


@functools.lru_cache(maxsize=1)
def toolchain_missing() -> Optional[str]:
    """Why the JIT build cannot run here (no nvcc, ninja or host C++ compiler), or None. Resolved as torch resolves
    them for the build."""
    from torch.utils import cpp_extension

    home = cpp_extension.CUDA_HOME
    if home is None or not os.path.exists(os.path.join(home, "bin", "nvcc")):
        return f"nvcc not found (CUDA_HOME={home})"
    if not cpp_extension.is_ninja_available():
        return "ninja not found"
    cxx = os.environ.get("CXX", "c++")
    if shutil.which(cxx) is None:
        return f"host C++ compiler {cxx!r} not found"
    return None


@functools.lru_cache(maxsize=1)
def build_kernels() -> None:
    """Build every enabled extension at once, at the first kernel a model prepares (after toolchain_missing). Each
    extension has its own build lock, so the ranks of a node build different extensions at the same time instead of
    one rank building while the others wait; the later loads find them built. A build error raises here."""
    loads = []
    if envs.SGLANG_ENABLE_MUSE_SPARK_SM90_ATTN.get():
        loads.append(attention_op.load)
    if envs.SGLANG_ENABLE_MUSE_SPARK_SM90_MOE.get():
        loads += [lambda: moe_op.load(False), lambda: moe_op.load(True)]
        if envs.SGLANG_ENABLE_MUSE_SPARK_SM90_MOE_PREFILL.get():
            loads.append(moe_prefill_op.load)
    if envs.SGLANG_ENABLE_MUSE_SPARK_SM90_ROUTER.get():
        loads.append(router_op.load)
    device = torch.cuda.current_device()

    def run(load):
        # A new thread starts on device 0; moe_prefill_op.load sets a kernel attribute on the current device.
        with torch.cuda.device(device):
            load()

    with ThreadPoolExecutor(len(loads)) as pool:
        list(pool.map(run, loads))
