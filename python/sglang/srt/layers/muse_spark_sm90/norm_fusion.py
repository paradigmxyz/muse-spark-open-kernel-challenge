"""Norm fusions at the TP-sharded expert projections of Muse Spark (SM90 decode and verify steps).

poolnorm: the pooler slices are gathered and the pre-expert RMSNorm applied in one kernel (gather_norm.cuh)
    instead of all_gather + rms_norm. Covers M <= the push plane's block count (132 on H200).
agnorm: the unpooler slice gather is fused into the FFN-boundary norm (SGLang's all_gather_norm_residual kernel,
    which its wrapper gates to SM100+ but which runs on Hopper too), with a cluster size per token bucket.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import torch

from sglang.srt.layers.muse_spark_sm90 import dense_enabled, shard_proj

_DIR = os.path.dirname(os.path.abspath(__file__))
# (largest M, cluster size) buckets of the gathered FFN-boundary norm; larger M runs one CTA per row
_AGNORM_CLUSTER = ((32, 4), (64, 2))


def enabled() -> bool:
    return dense_enabled()


def _cluster_size(m: int) -> int:
    for lim, cs in _AGNORM_CLUSTER:
        if m <= lim:
            return cs
    return 1


@functools.lru_cache(maxsize=None)
def _gn_module(n: int, world: int):
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

    args = make_cpp_args(n, world, n // 8, is_arch_support_pdl())
    return load_jit(
        "gather_norm",
        *args,
        cuda_files=[os.path.join(_DIR, "gather_norm.cuh")],
        cuda_wrappers=[("run", f"GatherNorm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _comm_ok(comm, m: int, n: int) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2

    return (isinstance(comm, CustomAllReduceV2) and not comm.disabled and comm.has_multicast
            and comm.world_size in (4, 8) and n % (comm.world_size * 8) == 0 and 1 <= m
            and m * n * 2 <= comm.max_push_size and comm.config.num_push_blocks >= 2)


def _norm_weight(norm_module) -> torch.Tensor:
    w = norm_module._get_effective_weight()
    cached = getattr(norm_module, "_gather_norm_w_bf16", None)
    if cached is None or cached[0] is not w:
        cached = (w, w.to(torch.bfloat16).contiguous())
        object.__setattr__(norm_module, "_gather_norm_w_bf16", cached)
    return cached[1]


def poolnorm(comm, x: torch.Tensor, weight: torch.Tensor, pre_norm, local=None) -> Optional[torch.Tensor]:
    """rms_norm(x @ weight.T) * w for the TP-sharded pooler, or None when the stock path should run. local: this rank's
    slice, already computed."""
    if not enabled() or pre_norm is None or x.dim() != 2 or x.dtype != torch.bfloat16 or torch.compiler.is_compiling():
        return None
    m, k = x.shape
    n = weight.shape[0]
    if n != 4096 or weight.shape[1] != k or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return None
    if not _comm_ok(comm, m, n) or m > comm.config.num_push_blocks:
        return None
    if local is None:
        local = shard_proj.slice_mm(x.contiguous(), weight, comm.rank, comm.world_size, exact=False)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _gn_module(n, comm.world_size).run(comm.obj, local, _norm_weight(pre_norm), out, float(pre_norm.eps))
    return out


def agnorm_defer(comm, output: torch.Tensor, weight: torch.Tensor, boundary) -> bool:
    """Whether the unpooler should return its local slice for agnorm_forward at the FFN boundary."""
    if not enabled() or boundary is None or output.dim() != 2 or output.dtype != torch.bfloat16:
        return False
    m = output.shape[0]
    if weight.shape[0] != 8192 or not _comm_ok(comm, m, weight.shape[0]) or not boundary.jit_selected():
        return False
    cs = _cluster_size(m)
    return cs == 1 or m * cs <= comm.config.num_push_blocks


def agnorm_forward(mod, stream: torch.Tensor, local: torch.Tensor, comm):
    """all_gather_norm_residual on FusedPostNormResidualPreNorm `mod` with the cluster policy above (Hopper-enabled)."""
    from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import _jit_module
    from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import _cluster_launch_config

    kw = mod.jit_kernel_kwargs()
    m, h = stream.shape
    cs = _cluster_size(m)
    threads, prefetch = _cluster_launch_config(h, m, cs)
    post_w, alpha = kw["post_weight"], kw["alpha"]
    module = _jit_module(h, comm.world_size, (cs, threads, prefetch), kw["post_norm_is_input_scale"], post_w is not None, alpha is not None)
    output = torch.empty((m, h), dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty_like(stream)
    module.run(comm.obj, local.contiguous(), stream, output, new_stream, post_w, kw["pre_weight"], alpha, kw["beta"], float(kw["post_eps"]), float(kw["pre_eps"]))
    return output, new_stream


__all__ = ["agnorm_defer", "agnorm_forward", "enabled", "poolnorm"]
