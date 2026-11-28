from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import torch
from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import _launch_config
from sglang.srt.utils.common import get_device_capability, is_cuda
if TYPE_CHECKING:
    from tvm_ffi.module import Module
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
_VEC = 8
@cache_once
def _jit_module(hidden_size: int, world_size: int, num_threads: int) -> Module:
    args = make_cpp_args(hidden_size, world_size, num_threads, is_arch_support_pdl())
    return load_jit("muse_spark_all_gather_rmsnorm", *args, cuda_files=["muse_spark/all_gather_rmsnorm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherRMSNorm<{args}>::run")], extra_cuda_cflags=["-O3"],)
def _is_sm90_device(device: Optional[torch.device]) -> bool:
    if not is_cuda() or device is None or getattr(device, "type", None) != "cuda":
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return get_device_capability(dev_idx) == (9, 0)
def all_gather_rmsnorm_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int, device: Optional[torch.device] = None
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    if torch.compiler.is_compiling():
        return False
    if not isinstance(comm, CustomAllReduceV2):
        return False
    check_device = device if device is not None else getattr(comm, "device", None)
    if not _is_sm90_device(check_device):
        return False
    if (comm.disabled or not comm.has_multicast or comm.override_algo is not None or comm.world_size < 2
            or not 1 <= num_tokens <= MAX_TOKENS or hidden_size <= 0 or hidden_size % (comm.world_size * _VEC) != 0
            or comm.config.num_push_blocks < 2
            or not comm.supports_push(nbytes=num_tokens * hidden_size * 2, num_blocks=2)):
        return False
    try:
        _launch_config(hidden_size, num_tokens)
    except RuntimeError:
        return False
    return True
def all_gather_rmsnorm(comm: CustomAllReduceV2, local: torch.Tensor, weight: Optional[torch.Tensor], eps: float,
    out: torch.Tensor) -> torch.Tensor:
    num_tokens, local_hidden = local.shape
    hidden_size = local_hidden * comm.world_size
    num_threads, _ = _launch_config(hidden_size, num_tokens)
    weight_arg = None
    if weight is not None:
        weight_arg = weight if weight.dtype == torch.bfloat16 and weight.is_contiguous() else weight.to(torch.bfloat16).contiguous()
    _jit_module(hidden_size, comm.world_size, num_threads).run(comm.obj, local.contiguous(), weight_arg, out, float(eps))
    return out
