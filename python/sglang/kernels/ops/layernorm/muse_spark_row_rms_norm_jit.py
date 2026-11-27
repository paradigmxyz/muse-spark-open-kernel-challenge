from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import torch
from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
if TYPE_CHECKING:
 from tvm_ffi.module import Module
_THREADS, _VEC = 128, 4
_FMA = True
_CUDA_FILE = "muse_spark/row_rms_norm.cuh"
@cache_once
def _jit_module(hidden_size: int, fma: bool, pdl: bool) -> Module:
 args = make_cpp_args(hidden_size, fma, pdl)
 return load_jit("muse_spark_row_rms_norm", *args, cuda_files=[_CUDA_FILE], cuda_wrappers=[("run", f"MuseSparkRowRmsNorm<{args}>::run")])
def row_rms_norm_supported(x: torch.Tensor, weight: Optional[torch.Tensor], eps, tokens: tuple[int, int]) -> bool:
 return (
  weight is not None
  and eps is not None
  and x.is_cuda
  and x.dim() == 2
  and tokens[0] <= x.shape[0] <= tokens[1]
  and x.dtype == torch.bfloat16
  and weight.dtype == torch.bfloat16
  and x.is_contiguous()
  and weight.is_contiguous()
  and weight.shape == (x.shape[1],)
  and x.shape[1] % (_THREADS * _VEC) == 0
  and x.shape[1] <= 8192
  and torch.cuda.get_device_capability(x.device)[0] == 9
 )
def row_rms_norm(
 x: torch.Tensor,
 weight: torch.Tensor,
 eps: float,
 out: Optional[torch.Tensor] = None,
 fma: Optional[bool] = None,
 pdl: Optional[bool] = None,
) -> torch.Tensor:
 if out is None:
  out = torch.empty_like(x)
 module = _jit_module(x.shape[1], _FMA if fma is None else bool(fma), is_arch_support_pdl() if pdl is None else bool(pdl))
 module.run(x, weight, out, float(eps))
 return out
