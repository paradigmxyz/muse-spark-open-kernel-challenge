
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once,load_jit

if TYPE_CHECKING:
  from tvm_ffi.module import Module


@cache_once
def _l2_prefetch_module()->Module:
  return load_jit(
      "muse_spark_l2_prefetch_verify",cuda_files=[ "muse_spark/l2_prefetch_verify.cuh"],
      cuda_wrappers=[( "l2_prefetch_verify", "l2_prefetch_verify"),( "verify_attn", "verify_attn_fwd")],
  )


def l2_prefetch_verify_eligible(t:torch.Tensor)->bool:
  nbytes=t.numel()*t.element_size()
  return t.is_cuda and t.is_contiguous()and nbytes>0 and nbytes%16 ==0 and t.data_ptr()%16 ==0


def l2_prefetch_verify(t:torch.Tensor,max_ctas:int,*,programmatic:bool=False)->None:
  _l2_prefetch_module().l2_prefetch_verify(t.view(-1 ).view(torch.uint8),max_ctas,programmatic)


def verify_attn(*args)->None:
  _l2_prefetch_module().verify_attn(*args)
