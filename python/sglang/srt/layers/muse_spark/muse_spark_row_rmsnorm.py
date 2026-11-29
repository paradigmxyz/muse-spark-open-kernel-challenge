from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

MAX_ROWS = 256


@triton.jit
def _row_rmsnorm_kernel(x_ptr, w_ptr, y_ptr, eps, N: tl.constexpr):
 row = tl.program_id(0)
 offs = tl.arange(0, N)
 x = tl.load(x_ptr + row * N + offs).to(tl.float32)
 w = tl.load(w_ptr + offs).to(tl.float32)
 rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / N + eps)
 tl.store(y_ptr + row * N + offs, ((x * rstd) * w).to(tl.bfloat16))


class MuseSpark1xRowRMSNorm(MuseSpark1xRMSNorm):
 def forward(self, x: torch.Tensor) -> torch.Tensor:
  weight = self._get_effective_weight()
  if not _row_kernel_supported(x, weight, self.hidden_size):
   return super().forward(x)
  y = torch.empty_like(x)
  _row_rmsnorm_kernel[(x.shape[0],)](x, weight, y, self.eps, N=self.hidden_size)
  return y


def _row_kernel_supported(x: torch.Tensor, weight, hidden_size: int) -> bool:
 return (
  x.is_cuda
  and x.dtype == torch.bfloat16
  and x.dim() == 2
  and 0 < x.shape[0] <= MAX_ROWS
  and x.shape[1] == hidden_size
  and x.is_contiguous()
  and weight is not None
  and weight.dtype == torch.bfloat16
  and weight.is_contiguous()
  and hidden_size & (hidden_size - 1) == 0
 )
