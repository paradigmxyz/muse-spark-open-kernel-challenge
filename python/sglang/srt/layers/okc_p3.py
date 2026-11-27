import torch
import torch.nn.functional as F
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
def projection_supported(x, weight, world_size):
 return (
  world_size in (4, 8)
  and x.is_cuda
  and x.dtype == weight.dtype == torch.bfloat16
  and x.ndim == 2
  and x.is_contiguous()
  and weight.is_contiguous()
  and x.shape[1] == weight.shape[1]
  and tuple(weight.shape) in ((4096, 8192), (8192, 4096))
  and x.shape[0] >= 2048
  )
def router_supported(x, weight, world_size):
 return (
  world_size in (4, 8)
  and x is not None
  and x.is_cuda
  and x.dtype in (torch.bfloat16, torch.float32)
  and weight.dtype == torch.float32
  and x.ndim == 2
  and x.shape[1] == 8192
  and x.shape[0] >= 12288
  and x.shape[0] % world_size == 0
  and tuple(weight.shape) == (256, 8192)
  and x.is_contiguous()
  and weight.is_contiguous()
  and torch.get_float32_matmul_precision() == "high"
  )
def projection(x, weight, group, projector=None):
 m = x.shape[0]
 rows = (m + group.world_size - 1) // group.world_size
 start = group.rank_in_group * rows
 count = min(rows, m - start)
 padded = (rows + 127) // 128 * 128
 offset = 0
 if weight.dtype == torch.float32:
  padded = max(padded, 2048)
  window = min(start, m - padded)
  local_x = x.narrow(0, window, padded)
  offset = start - window
 else:
  local_x = x.narrow(0, start, count)
  if count != padded:
   local_x = F.pad(local_x, (0, 0, 0, padded - count))
 if projector is not None:
  local_y = projector(local_x)
 else:
  local_y = (
   bf16_gemm_dispatch(local_x, weight, None)
   if x.dtype == torch.bfloat16
   else F.linear(local_x, weight)
   )
 output = local_y.new_empty((rows * group.world_size, weight.shape[0]))
 group.all_gather_into_tensor(output, local_y[offset : offset + rows])
 return output[:m]
