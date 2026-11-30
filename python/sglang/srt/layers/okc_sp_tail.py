import torch
import torch.nn.functional as F
from sglang.srt.layers.okc_p3 import projection_supported
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
def tail_layout(tokens, world_size):
 rows = (tokens + world_size - 1) // world_size
 tile_rows = (rows + 127) // 128 * 128
 return rows, rows * world_size, tile_rows
def tail_supported(x, weight, world_size):
 return (
  projection_supported(x, weight, world_size)
  and tuple(weight.shape) == (8192, 4096)
  and x.device == weight.device
  and not x.requires_grad
  and not weight.requires_grad
  )
def reduce_scatter_unpool(x, weight, group, *, fp32_reduce=False):
 tokens = x.shape[0]
 rows, collective_rows, tile_rows = tail_layout(tokens, group.world_size)
 if tokens == 0:
  return x.new_empty((0, weight.shape[0]))
 send = x
 if collective_rows != tokens:
  send = F.pad(send, (0, 0, 0, collective_rows - tokens))
 if fp32_reduce:
  send = send.to(torch.float32)
 local = send.new_empty((rows, x.shape[1]))
 group.reduce_scatter_tensor(local, send)
 if fp32_reduce:
  local = local.to(torch.bfloat16)
 if tile_rows != rows:
  local = F.pad(local, (0, 0, 0, tile_rows - rows))
 local_y = bf16_gemm_dispatch(local, weight, None)
 full = local_y.new_empty((collective_rows, weight.shape[0]))
 group.all_gather_into_tensor(full, local_y[:rows])
 return full[:tokens]
