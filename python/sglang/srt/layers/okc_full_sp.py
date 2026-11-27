from dataclasses import dataclass
import torch
import torch.nn.functional as F
from sglang.srt import okc_flags
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
MIN_TOKENS = int(okc_flags.get("OKC_FULL_SP_MIN"))
@dataclass(frozen=True)
class FullSPLayout:
 tokens: int
 group: object
 @property
 def rows(self):
  return (self.tokens + self.group.world_size - 1) // self.group.world_size
 @property
 def padded_tokens(self):
  return self.rows * self.group.world_size
 def shard(self, full):
  assert full.shape[0] == self.tokens
  start = self.group.rank_in_group * self.rows
  count = max(0, min(self.rows, self.tokens - start))
  local = full.narrow(0, min(start, self.tokens), count)
  if count != self.rows:
   local = F.pad(local, (0, 0, 0, self.rows - count))
  return local
 def gather(self, local):
  assert local.shape[0] == self.rows and local.is_contiguous()
  full = local.new_empty((self.padded_tokens, local.shape[1]))
  self.group.all_gather_into_tensor(full, local)
  return full[: self.tokens]
 def reduce(self, partial):
  assert partial.dtype == torch.bfloat16
  assert partial.shape[0] == self.tokens and partial.is_contiguous()
  if self.padded_tokens != self.tokens:
   partial = F.pad(partial, (0, 0, 0, self.padded_tokens - self.tokens))
  local = partial.new_empty((self.rows, partial.shape[1]))
  self.group.reduce_scatter_tensor(local, partial)
  return local
 def project(self, local, weight):
  assert local.shape[0] == self.rows
  tile_rows = (self.rows + 127) // 128 * 128
  if tile_rows != self.rows:
   local = F.pad(local, (0, 0, 0, tile_rows - self.rows))
  return bf16_gemm_dispatch(local, weight, None)[: self.rows]
 def router(self, local, projector, local_only=False):
  assert local.shape[0] == self.rows
  tile_rows = max(2048, (self.rows + 127) // 128 * 128)
  if tile_rows != self.rows:
   local = F.pad(local, (0, 0, 0, tile_rows - self.rows))
  logits = projector(local)[: self.rows]
  assert logits.dtype == torch.float32
  return logits if local_only else self.gather(logits)
