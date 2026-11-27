from __future__ import annotations

import logging
import zlib
from typing import Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist

from sglang.kernels.ops.moe import muse_spark_moe_s6 as moe_s6
from sglang.kernels.ops.moe.muse_spark_s6_layout import W2_BYTES, W13_BYTES
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_rank_agree import all_ranks, first_failed_step

logger = logging.getLogger(__name__)

# Arbitrary: counting starts after the start-up battery's verify steps and lasts this many verify steps, or
# longer until every rank's first layer has this many expert hits (calls over 32 tokens count none).
_COUNT_FROM_STEP, _COUNT_STEPS, _MIN_HITS = 256, 512, 16384
_WHAT = "Muse decode expert copies"
_state = None


class _Copies:
 def __init__(self, layers: Sequence, tp_group, per_layer: int):
  self.layers, self.group, self.c = layers, tp_group, per_layer
  self.rank, self.steps = tp_group.rank_in_group, 0
  device = layers[0].w13_weight.device
  self.tables = torch.full((len(layers), 264), -1, dtype=torch.int32, device=device)
  self.tables[:, 8:] = 0
  self.holders = [[(i * per_layer + k) % 8 for k in range(per_layer)] for i in range(len(layers))]
  self.banks = {
   i: torch.empty(W13_BYTES + W2_BYTES + 8, dtype=torch.uint8, device=device)
   for i, held in enumerate(self.holders)
   if self.rank in held
  }
  spare = next(iter(self.banks.values()))
  for i, experts in enumerate(layers):
   experts.decode_copies = (self.tables[i], self.banks.get(i, spare))

 def choose(self, counts: np.ndarray) -> np.ndarray:
  table = np.full((len(counts), 8), -1, dtype=np.int32)
  for i, cnt in enumerate(counts.astype(np.float64)):
   load, free, taken = cnt.reshape(8, 32).sum(1), list(self.holders[i]), np.zeros(256, dtype=bool)
   for k in range(self.c if cnt.any() else 0):
    r = int(np.argmax(load))
    q = min((t for t in free if t != r), key=lambda t: (load[t], t), default=None)
    if q is None:
     break
    x = r * 32 + int(np.argmax(np.where(taken, -1.0, cnt)[r * 32 : r * 32 + 32]))
    table[i, k], taken[x] = x | q << 8, True
    free.remove(q)
    load[r] -= cnt[x] / 2
    load[q] += cnt[x] / 2
  return table

 def fill(self) -> bool:
  counts = self.tables[:, 8:].cpu().numpy()
  if not all_ranks(int(counts[0].sum()) >= _MIN_HITS, self.group.cpu_group):
   return False
  table, state = self.choose(counts), {}
  failed = first_failed_step(
   what=_WHAT,
   steps=(("agree", lambda: self._agree(table, state)), ("copy", lambda: self._copy(table, state["scratch"]))),
   cpu_group=self.group.cpu_group,
   rank=self.rank,
  )
  if failed is None:
   self.tables[:, :8].copy_(torch.from_numpy(table))
  if self.rank == 0:
   on = f"on, {int((table >= 0).sum())} copies in {len(table)} layers"
   logger.info("%s: %s", _WHAT, "off (%s: %s)" % failed if failed else on)
  return True

 def _agree(self, table: np.ndarray, state: dict) -> Optional[str]:
  crcs = [None] * self.group.world_size
  dist.all_gather_object(crcs, zlib.crc32(table.tobytes()), group=self.group.cpu_group)
  state["scratch"] = torch.empty(W13_BYTES + 8, dtype=torch.uint8, device=self.tables.device)
  return None if len(set(crcs)) == 1 else "the ranks chose different copies"

 def _copy(self, table: np.ndarray, scratch: torch.Tensor) -> None:
  for i, row in enumerate(table):
   for v in row[row >= 0].tolist():
    x, q, experts = v & 255, v >> 8, self.layers[i]
    if self.rank == x // 32:
     gs = torch.stack((experts.s6.w13_global[x % 32], experts.s6.w2_global[x % 32]))
     parts = experts.w13_weight[x % 32], experts.w2_weight[x % 32], gs.view(torch.uint8)
    elif self.rank == q:
     bank = self.banks[i]
     parts = bank[:W13_BYTES], bank[W13_BYTES:-8], bank[-8:]
    else:
     parts = scratch[:W13_BYTES], scratch[:W2_BYTES], scratch[-8:]
    for part in parts:
     with self.group.pynccl_comm.change_state(enable=True):
      self.group.broadcast(part, src=x // 32)
  torch.cuda.synchronize()


def setup(layers: Sequence, tp_group) -> None:
 global _state
 per_layer = envs.SGLANG_MUSE_SPARK_DECODE_EXPERT_COPIES.get()
 layers = [e for e in layers if e.s6 is not None]
 # At most 4 per layer: 0.83 GB per GPU, a few experts per layer.
 if not 0 < per_layer <= 4 or not layers or tp_group.world_size != 8 or tp_group.pynccl_comm is None:
  return
 state = {}
 failed = first_failed_step(
  what=_WHAT,
  steps=(("banks", lambda: state.update(copies=_Copies(layers, tp_group, per_layer))),),
  cpu_group=tp_group.cpu_group,
  rank=tp_group.rank_in_group,
 )
 if failed is None:
  _state = state["copies"]
  moe_s6.wide_copies = envs.SGLANG_ENABLE_MUSE_SPARK_WIDE_DECODE_COPIES.get()
  if moe_s6.wide_copies:
   moe_s6.wide_copies = None is first_failed_step(
    what=_WHAT + " over 512 tokens",
    steps=(("self-test", lambda: _wide_test(layers[0], _state.banks)),),
    cpu_group=tp_group.cpu_group,
    rank=tp_group.rank_in_group,
   )
 else:
  for experts in layers:
   experts.decode_copies = None
 state.clear()
 torch.cuda.empty_cache()
 if tp_group.rank_in_group == 0:
  on = f"{per_layer} per layer, filled from verify step {_COUNT_FROM_STEP + _COUNT_STEPS}"
  on += ", also over 512 tokens" * moe_s6.wide_copies
  logger.info("%s: %s", _WHAT, "off (%s: %s)" % failed if failed else on)


def _wide_test(e, banks) -> Optional[str]:
 s, b = e.local_expert_offset, next(iter(banks.values()))
 o, d = (s + 32) % 256, b.device
 b[:W13_BYTES].copy_(e.w13_weight[1])
 b[W13_BYTES:-8].copy_(e.w2_weight[1])
 b[-8:].copy_(torch.stack((e.s6.w13_global[1], e.s6.w2_global[1])).view(torch.uint8))
 r = torch.Generator(device=d).manual_seed(0)
 g = (e.w13_weight, e.w2_weight, e.s6.w13_global, e.s6.w2_global, e.s6.norm_weight)
 for m in (600, 1000, 1280):
  x = torch.randn(m, 4096, dtype=torch.bfloat16, device=d, generator=r)
  w = torch.rand(m, 8, device=d, generator=r)
  for h, q, renamed in ((o, s, s + 1), (s, o, o)):
   t = torch.full((264,), -1, dtype=torch.int32, device=d)
   t[0] = h | q // 32 << 8
   ids = torch.arange(h, h + 8, dtype=torch.int32, device=d).repeat(m, 1)
   ref = ids.clone()
   ref[:, 0] = renamed
   out = [moe_s6.moe_forward(x, i, w, torch.empty_like(x), *g, s, c) for i, c in ((ids, (t, b)), (ref, None))]
   if not torch.equal(*out):
    return f"{m} tokens, copy of expert {h} on rank {q // 32}: output != base"
 return None


def after_verify() -> None:
 global _state
 st = _state
 if st is None:
  return
 st.steps += 1
 if st.steps == _COUNT_FROM_STEP:
  st.tables[:, 8:].zero_()
 elif st.steps == _COUNT_FROM_STEP + _COUNT_STEPS:
  st.steps = _COUNT_FROM_STEP
  if st.fill():
   _state = None
